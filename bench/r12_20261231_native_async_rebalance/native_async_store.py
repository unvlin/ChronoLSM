#!/usr/bin/env python3
"""Isolated Round 12 Native C++17 GIL-Free Background Async Rebalancer.

IMPORTANT PROVENANCE NOTE:
  Isolated subclass of `AsyncRebalanceSnapshotStore` (preserving frozen
  `chrono_lsm/snapshot_engine.py` and all R1-R11 code/results completely untouched).

Design (True Native C++17 GIL-Free Background Build + Zero-Pickle Immutable Snapshot):
  1. Shared library `chronolsm_native_rebal.cpp` compiled with `-O3 -std=c++17 -shared -fPIC -pthread`
     and loaded via `ctypes.CDLL`, which automatically releases the CPython GIL on every C call.
  2. Native C++17 `NativeDominanceIndex` implements the exact Block-BIT + Fenwick nodes +
     Bentley-Saxe logarithmic `_neg` buffer + `by_eid` map with 100% numerical, event, and
     index equivalence to Python `_DominanceStatIndex`, exposed through a featherweight
     Python proxy (`NativeDominanceStatIndex`).
  3. Incrementally maintained flat C++ per-tenant mirror (`eid -> rects`, `term_id -> eids`):
     - `write()` and `erase()` mirror only affected eids/rects into flat C++ memory under
       `self._lock` (microseconds, zero pickle).
     - Phase A (`schedule_async_rebalance` / admission): under minimal `self._lock`, captures
       `start_epoch`, enables delta recording, and calls `clsm_engine_submit_snapshot(...)`
       which copies only queried candidate terms and their unique `eid_rects` into an
       immutable C++ `SnapshotJob` (`~0.1 ms`) and signals the native C++ `std::thread` worker.
  4. Native C++ `std::thread` worker (optionally pinned to `worker_cpus` on Linux via
     `sched_setaffinity`):
     - Runs 100% pure C++17 with ZERO Python callbacks, ZERO GIL acquisition, and ZERO pickle.
     - Executes exact cost-based knapsack under `budget_events`, builds `NativeDominanceIndex`
       handles for newly chosen terms only, and records exact `worker_wall_ms`, `worker_cpu_ms`,
       `transient_events`, and `transient_bytes` (plus global live/peak native bytes).
  5. Lightweight Python Commit Listener Thread:
     - Blocks inside `clsm_engine_wait_completed()` (GIL released by `ctypes.CDLL`).
     - On completion, acquires `self._lock` briefly (`commit_lock_ms`), validates
       `cur_epoch - start_epoch <= max_catchup_deltas` (destroying handles & retrying on stale),
       replays all in-flight writes/corrections/splits/`purge_all`/`retain_agg` erasures onto
       the native handles, enforces strict live-BIT budget, and atomically swaps
       `self._stat_DF[tenant]`.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Set, Tuple

from bench.r9_20261231_async_rebalance.async_rebalance_store import AsyncRebalanceSnapshotStore
from chrono_lsm.snapshot_engine import Evidence, INF

_THIS_DIR = Path(__file__).resolve().parent
_CPP_SRC = _THIS_DIR / "chronolsm_native_rebal.cpp"
_LIB_EXT = ".dylib" if sys.platform == "darwin" else ".so"
_LIB_PATH = _THIS_DIR / f"libchronolsm_native_{sys.platform}_{os.uname().machine}{_LIB_EXT}"
_LIB_CACHE: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.Lock()


def build_and_load_native_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    """Compile (if needed) and load `libchronolsm_native` via `ctypes.CDLL` (releases GIL)."""
    global _LIB_CACHE
    with _LIB_LOCK:
        if _LIB_CACHE is not None and not force_rebuild:
            return _LIB_CACHE
        need_build = force_rebuild or (not _LIB_PATH.exists())
        if not need_build:
            need_build = _CPP_SRC.stat().st_mtime > _LIB_PATH.stat().st_mtime
        if need_build:
            cxx = os.environ.get("CXX", "g++")
            cmd = [
                cxx, "-O3", "-std=c++17", "-shared", "-fPIC", "-pthread",
                "-Wall", "-Wextra",
                str(_CPP_SRC), "-o", str(_LIB_PATH),
            ]
            subprocess.run(cmd, check=True)

        lib = ctypes.CDLL(str(_LIB_PATH))

        # Memory accounting
        lib.clsm_native_live_bytes.argtypes = []
        lib.clsm_native_live_bytes.restype = ctypes.c_int64
        lib.clsm_native_peak_bytes.argtypes = []
        lib.clsm_native_peak_bytes.restype = ctypes.c_int64
        lib.clsm_native_reset_peak_bytes.argtypes = []
        lib.clsm_native_reset_peak_bytes.restype = None

        # NativeDominanceIndex C ABI
        lib.clsm_idx_create.argtypes = [ctypes.c_int32]
        lib.clsm_idx_create.restype = ctypes.c_void_p
        lib.clsm_idx_destroy.argtypes = [ctypes.c_void_p]
        lib.clsm_idx_destroy.restype = None
        lib.clsm_idx_add.argtypes = [
            ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_int32, ctypes.c_int64
        ]
        lib.clsm_idx_add.restype = None
        lib.clsm_idx_add_rect.argtypes = [
            ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_int32, ctypes.c_int64,
        ]
        lib.clsm_idx_add_rect.restype = None
        lib.clsm_idx_remove_eid.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        lib.clsm_idx_remove_eid.restype = ctypes.c_int32
        lib.clsm_idx_eid_event_count.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        lib.clsm_idx_eid_event_count.restype = ctypes.c_int32
        lib.clsm_idx_detach_eid.argtypes = [
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ]
        lib.clsm_idx_detach_eid.restype = ctypes.c_int32
        lib.clsm_idx_query.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
        lib.clsm_idx_query.restype = ctypes.c_int64
        lib.clsm_idx_live_event_count.argtypes = [ctypes.c_void_p]
        lib.clsm_idx_live_event_count.restype = ctypes.c_int64
        lib.clsm_idx_event_count.argtypes = [ctypes.c_void_p]
        lib.clsm_idx_event_count.restype = ctypes.c_int64
        lib.clsm_idx_bytes.argtypes = [ctypes.c_void_p]
        lib.clsm_idx_bytes.restype = ctypes.c_int64

        # NativeRebalEngine C ABI
        lib.clsm_engine_create.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]
        lib.clsm_engine_create.restype = ctypes.c_void_p
        lib.clsm_engine_shutdown.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.clsm_engine_shutdown.restype = None
        lib.clsm_engine_destroy.argtypes = [ctypes.c_void_p]
        lib.clsm_engine_destroy.restype = None
        lib.clsm_engine_set_cancel.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.clsm_engine_set_cancel.restype = None

        lib.clsm_mirror_set_eid_rects.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double), ctypes.c_int32,
        ]
        lib.clsm_mirror_set_eid_rects.restype = None
        lib.clsm_mirror_append_terms.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ]
        lib.clsm_mirror_append_terms.restype = None
        lib.clsm_mirror_erase_eid.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ]
        lib.clsm_mirror_erase_eid.restype = None

        lib.clsm_engine_submit_snapshot.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int64,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_int32,
        ]
        lib.clsm_engine_submit_snapshot.restype = ctypes.c_int64

        lib.clsm_engine_wait_completed.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.clsm_engine_wait_completed.restype = ctypes.c_void_p

        lib.clsm_comp_meta.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        lib.clsm_comp_meta.restype = None
        lib.clsm_comp_extract.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.clsm_comp_extract.restype = None
        lib.clsm_comp_destroy.argtypes = [ctypes.c_void_p]
        lib.clsm_comp_destroy.restype = None

        _LIB_CACHE = lib
        return lib


class NativeDominanceStatIndex:
    """Drop-in C++17 native replacement for `_DominanceStatIndex`."""

    __slots__ = ("_lib", "_ptr", "block_size")

    def __init__(self, block_size: int = 256, raw_ptr: Optional[int] = None) -> None:
        self._lib = build_and_load_native_lib()
        self.block_size = int(block_size)
        if raw_ptr is not None:
            self._ptr = raw_ptr
        else:
            self._ptr = self._lib.clsm_idx_create(self.block_size)

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._ptr = None
            try:
                self._lib.clsm_idx_destroy(ptr)
            except Exception:
                pass

    def close(self) -> None:
        if self._ptr:
            ptr = self._ptr
            self._ptr = None
            self._lib.clsm_idx_destroy(ptr)

    def add(self, tx: float, v: float, delta: int, eid: int) -> None:
        self._lib.clsm_idx_add(self._ptr, float(tx), float(v), int(delta), int(eid))

    def add_rect(self, v_l: float, v_r: float, t_l: float, t_r: float, weight: int, eid: int) -> None:
        self._lib.clsm_idx_add_rect(
            self._ptr, float(v_l), float(v_r), float(t_l), float(t_r), int(weight), int(eid)
        )

    def remove_eid(self, eid: int) -> int:
        return int(self._lib.clsm_idx_remove_eid(self._ptr, int(eid)))

    def detach_eid_anonymously(self, eid: int) -> List[Tuple[float, float, int]]:
        n_est = int(self._lib.clsm_idx_eid_event_count(self._ptr, int(eid)))
        if n_est <= 0:
            return []
        cap = n_est + 4
        out_tx = (ctypes.c_double * cap)()
        out_v = (ctypes.c_double * cap)()
        out_d = (ctypes.c_int32 * cap)()
        n_got = int(self._lib.clsm_idx_detach_eid(self._ptr, int(eid), out_tx, out_v, out_d, cap))
        return [(out_tx[i], out_v[i], int(out_d[i])) for i in range(min(n_got, cap))]

    def query(self, v_q: float, t_q: float) -> int:
        return int(self._lib.clsm_idx_query(self._ptr, float(v_q), float(t_q)))

    def live_event_count(self) -> int:
        return int(self._lib.clsm_idx_live_event_count(self._ptr))

    def event_count(self) -> int:
        return int(self._lib.clsm_idx_event_count(self._ptr))

    def native_bytes(self) -> int:
        return int(self._lib.clsm_idx_bytes(self._ptr)) if self._ptr else 0


class NativeAsyncRebalanceStore(AsyncRebalanceSnapshotStore):
    """Native C++17 GIL-free background async rebalancer with immutable C++ snapshots."""

    def __init__(
        self,
        worker_cpus: Optional[List[int]] = None,
        fg_queue_depth_fn: Optional[Callable[[], int]] = None,
        fg_q_thresh: int = 4,
        max_defer_ms: float = 10.0,
        **kwargs,
    ) -> None:
        self._lib = build_and_load_native_lib()
        self._worker_cpus = list(worker_cpus) if worker_cpus else []
        self._fg_queue_depth_fn = fg_queue_depth_fn
        self._fg_q_thresh = int(fg_q_thresh)
        self._max_defer_s = max(0.001, float(max_defer_ms) / 1000.0)

        # String <-> compact int32 ID interning (protected by self._lock)
        self._tenant_to_id: Dict[str, int] = {}
        self._id_to_tenant: List[str] = []
        self._term_to_id: Dict[str, int] = {}
        self._id_to_term: List[str] = []

        # Track in-flight trigger metadata per job_id for exact install-lag & coalescing
        self._job_meta: Dict[int, Tuple[str, float, Dict[str, float]]] = {}
        self._tenant_in_flight: Set[str] = set()
        self._coalesced_pending: Dict[str, Tuple[int, float]] = {}
        self._shutdown_flag = False

        if self._worker_cpus:
            arr = (ctypes.c_int32 * len(self._worker_cpus))(*self._worker_cpus)
            self._native_eng = self._lib.clsm_engine_create(arr, len(self._worker_cpus))
        else:
            self._native_eng = self._lib.clsm_engine_create(None, 0)

        # Initialize parent (starts _bg_thread which we override to act as native commit listener)
        super().__init__(bg_pace_ms=0.0, **kwargs)
        self.async_stats["worker_wall_ms"] = 0.0
        self.async_stats["worker_cpu_ms"] = 0.0
        self.async_stats["native_snap_bytes_total"] = 0
        self.async_stats["native_peak_transient_events"] = 0
        self.async_stats["native_peak_transient_bytes"] = 0
        self.async_stats["coalesced_dedups"] = 0
        self.async_stats["max_live_events_observed"] = 0
        self.async_stats["max_total_events_with_transient"] = 0

    def _intern_tenant_locked(self, tenant: str) -> int:
        tid = self._tenant_to_id.get(tenant)
        if tid is None:
            tid = len(self._id_to_tenant)
            self._tenant_to_id[tenant] = tid
            self._id_to_tenant.append(tenant)
        return tid

    def _intern_term_locked(self, term: str) -> int:
        tid = self._term_to_id.get(term)
        if tid is None:
            tid = len(self._id_to_term)
            self._term_to_id[term] = tid
            self._id_to_term.append(term)
        return tid

    def _mirror_rects_locked(self, tenant_id: int, eid: int) -> None:
        if eid in self._purged_eids:
            self._lib.clsm_mirror_set_eid_rects(self._native_eng, tenant_id, eid, None, 0)
            return
        rl = self._eid_rects.get(eid)
        if not rl:
            self._lib.clsm_mirror_set_eid_rects(self._native_eng, tenant_id, eid, None, 0)
            return
        n = len(rl)
        flat = (ctypes.c_double * (4 * n))()
        for i, r in enumerate(rl):
            flat[4 * i] = r.valid_from
            flat[4 * i + 1] = r.valid_to
            flat[4 * i + 2] = r.tx_from
            flat[4 * i + 3] = r.tx_to
        self._lib.clsm_mirror_set_eid_rects(self._native_eng, tenant_id, eid, flat, n)

    # ------------------------------------------------------------------
    # Foreground operations: update native mirror under self._lock
    # ------------------------------------------------------------------
    def write(
        self,
        tenant: str,
        entity_key: str,
        text: str,
        valid_from: float = 0.0,
        valid_to: float = INF,
        tx_time: Optional[float] = None,
        embedding: Optional[List[float]] = None,
    ) -> Evidence:
        with self._lock:
            pre_eids: Set[int] = {r.eid for r in self._entity_rects.get((tenant, entity_key), ())}
            ev = super().write(
                tenant, entity_key, text,
                valid_from=valid_from, valid_to=valid_to, tx_time=tx_time, embedding=embedding,
            )
            t_id = self._intern_tenant_locked(tenant)
            # Update affected eids' rects in native mirror
            for aeid in pre_eids:
                self._mirror_rects_locked(t_id, aeid)
            self._mirror_rects_locked(t_id, ev.eid)
            # Append new eid to native term postings
            terms = list(ev.term_counts.keys())
            if terms:
                t_arr = (ctypes.c_int32 * len(terms))(*(self._intern_term_locked(w) for w in terms))
                self._lib.clsm_mirror_append_terms(self._native_eng, t_id, ev.eid, t_arr, len(terms))
            return ev

    def erase(self, tenant: str, eid: int, mode: str = "purge_all") -> Dict[str, int]:
        with self._lock:
            ev_obj = self._evidence.get(eid)
            terms = list(ev_obj.term_counts.keys()) if ev_obj is not None else []
            res = super().erase(tenant, eid, mode=mode)
            t_id = self._intern_tenant_locked(tenant)
            if terms:
                t_arr = (ctypes.c_int32 * len(terms))(*(self._intern_term_locked(w) for w in terms))
                self._lib.clsm_mirror_erase_eid(self._native_eng, t_id, eid, t_arr, len(terms))
            else:
                self._lib.clsm_mirror_erase_eid(self._native_eng, t_id, eid, None, 0)
            return res

    # ------------------------------------------------------------------
    # Non-blocking submit: O(queried_terms) immutable C++ snapshot (<0.2 ms)
    # ------------------------------------------------------------------
    def _submit_tenant_locked(self, tenant: str, budget_events: int, t_trigger: float, retry_num: int) -> bool:
        if self._cancel_event.is_set() or self._shutdown_flag:
            return False
        ts0 = time.perf_counter()
        eff_q = self._effective_telemetry_locked(tenant)
        if not eff_q:
            return False
        t_id = self._intern_tenant_locked(tenant)
        u_map = self._term_u_freq[tenant]
        promoted_set = set(self._stat_DF[tenant].keys())

        # Sort candidate terms lexicographically to assign exact tie-breaking order_rank
        cand_terms = sorted(w for w, fq in eff_q.items() if fq > 0.0 and w in self._term_to_id)
        n_c = len(cand_terms)
        if n_c == 0:
            return False

        self._job_counter += 1
        jid = self._job_counter
        start_epoch = self._tenant_epoch[tenant]
        self._delta_recording[tenant] = True
        self._delta_log[tenant].clear()

        c_tids = (ctypes.c_int32 * n_c)()
        c_ranks = (ctypes.c_int32 * n_c)()
        c_fq = (ctypes.c_double * n_c)()
        c_fu = (ctypes.c_double * n_c)()
        c_prom = (ctypes.c_uint8 * n_c)()
        for i, w in enumerate(cand_terms):
            c_tids[i] = self._term_to_id[w]
            c_ranks[i] = i
            c_fq[i] = float(eff_q[w])
            c_fu[i] = float(u_map.get(w, 1.0))
            c_prom[i] = 1 if w in promoted_set else 0

        snap_bytes = int(self._lib.clsm_engine_submit_snapshot(
            self._native_eng,
            jid, t_id, start_epoch, int(budget_events), int(self.block_size), int(retry_num),
            c_tids, c_ranks, c_fq, c_fu, c_prom, n_c,
        ))
        self.async_stats["snap_lock_ms"] += (time.perf_counter() - ts0) * 1000.0
        self.async_stats["native_snap_bytes_total"] += snap_bytes
        if snap_bytes <= 0:
            self._delta_recording[tenant] = False
            self._delta_log[tenant].clear()
            return False

        self._job_meta[jid] = (tenant, t_trigger, eff_q)
        self._tenant_in_flight.add(tenant)
        self._in_flight_jobs += 1
        return True

    def schedule_async_rebalance(self, tenants: Iterable[str], budget_events: int) -> int:
        """Non-blocking coalescing trigger: submits immutable C++ snapshot directly to native thread."""
        t_now = time.perf_counter()
        scheduled = 0
        with self._idle_cond:
            if self._cancel_event.is_set() or self._shutdown_flag:
                return 0
            for tid in tenants:
                if tid in self._tenant_in_flight:
                    # Coalesce into pending slot so at most 1 job per tenant is in flight
                    self._coalesced_pending[tid] = (int(budget_events), t_now)
                    self.async_stats["coalesced_dedups"] += 1
                else:
                    if self._submit_tenant_locked(tid, int(budget_events), t_now, 0):
                        self.async_stats["scheduled"] += 1
                        scheduled += 1
        return scheduled

    def drain_async_rebalances(self, timeout_s: float = 30.0) -> float:
        t0 = time.perf_counter()
        deadline = t0 + timeout_s
        with self._idle_cond:
            while self._in_flight_jobs > 0 or self._coalesced_pending:
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    break
                self._idle_cond.wait(timeout=rem)
        return (time.perf_counter() - t0) * 1000.0

    def shutdown_async(self, drain: bool = True, timeout_s: float = 10.0) -> float:
        drain_ms = 0.0
        if drain:
            drain_ms = self.drain_async_rebalances(timeout_s=timeout_s)
        else:
            self._cancel_event.set()
            self._lib.clsm_engine_set_cancel(self._native_eng, 1)
        with self._idle_cond:
            self._shutdown_flag = True
            if not drain:
                self._coalesced_pending.clear()
            self._idle_cond.notify_all()
        self._lib.clsm_engine_shutdown(self._native_eng, 1 if drain else 0)
        self._bg_thread.join(timeout=timeout_s)
        if self._native_eng:
            eng = self._native_eng
            self._native_eng = None
            self._lib.clsm_engine_destroy(eng)
        return drain_ms

    # ------------------------------------------------------------------
    # Lightweight Commit Listener Thread (blocks off-GIL in C++ wait_completed)
    # ------------------------------------------------------------------
    def _bg_worker_loop(self) -> None:
        jid_c = ctypes.c_int64()
        tid_c = ctypes.c_int32()
        ep_c = ctypes.c_int64()
        bud_c = ctypes.c_int32()
        ret_c = ctypes.c_int32()
        can_c = ctypes.c_uint8()
        w_ms_c = ctypes.c_double()
        c_ms_c = ctypes.c_double()
        tev_c = ctypes.c_int64()
        tby_c = ctypes.c_int64()
        n_ch_c = ctypes.c_int32()
        n_bu_c = ctypes.c_int32()

        while True:
            if self._native_eng is None:
                break
            comp_ptr = self._lib.clsm_engine_wait_completed(self._native_eng, 20)
            if not comp_ptr:
                if self._shutdown_flag:
                    break
                continue

            try:
                self._lib.clsm_comp_meta(
                    comp_ptr,
                    ctypes.byref(jid_c), ctypes.byref(tid_c), ctypes.byref(ep_c),
                    ctypes.byref(bud_c), ctypes.byref(ret_c), ctypes.byref(can_c),
                    ctypes.byref(w_ms_c), ctypes.byref(c_ms_c),
                    ctypes.byref(tev_c), ctypes.byref(tby_c),
                    ctypes.byref(n_ch_c), ctypes.byref(n_bu_c),
                )
                jid = int(jid_c.value)
                start_epoch = int(ep_c.value)
                budget = int(bud_c.value)
                retry_num = int(ret_c.value)
                cancelled = bool(can_c.value)
                w_ms = float(w_ms_c.value)
                c_ms = float(c_ms_c.value)
                t_ev = int(tev_c.value)
                t_by = int(tby_c.value)
                n_ch = int(n_ch_c.value)
                n_bu = int(n_bu_c.value)

                ch_arr = (ctypes.c_int32 * max(1, n_ch))()
                bu_tids = (ctypes.c_int32 * max(1, n_bu))()
                bu_ptrs = (ctypes.c_void_p * max(1, n_bu))()
                self._lib.clsm_comp_extract(comp_ptr, ch_arr, bu_tids, bu_ptrs)
            finally:
                self._lib.clsm_comp_destroy(comp_ptr)

            # Wrap extracted raw handles immediately so GC/exception never leaks C++ memory
            built_new_by_tid: Dict[int, NativeDominanceStatIndex] = {}
            for i in range(n_bu):
                if bu_ptrs[i]:
                    built_new_by_tid[int(bu_tids[i])] = NativeDominanceStatIndex(
                        block_size=self.block_size, raw_ptr=bu_ptrs[i]
                    )

            # Optional test hook for deterministic adversarial race injection before commit
            meta = self._job_meta.get(jid)
            if self._test_hook_after_build is not None and meta is not None:
                self._test_hook_after_build(meta[0], start_epoch)

            # --- Phase C: Minimal Locked Validated Atomic Install ---
            tc0 = time.perf_counter()
            re_submitted = False
            to_close_outside_lock: List[NativeDominanceStatIndex] = []
            with self._idle_cond:
                try:
                    self.async_stats["worker_wall_ms"] += w_ms
                    self.async_stats["worker_cpu_ms"] += c_ms
                    self.async_stats["bg_wall_ms"] += w_ms
                    self.async_stats["bg_cpu_ms"] += c_ms
                    if t_ev > self.async_stats["native_peak_transient_events"]:
                        self.async_stats["native_peak_transient_events"] = t_ev
                    if t_by > self.async_stats["native_peak_transient_bytes"]:
                        self.async_stats["native_peak_transient_bytes"] = t_by

                    meta = self._job_meta.pop(jid, None)
                    if meta is None:
                        to_close_outside_lock.extend(built_new_by_tid.values())
                        continue
                    tenant, t_trigger, eff_q = meta

                    if cancelled or self._cancel_event.is_set():
                        self.async_stats["cancelled"] += 1
                        to_close_outside_lock.extend(built_new_by_tid.values())
                        continue

                    cur_epoch = self._tenant_epoch[tenant]
                    delta_cnt = cur_epoch - start_epoch
                    if delta_cnt > self._max_catchup_deltas:
                        self.async_stats["stale_rejected"] += 1
                        to_close_outside_lock.extend(built_new_by_tid.values())
                        if retry_num < self._max_retries and not self._cancel_event.is_set():
                            self.async_stats["retried"] += 1
                            self._delta_recording[tenant] = False
                            self._delta_log[tenant].clear()
                            self._tenant_in_flight.discard(tenant)
                            self._in_flight_jobs = max(0, self._in_flight_jobs - 1)
                            re_submitted = self._submit_tenant_locked(
                                tenant, budget, time.perf_counter(), retry_num + 1
                            )
                            continue
                        continue

                    # Map term IDs back to term strings
                    chosen_terms = [self._id_to_term[int(ch_arr[i])] for i in range(n_ch)]
                    built_new: Dict[str, NativeDominanceStatIndex] = {
                        self._id_to_term[tid_i]: idx_obj for tid_i, idx_obj in built_new_by_tid.items()
                    }

                    cur_df = self._stat_DF[tenant]
                    prev_live_ev = sum(idx.live_event_count() for idx in cur_df.values())
                    if prev_live_ev + t_ev > self.async_stats["max_total_events_with_transient"]:
                        self.async_stats["max_total_events_with_transient"] = prev_live_ev + t_ev

                    new_map: Dict[str, Any] = {}
                    for term in chosen_terms:
                        if term in cur_df:
                            new_map[term] = cur_df[term]
                        elif term in built_new:
                            new_map[term] = built_new[term]

                    # Replay logged deltas in (start_epoch, cur_epoch] onto newly built native handles
                    if built_new and self._delta_log[tenant]:
                        for ep, kind, payload in self._delta_log[tenant]:
                            if ep <= start_epoch:
                                continue
                            if kind == "erase":
                                del_eid = payload
                                for t_new, idx_new in built_new.items():
                                    if t_new in new_map:
                                        idx_new.remove_eid(del_eid)
                            elif kind == "write_sync":
                                for aeid, a_terms, a_rects in payload:
                                    for term in a_terms:
                                        idx_new = built_new.get(term)
                                        if idx_new is not None and term in new_map:
                                            idx_new.remove_eid(aeid)
                                            for vf, vt, tf, tt in a_rects:
                                                idx_new.add_rect(vf, vt, tf, tt, 1, aeid)

                    # Strict live-BIT budget enforcement
                    cur_ev = sum(idx.live_event_count() for idx in new_map.values())
                    if cur_ev > budget:
                        by_low = sorted(
                            new_map.keys(),
                            key=lambda t_k: (eff_q.get(t_k, 0.0), -new_map[t_k].live_event_count(), t_k),
                        )
                        for victim_t in by_low:
                            if cur_ev <= budget:
                                break
                            v_idx = new_map.pop(victim_t, None)
                            if v_idx is not None:
                                cur_ev -= v_idx.live_event_count()

                    if cur_ev > self.async_stats["max_live_events_observed"]:
                        self.async_stats["max_live_events_observed"] = cur_ev

                    # Collect unused/replaced handles to free OUTSIDE self._lock
                    kept_ptrs = {id(v) for v in new_map.values()}
                    for idx_obj in built_new.values():
                        if id(idx_obj) not in kept_ptrs:
                            to_close_outside_lock.append(idx_obj)

                    old_df = self._stat_DF[tenant]
                    self._stat_DF[tenant] = new_map
                    for old_obj in old_df.values():
                        if isinstance(old_obj, NativeDominanceStatIndex) and id(old_obj) not in kept_ptrs:
                            to_close_outside_lock.append(old_obj)

                    self.async_stats["completed"] += 1
                    self.async_stats["install_lags_ms"].append(
                        round((time.perf_counter() - t_trigger) * 1000.0, 3)
                    )
                finally:
                    if meta is not None and not re_submitted:
                        tenant = meta[0]
                        if tenant in self._tenant_in_flight:
                            self._delta_recording[tenant] = False
                            self._delta_log[tenant].clear()
                            self._tenant_in_flight.discard(tenant)
                            self._in_flight_jobs = max(0, self._in_flight_jobs - 1)
                            # If a coalesced trigger arrived while this tenant was in flight, dispatch now
                            pending = self._coalesced_pending.pop(tenant, None)
                            if pending is not None and not self._cancel_event.is_set() and not self._shutdown_flag:
                                p_bud, p_trig = pending
                                if self._submit_tenant_locked(tenant, p_bud, p_trig, 0):
                                    self.async_stats["scheduled"] += 1
                    self.async_stats["commit_lock_ms"] += (time.perf_counter() - tc0) * 1000.0
                    if self._in_flight_jobs == 0 and not self._coalesced_pending:
                        self._idle_cond.notify_all()

            # Free replaced/rejected C++ handles completely off-lock
            for idx_obj in to_close_outside_lock:
                idx_obj.close()

    def native_memory_stats(self) -> Dict[str, int]:
        return {
            "live_native_bytes": int(self._lib.clsm_native_live_bytes()),
            "peak_native_bytes": int(self._lib.clsm_native_peak_bytes()),
        }
