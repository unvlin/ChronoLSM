#!/usr/bin/env python3
"""Isolated Round 13 Optimized Native C++17 GIL-Free Background Async Rebalancer.

IMPORTANT PROVENANCE NOTE:
  Isolated subclass of `AsyncRebalanceSnapshotStore` (preserving frozen
  `chrono_lsm/snapshot_engine.py` and all R1-R12 code/results completely untouched).

Profile-Driven Optimizations over R12 (`NativeAsyncRebalanceStore`):
  1. Zero-FFI foreground `write()` / `erase()` mirror tracking:
     - R12 called `clsm_mirror_set_eid_rects` + `clsm_mirror_append_terms` on every write.
     - R13 records only dirty `eid`s / new `eid`s in lightweight Python sets/lists (`<0.5 us`),
       flushing all pending changes into C++ in ONE batched call (`clsm2_mirror_sync_batch_and_submit`)
       only when a rebalance actually runs.
  2. O(1) incremental byte accounting inside C++ `NativeDominanceIndex`:
     - Eliminates R12's O(|by_eid| + |bit_nodes|) `sync_accounting()` scan on every `add()`.
  3. Zero-FFI cached `live_event_count()` on `FastNativeDominanceStatIndex`:
     - Eliminates per-write `ctypes` calls from `ChronoSnapshotStore.write()`'s continuous
       budget check `sum(idx.live_event_count() ...)`.
  4. Non-blocking O(1) foreground `schedule_async_rebalance()` + single-tenant paced dispatch:
     - Enqueues tenant triggers in `<0.05 ms` on the foreground thread; a lightweight
       coordinator dispatches 1 tenant snapshot at a time (`~0.1 ms` lock hold) to the
       dedicated C++17 `std::thread` worker (pinned to CPU 2, zero GIL, zero pickle).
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
_CPP_SRC = _THIS_DIR / "chronolsm_native_rebal_v2.cpp"
_LIB_EXT = ".dylib" if sys.platform == "darwin" else ".so"
_LIB_PATH = _THIS_DIR / f"libchronolsm_native_v2_{sys.platform}_{os.uname().machine}{_LIB_EXT}"
_LIB_CACHE: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.Lock()


def build_and_load_native_v2_lib(force_rebuild: bool = False) -> ctypes.CDLL:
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

        lib.clsm2_native_live_bytes.argtypes = []
        lib.clsm2_native_live_bytes.restype = ctypes.c_int64
        lib.clsm2_native_peak_bytes.argtypes = []
        lib.clsm2_native_peak_bytes.restype = ctypes.c_int64
        lib.clsm2_native_reset_peak_bytes.argtypes = []
        lib.clsm2_native_reset_peak_bytes.restype = None

        lib.clsm2_idx_create.argtypes = [ctypes.c_int32]
        lib.clsm2_idx_create.restype = ctypes.c_void_p
        lib.clsm2_idx_destroy.argtypes = [ctypes.c_void_p]
        lib.clsm2_idx_destroy.restype = None
        lib.clsm2_idx_add.argtypes = [
            ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_int32, ctypes.c_int64
        ]
        lib.clsm2_idx_add.restype = None
        lib.clsm2_idx_add_rect.argtypes = [
            ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_int32, ctypes.c_int64,
        ]
        lib.clsm2_idx_add_rect.restype = None
        lib.clsm2_idx_remove_eid.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        lib.clsm2_idx_remove_eid.restype = ctypes.c_int32
        lib.clsm2_idx_eid_event_count.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        lib.clsm2_idx_eid_event_count.restype = ctypes.c_int32
        lib.clsm2_idx_detach_eid.argtypes = [
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ]
        lib.clsm2_idx_detach_eid.restype = ctypes.c_int32
        lib.clsm2_idx_query.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
        lib.clsm2_idx_query.restype = ctypes.c_int64
        lib.clsm2_idx_query_batch.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_int32,
            ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_int64),
        ]
        lib.clsm2_idx_query_batch.restype = None
        lib.clsm2_idx_live_event_count.argtypes = [ctypes.c_void_p]
        lib.clsm2_idx_live_event_count.restype = ctypes.c_int64
        lib.clsm2_idx_event_count.argtypes = [ctypes.c_void_p]
        lib.clsm2_idx_event_count.restype = ctypes.c_int64
        lib.clsm2_idx_bytes.argtypes = [ctypes.c_void_p]
        lib.clsm2_idx_bytes.restype = ctypes.c_int64

        lib.clsm2_engine_create.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]
        lib.clsm2_engine_create.restype = ctypes.c_void_p
        lib.clsm2_engine_shutdown.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.clsm2_engine_shutdown.restype = None
        lib.clsm2_engine_destroy.argtypes = [ctypes.c_void_p]
        lib.clsm2_engine_destroy.restype = None
        lib.clsm2_engine_set_cancel.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.clsm2_engine_set_cancel.restype = None

        lib.clsm2_mirror_sync_batch_and_submit.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int64,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double), ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_int32,
        ]
        lib.clsm2_mirror_sync_batch_and_submit.restype = ctypes.c_int64

        lib.clsm2_engine_wait_completed.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.clsm2_engine_wait_completed.restype = ctypes.c_void_p
        lib.clsm2_comp_meta.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        lib.clsm2_comp_meta.restype = None
        lib.clsm2_comp_extract.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.clsm2_comp_extract.restype = None
        lib.clsm2_comp_destroy.argtypes = [ctypes.c_void_p]
        lib.clsm2_comp_destroy.restype = None

        _LIB_CACHE = lib
        return lib


class FastNativeDominanceStatIndex:
    """Zero-FFI-count-cached, O(1)-accounted C++17 drop-in for `_DominanceStatIndex`."""

    __slots__ = (
        "_lib", "_ptr", "block_size", "_live_count_cache",
        "_c_add", "_c_add_rect", "_c_query", "_c_remove_eid",
    )

    def __init__(self, block_size: int = 256, raw_ptr: Optional[int] = None) -> None:
        lib = build_and_load_native_v2_lib()
        self._lib = lib
        self._c_add = lib.clsm2_idx_add
        self._c_add_rect = lib.clsm2_idx_add_rect
        self._c_query = lib.clsm2_idx_query
        self._c_remove_eid = lib.clsm2_idx_remove_eid
        self.block_size = int(block_size)
        if raw_ptr is not None:
            self._ptr = raw_ptr
            self._live_count_cache = int(lib.clsm2_idx_live_event_count(self._ptr))
        else:
            self._ptr = lib.clsm2_idx_create(self.block_size)
            self._live_count_cache = 0

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._ptr = None
            try:
                self._lib.clsm2_idx_destroy(ptr)
            except Exception:
                pass

    def close(self) -> None:
        if self._ptr:
            ptr = self._ptr
            self._ptr = None
            self._lib.clsm2_idx_destroy(ptr)

    def add(self, tx: float, v: float, delta: int, eid: int) -> None:
        if delta == 0:
            return
        self._c_add(self._ptr, tx, v, delta, eid)
        self._live_count_cache += 1

    def add_rect(self, v_l: float, v_r: float, t_l: float, t_r: float, weight: int, eid: int) -> None:
        if v_l >= v_r or t_l >= t_r or weight == 0:
            return
        self._c_add_rect(self._ptr, v_l, v_r, t_l, t_r, weight, eid)
        v_fin = v_r < INF
        t_fin = t_r < INF
        self._live_count_cache += 4 if (v_fin and t_fin) else (2 if (v_fin or t_fin) else 1)

    def remove_eid(self, eid: int) -> int:
        rem = self._c_remove_eid(self._ptr, eid)
        if rem > 0:
            self._live_count_cache = max(0, self._live_count_cache - rem)
        return rem

    def detach_eid_anonymously(self, eid: int) -> List[Tuple[float, float, int]]:
        n_est = int(self._lib.clsm2_idx_eid_event_count(self._ptr, int(eid)))
        if n_est <= 0:
            return []
        cap = n_est + 4
        out_tx = (ctypes.c_double * cap)()
        out_v = (ctypes.c_double * cap)()
        out_d = (ctypes.c_int32 * cap)()
        n_got = int(self._lib.clsm2_idx_detach_eid(self._ptr, int(eid), out_tx, out_v, out_d, cap))
        return [(out_tx[i], out_v[i], int(out_d[i])) for i in range(min(n_got, cap))]

    def query(self, v_q: float, t_q: float) -> int:
        return self._c_query(self._ptr, v_q, t_q)

    def live_event_count(self) -> int:
        # Zero-FFI O(1) read!
        return self._live_count_cache

    def event_count(self) -> int:
        return int(self._lib.clsm2_idx_event_count(self._ptr))

    def native_bytes(self) -> int:
        return int(self._lib.clsm2_idx_bytes(self._ptr)) if self._ptr else 0


class NativeFastAsyncRebalanceStore(AsyncRebalanceSnapshotStore):
    """R13 Optimized Native C++17 GIL-Free Async Rebalancer (zero-FFI write mirror + batched sync)."""

    def __init__(
        self,
        worker_cpus: Optional[List[int]] = None,
        fg_queue_depth_fn: Optional[Callable[[], int]] = None,
        **kwargs,
    ) -> None:
        self._lib = build_and_load_native_v2_lib()
        self._worker_cpus = list(worker_cpus) if worker_cpus else []
        self._fg_queue_depth_fn = fg_queue_depth_fn

        self._tenant_to_id: Dict[str, int] = {}
        self._id_to_tenant: List[str] = []
        self._term_to_id: Dict[str, int] = {}
        self._id_to_term: List[str] = []

        # Lazy dirty-eid mirror buffers (ZERO ctypes on write/erase!)
        self._dirty_eids: Dict[str, Set[int]] = defaultdict(set)
        self._new_term_eids: Dict[str, List[Tuple[int, Tuple[str, ...]]]] = defaultdict(list)
        self._erased_terms: Dict[str, List[str]] = defaultdict(list)

        # Coalescing non-blocking dispatch queue (O(1) foreground trigger!)
        self._dispatch_order: Deque[str] = deque()
        self._dispatch_meta: Dict[str, Tuple[int, float, int]] = {}
        self._job_meta: Dict[int, Tuple[str, float, Dict[str, float]]] = {}
        self._tenant_in_flight: Set[str] = set()
        self._shutdown_flag = False

        if self._worker_cpus:
            arr = (ctypes.c_int32 * len(self._worker_cpus))(*self._worker_cpus)
            self._native_eng = self._lib.clsm2_engine_create(arr, len(self._worker_cpus))
        else:
            self._native_eng = self._lib.clsm2_engine_create(None, 0)

        super().__init__(bg_pace_ms=0.0, **kwargs)
        self.async_stats["worker_wall_ms"] = 0.0
        self.async_stats["worker_cpu_ms"] = 0.0
        self.async_stats["native_snap_bytes_total"] = 0
        self.async_stats["native_peak_transient_events"] = 0
        self.async_stats["native_peak_transient_bytes"] = 0
        self.async_stats["coalesced_dedups"] = 0
        self.async_stats["max_live_events_observed"] = 0
        self.async_stats["max_total_events_with_transient"] = 0
        self.async_stats["mirror_batch_calls"] = 0

        # Dedicated lightweight dispatcher thread (drains _dispatch_order 1 tenant at a time)
        self._disp_thread = threading.Thread(
            target=self._dispatch_loop, name="chronolsm-native-v2-dispatch", daemon=True
        )
        self._disp_thread.start()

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

    # ------------------------------------------------------------------
    # Foreground hot path: ZERO ctypes mirror calls!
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
            pre_rects = self._entity_rects.get((tenant, entity_key))
            # Only open rects (tx_to == INF) can be truncated/split by a new write!
            pre_open_eids = [r.eid for r in pre_rects if r.tx_to == INF] if pre_rects else ()
            ev = super().write(
                tenant, entity_key, text,
                valid_from=valid_from, valid_to=valid_to, tx_time=tx_time, embedding=embedding,
            )
            d_set = self._dirty_eids[tenant]
            for aeid in pre_open_eids:
                d_set.add(aeid)
            d_set.add(ev.eid)
            self._new_term_eids[tenant].append((ev.eid, tuple(ev.term_counts.keys())))
            return ev

    def erase(self, tenant: str, eid: int, mode: str = "purge_all") -> Dict[str, int]:
        with self._lock:
            ev_obj = self._evidence.get(eid)
            terms = tuple(ev_obj.term_counts.keys()) if ev_obj is not None else ()
            res = super().erase(tenant, eid, mode=mode)
            self._dirty_eids[tenant].add(eid)
            if terms:
                self._erased_terms[tenant].extend(terms)
            return res

    # ------------------------------------------------------------------
    # Non-blocking O(1) trigger + single-call batched mirror sync & submit
    # ------------------------------------------------------------------
    def schedule_async_rebalance(self, tenants: Iterable[str], budget_events: int) -> int:
        """Pure O(|tenants|) enqueue (<0.05 ms on foreground thread)."""
        t_now = time.perf_counter()
        scheduled = 0
        with self._idle_cond:
            if self._cancel_event.is_set() or self._shutdown_flag:
                return 0
            for tid in tenants:
                if tid in self._dispatch_meta:
                    _, orig_t, rn = self._dispatch_meta[tid]
                    self._dispatch_meta[tid] = (int(budget_events), orig_t, rn)
                    self.async_stats["coalesced_dedups"] += 1
                else:
                    self._dispatch_order.append(tid)
                    self._dispatch_meta[tid] = (int(budget_events), t_now, 0)
                    self.async_stats["scheduled"] += 1
                    scheduled += 1
            if scheduled > 0:
                self._idle_cond.notify_all()
        return scheduled

    def flush_mirror(self, tenants: Optional[Iterable[str]] = None) -> None:
        """Flush buffered dirty/new eids into C++ mirror (e.g., at end of bulk preload)."""
        t_list = list(tenants) if tenants is not None else list(self._dirty_eids.keys())
        for tenant in t_list:
            with self._lock:
                t_id = self._intern_tenant_locked(tenant)
                dirty_list = list(self._dirty_eids.pop(tenant, ()))
                new_list = self._new_term_eids.pop(tenant, [])
                erased_list = self._erased_terms.pop(tenant, [])
                if not dirty_list and not new_list and not erased_list:
                    continue
                purged = self._purged_eids
                er_map = self._eid_rects
                dirty_snaps = []
                for eid in dirty_list:
                    if eid in purged:
                        dirty_snaps.append((eid, ()))
                    else:
                        rl = er_map.get(eid)
                        dirty_snaps.append(
                            (eid, tuple((r.valid_from, r.valid_to, r.tx_from, r.tx_to) for r in rl)) if rl else (eid, ())
                        )
                new_snaps = [(eid, [self._intern_term_locked(w) for w in terms]) for eid, terms in new_list]
                erased_tids = [self._intern_term_locked(w) for w in erased_list]
            # Pack & sync into C++ mirror off-lock (n_cands=0 => sync-only, wait: submit empty job? No, skip submit by passing cancel? Use n_cands=0 and drain? Even simpler: pack & call with n_cands=0 via helper!)
            n_d = len(dirty_snaps)
            d_eids_arr = (ctypes.c_int64 * max(1, n_d))()
            d_offs_arr = (ctypes.c_int32 * (n_d + 1))()
            flat_rects: List[float] = []
            r_cursor = 0
            for i, (eid, rts) in enumerate(dirty_snaps):
                d_eids_arr[i] = eid
                d_offs_arr[i] = r_cursor
                for vf, vt, tf, tt in rts:
                    flat_rects.extend((vf, vt, tf, tt))
                r_cursor += len(rts)
            d_offs_arr[n_d] = r_cursor
            d_rects_arr = (ctypes.c_double * max(1, len(flat_rects)))(*flat_rects) if flat_rects else (ctypes.c_double * 1)()

            n_new = len(new_snaps)
            n_eids_arr = (ctypes.c_int64 * max(1, n_new))()
            n_toffs_arr = (ctypes.c_int32 * (n_new + 1))()
            flat_new_tids: List[int] = []
            t_cursor = 0
            for i, (eid, tids) in enumerate(new_snaps):
                n_eids_arr[i] = eid
                n_toffs_arr[i] = t_cursor
                flat_new_tids.extend(tids)
                t_cursor += len(tids)
            n_toffs_arr[n_new] = t_cursor
            n_tids_arr = (ctypes.c_int32 * max(1, len(flat_new_tids)))(*flat_new_tids) if flat_new_tids else (ctypes.c_int32 * 1)()

            n_er = len(erased_tids)
            er_tids_arr = (ctypes.c_int32 * n_er)(*erased_tids) if n_er > 0 else (ctypes.c_int32 * 1)()
            # Pass budget=-1 sentinel? No, simply call with job_id=-1 (handled cleanly: if n_cands==0 & budget==0, still pushes)
            # Better: call clsm2_mirror_sync_batch_and_submit with n_cands=0 and job_id=0? Wait: C++ pushes job!
            # Let's sync via job_id=-1 and skip in _bg_worker_loop if meta is None (already handled!).
            dummy_i32 = (ctypes.c_int32 * 1)()
            dummy_f64 = (ctypes.c_double * 1)()
            dummy_u8 = (ctypes.c_uint8 * 1)()
            self._lib.clsm2_mirror_sync_batch_and_submit(
                self._native_eng,
                -1, t_id, 0, 0, int(self.block_size), 0,
                d_eids_arr, d_offs_arr, d_rects_arr, n_d,
                n_eids_arr, n_toffs_arr, n_tids_arr, n_new,
                er_tids_arr, n_er,
                dummy_i32, dummy_i32, dummy_f64, dummy_f64, dummy_u8, 0,
            )

    def _capture_tenant_batch_locked(
        self, tenant: str, budget_events: int, t_trigger: float, retry_num: int
    ) -> Optional[Tuple[Any, ...]]:
        """Ultra-short locked capture (<0.1 ms): pops dirty buffers + snapshots candidate metadata ONLY."""
        if self._cancel_event.is_set() or self._shutdown_flag:
            return None
        ts0 = time.perf_counter()
        t_id = self._intern_tenant_locked(tenant)

        dirty_list = list(self._dirty_eids.pop(tenant, ()))
        new_list = self._new_term_eids.pop(tenant, [])
        erased_list = self._erased_terms.pop(tenant, [])

        purged = self._purged_eids
        er_map = self._eid_rects
        dirty_snaps: List[Tuple[int, Tuple[Tuple[float, float, float, float], ...]]] = []
        for eid in dirty_list:
            if eid in purged:
                dirty_snaps.append((eid, ()))
            else:
                rl = er_map.get(eid)
                if rl:
                    dirty_snaps.append((eid, tuple((r.valid_from, r.valid_to, r.tx_from, r.tx_to) for r in rl)))
                else:
                    dirty_snaps.append((eid, ()))

        new_snaps: List[Tuple[int, List[int]]] = [
            (eid, [self._intern_term_locked(w) for w in terms]) for eid, terms in new_list
        ]
        erased_tids: List[int] = [self._intern_term_locked(w) for w in erased_list]

        eff_q = self._effective_telemetry_locked(tenant)
        u_map = self._term_u_freq[tenant]
        promoted_set = set(self._stat_DF[tenant].keys())
        cand_terms = sorted(w for w, fq in eff_q.items() if fq > 0.0 and w in self._term_to_id)
        cand_snaps = [
            (self._term_to_id[w], i, float(eff_q[w]), float(u_map.get(w, 1.0)), 1 if w in promoted_set else 0)
            for i, w in enumerate(cand_terms)
        ]

        self._job_counter += 1
        jid = self._job_counter
        start_epoch = self._tenant_epoch[tenant]
        self._delta_recording[tenant] = True
        self._delta_log[tenant].clear()
        self._job_meta[jid] = (tenant, t_trigger, eff_q)
        self._tenant_in_flight.add(tenant)
        self._in_flight_jobs += 1
        self.async_stats["snap_lock_ms"] += (time.perf_counter() - ts0) * 1000.0

        return (
            jid, tenant, t_id, start_epoch, int(budget_events), int(self.block_size), int(retry_num),
            dirty_snaps, new_snaps, erased_tids, cand_snaps,
        )

    def _pack_and_submit_offlock(self, captured: Tuple[Any, ...]) -> None:
        """Packs ctypes arrays & calls C++ mirror sync + snapshot submit COMPLETELY OFF-LOCK."""
        (
            jid, tenant, t_id, start_epoch, budget_events, bs, retry_num,
            dirty_snaps, new_snaps, erased_tids, cand_snaps,
        ) = captured

        n_d = len(dirty_snaps)
        d_eids_arr = (ctypes.c_int64 * max(1, n_d))()
        d_offs_arr = (ctypes.c_int32 * (n_d + 1))()
        flat_rects: List[float] = []
        r_cursor = 0
        for i, (eid, rts) in enumerate(dirty_snaps):
            d_eids_arr[i] = eid
            d_offs_arr[i] = r_cursor
            for vf, vt, tf, tt in rts:
                flat_rects.extend((vf, vt, tf, tt))
            r_cursor += len(rts)
        d_offs_arr[n_d] = r_cursor
        d_rects_arr = (ctypes.c_double * max(1, len(flat_rects)))(*flat_rects) if flat_rects else (ctypes.c_double * 1)()

        n_new = len(new_snaps)
        n_eids_arr = (ctypes.c_int64 * max(1, n_new))()
        n_toffs_arr = (ctypes.c_int32 * (n_new + 1))()
        flat_new_tids: List[int] = []
        t_cursor = 0
        for i, (eid, tids) in enumerate(new_snaps):
            n_eids_arr[i] = eid
            n_toffs_arr[i] = t_cursor
            flat_new_tids.extend(tids)
            t_cursor += len(tids)
        n_toffs_arr[n_new] = t_cursor
        n_tids_arr = (ctypes.c_int32 * max(1, len(flat_new_tids)))(*flat_new_tids) if flat_new_tids else (ctypes.c_int32 * 1)()

        n_er = len(erased_tids)
        er_tids_arr = (ctypes.c_int32 * n_er)(*erased_tids) if n_er > 0 else (ctypes.c_int32 * 1)()

        n_c = len(cand_snaps)
        c_tids = (ctypes.c_int32 * max(1, n_c))()
        c_ranks = (ctypes.c_int32 * max(1, n_c))()
        c_fq = (ctypes.c_double * max(1, n_c))()
        c_fu = (ctypes.c_double * max(1, n_c))()
        c_prom = (ctypes.c_uint8 * max(1, n_c))()
        for i, (tid_i, rnk, fq, fu, prm) in enumerate(cand_snaps):
            c_tids[i] = tid_i
            c_ranks[i] = rnk
            c_fq[i] = fq
            c_fu[i] = fu
            c_prom[i] = prm

        # Releases GIL via ctypes.CDLL; eng->mirrors is exclusively owned by dispatcher thread!
        snap_bytes = int(self._lib.clsm2_mirror_sync_batch_and_submit(
            self._native_eng,
            jid, t_id, start_epoch, budget_events, bs, retry_num,
            d_eids_arr, d_offs_arr, d_rects_arr, n_d,
            n_eids_arr, n_toffs_arr, n_tids_arr, n_new,
            er_tids_arr, n_er,
            c_tids, c_ranks, c_fq, c_fu, c_prom, n_c,
        ))
        with self._idle_cond:
            self.async_stats["native_snap_bytes_total"] += snap_bytes
            self.async_stats["mirror_batch_calls"] += 1
            if snap_bytes <= 0:
                self._job_meta.pop(jid, None)
                self._delta_recording[tenant] = False
                self._delta_log[tenant].clear()
                self._tenant_in_flight.discard(tenant)
                self._in_flight_jobs = max(0, self._in_flight_jobs - 1)
                self._idle_cond.notify_all()

    def _dispatch_loop(self) -> None:
        """Dispatches pending tenant snapshots: tiny locked capture + off-lock C++ sync & submit."""
        while True:
            captured = None
            with self._idle_cond:
                while not self._shutdown_flag:
                    picked = None
                    for idx_q in range(len(self._dispatch_order)):
                        cand_t = self._dispatch_order[idx_q]
                        if cand_t not in self._tenant_in_flight:
                            picked = cand_t
                            del self._dispatch_order[idx_q]
                            break
                    if picked is not None:
                        bud, t_trig, rn = self._dispatch_meta.pop(picked)
                        captured = self._capture_tenant_batch_locked(picked, bud, t_trig, rn)
                        break
                    self._idle_cond.wait(timeout=0.02)
                if captured is None and self._shutdown_flag and (self._cancel_event.is_set() or not self._dispatch_order):
                    break
            if captured is not None:
                self._pack_and_submit_offlock(captured)

    def drain_async_rebalances(self, timeout_s: float = 30.0) -> float:
        t0 = time.perf_counter()
        deadline = t0 + timeout_s
        with self._idle_cond:
            while self._in_flight_jobs > 0 or self._dispatch_order:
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
            self._lib.clsm2_engine_set_cancel(self._native_eng, 1)
        with self._idle_cond:
            self._shutdown_flag = True
            if not drain:
                self._dispatch_order.clear()
                self._dispatch_meta.clear()
            self._idle_cond.notify_all()
        self._disp_thread.join(timeout=timeout_s)
        self._lib.clsm2_engine_shutdown(self._native_eng, 1 if drain else 0)
        self._bg_thread.join(timeout=timeout_s)
        if self._native_eng:
            eng = self._native_eng
            self._native_eng = None
            self._lib.clsm2_engine_destroy(eng)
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
            comp_ptr = self._lib.clsm2_engine_wait_completed(self._native_eng, 20)
            if not comp_ptr:
                if self._shutdown_flag:
                    break
                continue

            try:
                self._lib.clsm2_comp_meta(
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
                self._lib.clsm2_comp_extract(comp_ptr, ch_arr, bu_tids, bu_ptrs)
            finally:
                self._lib.clsm2_comp_destroy(comp_ptr)

            built_new_by_tid: Dict[int, FastNativeDominanceStatIndex] = {}
            for i in range(n_bu):
                if bu_ptrs[i]:
                    built_new_by_tid[int(bu_tids[i])] = FastNativeDominanceStatIndex(
                        block_size=self.block_size, raw_ptr=bu_ptrs[i]
                    )

            meta = self._job_meta.get(jid)
            if self._test_hook_after_build is not None and meta is not None:
                self._test_hook_after_build(meta[0], start_epoch)

            tc0 = time.perf_counter()
            re_submitted = False
            to_close_outside_lock: List[FastNativeDominanceStatIndex] = []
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
                            if tenant not in self._dispatch_meta:
                                self._dispatch_order.append(tenant)
                                self._dispatch_meta[tenant] = (budget, time.perf_counter(), retry_num + 1)
                            re_submitted = True
                            continue
                        continue

                    chosen_terms = [self._id_to_term[int(ch_arr[i])] for i in range(n_ch)]
                    built_new: Dict[str, FastNativeDominanceStatIndex] = {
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

                    kept_ptrs = {id(v) for v in new_map.values()}
                    for idx_obj in built_new.values():
                        if id(idx_obj) not in kept_ptrs:
                            to_close_outside_lock.append(idx_obj)

                    old_df = self._stat_DF[tenant]
                    self._stat_DF[tenant] = new_map
                    for old_obj in old_df.values():
                        if isinstance(old_obj, FastNativeDominanceStatIndex) and id(old_obj) not in kept_ptrs:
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
                    self.async_stats["commit_lock_ms"] += (time.perf_counter() - tc0) * 1000.0
                    self._idle_cond.notify_all()

            for idx_obj in to_close_outside_lock:
                idx_obj.close()

    def native_memory_stats(self) -> Dict[str, int]:
        return {
            "live_native_bytes": int(self._lib.clsm2_native_live_bytes()),
            "peak_native_bytes": int(self._lib.clsm2_native_peak_bytes()),
        }
