#!/usr/bin/env python3
"""Isolated Round 14 Deletion-Lifecycle-Safe & Synchronized Native C++17 Async Rebalancer.

IMPORTANT PROVENANCE NOTE:
  Isolated subclass of `AsyncRebalanceSnapshotStore` (preserving frozen
  `chrono_lsm/snapshot_engine.py` and all R1-R13 code/results completely untouched).

Explicit Scoped Deletion Lifecycle Contracts:
  - `purge_all(tenant, eid)`:
      * Engine: removes raw text, posting references, and `eid_rects` (and rewrites
        committed cold CoW page + manifest + WAL scrub when persistent).
      * Native mirror (`clsm3_mirror_sync_only` / batched submit under `mirror_mtx`):
        erases `eid` from `eid_rects` AND actively scrubs `eid` out of `term_eids[tid]`
        (removing empty posting/count entries).
      * Term dictionary & telemetry: decrements global `_term_refcount[w]`; any term whose
        live+retained refcount reaches 0 is scrubbed from `_term_to_id`, `_id_to_term`
        (slot tombstoned to `None`), `_term_q_freq`, `_term_u_freq`, `_win_counts`, and
        `_exp_score`, while preserving legitimate shared terms.
      * Retirement barrier: advances monotonic `tombstone_gen`; `retire_erasure(tenant, eid)`
        flushes the mirror scrub and waits for all prior in-flight snapshots to complete/retire
        so erased candidates can never resurrect.
  - `retain_agg(tenant, eid)`:
      * Removes raw content, posting visibility, and `eid_rects`, scrubs `eid` from native
        `term_eids[tid]`, and retires prior in-flight snapshots; explicitly preserves
        anonymized aggregate DF/N/DL statistics in `_retained_df_idx` and term dictionary
        entries referenced by retained aggregates.
  - Honest Memory Scope:
      * Guarantees reclamation/scrubbing of engine-owned Python and C++ metadata structures
        and retirement of in-flight snapshots; does NOT claim OS/libc/CPython allocator
        physical RAM page zeroization.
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
_CPP_SRC = _THIS_DIR / "chronolsm_native_rebal_v3.cpp"
_LIB_EXT = ".dylib" if sys.platform == "darwin" else ".so"
_LIB_PATH = _THIS_DIR / f"libchronolsm_native_v3_{sys.platform}_{os.uname().machine}{_LIB_EXT}"
_LIB_CACHE: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.Lock()


def build_and_load_native_v3_lib(force_rebuild: bool = False) -> ctypes.CDLL:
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

        for fn in (
            "clsm3_stats_live_bytes", "clsm3_stats_peak_bytes",
            "clsm3_mirror_live_bytes", "clsm3_mirror_peak_bytes",
            "clsm3_snap_live_bytes", "clsm3_snap_peak_bytes",
        ):
            getattr(lib, fn).argtypes = []
            getattr(lib, fn).restype = ctypes.c_int64
        lib.clsm3_reset_peak_bytes.argtypes = []
        lib.clsm3_reset_peak_bytes.restype = None

        lib.clsm3_idx_create.argtypes = [ctypes.c_int32]
        lib.clsm3_idx_create.restype = ctypes.c_void_p
        lib.clsm3_idx_destroy.argtypes = [ctypes.c_void_p]
        lib.clsm3_idx_destroy.restype = None
        lib.clsm3_idx_add.argtypes = [
            ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_int32, ctypes.c_int64
        ]
        lib.clsm3_idx_add.restype = None
        lib.clsm3_idx_add_rect.argtypes = [
            ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_int32, ctypes.c_int64,
        ]
        lib.clsm3_idx_add_rect.restype = None
        lib.clsm3_idx_remove_eid.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        lib.clsm3_idx_remove_eid.restype = ctypes.c_int32
        lib.clsm3_idx_eid_event_count.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        lib.clsm3_idx_eid_event_count.restype = ctypes.c_int32
        lib.clsm3_idx_detach_eid.argtypes = [
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ]
        lib.clsm3_idx_detach_eid.restype = ctypes.c_int32
        lib.clsm3_idx_query.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
        lib.clsm3_idx_query.restype = ctypes.c_int64
        lib.clsm3_idx_live_event_count.argtypes = [ctypes.c_void_p]
        lib.clsm3_idx_live_event_count.restype = ctypes.c_int64
        lib.clsm3_idx_event_count.argtypes = [ctypes.c_void_p]
        lib.clsm3_idx_event_count.restype = ctypes.c_int64
        lib.clsm3_idx_bytes.argtypes = [ctypes.c_void_p]
        lib.clsm3_idx_bytes.restype = ctypes.c_int64

        lib.clsm3_engine_create.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]
        lib.clsm3_engine_create.restype = ctypes.c_void_p
        lib.clsm3_engine_shutdown.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.clsm3_engine_shutdown.restype = None
        lib.clsm3_engine_destroy.argtypes = [ctypes.c_void_p]
        lib.clsm3_engine_destroy.restype = None
        lib.clsm3_engine_set_cancel.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.clsm3_engine_set_cancel.restype = None

        lib.clsm3_mirror_sync_only.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double), ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ]
        lib.clsm3_mirror_sync_only.restype = ctypes.c_int32

        lib.clsm3_mirror_sync_batch_and_submit.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double), ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_int32,
        ]
        lib.clsm3_mirror_sync_batch_and_submit.restype = ctypes.c_int64

        lib.clsm3_mirror_contains_eid.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64]
        lib.clsm3_mirror_contains_eid.restype = ctypes.c_int32

        lib.clsm3_engine_wait_completed.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.clsm3_engine_wait_completed.restype = ctypes.c_void_p
        lib.clsm3_comp_meta.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.clsm3_comp_meta.restype = None
        lib.clsm3_comp_extract.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.clsm3_comp_extract.restype = None
        lib.clsm3_comp_destroy.argtypes = [ctypes.c_void_p]
        lib.clsm3_comp_destroy.restype = None

        _LIB_CACHE = lib
        return lib


class SafeNativeDominanceStatIndex:
    """Bound-FFI, zero-FFI-count-cached, O(1)-accounted C++17 drop-in for `_DominanceStatIndex`."""

    __slots__ = (
        "_lib", "_ptr", "block_size", "_live_count_cache",
        "_c_add", "_c_add_rect", "_c_query", "_c_remove_eid",
    )

    def __init__(self, block_size: int = 256, raw_ptr: Optional[int] = None) -> None:
        lib = build_and_load_native_v3_lib()
        self._lib = lib
        self._c_add = lib.clsm3_idx_add
        self._c_add_rect = lib.clsm3_idx_add_rect
        self._c_query = lib.clsm3_idx_query
        self._c_remove_eid = lib.clsm3_idx_remove_eid
        self.block_size = int(block_size)
        if raw_ptr is not None:
            self._ptr = raw_ptr
            self._live_count_cache = int(lib.clsm3_idx_live_event_count(self._ptr))
        else:
            self._ptr = lib.clsm3_idx_create(self.block_size)
            self._live_count_cache = 0

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._ptr = None
            try:
                self._lib.clsm3_idx_destroy(ptr)
            except Exception:
                pass

    def close(self) -> None:
        if self._ptr:
            ptr = self._ptr
            self._ptr = None
            self._lib.clsm3_idx_destroy(ptr)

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
        n_est = int(self._lib.clsm3_idx_eid_event_count(self._ptr, int(eid)))
        if n_est <= 0:
            return []
        cap = n_est + 4
        out_tx = (ctypes.c_double * cap)()
        out_v = (ctypes.c_double * cap)()
        out_d = (ctypes.c_int32 * cap)()
        n_got = int(self._lib.clsm3_idx_detach_eid(self._ptr, int(eid), out_tx, out_v, out_d, cap))
        return [(out_tx[i], out_v[i], int(out_d[i])) for i in range(min(n_got, cap))]

    def query(self, v_q: float, t_q: float) -> int:
        return self._c_query(self._ptr, v_q, t_q)

    def live_event_count(self) -> int:
        return self._live_count_cache

    def event_count(self) -> int:
        return int(self._lib.clsm3_idx_event_count(self._ptr))

    def native_bytes(self) -> int:
        return int(self._lib.clsm3_idx_bytes(self._ptr)) if self._ptr else 0


class NativeSafeAsyncRebalanceStore(AsyncRebalanceSnapshotStore):
    """R14 Deletion-Lifecycle-Safe & Synchronized Native C++17 GIL-Free Async Rebalancer."""

    def __init__(
        self,
        worker_cpus: Optional[List[int]] = None,
        fg_queue_depth_fn: Optional[Callable[[], int]] = None,
        dispatch_yield_ms: float = 0.25,
        **kwargs,
    ) -> None:
        self._lib = build_and_load_native_v3_lib()
        self._worker_cpus = list(worker_cpus) if worker_cpus else []
        self._fg_queue_depth_fn = fg_queue_depth_fn
        self._dispatch_yield_s = max(0.0, float(dispatch_yield_ms) / 1000.0)

        # Term/tenant interning + global refcount for safe orphan-term dictionary scrubbing
        self._tenant_to_id: Dict[str, int] = {}
        self._id_to_tenant: List[str] = []
        self._term_to_id: Dict[str, int] = {}
        self._id_to_term: List[Optional[str]] = []
        self._term_refcount: Dict[str, int] = defaultdict(int)
        self._term_retained_refcount: Dict[str, int] = defaultdict(int)

        # Lazy mirror buffers (protected by self._lock in Python, synced under C++ mirror_mtx)
        self._dirty_eids: Dict[str, Set[int]] = defaultdict(set)
        self._new_term_eids: Dict[str, List[Tuple[int, Tuple[int, ...]]]] = defaultdict(list)
        self._erased_eid_terms: Dict[str, List[Tuple[int, Tuple[int, ...]]]] = defaultdict(list)

        # Monotonic tombstone generation & per-tenant ordered delivery sequencing
        self._tenant_tombstone_gen: Dict[str, int] = defaultdict(int)
        self._tenant_capture_seq: Dict[str, int] = defaultdict(int)
        self._in_flight_delivery_seqs: Dict[str, Set[int]] = defaultdict(set)
        self._delivery_cond = threading.Condition()
        self._last_erase_meta: Dict[Tuple[str, int], Tuple[str, int, int, int]] = {}  # (t,eid)->(mode,gen,orphans,cap_seq)
        self._in_flight_job_gen: Dict[str, int] = {}

        # Native engine FFI lifetime pin (prevents destroy while external FFI call is active!)
        self._ffi_cond = threading.Condition()
        self._ffi_active = 0
        self._ffi_closing = False

        # Coalescing non-blocking dispatch queue
        self._dispatch_order: Deque[str] = deque()
        self._dispatch_meta: Dict[str, Tuple[int, float, int]] = {}
        self._job_meta: Dict[int, Tuple[str, float, Dict[str, float]]] = {}
        self._tenant_in_flight: Set[str] = set()
        self._shutdown_flag = False

        if self._worker_cpus:
            arr = (ctypes.c_int32 * len(self._worker_cpus))(*self._worker_cpus)
            self._native_eng = self._lib.clsm3_engine_create(arr, len(self._worker_cpus))
        else:
            self._native_eng = self._lib.clsm3_engine_create(None, 0)

        # Pre-initialize telemetry_mode before super().__init__ so durable _recover() succeeds cleanly
        self.telemetry_mode = str(kwargs.get("telemetry_mode", "cumulative"))
        self._win_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._exp_score: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._exp_last_step: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._exp_step: Dict[str, int] = defaultdict(int)
        self._decay_lambda = 0.5 ** (1.0 / max(1.0, float(kwargs.get("half_life", 10.0))))

        super().__init__(bg_pace_ms=0.0, **kwargs)
        # Re-populate dirty mirror state if _recover() loaded durable records from disk
        if self._evidence:
            for eid, ev in self._evidence.items():
                if eid in self._purged_eids:
                    continue
                t_name = ev.tenant
                self._dirty_eids[t_name].add(eid)
                tids = []
                for w in ev.term_counts.keys():
                    tids.append(self._intern_term_locked(w))
                    self._term_refcount[w] += 1
                self._new_term_eids[t_name].append((eid, tuple(tids)))
        self.async_stats["worker_wall_ms"] = 0.0
        self.async_stats["worker_cpu_ms"] = 0.0
        self.async_stats["native_snap_bytes_total"] = 0
        self.async_stats["native_peak_transient_events"] = 0
        self.async_stats["native_peak_transient_bytes"] = 0
        self.async_stats["coalesced_dedups"] = 0
        self.async_stats["max_live_events_observed"] = 0
        self.async_stats["max_total_events_with_transient"] = 0
        self.async_stats["mirror_batch_calls"] = 0
        self.async_stats["orphan_terms_scrubbed"] = 0
        self.async_stats["mirror_postings_scrubbed"] = 0

        self._disp_thread = threading.Thread(
            target=self._dispatch_loop, name="chronolsm-native-v3-dispatch", daemon=True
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
            pre_open_eids = [r.eid for r in pre_rects if r.tx_to == INF] if pre_rects else ()
            ev = super().write(
                tenant, entity_key, text,
                valid_from=valid_from, valid_to=valid_to, tx_time=tx_time, embedding=embedding,
            )
            d_set = self._dirty_eids[tenant]
            for aeid in pre_open_eids:
                d_set.add(aeid)
            d_set.add(ev.eid)
            tids = []
            for w in ev.term_counts.keys():
                tids.append(self._intern_term_locked(w))
                self._term_refcount[w] += 1
            self._new_term_eids[tenant].append((ev.eid, tuple(tids)))
            return ev

    def erase(self, tenant: str, eid: int, mode: str = "purge_all") -> Dict[str, int]:
        with self._lock:
            ev_obj = self._evidence.get(eid)
            terms = tuple(ev_obj.term_counts.keys()) if ev_obj is not None else ()
            tids = tuple(self._term_to_id[w] for w in terms if w in self._term_to_id)
            res = super().erase(tenant, eid, mode=mode)

            self._tenant_tombstone_gen[tenant] += 1
            gen = self._tenant_tombstone_gen[tenant]
            self._dirty_eids[tenant].add(eid)
            self._erased_eid_terms[tenant].append((eid, tids))

            # Scoped term-dictionary & telemetry scrubbing
            orphans_scrubbed = 0
            for w in terms:
                if mode == "retain_agg":
                    self._term_retained_refcount[w] += 1
                self._term_refcount[w] = max(0, self._term_refcount.get(w, 0) - 1)
                if mode == "purge_all" and self._term_refcount[w] == 0 and self._term_retained_refcount.get(w, 0) == 0:
                    # Scrub orphaned single-doc / fully-purged term from Python dictionary & telemetry!
                    old_tid = self._term_to_id.pop(w, None)
                    if old_tid is not None and 0 <= old_tid < len(self._id_to_term):
                        self._id_to_term[old_tid] = None
                    self._term_refcount.pop(w, None)
                    self._term_q_freq[tenant].pop(w, None)
                    self._term_u_freq[tenant].pop(w, None)
                    if hasattr(self, "_win_counts"):
                        self._win_counts[tenant].pop(w, None)
                    if hasattr(self, "_exp_score"):
                        self._exp_score[tenant].pop(w, None)
                        self._exp_last_step[tenant].pop(w, None)
                    orphans_scrubbed += 1
            self.async_stats["orphan_terms_scrubbed"] += orphans_scrubbed
            self._last_erase_meta[(tenant, eid)] = (mode, gen, orphans_scrubbed, self._tenant_capture_seq[tenant])
            return res

    def _pin_native_eng(self) -> Optional[int]:
        with self._ffi_cond:
            if self._ffi_closing or self._native_eng is None:
                return None
            self._ffi_active += 1
            return self._native_eng

    def _unpin_native_eng(self) -> None:
        with self._ffi_cond:
            self._ffi_active -= 1
            if self._ffi_active == 0:
                self._ffi_cond.notify_all()

    def _register_delivery_seq(self, tenant: str, seq: int) -> None:
        with self._delivery_cond:
            self._in_flight_delivery_seqs[tenant].add(seq)

    def _wait_delivery_turn(self, tenant: str, seq: int, timeout_s: Optional[float] = None) -> bool:
        """Wait until all earlier captured mirror batches for `tenant` (< seq) have finished."""
        deadline = None if timeout_s is None else (time.perf_counter() + timeout_s)
        with self._delivery_cond:
            while any(s < seq for s in self._in_flight_delivery_seqs[tenant]):
                if self._ffi_closing:
                    return False
                if deadline is not None:
                    rem = deadline - time.perf_counter()
                    if rem <= 0.0:
                        return False
                    self._delivery_cond.wait(timeout=min(0.01, rem))
                else:
                    self._delivery_cond.wait(timeout=0.01)
            return True

    def _mark_delivered(self, tenant: str, seq: int) -> None:
        with self._delivery_cond:
            self._in_flight_delivery_seqs[tenant].discard(seq)
            self._delivery_cond.notify_all()

    def _pack_mirror_delta(
        self,
        dirty_snaps: List[Tuple[int, Tuple[Tuple[float, float, float, float], ...]]],
        new_snaps: List[Tuple[int, Tuple[int, ...]]],
        erased_snaps: List[Tuple[int, Tuple[int, ...]]],
    ) -> Tuple[Any, ...]:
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

        n_er = len(erased_snaps)
        e_eids_arr = (ctypes.c_int64 * max(1, n_er))()
        e_toffs_arr = (ctypes.c_int32 * (n_er + 1))()
        flat_er_tids: List[int] = []
        e_cursor = 0
        for i, (eid, tids) in enumerate(erased_snaps):
            e_eids_arr[i] = eid
            e_toffs_arr[i] = e_cursor
            flat_er_tids.extend(tids)
            e_cursor += len(tids)
        e_toffs_arr[n_er] = e_cursor
        e_tids_arr = (ctypes.c_int32 * max(1, len(flat_er_tids)))(*flat_er_tids) if flat_er_tids else (ctypes.c_int32 * 1)()

        return (
            d_eids_arr, d_offs_arr, d_rects_arr, n_d,
            n_eids_arr, n_toffs_arr, n_tids_arr, n_new,
            e_eids_arr, e_toffs_arr, e_tids_arr, n_er,
        )

    def flush_mirror(self, tenants: Optional[Iterable[str]] = None, timeout_s: Optional[float] = None) -> int:
        """Thread-safe, per-tenant ordered synchronized mirror sync + erase scrub."""
        total_scrubbed = 0
        with self._lock:
            t_list = list(tenants) if tenants is not None else list(
                set(self._dirty_eids.keys()) | set(self._new_term_eids.keys()) | set(self._erased_eid_terms.keys())
            )
        for tenant in t_list:
            with self._lock:
                if self._ffi_closing or self._native_eng is None:
                    break
                dirty_list = list(self._dirty_eids.pop(tenant, ()))
                new_list = self._new_term_eids.pop(tenant, [])
                erased_list = self._erased_eid_terms.pop(tenant, [])
                if not dirty_list and not new_list and not erased_list:
                    continue
                t_id = self._intern_tenant_locked(tenant)
                self._tenant_capture_seq[tenant] += 1
                seq = self._tenant_capture_seq[tenant]
                self._register_delivery_seq(tenant, seq)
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
            try:
                packed = self._pack_mirror_delta(dirty_snaps, new_list, erased_list)
                self._wait_delivery_turn(tenant, seq, timeout_s=timeout_s)
                eng = self._pin_native_eng()
                if eng is not None:
                    try:
                        scrubbed = int(self._lib.clsm3_mirror_sync_only(eng, t_id, seq, *packed))
                        total_scrubbed += scrubbed
                        with self._lock:
                            self.async_stats["mirror_postings_scrubbed"] += scrubbed
                    finally:
                        self._unpin_native_eng()
            finally:
                self._mark_delivered(tenant, seq)
        return total_scrubbed

    def retire_erasure(self, tenant: str, eid: int, timeout_s: float = 5.0) -> Dict[str, Any]:
        """Explicit erasure retirement acknowledgment barrier.

        Guarantees NO `retired=True` ack before:
          1. All earlier captured mirror delivery batches for `tenant` (1..req_seq) have delivered;
          2. The erase scrub itself has been delivered to C++ (`mirror_contains_eid == 0`);
          3. All in-flight background candidate jobs captured prior to `erase_gen` have retired.
        """
        deadline = time.perf_counter() + timeout_s
        with self._lock:
            mode, req_gen, orphans, _ = self._last_erase_meta.get(
                (tenant, eid), ("unknown", self._tenant_tombstone_gen[tenant], 0, self._tenant_capture_seq[tenant])
            )
        rem0 = max(0.01, deadline - time.perf_counter())
        scrubbed = self.flush_mirror([tenant], timeout_s=rem0)

        with self._lock:
            req_seq = self._tenant_capture_seq[tenant]
            t_id = self._tenant_to_id.get(tenant)

        # 1. Wait until ALL earlier delivery batches (<= req_seq) have finished delivering!
        with self._delivery_cond:
            while any(s <= req_seq for s in self._in_flight_delivery_seqs[tenant]):
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    return {
                        "retired": False, "reason": "prior_delivery_in_flight",
                        "mode": mode, "erase_gen": req_gen,
                        "scrubbed_mirror_postings": scrubbed, "orphan_terms_scrubbed": orphans,
                    }
                self._delivery_cond.wait(timeout=min(0.01, rem))

        # 2. Wait until ALL in-flight candidate jobs captured prior to `req_gen` have retired!
        with self._idle_cond:
            while tenant in self._tenant_in_flight and self._in_flight_job_gen.get(tenant, req_gen) < req_gen:
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    return {
                        "retired": False, "reason": "prior_candidate_job_in_flight",
                        "mode": mode, "erase_gen": req_gen,
                        "scrubbed_mirror_postings": scrubbed, "orphan_terms_scrubbed": orphans,
                    }
                self._idle_cond.wait(timeout=min(0.01, rem))

        # 3. Verify C++ mirror contains 0 residual references to `eid`
        still_in_mirror = 0
        eng = self._pin_native_eng()
        if eng is not None and t_id is not None:
            try:
                still_in_mirror = int(self._lib.clsm3_mirror_contains_eid(eng, t_id, eid))
            finally:
                self._unpin_native_eng()
        return {
            "retired": (still_in_mirror == 0),
            "mode": mode,
            "erase_gen": req_gen,
            "scrubbed_mirror_postings": scrubbed,
            "orphan_terms_scrubbed": orphans,
            "mirror_residual_code": still_in_mirror,
        }

    def schedule_async_rebalance(self, tenants: Iterable[str], budget_events: int) -> int:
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

    def _capture_tenant_batch_locked(
        self, tenant: str, budget_events: int, t_trigger: float, retry_num: int
    ) -> Optional[Tuple[Any, ...]]:
        if self._cancel_event.is_set() or self._shutdown_flag or self._native_eng is None:
            return None
        ts0 = time.perf_counter()
        t_id = self._intern_tenant_locked(tenant)
        tgen = self._tenant_tombstone_gen[tenant]

        dirty_list = list(self._dirty_eids.pop(tenant, ()))
        new_list = self._new_term_eids.pop(tenant, [])
        erased_list = self._erased_eid_terms.pop(tenant, [])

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
        self._tenant_capture_seq[tenant] += 1
        seq = self._tenant_capture_seq[tenant]
        self._register_delivery_seq(tenant, seq)
        start_epoch = self._tenant_epoch[tenant]
        self._delta_recording[tenant] = True
        self._delta_log[tenant].clear()
        self._job_meta[jid] = (tenant, t_trigger, eff_q)
        self._tenant_in_flight.add(tenant)
        self._in_flight_job_gen[tenant] = tgen
        self._in_flight_jobs += 1
        self.async_stats["snap_lock_ms"] += (time.perf_counter() - ts0) * 1000.0

        return (
            jid, tenant, t_id, start_epoch, seq, int(budget_events), int(self.block_size), int(retry_num),
            dirty_snaps, new_list, erased_list, cand_snaps,
        )

    def _pack_and_submit_offlock(self, captured: Tuple[Any, ...]) -> None:
        (
            jid, tenant, t_id, start_epoch, seq, budget_events, bs, retry_num,
            dirty_snaps, new_list, erased_list, cand_snaps,
        ) = captured
        packed = self._pack_mirror_delta(dirty_snaps, new_list, erased_list)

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

        # Wait for all earlier capture batches for `tenant` to deliver in strict order
        self._wait_delivery_turn(tenant, seq, timeout_s=None)
        snap_bytes = 0
        eng = self._pin_native_eng()
        if eng is not None:
            try:
                snap_bytes = int(self._lib.clsm3_mirror_sync_batch_and_submit(
                    eng, jid, t_id, start_epoch, seq, budget_events, bs, retry_num,
                    *packed, c_tids, c_ranks, c_fq, c_fu, c_prom, n_c,
                ))
            finally:
                self._unpin_native_eng()
        self._mark_delivered(tenant, seq)
        with self._idle_cond:
            self.async_stats["native_snap_bytes_total"] += snap_bytes
            self.async_stats["mirror_batch_calls"] += 1
            if snap_bytes <= 0:
                self._job_meta.pop(jid, None)
                self._delta_recording[tenant] = False
                self._delta_log[tenant].clear()
                self._tenant_in_flight.discard(tenant)
                self._in_flight_job_gen.pop(tenant, None)
                self._in_flight_jobs = max(0, self._in_flight_jobs - 1)
                self._idle_cond.notify_all()

    def _dispatch_loop(self) -> None:
        while True:
            captured = None
            more_pending = False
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
                        more_pending = bool(self._dispatch_order)
                        break
                    self._idle_cond.wait(timeout=0.02)
                if captured is None and self._shutdown_flag and (self._cancel_event.is_set() or not self._dispatch_order):
                    break
            if captured is not None:
                self._pack_and_submit_offlock(captured)
                if more_pending and self._dispatch_yield_s > 0.0 and not self._cancel_event.is_set():
                    time.sleep(self._dispatch_yield_s)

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
            eng_c = self._pin_native_eng()
            if eng_c is not None:
                try:
                    self._lib.clsm3_engine_set_cancel(eng_c, 1)
                finally:
                    self._unpin_native_eng()

        with self._idle_cond:
            self._shutdown_flag = True
            if not drain:
                self._dispatch_order.clear()
                self._dispatch_meta.clear()
            self._idle_cond.notify_all()
        with self._delivery_cond:
            self._delivery_cond.notify_all()

        # Full termination join of dispatcher, C++ worker thread, and commit listener
        self._disp_thread.join()
        eng_s = self._pin_native_eng()
        if eng_s is not None:
            try:
                self._lib.clsm3_engine_shutdown(eng_s, 1 if drain else 0)
            finally:
                self._unpin_native_eng()
        self._bg_thread.join()

        # Pin barrier: block new external FFI calls and wait until ALL active FFI calls exit before destroy!
        with self._ffi_cond:
            self._ffi_closing = True
            with self._delivery_cond:
                self._delivery_cond.notify_all()
            while self._ffi_active > 0:
                self._ffi_cond.wait(timeout=0.02)
            eng = self._native_eng
            self._native_eng = None
        if eng:
            self._lib.clsm3_engine_destroy(eng)
        return drain_ms

    def _bg_worker_loop(self) -> None:
        jid_c = ctypes.c_int64()
        tid_c = ctypes.c_int32()
        ep_c = ctypes.c_int64()
        tgen_c = ctypes.c_int64()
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
            eng = self._native_eng
            if eng is None:
                break
            comp_ptr = self._lib.clsm3_engine_wait_completed(eng, 20)
            if not comp_ptr:
                if self._shutdown_flag:
                    break
                continue

            try:
                self._lib.clsm3_comp_meta(
                    comp_ptr,
                    ctypes.byref(jid_c), ctypes.byref(tid_c), ctypes.byref(ep_c),
                    ctypes.byref(tgen_c), ctypes.byref(bud_c), ctypes.byref(ret_c),
                    ctypes.byref(can_c), ctypes.byref(w_ms_c), ctypes.byref(c_ms_c),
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
                self._lib.clsm3_comp_extract(comp_ptr, ch_arr, bu_tids, bu_ptrs)
            finally:
                self._lib.clsm3_comp_destroy(comp_ptr)

            built_new_by_tid: Dict[int, SafeNativeDominanceStatIndex] = {}
            for i in range(n_bu):
                if bu_ptrs[i]:
                    built_new_by_tid[int(bu_tids[i])] = SafeNativeDominanceStatIndex(
                        block_size=self.block_size, raw_ptr=bu_ptrs[i]
                    )

            meta = self._job_meta.get(jid)
            if self._test_hook_after_build is not None and meta is not None:
                self._test_hook_after_build(meta[0], start_epoch)

            tc0 = time.perf_counter()
            re_submitted = False
            to_close_outside_lock: List[SafeNativeDominanceStatIndex] = []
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
                            self._in_flight_job_gen.pop(tenant, None)
                            self._in_flight_jobs = max(0, self._in_flight_jobs - 1)
                            if tenant not in self._dispatch_meta:
                                self._dispatch_order.append(tenant)
                                self._dispatch_meta[tenant] = (budget, time.perf_counter(), retry_num + 1)
                            re_submitted = True
                            continue
                        continue

                    # Skip any term whose dictionary slot was scrubbed by purge_all while in flight!
                    chosen_terms: List[str] = []
                    for i in range(n_ch):
                        w_str = self._id_to_term[int(ch_arr[i])]
                        if w_str is not None:
                            chosen_terms.append(w_str)

                    built_new: Dict[str, SafeNativeDominanceStatIndex] = {}
                    for tid_i, idx_obj in built_new_by_tid.items():
                        w_str = self._id_to_term[tid_i]
                        if w_str is not None:
                            built_new[w_str] = idx_obj
                        else:
                            to_close_outside_lock.append(idx_obj)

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
                        if isinstance(old_obj, SafeNativeDominanceStatIndex) and id(old_obj) not in kept_ptrs:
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
                            self._in_flight_job_gen.pop(tenant, None)
                            self._in_flight_jobs = max(0, self._in_flight_jobs - 1)
                    self.async_stats["commit_lock_ms"] += (time.perf_counter() - tc0) * 1000.0
                    self._idle_cond.notify_all()

            for idx_obj in to_close_outside_lock:
                idx_obj.close()

    def native_memory_stats(self) -> Dict[str, int]:
        """Separate accounting for stats indexes, mirror buffers, and transient snapshots."""
        s_live = int(self._lib.clsm3_stats_live_bytes())
        s_peak = int(self._lib.clsm3_stats_peak_bytes())
        m_live = int(self._lib.clsm3_mirror_live_bytes())
        m_peak = int(self._lib.clsm3_mirror_peak_bytes())
        t_live = int(self._lib.clsm3_snap_live_bytes())
        t_peak = int(self._lib.clsm3_snap_peak_bytes())
        return {
            "stats_live_bytes": s_live,
            "stats_peak_bytes": s_peak,
            "mirror_live_bytes": m_live,
            "mirror_peak_bytes": m_peak,
            "snap_live_bytes": t_live,
            "snap_peak_bytes": t_peak,
            "live_native_bytes": s_live + m_live + t_live,
            "peak_native_bytes": s_peak + m_peak + t_peak,
        }
