#!/usr/bin/env python3
"""Isolated Round 15 Watermark-Fenced Tombstone GC & Zero-Loop-Write Native C++17 Rebalancer.

IMPORTANT PROVENANCE NOTE:
  Isolated subclass of `AsyncRebalanceSnapshotStore` (preserving frozen
  `chrono_lsm/snapshot_engine.py` and all R1-R14 code/results completely untouched).

Key R15 Upgrades (Profile-Driven 4k/s Optimization + O(live) Churn Memory Scaling):
  1. Zero-Term-Loop Foreground `write()`:
     - Eliminates R14's per-term `_intern_term_locked` + `_term_refcount` loop on foreground
       `write()`, restoring foreground update latency to match `Static-Budget 15%`.
     - Term interning, refcount maintenance, and orphan-term scrubbing run in batch during
       capture/flush/retire (preserving 100% deterministic `purge_all` vs. `retain_agg` contracts).
  2. Watermark-Fenced Tombstone & Metadata Reclamation (`gc_tombstones()`):
     - Computes exact safe quiescent watermark:
         W_safe(t) = min(min{s-1 : s in in_flight_deliveries(t)},
                         min{s_job-1 : j in in_flight_jobs(t)},
                         max_delivered_seq(t))
     - Advances C++ `gc_watermark_seq = W_safe` to compact `erased_eids_seq` and `eid_last_seq`
       to 0 in steady state, while generation-fencing rejects any late batch with `seq <= W_safe`.
     - Prunes Python `_last_erase_meta` entries with `erase_seq <= W_safe` and recycles
       quarantined orphan `term_id` slots into `_free_term_ids` so `_id_to_term` and
       `_term_to_id` remain strictly O(|live_unique_terms|) under 10^5+ unique-term churn!
  3. Zero-Copy `array.array` + `from_buffer()` Packing & O(1) C++ Posting Sets:
     - Uses `array.array('q'/'i'/'d')` with `ctypes.from_buffer` instead of Python tuple unpacking.
     - C++ `std::unordered_set<int64_t>` gives O(1) erase scrubbing and eliminates `posted_eids`.
"""
from __future__ import annotations

import array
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
_CPP_SRC = _THIS_DIR / "chronolsm_native_rebal_v4.cpp"
_LIB_EXT = ".dylib" if sys.platform == "darwin" else ".so"
_LIB_PATH = _THIS_DIR / f"libchronolsm_native_v4_{sys.platform}_{os.uname().machine}{_LIB_EXT}"
_LIB_CACHE: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.Lock()


def build_and_load_native_v4_lib(force_rebuild: bool = False) -> ctypes.CDLL:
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
            "clsm4_stats_live_bytes", "clsm4_stats_peak_bytes",
            "clsm4_mirror_live_bytes", "clsm4_mirror_peak_bytes",
            "clsm4_snap_live_bytes", "clsm4_snap_peak_bytes",
        ):
            getattr(lib, fn).argtypes = []
            getattr(lib, fn).restype = ctypes.c_int64
        lib.clsm4_reset_peak_bytes.argtypes = []
        lib.clsm4_reset_peak_bytes.restype = None

        lib.clsm4_idx_create.argtypes = [ctypes.c_int32]
        lib.clsm4_idx_create.restype = ctypes.c_void_p
        lib.clsm4_idx_destroy.argtypes = [ctypes.c_void_p]
        lib.clsm4_idx_destroy.restype = None
        lib.clsm4_idx_add.argtypes = [
            ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_int32, ctypes.c_int64
        ]
        lib.clsm4_idx_add.restype = None
        lib.clsm4_idx_add_rect.argtypes = [
            ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_int32, ctypes.c_int64,
        ]
        lib.clsm4_idx_add_rect.restype = None
        lib.clsm4_idx_remove_eid.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        lib.clsm4_idx_remove_eid.restype = ctypes.c_int32
        lib.clsm4_idx_eid_event_count.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        lib.clsm4_idx_eid_event_count.restype = ctypes.c_int32
        lib.clsm4_idx_detach_eid.argtypes = [
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ]
        lib.clsm4_idx_detach_eid.restype = ctypes.c_int32
        lib.clsm4_idx_query.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
        lib.clsm4_idx_query.restype = ctypes.c_int64
        lib.clsm4_idx_live_event_count.argtypes = [ctypes.c_void_p]
        lib.clsm4_idx_live_event_count.restype = ctypes.c_int64
        lib.clsm4_idx_event_count.argtypes = [ctypes.c_void_p]
        lib.clsm4_idx_event_count.restype = ctypes.c_int64
        lib.clsm4_idx_bytes.argtypes = [ctypes.c_void_p]
        lib.clsm4_idx_bytes.restype = ctypes.c_int64

        lib.clsm4_engine_create.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]
        lib.clsm4_engine_create.restype = ctypes.c_void_p
        lib.clsm4_engine_shutdown.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.clsm4_engine_shutdown.restype = None
        lib.clsm4_engine_destroy.argtypes = [ctypes.c_void_p]
        lib.clsm4_engine_destroy.restype = None
        lib.clsm4_engine_set_cancel.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.clsm4_engine_set_cancel.restype = None

        lib.clsm4_mirror_sync_only.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double), ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ]
        lib.clsm4_mirror_sync_only.restype = ctypes.c_int32

        lib.clsm4_mirror_gc_watermark.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64]
        lib.clsm4_mirror_gc_watermark.restype = ctypes.c_int32

        lib.clsm4_mirror_sync_batch_and_submit.argtypes = [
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
        lib.clsm4_mirror_sync_batch_and_submit.restype = ctypes.c_int64

        lib.clsm4_mirror_contains_eid.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64]
        lib.clsm4_mirror_contains_eid.restype = ctypes.c_int32

        lib.clsm4_mirror_stats.argtypes = [
            ctypes.c_void_p, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.clsm4_mirror_stats.restype = None

        lib.clsm4_engine_wait_completed.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.clsm4_engine_wait_completed.restype = ctypes.c_void_p
        lib.clsm4_comp_meta.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.clsm4_comp_meta.restype = None
        lib.clsm4_comp_extract.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.clsm4_comp_extract.restype = None
        lib.clsm4_comp_destroy.argtypes = [ctypes.c_void_p]
        lib.clsm4_comp_destroy.restype = None

        _LIB_CACHE = lib
        return lib


class CompactNativeDominanceStatIndex:
    """Bound-FFI, zero-FFI-count-cached, O(1)-accounted C++17 drop-in for `_DominanceStatIndex`."""

    __slots__ = (
        "_lib", "_ptr", "block_size", "_live_count_cache",
        "_c_add", "_c_add_rect", "_c_query", "_c_remove_eid",
    )

    def __init__(self, block_size: int = 256, raw_ptr: Optional[int] = None) -> None:
        lib = build_and_load_native_v4_lib()
        self._lib = lib
        self._c_add = lib.clsm4_idx_add
        self._c_add_rect = lib.clsm4_idx_add_rect
        self._c_query = lib.clsm4_idx_query
        self._c_remove_eid = lib.clsm4_idx_remove_eid
        self.block_size = int(block_size)
        if raw_ptr is not None:
            self._ptr = raw_ptr
            self._live_count_cache = int(lib.clsm4_idx_live_event_count(self._ptr))
        else:
            self._ptr = lib.clsm4_idx_create(self.block_size)
            self._live_count_cache = 0

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._ptr = None
            try:
                self._lib.clsm4_idx_destroy(ptr)
            except Exception:
                pass

    def close(self) -> None:
        if self._ptr:
            ptr = self._ptr
            self._ptr = None
            self._lib.clsm4_idx_destroy(ptr)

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
        n_est = int(self._lib.clsm4_idx_eid_event_count(self._ptr, int(eid)))
        if n_est <= 0:
            return []
        cap = n_est + 4
        out_tx = (ctypes.c_double * cap)()
        out_v = (ctypes.c_double * cap)()
        out_d = (ctypes.c_int32 * cap)()
        n_got = int(self._lib.clsm4_idx_detach_eid(self._ptr, int(eid), out_tx, out_v, out_d, cap))
        return [(out_tx[i], out_v[i], int(out_d[i])) for i in range(min(n_got, cap))]

    def query(self, v_q: float, t_q: float) -> int:
        return self._c_query(self._ptr, v_q, t_q)

    def live_event_count(self) -> int:
        return self._live_count_cache

    def event_count(self) -> int:
        return int(self._lib.clsm4_idx_event_count(self._ptr))

    def native_bytes(self) -> int:
        return int(self._lib.clsm4_idx_bytes(self._ptr)) if self._ptr else 0


class NativeCompactAsyncRebalanceStore(AsyncRebalanceSnapshotStore):
    """R15 Watermark-Fenced Tombstone GC & Zero-Loop-Write Native C++17 Async Rebalancer."""

    def __init__(
        self,
        worker_cpus: Optional[List[int]] = None,
        fg_queue_depth_fn: Optional[Callable[[], int]] = None,
        auto_gc_interval: int = 16,
        **kwargs,
    ) -> None:
        self._lib = build_and_load_native_v4_lib()
        self._worker_cpus = list(worker_cpus) if worker_cpus else []
        self._fg_queue_depth_fn = fg_queue_depth_fn
        self._auto_gc_interval = max(1, int(auto_gc_interval))

        # Bounded term dictionary with watermark-fenced free-list slot reuse!
        self._tenant_to_id: Dict[str, int] = {}
        self._id_to_tenant: List[str] = []
        self._term_to_id: Dict[str, int] = {}
        self._id_to_term: List[Optional[str]] = []
        self._free_term_ids: List[int] = []
        self._quarantined_tids: Deque[Tuple[int, Dict[str, int]]] = deque()  # (tid, {tenant: seq_at_quarantine})
        self._term_refcount: Dict[str, int] = defaultdict(int)
        self._term_retained_refcount: Dict[str, int] = defaultdict(int)

        # Zero-loop foreground lazy buffers (stores raw term_counts ref, interned in batch!)
        self._dirty_eids: Dict[str, Set[int]] = defaultdict(set)
        self._new_term_eids: Dict[str, List[Tuple[int, Any]]] = defaultdict(list)
        self._erased_eid_terms: Dict[str, List[Tuple[int, str, Tuple[str, ...]]]] = defaultdict(list)

        # Per-tenant monotonic delivery sequencing & watermark GC bookkeeping
        self._tenant_tombstone_gen: Dict[str, int] = defaultdict(int)
        self._tenant_capture_seq: Dict[str, int] = defaultdict(int)
        self._tenant_max_delivered_seq: Dict[str, int] = defaultdict(int)
        self._in_flight_delivery_seqs: Dict[str, Set[int]] = defaultdict(set)
        self._delivery_cond = threading.Condition()
        self._last_erase_meta: Dict[Tuple[str, int], Tuple[str, int, int]] = {}  # (t,eid)->(mode,gen,seq)
        self._in_flight_job_seq: Dict[str, int] = {}
        self._in_flight_job_gen: Dict[str, int] = {}

        # Native engine FFI lifetime pin
        self._ffi_cond = threading.Condition()
        self._ffi_active = 0
        self._ffi_closing = False

        # Coalescing non-blocking dispatch queue
        self._dispatch_order: Deque[str] = deque()
        self._dispatch_meta: Dict[str, Tuple[int, float, int]] = {}
        self._job_meta: Dict[int, Tuple[str, float, Dict[str, float]]] = {}
        self._tenant_in_flight: Set[str] = set()
        self._shutdown_flag = False
        self._gc_ops_since = 0

        if self._worker_cpus:
            arr = (ctypes.c_int32 * len(self._worker_cpus))(*self._worker_cpus)
            self._native_eng = self._lib.clsm4_engine_create(arr, len(self._worker_cpus))
        else:
            self._native_eng = self._lib.clsm4_engine_create(None, 0)

        # Pre-initialize telemetry_mode before super().__init__ so durable _recover() succeeds cleanly
        self.telemetry_mode = str(kwargs.get("telemetry_mode", "cumulative"))
        self._win_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._exp_score: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._exp_last_step: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._exp_step: Dict[str, int] = defaultdict(int)
        self._decay_lambda = 0.5 ** (1.0 / max(1.0, float(kwargs.get("half_life", 10.0))))

        super().__init__(bg_pace_ms=0.0, **kwargs)
        if self._evidence:
            for eid, ev in self._evidence.items():
                if eid in self._purged_eids:
                    continue
                self._dirty_eids[ev.tenant].add(eid)
                self._new_term_eids[ev.tenant].append((eid, ev.term_counts))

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
        self.async_stats["tombstones_compacted"] = 0
        self.async_stats["term_slots_reused"] = 0

        self._disp_thread = threading.Thread(
            target=self._dispatch_loop, name="chronolsm-native-v4-dispatch", daemon=True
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
        if tid is not None:
            return tid
        if self._free_term_ids:
            tid = self._free_term_ids.pop()
            self._id_to_term[tid] = term
            self._term_to_id[term] = tid
            self.async_stats["term_slots_reused"] += 1
            return tid
        tid = len(self._id_to_term)
        self._term_to_id[term] = tid
        self._id_to_term.append(term)
        return tid

    # ------------------------------------------------------------------
    # Foreground hot path: ZERO per-term loop, ZERO ctypes!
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
            pre_open_eids = [r.eid for r in pre_rects if r.tx_to == INF] if pre_rects else ()
            ev = super().write(
                tenant, entity_key, text,
                valid_from=valid_from, valid_to=valid_to, tx_time=tx_time, embedding=embedding,
            )
            d_set = self._dirty_eids[tenant]
            for aeid in pre_open_eids:
                d_set.add(aeid)
            d_set.add(ev.eid)
            # Store reference to ev.term_counts — ZERO per-term Python loop on foreground write!
            self._new_term_eids[tenant].append((ev.eid, ev.term_counts))
            return ev

    def erase(self, tenant: str, eid: int, mode: str = "purge_all") -> Dict[str, int]:
        with self._lock:
            ev_obj = self._evidence.get(eid)
            terms = tuple(ev_obj.term_counts.keys()) if ev_obj is not None else ()
            res = super().erase(tenant, eid, mode=mode)
            self._tenant_tombstone_gen[tenant] += 1
            gen = self._tenant_tombstone_gen[tenant]
            self._dirty_eids[tenant].add(eid)
            self._erased_eid_terms[tenant].append((eid, mode, terms))
            self._last_erase_meta[(tenant, eid)] = (mode, gen, self._tenant_capture_seq[tenant] + 1)
            return res

    # ------------------------------------------------------------------
    # Batch term interning + orphan scrubbing (runs off foreground write!)
    # ------------------------------------------------------------------
    def _process_pending_terms_locked(
        self,
        tenant: str,
        seq: int,
        new_raw: List[Tuple[int, Any]],
        erased_raw: List[Tuple[int, str, Tuple[str, ...]]],
    ) -> Tuple[List[Tuple[int, List[int]]], List[Tuple[int, List[int]]], int]:
        new_snaps: List[Tuple[int, List[int]]] = []
        for eid, tc in new_raw:
            tids = []
            for w in tc.keys():
                tids.append(self._intern_term_locked(w))
                self._term_refcount[w] += 1
            new_snaps.append((eid, tids))

        erased_snaps: List[Tuple[int, List[int]]] = []
        orphans_scrubbed = 0
        for eid, mode, terms in erased_raw:
            tids = []
            for w in terms:
                old_tid = self._term_to_id.get(w)
                if old_tid is not None:
                    tids.append(old_tid)
                if mode == "retain_agg":
                    self._term_retained_refcount[w] += 1
                self._term_refcount[w] = max(0, self._term_refcount.get(w, 0) - 1)
                if mode == "purge_all" and self._term_refcount[w] == 0 and self._term_retained_refcount.get(w, 0) == 0:
                    popped_tid = self._term_to_id.pop(w, None)
                    if popped_tid is not None and 0 <= popped_tid < len(self._id_to_term):
                        self._id_to_term[popped_tid] = None
                        snap_seqs = dict(self._tenant_capture_seq)
                        snap_seqs[tenant] = max(snap_seqs.get(tenant, 0), seq)
                        self._quarantined_tids.append((popped_tid, snap_seqs))
                    self._term_refcount.pop(w, None)
                    self._term_q_freq[tenant].pop(w, None)
                    self._term_u_freq[tenant].pop(w, None)
                    if hasattr(self, "_win_counts"):
                        self._win_counts[tenant].pop(w, None)
                    if hasattr(self, "_exp_score"):
                        self._exp_score[tenant].pop(w, None)
                        self._exp_last_step[tenant].pop(w, None)
                    orphans_scrubbed += 1
            erased_snaps.append((eid, tids))
        self.async_stats["orphan_terms_scrubbed"] += orphans_scrubbed
        return new_snaps, erased_snaps, orphans_scrubbed

    # ------------------------------------------------------------------
    # Zero-copy array.array + from_buffer packing
    # ------------------------------------------------------------------
    def _pack_mirror_delta(
        self,
        dirty_snaps: List[Tuple[int, Tuple[Tuple[float, float, float, float], ...]]],
        new_snaps: List[Tuple[int, List[int]]],
        erased_snaps: List[Tuple[int, List[int]]],
    ) -> Tuple[Any, ...]:
        n_d = len(dirty_snaps)
        d_eids_a = array.array("q", [0]) if n_d == 0 else array.array("q", (e for e, _ in dirty_snaps))
        d_offs_list = [0] * (n_d + 1)
        flat_rects = array.array("d")
        r_cursor = 0
        for i, (_, rts) in enumerate(dirty_snaps):
            d_offs_list[i] = r_cursor
            for vf, vt, tf, tt in rts:
                flat_rects.append(vf)
                flat_rects.append(vt)
                flat_rects.append(tf)
                flat_rects.append(tt)
            r_cursor += len(rts)
        d_offs_list[n_d] = r_cursor
        d_offs_a = array.array("i", d_offs_list)
        if not flat_rects:
            flat_rects.append(0.0)

        n_new = len(new_snaps)
        n_eids_a = array.array("q", [0]) if n_new == 0 else array.array("q", (e for e, _ in new_snaps))
        n_toffs_list = [0] * (n_new + 1)
        flat_new_tids = array.array("i")
        t_cursor = 0
        for i, (_, tids) in enumerate(new_snaps):
            n_toffs_list[i] = t_cursor
            flat_new_tids.extend(tids)
            t_cursor += len(tids)
        n_toffs_list[n_new] = t_cursor
        n_toffs_a = array.array("i", n_toffs_list)
        if not flat_new_tids:
            flat_new_tids.append(0)

        n_er = len(erased_snaps)
        e_eids_a = array.array("q", [0]) if n_er == 0 else array.array("q", (e for e, _ in erased_snaps))
        e_toffs_list = [0] * (n_er + 1)
        flat_er_tids = array.array("i")
        e_cursor = 0
        for i, (_, tids) in enumerate(erased_snaps):
            e_toffs_list[i] = e_cursor
            flat_er_tids.extend(tids)
            e_cursor += len(tids)
        e_toffs_list[n_er] = e_cursor
        e_toffs_a = array.array("i", e_toffs_list)
        if not flat_er_tids:
            flat_er_tids.append(0)

        # Keep backing array objects alive in returned tuple alongside zero-copy ctypes views!
        views = (
            (ctypes.c_int64 * len(d_eids_a)).from_buffer(d_eids_a),
            (ctypes.c_int32 * len(d_offs_a)).from_buffer(d_offs_a),
            (ctypes.c_double * len(flat_rects)).from_buffer(flat_rects),
            n_d,
            (ctypes.c_int64 * len(n_eids_a)).from_buffer(n_eids_a),
            (ctypes.c_int32 * len(n_toffs_a)).from_buffer(n_toffs_a),
            (ctypes.c_int32 * len(flat_new_tids)).from_buffer(flat_new_tids),
            n_new,
            (ctypes.c_int64 * len(e_eids_a)).from_buffer(e_eids_a),
            (ctypes.c_int32 * len(e_toffs_a)).from_buffer(e_toffs_a),
            (ctypes.c_int32 * len(flat_er_tids)).from_buffer(flat_er_tids),
            n_er,
        )
        # Attach backing buffers so GC cannot collect them before C call returns
        return views, (d_eids_a, d_offs_a, flat_rects, n_eids_a, n_toffs_a, flat_new_tids, e_eids_a, e_toffs_a, flat_er_tids)

    # ------------------------------------------------------------------
    # FFI handle pinning & ordered delivery sequencing
    # ------------------------------------------------------------------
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
            if seq > self._tenant_max_delivered_seq[tenant]:
                self._tenant_max_delivered_seq[tenant] = seq
            self._delivery_cond.notify_all()

    # ------------------------------------------------------------------
    # Safe Watermark-Fenced Tombstone & Slot Compaction
    # ------------------------------------------------------------------
    def _compute_safe_gc_watermark(self, tenant: str) -> int:
        with self._delivery_cond:
            max_del = self._tenant_max_delivered_seq[tenant]
            inflight_d = self._in_flight_delivery_seqs[tenant]
            min_d = min(inflight_d) - 1 if inflight_d else max_del
        with self._idle_cond:
            j_seq = self._in_flight_job_seq.get(tenant)
            min_j = (j_seq - 1) if j_seq is not None else max_del
        return max(0, min(max_del, min_d, min_j))

    def gc_tombstones(self, tenants: Optional[Iterable[str]] = None) -> int:
        """Advance C++ gc_watermark_seq to W_safe(t), compact tombstones/seqs, and recycle orphan term slots."""
        total_compacted = 0
        with self._lock:
            t_list = list(tenants) if tenants is not None else list(self._tenant_to_id.keys())
        for tenant in t_list:
            w_safe = self._compute_safe_gc_watermark(tenant)
            if w_safe <= 0:
                continue
            with self._lock:
                t_id = self._tenant_to_id.get(tenant)
                # Prune _last_erase_meta entries <= w_safe
                stale_keys = [k for k, v in self._last_erase_meta.items() if k[0] == tenant and v[2] <= w_safe]
                for k in stale_keys:
                    self._last_erase_meta.pop(k, None)
            if t_id is None:
                continue
            eng = self._pin_native_eng()
            if eng is not None:
                try:
                    c_cnt = int(self._lib.clsm4_mirror_gc_watermark(eng, t_id, w_safe))
                    total_compacted += c_cnt
                    with self._lock:
                        self.async_stats["tombstones_compacted"] += c_cnt
                finally:
                    self._unpin_native_eng()
        # Recycle globally quarantined term_id slots once ALL tenants' safe watermarks pass their quarantine seqs
        with self._lock:
            all_tenants = list(self._tenant_to_id.keys())
        w_map = {t_k: self._compute_safe_gc_watermark(t_k) for t_k in all_tenants}
        with self._lock:
            if self._quarantined_tids:
                still_q: Deque[Tuple[int, Dict[str, int]]] = deque()
                while self._quarantined_tids:
                    freed_tid, req_map = self._quarantined_tids.popleft()
                    if all(w_map.get(tk, 0) >= rseq for tk, rseq in req_map.items()):
                        if 0 <= freed_tid < len(self._id_to_term) and self._id_to_term[freed_tid] is None:
                            self._free_term_ids.append(freed_tid)
                    else:
                        still_q.append((freed_tid, req_map))
                self._quarantined_tids = still_q
        return total_compacted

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
                new_raw = self._new_term_eids.pop(tenant, [])
                erased_raw = self._erased_eid_terms.pop(tenant, [])
                if not dirty_list and not new_raw and not erased_raw:
                    continue
                t_id = self._intern_tenant_locked(tenant)
                self._tenant_capture_seq[tenant] += 1
                seq = self._tenant_capture_seq[tenant]
                self._register_delivery_seq(tenant, seq)
                new_snaps, erased_snaps, _ = self._process_pending_terms_locked(tenant, seq, new_raw, erased_raw)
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
                packed, _keepalive = self._pack_mirror_delta(dirty_snaps, new_snaps, erased_snaps)
                self._wait_delivery_turn(tenant, seq, timeout_s=timeout_s)
                eng = self._pin_native_eng()
                if eng is not None:
                    try:
                        scrubbed = int(self._lib.clsm4_mirror_sync_only(eng, t_id, seq, *packed))
                        if scrubbed > 0:
                            total_scrubbed += scrubbed
                            with self._lock:
                                self.async_stats["mirror_postings_scrubbed"] += scrubbed
                    finally:
                        self._unpin_native_eng()
            finally:
                self._mark_delivered(tenant, seq)
        return total_scrubbed

    def retire_erasure(self, tenant: str, eid: int, timeout_s: float = 5.0, run_gc: bool = True) -> Dict[str, Any]:
        """Explicit erasure retirement acknowledgment barrier + optional watermark tombstone GC."""
        deadline = time.perf_counter() + timeout_s
        with self._lock:
            mode, req_gen, _ = self._last_erase_meta.get(
                (tenant, eid), ("unknown", self._tenant_tombstone_gen[tenant], self._tenant_capture_seq[tenant])
            )
            orphans_before = int(self.async_stats["orphan_terms_scrubbed"])
        rem0 = max(0.01, deadline - time.perf_counter())
        scrubbed = self.flush_mirror([tenant], timeout_s=rem0)

        with self._lock:
            req_seq = self._tenant_capture_seq[tenant]
            t_id = self._tenant_to_id.get(tenant)
            orphans_delta = int(self.async_stats["orphan_terms_scrubbed"]) - orphans_before

        # 1. Wait until ALL earlier delivery batches (<= req_seq) have finished delivering
        with self._delivery_cond:
            while any(s <= req_seq for s in self._in_flight_delivery_seqs[tenant]):
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    return {
                        "retired": False, "reason": "prior_delivery_in_flight",
                        "mode": mode, "erase_gen": req_gen,
                        "scrubbed_mirror_postings": scrubbed, "orphan_terms_scrubbed": orphans_delta,
                    }
                self._delivery_cond.wait(timeout=min(0.01, rem))

        # 2. Wait until ALL in-flight candidate jobs captured prior to `req_gen` have retired
        with self._idle_cond:
            while tenant in self._tenant_in_flight and self._in_flight_job_gen.get(tenant, req_gen) < req_gen:
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    return {
                        "retired": False, "reason": "prior_candidate_job_in_flight",
                        "mode": mode, "erase_gen": req_gen,
                        "scrubbed_mirror_postings": scrubbed, "orphan_terms_scrubbed": orphans_delta,
                    }
                self._idle_cond.wait(timeout=min(0.01, rem))

        # 3. Verify C++ mirror has 0 residual references to `eid`
        still_in_mirror = 0
        eng = self._pin_native_eng()
        if eng is not None and t_id is not None:
            try:
                still_in_mirror = int(self._lib.clsm4_mirror_contains_eid(eng, t_id, eid))
            finally:
                self._unpin_native_eng()

        compacted = self.gc_tombstones([tenant]) if (run_gc and still_in_mirror == 0) else 0
        return {
            "retired": (still_in_mirror == 0),
            "mode": mode,
            "erase_gen": req_gen,
            "scrubbed_mirror_postings": scrubbed,
            "orphan_terms_scrubbed": orphans_delta,
            "tombstones_compacted": compacted,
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
        self._tenant_capture_seq[tenant] += 1
        seq = self._tenant_capture_seq[tenant]
        self._register_delivery_seq(tenant, seq)

        dirty_list = list(self._dirty_eids.pop(tenant, ()))
        new_raw = self._new_term_eids.pop(tenant, [])
        erased_raw = self._erased_eid_terms.pop(tenant, [])
        new_snaps, erased_snaps, _ = self._process_pending_terms_locked(tenant, seq, new_raw, erased_raw)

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
        start_epoch = self._tenant_epoch[tenant]
        self._delta_recording[tenant] = True
        self._delta_log[tenant].clear()
        self._job_meta[jid] = (tenant, t_trigger, eff_q)
        self._tenant_in_flight.add(tenant)
        self._in_flight_job_seq[tenant] = seq
        self._in_flight_job_gen[tenant] = tgen
        self._in_flight_jobs += 1
        self.async_stats["snap_lock_ms"] += (time.perf_counter() - ts0) * 1000.0

        return (
            jid, tenant, t_id, start_epoch, seq, int(budget_events), int(self.block_size), int(retry_num),
            dirty_snaps, new_snaps, erased_snaps, cand_snaps,
        )

    def _pack_and_submit_offlock(self, captured: Tuple[Any, ...]) -> None:
        (
            jid, tenant, t_id, start_epoch, seq, budget_events, bs, retry_num,
            dirty_snaps, new_snaps, erased_snaps, cand_snaps,
        ) = captured
        packed, _keepalive = self._pack_mirror_delta(dirty_snaps, new_snaps, erased_snaps)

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

        self._wait_delivery_turn(tenant, seq, timeout_s=None)
        snap_bytes = 0
        eng = self._pin_native_eng()
        if eng is not None:
            try:
                snap_bytes = int(self._lib.clsm4_mirror_sync_batch_and_submit(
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
                self._in_flight_job_seq.pop(tenant, None)
                self._in_flight_job_gen.pop(tenant, None)
                self._in_flight_jobs = max(0, self._in_flight_jobs - 1)
                self._idle_cond.notify_all()

    def _dispatch_loop(self) -> None:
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
            eng_c = self._pin_native_eng()
            if eng_c is not None:
                try:
                    self._lib.clsm4_engine_set_cancel(eng_c, 1)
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

        self._disp_thread.join()
        eng_s = self._pin_native_eng()
        if eng_s is not None:
            try:
                self._lib.clsm4_engine_shutdown(eng_s, 1 if drain else 0)
            finally:
                self._unpin_native_eng()
        self._bg_thread.join()

        with self._ffi_cond:
            self._ffi_closing = True
            with self._delivery_cond:
                self._delivery_cond.notify_all()
            while self._ffi_active > 0:
                self._ffi_cond.wait(timeout=0.02)
            eng = self._native_eng
            self._native_eng = None
        if eng:
            self._lib.clsm4_engine_destroy(eng)
        return drain_ms

    def _bg_worker_loop(self) -> None:
        jid_c = ctypes.c_int64()
        tid_c = ctypes.c_int32()
        ep_c = ctypes.c_int64()
        sseq_c = ctypes.c_int64()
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
            eng = self._pin_native_eng()
            if eng is None:
                break
            try:
                comp_ptr = self._lib.clsm4_engine_wait_completed(eng, 20)
            finally:
                self._unpin_native_eng()
            if not comp_ptr:
                if self._shutdown_flag:
                    break
                continue

            try:
                self._lib.clsm4_comp_meta(
                    comp_ptr,
                    ctypes.byref(jid_c), ctypes.byref(tid_c), ctypes.byref(ep_c),
                    ctypes.byref(sseq_c), ctypes.byref(bud_c), ctypes.byref(ret_c),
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
                self._lib.clsm4_comp_extract(comp_ptr, ch_arr, bu_tids, bu_ptrs)
            finally:
                self._lib.clsm4_comp_destroy(comp_ptr)

            built_new_by_tid: Dict[int, CompactNativeDominanceStatIndex] = {}
            for i in range(n_bu):
                if bu_ptrs[i]:
                    built_new_by_tid[int(bu_tids[i])] = CompactNativeDominanceStatIndex(
                        block_size=self.block_size, raw_ptr=bu_ptrs[i]
                    )

            meta = self._job_meta.get(jid)
            if self._test_hook_after_build is not None and meta is not None:
                self._test_hook_after_build(meta[0], start_epoch)

            re_submitted = False
            to_close_outside_lock: List[CompactNativeDominanceStatIndex] = []
            completed_tenant: Optional[str] = None
            with self._idle_cond:
                tc0 = time.perf_counter()  # measure actual lock-held time only!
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
                            self._in_flight_job_seq.pop(tenant, None)
                            self._in_flight_job_gen.pop(tenant, None)
                            self._in_flight_jobs = max(0, self._in_flight_jobs - 1)
                            if tenant not in self._dispatch_meta:
                                self._dispatch_order.append(tenant)
                                self._dispatch_meta[tenant] = (budget, time.perf_counter(), retry_num + 1)
                            re_submitted = True
                            continue
                        continue

                    chosen_terms = [
                        w for i in range(n_ch)
                        if (w := self._id_to_term[int(ch_arr[i])]) is not None
                    ]
                    built_new: Dict[str, CompactNativeDominanceStatIndex] = {}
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
                        if isinstance(old_obj, CompactNativeDominanceStatIndex) and id(old_obj) not in kept_ptrs:
                            to_close_outside_lock.append(old_obj)

                    self.async_stats["completed"] += 1
                    self.async_stats["install_lags_ms"].append(
                        round((time.perf_counter() - t_trigger) * 1000.0, 3)
                    )
                    completed_tenant = tenant
                finally:
                    if meta is not None and not re_submitted:
                        tenant = meta[0]
                        if tenant in self._tenant_in_flight:
                            self._delta_recording[tenant] = False
                            self._delta_log[tenant].clear()
                            self._tenant_in_flight.discard(tenant)
                            self._in_flight_job_seq.pop(tenant, None)
                            self._in_flight_job_gen.pop(tenant, None)
                            self._in_flight_jobs = max(0, self._in_flight_jobs - 1)
                    self.async_stats["commit_lock_ms"] += (time.perf_counter() - tc0) * 1000.0
                    self._idle_cond.notify_all()

            for idx_obj in to_close_outside_lock:
                idx_obj.close()

            # Periodic off-lock watermark-fenced tombstone GC
            if completed_tenant is not None:
                self._gc_ops_since += 1
                if self._gc_ops_since >= self._auto_gc_interval:
                    self._gc_ops_since = 0
                    self.gc_tombstones([completed_tenant])

    def mirror_stats(self, tenant: str) -> Dict[str, int]:
        with self._lock:
            t_id = self._tenant_to_id.get(tenant)
        if t_id is None:
            return {
                "eid_rects": 0, "term_keys": 0, "posting_elems": 0,
                "tombstones": 0, "eid_seqs": 0, "gc_watermark_seq": 0, "late_batches_rejected": 0,
            }
        a, b, c, d, e, f, g = (ctypes.c_int64() for _ in range(7))
        eng = self._pin_native_eng()
        if eng is not None:
            try:
                self._lib.clsm4_mirror_stats(
                    eng, t_id, ctypes.byref(a), ctypes.byref(b), ctypes.byref(c),
                    ctypes.byref(d), ctypes.byref(e), ctypes.byref(f), ctypes.byref(g),
                )
            finally:
                self._unpin_native_eng()
        return {
            "eid_rects": int(a.value), "term_keys": int(b.value), "posting_elems": int(c.value),
            "tombstones": int(d.value), "eid_seqs": int(e.value),
            "gc_watermark_seq": int(f.value), "late_batches_rejected": int(g.value),
        }

    def native_memory_stats(self) -> Dict[str, int]:
        s_live = int(self._lib.clsm4_stats_live_bytes())
        s_peak = int(self._lib.clsm4_stats_peak_bytes())
        m_live = int(self._lib.clsm4_mirror_live_bytes())
        m_peak = int(self._lib.clsm4_mirror_peak_bytes())
        t_live = int(self._lib.clsm4_snap_live_bytes())
        t_peak = int(self._lib.clsm4_snap_peak_bytes())
        return {
            "stats_live_bytes": s_live, "stats_peak_bytes": s_peak,
            "mirror_live_bytes": m_live, "mirror_peak_bytes": m_peak,
            "snap_live_bytes": t_live, "snap_peak_bytes": t_peak,
            "live_native_bytes": s_live + m_live + t_live,
            "peak_native_bytes": s_peak + m_peak + t_peak,
        }
