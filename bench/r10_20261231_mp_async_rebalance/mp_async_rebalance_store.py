#!/usr/bin/env python3
"""Isolated Round 10 GIL-Independent Process-Backed Background Async Rebalancer.

IMPORTANT PROVENANCE NOTE:
  Isolated subclass of `AsyncRebalanceSnapshotStore` (preserving frozen
  `chrono_lsm/snapshot_engine.py` and all R1-R9 code/results completely untouched).

Design (True GIL-Free Off-Core Build + Data-Only IPC + Foreground Atomic Install):
  1. Persistent Worker Process (`multiprocessing.Process` via `fork` on Linux or
     `spawn` on macOS, optionally pinned to a distinct CPU core via
     `os.sched_setaffinity` on Linux so foreground single-writer and background
     builder execute on separate cores with ZERO CPython GIL contention).
  2. Data-Only IPC (`multiprocessing.Pipe`):
     - Coordinator thread captures micro-batched immutable plain-Python tuple
       snapshots under short `self._lock` (timed as `snap_lock_ms`), then sends
       data-only `(tenant, budget, bs, eff_q, u_freq_snap, already_promoted, cand_eids, eid_rects_snap)`
       over the pipe (timed as `ipc_send_ms`).
     - Persistent worker process runs the exact cost-based knapsack and builds
       pre-sorted Dual-BIT block arrays (`txs, vs, deltas, by_eid, block_min_tx,
       block_max_tx, bit_nodes`) for ONLY newly chosen terms — 100% off-core
       and GIL-free! Returns data-only dict + worker wall/CPU/peak-RSS metrics.
     - Coordinator receives the data-only result (timed as `ipc_recv_ms`),
       materializes `_DominanceStatIndex` wrappers directly from pre-built
       block arrays (zero re-sorting/re-building!), then under short `self._lock`
       (timed as `commit_lock_ms`) validates `cur_epoch - start_epoch <= max_catchup_deltas`,
       replays all in-flight writes/splits/`purge_all`/`retain_agg` erasures,
       enforces strict 15% live-BIT budget cap, and atomically swaps `_stat_DF[tenant]`.
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import queue
import resource
import sys
import threading
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

from bench.r9_20261231_async_rebalance.async_rebalance_store import AsyncRebalanceSnapshotStore
from chrono_lsm.snapshot_engine import INF, _DominanceStatIndex


def _rss_mib_self() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(ru / (1024.0 * 1024.0), 2)
    return round(ru / 1024.0, 2)


def _mp_worker_main(
    req_conn,
    resp_conn,
    worker_cpus: Optional[List[int]] = None,
) -> None:
    """Persistent GIL-independent worker process: pure data-in -> data-out Dual-BIT builder."""
    if worker_cpus and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, set(worker_cpus))
        except Exception:
            pass

    while True:
        try:
            msg = req_conn.recv()
        except EOFError:
            break
        if msg is None:
            break

        t_w0 = time.perf_counter()
        t_c0 = time.process_time()
        (
            job_id, tenant, budget, bs, eff_q, u_freq_snap,
            already_promoted, cand_eids, eid_rects_snap,
        ) = msg

        log_b = math.log2(max(2, bs))
        scored: List[Tuple[float, int, str]] = []
        term_doc_rects: Dict[str, List[Tuple[int, Tuple[Tuple[float, float, float, float], ...]]]] = {}
        for term, (m_post, eids) in cand_eids.items():
            seen: Set[int] = set()
            doc_rects: List[Tuple[int, Tuple[Tuple[float, float, float, float], ...]]] = []
            exact_events = 0
            total_rects = 0
            for eid in eids:
                if eid == 0 or eid in seen:
                    continue
                seen.add(eid)
                rt = eid_rects_snap.get(eid)
                if not rt:
                    continue
                doc_rects.append((eid, rt))
                total_rects += len(rt)
                for vf, vt, tf, tt in rt:
                    if vf >= vt or tf >= tt:
                        continue
                    v_fin = vt < INF
                    t_fin = tt < INF
                    exact_events += 4 if (v_fin and t_fin) else (2 if (v_fin or t_fin) else 1)
            if not doc_rects or exact_events <= 0 or exact_events > budget:
                continue
            term_doc_rects[term] = doc_rects
            avg_frag = total_rects / max(1, len(doc_rects))
            fq = eff_q[term]
            fu = u_freq_snap.get(term, 1.0)
            c_scan = m_post * avg_frag
            c_index = math.log2(max(2.0, exact_events / bs)) * log_b + min(bs, exact_events) * 0.15
            c_maint = avg_frag * 2.0
            gain = fq * (c_scan - c_index) - 0.25 * fu * c_maint
            if gain > 0.0:
                scored.append((gain / exact_events, exact_events, term))

        scored.sort(reverse=True)
        chosen: Set[str] = set()
        used = 0
        for _, cost_ev, term in scored:
            if used + cost_ev <= budget:
                chosen.add(term)
                used += cost_ev

        # Build pre-sorted, pre-indexed Dual-BIT data-only payloads for newly chosen terms
        built_payload: Dict[str, Tuple[Any, ...]] = {}
        for term in chosen:
            if term in already_promoted:
                continue
            idx = _DominanceStatIndex(block_size=bs)
            for eid, rt in term_doc_rects[term]:
                for vf, vt, tf, tt in rt:
                    idx.add_rect(vf, vt, tf, tt, 1, eid)
            idx._ensure_sorted_and_built()
            built_payload[term] = (
                idx._txs,
                idx._vs,
                idx._deltas,
                dict(idx._by_eid),
                idx._block_min_tx,
                idx._block_max_tx,
                idx._bit_nodes,
                idx._built_up_to,
                idx._last_tx,
                idx._live_count,
            )

        dt_wall = (time.perf_counter() - t_w0) * 1000.0
        dt_cpu = (time.process_time() - t_c0) * 1000.0
        w_rss = _rss_mib_self()
        resp_conn.send((job_id, chosen, built_payload, dt_wall, dt_cpu, w_rss))


def _hydrate_stat_index(bs: int, payload: Tuple[Any, ...]) -> _DominanceStatIndex:
    """Reconstruct `_DominanceStatIndex` directly from pre-built data-only arrays (O(1))."""
    (
        txs, vs, deltas, by_eid_dict, b_min, b_max, bit_nodes, built_up_to, last_tx, live_cnt
    ) = payload
    idx = _DominanceStatIndex(block_size=bs)
    idx._txs = txs
    idx._vs = vs
    idx._deltas = deltas
    idx._by_eid = defaultdict(list, by_eid_dict)
    idx._block_min_tx = b_min
    idx._block_max_tx = b_max
    idx._bit_nodes = bit_nodes
    idx._built_up_to = built_up_to
    idx._dirty_sort = False
    idx._last_tx = last_tx
    idx._live_count = live_cnt
    return idx


class MPAsyncRebalanceSnapshotStore(AsyncRebalanceSnapshotStore):
    """Process-backed GIL-independent background async rebalancer."""

    def __init__(
        self,
        worker_cpus: Optional[List[int]] = None,
        bg_pace_ms: float = 0.0,
        **kwargs,
    ) -> None:
        self._worker_cpus = worker_cpus
        ctx = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
        self._req_recv, self._req_send = ctx.Pipe(duplex=False)
        self._resp_recv, self._resp_send = ctx.Pipe(duplex=False)
        self._worker_proc = ctx.Process(
            target=_mp_worker_main,
            args=(self._req_recv, self._resp_send, worker_cpus),
            name="chronolsm-mp-rebalancer",
            daemon=True,
        )
        self._worker_proc.start()
        # Close child ends in parent
        self._req_recv.close()
        self._resp_send.close()

        super().__init__(bg_pace_ms=bg_pace_ms, **kwargs)
        self.async_stats["ipc_send_ms"] = 0.0
        self.async_stats["ipc_recv_ms"] = 0.0
        self.async_stats["worker_wall_ms"] = 0.0
        self.async_stats["worker_cpu_ms"] = 0.0
        self.async_stats["worker_peak_rss_mib"] = 0.0

    def shutdown_async(self, drain: bool = True, timeout_s: float = 10.0) -> float:
        drain_ms = super().shutdown_async(drain=drain, timeout_s=timeout_s)
        try:
            self._req_send.send(None)
        except Exception:
            pass
        self._worker_proc.join(timeout=timeout_s)
        if self._worker_proc.is_alive():
            self._worker_proc.terminate()
            self._worker_proc.join(timeout=2.0)
        for conn in (self._req_send, self._resp_recv):
            try:
                conn.close()
            except Exception:
                pass
        return drain_ms

    def _process_one_job(
        self, tenant: str, budget: int, t_trigger: float, retry_num: int
    ) -> None:
        if self._cancel_event.is_set():
            with self._lock:
                self.async_stats["cancelled"] += 1
            return

        # --- Phase A: Short Locked Metadata + Micro-Batched Immutable Rect Capture ---
        ts0 = time.perf_counter()
        with self._lock:
            if self._cancel_event.is_set():
                self.async_stats["cancelled"] += 1
                return
            start_epoch = self._tenant_epoch[tenant]
            self._delta_recording[tenant] = True
            self._delta_log[tenant].clear()

            eff_q = self._effective_telemetry_locked(tenant)
            u_freq_snap = {w: self._term_u_freq[tenant].get(w, 1.0) for w in eff_q}
            already_promoted = set(self._stat_DF[tenant].keys())
            t_post = self._postings.get(tenant, {})
            bs = self.block_size

            cand_eids: Dict[str, Tuple[int, List[int]]] = {}
            for term, fq in eff_q.items():
                if fq <= 0.0:
                    continue
                pl = t_post.get(term)
                if pl is None or pl.live_count <= 1:
                    continue
                cand_eids[term] = (pl.live_count, list(pl.eids))
        snap_ms = (time.perf_counter() - ts0) * 1000.0
        with self._lock:
            self.async_stats["snap_lock_ms"] += snap_ms

        uniq_eids: List[int] = list({eid for _, eids in cand_eids.values() for eid in eids if eid != 0})
        eid_rects_snap: Dict[int, Tuple[Tuple[float, float, float, float], ...]] = {}
        chunk_sz = 128
        for i in range(0, len(uniq_eids), chunk_sz):
            if self._cancel_event.is_set():
                with self._lock:
                    self._delta_recording[tenant] = False
                    self._delta_log[tenant].clear()
                    self.async_stats["cancelled"] += 1
                return
            chunk = uniq_eids[i : i + chunk_sz]
            ts_c0 = time.perf_counter()
            with self._lock:
                purged = self._purged_eids
                er_map = self._eid_rects
                for eid in chunk:
                    if eid in purged:
                        continue
                    rl = er_map.get(eid)
                    if rl:
                        eid_rects_snap[eid] = tuple(
                            (r.valid_from, r.valid_to, r.tx_from, r.tx_to) for r in rl
                        )
            with self._lock:
                self.async_stats["snap_lock_ms"] += (time.perf_counter() - ts_c0) * 1000.0

        # --- Phase B: Send Immutable Snapshot to GIL-Free Worker Process & Receive Built Data ---
        ti0 = time.perf_counter()
        job_id = (tenant, start_epoch, retry_num)
        self._req_send.send((
            job_id, tenant, budget, bs, eff_q, u_freq_snap,
            already_promoted, cand_eids, eid_rects_snap,
        ))
        ipc_send_ms = (time.perf_counter() - ti0) * 1000.0

        # Wait on pipe (releases GIL completely while worker process builds on separate core!)
        if not self._resp_recv.poll(timeout=15.0):
            with self._lock:
                self._delta_recording[tenant] = False
                self._delta_log[tenant].clear()
                self.async_stats["cancelled"] += 1
            return

        tr0 = time.perf_counter()
        _, chosen, built_payload, w_wall_ms, w_cpu_ms, w_rss_mib = self._resp_recv.recv()
        built_new: Dict[str, _DominanceStatIndex] = {
            term: _hydrate_stat_index(bs, pl) for term, pl in built_payload.items()
        }
        ipc_recv_ms = (time.perf_counter() - tr0) * 1000.0

        with self._lock:
            self.async_stats["ipc_send_ms"] += ipc_send_ms
            self.async_stats["ipc_recv_ms"] += ipc_recv_ms
            self.async_stats["worker_wall_ms"] += w_wall_ms
            self.async_stats["worker_cpu_ms"] += w_cpu_ms
            if w_rss_mib > self.async_stats["worker_peak_rss_mib"]:
                self.async_stats["worker_peak_rss_mib"] = w_rss_mib

        if self._test_hook_after_build is not None:
            self._test_hook_after_build(tenant, start_epoch)

        # --- Phase C: Short Locked Validated Atomic Install (Identical to Parent) ---
        tc0 = time.perf_counter()
        retry_needed = False
        with self._lock:
            try:
                if self._cancel_event.is_set():
                    self.async_stats["cancelled"] += 1
                    return
                cur_epoch = self._tenant_epoch[tenant]
                delta_cnt = cur_epoch - start_epoch
                if delta_cnt > self._max_catchup_deltas:
                    self.async_stats["stale_rejected"] += 1
                    if retry_num < self._max_retries:
                        retry_needed = True
                        self.async_stats["retried"] += 1
                    return

                cur_df = self._stat_DF[tenant]
                new_map: Dict[str, _DominanceStatIndex] = {}
                for term in chosen:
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

                self._stat_DF[tenant] = new_map
                self.async_stats["completed"] += 1
                self.async_stats["install_lags_ms"].append(round((time.perf_counter() - t_trigger) * 1000.0, 3))
            finally:
                self._delta_recording[tenant] = False
                self._delta_log[tenant].clear()
                self.async_stats["commit_lock_ms"] += (time.perf_counter() - tc0) * 1000.0
                if retry_needed and not self._cancel_event.is_set():
                    self._job_counter += 1
                    self._in_flight_jobs += 1
                    self._bg_queue.put((self._job_counter, tenant, budget, time.perf_counter(), retry_num + 1))
