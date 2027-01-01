#!/usr/bin/env python3
"""Isolated Round 9 Background Asynchronous Rebalancer Extension.

IMPORTANT PROVENANCE NOTE:
  Isolated subclass of `TelemetryPolicySnapshotStore` (which subclasses frozen
  `ChronoSnapshotStore` from `chrono_lsm/snapshot_engine.py`). Does NOT modify
  frozen `snapshot_engine.py` or any R1-R8 raw/generated artifacts.

Concurrency, Locking, Consistency & Fallback Protocol:
  1. Single-writer foreground API (`write`, `erase`, `recall`, `snapshot_stats`)
     acquires `self._lock` (reentrant `threading.RLock`) so foreground ops never
     observe a torn `_stat_DF[tenant]` map or partial Dual-BIT mutation.
  2. Trigger (`schedule_async_rebalance(tenants, budget_events)`):
     Non-blocking O(|tenants|) enqueue of `(job_id, tenant, budget, t_trigger)`
     onto `self._bg_queue` — ZERO synchronous snapshot copying on the foreground
     trigger path.
  3. Background Worker Thread (`_bg_worker_loop`) executes 3 explicit phases per tenant:
     - Phase A (Short Locked Snapshot Capture, timed as `snap_lock_ms`):
       Under `self._lock`, records `start_epoch = _tenant_epoch[tenant]`, enables
       append-only delta logging (`_delta_recording[tenant] = True`), and captures
       immutable tuples of queried candidate terms' `(eid, rects_tuple)` plus
       telemetry weights (`eff_q`, `u_freq`). Releases `self._lock`.
     - Phase B (Off-Lock Planning & Dual-BIT Construction, NO LOCK HELD):
       Computes exact corner-event costs, runs the identical cost-based knapsack
       under strict `budget_events`, and builds fresh `_DominanceStatIndex` objects
       ONLY for newly chosen terms not already promoted. Checks `_cancel_event`
       periodically for responsive shutdown.
     - Phase C (Short Locked Validated Atomic Install, timed as `commit_lock_ms`):
       Re-acquires `self._lock`. If cancelled or if `cur_epoch - start_epoch > max_catchup_deltas`
       (staleness guard), cleanly aborts (`rebalances_stale += 1`), disables delta
       recording, leaves existing `_stat_DF[tenant]` intact (100% exact fallback),
       and optionally enqueues a bounded retry (`rebalances_retried += 1`).
       Otherwise, replays every logged delta in `(start_epoch, cur_epoch]` (both
       write/split interval deltas and `purge_all`/`retain_agg` `erase_eid` calls)
       onto the newly built indexes so NO erased or stale data can leak; enforces
       the strict live-BIT budget cap `sum(idx.live_event_count()) <= budget_events`;
       and atomically swaps `self._stat_DF[tenant] = new_map` (zero partial
       publication).
"""
from __future__ import annotations

import math
import queue
import threading
import time
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from bench.r7_20261231_hw_and_decay.decay_policy_store import TelemetryPolicySnapshotStore
from chrono_lsm.snapshot_engine import Evidence, INF, _DominanceStatIndex, tokenize


class AsyncRebalanceSnapshotStore(TelemetryPolicySnapshotStore):
    """Isolated subclass adding versioned background async DF rebalancing."""

    def __init__(
        self,
        max_catchup_deltas: int = 256,
        max_retries: int = 1,
        bg_pace_ms: float = 2.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._lock = threading.RLock()
        self._max_catchup_deltas = int(max_catchup_deltas)
        self._max_retries = int(max_retries)
        self._bg_pace_s = max(0.0, float(bg_pace_ms) / 1000.0)

        # Per-tenant epoch & conditional delta log (active ONLY while bg job in flight)
        self._tenant_epoch: Dict[str, int] = defaultdict(int)
        self._delta_recording: Dict[str, bool] = defaultdict(bool)
        self._delta_log: Dict[str, List[Tuple[int, str, Any]]] = defaultdict(list)

        # Background worker machinery
        self._bg_queue: "queue.Queue[Optional[Tuple[int, str, int, float, int]]]" = queue.Queue()
        self._cancel_event = threading.Event()
        self._job_counter = 0
        self._in_flight_jobs = 0
        self._idle_cond = threading.Condition(self._lock)

        # Telemetry / accounting for R9 reporting
        self.async_stats: Dict[str, Any] = {
            "scheduled": 0,
            "completed": 0,
            "stale_rejected": 0,
            "retried": 0,
            "cancelled": 0,
            "bg_wall_ms": 0.0,
            "bg_cpu_ms": 0.0,
            "snap_lock_ms": 0.0,
            "commit_lock_ms": 0.0,
            "install_lags_ms": [],
        }

        # Optional test hook for deterministic adversarial race injection
        self._test_hook_after_build = None

        self._bg_thread = threading.Thread(
            target=self._bg_worker_loop, name="chronolsm-async-rebalancer", daemon=True
        )
        self._bg_thread.start()

    # ------------------------------------------------------------------
    # Foreground operations guarded by self._lock + conditional delta log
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
            # Capture pre-write entity rects only if delta recording is active for this tenant
            rec = self._delta_recording.get(tenant, False)
            pre_eids: Set[int] = set()
            if rec:
                for r in self._entity_rects.get((tenant, entity_key), ()):
                    pre_eids.add(r.eid)
            ev = super().write(
                tenant, entity_key, text,
                valid_from=valid_from, valid_to=valid_to, tx_time=tx_time, embedding=embedding,
            )
            ep = self._tenant_epoch[tenant] + 1
            self._tenant_epoch[tenant] = ep
            if rec:
                # Record affected eids (the new eid + any split/truncated pre-existing eids on same entity)
                affected = pre_eids | {ev.eid}
                snapshots = []
                for aeid in affected:
                    if aeid in self._purged_eids:
                        continue
                    a_ev = self._evidence.get(aeid)
                    if a_ev is None:
                        continue
                    a_terms = tuple(a_ev.term_counts.keys())
                    a_rects = tuple(
                        (r.valid_from, r.valid_to, r.tx_from, r.tx_to)
                        for r in self._eid_rects.get(aeid, ())
                    )
                    snapshots.append((aeid, a_terms, a_rects))
                self._delta_log[tenant].append((ep, "write_sync", snapshots))
            return ev

    def erase(self, tenant: str, eid: int, mode: str = "purge_all") -> Dict[str, int]:
        with self._lock:
            res = super().erase(tenant, eid, mode=mode)
            ep = self._tenant_epoch[tenant] + 1
            self._tenant_epoch[tenant] = ep
            if self._delta_recording.get(tenant, False):
                self._delta_log[tenant].append((ep, "erase", eid))
            return res

    def recall(
        self,
        tenant: str,
        query: str,
        top_k: int = 10,
        as_of_valid: Optional[float] = None,
        as_of_tx: Optional[float] = None,
    ) -> List[Tuple[Evidence, float]]:
        with self._lock:
            return super().recall(
                tenant, query, top_k=top_k, as_of_valid=as_of_valid, as_of_tx=as_of_tx
            )

    def snapshot_stats(
        self,
        tenant: str,
        terms: Iterable[str],
        v_q: float,
        t_q: float,
    ) -> Tuple[int, float, Dict[str, int]]:
        with self._lock:
            return super().snapshot_stats(tenant, terms, v_q, t_q)

    def reset_telemetry(self, tenant: str) -> None:
        with self._lock:
            super().reset_telemetry(tenant)

    # ------------------------------------------------------------------
    # Non-blocking async trigger, drain & clean shutdown
    # ------------------------------------------------------------------
    def schedule_async_rebalance(self, tenants: Iterable[str], budget_events: int) -> int:
        """Non-blocking O(|tenants|) trigger — ZERO synchronous copying on caller thread."""
        t_now = time.perf_counter()
        scheduled = 0
        with self._lock:
            if self._cancel_event.is_set():
                return 0
            for tid in tenants:
                self._job_counter += 1
                self._in_flight_jobs += 1
                self.async_stats["scheduled"] += 1
                self._bg_queue.put((self._job_counter, tid, int(budget_events), t_now, 0))
                scheduled += 1
        return scheduled

    def drain_async_rebalances(self, timeout_s: float = 30.0) -> float:
        """Block until all scheduled background rebalances finish; return drain wall time (ms)."""
        t0 = time.perf_counter()
        deadline = t0 + timeout_s
        with self._idle_cond:
            while self._in_flight_jobs > 0:
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    break
                self._idle_cond.wait(timeout=rem)
        return (time.perf_counter() - t0) * 1000.0

    def shutdown_async(self, drain: bool = True, timeout_s: float = 10.0) -> float:
        """Cleanly stop the background worker (optionally draining pending jobs first)."""
        drain_ms = 0.0
        if drain:
            drain_ms = self.drain_async_rebalances(timeout_s=timeout_s)
        else:
            self._cancel_event.set()
        self._bg_queue.put(None)
        self._bg_thread.join(timeout=timeout_s)
        return drain_ms

    # ------------------------------------------------------------------
    # Background worker implementation
    # ------------------------------------------------------------------
    def _effective_telemetry_locked(self, tenant: str) -> Dict[str, float]:
        if self.telemetry_mode == "cumulative":
            return {w: float(c) for w, c in self._term_q_freq[tenant].items() if c > 0.0}
        if self.telemetry_mode == "sliding_window":
            return {w: float(c) for w, c in self._win_counts[tenant].items() if c > 0}
        step = self._exp_step[tenant]
        lam = self._decay_lambda
        sc_map = self._exp_score[tenant]
        ls_map = self._exp_last_step[tenant]
        out: Dict[str, float] = {}
        for w, val in sc_map.items():
            dt = step - ls_map[w]
            dec = val * (lam ** dt) if dt > 0 else val
            if dec > 1e-4:
                out[w] = dec
        return out

    def _bg_worker_loop(self) -> None:
        while True:
            job = self._bg_queue.get()
            if job is None:
                break
            _, tenant, budget, t_trigger, retry_num = job
            t_w0 = time.perf_counter()
            t_c0 = time.thread_time()
            try:
                self._process_one_job(tenant, budget, t_trigger, retry_num)
            finally:
                dt_wall = (time.perf_counter() - t_w0) * 1000.0
                dt_cpu = (time.thread_time() - t_c0) * 1000.0
                with self._idle_cond:
                    self.async_stats["bg_wall_ms"] += dt_wall
                    self.async_stats["bg_cpu_ms"] += dt_cpu
                    self._in_flight_jobs = max(0, self._in_flight_jobs - 1)
                    if self._in_flight_jobs == 0:
                        self._idle_cond.notify_all()

    def _process_one_job(
        self, tenant: str, budget: int, t_trigger: float, retry_num: int
    ) -> None:
        if self._cancel_event.is_set():
            with self._lock:
                self.async_stats["cancelled"] += 1
            return

        # --- Phase A: Ultra-Short Locked Metadata Capture (NO rect copying!) ---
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

            # Fast C-speed array copy of eids + live_count ONLY for queried terms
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

        # --- Phase B1: Micro-Batched Immutable Rect Snapshot + Off-Lock Scoring ---
        # Capture immutable rect tuples per unique eid across candidate terms in small lock slices
        # so the foreground single-writer never sees a long lock hold!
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
            if self._bg_pace_s > 0.0:
                time.sleep(0.0002)

        # Pure off-lock scoring (NO LOCK HELD)
        log_b = math.log2(max(2, bs))
        scored: List[Tuple[float, int, str]] = []
        term_doc_rects: Dict[str, List[Tuple[int, Tuple[Tuple[float, float, float, float], ...]]]] = {}
        for term, (m_post, eids) in cand_eids.items():
            if self._cancel_event.is_set():
                with self._lock:
                    self._delta_recording[tenant] = False
                    self._delta_log[tenant].clear()
                    self.async_stats["cancelled"] += 1
                return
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

        # --- Phase B2: Off-Lock Dual-BIT Construction (cooperative yield between terms) ---
        built_new: Dict[str, _DominanceStatIndex] = {}
        for term in chosen:
            if self._cancel_event.is_set():
                with self._lock:
                    self._delta_recording[tenant] = False
                    self._delta_log[tenant].clear()
                    self.async_stats["cancelled"] += 1
                return
            if term in already_promoted:
                continue
            idx = _DominanceStatIndex(block_size=bs)
            for eid, rt in term_doc_rects[term]:
                for vf, vt, tf, tt in rt:
                    idx.add_rect(vf, vt, tf, tt, 1, eid)
            built_new[term] = idx
            if self._bg_pace_s > 0.0:
                time.sleep(0.0003)

        # Optional deterministic hook for adversarial concurrency testing
        if self._test_hook_after_build is not None:
            self._test_hook_after_build(tenant, start_epoch)

        # --- Phase C: Short Locked Validated Atomic Install ---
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
                    # Stale build rejected safely; existing _stat_DF[tenant] remains 100% exact!
                    self.async_stats["stale_rejected"] += 1
                    if retry_num < self._max_retries:
                        retry_needed = True
                        self.async_stats["retried"] += 1
                    return

                # Assemble candidate map from existing live promoted terms + newly built terms
                cur_df = self._stat_DF[tenant]
                new_map: Dict[str, _DominanceStatIndex] = {}
                for term in chosen:
                    if term in cur_df:
                        new_map[term] = cur_df[term]
                    elif term in built_new:
                        new_map[term] = built_new[term]

                # Replay logged deltas in (start_epoch, cur_epoch] onto newly built terms ONLY
                # (existing terms in cur_df already received those live updates!)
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
                                        # Replace any prior rects for aeid with current exact rects
                                        idx_new.remove_eid(aeid)
                                        for vf, vt, tf, tt in a_rects:
                                            idx_new.add_rect(vf, vt, tf, tt, 1, aeid)

                # Enforce strict live-BIT budget cap before atomic swap (zero violations!)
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

                # Single-reference atomic install (zero partial publication!)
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
        if self._bg_pace_s > 0.0 and not self._cancel_event.is_set():
            time.sleep(self._bg_pace_s)
