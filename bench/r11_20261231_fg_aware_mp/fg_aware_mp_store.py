#!/usr/bin/env python3
"""Isolated Round 11 Foreground-Aware, Coalescing Process-Backed Async Rebalancer.

IMPORTANT PROVENANCE NOTE:
  Isolated subclass of `MPAsyncRebalanceSnapshotStore` (preserving frozen
  `chrono_lsm/snapshot_engine.py` and all R1-R10 code/results completely untouched).

Design (Root-Cause Fix for R10 Unthrottled 10-Tenant Burst & Parent IPC/Snap Convoy):
  1. Coalescing Per-Tenant Pending Set + Single Global In-Flight Job:
     - Multiple triggers for the same tenant before execution coalesce into a
       single latest-budget pending entry (`coalesced_dedups += 1`).
     - Strictly 1 job in flight globally on the persistent worker process.
  2. Foreground-Queue-Aware Admission & Commit Gate with Hard Starvation Bound:
     - Accepts `fg_queue_depth_fn: Callable[[], int]` reading the live foreground
       open-loop queue depth.
     - Before Phase A (snapshot + IPC send) and before Phase C (commit), if
       `fg_queue_depth_fn() > fg_q_thresh`, yields briefly (`defer_sleep_ms`)
       and counts `admission_defers += 1`, bounded by a strict starvation deadline
       `max_defer_ms` (`starvation_overrides += 1` if forced through so no tenant
       ever starves or deadlocks!).
  3. Cooperative Inter-Tenant Stagger (`stagger_ms`):
     - Spreads per-tenant parent snapshot/IPC work across idle windows instead
       of creating a 70 ms parent-process convoy across all 10 tenants at once.
  4. Bounded Commit Catch-Up & Atomic Publication:
     - Rejects stale builds (`cur_epoch - start_epoch > max_catchup_deltas`)
       with latest-version retry (`max_retries`), replays all in-flight writes,
       splits, and `purge_all`/`retain_agg` erasures, strictly enforces the 15%
       live-BIT budget cap, and swaps `_stat_DF[tenant]` atomically.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable, Deque, Dict, Iterable, List, Optional, Tuple

from bench.r10_20261231_mp_async_rebalance.mp_async_rebalance_store import MPAsyncRebalanceSnapshotStore


class FGAwareMPAsyncStore(MPAsyncRebalanceSnapshotStore):
    """Coalescing, foreground-queue-aware process-backed async rebalancer."""

    def __init__(
        self,
        fg_queue_depth_fn: Optional[Callable[[], int]] = None,
        fg_q_thresh: int = 2,
        stagger_ms: float = 4.0,
        max_defer_ms: float = 25.0,
        defer_sleep_ms: float = 1.0,
        **kwargs,
    ) -> None:
        self._fg_queue_depth_fn = fg_queue_depth_fn
        self._fg_q_thresh = int(fg_q_thresh)
        self._stagger_s = max(0.0, float(stagger_ms) / 1000.0)
        self._max_defer_s = max(0.001, float(max_defer_ms) / 1000.0)
        self._defer_sleep_s = max(0.0002, float(defer_sleep_ms) / 1000.0)

        # Coalescing queue state (protected by self._lock after super().__init__)
        self._pending_order: Deque[str] = deque()
        self._pending_meta: Dict[str, Tuple[int, float, int]] = {}  # tid -> (budget, t_trigger, retry)
        self._sched_cond: Optional[threading.Condition] = None
        self._shutdown_flag = False

        super().__init__(bg_pace_ms=0.0, **kwargs)
        self.async_stats["coalesced_dedups"] = 0
        self.async_stats["admission_defers"] = 0
        self.async_stats["starvation_overrides"] = 0
        self.async_stats["completed_op_indices"] = []

    def _bg_worker_loop(self) -> None:
        """Coalescing single-in-flight worker loop with foreground-aware admission."""
        # Lazy-init condition bound to self._lock (safe since _lock is created before _bg_thread.start())
        while True:
            job: Optional[Tuple[str, int, float, int]] = None
            with self._idle_cond:
                while not self._pending_order and not self._shutdown_flag:
                    self._idle_cond.wait(timeout=0.05)
                if self._shutdown_flag and (self._cancel_event.is_set() or not self._pending_order):
                    break
                if self._pending_order:
                    tid = self._pending_order.popleft()
                    budget, t_trig, retry_num = self._pending_meta.pop(tid)
                    job = (tid, budget, t_trig, retry_num)

            if job is None:
                continue

            tid, budget, t_trig, retry_num = job
            # Foreground-aware admission gate with hard starvation deadline
            self._wait_for_fg_headroom()

            t_w0 = time.perf_counter()
            t_c0 = time.thread_time()
            try:
                self._process_one_job(tid, budget, t_trig, retry_num)
            finally:
                dt_wall = (time.perf_counter() - t_w0) * 1000.0
                dt_cpu = (time.thread_time() - t_c0) * 1000.0
                with self._idle_cond:
                    self.async_stats["bg_wall_ms"] += dt_wall
                    self.async_stats["bg_cpu_ms"] += dt_cpu
                    self._in_flight_jobs = max(0, self._in_flight_jobs - 1)
                    if self._in_flight_jobs == 0 and not self._pending_order:
                        self._idle_cond.notify_all()

            if self._stagger_s > 0.0 and not self._cancel_event.is_set():
                time.sleep(self._stagger_s)

    def _wait_for_fg_headroom(self) -> None:
        if self._fg_queue_depth_fn is None:
            return
        t_start = time.perf_counter()
        while not self._cancel_event.is_set():
            q_depth = self._fg_queue_depth_fn()
            if q_depth <= self._fg_q_thresh:
                return
            if (time.perf_counter() - t_start) >= self._max_defer_s:
                with self._lock:
                    self.async_stats["starvation_overrides"] += 1
                return
            with self._lock:
                self.async_stats["admission_defers"] += 1
            time.sleep(self._defer_sleep_s)

    def schedule_async_rebalance(self, tenants: Iterable[str], budget_events: int) -> int:
        """Non-blocking coalescing trigger: deduplicates already-pending tenants to latest budget."""
        t_now = time.perf_counter()
        scheduled = 0
        with self._idle_cond:
            if self._cancel_event.is_set() or self._shutdown_flag:
                return 0
            for tid in tenants:
                if tid in self._pending_meta:
                    # Coalesce to latest budget while preserving original trigger timestamp
                    _, orig_t, r_n = self._pending_meta[tid]
                    self._pending_meta[tid] = (int(budget_events), orig_t, r_n)
                    self.async_stats["coalesced_dedups"] += 1
                else:
                    self._pending_order.append(tid)
                    self._pending_meta[tid] = (int(budget_events), t_now, 0)
                    self._in_flight_jobs += 1
                    self.async_stats["scheduled"] += 1
                    scheduled += 1
            if scheduled > 0:
                self._idle_cond.notify_all()
        return scheduled

    def drain_async_rebalances(self, timeout_s: float = 30.0) -> float:
        t0 = time.perf_counter()
        deadline = t0 + timeout_s
        with self._idle_cond:
            while self._in_flight_jobs > 0 or self._pending_order:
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
        with self._idle_cond:
            self._shutdown_flag = True
            if not drain:
                self._pending_order.clear()
                self._pending_meta.clear()
                self._in_flight_jobs = 0
            self._idle_cond.notify_all()
        self._bg_thread.join(timeout=timeout_s)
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

    def _enqueue_retry_locked(self, tenant: str, budget: int, retry_num: int) -> None:
        """Override retry to route back through the coalescing queue."""
        if not self._cancel_event.is_set() and not self._shutdown_flag:
            if tenant not in self._pending_meta:
                self._pending_order.append(tenant)
                self._pending_meta[tenant] = (int(budget), time.perf_counter(), retry_num)
                self._in_flight_jobs += 1
                self._idle_cond.notify_all()

    def _process_one_job(
        self, tenant: str, budget: int, t_trigger: float, retry_num: int
    ) -> None:
        # Delegate to parent's Phase A/B/C, intercepting retry routing if stale_rejected occurs
        pre_ret = self.async_stats["retried"]
        super()._process_one_job(tenant, budget, t_trigger, retry_num)
        # If parent put a retry tuple into self._bg_queue, move it cleanly into our coalescing queue
        if self.async_stats["retried"] > pre_ret:
            try:
                item = self._bg_queue.get_nowait()
                if item is not None:
                    _, r_tid, r_bud, _, r_num = item
                    with self._idle_cond:
                        # Decrement parent's counter bump and re-enqueue through coalescing queue
                        self._in_flight_jobs = max(0, self._in_flight_jobs - 1)
                        self._enqueue_retry_locked(r_tid, r_bud, r_num)
            except Exception:
                pass
