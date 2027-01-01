#!/usr/bin/env python3
"""Isolated Round 7 Policy Extension Module for Sliding-Window & Exponential-Decay Telemetry.

IMPORTANT PROVENANCE NOTE:
  This module is an isolated Round 7 extension that subclasses `ChronoSnapshotStore`
  from the frozen `chrono_lsm/snapshot_engine.py` WITHOUT modifying the frozen
  engine, prior benchmark scripts, or prior raw JSON artifacts.

Policies implemented over identical candidate terms, identical cost-based knapsack
formula, identical 15% per-tenant DF event budget, and identical rebalance schedule:
  1. `cumulative` (frozen `ChronoSnapshotStore._term_q_freq` monotonic counter)
  2. `sliding_window` (bounded FIFO deque of last `W` queries per tenant, W=300)
  3. `exp_decay` (lazy exact exponential decay with half-life `H` queries, H=150,
     decay factor lambda = 2^(-1/H) applied on query arrival in O(|q|) time)
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from typing import Deque, Dict, Iterable, List, Optional, Set, Tuple

from chrono_lsm.snapshot_engine import ChronoSnapshotStore, Evidence, tokenize


class TelemetryPolicySnapshotStore(ChronoSnapshotStore):
    """Isolated subclass adding sliding-window and exponential-decay query telemetry.

    Core indexing, bitemporal visibility, BM25 scoring, Dual-BIT dominance sums,
    strict budget enforcement, and CoW erasure are inherited verbatim from the
    frozen `ChronoSnapshotStore`.
    """

    def __init__(
        self,
        telemetry_mode: str = "cumulative",
        window_size: int = 300,
        half_life: float = 150.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if telemetry_mode not in ("cumulative", "sliding_window", "exp_decay"):
            raise ValueError(f"Unsupported telemetry_mode: {telemetry_mode}")
        self.telemetry_mode = telemetry_mode
        self.window_size = int(window_size)
        self.half_life = float(half_life)
        self._decay_lambda = 2.0 ** (-1.0 / max(1.0, self.half_life))

        # Sliding-window state per tenant: deque of frozensets of query tokens + live counts
        self._win_deques: Dict[str, Deque[Tuple[str, ...]]] = defaultdict(deque)
        self._win_counts: Dict[str, Counter] = defaultdict(Counter)

        # Exponential-decay state per tenant: lazy exact decay using per-tenant query step
        self._exp_step: Dict[str, int] = defaultdict(int)
        self._exp_score: Dict[str, Dict[str, float]] = defaultdict(dict)
        self._exp_last_step: Dict[str, Dict[str, int]] = defaultdict(dict)

    def _record_query_telemetry(self, tenant: str, terms: Iterable[str]) -> None:
        if self.telemetry_mode == "cumulative":
            return
        uniq = tuple(set(terms))
        if not uniq:
            return
        if self.telemetry_mode == "sliding_window":
            dq = self._win_deques[tenant]
            cnt = self._win_counts[tenant]
            dq.append(uniq)
            for w in uniq:
                cnt[w] += 1
            while len(dq) > self.window_size:
                old = dq.popleft()
                for w in old:
                    v = cnt[w] - 1
                    if v <= 0:
                        cnt.pop(w, None)
                    else:
                        cnt[w] = v
        elif self.telemetry_mode == "exp_decay":
            step = self._exp_step[tenant] + 1
            self._exp_step[tenant] = step
            sc_map = self._exp_score[tenant]
            ls_map = self._exp_last_step[tenant]
            lam = self._decay_lambda
            for w in uniq:
                prev_s = sc_map.get(w, 0.0)
                if prev_s > 0.0:
                    dt = step - ls_map[w]
                    if dt > 0:
                        prev_s *= (lam ** dt)
                sc_map[w] = prev_s + 1.0
                ls_map[w] = step

    def reset_telemetry(self, tenant: str) -> None:
        self._term_q_freq[tenant].clear()
        self._term_stats_freq[tenant].clear()
        self._win_deques[tenant].clear()
        self._win_counts[tenant].clear()
        self._exp_step[tenant] = 0
        self._exp_score[tenant].clear()
        self._exp_last_step[tenant].clear()

    def snapshot_stats(
        self,
        tenant: str,
        terms: Iterable[str],
        v_q: float,
        t_q: float,
    ) -> Tuple[int, float, Dict[str, int]]:
        t_list = list(terms)
        self._record_query_telemetry(tenant, t_list)
        return super().snapshot_stats(tenant, t_list, v_q, t_q)

    def recall(
        self,
        tenant: str,
        query: str,
        top_k: int = 10,
        as_of_valid: Optional[float] = None,
        as_of_tx: Optional[float] = None,
    ) -> List[Tuple[Evidence, float]]:
        if as_of_valid is not None or as_of_tx is not None:
            self._record_query_telemetry(tenant, tokenize(query))
        return super().recall(
            tenant, query, top_k=top_k, as_of_valid=as_of_valid, as_of_tx=as_of_tx
        )

    def rebalance_adaptive_index(
        self, tenant: str, budget_events: Optional[int] = None, c_maint_weight: float = 0.25
    ) -> Dict[str, int]:
        """Rebalance using the exact same cost-based knapsack & strict budget as parent,
        substituting sliding-window or exponentially decayed query counts for `_term_q_freq`.
        """
        if self.telemetry_mode == "cumulative":
            return super().rebalance_adaptive_index(
                tenant, budget_events=budget_events, c_maint_weight=c_maint_weight
            )

        saved_q = self._term_q_freq[tenant]
        try:
            if self.telemetry_mode == "sliding_window":
                eff_q: Dict[str, float] = {
                    w: float(c) for w, c in self._win_counts[tenant].items() if c > 0
                }
            else:
                # Materialize exact decayed weights at current tenant step
                step = self._exp_step[tenant]
                lam = self._decay_lambda
                sc_map = self._exp_score[tenant]
                ls_map = self._exp_last_step[tenant]
                eff_q = {}
                for w, val in sc_map.items():
                    dt = step - ls_map[w]
                    decayed = val * (lam ** dt) if dt > 0 else val
                    if decayed > 1e-4:
                        eff_q[w] = decayed
            self._term_q_freq[tenant] = eff_q
            return super().rebalance_adaptive_index(
                tenant, budget_events=budget_events, c_maint_weight=c_maint_weight
            )
        finally:
            self._term_q_freq[tenant] = saved_q
