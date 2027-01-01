#!/usr/bin/env python3
"""Adversarial Coalescing, Starvation-Bound, Erasure-Race & Oracle Tests (R11)."""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bench.r11_20261231_fg_aware_mp.fg_aware_mp_store import FGAwareMPAsyncStore
from chrono_lsm.snapshot_engine import INF
from tests.test_snapshot_reference import ExhaustiveBitemporalReference


class TestR11FGAwareMPRaces(unittest.TestCase):
    def _verify_oracle_parity(self, store, ref, tenant, queries, points):
        for q in queries:
            terms = q.split()
            for vq, tq in points:
                en, ea, edf = ref.snapshot_stats(tenant, terms, vq, tq)
                gn, ga, gdf = store.snapshot_stats(tenant, terms, vq, tq)
                self.assertEqual(en, gn)
                self.assertAlmostEqual(ea, ga, places=9)
                for t in terms:
                    self.assertEqual(edf.get(t, 0), gdf.get(t, 0))
                exp = ref.recall(tenant, q, 10, vq, tq)
                got = [(ev.eid, sc) for ev, sc in store.recall(tenant, q, 10, as_of_valid=vq, as_of_tx=tq)]
                self.assertEqual([e for e, _ in exp], [g for g, _ in got])

    def test_1_coalescing_dedup_and_starvation_override_no_deadlock(self):
        """Busy foreground queue must defer briefly then force admission via starvation override (zero deadlock)."""
        busy = {"q": 10}
        store = FGAwareMPAsyncStore(
            fg_queue_depth_fn=lambda: busy["q"],
            fg_q_thresh=1, stagger_ms=0.0, max_defer_ms=10.0, defer_sleep_ms=2.0,
            telemetry_mode="sliding_window", window_size=15,
            df_promote_threshold=10**9, adaptive_budget_events=300,
        )
        t = "t_coal"
        for i in range(25):
            store.write(t, f"e_{i}", "alpha beta gamma", valid_from=float(i + 1), valid_to=INF, tx_time=float(i + 1))
        for _ in range(8):
            store.snapshot_stats(t, ["alpha", "beta"], 30.0, 30.0)

        # Schedule duplicate triggers for the same tenant rapidly -> should coalesce!
        store.schedule_async_rebalance([t], budget_events=250)
        store.schedule_async_rebalance([t], budget_events=300)
        store.schedule_async_rebalance([t], budget_events=300)
        store.drain_async_rebalances(timeout_s=5.0)
        store.shutdown_async(drain=True)

        self.assertGreaterEqual(store.async_stats["completed"], 1)
        self.assertGreaterEqual(store.async_stats["admission_defers"], 1)
        self.assertGreaterEqual(store.async_stats["starvation_overrides"], 1)
        self.assertFalse(store._worker_proc.is_alive())

    def test_2_erasure_and_retro_split_race_under_fg_aware_commit(self):
        store = FGAwareMPAsyncStore(
            fg_queue_depth_fn=lambda: 0,
            fg_q_thresh=2, stagger_ms=0.0, max_defer_ms=20.0,
            telemetry_mode="sliding_window", window_size=20,
            df_promote_threshold=10**9, adaptive_budget_events=500,
            max_catchup_deltas=64,
        )
        ref = ExhaustiveBitemporalReference()
        t = "t_race"
        eids = []
        for i in range(35):
            txt = f"alpha beta doc{i} sent{i}tok"
            ev = store.write(t, f"ent_{i}", txt, valid_from=float(i + 1), valid_to=INF, tx_time=float(i + 1))
            ref.record_write(ev.eid, t, f"ent_{i}", txt, float(i + 1), INF, float(i + 1))
            eids.append(ev.eid)
        for _ in range(10):
            store.snapshot_stats(t, ["alpha", "beta"], 40.0, 40.0)

        injected = {"done": False}
        def hook(tenant, start_epoch):
            if injected["done"]:
                return
            injected["done"] = True
            ev_s = store.write(t, "ent_0", "alpha beta retro", valid_from=5.0, valid_to=15.0, tx_time=100.0)
            ref.record_write(ev_s.eid, t, "ent_0", "alpha beta retro", 5.0, 15.0, 100.0)
            store.erase(t, eids[3], mode="purge_all")
            ref.record_erase(eids[3], t, "purge_all")
            store.erase(t, eids[5], mode="retain_agg")
            ref.record_erase(eids[5], t, "retain_agg")

        store._test_hook_after_build = hook
        store.schedule_async_rebalance([t], budget_events=500)
        store.drain_async_rebalances(timeout_s=5.0)
        store.shutdown_async(drain=True)

        self.assertTrue(injected["done"])
        self.assertEqual(store.async_stats["completed"], 1)
        self.assertEqual(store.recall(t, "sent3tok", top_k=5), [])
        self.assertEqual(store.recall(t, "sent5tok", top_k=5), [])
        self.assertLessEqual(sum(idx.live_event_count() for idx in store._stat_DF[t].values()), 500)
        self._verify_oracle_parity(store, ref, t, ["alpha beta"], [(10.0, 50.0), (10.0, 105.0), (30.0, 105.0)])

    def test_3_forced_stale_build_rejected_and_retried(self):
        store = FGAwareMPAsyncStore(
            fg_queue_depth_fn=lambda: 0,
            stagger_ms=0.0, telemetry_mode="exp_decay", half_life=10.0,
            df_promote_threshold=10**9, adaptive_budget_events=300,
            max_catchup_deltas=0, max_retries=1,
        )
        ref = ExhaustiveBitemporalReference()
        t = "t_stale"
        for i in range(20):
            ev = store.write(t, f"k_{i}", "omega psi", valid_from=float(i + 1), valid_to=INF, tx_time=float(i + 1))
            ref.record_write(ev.eid, t, f"k_{i}", "omega psi", float(i + 1), INF, float(i + 1))
        for _ in range(8):
            store.snapshot_stats(t, ["omega", "psi"], 25.0, 25.0)

        calls = {"n": 0}
        def hook(tenant, start_epoch):
            calls["n"] += 1
            if calls["n"] == 1:
                ev = store.write(t, "k_extra", "omega psi", valid_from=1.0, valid_to=INF, tx_time=99.0)
                ref.record_write(ev.eid, t, "k_extra", "omega psi", 1.0, INF, 99.0)

        store._test_hook_after_build = hook
        store.schedule_async_rebalance([t], budget_events=300)
        store.drain_async_rebalances(timeout_s=5.0)
        store.shutdown_async(drain=True)

        self.assertEqual(store.async_stats["stale_rejected"], 1)
        self.assertEqual(store.async_stats["retried"], 1)
        self.assertEqual(store.async_stats["completed"], 1)
        self._verify_oracle_parity(store, ref, t, ["omega psi"], [(15.0, 50.0), (25.0, 100.0)])

    def test_4_cancellation_and_clean_shutdown(self):
        store = FGAwareMPAsyncStore(
            fg_queue_depth_fn=lambda: 0,
            stagger_ms=5.0, telemetry_mode="sliding_window", window_size=10,
            df_promote_threshold=10**9, adaptive_budget_events=200,
        )
        for ti in range(4):
            tid = f"tc_{ti}"
            for i in range(15):
                store.write(tid, f"e_{i}", "foo bar", valid_from=float(i + 1), valid_to=INF, tx_time=float(i + 1))
            store.snapshot_stats(tid, ["foo", "bar"], 15.0, 25.0)

        store.schedule_async_rebalance([f"tc_{i}" for i in range(4)], budget_events=200)
        store.shutdown_async(drain=False, timeout_s=5.0)
        self.assertFalse(store._bg_thread.is_alive())
        self.assertFalse(store._worker_proc.is_alive())
        n, _, dfs = store.snapshot_stats("tc_0", ["foo"], 25.0, 25.0)
        self.assertEqual(n, 15)
        self.assertEqual(dfs["foo"], 15)


if __name__ == "__main__":
    unittest.main(verbosity=2)
