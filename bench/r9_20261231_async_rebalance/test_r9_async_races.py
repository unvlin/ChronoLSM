#!/usr/bin/env python3
"""Adversarial Concurrency, Stale-Build, Erasure-Race & Oracle Tests for AsyncRebalanceSnapshotStore."""
from __future__ import annotations

import random
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bench.r9_20261231_async_rebalance.async_rebalance_store import AsyncRebalanceSnapshotStore
from chrono_lsm.snapshot_engine import INF
from tests.test_snapshot_reference import ExhaustiveBitemporalReference


class TestR9AsyncRebalanceRaces(unittest.TestCase):
    def _verify_oracle_parity(self, store, ref, tenant, queries, points):
        for q in queries:
            terms = q.split()
            for vq, tq in points:
                en, ea, edf = ref.snapshot_stats(tenant, terms, vq, tq)
                gn, ga, gdf = store.snapshot_stats(tenant, terms, vq, tq)
                self.assertEqual(en, gn, f"N mismatch at ({vq},{tq})")
                self.assertAlmostEqual(ea, ga, places=9)
                for t in terms:
                    self.assertEqual(edf.get(t, 0), gdf.get(t, 0), f"DF({t}) mismatch at ({vq},{tq})")
                exp = ref.recall(tenant, q, 10, vq, tq)
                got = [(ev.eid, sc) for ev, sc in store.recall(tenant, q, 10, as_of_valid=vq, as_of_tx=tq)]
                self.assertEqual([e for e, _ in exp], [g for g, _ in got], f"Top-K mismatch for {q} at ({vq},{tq})")
                for (_, es), (_, gs) in zip(exp, got):
                    self.assertAlmostEqual(es, gs, places=9)

    def test_1_write_split_erase_purge_all_and_retain_agg_during_inflight_build(self):
        """Inject concurrent writes, retroactive splits, purge_all, and retain_agg AFTER off-lock build and BEFORE atomic install."""
        store = AsyncRebalanceSnapshotStore(
            telemetry_mode="sliding_window", window_size=20,
            df_promote_threshold=10**9, adaptive_budget_events=500,
            max_catchup_deltas=64,
        )
        ref = ExhaustiveBitemporalReference()
        t = "t0"
        eids = []
        for i in range(40):
            txt = f"alpha beta gamma doc{i} sent{i}tok" if i % 2 == 0 else f"alpha delta epsilon doc{i} sent{i}tok"
            ev = store.write(t, f"ent_{i}", txt, valid_from=float(i + 1), valid_to=INF, tx_time=float(i + 1))
            ref.record_write(ev.eid, t, f"ent_{i}", txt, float(i + 1), INF, float(i + 1))
            eids.append(ev.eid)

        # Query alpha/beta/delta so they are candidates for promotion
        for _ in range(10):
            store.snapshot_stats(t, ["alpha", "beta", "delta"], 50.0, 50.0)

        injected = {"done": False}
        def hook_after_build(tenant, start_epoch):
            if injected["done"]:
                return
            injected["done"] = True
            # Concurrent retroactive split + new write + purge_all + retain_agg BEFORE Phase C commit!
            ev_split = store.write(t, "ent_0", "alpha beta retro_split", valid_from=10.0, valid_to=25.0, tx_time=100.0)
            ref.record_write(ev_split.eid, t, "ent_0", "alpha beta retro_split", 10.0, 25.0, 100.0)
            ev_new = store.write(t, "ent_new", "alpha delta fresh_write", valid_from=5.0, valid_to=INF, tx_time=101.0)
            ref.record_write(ev_new.eid, t, "ent_new", "alpha delta fresh_write", 5.0, INF, 101.0)
            store.erase(t, eids[2], mode="purge_all")
            ref.record_erase(eids[2], t, "purge_all")
            store.erase(t, eids[4], mode="retain_agg")
            ref.record_erase(eids[4], t, "retain_agg")

        store._test_hook_after_build = hook_after_build
        store.schedule_async_rebalance([t], budget_events=500)
        store.drain_async_rebalances(timeout_s=5.0)
        store.shutdown_async(drain=True)

        self.assertTrue(injected["done"])
        self.assertEqual(store.async_stats["completed"], 1)
        self.assertEqual(store.async_stats["stale_rejected"], 0)
        # Budget strictly honored
        live_ev = sum(idx.live_event_count() for idx in store._stat_DF[t].values())
        self.assertLessEqual(live_ev, 500)
        # Erased sentinels must NEVER reappear
        self.assertEqual(store.recall(t, "sent2tok", top_k=5), [])
        self.assertEqual(store.recall(t, "sent4tok", top_k=5), [])
        # Exact oracle parity across pre-split, split-window, and post-erasure points
        self._verify_oracle_parity(
            store, ref, t,
            queries=["alpha beta", "alpha delta", "gamma epsilon"],
            points=[(15.0, 50.0), (15.0, 105.0), (30.0, 105.0), (60.0, 105.0)],
        )

    def test_2_forced_stale_build_rejected_and_retried_cleanly(self):
        """Force staleness (max_catchup_deltas=0) with a concurrent write during build; verify rejection + retry + exactness."""
        store = AsyncRebalanceSnapshotStore(
            telemetry_mode="exp_decay", half_life=10.0,
            df_promote_threshold=10**9, adaptive_budget_events=300,
            max_catchup_deltas=0, max_retries=1,
        )
        ref = ExhaustiveBitemporalReference()
        t = "t_stale"
        for i in range(25):
            txt = f"omega psi term{i}"
            ev = store.write(t, f"e_{i}", txt, valid_from=float(i + 1), valid_to=INF, tx_time=float(i + 1))
            ref.record_write(ev.eid, t, f"e_{i}", txt, float(i + 1), INF, float(i + 1))
        for _ in range(8):
            store.snapshot_stats(t, ["omega", "psi"], 30.0, 30.0)

        calls = {"n": 0}
        def hook_once(tenant, start_epoch):
            calls["n"] += 1
            if calls["n"] == 1:
                ev = store.write(t, "e_extra", "omega psi extra", valid_from=1.0, valid_to=INF, tx_time=99.0)
                ref.record_write(ev.eid, t, "e_extra", "omega psi extra", 1.0, INF, 99.0)

        store._test_hook_after_build = hook_once
        store.schedule_async_rebalance([t], budget_events=300)
        store.drain_async_rebalances(timeout_s=5.0)
        store.shutdown_async(drain=True)

        self.assertEqual(store.async_stats["stale_rejected"], 1)
        self.assertEqual(store.async_stats["retried"], 1)
        self.assertEqual(store.async_stats["completed"], 1)
        self._verify_oracle_parity(store, ref, t, ["omega psi"], [(15.0, 50.0), (30.0, 100.0)])

    def test_3_budget_enforced_under_catchup_writes_and_concurrent_readers(self):
        """Tight budget + concurrent reader/writer threads during async install; verify 0 exceptions and strict budget."""
        budget = 40
        store = AsyncRebalanceSnapshotStore(
            telemetry_mode="sliding_window", window_size=15,
            df_promote_threshold=10**9, adaptive_budget_events=budget,
            max_catchup_deltas=128,
        )
        t = "t_tight"
        for i in range(30):
            store.write(t, f"k_{i}", "hot1 hot2 hot3 filler", valid_from=float(i + 1), valid_to=INF, tx_time=float(i + 1))
        for _ in range(10):
            store.snapshot_stats(t, ["hot1", "hot2", "hot3"], 40.0, 40.0)

        errs = []
        stop = threading.Event()
        def reader():
            while not stop.is_set():
                try:
                    store.recall(t, "hot1 hot2", top_k=5, as_of_valid=20.0, as_of_tx=35.0)
                    store.snapshot_stats(t, ["hot1", "hot3"], 20.0, 35.0)
                except Exception as e:
                    errs.append(e)

        rt = threading.Thread(target=reader, daemon=True)
        rt.start()
        store.schedule_async_rebalance([t], budget_events=budget)
        for j in range(15):
            store.write(t, f"k_new_{j}", "hot1 hot2 hot3", valid_from=float(50 + j), valid_to=INF, tx_time=float(50 + j))
        store.drain_async_rebalances(timeout_s=5.0)
        stop.set()
        rt.join(timeout=2.0)
        store.shutdown_async(drain=True)

        self.assertEqual(errs, [])
        live_ev = sum(idx.live_event_count() for idx in store._stat_DF[t].values())
        self.assertLessEqual(live_ev, budget)

    def test_4_cancellation_and_clean_shutdown(self):
        """Cancel in-flight jobs without draining and confirm worker exits cleanly with intact store."""
        store = AsyncRebalanceSnapshotStore(
            telemetry_mode="sliding_window", window_size=10,
            df_promote_threshold=10**9, adaptive_budget_events=200,
        )
        for ti in range(5):
            tid = f"tc_{ti}"
            for i in range(20):
                store.write(tid, f"e_{i}", "foo bar baz", valid_from=float(i + 1), valid_to=INF, tx_time=float(i + 1))
            store.snapshot_stats(tid, ["foo", "bar"], 15.0, 25.0)

        store.schedule_async_rebalance([f"tc_{i}" for i in range(5)], budget_events=200)
        store.shutdown_async(drain=False, timeout_s=5.0)
        self.assertFalse(store._bg_thread.is_alive())
        # Store must still answer exact queries after cancellation
        n, _, dfs = store.snapshot_stats("tc_0", ["foo"], 25.0, 25.0)
        self.assertEqual(n, 20)
        self.assertEqual(dfs["foo"], 20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
