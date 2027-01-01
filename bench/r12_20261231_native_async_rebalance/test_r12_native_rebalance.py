#!/usr/bin/env python3
"""Adversarial Equivalence, Concurrency Race, Budget & Memory-Leak Test Suite for R12 Native Rebalancer."""
from __future__ import annotations

import gc
import random
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bench.r12_20261231_native_async_rebalance.native_async_store import (
    NativeAsyncRebalanceStore,
    NativeDominanceStatIndex,
    build_and_load_native_lib,
)
from chrono_lsm.snapshot_engine import INF, _DominanceStatIndex
from tests.test_snapshot_reference import ExhaustiveBitemporalReference


def test_1_native_vs_python_index_equivalence() -> None:
    """Bit-exact numerical, event, and deletion equivalence vs Python _DominanceStatIndex."""
    lib = build_and_load_native_lib(force_rebuild=True)
    lib.clsm_native_reset_peak_bytes()
    rng = random.Random(20261231)

    py_idx = _DominanceStatIndex(block_size=16)
    na_idx = NativeDominanceStatIndex(block_size=16)

    # 1. Insert 220 rectangles including finite, half-open, and out-of-order tx
    eids = list(range(1, 221))
    for eid in eids:
        vl = float(rng.randint(0, 40))
        vr = INF if rng.random() < 0.3 else vl + float(rng.randint(1, 30))
        tl = float(rng.randint(0, 50))
        tr = INF if rng.random() < 0.3 else tl + float(rng.randint(1, 25))
        py_idx.add_rect(vl, vr, tl, tr, 1, eid)
        na_idx.add_rect(vl, vr, tl, tr, 1, eid)

    assert na_idx.live_event_count() == py_idx.live_event_count()
    assert na_idx.event_count() == py_idx.event_count()

    # Query full grid before erasures
    for v_q in [0.0, 5.0, 15.0, 30.0, 50.0, 80.0]:
        for t_q in [0.0, 10.0, 25.0, 45.0, 70.0, 100.0]:
            assert na_idx.query(v_q, t_q) == py_idx.query(v_q, t_q), (
                f"Pre-erase mismatch at ({v_q},{t_q}): {na_idx.query(v_q, t_q)} vs {py_idx.query(v_q, t_q)}"
            )

    # 2. Reverse-order remove_eid (triggers multi-level Bentley-Saxe _LogarithmicNegBuffer merges)
    for eid in reversed(range(1, 140)):
        r_py = py_idx.remove_eid(eid)
        r_na = na_idx.remove_eid(eid)
        assert r_na == r_py, f"remove_eid({eid}) mismatch: {r_na} vs {r_py}"

    assert na_idx.live_event_count() == py_idx.live_event_count()
    assert na_idx.event_count() == py_idx.event_count()

    for v_q in [0.0, 5.0, 15.0, 30.0, 50.0, 80.0]:
        for t_q in [0.0, 10.0, 25.0, 45.0, 70.0, 100.0]:
            assert na_idx.query(v_q, t_q) == py_idx.query(v_q, t_q), (
                f"Post-remove mismatch at ({v_q},{t_q})"
            )

    # 3. detach_eid_anonymously (retain_agg path)
    for eid in range(140, 180):
        d_py = sorted(py_idx.detach_eid_anonymously(eid))
        d_na = sorted(na_idx.detach_eid_anonymously(eid))
        assert d_na == d_py, f"detach_eid({eid}) mismatch: {d_na} vs {d_py}"

    assert na_idx.live_event_count() == py_idx.live_event_count()
    for v_q in [0.0, 15.0, 40.0, 80.0]:
        for t_q in [0.0, 20.0, 50.0, 100.0]:
            assert na_idx.query(v_q, t_q) == py_idx.query(v_q, t_q)

    assert na_idx.native_bytes() > 0
    na_idx.close()
    gc.collect()
    assert lib.clsm_native_live_bytes() == 0, f"Native leak: {lib.clsm_native_live_bytes()} bytes"
    print("PASS test_1_native_vs_python_index_equivalence")


def test_2_store_equivalence_with_oracle() -> None:
    """Full NativeAsyncRebalanceStore vs ExhaustiveBitemporalReference oracle."""
    store = NativeAsyncRebalanceStore(
        telemetry_mode="sliding_window",
        window_size=20,
        df_promote_threshold=10**9,
        adaptive_budget_events=200,
    )
    ref = ExhaustiveBitemporalReference()
    try:
        terms = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
        rng = random.Random(42)
        eids = []
        for i in range(1, 81):
            ek = f"ent_{i % 20}"
            txt = " ".join(rng.sample(terms, k=3)) + f" doc{i}"
            vf = float((i % 15) * 2)
            vt = INF if i % 3 else vf + 10.0
            tx = float(i)
            ev = store.write("t1", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
            ref.record_write(ev.eid, "t1", ek, txt, vf, vt, tx)
            eids.append(ev.eid)

        # Query to warm telemetry, then trigger native async rebalance
        for _ in range(15):
            store.recall("t1", "alpha beta", top_k=10, as_of_valid=12.0, as_of_tx=50.0)
        store.schedule_async_rebalance(["t1"], budget_events=200)
        store.drain_async_rebalances(timeout_s=5.0)
        assert store.async_stats["completed"] >= 1
        assert any(isinstance(v, NativeDominanceStatIndex) for v in store._stat_DF["t1"].values())

        # Mix purge_all and retain_agg erasures + retroactive corrections
        for eid in eids[5:15]:
            store.erase("t1", eid, mode="purge_all")
            ref.record_erase(eid, "t1", "purge_all")
        for eid in eids[20:30]:
            store.erase("t1", eid, mode="retain_agg")
            ref.record_erase(eid, "t1", "retain_agg")

        ev_c = store.write("t1", "ent_1", "alpha gamma correction", valid_from=4.0, valid_to=14.0, tx_time=90.0)
        ref.record_write(ev_c.eid, "t1", "ent_1", "alpha gamma correction", 4.0, 14.0, 90.0)

        # Trigger another native rebalance after erasures
        store.schedule_async_rebalance(["t1"], budget_events=200)
        store.drain_async_rebalances(timeout_s=5.0)

        for q in ["alpha beta", "gamma delta", "alpha gamma", "epsilon zeta"]:
            for v_q in [2.0, 10.0, 20.0, 50.0]:
                for t_q in [15.0, 45.0, 95.0]:
                    got = [(e.eid, sc) for e, sc in store.recall("t1", q, top_k=10, as_of_valid=v_q, as_of_tx=t_q)]
                    exp = ref.recall("t1", q, 10, v_q, t_q)
                    assert [x[0] for x in got] == [x[0] for x in exp], f"Rank mismatch for {q} ({v_q},{t_q})"
                    for (_, gs), (_, es) in zip(got, exp):
                        assert abs(gs - es) < 1e-12, f"Score diff {abs(gs - es)}"
    finally:
        store.shutdown_async(drain=True)
    print("PASS test_2_store_equivalence_with_oracle")


def test_3_adversarial_concurrent_write_erase_race() -> None:
    """Inject concurrent write, retroactive split, purge_all & retain_agg between native build and commit."""
    store = NativeAsyncRebalanceStore(
        telemetry_mode="sliding_window",
        window_size=20,
        df_promote_threshold=10**9,
        adaptive_budget_events=300,
    )
    ref = ExhaustiveBitemporalReference()
    try:
        for i in range(1, 41):
            txt = f"alpha beta term{i % 5} sentinel{i:03d}"
            ev = store.write("t1", f"e{i % 10}", txt, valid_from=0.0, valid_to=INF, tx_time=float(i))
            ref.record_write(ev.eid, "t1", f"e{i % 10}", txt, 0.0, INF, float(i))

        for _ in range(10):
            store.recall("t1", "alpha beta", top_k=10, as_of_valid=5.0, as_of_tx=30.0)

        injected = []

        def hook(tenant: str, start_epoch: int) -> None:
            if injected:
                return
            injected.append((tenant, start_epoch))
            # Concurrent mutations arriving while native build is ready to commit!
            store.erase("t1", 5, mode="purge_all")
            ref.record_erase(5, "t1", "purge_all")
            store.erase("t1", 6, mode="retain_agg")
            ref.record_erase(6, "t1", "retain_agg")
            ev_s = store.write("t1", "e1", "alpha beta split_update", valid_from=5.0, valid_to=15.0, tx_time=50.0)
            ref.record_write(ev_s.eid, "t1", "e1", "alpha beta split_update", 5.0, 15.0, 50.0)

        store._test_hook_after_build = hook
        store.schedule_async_rebalance(["t1"], budget_events=300)
        store.drain_async_rebalances(timeout_s=5.0)
        assert len(injected) == 1
        assert store.async_stats["completed"] == 1

        # Verify zero purged sentinel leak & 100% oracle match
        assert store.recall("t1", "sentinel005", top_k=5, as_of_valid=10.0, as_of_tx=60.0) == []
        for v_q in [0.0, 6.0, 20.0]:
            for t_q in [10.0, 35.0, 60.0]:
                got = [(e.eid, sc) for e, sc in store.recall("t1", "alpha beta", top_k=10, as_of_valid=v_q, as_of_tx=t_q)]
                exp = ref.recall("t1", "alpha beta", 10, v_q, t_q)
                assert [x[0] for x in got] == [x[0] for x in exp]
                for (_, gs), (_, es) in zip(got, exp):
                    assert abs(gs - es) < 1e-12
    finally:
        store.shutdown_async(drain=True)
    print("PASS test_3_adversarial_concurrent_write_erase_race")


def test_4_stale_retry_cancel_and_zero_leak() -> None:
    """Verify stale epoch rejection + bounded retry, cancel/shutdown safety, and 0 native leaks."""
    lib = build_and_load_native_lib()
    gc.collect()
    base_bytes = lib.clsm_native_live_bytes()

    store = NativeAsyncRebalanceStore(
        max_catchup_deltas=3,
        max_retries=2,
        telemetry_mode="sliding_window",
        window_size=20,
        df_promote_threshold=10**9,
        adaptive_budget_events=200,
    )
    try:
        for i in range(1, 31):
            store.write("t1", f"e{i}", f"alpha beta w{i}", valid_from=0.0, valid_to=INF, tx_time=float(i))
        for _ in range(5):
            store.recall("t1", "alpha beta", top_k=5, as_of_valid=5.0, as_of_tx=25.0)

        fired = [0]

        def stale_hook(tenant: str, start_epoch: int) -> None:
            if fired[0] == 0:
                fired[0] += 1
                # Exceed max_catchup_deltas=3 to force stale_rejected + retry
                for k in range(5):
                    store.write("t1", f"extra_{k}", "alpha beta", valid_from=0.0, valid_to=INF, tx_time=40.0 + k)

        store._test_hook_after_build = stale_hook
        store.schedule_async_rebalance(["t1"], budget_events=200)
        store.drain_async_rebalances(timeout_s=5.0)
        assert store.async_stats["stale_rejected"] >= 1
        assert store.async_stats["retried"] >= 1
        assert store.async_stats["completed"] >= 1
    finally:
        store.shutdown_async(drain=False)

    # Clear store references and verify zero native byte leak
    store._stat_DF.clear()
    del store
    gc.collect()
    after_bytes = lib.clsm_native_live_bytes()
    assert after_bytes == base_bytes, f"Native leak detected: before={base_bytes}, after={after_bytes}"
    print("PASS test_4_stale_retry_cancel_and_zero_leak")


def test_5_strict_budget_including_transient_copies() -> None:
    """Verify strict budget cap on live events and bounded transient build copies."""
    store = NativeAsyncRebalanceStore(
        telemetry_mode="sliding_window",
        window_size=20,
        df_promote_threshold=10**9,
        adaptive_budget_events=40,
    )
    try:
        for i in range(1, 61):
            store.write("t1", f"e{i % 15}", f"alpha beta gamma delta d{i}", valid_from=0.0, valid_to=float(i + 5), tx_time=float(i))
        for q in ["alpha beta", "gamma delta"]:
            for _ in range(10):
                store.recall("t1", q, top_k=5, as_of_valid=5.0, as_of_tx=50.0)

        budget = 40
        store.schedule_async_rebalance(["t1"], budget_events=budget)
        store.drain_async_rebalances(timeout_s=5.0)

        live_ev = sum(idx.live_event_count() for idx in store._stat_DF["t1"].values())
        assert live_ev <= budget, f"Live budget violated: {live_ev} > {budget}"
        assert store.async_stats["max_live_events_observed"] <= budget
        assert store.async_stats["native_peak_transient_events"] <= budget
        assert store.async_stats["max_total_events_with_transient"] <= 2 * budget
        mem = store.native_memory_stats()
        assert mem["peak_native_bytes"] >= mem["live_native_bytes"]
    finally:
        store.shutdown_async(drain=True)
    print("PASS test_5_strict_budget_including_transient_copies")


if __name__ == "__main__":
    test_1_native_vs_python_index_equivalence()
    test_2_store_equivalence_with_oracle()
    test_3_adversarial_concurrent_write_erase_race()
    test_4_stale_retry_cancel_and_zero_leak()
    test_5_strict_budget_including_transient_copies()
    print("ALL 5/5 R12 NATIVE TESTS PASSED")
