#!/usr/bin/env python3
"""R13 Equivalence, Concurrency Race, Budget, Leak & Before/After Micro-Profile Suite."""
from __future__ import annotations

import gc
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bench.r12_20261231_native_async_rebalance.native_async_store import NativeAsyncRebalanceStore
from bench.r13_20261231_native_opt.native_fast_store import (
    FastNativeDominanceStatIndex,
    NativeFastAsyncRebalanceStore,
    build_and_load_native_v2_lib,
)
from bench.r9_20261231_async_rebalance.async_rebalance_store import AsyncRebalanceSnapshotStore
from chrono_lsm.snapshot_engine import INF, _DominanceStatIndex
from tests.test_snapshot_reference import ExhaustiveBitemporalReference


def test_1_index_bit_exact_and_zero_leak() -> None:
    lib = build_and_load_native_v2_lib(force_rebuild=True)
    lib.clsm2_native_reset_peak_bytes()
    rng = random.Random(20261231)
    py_idx = _DominanceStatIndex(block_size=16)
    na_idx = FastNativeDominanceStatIndex(block_size=16)

    for eid in range(1, 221):
        vl = float(rng.randint(0, 40))
        vr = INF if rng.random() < 0.3 else vl + float(rng.randint(1, 30))
        tl = float(rng.randint(0, 50))
        tr = INF if rng.random() < 0.3 else tl + float(rng.randint(1, 25))
        py_idx.add_rect(vl, vr, tl, tr, 1, eid)
        na_idx.add_rect(vl, vr, tl, tr, 1, eid)
    assert na_idx.live_event_count() == py_idx.live_event_count()
    assert na_idx.event_count() == py_idx.event_count()

    for eid in reversed(range(1, 140)):
        assert na_idx.remove_eid(eid) == py_idx.remove_eid(eid)
    assert na_idx.live_event_count() == py_idx.live_event_count()

    for v_q in [0.0, 10.0, 25.0, 50.0, 80.0]:
        for t_q in [0.0, 15.0, 35.0, 70.0, 100.0]:
            assert na_idx.query(v_q, t_q) == py_idx.query(v_q, t_q)

    for eid in range(140, 180):
        assert sorted(na_idx.detach_eid_anonymously(eid)) == sorted(py_idx.detach_eid_anonymously(eid))
    assert na_idx.live_event_count() == py_idx.live_event_count()

    na_idx.close()
    gc.collect()
    assert lib.clsm2_native_live_bytes() == 0
    print("PASS test_1_index_bit_exact_and_zero_leak")


def test_2_store_oracle_parity_and_batched_mirror() -> None:
    store = NativeFastAsyncRebalanceStore(
        telemetry_mode="sliding_window", window_size=20,
        df_promote_threshold=10**9, adaptive_budget_events=200,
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

        # Zero mirror calls before rebalance trigger!
        assert store.async_stats["mirror_batch_calls"] == 0
        for _ in range(15):
            store.recall("t1", "alpha beta", top_k=10, as_of_valid=12.0, as_of_tx=50.0)
        store.schedule_async_rebalance(["t1"], budget_events=200)
        store.drain_async_rebalances(timeout_s=5.0)
        assert store.async_stats["mirror_batch_calls"] == 1
        assert store.async_stats["completed"] == 1
        assert any(isinstance(v, FastNativeDominanceStatIndex) for v in store._stat_DF["t1"].values())

        for eid in eids[5:15]:
            store.erase("t1", eid, mode="purge_all")
            ref.record_erase(eid, "t1", "purge_all")
        for eid in eids[20:30]:
            store.erase("t1", eid, mode="retain_agg")
            ref.record_erase(eid, "t1", "retain_agg")

        ev_c = store.write("t1", "ent_1", "alpha gamma correction", valid_from=4.0, valid_to=14.0, tx_time=90.0)
        ref.record_write(ev_c.eid, "t1", "ent_1", "alpha gamma correction", 4.0, 14.0, 90.0)

        store.schedule_async_rebalance(["t1"], budget_events=200)
        store.drain_async_rebalances(timeout_s=5.0)
        assert store.async_stats["mirror_batch_calls"] == 2

        for q in ["alpha beta", "gamma delta", "alpha gamma", "epsilon zeta"]:
            for v_q in [2.0, 10.0, 20.0, 50.0]:
                for t_q in [15.0, 45.0, 95.0]:
                    got = [(e.eid, sc) for e, sc in store.recall("t1", q, top_k=10, as_of_valid=v_q, as_of_tx=t_q)]
                    exp = ref.recall("t1", q, 10, v_q, t_q)
                    assert [x[0] for x in got] == [x[0] for x in exp]
                    for (_, gs), (_, es) in zip(got, exp):
                        assert abs(gs - es) < 1e-12
    finally:
        store.shutdown_async(drain=True)
    print("PASS test_2_store_oracle_parity_and_batched_mirror")


def test_3_adversarial_concurrent_race() -> None:
    store = NativeFastAsyncRebalanceStore(
        telemetry_mode="sliding_window", window_size=20,
        df_promote_threshold=10**9, adaptive_budget_events=300,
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
        assert store.recall("t1", "sentinel005", top_k=5, as_of_valid=10.0, as_of_tx=60.0) == []
        for v_q in [0.0, 6.0, 20.0]:
            for t_q in [10.0, 35.0, 60.0]:
                got = [(e.eid, sc) for e, sc in store.recall("t1", "alpha beta", top_k=10, as_of_valid=v_q, as_of_tx=t_q)]
                exp = ref.recall("t1", "alpha beta", 10, v_q, t_q)
                assert [x[0] for x in got] == [x[0] for x in exp]
    finally:
        store.shutdown_async(drain=True)
    print("PASS test_3_adversarial_concurrent_race")


def test_4_stale_retry_budget_and_zero_leak() -> None:
    lib = build_and_load_native_v2_lib()
    gc.collect()
    base_b = lib.clsm2_native_live_bytes()

    store = NativeFastAsyncRebalanceStore(
        max_catchup_deltas=3, max_retries=2,
        telemetry_mode="sliding_window", window_size=20,
        df_promote_threshold=10**9, adaptive_budget_events=40,
    )
    try:
        for i in range(1, 51):
            store.write("t1", f"e{i % 15}", f"alpha beta gamma delta d{i}", valid_from=0.0, valid_to=float(i + 5), tx_time=float(i))
        for _ in range(8):
            store.recall("t1", "alpha beta", top_k=5, as_of_valid=5.0, as_of_tx=40.0)

        fired = [0]

        def stale_hook(tenant: str, start_epoch: int) -> None:
            if fired[0] == 0:
                fired[0] += 1
                for k in range(5):
                    store.write("t1", f"extra_{k}", "alpha beta", valid_from=0.0, valid_to=INF, tx_time=60.0 + k)

        store._test_hook_after_build = stale_hook
        store.schedule_async_rebalance(["t1"], budget_events=40)
        store.drain_async_rebalances(timeout_s=5.0)
        assert store.async_stats["stale_rejected"] >= 1
        assert store.async_stats["retried"] >= 1
        assert store.async_stats["completed"] >= 1
        assert sum(idx.live_event_count() for idx in store._stat_DF["t1"].values()) <= 40
        assert store.async_stats["native_peak_transient_events"] <= 40
    finally:
        store.shutdown_async(drain=False)

    store._stat_DF.clear()
    del store
    gc.collect()
    assert lib.clsm2_native_live_bytes() == base_b
    print("PASS test_4_stale_retry_budget_and_zero_leak")


def run_before_after_profile() -> dict:
    """Measure exact before (R12) vs after (R13) vs Python baseline write/read/rebalance timings."""
    out = {}
    for label, cls in [
        ("python_async", AsyncRebalanceSnapshotStore),
        ("r12_native", NativeAsyncRebalanceStore),
        ("r13_native_opt", NativeFastAsyncRebalanceStore),
    ]:
        st = cls(
            telemetry_mode="sliding_window", window_size=20,
            df_promote_threshold=10**9, adaptive_budget_events=5000,
        )
        try:
            t0 = time.perf_counter()
            for i in range(1, 1001):
                st.write("t0", f"e{i % 40}", f"alpha beta gamma delta term{i % 20} doc{i}",
                         valid_from=float(i % 30), valid_to=INF, tx_time=float(i))
            t_w_pre = (time.perf_counter() - t0) * 1000.0
            for _ in range(20):
                st.recall("t0", "alpha beta", top_k=10, as_of_valid=15.0, as_of_tx=500.0)
            t_tr0 = time.perf_counter()
            st.schedule_async_rebalance(["t0"], budget_events=5000)
            t_trig = (time.perf_counter() - t_tr0) * 1000.0
            st.drain_async_rebalances(timeout_s=10.0)

            t0 = time.perf_counter()
            for i in range(1001, 1501):
                st.write("t0", f"e{i % 40}", f"alpha beta gamma delta term{i % 20} doc{i}",
                         valid_from=float(i % 30), valid_to=INF, tx_time=float(i))
            t_w_post = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            for _ in range(500):
                st.recall("t0", "alpha beta", top_k=10, as_of_valid=15.0, as_of_tx=1200.0)
            t_r_post = (time.perf_counter() - t0) * 1000.0

            out[label] = {
                "pre_1000_write_ms": round(t_w_pre, 3),
                "post_500_write_ms": round(t_w_post, 3),
                "post_500_recall_ms": round(t_r_post, 3),
                "fg_trigger_ms": round(t_trig, 4),
                "snap_lock_ms": round(float(st.async_stats["snap_lock_ms"]), 3),
                "commit_lock_ms": round(float(st.async_stats["commit_lock_ms"]), 3),
            }
            print(f"PROFILE {label:14s}: {out[label]}")
        finally:
            st.shutdown_async(drain=True)
    return out


if __name__ == "__main__":
    test_1_index_bit_exact_and_zero_leak()
    test_2_store_oracle_parity_and_batched_mirror()
    test_3_adversarial_concurrent_race()
    test_4_stale_retry_budget_and_zero_leak()
    prof = run_before_after_profile()
    print("ALL 4/4 R13 NATIVE OPT TESTS PASSED")
