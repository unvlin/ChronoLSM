#!/usr/bin/env python3
"""Adversarial R14 Deletion-Lifecycle, Concurrency Safety, Reopen & Proof-Domain Test Suite."""
from __future__ import annotations

import gc
import random
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bench.r14_20261231_deletion_safety.native_safe_store import (
    NativeSafeAsyncRebalanceStore,
    SafeNativeDominanceStatIndex,
    build_and_load_native_v3_lib,
)
from chrono_lsm.snapshot_engine import INF
from tests.test_snapshot_reference import ExhaustiveBitemporalReference


def test_1_purge_all_metadata_scrub_and_retirement() -> None:
    """Verify purge_all scrubs native mirror term_eids, orphan term dict, and retires snapshots."""
    store = NativeSafeAsyncRebalanceStore(
        telemetry_mode="sliding_window", window_size=20,
        df_promote_threshold=10**9, adaptive_budget_events=200,
    )
    try:
        ev1 = store.write("t1", "e1", "sharedterm uniqsentinel991", valid_from=0.0, valid_to=INF, tx_time=1.0)
        ev2 = store.write("t1", "e2", "sharedterm otherdoc992", valid_from=0.0, valid_to=INF, tx_time=2.0)
        store.flush_mirror(["t1"])

        t_id = store._tenant_to_id["t1"]
        assert store._lib.clsm3_mirror_contains_eid(store._native_eng, t_id, ev1.eid) != 0
        assert "uniqsentinel991" in store._term_to_id

        for _ in range(5):
            store.recall("t1", "sharedterm uniqsentinel991", top_k=5, as_of_valid=5.0, as_of_tx=5.0)
        store.schedule_async_rebalance(["t1"], budget_events=200)
        store.drain_async_rebalances(timeout_s=5.0)

        store.erase("t1", ev1.eid, mode="purge_all")
        ret = store.retire_erasure("t1", ev1.eid, timeout_s=5.0)
        assert ret["retired"] is True
        assert ret["mirror_residual_code"] == 0
        assert ret["orphan_terms_scrubbed"] >= 1
        assert ret["scrubbed_mirror_postings"] >= 1

        # Direct inspection of Python & C++ metadata
        assert store._lib.clsm3_mirror_contains_eid(store._native_eng, t_id, ev1.eid) == 0
        assert "uniqsentinel991" not in store._term_to_id
        assert "uniqsentinel991" not in store._id_to_term
        assert "uniqsentinel991" not in store._term_q_freq["t1"]
        assert "uniqsentinel991" not in store._term_u_freq["t1"]
        # Legitimate shared term MUST be preserved for ev2!
        assert "sharedterm" in store._term_to_id
        assert store._lib.clsm3_mirror_contains_eid(store._native_eng, t_id, ev2.eid) != 0
        res = store.recall("t1", "sharedterm", top_k=5, as_of_valid=5.0, as_of_tx=10.0)
        assert [e.eid for e, _ in res] == [ev2.eid]
        assert store.recall("t1", "uniqsentinel991", top_k=5, as_of_valid=5.0, as_of_tx=10.0) == []
    finally:
        store.shutdown_async(drain=True)
    print("PASS test_1_purge_all_metadata_scrub_and_retirement")


def test_2_retain_agg_scoped_contract() -> None:
    """Verify retain_agg scrubs eid from mirror & visibility while preserving exact aggregate DF."""
    store = NativeSafeAsyncRebalanceStore(
        telemetry_mode="sliding_window", window_size=20,
        df_promote_threshold=10**9, adaptive_budget_events=200,
    )
    ref = ExhaustiveBitemporalReference()
    try:
        ev1 = store.write("t1", "e1", "alpha secretret881", valid_from=0.0, valid_to=INF, tx_time=1.0)
        ref.record_write(ev1.eid, "t1", "e1", "alpha secretret881", 0.0, INF, 1.0)
        ev2 = store.write("t1", "e2", "alpha beta", valid_from=0.0, valid_to=INF, tx_time=2.0)
        ref.record_write(ev2.eid, "t1", "e2", "alpha beta", 0.0, INF, 2.0)
        store.flush_mirror(["t1"])

        for _ in range(5):
            store.recall("t1", "alpha beta", top_k=5, as_of_valid=5.0, as_of_tx=5.0)
        store.schedule_async_rebalance(["t1"], budget_events=200)
        store.drain_async_rebalances(timeout_s=5.0)

        store.erase("t1", ev1.eid, mode="retain_agg")
        ref.record_erase(ev1.eid, "t1", "retain_agg")
        ret = store.retire_erasure("t1", ev1.eid, timeout_s=5.0)
        assert ret["retired"] is True
        assert ret["mirror_residual_code"] == 0

        # Raw content invisible; historical aggregate DF preserved identically to oracle
        assert store.recall("t1", "secretret881", top_k=5, as_of_valid=5.0, as_of_tx=10.0) == []
        got = [(e.eid, sc) for e, sc in store.recall("t1", "alpha beta", top_k=5, as_of_valid=5.0, as_of_tx=10.0)]
        exp = ref.recall("t1", "alpha beta", 5, 5.0, 10.0)
        assert [x[0] for x in got] == [x[0] for x in exp]
        for (_, gs), (_, es) in zip(got, exp):
            assert abs(gs - es) < 1e-12
    finally:
        store.shutdown_async(drain=True)
    print("PASS test_2_retain_agg_scoped_contract")


def test_3_durable_disk_scrub_and_reopen() -> None:
    """Verify CoW disk scrub (0 purged sentinel bytes on disk) + reopen parity with oracle."""
    tmp = Path(tempfile.mkdtemp(prefix="clsm_r14_disk_"))
    ref = ExhaustiveBitemporalReference()
    try:
        store = NativeSafeAsyncRebalanceStore(
            data_dir=str(tmp), sync_wal=True,
            telemetry_mode="sliding_window", window_size=20,
            df_promote_threshold=10**9, adaptive_budget_events=200,
        )
        try:
            ev1 = store.write("t1", "e1", "alpha disksecret771", valid_from=0.0, valid_to=INF, tx_time=1.0)
            ref.record_write(ev1.eid, "t1", "e1", "alpha disksecret771", 0.0, INF, 1.0)
            ev2 = store.write("t1", "e2", "alpha beta keepdoc", valid_from=0.0, valid_to=INF, tx_time=2.0)
            ref.record_write(ev2.eid, "t1", "e2", "alpha beta keepdoc", 0.0, INF, 2.0)
            store.checkpoint()
            store.flush_mirror(["t1"])
            for _ in range(5):
                store.recall("t1", "alpha beta", top_k=5, as_of_valid=5.0, as_of_tx=5.0)
            store.schedule_async_rebalance(["t1"], budget_events=200)
            store.drain_async_rebalances(timeout_s=5.0)

            store.erase("t1", ev1.eid, mode="purge_all")
            ref.record_erase(ev1.eid, "t1", "purge_all")
            ret = store.retire_erasure("t1", ev1.eid, timeout_s=5.0)
            assert ret["retired"] is True
        finally:
            store.shutdown_async(drain=True)
            store.close()

        # Verify ZERO purged sentinel bytes in any persisted file on disk (decompressed or raw)
        import zlib
        for fp in tmp.rglob("*"):
            if not fp.is_file():
                continue
            raw = fp.read_bytes()
            assert b"disksecret771" not in raw, f"Raw sentinel found in {fp}"
            if fp.suffix == ".zlib":
                assert b"disksecret771" not in zlib.decompress(raw), f"Decompressed sentinel found in {fp}"

        # Reopen and verify exact oracle parity
        store2 = NativeSafeAsyncRebalanceStore(
            data_dir=str(tmp), sync_wal=True,
            telemetry_mode="sliding_window", window_size=20,
            df_promote_threshold=10**9, adaptive_budget_events=200,
        )
        try:
            assert store2.recall("t1", "disksecret771", top_k=5, as_of_valid=5.0, as_of_tx=10.0) == []
            got = [(e.eid, sc) for e, sc in store2.recall("t1", "alpha beta", top_k=5, as_of_valid=5.0, as_of_tx=10.0)]
            exp = ref.recall("t1", "alpha beta", 5, 5.0, 10.0)
            assert [x[0] for x in got] == [x[0] for x in exp]
        finally:
            store2.shutdown_async(drain=True)
            store2.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS test_3_durable_disk_scrub_and_reopen")


def test_4_forced_concurrent_flush_dispatch_erase_race_storm() -> None:
    """Forced concurrency storm across flush_mirror, schedule, write, erase, recall, and retire."""
    lib = build_and_load_native_v3_lib(force_rebuild=True)
    gc.collect()
    base_bytes = lib.clsm3_stats_live_bytes() + lib.clsm3_mirror_live_bytes() + lib.clsm3_snap_live_bytes()

    store = NativeSafeAsyncRebalanceStore(
        telemetry_mode="sliding_window", window_size=20,
        df_promote_threshold=10**9, adaptive_budget_events=120,
    )
    errors = []
    stop_ev = threading.Event()
    tx_box = [10.0]
    tx_lk = threading.Lock()
    eids_box = []

    try:
        for i in range(1, 31):
            ev = store.write("t1", f"e{i % 10}", f"alpha beta gamma d{i}", valid_from=0.0, valid_to=INF, tx_time=float(i))
            eids_box.append(ev.eid)
        tx_box[0] = 35.0

        def flusher():
            while not stop_ev.is_set():
                try:
                    store.flush_mirror(["t1"])
                    store.schedule_async_rebalance(["t1"], budget_events=120)
                except Exception as exc:
                    errors.append(f"flusher: {exc!r}")
                time.sleep(0.002)

        def writer(wid: int):
            r = random.Random(11 + wid)
            while not stop_ev.is_set():
                try:
                    with tx_lk:
                        tx_box[0] += 1.0
                        tx = tx_box[0]
                    ev = store.write("t1", f"e{wid}_{r.randrange(5)}", f"alpha beta delta w{int(tx)}",
                                     valid_from=float(r.randrange(10)), valid_to=INF, tx_time=tx)
                    with tx_lk:
                        eids_box.append(ev.eid)
                    if r.random() < 0.25:
                        with tx_lk:
                            target = eids_box.pop(0) if len(eids_box) > 20 else None
                        if target is not None:
                            mode = "purge_all" if r.random() < 0.5 else "retain_agg"
                            store.erase("t1", target, mode=mode)
                            store.retire_erasure("t1", target, timeout_s=2.0)
                except Exception as exc:
                    errors.append(f"writer: {exc!r}")

        def reader():
            while not stop_ev.is_set():
                try:
                    store.recall("t1", "alpha beta", top_k=5, as_of_valid=5.0, as_of_tx=tx_box[0])
                except Exception as exc:
                    errors.append(f"reader: {exc!r}")

        ths = [
            threading.Thread(target=flusher),
            threading.Thread(target=flusher),
            threading.Thread(target=writer, args=(0,)),
            threading.Thread(target=writer, args=(1,)),
            threading.Thread(target=reader),
            threading.Thread(target=reader),
        ]
        for th in ths:
            th.start()
        time.sleep(1.5)
        stop_ev.set()
        for th in ths:
            th.join(timeout=5.0)

        assert not errors, f"Concurrency storm errors: {errors[:5]}"
        assert sum(idx.live_event_count() for idx in store._stat_DF["t1"].values()) <= 120
    finally:
        store.shutdown_async(drain=True)
        store._stat_DF.clear()
        del store
        gc.collect()

    after_bytes = lib.clsm3_stats_live_bytes() + lib.clsm3_mirror_live_bytes() + lib.clsm3_snap_live_bytes()
    assert after_bytes == base_bytes, f"Native leak after race storm: {after_bytes} vs {base_bytes}"
    print("PASS test_4_forced_concurrent_flush_dispatch_erase_race_storm")


def test_5_stale_rejection_and_inflight_erase_retirement() -> None:
    """Inject purge_all + stale epoch overflow between C++ build and commit; verify no resurrection."""
    store = NativeSafeAsyncRebalanceStore(
        max_catchup_deltas=3, max_retries=2,
        telemetry_mode="sliding_window", window_size=20,
        df_promote_threshold=10**9, adaptive_budget_events=200,
    )
    try:
        ev_v = store.write("t1", "e1", "alpha beta inflightpurge661", valid_from=0.0, valid_to=INF, tx_time=1.0)
        for i in range(2, 25):
            store.write("t1", f"e{i % 8}", f"alpha beta doc{i}", valid_from=0.0, valid_to=INF, tx_time=float(i))
        store.flush_mirror(["t1"])
        for _ in range(5):
            store.recall("t1", "alpha beta", top_k=5, as_of_valid=5.0, as_of_tx=25.0)

        fired = [0]

        def hook(tenant: str, start_epoch: int) -> None:
            if fired[0] == 0:
                fired[0] += 1
                store.erase("t1", ev_v.eid, mode="purge_all")
                for k in range(5):
                    store.write("t1", f"extra_{k}", "alpha beta", valid_from=0.0, valid_to=INF, tx_time=30.0 + k)

        store._test_hook_after_build = hook
        store.schedule_async_rebalance(["t1"], budget_events=200)
        store.drain_async_rebalances(timeout_s=5.0)
        ret = store.retire_erasure("t1", ev_v.eid, timeout_s=5.0)

        assert store.async_stats["stale_rejected"] >= 1
        assert store.async_stats["retried"] >= 1
        assert ret["retired"] is True
        assert ret["mirror_residual_code"] == 0
        assert "inflightpurge661" not in store._term_to_id
        assert store.recall("t1", "inflightpurge661", top_k=5, as_of_valid=5.0, as_of_tx=50.0) == []
    finally:
        store.shutdown_async(drain=True)
    print("PASS test_5_stale_rejection_and_inflight_erase_retirement")


def test_6_equal_tx_and_ri_domain_validation() -> None:
    """Validate equal-tx full overwrite (r_i = 0 pruned) & partial overlap vs ExhaustiveBitemporalReference."""
    store = NativeSafeAsyncRebalanceStore(
        telemetry_mode="sliding_window", window_size=20,
        df_promote_threshold=10**9, adaptive_budget_events=200,
    )
    ref = ExhaustiveBitemporalReference()
    try:
        # Equal tx=10.0 full subsumption: e1 [0, 10) overwritten by e2 [0, 20) at SAME tx=10.0 -> r(e1) == 0!
        e1 = store.write("t1", "entA", "alpha oldtxt", valid_from=0.0, valid_to=10.0, tx_time=10.0)
        ref.record_write(e1.eid, "t1", "entA", "alpha oldtxt", 0.0, 10.0, 10.0)
        e2 = store.write("t1", "entA", "alpha newtxt", valid_from=0.0, valid_to=20.0, tx_time=10.0)
        ref.record_write(e2.eid, "t1", "entA", "alpha newtxt", 0.0, 20.0, 10.0)

        # Verify r(e1) == 0 under equal-tx full subsumption, while strictly increasing tx preserves r_i >= 1!
        assert len(store._eid_rects.get(e1.eid, ())) == 0
        assert len(store._eid_rects.get(e2.eid, ())) == 1

        # Strictly increasing tx=11.0 split on entA -> both e2 and e3 have r_i >= 1
        e3 = store.write("t1", "entA", "alpha midtxt", valid_from=5.0, valid_to=12.0, tx_time=11.0)
        ref.record_write(e3.eid, "t1", "entA", "alpha midtxt", 5.0, 12.0, 11.0)
        assert len(store._eid_rects[e2.eid]) >= 1
        assert len(store._eid_rects[e3.eid]) >= 1

        for v_q in [2.0, 8.0, 15.0]:
            for t_q in [9.0, 10.0, 11.0, 15.0]:
                got = [(e.eid, sc) for e, sc in store.recall("t1", "alpha", top_k=5, as_of_valid=v_q, as_of_tx=t_q)]
                exp = ref.recall("t1", "alpha", 5, v_q, t_q)
                assert [x[0] for x in got] == [x[0] for x in exp], f"Equal-tx mismatch at ({v_q},{t_q})"
    finally:
        store.shutdown_async(drain=True)
    print("PASS test_6_equal_tx_and_ri_domain_validation")


def test_7_separate_memory_accounting() -> None:
    """Verify stats_index, mirror, and transient snapshot byte counters are tracked independently."""
    lib = build_and_load_native_v3_lib()
    lib.clsm3_reset_peak_bytes()
    store = NativeSafeAsyncRebalanceStore(
        telemetry_mode="sliding_window", window_size=20,
        df_promote_threshold=10**9, adaptive_budget_events=200,
    )
    try:
        for i in range(1, 31):
            store.write("t1", f"e{i % 10}", f"alpha beta d{i}", valid_from=0.0, valid_to=INF, tx_time=float(i))
        store.flush_mirror(["t1"])
        for _ in range(5):
            store.recall("t1", "alpha beta", top_k=5, as_of_valid=5.0, as_of_tx=25.0)
        store.schedule_async_rebalance(["t1"], budget_events=200)
        store.drain_async_rebalances(timeout_s=5.0)

        mem = store.native_memory_stats()
        assert mem["stats_live_bytes"] > 0
        assert mem["mirror_live_bytes"] > 0
        assert mem["snap_peak_bytes"] > 0
        assert mem["snap_live_bytes"] == 0  # transient snapshot freed after worker completes!
    finally:
        store.shutdown_async(drain=True)
        store._stat_DF.clear()
        del store
        gc.collect()
    assert lib.clsm3_stats_live_bytes() == 0
    assert lib.clsm3_mirror_live_bytes() == 0
    assert lib.clsm3_snap_live_bytes() == 0
    print("PASS test_7_separate_memory_accounting")


def test_8_forced_delayed_capture_erase_retire_ordering() -> None:
    """Deterministic delayed-capture/erase/retire ordering test (public API)."""
    store = NativeSafeAsyncRebalanceStore(
        telemetry_mode="sliding_window", window_size=20,
        df_promote_threshold=10**9, adaptive_budget_events=200,
    )
    captured = threading.Event()
    release = threading.Event()
    orig_pack = store._pack_mirror_delta
    errs = []

    def hooked_pack(*args):
        if threading.current_thread().name == "delayed-flush-t8":
            captured.set()
            assert release.wait(5.0)
        return orig_pack(*args)

    store._pack_mirror_delta = hooked_pack
    th = None
    try:
        ev = store.write("t1", "e1", "delayedorder777", valid_from=0.0, valid_to=INF, tx_time=1.0)
        th = threading.Thread(target=lambda: store.flush_mirror(["t1"]), name="delayed-flush-t8")
        th.start()
        assert captured.wait(3.0)

        store.erase("t1", ev.eid, mode="purge_all")
        # While delayed flush is held, retire_erasure(timeout_s=0.15) MUST NOT ack retired=True!
        ret_early = store.retire_erasure("t1", ev.eid, timeout_s=0.15)
        assert ret_early["retired"] is False

        # Release delayed flush; C++ erased_eids tombstone + delivery ordering ensures 0 resurrection!
        release.set()
        th.join(5.0)
        assert not th.is_alive()
        ret_final = store.retire_erasure("t1", ev.eid, timeout_s=3.0)
        assert ret_final["retired"] is True
        t_id = store._tenant_to_id["t1"]
        assert store._lib.clsm3_mirror_contains_eid(store._native_eng, t_id, ev.eid) == 0
    finally:
        release.set()
        if th is not None:
            th.join(5.0)
        store.shutdown_async(drain=True)
    print("PASS test_8_forced_delayed_capture_erase_retire_ordering")


def test_9_same_generation_write_reorder() -> None:
    """Two writes to the same entity (same tombstone_gen=0): delayed earlier capture must not overwrite newer split."""
    store = NativeSafeAsyncRebalanceStore(
        telemetry_mode="sliding_window", window_size=20,
        df_promote_threshold=10**9, adaptive_budget_events=200,
    )
    ref = ExhaustiveBitemporalReference()
    captured = threading.Event()
    release = threading.Event()
    orig_pack = store._pack_mirror_delta

    def hooked_pack(*args):
        if threading.current_thread().name == "delayed-w1-t9":
            captured.set()
            assert release.wait(5.0)
        return orig_pack(*args)

    store._pack_mirror_delta = hooked_pack
    th = None
    try:
        e1 = store.write("t1", "ent1", "alpha beta first", valid_from=0.0, valid_to=INF, tx_time=1.0)
        ref.record_write(e1.eid, "t1", "ent1", "alpha beta first", 0.0, INF, 1.0)
        th = threading.Thread(target=lambda: store.flush_mirror(["t1"]), name="delayed-w1-t9")
        th.start()
        assert captured.wait(3.0)

        # Second write splits e1 while first flush is delayed!
        e2 = store.write("t1", "ent1", "alpha beta second", valid_from=5.0, valid_to=15.0, tx_time=2.0)
        ref.record_write(e2.eid, "t1", "ent1", "alpha beta second", 5.0, 15.0, 2.0)
        # Release first flush, then flush second -> strict capture order seq=1 then seq=2!
        release.set()
        th.join(5.0)
        store.flush_mirror(["t1"])

        for _ in range(5):
            store.recall("t1", "alpha beta", top_k=5, as_of_valid=10.0, as_of_tx=5.0)
        store.schedule_async_rebalance(["t1"], budget_events=200)
        store.drain_async_rebalances(timeout_s=5.0)

        for v_q in [2.0, 10.0, 20.0]:
            for t_q in [1.0, 2.0, 5.0]:
                got = [(e.eid, sc) for e, sc in store.recall("t1", "alpha beta", top_k=5, as_of_valid=v_q, as_of_tx=t_q)]
                exp = ref.recall("t1", "alpha beta", 5, v_q, t_q)
                assert [x[0] for x in got] == [x[0] for x in exp]
    finally:
        release.set()
        if th is not None:
            th.join(5.0)
        store.shutdown_async(drain=True)
    print("PASS test_9_same_generation_write_reorder")


def test_10_concurrent_flush_shutdown_ffi_pin_lifetime() -> None:
    """Verify shutdown_async waits for external in-flight flush FFI pin before destroying native engine."""
    lib = build_and_load_native_v3_lib()
    gc.collect()
    base_b = lib.clsm3_stats_live_bytes() + lib.clsm3_mirror_live_bytes() + lib.clsm3_snap_live_bytes()

    store = NativeSafeAsyncRebalanceStore(
        telemetry_mode="sliding_window", window_size=20,
        df_promote_threshold=10**9, adaptive_budget_events=200,
    )
    entered = threading.Event()
    release = threading.Event()
    orig_pack = store._pack_mirror_delta

    def slow_pack(*args):
        if threading.current_thread().name == "ext-flusher-t10":
            entered.set()
            release.wait(2.0)
        return orig_pack(*args)

    store._pack_mirror_delta = slow_pack
    store.write("t1", "e1", "alpha beta lifetime", valid_from=0.0, valid_to=INF, tx_time=1.0)
    th_f = threading.Thread(target=lambda: store.flush_mirror(["t1"]), name="ext-flusher-t10")
    th_f.start()
    assert entered.wait(3.0)

    th_s = threading.Thread(target=lambda: store.shutdown_async(drain=False))
    th_s.start()
    time.sleep(0.05)
    release.set()
    th_f.join(5.0)
    th_s.join(5.0)
    assert not th_f.is_alive() and not th_s.is_alive()
    store._stat_DF.clear()
    del store
    gc.collect()
    after_b = lib.clsm3_stats_live_bytes() + lib.clsm3_mirror_live_bytes() + lib.clsm3_snap_live_bytes()
    assert after_b == base_b
    print("PASS test_10_concurrent_flush_shutdown_ffi_pin_lifetime")


if __name__ == "__main__":
    test_1_purge_all_metadata_scrub_and_retirement()
    test_2_retain_agg_scoped_contract()
    test_3_durable_disk_scrub_and_reopen()
    test_4_forced_concurrent_flush_dispatch_erase_race_storm()
    test_5_stale_rejection_and_inflight_erase_retirement()
    test_6_equal_tx_and_ri_domain_validation()
    test_7_separate_memory_accounting()
    test_8_forced_delayed_capture_erase_retire_ordering()
    test_9_same_generation_write_reorder()
    test_10_concurrent_flush_shutdown_ffi_pin_lifetime()
    print("ALL 10/10 R14 DELETION-SAFETY TESTS PASSED")
