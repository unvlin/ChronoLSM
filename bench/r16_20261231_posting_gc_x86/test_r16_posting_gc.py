#!/usr/bin/env python3
"""Adversarial R16 Core Posting-Scrub, Sparse Compaction, C++ N/DL & Deletion-Safety Test Suite."""
from __future__ import annotations

import ctypes
import gc
import random
import shutil
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bench.r15_20261231_tombstone_gc.native_compact_store import build_and_load_native_v4_lib
from bench.r16_20261231_posting_gc_x86.native_posting_compact_store import NativePostingCompactStore
from chrono_lsm.snapshot_engine import INF
from tests.test_snapshot_reference import ExhaustiveBitemporalReference


def test_14_independent_check_posting_retention_repro() -> None:
    """Exact reproduction of round-15/check_posting_retention.py against R16 store."""
    s = NativePostingCompactStore(
        telemetry_mode="sliding_window", window_size=20,
        df_promote_threshold=10**9, adaptive_budget_events=200,
    )
    try:
        e = s.write("t", "e", "uniquetestword987 common", valid_from=0, valid_to=INF, tx_time=1)
        other = s.write("t", "o", "sharedword123 common", valid_from=0, valid_to=INF, tx_time=2)
        s.flush_mirror(["t"])
        s.erase("t", e.eid, mode="purge_all")
        r = s.retire_erasure("t", e.eid, timeout_s=5)
        s.gc_tombstones(["t"])
        assert r["retired"] is True

        pl = s._postings["t"].get("uniquetestword987")
        common = s._postings["t"]["common"]
        assert pl is None, "purge_all orphan raw posting key remains after retirement"
        assert "uniquetestword987" not in s._term_u_freq["t"]
        assert "uniquetestword987" not in s._term_q_freq["t"]
        assert ("t", "uniquetestword987") not in s._digest_cache
        # Shared posting MUST have scrubbed erased slot 0 (rects_refs[0] is None, tfs[0]==0, dls[0]==0)
        assert common.eids == [0, other.eid]
        assert common.rects_refs[0] is None, f"Erased VersionRect retained: {common.rects_refs[0]}"
        assert common.tfs[0] == 0 and common.dls[0] == 0
        assert common.live_count == 1
        got = [ev.eid for ev, _ in s.recall("t", "common", top_k=5, as_of_valid=5.0, as_of_tx=5.0)]
        assert got == [other.eid]
    finally:
        s.shutdown_async(drain=True)
    print("PASS test_14_independent_check_posting_retention_repro")


def test_15_sparse_posting_compaction_exactness_and_stability() -> None:
    """Trigger multiple sparse compactions under splits, out-of-order tx & erasures; verify oracle parity."""
    s = NativePostingCompactStore(
        telemetry_mode="sliding_window", window_size=20,
        df_promote_threshold=10**9, adaptive_budget_events=200,
    )
    ref = ExhaustiveBitemporalReference()
    rng = random.Random(1615)
    live_eids = []
    try:
        tx = 1.0
        for i in range(120):
            ek = f"ent{i % 25}"
            vf = float(rng.randint(0, 30))
            vt = INF if rng.random() < 0.5 else vf + float(rng.randint(5, 20))
            txt = f"sharedalpha sharedbeta tok{i % 15} uniq{i:04d}"
            ev = s.write("t1", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
            ref.record_write(ev.eid, "t1", ek, txt, vf, vt, tx)
            live_eids.append(ev.eid)
            tx += 1.0

        # Erase 80 docs (triggering sparse compaction of sharedalpha & sharedbeta!)
        for k in range(80):
            victim = live_eids.pop(rng.randrange(len(live_eids)))
            mode = "purge_all" if k % 2 == 0 else "retain_agg"
            s.erase("t1", victim, mode=mode)
            ref.record_erase(victim, "t1", mode)

        assert s.async_stats["posting_compactions"] >= 2
        pl_a = s._postings["t1"]["sharedalpha"]
        assert pl_a.live_count == len(live_eids)
        assert len(pl_a.eids) <= 2 * pl_a.live_count
        # Verify slot map & block mins are 100% consistent
        for eid_k, slot_k in pl_a._eid_to_slot.items():
            assert pl_a.eids[slot_k] == eid_k
            assert pl_a.rects_refs[slot_k] is not None
        # Verify exact oracle parity across a 2D (v_q, t_q) grid!
        for v_q in [0.0, 5.0, 15.0, 25.0, 40.0]:
            for t_q in [10.0, 50.0, 90.0, 130.0]:
                for q in ("sharedalpha", "sharedalpha sharedbeta", "sharedalpha tok3"):
                    got = [(e.eid, sc) for e, sc in s.recall("t1", q, top_k=10, as_of_valid=v_q, as_of_tx=t_q)]
                    exp = ref.recall("t1", q, 10, v_q, t_q)
                    assert [x[0] for x in got] == [x[0] for x in exp], f"Mismatch at ({v_q},{t_q},{q})"
                    for (_, gs), (_, es) in zip(got, exp):
                        assert abs(gs - es) < 1e-11
    finally:
        s.shutdown_async(drain=True)
    print("PASS test_15_sparse_posting_compaction_exactness_and_stability")


def test_16_stat_ndl_compaction_mixed_purge_retain_and_reopen() -> None:
    """Trigger C++ _stat_N/_stat_DL dead-event compaction under mixed purge_all+retain_agg + durable reopen."""
    tmp = Path(tempfile.mkdtemp(prefix="clsm_r16_ndl_"))
    ref = ExhaustiveBitemporalReference()
    try:
        s = NativePostingCompactStore(
            data_dir=str(tmp), sync_wal=False,
            telemetry_mode="sliding_window", window_size=20,
            df_promote_threshold=10**9, adaptive_budget_events=200,
        )
        live = []
        tx = 1.0
        try:
            for i in range(60):
                txt = f"alpha beta shared{i % 5} init{i:04d}"
                ev = s.write("t1", f"e{i % 20}", txt, valid_from=0.0, valid_to=INF, tx_time=tx)
                ref.record_write(ev.eid, "t1", f"e{i % 20}", txt, 0.0, INF, tx)
                live.append(ev.eid)
                tx += 1.0
            s.checkpoint()
            # 1,200 churn ops -> triggers `_maybe_compact_stat_ndl_locked` (threshold 2048)!
            for step in range(1, 1201):
                old = live.pop(0)
                mode = "retain_agg" if step % 20 == 0 else "purge_all"
                s.erase("t1", old, mode=mode)
                ref.record_erase(old, "t1", mode)
                txt = f"alpha beta shared{step % 5} ch{step:05d}"
                ev = s.write("t1", f"e{(60 + step) % 20}", txt, valid_from=0.0, valid_to=INF, tx_time=tx)
                ref.record_write(ev.eid, "t1", f"e{(60 + step) % 20}", txt, 0.0, INF, tx)
                live.append(ev.eid)
                tx += 1.0
            assert s.async_stats["stat_ndl_compactions"] >= 1
            s.checkpoint()
            # Check exact parity BEFORE reopen
            for v_q in [0.0, 10.0]:
                for t_q in [30.0, 500.0, tx + 1.0]:
                    got = [(e.eid, sc) for e, sc in s.recall("t1", "alpha shared2", top_k=10, as_of_valid=v_q, as_of_tx=t_q)]
                    exp = ref.recall("t1", "alpha shared2", 10, v_q, t_q)
                    assert [x[0] for x in got] == [x[0] for x in exp]
                    for (_, gs), (_, es) in zip(got, exp):
                        assert abs(gs - es) < 1e-11
        finally:
            s.shutdown_async(drain=True)
            s.close()

        # Reopen from disk and verify exact parity!
        s2 = NativePostingCompactStore(
            data_dir=str(tmp), sync_wal=False,
            telemetry_mode="sliding_window", window_size=20,
            df_promote_threshold=10**9, adaptive_budget_events=200,
        )
        try:
            assert len(s2._evidence) == 60
            for v_q in [0.0, 10.0]:
                for t_q in [30.0, 500.0, tx + 1.0]:
                    got = [(e.eid, sc) for e, sc in s2.recall("t1", "alpha shared2", top_k=10, as_of_valid=v_q, as_of_tx=t_q)]
                    exp = ref.recall("t1", "alpha shared2", 10, v_q, t_q)
                    assert [x[0] for x in got] == [x[0] for x in exp]
                    for (_, gs), (_, es) in zip(got, exp):
                        assert abs(gs - es) < 1e-11
        finally:
            s2.shutdown_async(drain=True)
            s2.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS test_16_stat_ndl_compaction_mixed_purge_retain_and_reopen")


def test_17_zero_native_leak_and_late_batch_after_gc() -> None:
    lib = build_and_load_native_v4_lib()
    gc.collect()
    base_b = lib.clsm4_stats_live_bytes() + lib.clsm4_mirror_live_bytes() + lib.clsm4_snap_live_bytes()
    s = NativePostingCompactStore(
        telemetry_mode="sliding_window", window_size=20,
        df_promote_threshold=10**9, adaptive_budget_events=200,
    )
    try:
        ev = s.write("t1", "e1", "alpha latebatchr16", valid_from=0.0, valid_to=INF, tx_time=1.0)
        s.flush_mirror(["t1"])
        t_id = s._tenant_to_id["t1"]
        s.erase("t1", ev.eid, mode="purge_all")
        ret = s.retire_erasure("t1", ev.eid, timeout_s=5.0, run_gc=True)
        assert ret["retired"] is True
        assert s._postings["t1"].get("latebatchr16") is None

        d_eids = (ctypes.c_int64 * 1)(ev.eid)
        d_offs = (ctypes.c_int32 * 2)(0, 1)
        d_rects = (ctypes.c_double * 4)(0.0, INF, 1.0, INF)
        n_eids = (ctypes.c_int64 * 1)(ev.eid)
        n_toffs = (ctypes.c_int32 * 2)(0, 1)
        n_tids = (ctypes.c_int32 * 1)(0)
        s._lib.clsm4_mirror_sync_only(
            s._native_eng, t_id, 1,
            d_eids, d_offs, d_rects, 1,
            n_eids, n_toffs, n_tids, 1,
            None, None, None, 0,
        )
        assert s.mirror_stats("t1")["late_batches_rejected"] >= 1
        assert s._lib.clsm4_mirror_contains_eid(s._native_eng, t_id, ev.eid) == 0
    finally:
        s.shutdown_async(drain=True)
        s._stat_DF.clear()
        del s
        gc.collect()
    after_b = lib.clsm4_stats_live_bytes() + lib.clsm4_mirror_live_bytes() + lib.clsm4_snap_live_bytes()
    assert after_b == base_b, f"Native leak: {after_b} vs {base_b}"
    print("PASS test_17_zero_native_leak_and_late_batch_after_gc")


if __name__ == "__main__":
    # Also run all 13 R15 tests directly against NativePostingCompactStore!
    import bench.r15_20261231_tombstone_gc.test_r15_tombstone_gc as t15
    t15.NativeCompactAsyncRebalanceStore = NativePostingCompactStore
    for fn_name in (
        "test_1_purge_all_metadata_scrub_and_retirement",
        "test_2_retain_agg_scoped_contract",
        "test_3_durable_disk_scrub_and_reopen",
        "test_4_forced_concurrent_flush_dispatch_erase_gc_race_storm",
        "test_5_stale_rejection_and_inflight_erase_retirement",
        "test_6_equal_tx_and_ri_domain_validation",
        "test_7_separate_memory_accounting",
        "test_8_forced_delayed_capture_erase_retire_ordering",
        "test_9_same_generation_write_reorder",
        "test_10_concurrent_flush_shutdown_ffi_pin_lifetime",
        "test_11_watermark_tombstone_gc_and_forced_late_batch_rejection",
        "test_12_freelist_term_slot_reuse_boundedness",
        "test_13_multitenant_quarantine_slot_safety",
    ):
        getattr(t15, fn_name)()
    test_14_independent_check_posting_retention_repro()
    test_15_sparse_posting_compaction_exactness_and_stability()
    test_16_stat_ndl_compaction_mixed_purge_retain_and_reopen()
    test_17_zero_native_leak_and_late_batch_after_gc()
    print("ALL 17/17 R16 POSTING-GC, COMPACTION & DELETION-SAFETY TESTS PASSED")
