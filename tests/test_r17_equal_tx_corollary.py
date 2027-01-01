#!/usr/bin/env python3
"""Round 17 Adversarial Regression: Equal-tx Corollary (Item 8) & Dual Erasure/Hole-Fill Worked Example (Item 6)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.r16_20261231_posting_gc_x86.native_posting_compact_store import NativePostingCompactStore
from chrono_lsm.snapshot_engine import ChronoSnapshotStore, INF
from tests.test_snapshot_reference import ExhaustiveBitemporalReference


def _compute_fw_stats(store: ChronoSnapshotStore) -> dict:
    """Compute n_nonempty = |E^+|, R_live = sum_{e in E^+} r_i, and term-weighted F_w."""
    nonempty_eids = []
    r_live = 0
    num = 0
    den = 0
    for eid, ev in store._evidence.items():
        if eid in store._purged_eids:
            continue
        r_i = len(store._eid_rects.get(eid, ()))
        if r_i >= 1:
            u_i = len(ev.term_counts)
            nonempty_eids.append(eid)
            r_live += r_i
            num += u_i * r_i
            den += u_i
    fw = (num / den) if den > 0 else 0.0
    return {
        "n_nonempty": len(nonempty_eids),
        "r_live": r_live,
        "fw": fw,
        "saving": (1.0 - 1.0 / fw) if fw > 0 else 0.0,
    }


class TestR17EqualTxAndErasureContracts(unittest.TestCase):
    def _run_equal_tx_check(self, store_cls) -> None:
        # Case A: Strictly increasing per-entity tx, uniform u_i = 2, no erasure -> n_nonempty == n_writes, F_w <= 3
        s_strict = store_cls()
        try:
            n_writes = 0
            # Base long-lived doc split by 5 non-adjacent later writes on same entity
            s_strict.write("t", "k1", "alpha beta", valid_from=0.0, valid_to=100.0, tx_time=1.0)
            n_writes += 1
            for j in range(5):
                vf = 10.0 + j * 15.0
                s_strict.write("t", "k1", "alpha gamma", valid_from=vf, valid_to=vf + 5.0, tx_time=2.0 + j)
                n_writes += 1
            st = _compute_fw_stats(s_strict)
            self.assertEqual(st["n_nonempty"], n_writes)
            self.assertLessEqual(st["r_live"], 3 * n_writes)
            self.assertLessEqual(st["fw"], 3.0 + 1e-12)
            self.assertLessEqual(st["saving"], (2.0 / 3.0) + 1e-12)
        finally:
            if hasattr(s_strict, "shutdown_async"):
                s_strict.shutdown_async(drain=True)

        # Case B0: Exact minimal equal-tx full-subsumption case {1: 0, 2: 1}:
        # n_writes=2, n_nonempty=1, R_live=1 -> exact F_w = R_live / n_nonempty = 1.0,
        # whereas dividing by n_writes would erroneously give R_live / n_writes = 0.5!
        s_min = store_cls()
        try:
            e1 = s_min.write("t", "k1", "alpha beta", valid_from=0.0, valid_to=10.0, tx_time=5.0)
            e2 = s_min.write("t", "k1", "alpha gamma", valid_from=0.0, valid_to=20.0, tx_time=5.0)
            self.assertEqual(len(s_min._eid_rects.get(e1.eid, ())), 0)
            self.assertEqual(len(s_min._eid_rects.get(e2.eid, ())), 1)
            st_min = _compute_fw_stats(s_min)
            self.assertEqual(st_min["n_nonempty"], 1)
            self.assertEqual(st_min["r_live"], 1)
            self.assertAlmostEqual(st_min["fw"], 1.0, places=12)
            self.assertNotAlmostEqual(st_min["fw"], st_min["r_live"] / 2.0, places=6)
            self.assertLessEqual(st_min["fw"], 3.0 * (2.0 / st_min["n_nonempty"]) + 1e-12)
        finally:
            if hasattr(s_min, "shutdown_async"):
                s_min.shutdown_async(drain=True)

        # Case B1: Repeated equal-tx full subsumption collapses n_nonempty < n_writes (r_i = 0 pruned).
        # Verifies R_live <= 3 * n_writes and safely derived general bound F_w = R_live / n_nonempty <= 3 * (n_writes / n_nonempty).
        s_eq = store_cls()
        ref = ExhaustiveBitemporalReference()
        try:
            n_writes = 0
            # 1 base doc on [0, 100) at tx=1
            e0 = s_eq.write("t", "k1", "alpha beta", valid_from=0.0, valid_to=100.0, tx_time=1.0)
            ref.record_write(e0.eid, "t", "k1", "alpha beta", 0.0, 100.0, 1.0)
            n_writes += 1
            # 6 non-adjacent splits at tx=2..7 -> base doc gets 7 remnants, plus 6 split docs
            # Then at the SAME tx=7, overwrite 5 of those split intervals? Wait: overwrite at same tx!
            # Better: at tx=2, write [10,15), then at SAME tx=2 overwrite [10,20) -> first becomes r_i=0!
            # Repeat 6 times at tx=2..7: each step writes an inner interval then fully subsumes it at SAME tx!
            for j in range(6):
                tx_j = 2.0 + j
                vf = 10.0 + j * 14.0
                # First write at tx_j on [vf, vf+3)
                ea = s_eq.write("t", "k1", "alpha delta", valid_from=vf, valid_to=vf + 3.0, tx_time=tx_j)
                ref.record_write(ea.eid, "t", "k1", "alpha delta", vf, vf + 3.0, tx_j)
                n_writes += 1
                # Second write at SAME tx_j on [vf, vf+6) -> strictly subsumes ea at equal tx_j -> r(ea) == 0!
                eb = s_eq.write("t", "k1", "alpha gamma", valid_from=vf, valid_to=vf + 6.0, tx_time=tx_j)
                ref.record_write(eb.eid, "t", "k1", "alpha gamma", vf, vf + 6.0, tx_j)
                n_writes += 1
                self.assertEqual(len(s_eq._eid_rects.get(ea.eid, ())), 0)

            st_eq = _compute_fw_stats(s_eq)
            self.assertEqual(n_writes, 13)
            self.assertEqual(st_eq["n_nonempty"], 7)  # 6 subsumed docs have r_i = 0!
            self.assertLessEqual(st_eq["r_live"], 3 * n_writes)
            # General bound F_w = R_live / n_nonempty <= 3 * (n_writes / n_nonempty)
            self.assertAlmostEqual(st_eq["fw"], st_eq["r_live"] / st_eq["n_nonempty"], places=12)
            self.assertLessEqual(st_eq["fw"], 3.0 * (n_writes / st_eq["n_nonempty"]) + 1e-12)
            # Verify exact oracle parity across both strict and equal-tx boundaries
            for v_q in [5.0, 11.0, 14.0, 25.0, 95.0]:
                for t_q in [1.0, 2.0, 5.0, 10.0]:
                    got = [(e.eid, sc) for e, sc in s_eq.recall("t", "alpha beta", top_k=5, as_of_valid=v_q, as_of_tx=t_q)]
                    exp = ref.recall("t", "alpha beta", 5, v_q, t_q)
                    self.assertEqual([x[0] for x in got], [x[0] for x in exp])
                    for (_, gs), (_, es) in zip(got, exp):
                        self.assertAlmostEqual(gs, es, places=11)
        finally:
            if hasattr(s_eq, "shutdown_async"):
                s_eq.shutdown_async(drain=True)

    def test_equal_tx_corollary_frozen_and_r16(self) -> None:
        self._run_equal_tx_check(ChronoSnapshotStore)
        self._run_equal_tx_check(NativePostingCompactStore)

    def test_item6_worked_example_purge_retain_and_hole_fill(self) -> None:
        """Verify minimal worked example (Item 6): purge_all vs retain_agg vs post-erasure hole fill."""
        for store_cls in (ChronoSnapshotStore, NativePostingCompactStore):
            for mode in ("purge_all", "retain_agg"):
                s = store_cls()
                ref = ExhaustiveBitemporalReference()
                try:
                    # A on [0,100) at tx=10; B overwrites [30,50) at tx=20
                    ea = s.write("t", "k", "alpha base", valid_from=0.0, valid_to=100.0, tx_time=10.0)
                    ref.record_write(ea.eid, "t", "k", "alpha base", 0.0, 100.0, 10.0)
                    eb = s.write("t", "k", "alpha beta", valid_from=30.0, valid_to=50.0, tx_time=20.0)
                    ref.record_write(eb.eid, "t", "k", "alpha beta", 30.0, 50.0, 20.0)
                    # Erase B at tx=25 (mode = purge_all or retain_agg)
                    s.erase("t", eb.eid, mode=mode)
                    ref.record_erase(eb.eid, "t", mode)

                    # Snapshot s1 = (v=40, t=25) inside the hole:
                    n1, _, df1 = s.snapshot_stats("t", ["alpha", "beta"], 40.0, 25.0)
                    if mode == "purge_all":
                        self.assertEqual((n1, df1.get("alpha", 0), df1.get("beta", 0)), (0, 0, 0))
                    else:
                        # D_s = empty, H_s = {B} -> N_s = 1, DF(alpha) = 1, DF(beta) = 1!
                        self.assertEqual((n1, df1.get("alpha", 0), df1.get("beta", 0)), (1, 1, 1))
                    self.assertEqual(s.recall("t", "alpha beta", top_k=5, as_of_valid=40.0, as_of_tx=25.0), [])

                    # Subsequent hole-fill write C on [30,50) at tx=30:
                    ec = s.write("t", "k", "alpha gamma", valid_from=30.0, valid_to=50.0, tx_time=30.0)
                    ref.record_write(ec.eid, "t", "k", "alpha gamma", 30.0, 50.0, 30.0)

                    # Snapshot s2 = (v=40, t=35) after hole fill:
                    n2, _, df2 = s.snapshot_stats("t", ["alpha", "beta", "gamma"], 40.0, 35.0)
                    if mode == "purge_all":
                        # D_s = {C}, H_s = empty -> N_s = 1, DF(alpha)=1, DF(beta)=0, DF(gamma)=1
                        self.assertEqual((n2, df2.get("alpha", 0), df2.get("beta", 0), df2.get("gamma", 0)), (1, 1, 0, 1))
                    else:
                        # D_s = {C}, H_s = {B} (open-ended pre-erasure rect) -> N_s = 2, DF(alpha)=2, DF(beta)=1, DF(gamma)=1!
                        self.assertEqual((n2, df2.get("alpha", 0), df2.get("beta", 0), df2.get("gamma", 0)), (2, 2, 1, 1))

                    # Exact oracle parity on recall at s2 = (40, 35)
                    got = [(e.eid, sc) for e, sc in s.recall("t", "alpha gamma", top_k=5, as_of_valid=40.0, as_of_tx=35.0)]
                    exp = ref.recall("t", "alpha gamma", 5, 40.0, 35.0)
                    self.assertEqual([x[0] for x in got], [x[0] for x in exp])
                    for (_, gs), (_, es) in zip(got, exp):
                        self.assertAlmostEqual(gs, es, places=11)
                finally:
                    if hasattr(s, "shutdown_async"):
                        s.shutdown_async(drain=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
