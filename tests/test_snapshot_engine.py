"""Differential & property tests for ChronoSnapshotStore (ChronoLSM v2)."""
import math
import random
import tempfile
import unittest
from pathlib import Path

from chrono_lsm.snapshot_engine import ChronoSnapshotStore


class TestChronoSnapshotStore(unittest.TestCase):
    def test_zero_ranking_drift_same_and_cross_tenant(self) -> None:
        """Exact reproduction of Codex ranking.py: zero drift under future/cross-tenant writes."""
        for other_tenant in ("t", "other"):
            s = ChronoSnapshotStore()
            s.write("t", "a", "alpha alpha", valid_from=10, tx_time=10)
            s.write("t", "b", "beta filler", valid_from=10, tx_time=10)

            before = [(e.eid, round(sc, 12)) for e, sc in s.recall("t", "alpha beta", as_of_valid=15, as_of_tx=15, top_k=2)]
            oracle_before = [(e.eid, round(sc, 12)) for e, sc in s.recall_oracle("t", "alpha beta", as_of_valid=15, as_of_tx=15, top_k=2)]
            self.assertEqual(before, oracle_before)

            # Future write in same tenant or different tenant
            s.write(other_tenant, "c", "alpha filler", valid_from=20, tx_time=20)
            after = [(e.eid, round(sc, 12)) for e, sc in s.recall("t", "alpha beta", as_of_valid=15, as_of_tx=15, top_k=2)]
            oracle_after = [(e.eid, round(sc, 12)) for e, sc in s.recall_oracle("t", "alpha beta", as_of_valid=15, as_of_tx=15, top_k=2)]

            self.assertEqual(before, after, f"Ranking drifted for tenant={other_tenant}!")
            self.assertEqual(after, oracle_after)
            # Confirm D1 stays strictly #1 ahead of D2
            self.assertEqual([x[0] for x in after], [1, 2])

    def test_2d_retroactive_correction_3hop_out_of_order(self) -> None:
        """10 -> 30 -> 20 out-of-order valid_from split without duplicating raw evidence."""
        s = ChronoSnapshotStore()
        a = s.write("t", "city", "beijing home", valid_from=10, tx_time=1010)
        b = s.write("t", "city", "guangzhou home", valid_from=30, tx_time=1020)
        c = s.write("t", "city", "shanghai home", valid_from=20, tx_time=1030)

        # Evidence stored strictly once (3 items), even though rectangles split
        bd = s.storage_breakdown()
        self.assertEqual(bd["evidence_count"], 3)
        self.assertGreater(bd["rect_count"], 3)

        # Check every cell of the 2D (v_q, t_q) matrix
        cases = [
            (5, 1015, []),
            (15, 1015, [a.eid]),
            (25, 1015, [a.eid]),
            (35, 1015, [a.eid]),
            (15, 1025, [a.eid]),
            (25, 1025, [a.eid]),
            (35, 1025, [b.eid]),
            (15, 1035, [a.eid]),
            (25, 1035, [c.eid]),   # <-- Previously failed in v1 (returned [C, A])!
            (35, 1035, [c.eid]),
        ]
        for v_q, t_q, expected in cases:
            got = [e.eid for e, _ in s.recall("t", "home", as_of_valid=v_q, as_of_tx=t_q, top_k=5)]
            oracle = [e.eid for e, _ in s.recall_oracle("t", "home", as_of_valid=v_q, as_of_tx=t_q, top_k=5)]
            self.assertEqual(got, expected, f"Mismatch at (v={v_q}, t={t_q})")
            self.assertEqual(got, oracle)

    def test_differential_fuzz_vs_oracle(self) -> None:
        """Randomized out-of-order writes + finite valid_to + cross-tenant queries vs Oracle."""
        rng = random.Random(20261225)
        vocab = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "tokyo", "paris", "budget"]
        tenants = ["t0", "t1", "t2"]
        entities = [f"e{i}" for i in range(15)]

        s = ChronoSnapshotStore(block_size=16)
        tx = 100.0
        max_score_err = 0.0
        queries_checked = 0

        for step in range(400):
            tenant = rng.choice(tenants)
            entity = rng.choice(entities)
            tx += rng.choice([1.0, 2.0, 5.0])
            vf = float(rng.choice(range(0, 120, 10)))
            if rng.random() < 0.3:
                vt = vf + float(rng.choice([10, 20, 30, 50]))
            else:
                vt = None
            words = [rng.choice(vocab) for _ in range(rng.randint(1, 6))]
            s.write(tenant, entity, " ".join(words), valid_from=vf, valid_to=vt, tx_time=tx)

            if (step + 1) % 20 == 0:
                for _ in range(5):
                    qt = rng.choice(tenants)
                    qv = float(rng.choice(range(0, 130, 5)))
                    qtx = float(rng.randint(95, int(tx) + 5))
                    query = " ".join(rng.sample(vocab, k=rng.randint(1, 3)))
                    got = s.recall(qt, query, top_k=5, as_of_valid=qv, as_of_tx=qtx)
                    ref = s.recall_oracle(qt, query, top_k=5, as_of_valid=qv, as_of_tx=qtx)
                    self.assertEqual(
                        [e.eid for e, _ in got],
                        [e.eid for e, _ in ref],
                        f"Top-k mismatch at step={step}, (t={qt}, v={qv}, tx={qtx}, q={query!r})",
                    )
                    for (_, sc_g), (_, sc_r) in zip(got, ref):
                        err = abs(sc_g - sc_r)
                        max_score_err = max(max_score_err, err)
                        self.assertLess(err, 1e-11)
                    queries_checked += 1

        self.assertGreaterEqual(queries_checked, 100)
        self.assertLess(max_score_err, 1e-11)

    def test_differential_fuzz_with_erasure(self) -> None:
        """Randomized writes + local purge_all erasures match Oracle exactly."""
        rng = random.Random(42)
        vocab = ["alpha", "beta", "gamma", "delta", "secret"]
        s = ChronoSnapshotStore(block_size=8)
        eids = []
        tx = 10.0
        for i in range(120):
            tx += 2.0
            vf = float(rng.choice([0, 10, 20, 30, 40]))
            vt = vf + float(rng.choice([20, 40])) if rng.random() < 0.25 else None
            text = " ".join(rng.choices(vocab, k=rng.randint(1, 5)))
            ev = s.write("t0", f"e{i % 10}", text, valid_from=vf, valid_to=vt, tx_time=tx)
            eids.append(ev.eid)
            if i % 7 == 6 and eids:
                victim = rng.choice(eids)
                s.erase("t0", victim, mode="purge_all")
                eids.remove(victim)
                for _ in range(3):
                    qv = float(rng.choice([5, 15, 25, 35, 45]))
                    qtx = float(rng.randint(10, int(tx) + 2))
                    q = " ".join(rng.sample(vocab, k=2))
                    got = s.recall("t0", q, top_k=5, as_of_valid=qv, as_of_tx=qtx)
                    ref = s.recall_oracle("t0", q, top_k=5, as_of_valid=qv, as_of_tx=qtx)
                    self.assertEqual([e.eid for e, _ in got], [e.eid for e, _ in ref])
                    for (_, sg), (_, sr) in zip(got, ref):
                        self.assertAlmostEqual(sg, sr, places=11)

    def test_erasure_modes_purge_all_vs_retain_agg(self) -> None:
        """Compare purge_all (zero IDF trace) vs retain_agg (payload wiped, ranking preserved)."""
        # Setup identical stores
        def make():
            st = ChronoSnapshotStore()
            e1 = st.write("t", "a", "alpha alpha", valid_from=10, tx_time=10)
            e2 = st.write("t", "b", "beta filler", valid_from=10, tx_time=10)
            e3 = st.write("t", "c", "alpha PII_TOKEN_999", valid_from=10, tx_time=10)
            return st, e1, e2, e3

        s_purge, e1, e2, e3 = make()
        before_stats = s_purge.snapshot_stats("t", ["alpha", "beta"], 15, 15)
        self.assertEqual(before_stats[0], 3)
        self.assertEqual(before_stats[2]["alpha"], 2)

        s_purge.erase("t", e3.eid, mode="purge_all")
        self.assertFalse(s_purge.raw_bytes_contain("PII_TOKEN_999"))
        after_purge_stats = s_purge.snapshot_stats("t", ["alpha", "beta"], 15, 15)
        self.assertEqual(after_purge_stats[0], 2)
        self.assertEqual(after_purge_stats[2]["alpha"], 1)
        got = s_purge.recall("t", "alpha beta", as_of_valid=15, as_of_tx=15)
        ref = s_purge.recall_oracle("t", "alpha beta", as_of_valid=15, as_of_tx=15)
        self.assertEqual([(e.eid, round(sc, 12)) for e, sc in got], [(e.eid, round(sc, 12)) for e, sc in ref])

        s_agg, _, _, e3_agg = make()
        s_agg.erase("t", e3_agg.eid, mode="retain_agg")
        self.assertFalse(s_agg.raw_bytes_contain("PII_TOKEN_999"))
        after_agg_stats = s_agg.snapshot_stats("t", ["alpha", "beta"], 15, 15)
        # Historical aggregate counts remain unchanged while PII payload is gone
        self.assertEqual(after_agg_stats, before_stats)

    def test_hybrid_tail_promotion_fuzz(self) -> None:
        """Low promotion threshold (4) stresses tail->promoted transitions under updates & erasures."""
        rng = random.Random(999)
        vocab = [f"tok{i}" for i in range(120)]
        s = ChronoSnapshotStore(block_size=8, df_promote_threshold=6)
        eids = []
        tx = 10.0
        for i in range(180):
            tx += 2.0
            vf = float(rng.choice([0, 10, 20, 30, 40, 50]))
            vt = vf + float(rng.choice([20, 30])) if rng.random() < 0.25 else None
            text = " ".join(rng.choices(vocab, k=rng.randint(2, 5)))
            ev = s.write("t0", f"e{i % 15}", text, valid_from=vf, valid_to=vt, tx_time=tx)
            eids.append(ev.eid)
            if i % 9 == 8 and eids:
                victim = rng.choice(eids)
                s.erase("t0", victim, mode="purge_all")
                eids.remove(victim)
            if i % 15 == 14:
                for _ in range(4):
                    qv = float(rng.choice([5, 15, 25, 35, 45]))
                    qtx = float(rng.randint(10, int(tx) + 2))
                    q = " ".join(rng.sample(vocab, k=2))
                    got = s.recall("t0", q, top_k=5, as_of_valid=qv, as_of_tx=qtx)
                    ref = s.recall_oracle("t0", q, top_k=5, as_of_valid=qv, as_of_tx=qtx)
                    self.assertEqual([e.eid for e, _ in got], [e.eid for e, _ in ref])
                    for (_, sg), (_, sr) in zip(got, ref):
                        self.assertAlmostEqual(sg, sr, places=11)
        bd = s.storage_breakdown()
        self.assertLess(bd["promoted_terms"], bd["total_terms"])

    def test_disk_persistence_unicode_torn_utf8_and_erasure(self) -> None:
        """Verify U+2028, partial UTF-8 torn tail, generational checkpoint, and disk erasure."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            with ChronoSnapshotStore(data_dir=d, sync_wal=True, df_promote_threshold=2) as s:
                e1 = s.write("t", "u1", "alpha\u2028beta keep_me", valid_from=10, tx_time=10)
                e2 = s.write("t", "u2", "SECRET_PII_777 alpha", valid_from=10, tx_time=11)
                s.checkpoint()
                e3 = s.write("t", "u1", "gamma replacement", valid_from=20, tx_time=20)
                self.assertEqual(e1.eid, 1)
                self.assertEqual(e2.eid, 2)
                self.assertEqual(e3.eid, 3)

            # Append a partial multi-byte UTF-8 torn tail to WAL
            wal = d / "wal.jsonl"
            with open(wal, "ab") as f:
                f.write('{"op":"put","raw_content":"中'.encode("utf-8")[:-1])

            with ChronoSnapshotStore(data_dir=d, sync_wal=True, df_promote_threshold=2) as s2:
                # U+2028 doc & post-checkpoint doc both recovered cleanly; 2D matrix exact!
                h_15_15 = [e.eid for e, _ in s2.recall("t", "alpha", as_of_valid=15, as_of_tx=15)]
                self.assertEqual(sorted(h_15_15), [1, 2])
                h_15_25 = [e.eid for e, _ in s2.recall("t", "alpha", as_of_valid=15, as_of_tx=25)]
                self.assertEqual(sorted(h_15_25), [1, 2])
                h_25_25 = [e.eid for e, _ in s2.recall("t", "gamma", as_of_valid=25, as_of_tx=25)]
                self.assertEqual(h_25_25, [3])

                # Physical purge scrubs cold page + WAL on disk
                s2.erase("t", 2, mode="purge_all")
                self.assertFalse(s2.disk_bytes_contain("SECRET_PII_777"))

            with ChronoSnapshotStore(data_dir=d) as s3:
                self.assertFalse(s3.disk_bytes_contain("SECRET_PII_777"))
                h_after = [e.eid for e, _ in s3.recall("t", "alpha", as_of_valid=15, as_of_tx=15)]
                self.assertEqual(h_after, [1])


if __name__ == "__main__":
    unittest.main()
