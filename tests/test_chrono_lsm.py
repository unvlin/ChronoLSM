"""Correctness, durability, GDPR disk-erasure, and concurrency tests for ChronoLSMStore."""
from __future__ import annotations

import importlib.util
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chrono_lsm.engine import ChronoLSMStore  # noqa: E402

_bm25_spec = importlib.util.spec_from_file_location(
    "memhub_bm25", ROOT / "baselines" / "memhub" / "memhub" / "retrieval" / "bm25.py"
)
_memhub_bm25 = importlib.util.module_from_spec(_bm25_spec)
_bm25_spec.loader.exec_module(_memhub_bm25)
LexicalIndex = _memhub_bm25.LexicalIndex
tokenize = _memhub_bm25.tokenize


class TestChronoLSM(unittest.TestCase):
    def test_bm25_exact_parity_with_memhub(self) -> None:
        docs = [
            "user switched billing account from A to B in Shanghai",
            "user requested invoice refund for campaign alpha 2026",
            "user preferred dark mode and concise Python answers",
            "ad account B exceeded daily budget threshold 5000",
            "customer support closed ticket T-882 after policy update",
        ]
        store = ChronoLSMStore(memtable_limit=2, l0_compact_threshold=10)
        for idx, d in enumerate(docs):
            store.write("t1", f"e{idx}", d, valid_from=1.0, tx_time=1.0)

        query = "billing account B budget"
        memhub_idx = LexicalIndex(docs)
        expected = sorted(memhub_idx.scores(tokenize(query)).items(), key=lambda kv: kv[1], reverse=True)
        got = store.recall("t1", query, top_k=10)

        self.assertEqual([i + 1 for i, _ in expected], [r.doc_id for r, _ in got])
        for (_, e_score), (_, g_score) in zip(expected, got):
            self.assertAlmostEqual(e_score, g_score, places=10)

    def test_bitemporal_multihop_supersession(self) -> None:
        store = ChronoLSMStore()
        v1 = store.write("t1", "billing.account", "active billing account is Alpha-01", valid_from=10, tx_time=10)
        v2 = store.write("t1", "billing.account", "active billing account is Beta-02", valid_from=20, tx_time=20)
        v3 = store.write("t1", "billing.account", "active billing account is Gamma-03", valid_from=30, tx_time=30)

        now_hits = store.recall("t1", "active billing account", top_k=5)
        self.assertEqual([r.doc_id for r, _ in now_hits], [v3.doc_id])

        t15 = store.recall("t1", "active billing account", as_of_valid=15, as_of_tx=15)
        self.assertEqual([r.doc_id for r, _ in t15], [v1.doc_id])

        t25 = store.recall("t1", "active billing account", as_of_valid=25, as_of_tx=25)
        self.assertEqual([r.doc_id for r, _ in t25], [v2.doc_id])

        lineage = store.trace_lineage("t1", "billing.account")
        self.assertEqual([v.doc_id for v in lineage], [v1.doc_id, v2.doc_id, v3.doc_id])
        self.assertEqual(lineage[1].supersedes_id, v1.doc_id)
        self.assertEqual(lineage[2].supersedes_id, v2.doc_id)

    def test_gdpr_physical_purge(self) -> None:
        store = ChronoLSMStore(cold_page_size=2)
        secret = "SSN_999_88_7777_TOP_SECRET"
        store.write("t1", "pii.ssn", f"customer provided {secret} during onboarding", valid_from=1, tx_time=1)
        store.write("t1", "pref.theme", "user prefers dark mode", valid_from=2, tx_time=2)
        store.flush()
        self.assertTrue(store.raw_bytes_contain(secret))

        purged = store.forget("t1", entity_key="pii.ssn", physical_purge=True)
        self.assertEqual(purged, 1)
        self.assertEqual(store.recall("t1", secret), [])
        self.assertFalse(store.raw_bytes_contain(secret))
        self.assertEqual(len(store.recall("t1", "dark mode")), 1)

    def test_wal_recovery_and_disk_gdpr_scrub(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "db"
            secret = "CARD_4111_XXXX_8888_PRIVATE"
            with ChronoLSMStore(data_dir=d, cold_page_size=2) as s:
                s.write("t1", "card", f"saved card {secret}", valid_from=1, tx_time=1)
                s.write("t1", "tier", "account tier is Standard", valid_from=2, tx_time=2)
                s.checkpoint()
                # Post-checkpoint WAL write
                s.write("t1", "tier", "account tier is Enterprise", valid_from=3, tx_time=3)

            # Simulate torn tail line in WAL
            wal = d / "wal.jsonl"
            with open(wal, "a", encoding="utf-8") as f:
                f.write('{"op": "put", "rec": {"truncated\n')

            with ChronoLSMStore(data_dir=d, cold_page_size=2) as s2:
                self.assertTrue(s2.disk_bytes_contain(secret))
                tier_hits = s2.recall("t1", "account tier", top_k=5)
                self.assertEqual(len(tier_hits), 1)
                self.assertIn("Enterprise", tier_hits[0][0].raw_content)

                # Historical time-travel survives crash recovery.
                t2 = s2.recall("t1", "account tier", as_of_valid=2.5, as_of_tx=2.5)
                self.assertEqual(len(t2), 1)
                self.assertIn("Standard", t2[0][0].raw_content)

                # Physical GDPR erasure wipes cold pages AND WAL on disk.
                s2.forget("t1", entity_key="card", physical_purge=True)
                self.assertFalse(s2.disk_bytes_contain(secret))
                self.assertEqual(s2.recall("t1", secret), [])
                self.assertEqual(len(s2.recall("t1", "Enterprise")), 1)

    def test_concurrent_rw_safety(self) -> None:
        store = ChronoLSMStore(memtable_limit=32, l0_compact_threshold=4)
        for i in range(100):
            store.write("t1", f"init_{i}", f"initial account policy memo {i}", valid_from=float(i), tx_time=float(i))

        errors: list[Exception] = []

        def writer(wid: int) -> None:
            try:
                for i in range(60):
                    store.write(
                        "t1",
                        f"w{wid}_{i}",
                        f"worker {wid} updated billing quota {i}",
                        valid_from=1000.0 + i,
                        tx_time=1000.0 + i,
                    )
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        def reader() -> None:
            try:
                for _ in range(120):
                    _ = store.recall("t1", "billing quota policy", top_k=5)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(w,)) for w in range(2)]
        threads += [threading.Thread(target=reader) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertEqual(store.stats()["live_docs"], 100 + 2 * 60)

    def test_background_compaction(self) -> None:
        with ChronoLSMStore(memtable_limit=16, l0_compact_threshold=3, background_compaction=True) as s:
            for i in range(120):
                s.write("t1", f"bg_{i}", f"background compaction billing memo {i}", valid_from=float(i), tx_time=float(i))
            s.wait_compaction()
            hits = s.recall("t1", "billing memo 119", top_k=5)
            self.assertTrue(any(r.entity_key == "bg_119" for r, _ in hits))
            self.assertEqual(s.stats()["live_docs"], 120)
            self.assertGreaterEqual(s.stats()["compactions"], 1)

    def test_hybrid_rrf_and_gdpr_embedding_purge(self) -> None:
        store = ChronoLSMStore()
        # Lexical query shares NO tokens with doc_semantic, yet dense vector matches it!
        store.write(
            "t1",
            "billing.override",
            "client transitioned invoice ledger to Tokyo branch",
            valid_from=1,
            tx_time=1,
            embedding=[1.0, 0.0, 0.0],
        )
        store.write(
            "t1",
            "pref.font",
            "preferred font size is 14pt",
            valid_from=2,
            tx_time=2,
            embedding=[0.0, 1.0, 0.0],
        )
        hits = store.recall_hybrid("t1", "tokyo branch", query_embedding=[0.98, 0.02, 0.0], top_k=2)
        self.assertEqual(hits[0][0].entity_key, "billing.override")

        # Pure semantic match with zero lexical overlap
        sem_hits = store.recall_hybrid("t1", "zzzznonexistent", query_embedding=[0.99, 0.01, 0.0], top_k=2)
        self.assertEqual(sem_hits[0][0].entity_key, "billing.override")

        # GDPR purge removes dense embedding too
        store.forget("t1", entity_key="billing.override", physical_purge=True)
        after = store.recall_dense("t1", [1.0, 0.0, 0.0], top_k=2)
        self.assertTrue(all(r.entity_key != "billing.override" for r, _ in after))

    def test_temporal_tombstone_time_travel(self) -> None:
        store = ChronoLSMStore()
        rec = store.write("t1", "policy.cap", "daily spend cap is 5000", valid_from=10.0, tx_time=10.0)
        # Logical tombstone at tx_time=20.0 preserves historical pre-deletion read.
        store.forget("t1", doc_id=rec.doc_id, physical_purge=False, tx_time=20.0)
        self.assertEqual(store.recall("t1", "daily spend cap"), [])
        self.assertEqual(store.recall("t1", "daily spend cap", as_of_valid=15.0, as_of_tx=25.0), [])
        before = store.recall("t1", "daily spend cap", as_of_valid=15.0, as_of_tx=15.0)
        self.assertEqual(len(before), 1)
        self.assertEqual(before[0][0].doc_id, rec.doc_id)


if __name__ == "__main__":
    unittest.main()
