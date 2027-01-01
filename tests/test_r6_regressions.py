"""Permanent R6 regression & independent-oracle verification suite for ChronoSnapshotStore.

Covers:
  - B01: Cross-process deterministic ranking across PYTHONHASHSEED & query word
         permutations, plus real tiny-difference tie-preservation check.
  - B02: Full Write -> Promote -> retain_agg Erase -> Demote -> Re-Promote ->
         Checkpoint -> Reopen chain verifying N, AvgDL, DF, visible_eids, BM25.
  - B03: Implicit current recall() vs explicit post-all-tx recall() after retain_agg.
  - B04: Per-entity tx watermark preserved across purge_all & restart.
  - B05: Checkpoint I/O failure retry (OSError on _write_page_disk) preserves staging.
  - B06: Continuous strict budget enforcement across incremental write() after rebalance.
  - B07: Analytical-only snapshot_stats() telemetry feeds rebalance_adaptive_index().
  - B08: Missing rects_file or cold page referenced by manifest.json raises FileNotFoundError.
  - B09: Rejected invalid input (bad embedding / NaN tx / empty interval) does NOT advance watermark.
  - D02: Erase I/O failure puts store into fail-closed recovery state; reopen recovers cleanly.
  - D03: Interior corrupted WAL frame raises ValueError; torn final UTF-8 frame safely truncated.
  - E11: Independent event-replay Oracle (never calling engine visible_eids_at or rects)
         over 150 random bitemporal writes + retroactive overrides + purge_all erasures.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chrono_lsm.engine import BM25_B, BM25_K1, tokenize
from chrono_lsm.snapshot_engine import ChronoSnapshotStore, INF


class IndependentEventReplayOracle:
    """Zero-engine-sharing reference Oracle using pure event-log replay."""

    def __init__(self, k1: float = BM25_K1, b: float = BM25_B) -> None:
        self.k1 = k1
        self.b = b
        self._writes: List[dict] = []
        self._docs: Dict[int, Tuple[str, int, Dict[str, int]]] = {}
        self._purged: Set[int] = set()

    def record_write(
        self,
        eid: int,
        tenant: str,
        entity_key: str,
        raw_content: str,
        vf: float,
        vt: float,
        tx: float,
    ) -> None:
        counts = dict(Counter(tokenize(raw_content)))
        dl = sum(counts.values())
        self._docs[eid] = (tenant, dl, counts)
        self._writes.append(
            {
                "eid": eid,
                "tenant": tenant,
                "entity_key": entity_key,
                "vf": vf,
                "vt": vt,
                "tx": tx,
            }
        )

    def record_purge(self, eid: int) -> None:
        self._purged.add(eid)

    def visible_eids(self, tenant: str, v_q: float, t_q: float) -> Set[int]:
        """Determine visible eids strictly by replaying writes in tx order (no rectangles)."""
        winner_by_entity: Dict[str, int] = {}
        # Sort by (tx, eid) to preserve exact per-entity write order
        for w in sorted(self._writes, key=lambda x: (x["tx"], x["eid"])):
            if w["tenant"] != tenant:
                continue
            if w["tx"] > t_q:
                break
            if w["vf"] <= v_q < w["vt"]:
                winner_by_entity[w["entity_key"]] = w["eid"]
        return {eid for eid in winner_by_entity.values() if eid not in self._purged}

    def snapshot_stats(
        self, tenant: str, terms: List[str], v_q: float, t_q: float
    ) -> Tuple[int, float, Dict[str, int]]:
        vis = self.visible_eids(tenant, v_q, t_q)
        n_s = len(vis)
        if n_s == 0:
            return 0, 1.0, {}
        tot_dl = sum(self._docs[eid][1] for eid in vis)
        avgdl = (tot_dl / n_s) or 1.0
        df_map: Dict[str, int] = {}
        for t in terms:
            df = sum(1 for eid in vis if t in self._docs[eid][2])
            if df > 0:
                df_map[t] = df
        return n_s, avgdl, df_map

    def recall(
        self, tenant: str, query: str, top_k: int, v_q: float, t_q: float
    ) -> List[Tuple[int, float]]:
        q_terms = sorted({t for t in tokenize(query) if t})
        if not q_terms or top_k <= 0:
            return []
        vis = self.visible_eids(tenant, v_q, t_q)
        n_s = len(vis)
        if n_s == 0:
            return []
        avgdl = (sum(self._docs[eid][1] for eid in vis) / n_s) or 1.0
        df_map = {t: sum(1 for eid in vis if t in self._docs[eid][2]) for t in q_terms}
        k1p1 = self.k1 + 1.0
        k1_1mb = self.k1 * (1.0 - self.b)
        k1_b_inv = (self.k1 * self.b) / avgdl
        scores: Dict[int, float] = {}
        for eid in vis:
            _, dl, counts = self._docs[eid]
            parts: List[float] = []
            for t in q_terms:
                df = df_map[t]
                tf = counts.get(t, 0)
                if df > 0 and tf > 0:
                    idf = math.log((n_s - df + 0.5) / (df + 0.5) + 1.0)
                    parts.append((idf * k1p1 * tf) / (tf + k1_1mb + k1_b_inv * (dl or 1)))
            if parts:
                scores[eid] = math.fsum(parts)
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]


class TestR6Regressions(unittest.TestCase):
    def test_b01_cross_process_deterministic_ranking_and_tiny_diff(self) -> None:
        """B01: Identical ranking across PYTHONHASHSEED & query permutations; tiny real diffs preserved."""
        script = (
            "import itertools, json, sys\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from chrono_lsm.snapshot_engine import ChronoSnapshotStore\n"
            "s = ChronoSnapshotStore(df_promote_threshold=1)\n"
            "s.write('t', 'e1', 'alpha beta gamma delta filler', valid_from=1, tx_time=1)\n"
            "s.write('t', 'e2', 'delta gamma beta alpha filler', valid_from=1, tx_time=2)\n"
            "s.write('t', 'e3', 'alpha beta gamma pad1 pad2', valid_from=1, tx_time=3)\n"
            "s.write('t', 'e4', 'beta delta gamma pad1', valid_from=1, tx_time=4)\n"
            "terms = ['alpha', 'beta', 'gamma', 'delta']\n"
            "out = []\n"
            "for perm in itertools.permutations(terms):\n"
            "    q = ' '.join(perm)\n"
            "    r = [(e.eid, repr(sc)) for e, sc in s.recall('t', q, top_k=4, as_of_valid=5, as_of_tx=5)]\n"
            "    out.append(r)\n"
            "print(json.dumps(out))\n"
        )
        results_by_seed = []
        for seed in ("1", "42", "999999", "2147483647"):
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = seed
            proc = subprocess.run(
                [sys.executable, "-c", script],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            perm_rankings = json.loads(proc.stdout)
            self.assertEqual(len(perm_rankings), 24)
            # Every permutation of query words must yield the exact same ranking & exact bit-for-bit float repr
            for pr in perm_rankings[1:]:
                self.assertEqual(pr, perm_rankings[0])
            results_by_seed.append(perm_rankings[0])

        for r in results_by_seed[1:]:
            self.assertEqual(r, results_by_seed[0])

        # Real tiny-difference test: larger eid has strictly higher score by ~1e-7; must NOT be rounded away!
        s = ChronoSnapshotStore()
        long_pad_a = " ".join(["pad"] * 5000)
        long_pad_b = " ".join(["pad"] * 4999)
        e_low = s.write("t", "e_low", f"needle {long_pad_a}", valid_from=1, tx_time=1)
        e_high = s.write("t", "e_high", f"needle {long_pad_b}", valid_from=1, tx_time=2)
        self.assertLess(e_low.eid, e_high.eid)

        got = s.recall("t", "needle", top_k=2, as_of_valid=5, as_of_tx=5)
        ref = s.recall_oracle("t", "needle", top_k=2, as_of_valid=5, as_of_tx=5)
        self.assertEqual([e.eid for e, _ in got], [e_high.eid, e_low.eid])
        self.assertEqual([e.eid for e, _ in got], [e.eid for e, _ in ref])
        self.assertGreater(got[0][1], got[1][1])
        self.assertLess(got[0][1] - got[1][1], 1e-3)

    def test_b02_retain_agg_promote_demote_repromote_checkpoint_reopen_chain(self) -> None:
        """B02: Write -> Promote -> retain_agg -> Demote -> Re-Promote -> Checkpoint -> Reopen."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            query = "alpha beta common"
            terms = ["alpha", "beta", "common", "secretvictim"]

            with ChronoSnapshotStore(data_dir=d, df_promote_threshold=100, sync_wal=True) as s:
                # 1. Write
                e1 = s.write("t", "u1", "alpha common pad", valid_from=10, tx_time=10)
                e2 = s.write("t", "u2", "beta common secretvictim", valid_from=10, tx_time=11)
                e3 = s.write("t", "u3", "alpha beta pad", valid_from=10, tx_time=12)

                st_write = s.snapshot_stats("t", terms, 15, 15)
                vis_write = s.visible_eids_at("t", 15, 15)
                rec_write = [(e.eid, sc) for e, sc in s.recall("t", query, top_k=5, as_of_valid=15, as_of_tx=15)]
                self.assertEqual(st_write[0], 3)
                self.assertEqual(vis_write, {e1.eid, e2.eid, e3.eid})

                # 2. Promote
                for term in ("alpha", "beta", "common"):
                    s._promote_term("t", term)
                self.assertEqual(s.snapshot_stats("t", terms, 15, 15), st_write)
                self.assertEqual(s.visible_eids_at("t", 15, 15), vis_write)
                self.assertEqual(
                    [(e.eid, sc) for e, sc in s.recall("t", query, top_k=5, as_of_valid=15, as_of_tx=15)],
                    rec_write,
                )

                # 3. retain_agg Erase e2
                s.erase("t", e2.eid, mode="retain_agg")
                self.assertFalse(s.raw_bytes_contain("secretvictim"))
                self.assertFalse(s.disk_bytes_contain("secretvictim"))

                st_after = s.snapshot_stats("t", terms, 15, 15)
                vis_after = s.visible_eids_at("t", 15, 15)
                rec_after = [(e.eid, sc) for e, sc in s.recall("t", query, top_k=5, as_of_valid=15, as_of_tx=15)]
                self.assertEqual(st_after, st_write)
                self.assertEqual(vis_after, {e1.eid, e3.eid})
                self.assertEqual([eid for eid, _ in rec_after], [eid for eid, _ in rec_write if eid != e2.eid])

                # 4. Demote promoted terms
                self.assertTrue(s.demote_term("t", "beta"))
                self.assertTrue(s.demote_term("t", "common"))
                self.assertEqual(s.snapshot_stats("t", terms, 15, 15), st_after)
                self.assertEqual(s.visible_eids_at("t", 15, 15), vis_after)
                self.assertEqual(
                    [(e.eid, sc) for e, sc in s.recall("t", query, top_k=5, as_of_valid=15, as_of_tx=15)],
                    rec_after,
                )

                # 5. Re-Promote
                s._promote_term("t", "beta")
                s._promote_term("t", "common")
                self.assertEqual(s.snapshot_stats("t", terms, 15, 15), st_after)
                self.assertEqual(s.visible_eids_at("t", 15, 15), vis_after)
                self.assertEqual(
                    [(e.eid, sc) for e, sc in s.recall("t", query, top_k=5, as_of_valid=15, as_of_tx=15)],
                    rec_after,
                )

                # 6. Checkpoint
                s.checkpoint()
                self.assertEqual(s.snapshot_stats("t", terms, 15, 15), st_after)
                self.assertEqual(s.visible_eids_at("t", 15, 15), vis_after)
                self.assertEqual(
                    [(e.eid, sc) for e, sc in s.recall("t", query, top_k=5, as_of_valid=15, as_of_tx=15)],
                    rec_after,
                )

            # 7. Reopen (both unpromoted threshold=100 and eager threshold=0)
            for thresh in (100, 0):
                with ChronoSnapshotStore(data_dir=d, df_promote_threshold=thresh) as s2:
                    self.assertFalse(s2.disk_bytes_contain("secretvictim"))
                    self.assertEqual(s2.snapshot_stats("t", terms, 15, 15), st_after)
                    self.assertEqual(s2.visible_eids_at("t", 15, 15), vis_after)
                    rec_reopen = [
                        (e.eid, sc)
                        for e, sc in s2.recall("t", query, top_k=5, as_of_valid=15, as_of_tx=15)
                    ]
                    self.assertEqual(rec_reopen, rec_after)

    def test_b03_implicit_current_vs_explicit_post_tx_recall_after_retain_agg(self) -> None:
        """B03: Implicit recall() matches explicit post-all-tx recall() after retain_agg & reopen."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            with ChronoSnapshotStore(data_dir=d, sync_wal=True) as s:
                s.write("t", "a", "alpha alpha", valid_from=10, tx_time=10)
                s.write("t", "b", "beta filler", valid_from=10, tx_time=11)
                e3 = s.write("t", "c", "alpha secret_row", valid_from=10, tx_time=12)
                s.erase("t", e3.eid, mode="retain_agg")

                implicit_res = [(e.eid, sc) for e, sc in s.recall("t", "alpha beta", top_k=5)]
                explicit_res = [
                    (e.eid, sc)
                    for e, sc in s.recall("t", "alpha beta", top_k=5, as_of_valid=1e12, as_of_tx=1e12)
                ]
                self.assertEqual(implicit_res, explicit_res)
                s.checkpoint()

            with ChronoSnapshotStore(data_dir=d) as s2:
                implicit_reopen = [(e.eid, sc) for e, sc in s2.recall("t", "alpha beta", top_k=5)]
                explicit_reopen = [
                    (e.eid, sc)
                    for e, sc in s2.recall("t", "alpha beta", top_k=5, as_of_valid=1e12, as_of_tx=1e12)
                ]
                self.assertEqual(implicit_reopen, explicit_reopen)
                self.assertEqual(implicit_reopen, explicit_res)

    def test_b04_entity_tx_watermark_preserved_across_erasure_and_restart(self) -> None:
        """B04: Rejects out-of-order tx=5 after purging tx=10 both before and after reopen."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            with ChronoSnapshotStore(data_dir=d, sync_wal=True) as s:
                e1 = s.write("t", "secret_entity_key", "payload v1", valid_from=1, tx_time=10)
                s.erase("t", e1.eid, mode="purge_all")
                with self.assertRaises(ValueError):
                    s.write("t", "secret_entity_key", "stale v0", valid_from=1, tx_time=5)
                # Ensure entity_key plaintext is NOT stored in manifest watermarks
                manifest_txt = (d / "manifest.json").read_text(encoding="utf-8")
                self.assertNotIn("secret_entity_key", manifest_txt)

            with ChronoSnapshotStore(data_dir=d, sync_wal=True) as s2:
                with self.assertRaises(ValueError):
                    s2.write("t", "secret_entity_key", "stale v0 after reopen", valid_from=1, tx_time=5)
                # Monotonic tx >= 10 still succeeds
                e2 = s2.write("t", "secret_entity_key", "fresh v2", valid_from=1, tx_time=11)
                self.assertEqual([e.eid for e, _ in s2.recall("t", "fresh", as_of_valid=5, as_of_tx=15)], [e2.eid])

    def test_b05_checkpoint_io_failure_retry_preserves_staged_records(self) -> None:
        """B05: OSError during _write_page_disk rolls back cleanly without losing staged records."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            with ChronoSnapshotStore(data_dir=d, sync_wal=True, cold_page_size=2) as s:
                e1 = s.write("t", "u1", "alpha staged_one", valid_from=1, tx_time=1)
                e2 = s.write("t", "u2", "beta staged_two", valid_from=1, tx_time=2)
                e3 = s.write("t", "u3", "gamma staged_three", valid_from=1, tx_time=3)

                orig_write = s._cold._write_page_disk
                call_count = {"n": 0}

                def flaky_write(pid: int, data: bytes, filename: str) -> None:
                    call_count["n"] += 1
                    if call_count["n"] == 2:
                        raise OSError("Simulated ENOSPC on second page")
                    orig_write(pid, data, filename)

                s._cold._write_page_disk = flaky_write  # type: ignore[method-assign]
                with self.assertRaises(OSError):
                    s.checkpoint()

                # Staging MUST still hold all 3 records, and partial page 1 must be rolled back
                self.assertEqual(set(s._cold._staging["t"].keys()), {e1.eid, e2.eid, e3.eid})
                self.assertEqual(list((d / "pages").glob("*.zlib")), [])

                # Restore disk writer and retry checkpoint
                s._cold._write_page_disk = orig_write  # type: ignore[method-assign]
                s.checkpoint()
                self.assertEqual(len(s._cold._staging), 0)

            with ChronoSnapshotStore(data_dir=d) as s2:
                got = [e.eid for e, _ in s2.recall("t", "alpha beta gamma", top_k=5, as_of_valid=5, as_of_tx=5)]
                self.assertEqual(sorted(got), [1, 2, 3])

    def test_b06_continuous_strict_budget_enforcement_on_incremental_writes(self) -> None:
        """B06: Incremental writes after rebalance_adaptive_index() strictly obey adaptive_budget_events."""
        budget = 80
        rng = random.Random(202606)
        vocab = [f"w{i}" for i in range(12)]
        s = ChronoSnapshotStore(block_size=8, adaptive_budget_events=budget)

        tx = 10.0
        for i in range(40):
            tx += 1.0
            txt = " ".join(rng.sample(vocab[:6], k=3))
            s.write("t0", f"e{i % 8}", txt, valid_from=float(i % 10), tx_time=tx)

        # Warm up query frequency and rebalance
        for _ in range(30):
            s.recall("t0", "w0 w1 w2", top_k=5, as_of_valid=5.0, as_of_tx=tx)
        res = s.rebalance_adaptive_index("t0", budget_events=budget)
        self.assertGreater(res["promoted"], 0)
        self.assertLessEqual(s.storage_breakdown()["stat_DF_events"], budget)

        # Now stream 100 incremental writes with retroactive splits that grow promoted term events
        for i in range(100):
            tx += 1.0
            vf = float(rng.randint(0, 8))
            vt = vf + float(rng.randint(2, 6)) if rng.random() < 0.5 else None
            txt = " ".join(rng.sample(vocab, k=3))
            s.write("t0", f"e{i % 8}", txt, valid_from=vf, valid_to=vt, tx_time=tx)
            self.assertLessEqual(
                s.storage_breakdown()["stat_DF_events"],
                budget,
                f"Budget exceeded on incremental write {i}",
            )

        # Verify exact Oracle agreement still holds
        for q in ("w0 w1", "w2 w3 w4", "w5 w6"):
            got = [(e.eid, round(sc, 12)) for e, sc in s.recall("t0", q, top_k=5, as_of_valid=5.0, as_of_tx=tx)]
            ref = [(e.eid, round(sc, 12)) for e, sc in s.recall_oracle("t0", q, top_k=5, as_of_valid=5.0, as_of_tx=tx)]
            self.assertEqual(got, ref)

    def test_b07_analytical_snapshot_stats_telemetry_feeds_adaptive_rebalance(self) -> None:
        """B07: Analytical-only snapshot_stats() calls (zero recall() calls) drive adaptive promotion."""
        budget = 200
        s = ChronoSnapshotStore(block_size=8, adaptive_budget_events=budget)
        for i in range(30):
            s.write("t0", f"e{i % 10}", f"hotone hottwo cold{i}", valid_from=float(i % 5), tx_time=float(10 + i))

        # ONLY call snapshot_stats(), NEVER call recall()
        for tq in range(15, 45):
            st = s.snapshot_stats("t0", ["hotone", "hottwo"], 3.0, float(tq))
            self.assertGreater(st[0], 0)

        res = s.rebalance_adaptive_index("t0", budget_events=budget)
        self.assertGreaterEqual(res["promoted"], 2)
        self.assertIn("hotone", s._stat_DF["t0"])
        self.assertIn("hottwo", s._stat_DF["t0"])
        self.assertLessEqual(res["events_used"], budget)
        expected_vis = len(s.visible_eids_at("t0", 3.0, 39.0))
        self.assertEqual(expected_vis, 8)
        self.assertEqual(s.snapshot_stats("t0", ["hotone", "hottwo"], 3.0, 39.0)[2]["hotone"], expected_vis)
        self.assertEqual(s.snapshot_stats("t0", ["hotone", "hottwo"], 5.0, 39.0)[2]["hotone"], 10)

    def test_b08_missing_manifest_referenced_files_raise_file_not_found(self) -> None:
        """B08: Missing rects_file or cold page referenced by manifest.json raises FileNotFoundError."""
        # Case 1: missing rects_file
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            with ChronoSnapshotStore(data_dir=d) as s:
                s.write("t", "u1", "alpha beta", valid_from=1, tx_time=1)
                s.checkpoint()
            rects_files = list(d.glob("rects_g*.zlib"))
            self.assertEqual(len(rects_files), 1)
            rects_files[0].unlink()
            with self.assertRaises(FileNotFoundError):
                ChronoSnapshotStore(data_dir=d)

        # Case 2: missing cold page file
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            with ChronoSnapshotStore(data_dir=d) as s:
                s.write("t", "u1", "alpha beta", valid_from=1, tx_time=1)
                s.checkpoint()
            page_files = list((d / "pages").glob("p_*.zlib"))
            self.assertEqual(len(page_files), 1)
            page_files[0].unlink()
            with self.assertRaises(FileNotFoundError):
                ChronoSnapshotStore(data_dir=d)

    def test_b09_rejected_invalid_inputs_do_not_advance_watermark(self) -> None:
        """B09: Bad embedding, NaN tx, non-finite vf, or empty interval must NOT advance watermark."""
        s = ChronoSnapshotStore()
        s.write("t", "e1", "initial ok", valid_from=10, tx_time=10)

        with self.assertRaises(ValueError):
            s.write("t", "e1", "bad emb", valid_from=20, tx_time=50, embedding=["not_a_float"])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            s.write("t", "e1", "nan tx", valid_from=20, tx_time=float("nan"))
        with self.assertRaises(ValueError):
            s.write("t", "e1", "inf vf", valid_from=float("inf"), tx_time=50)
        with self.assertRaises(ValueError):
            s.write("t", "e1", "empty valid", valid_from=30, valid_to=20, tx_time=50)

        # Watermark must still be 10, so tx=20 succeeds!
        ev2 = s.write("t", "e1", "accepted after rejects", valid_from=15, tx_time=20)
        self.assertEqual(ev2.eid, 2)
        self.assertEqual([e.eid for e, _ in s.recall("t", "accepted", as_of_valid=20, as_of_tx=25)], [2])

    def test_d02_erase_io_failure_fail_closed(self) -> None:
        """D02: Injected OSError during erase() enters fail-closed state; reopen recovers cleanly."""
        secret = "topsecret_d02_erasure_payload"
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            with ChronoSnapshotStore(data_dir=d, sync_wal=True, cold_page_size=2) as s:
                e1 = s.write("t", "u1", f"alpha {secret}", valid_from=1, tx_time=1)
                e2 = s.write("t", "u2", "alpha survivor_record", valid_from=1, tx_time=2)
                self.assertEqual(e1.eid, 1)
                self.assertEqual(e2.eid, 2)
                s.checkpoint()

                # Inject OSError during CoW cold-page rewrite inside erase()
                def fail_disk_write(pid: int, data: bytes, filename: str) -> None:
                    raise OSError("Simulated disk I/O failure during erase CoW rewrite")

                s._cold._write_page_disk = fail_disk_write  # type: ignore[method-assign]
                with self.assertRaises(OSError):
                    s.erase("t", e1.eid, mode="purge_all")

                # Store must now be fail-closed and refuse erase / recall / checkpoint with RuntimeError
                self.assertTrue(s._needs_recovery)
                with self.assertRaises(RuntimeError):
                    s.erase("t", e2.eid, mode="purge_all")
                with self.assertRaises(RuntimeError):
                    s.recall("t", "alpha", as_of_valid=5, as_of_tx=5)
                with self.assertRaises(RuntimeError):
                    s.checkpoint()

            # Reopening from WAL + manifest must cleanly recover {2} with zero secret bytes on disk
            with ChronoSnapshotStore(data_dir=d, sync_wal=True) as s2:
                self.assertEqual(s2.visible_eids_at("t", 5, 5), {2})
                got = [e.eid for e, _ in s2.recall("t", "alpha", as_of_valid=5, as_of_tx=5)]
                self.assertEqual(got, [2])
                self.assertFalse(s2.raw_bytes_contain(secret))
                self.assertFalse(s2.disk_bytes_contain(secret))

    def test_d03_interior_corrupted_wal_raises_while_torn_final_utf8_truncates(self) -> None:
        """D03: Interior corrupted WAL frame raises ValueError; torn final UTF-8 frame safely truncated."""
        # Part A: Torn final UTF-8 frame is safely truncated
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            with ChronoSnapshotStore(data_dir=d, sync_wal=True) as s:
                s.write("t", "u1", "alpha first", valid_from=1, tx_time=1)
                s.write("t", "u2", "beta second", valid_from=1, tx_time=2)

            wal = d / "wal.jsonl"
            with open(wal, "ab") as f:
                f.write('{"op":"put","raw_content":"截断'.encode("utf-8")[:-1])

            with ChronoSnapshotStore(data_dir=d, sync_wal=True) as s2:
                got = [e.eid for e, _ in s2.recall("t", "alpha beta", as_of_valid=5, as_of_tx=5)]
                self.assertEqual(sorted(got), [1, 2])
            # WAL must now end with clean newline and parse cleanly
            for line in wal.read_text(encoding="utf-8").splitlines():
                json.loads(line)

        # Part B: Interior corrupted WAL frame MUST raise ValueError
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            with ChronoSnapshotStore(data_dir=d, sync_wal=True) as s:
                s.write("t", "u1", "alpha first", valid_from=1, tx_time=1)
                s.write("t", "u2", "beta second", valid_from=1, tx_time=2)

            wal = d / "wal.jsonl"
            lines = wal.read_bytes().splitlines(keepends=True)
            self.assertEqual(len(lines), 2)
            corrupted_wal = lines[0] + b'{"op":"put", CORRUPTED_INTERIOR_FRAME\n' + lines[1]
            wal.write_bytes(corrupted_wal)

            with self.assertRaises(ValueError):
                ChronoSnapshotStore(data_dir=d)

    def test_e11_independent_event_replay_oracle_fuzz(self) -> None:
        """E11: Independent event-replay Oracle (zero engine rects/visible_eids_at) over 150 ops."""
        rng = random.Random(20261226)
        vocab = [f"tok{i}" for i in range(18)]
        tenants = ["t0", "t1"]
        entities = [f"ent{i}" for i in range(10)]

        store = ChronoSnapshotStore(block_size=8, posting_block_size=8, df_promote_threshold=4)
        oracle = IndependentEventReplayOracle()

        live_by_tenant: Dict[str, List[int]] = defaultdict(list)
        tx = 100.0
        checks = 0
        max_score_err = 0.0

        for step in range(150):
            tenant = rng.choice(tenants)
            entity = rng.choice(entities)
            tx += float(rng.choice([1, 2, 3]))
            vf = float(rng.choice(range(0, 80, 5)))
            vt = vf + float(rng.choice([10, 15, 25, 40])) if rng.random() < 0.4 else INF
            text = " ".join(rng.choices(vocab, k=rng.randint(1, 6)))

            ev = store.write(
                tenant,
                entity,
                text,
                valid_from=vf,
                valid_to=(None if vt == INF else vt),
                tx_time=tx,
            )
            oracle.record_write(ev.eid, tenant, entity, text, vf, vt, tx)
            live_by_tenant[tenant].append(ev.eid)

            # Periodically perform purge_all erasure
            if step % 6 == 5 and live_by_tenant[tenant]:
                victim = rng.choice(live_by_tenant[tenant])
                store.erase(tenant, victim, mode="purge_all")
                oracle.record_purge(victim)
                live_by_tenant[tenant].remove(victim)

            if (step + 1) % 10 == 0:
                for _ in range(4):
                    qt = rng.choice(tenants)
                    qv = float(rng.choice(range(0, 90, 5)))
                    qtx = float(rng.randint(98, int(tx) + 2))
                    q_words = rng.sample(vocab, k=rng.randint(1, 3))
                    query = " ".join(q_words)

                    # 1. visible_eids
                    vis_s = store.visible_eids_at(qt, qv, qtx)
                    vis_o = oracle.visible_eids(qt, qv, qtx)
                    self.assertEqual(vis_s, vis_o, f"visible_eids mismatch at step={step} ({qt},{qv},{qtx})")

                    # 2. (N, AvgDL, DF)
                    st_s = store.snapshot_stats(qt, q_words, qv, qtx)
                    st_o = oracle.snapshot_stats(qt, q_words, qv, qtx)
                    self.assertEqual(st_s[0], st_o[0])
                    self.assertAlmostEqual(st_s[1], st_o[1], places=12)
                    self.assertEqual(st_s[2], st_o[2])

                    # 3. Exact BM25 top-k scores
                    rec_s = [(e.eid, sc) for e, sc in store.recall(qt, query, top_k=5, as_of_valid=qv, as_of_tx=qtx)]
                    rec_o = oracle.recall(qt, query, top_k=5, v_q=qv, t_q=qtx)
                    self.assertEqual([x[0] for x in rec_s], [x[0] for x in rec_o])
                    for (_, sc_s), (_, sc_o) in zip(rec_s, rec_o):
                        err = abs(sc_s - sc_o)
                        max_score_err = max(max_score_err, err)
                        self.assertLess(err, 1e-12)
                    checks += 1

        self.assertGreaterEqual(checks, 60)
        self.assertLess(max_score_err, 1e-12)

    def test_r8_p0_wal_partial_short_flush_fsync_and_fail_closed_apis(self) -> None:
        """R8 P0-1 & P0-2: WAL partial/short/flush/fsync errors and CoW erase errors fail closed on ALL public APIs."""
        from unittest.mock import patch

        def assert_all_public_apis_fail_closed(store: ChronoSnapshotStore) -> None:
            self.assertTrue(store._needs_recovery)
            for fn, args in [
                ("recall", ("t", "safe")),
                ("snapshot_stats", ("t", ["safe"], 10.0, 10.0)),
                ("is_eid_visible", (1, 10.0, 10.0)),
                ("visible_eids_at", ("t", 10.0, 10.0)),
                ("recall_oracle", ("t", "safe")),
                ("write", ("t", "new_ent", "text")),
                ("erase", ("t", 1)),
                ("checkpoint", ()),
                ("rebalance_adaptive_index", ("t", 100)),
            ]:
                with self.assertRaises(RuntimeError, msg=f"{fn} did not fail closed"):
                    getattr(store, fn)(*args)

        # Case 1: CoW page failure on erase (both modes) blocks ALL public APIs including visibility/oracle
        for mode in ("purge_all", "retain_agg"):
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                secret = "r8erasemarker"
                with ChronoSnapshotStore(data_dir=d, sync_wal=True) as s:
                    s.write("t", "a", secret, valid_from=1.0, tx_time=1.0)
                    s.write("t", "b", "safe", valid_from=1.0, tx_time=2.0)
                    s.checkpoint()
                    with patch.object(s._cold, "_write_page_disk", side_effect=OSError("injected")):
                        with self.assertRaises(OSError):
                            s.erase("t", 1, mode=mode)
                    assert_all_public_apis_fail_closed(s)
                # Two consecutive reopens must agree and contain zero plaintext
                for _ in range(2):
                    with ChronoSnapshotStore(data_dir=d, sync_wal=True) as s2:
                        self.assertEqual(s2.visible_eids_at("t", 10.0, 10.0), {2})
                        self.assertFalse(s2.disk_bytes_contain(secret))

        # Case 2: Partial WAL write, short write, flush error, fsync error on BOTH put and erase
        for op_kind in ("put", "erase"):
            for fault_kind in ("partial", "short", "flush", "fsync"):
                with tempfile.TemporaryDirectory() as td:
                    d = Path(td)
                    with ChronoSnapshotStore(data_dir=d, sync_wal=True) as s:
                        s.write("t", "a", "first", valid_from=1.0, tx_time=1.0)
                        s.checkpoint()
                        orig_write = s._wal_file.write
                        if fault_kind == "partial":
                            def partial_w(data: str) -> int:
                                orig_write(data[:12])
                                s._wal_file.flush()
                                raise OSError("injected partial WAL")
                            ctx = patch.object(s._wal_file, "write", side_effect=partial_w)
                        elif fault_kind == "short":
                            ctx = patch.object(s._wal_file, "write", side_effect=lambda data: orig_write(data[:8]))
                        elif fault_kind == "flush":
                            ctx = patch.object(s._wal_file, "flush", side_effect=OSError("injected flush"))
                        else:
                            ctx = patch("os.fsync", side_effect=OSError("injected fsync"))

                        with ctx:
                            with self.assertRaises(OSError):
                                if op_kind == "put":
                                    s.write("t", "x", "failing_put", valid_from=1.0, tx_time=2.0)
                                else:
                                    s.erase("t", 1, mode="purge_all")
                        assert_all_public_apis_fail_closed(s)

                    # Reopen recovers valid prefix; subsequent committed write MUST survive another reopen
                    with ChronoSnapshotStore(data_dir=d, sync_wal=True) as s2:
                        if fault_kind in ("partial", "short"):
                            self.assertEqual(s2.visible_eids_at("t", 10.0, 10.0), {1})
                        new_ev = s2.write("t", "b", "survivor_write", valid_from=1.0, tx_time=5.0)
                        self.assertIn(new_ev.eid, s2.visible_eids_at("t", 10.0, 10.0))

                    with ChronoSnapshotStore(data_dir=d, sync_wal=True) as s3:
                        self.assertIn(new_ev.eid, s3.visible_eids_at("t", 10.0, 10.0))

    def test_r10_reverse_order_erasure_purge_all_vs_retain_agg(self) -> None:
        """R10 Theorem 2 scope: multi-block purge_all (reverse & random) has 0 primary block rebuilds; retain_agg preserves exact stats with OOO retained rebuilds."""
        # Part A: Multi-block purge_all verification (n=1024, block_size=256 -> 4 finalized primary blocks)
        # Tested under BOTH reverse-order and random-order deletion (1,023 deletions each),
        # checking 3 snapshot coordinates per deletion against independent arithmetic.
        n_multi = 1024
        bs = 256
        coords = [(1.0, 300.0), (2.0, 700.0), (3.0, float(n_multi))]
        orders = [
            ("reverse", list(range(n_multi, 1, -1))),
            ("random", random.Random(20261228).sample(range(1, n_multi + 1), n_multi - 1)),
        ]
        for order_name, del_order in orders:
            s = ChronoSnapshotStore(block_size=bs, df_promote_threshold=1, adaptive_budget_events=None)
            rec_vf: Dict[int, float] = {}
            rec_tx: Dict[int, float] = {}
            rec_dl: Dict[int, int] = {}
            for i in range(1, n_multi + 1):
                vf = float(((i - 1) % 3) + 1)
                tx = float(i)
                pad_cnt = i % 4
                text = "alpha" if pad_cnt == 0 else "alpha " + " ".join(["pad"] * pad_cnt)
                ev = s.write("t", str(i), text, tx_time=tx, valid_from=vf)
                self.assertEqual(ev.eid, i)
                rec_vf[i] = vf
                rec_tx[i] = tx
                rec_dl[i] = 1 + pad_cnt

            # Verify 4 finalized primary blocks exist in N, DL, and promoted DF("alpha")
            self.assertIn("alpha", s._stat_DF["t"])
            tracked = {
                "N": s._stat_N["t"],
                "DL": s._stat_DL["t"],
                "DF_alpha": s._stat_DF["t"]["alpha"],
            }
            initial_node_ids: Dict[str, List[int]] = {}
            for name, idx in tracked.items():
                self.assertEqual(idx._built_up_to, n_multi, f"{order_name}/{name} built_up_to")
                self.assertEqual(len(idx._bit_nodes), 5, f"{order_name}/{name} expected 4 finalized primary blocks")
                self.assertFalse(idx._dirty_sort)
                initial_node_ids[name] = [id(node) for node in idx._bit_nodes]

            # Independent running (N, TotalDL) counters for each of the 3 snapshot coordinates
            exp_n = [0, 0, 0]
            exp_dl = [0, 0, 0]
            for i in range(1, n_multi + 1):
                for ci, (vq, tq) in enumerate(coords):
                    if rec_vf[i] <= vq and rec_tx[i] <= tq:
                        exp_n[ci] += 1
                        exp_dl[ci] += rec_dl[i]

            for step_idx, victim in enumerate(del_order):
                s.erase("t", victim, mode="purge_all")
                for ci, (vq, tq) in enumerate(coords):
                    if rec_vf[victim] <= vq and rec_tx[victim] <= tq:
                        exp_n[ci] -= 1
                        exp_dl[ci] -= rec_dl[victim]
                    got_n, got_avgdl, got_df = s.snapshot_stats("t", ["alpha"], vq, tq)
                    expected_n = exp_n[ci]
                    expected_avgdl = (exp_dl[ci] / expected_n) if expected_n > 0 else 1.0
                    expected_df = {"alpha": expected_n} if expected_n > 0 else {}
                    self.assertEqual(
                        got_n, expected_n, f"{order_name} step={step_idx} coord={coords[ci]} N mismatch"
                    )
                    self.assertAlmostEqual(
                        got_avgdl,
                        expected_avgdl,
                        places=12,
                        msg=f"{order_name} step={step_idx} coord={coords[ci]} AvgDL mismatch",
                    )
                    self.assertEqual(
                        got_df, expected_df, f"{order_name} step={step_idx} coord={coords[ci]} DF mismatch"
                    )

                # Finalized primary block object identities MUST NEVER change (0 primary block rebuilds)
                for name, idx in tracked.items():
                    self.assertEqual(
                        [id(node) for node in idx._bit_nodes],
                        initial_node_ids[name],
                        f"{order_name} step={step_idx} primary BIT node rebuilt in {name}",
                    )
                    self.assertFalse(idx._dirty_sort)
                    self.assertEqual(idx._built_up_to, n_multi)
                    if idx._neg is not None:
                        self.assertFalse(idx._neg._dirty_sort)

        # Part B: purge_all vs retain_agg retained-DF rebuild behavior
        for mode in ("purge_all", "retain_agg"):
            s = ChronoSnapshotStore(adaptive_budget_events=0)
            n = 200
            for i in range(1, n + 1):
                s.write("t", str(i), "alpha", tx_time=float(i), valid_from=1.0)
            s.snapshot_stats("t", ["alpha"], 1.0, float(n))

            dirty_to_clean = 0
            for i in range(n, 1, -1):
                s.erase("t", i, mode=mode)
                r_idx = next(iter(s._retained_df_idx["t"].values()), None)
                was_dirty = r_idx is not None and r_idx._dirty_sort
                nn, _, df = s.snapshot_stats("t", ["alpha"], 1.0, float(n))
                expected = n if mode == "retain_agg" else (i - 1)
                self.assertEqual(nn, expected)
                self.assertEqual(df["alpha"], expected)
                if was_dirty:
                    dirty_to_clean += 1
                    self.assertFalse(r_idx._dirty_sort)

            if mode == "purge_all":
                self.assertEqual(dirty_to_clean, 0)
            else:
                self.assertGreater(dirty_to_clean, 0)


if __name__ == "__main__":
    unittest.main()
