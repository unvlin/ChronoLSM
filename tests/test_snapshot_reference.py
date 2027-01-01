"""Completely independent exhaustive bitemporal reference evaluator for ChronoSnapshotStore.

Design invariants:
  - ExhaustiveBitemporalReference stores ONLY raw write/erase commands
    `(op, eid, tenant, entity, text, vf, vt, tx, mode)`.
  - Zero shared engine internals: never imports or calls `visible_eids_at`,
    `VersionRect`, `_DominanceStatIndex`, `tokenize`, `BM25_K1`, `BM25_B`, or
    any engine ranking helper.
  - Implements its own minimal regex tokenizer `re.findall(r"[a-z0-9]+", text.lower())`
    and `math.fsum` BM25 scoring directly from the mathematical definition.

Tests:
  1. Full Grid (3 entities x 12 valid x 12 tx = 144 exact boundary points) with retroactive splits and exact-score ties.
  2. Exhaustive 12x12 = 144-point Grid with `purge_all` and `retain_agg`, hole preservation, and checkpoint + reopen.
  3. Randomized Multi-Tenant Stress (80 ops, 300 exhaustive checks) across overwrites,
     finite intervals, `purge_all`, and `retain_agg`.
"""
from __future__ import annotations

import math
import random
import re
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chrono_lsm.snapshot_engine import ChronoSnapshotStore

REF_INF = float("inf")
REF_BM25_K1 = 1.5
REF_BM25_B = 0.75
_REF_TOKEN_RE = re.compile(r"[a-z0-9]+")


def ref_tokenize(text: str) -> List[str]:
    """Minimal standalone ASCII tokenizer (independent of engine.tokenize)."""
    if not text:
        return []
    return _REF_TOKEN_RE.findall(text.lower())


class ExhaustiveBitemporalReference:
    """Zero-engine-dependency brute-force reference evaluator over raw command logs.

    Each command is a 9-tuple:
        (op, eid, tenant, entity, text, vf, vt, tx, mode)
    """

    def __init__(self, k1: float = REF_BM25_K1, b: float = REF_BM25_B) -> None:
        self.k1 = k1
        self.b = b
        self._commands: List[
            Tuple[
                str,
                int,
                str,
                Optional[str],
                Optional[str],
                Optional[float],
                Optional[float],
                Optional[float],
                Optional[str],
            ]
        ] = []

    def record_write(
        self,
        eid: int,
        tenant: str,
        entity: str,
        text: str,
        vf: float,
        vt: Optional[float],
        tx: float,
    ) -> None:
        vt_val = REF_INF if vt is None else float(vt)
        self._commands.append(("write", eid, tenant, entity, text, float(vf), vt_val, float(tx), None))

    def record_erase(self, eid: int, tenant: str, mode: str) -> None:
        if mode not in ("purge_all", "retain_agg"):
            raise ValueError(f"Unsupported mode: {mode}")
        self._commands.append(("erase", eid, tenant, None, None, None, None, None, mode))

    def _evaluate_sets(
        self, tenant: str, v_q: float, t_q: float
    ) -> Tuple[Dict[int, Tuple[int, Dict[str, int]]], List[Tuple[int, Dict[str, int]]]]:
        """Replay raw commands to compute live visible set D and retained historical bag H.

        Returns:
            live_docs: {eid: (dl, term_counts)} for all eid in D
            hist_docs: [(dl, term_counts), ...] for all historical contributions in H
        """
        write_meta: Dict[int, Tuple[str, str, int, Dict[str, int]]] = {}
        active_by_entity: Dict[str, Optional[int]] = {}
        hist_docs: List[Tuple[int, Dict[str, int]]] = []

        for op, eid, cmd_tenant, entity, text, vf, vt, tx, mode in self._commands:
            if cmd_tenant != tenant:
                continue
            if op == "write":
                assert entity is not None and text is not None
                assert vf is not None and vt is not None and tx is not None
                counts = dict(Counter(ref_tokenize(text)))
                dl = sum(counts.values())
                write_meta[eid] = (entity, text, dl, counts)
                if tx <= t_q and vf <= v_q < vt:
                    active_by_entity[entity] = eid
            elif op == "erase":
                meta = write_meta.get(eid)
                if meta is None:
                    continue
                ent_key, _, dl, counts = meta
                if active_by_entity.get(ent_key) == eid:
                    # Leave a hole at covered points (never resurrects an earlier version)
                    active_by_entity[ent_key] = None
                    if mode == "retain_agg":
                        hist_docs.append((dl, counts))

        live_docs: Dict[int, Tuple[int, Dict[str, int]]] = {}
        for eid in active_by_entity.values():
            if eid is not None:
                _, _, dl, counts = write_meta[eid]
                live_docs[eid] = (dl, counts)
        return live_docs, hist_docs

    def snapshot_stats(
        self, tenant: str, terms: List[str], v_q: float, t_q: float
    ) -> Tuple[int, float, Dict[str, int]]:
        """Compute exact (N_s, AvgDL_s, DF_s) over D disjoint-union H."""
        live_docs, hist_docs = self._evaluate_sets(tenant, v_q, t_q)
        all_docs = list(live_docs.values()) + hist_docs
        n_s = len(all_docs)
        if n_s == 0:
            return 0, 1.0, {}
        total_dl = sum(dl for dl, _ in all_docs)
        avgdl = (total_dl / n_s) or 1.0
        df_map: Dict[str, int] = {}
        for w in terms:
            df = sum(1 for _, counts in all_docs if counts.get(w, 0) > 0)
            if df > 0:
                df_map[w] = df
        return n_s, avgdl, df_map

    def recall(
        self, tenant: str, query: str, top_k: int, v_q: float, t_q: float
    ) -> List[Tuple[int, float]]:
        """Compute exact BM25 top-k over C(q) subseteq D using stats over D disjoint-union H."""
        q_terms = sorted(set(ref_tokenize(query)))
        if not q_terms or top_k <= 0:
            return []
        live_docs, hist_docs = self._evaluate_sets(tenant, v_q, t_q)
        all_docs = list(live_docs.values()) + hist_docs
        n_s = len(all_docs)
        if n_s == 0 or not live_docs:
            return []

        total_dl = sum(dl for dl, _ in all_docs)
        avgdl = (total_dl / n_s) or 1.0
        df_map = {w: sum(1 for _, counts in all_docs if counts.get(w, 0) > 0) for w in q_terms}

        k1p1 = self.k1 + 1.0
        k1_1mb = self.k1 * (1.0 - self.b)
        k1_b_inv = (self.k1 * self.b) / avgdl

        scored: List[Tuple[int, float]] = []
        for eid, (dl, counts) in live_docs.items():
            terms_contrib: List[float] = []
            for w in q_terms:
                tf = counts.get(w, 0)
                df = df_map[w]
                if tf > 0 and df > 0:
                    idf = math.log((n_s - df + 0.5) / (df + 0.5) + 1.0)
                    num = idf * k1p1 * tf
                    den = tf + k1_1mb + k1_b_inv * (dl or 1)
                    terms_contrib.append(num / den)
            if terms_contrib:
                scored.append((eid, math.fsum(terms_contrib)))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]


class TestSnapshotReference(unittest.TestCase):
    def _assert_point_parity(
        self,
        store: ChronoSnapshotStore,
        ref: ExhaustiveBitemporalReference,
        tenant: str,
        v_q: float,
        t_q: float,
        queries: List[str],
        stat_terms: List[str],
        top_k: int = 10,
        ctx: str = "",
    ) -> float:
        """Compare snapshot_stats and recall at (tenant, v_q, t_q); return max score abs error."""
        st_got = store.snapshot_stats(tenant, stat_terms, v_q, t_q)
        st_ref = ref.snapshot_stats(tenant, stat_terms, v_q, t_q)
        self.assertEqual(st_got[0], st_ref[0], f"N mismatch {ctx} at ({tenant}, v={v_q}, t={t_q})")
        self.assertAlmostEqual(
            st_got[1],
            st_ref[1],
            places=12,
            msg=f"AvgDL mismatch {ctx} at ({tenant}, v={v_q}, t={t_q})",
        )
        self.assertEqual(st_got[2], st_ref[2], f"DF mismatch {ctx} at ({tenant}, v={v_q}, t={t_q})")

        max_err = 0.0
        for q in queries:
            got = [(e.eid, sc) for e, sc in store.recall(tenant, q, top_k=top_k, as_of_valid=v_q, as_of_tx=t_q)]
            exp = ref.recall(tenant, q, top_k=top_k, v_q=v_q, t_q=t_q)
            self.assertEqual(
                [x[0] for x in got],
                [x[0] for x in exp],
                f"Top-K IDs mismatch {ctx} q={q!r} at ({tenant}, v={v_q}, t={t_q}): got={got} exp={exp}",
            )
            for (_, sg), (_, se) in zip(got, exp):
                err = abs(sg - se)
                if err > max_err:
                    max_err = err
                self.assertLess(err, 1e-12, f"Score error {err} {ctx} q={q!r} at ({tenant}, v={v_q}, t={t_q})")
        return max_err

    def test_1_full_grid_3entities_5valid_5tx_retroactive_splits_and_ties(self) -> None:
        """Test 1: Exhaustive 3 entities x 12 valid x 12 tx (144 exact boundary points) with retroactive splits & exact-score ties."""
        store = ChronoSnapshotStore(block_size=4, posting_block_size=4, df_promote_threshold=2)
        ref = ExhaustiveBitemporalReference()

        # 3 entities (e1, e2, e3), crafted to produce:
        # - 3-hop out-of-order valid_from retroactive splits on e1 (10 -> 30 -> 20)
        # - middle finite-interval split on e2 ([10, 50) split by [20, 30))
        # - exact BM25 score ties between e1, e2, and e3 (identical dl and term counts)
        writes = [
            # tx = 10
            ("e1", "alpha beta pad", 10.0, None, 10.0),
            ("e2", "alpha beta pad", 10.0, 50.0, 10.0),
            ("e3", "alpha beta pad", 10.0, None, 10.0),
            # tx = 20: e1 jumps forward to valid_from=30; e2 splits middle [20, 30)
            ("e1", "gamma alpha pad", 30.0, None, 20.0),
            ("e2", "delta gamma pad", 20.0, 30.0, 20.0),
            # tx = 30: e1 retroactively corrects [20, INF); e3 ties e1 on "gamma alpha pad"
            ("e1", "gamma alpha pad", 20.0, None, 30.0),
            ("e3", "gamma alpha pad", 20.0, 40.0, 30.0),
            # tx = 40: finite override on e1 [20, 30) and e3 [30, 50) creating ties on "delta beta pad"
            ("e1", "delta beta pad", 20.0, 30.0, 40.0),
            ("e3", "delta beta pad", 30.0, 50.0, 40.0),
        ]
        for entity, text, vf, vt, tx in writes:
            ev = store.write("t0", entity, text, valid_from=vf, valid_to=vt, tx_time=tx)
            ref.record_write(ev.eid, "t0", entity, text, vf, vt, tx)

        valid_grid = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0]
        tx_grid = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0]
        queries = ["alpha", "beta", "gamma", "delta", "alpha beta", "gamma delta", "alpha gamma delta"]
        stat_terms = ["alpha", "beta", "gamma", "delta", "pad", "absent"]

        tie_observed = False
        max_err = 0.0
        for v_q in valid_grid:
            for t_q in tx_grid:
                err = self._assert_point_parity(
                    store, ref, "t0", v_q, t_q, queries, stat_terms, top_k=5, ctx="grid1"
                )
                max_err = max(max_err, err)
                # Confirm exact-score ties actually occurred and broke deterministically by ascending eid
                res = ref.recall("t0", "alpha beta", top_k=5, v_q=v_q, t_q=t_q)
                if len(res) >= 2 and abs(res[0][1] - res[1][1]) == 0.0:
                    tie_observed = True
                    self.assertLess(res[0][0], res[1][0])

        self.assertTrue(tie_observed, "Expected at least one exact-score tie in Test 1 grid")
        self.assertLess(max_err, 1e-12)

    def test_2_exhaustive_grid_purge_all_retain_agg_holes_and_reopen(self) -> None:
        """Test 2: Exhaustive grid with purge_all, retain_agg, hole preservation, and checkpoint + reopen."""
        valid_grid = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0]
        tx_grid = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0]
        queries = ["alpha", "beta", "gamma", "secretp", "secretr", "alpha beta", "alpha gamma"]
        stat_terms = ["alpha", "beta", "gamma", "secretp", "secretr", "pad"]

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            ref = ExhaustiveBitemporalReference()

            with ChronoSnapshotStore(data_dir=d, block_size=4, df_promote_threshold=2, sync_wal=True) as store:
                # Write overlapping versions so erasures test hole preservation (no resurrection!)
                e1 = store.write("t0", "e1", "alpha beta pad", valid_from=10.0, valid_to=50.0, tx_time=10.0)
                ref.record_write(e1.eid, "t0", "e1", "alpha beta pad", 10.0, 50.0, 10.0)

                e2 = store.write("t0", "e1", "alpha secretp pad", valid_from=20.0, valid_to=35.0, tx_time=20.0)
                ref.record_write(e2.eid, "t0", "e1", "alpha secretp pad", 20.0, 35.0, 20.0)

                e3 = store.write("t0", "e2", "beta gamma pad", valid_from=10.0, valid_to=None, tx_time=10.0)
                ref.record_write(e3.eid, "t0", "e2", "beta gamma pad", 10.0, None, 10.0)

                e4 = store.write("t0", "e2", "alpha secretr pad pad", valid_from=20.0, valid_to=40.0, tx_time=25.0)
                ref.record_write(e4.eid, "t0", "e2", "alpha secretr pad pad", 20.0, 40.0, 25.0)

                e5 = store.write("t0", "e3", "alpha gamma pad", valid_from=10.0, valid_to=None, tx_time=15.0)
                ref.record_write(e5.eid, "t0", "e3", "alpha gamma pad", 10.0, None, 15.0)

                e6 = store.write("t0", "e3", "beta gamma pad", valid_from=30.0, valid_to=None, tx_time=35.0)
                ref.record_write(e6.eid, "t0", "e3", "beta gamma pad", 30.0, None, 35.0)

                # Erase e2 with purge_all (must leave a hole on e1 at [20, 35) x [20, INF), NOT resurrect e1!)
                store.erase("t0", e2.eid, mode="purge_all")
                ref.record_erase(e2.eid, "t0", "purge_all")

                # Erase e4 with retain_agg (must leave a hole on e2 in D, while preserving N/AvgDL/DF in H!)
                store.erase("t0", e4.eid, mode="retain_agg")
                ref.record_erase(e4.eid, "t0", "retain_agg")

                # Verify hole preservation explicitly at (v=25, t=30):
                # Neither e1 nor e2 should be visible for e1; neither e3 nor e4 should be visible for e2; only e5 is live!
                live_at_hole = [e.eid for e, _ in store.recall("t0", "alpha beta gamma", top_k=10, as_of_valid=25.0, as_of_tx=30.0)]
                self.assertEqual(live_at_hole, [e5.eid])
                # At (v=25, t=30), N_s = 2 (e5 in D + e4 in H), DF("alpha") = 2 (e5 + e4), DF("secretr") = 1 (e4 in H)
                n_h, _, df_h = store.snapshot_stats("t0", ["alpha", "secretr", "secretp"], 25.0, 30.0)
                self.assertEqual(n_h, 2)
                self.assertEqual(df_h.get("alpha"), 2)
                self.assertEqual(df_h.get("secretr"), 1)
                self.assertNotIn("secretp", df_h)

                # Exhaustive grid check BEFORE checkpoint
                for v_q in valid_grid:
                    for t_q in tx_grid:
                        self._assert_point_parity(
                            store, ref, "t0", v_q, t_q, queries, stat_terms, top_k=10, ctx="before_ckpt"
                        )

                store.checkpoint()

            # Exhaustive grid check AFTER reopen (both unpromoted threshold=100 and eager threshold=0)
            for thresh in (100, 0):
                with ChronoSnapshotStore(data_dir=d, block_size=4, df_promote_threshold=thresh) as store2:
                    self.assertFalse(store2.disk_bytes_contain("secretp"))
                    self.assertFalse(store2.disk_bytes_contain("secretr"))
                    for v_q in valid_grid:
                        for t_q in tx_grid:
                            self._assert_point_parity(
                                store2,
                                ref,
                                "t0",
                                v_q,
                                t_q,
                                queries,
                                stat_terms,
                                top_k=10,
                                ctx=f"after_reopen_thresh={thresh}",
                            )

    def test_3_randomized_multi_tenant_stress_80ops_300checks(self) -> None:
        """Test 3: 80 randomized multi-tenant ops + 300 exhaustive parity checks (N, AvgDL, DF, Top-K, <1e-12)."""
        rng = random.Random(20261228)
        tenants = ["t0", "t1", "t2"]
        entities = [f"ent{i}" for i in range(6)]
        vocab = [f"w{i}" for i in range(12)]

        store = ChronoSnapshotStore(block_size=8, posting_block_size=8, df_promote_threshold=4)
        ref = ExhaustiveBitemporalReference()

        live_by_tenant: Dict[str, List[int]] = defaultdict(list)
        tx = 10.0
        total_checks = 0
        max_score_err = 0.0

        # 80 operations: ~64 writes + ~16 erasures (mix of purge_all and retain_agg)
        for op_idx in range(80):
            tenant = rng.choice(tenants)
            do_erase = (op_idx % 5 == 4) and bool(live_by_tenant[tenant])
            if do_erase:
                victim = rng.choice(live_by_tenant[tenant])
                mode = "purge_all" if rng.random() < 0.5 else "retain_agg"
                store.erase(tenant, victim, mode=mode)
                ref.record_erase(victim, tenant, mode)
                live_by_tenant[tenant].remove(victim)
            else:
                entity = rng.choice(entities)
                tx += float(rng.choice([1, 2, 3]))
                vf = float(rng.choice(range(0, 60, 5)))
                vt = vf + float(rng.choice([10, 15, 25])) if rng.random() < 0.45 else None
                text = " ".join(rng.choices(vocab, k=rng.randint(1, 6)))
                ev = store.write(tenant, entity, text, valid_from=vf, valid_to=vt, tx_time=tx)
                ref.record_write(ev.eid, tenant, entity, text, vf, vt, tx)
                live_by_tenant[tenant].append(ev.eid)

            # 15 checks every 4 ops => 20 * 15 = 300 exhaustive checks
            if (op_idx + 1) % 4 == 0:
                for _ in range(15):
                    qt = rng.choice(tenants)
                    qv = float(rng.choice(range(0, 70, 5)))
                    qtx = float(rng.randint(8, int(tx) + 2))
                    q_terms = rng.sample(vocab, k=rng.randint(1, 3))
                    query = " ".join(q_terms)
                    err = self._assert_point_parity(
                        store,
                        ref,
                        qt,
                        qv,
                        qtx,
                        [query],
                        q_terms,
                        top_k=5,
                        ctx=f"stress_op={op_idx}",
                    )
                    max_score_err = max(max_score_err, err)
                    total_checks += 1

        self.assertEqual(total_checks, 300)
        self.assertLess(max_score_err, 1e-12)


if __name__ == "__main__":
    unittest.main()
