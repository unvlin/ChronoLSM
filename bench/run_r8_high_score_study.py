"""R8 High-Score Structural & Crossover Experiments for ChronoLSM v2.

Produces:
  1. bench/r8_high_score_results.json   (full metrics + metadata.snapshot_engine_sha256)
  2. paper/generated_r8_tables.tex      (PVLDB booktabs LaTeX tables, zero hardcoded numbers)
  3. paper/generated_r8_numbers.tex     (LaTeX \\newcommand macros for all R8 metrics)

Supports `--regen-only` to deterministically regenerate the `.tex` files from
`bench/r8_high_score_results.json` without re-running experiments.

Experiments:
  - Exp 1: Term-Weighted Fragmentation Law (F_w) & Linear Bound (R(n) <= 3n)
  - Exp 2: Compact 2-Corner Split Delta Ablation
  - Exp 3: 2x2 Reversal Attribution & True Crossover Sweep (Matched Tx-Early-Termination)
  - Exp 4: Semi-Synthetic Bitemporal Corrections over Real LoCoMo-10 Text
  - Exp 5: Actual Cumulative Break-Even Replay (0 -> 8,000 queries) & Mixed Serial Cost Table
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chrono_lsm.engine import BM25_B, BM25_K1, tokenize
from chrono_lsm.snapshot_engine import ChronoSnapshotStore, INF, _DominanceStatIndex
from bench.run_v2_paper_suite import (
    TemporalInvertedIndexBaseline,
    build_zipf_vocab,
    collect_env_metadata,
    percentile,
    sample_zipf_doc,
)
from bench.run_crossover_and_policy_study import _rebalance_frequency_policy


# ---------------------------------------------------------------------------
# Strengthened Baseline: TemporalInv + Indexed N/DL + Tx-Early-Termination
# ---------------------------------------------------------------------------


class TemporalInvertedEarlyStopBaseline:
    """TemporalInv + Indexed N/DL with matched tx-early-termination (`if ref_r[5] > as_of_tx: break`)."""

    def __init__(self, base: TemporalInvertedIndexBaseline, stat_store: ChronoSnapshotStore) -> None:
        self._base = base
        self._stat_store = stat_store

    def verify_tx_sorted(self, tenant: str) -> bool:
        t_post = self._base._postings.get(tenant, {})
        for term, plist in t_post.items():
            prev_tx = -INF
            for p in plist:
                tx_from = p[7][5]
                if tx_from < prev_tx:
                    raise AssertionError(
                        f"Posting list for term={term!r} not tx-sorted: {tx_from} < {prev_tx}"
                    )
                prev_tx = tx_from
        return True

    def recall(
        self,
        tenant: str,
        query: str,
        top_k: int = 10,
        as_of_valid: float = 0.0,
        as_of_tx: float = 0.0,
    ) -> List[Tuple[int, float]]:
        q_terms = sorted({t for t in tokenize(query) if t})
        if not q_terms or top_k <= 0:
            return []
        n_s = self._stat_store._stat_N[tenant].query(as_of_valid, as_of_tx)
        if n_s <= 0:
            return []
        dl_s = self._stat_store._stat_DL[tenant].query(as_of_valid, as_of_tx)
        avgdl = (dl_s / n_s) or 1.0
        k1 = self._base.k1
        b = self._base.b
        k1p1 = k1 + 1.0
        k1_1mb = k1 * (1.0 - b)
        k1_b_inv = (k1 * b) / avgdl

        t_post = self._base._postings.get(tenant, {})
        contribs: Dict[int, List[float]] = defaultdict(list)
        for term in q_terms:
            plist = t_post.get(term)
            if not plist:
                continue
            matches = []
            for p in plist:
                ref_r = p[7]
                if ref_r[5] > as_of_tx:
                    break
                if as_of_tx < ref_r[6] and ref_r[3] <= as_of_valid < ref_r[4]:
                    matches.append((p[0], p[1], p[2]))
            df = len(matches)
            if df == 0:
                continue
            idf_k1p1 = math.log((n_s - df + 0.5) / (df + 0.5) + 1.0) * k1p1
            for eid, tf, dl in matches:
                contribs[eid].append((idf_k1p1 * tf) / (tf + k1_1mb + k1_b_inv * (dl or 1)))
        if not contribs:
            return []
        scored = [(eid, math.fsum(vals)) for eid, vals in contribs.items()]
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        return scored[:top_k]


def _check_exact_agreement(
    r_tinv: List[Tuple[int, float]],
    r_es: List[Tuple[object, float]],
) -> Tuple[bool, float]:
    ids_t = [eid for eid, _ in r_tinv]
    ids_e = [ev.eid for ev, _ in r_es]
    id_ok = ids_t == ids_e
    max_diff = 0.0
    if id_ok:
        for (_, st), (_, se) in zip(r_tinv, r_es):
            d = abs(st - se)
            if d > max_diff:
                max_diff = d
    return id_ok, max_diff


def _count_work_matched(
    tinv: TemporalInvertedIndexBaseline,
    es: ChronoSnapshotStore,
    tenant: str,
    query: str,
    vq: float,
    tq: float,
) -> Tuple[int, int, int, int, int]:
    """Post-timing exact work counters: (visible_N, P_r_early, P_e, R_checked, M)."""
    q_terms = sorted({t for t in tokenize(query) if t})
    vis_n = es._stat_N[tenant].query(vq, tq)
    t_post_inv = tinv._postings.get(tenant, {})
    t_post_es = es._postings.get(tenant, {})

    pr_early = 0
    pe = 0
    r_chk = 0
    matches = 0

    for term in q_terms:
        plist = t_post_inv.get(term)
        if plist:
            for p in plist:
                pr_early += 1
                if p[7][5] > tq:
                    break

        pl = t_post_es.get(term)
        if pl is None or pl.live_count == 0:
            continue
        n = len(pl.eids)
        bs = pl.block_size
        eids = pl.eids
        rrefs = pl.rects_refs
        txs = pl.txs
        vfs = pl.vfs
        min_txs = pl._block_min_tx
        min_vfs = pl._block_min_vf
        sorted_tx = pl._sorted_by_tx

        done = False
        for b in range(len(min_txs)):
            if min_txs[b] > tq:
                if sorted_tx:
                    break
                continue
            if min_vfs[b] > vq:
                continue
            s = b * bs
            e = min(s + bs, n)
            for i in range(s, e):
                pe += 1
                eid = eids[i]
                if eid == 0:
                    continue
                if txs[i] > tq:
                    if sorted_tx:
                        done = True
                        break
                    continue
                if vfs[i] > vq:
                    continue
                for r in rrefs[i]:
                    r_chk += 1
                    if r.tx_from <= tq < r.tx_to and r.valid_from <= vq < r.valid_to:
                        matches += 1
                        break
            if done:
                break
    return vis_n, pr_early, pe, r_chk, matches


# ---------------------------------------------------------------------------
# Exp 1: Term-Weighted Fragmentation Law (F_w) & Linear Bound (R(n) <= 3n)
# ---------------------------------------------------------------------------


def run_exp1_fragmentation_law(words: List[str], cdf: List[float]) -> dict:
    """20K docs, 1,000 entities, fixed geometry (p_fin=0.5), 3 doc-length correlation groups."""
    n_docs = 20000
    n_entities = 1000
    vf_mod = 2000
    p_fin = 0.5
    n_queries = 150

    # 1. Fixed geometry stream
    geom = random.Random(81001)
    seen_ent: Set[str] = set()
    geom_ops: List[Tuple[str, float, float, float]] = []
    for i in range(n_docs):
        ek = f"ent_{i % n_entities}"
        tx = float(1000 + i)
        if ek not in seen_ent:
            seen_ent.add(ek)
            vf, vt = 1.0, INF
        else:
            vf = float(1 + geom.randint(0, vf_mod))
            width = geom.randint(20, 200)
            vt = vf + float(width) if geom.random() < p_fin else INF
        geom_ops.append((ek, vf, vt, tx))

    # 2. Simulate exact geometry to obtain per-write final rectangle count r_i
    #    AND verify Delta R <= 3 and R(n) <= 3n on EVERY write!
    sim_entity_rects: Dict[str, List[list]] = defaultdict(list)
    eid_rect_counts: List[int] = [0] * n_docs
    total_rects = 0
    max_delta_r = 0
    bound_violations = 0
    for i, (ek, vf, vt, tx) in enumerate(geom_ops):
        rects = sim_entity_rects[ek]
        before = total_rects
        new_rects: List[list] = []
        for r in rects:
            if r[3] < INF:
                continue
            ov_l = max(r[1], vf)
            ov_r = min(r[2], vt)
            if ov_l >= ov_r:
                continue
            r[3] = tx
            if r[1] < vf:
                new_rects.append([r[0], r[1], vf, INF])
                eid_rect_counts[r[0]] += 1
            if vt < r[2]:
                new_rects.append([r[0], vt, r[2], INF])
                eid_rect_counts[r[0]] += 1
        new_rects.append([i, vf, vt, INF])
        eid_rect_counts[i] += 1
        rects.extend(new_rects)
        total_rects += len(new_rects)
        delta_r = total_rects - before
        if delta_r > max_delta_r:
            max_delta_r = delta_r
        if delta_r > 3 or total_rects > 3 * (i + 1):
            bound_violations += 1

    assert max_delta_r <= 3, f"Expected Delta R <= 3, got {max_delta_r}"
    assert bound_violations == 0, f"Linear bound R(n) <= 3n violated {bound_violations} times"
    assert sum(eid_rect_counts) == total_rects
    r_over_n = total_rects / n_docs

    # 3. Fixed document-length multiset (varied lengths 4..40 tokens so u_i has clear spread)
    doc_rng = random.Random(81002)
    doc_pool: List[Tuple[int, str]] = []
    for _ in range(n_docs):
        # Mix short (4-8) and long (20-44) docs to create strong u_i variance
        if doc_rng.random() < 0.5:
            txt = sample_zipf_doc(doc_rng, words, cdf, 4, 8)
        else:
            txt = sample_zipf_doc(doc_rng, words, cdf, 22, 42)
        u_i = len(set(tokenize(txt)))
        doc_pool.append((u_i, txt))

    # Sort doc_pool by u_i ascending, and slot indices by r_i ascending
    docs_by_u = sorted(doc_pool, key=lambda x: x[0])
    slots_by_r = sorted(range(n_docs), key=lambda idx: (eid_rect_counts[idx], idx))

    indep_docs = list(doc_pool)
    random.Random(81003).shuffle(indep_docs)

    assignments: Dict[str, List[Tuple[int, str]]] = {}
    pos_list: List[Tuple[int, str]] = [(0, "")] * n_docs
    neg_list: List[Tuple[int, str]] = [(0, "")] * n_docs
    for rank, slot in enumerate(slots_by_r):
        pos_list[slot] = docs_by_u[rank]
        neg_list[slot] = docs_by_u[n_docs - 1 - rank]
    assignments["positive"] = pos_list
    assignments["independent"] = indep_docs
    assignments["negative"] = neg_list

    # Shared query set across all 3 groups
    q_rng = random.Random(81004)
    queries = [
        (
            " ".join(q_rng.sample(words[0:10] if qi < 50 else (words[40:151] if qi < 100 else words[500:2001]), k=2)),
            float(q_rng.randint(10, vf_mod - 10)),
            float(1000 + q_rng.randint(int(n_docs * 0.2), int(n_docs * 0.85))),
        )
        for qi in range(n_queries)
    ]

    groups_out: List[dict] = []
    labels = {
        "positive": "Positive (Long $\\leftrightarrow$ High-Frag)",
        "independent": "Independent (Random)",
        "negative": "Negative (Long $\\leftrightarrow$ Low-Frag)",
    }

    for gkey in ("positive", "independent", "negative"):
        assigned = assignments[gkey]
        tinv = TemporalInvertedIndexBaseline()
        es = ChronoSnapshotStore(
            block_size=256,
            posting_block_size=128,
            cold_page_size=64,
            df_promote_threshold=32,
            adaptive_budget_events=0,
        )
        for i, (ek, vf, vt, tx) in enumerate(geom_ops):
            txt = assigned[i][1]
            tinv.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
            es.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)

        tinv_early = TemporalInvertedEarlyStopBaseline(tinv, es)
        tinv_early.verify_tx_sorted("t0")

        sb = es.storage_breakdown()
        assert sb["rect_count"] == total_rects, (
            f"Group {gkey}: rect_count {sb['rect_count']} != {total_rects}"
        )

        # Exact theoretical sums
        p_shared_calc = sum(assigned[i][0] for i in range(n_docs))
        p_rect_calc = sum(assigned[i][0] * eid_rect_counts[i] for i in range(n_docs))
        p_shared_meas = sb["posting_pairs"]
        p_rect_meas = tinv.posting_entries()

        assert p_shared_meas == p_shared_calc, f"P_shared mismatch: {p_shared_meas} vs {p_shared_calc}"
        assert p_rect_meas == p_rect_calc, f"P_rect mismatch: {p_rect_meas} vs {p_rect_calc}"

        fw = p_rect_meas / p_shared_meas
        theo_saving = 1.0 - (1.0 / fw)
        actual_saving = (p_rect_meas - p_shared_meas) / p_rect_meas
        assert abs(theo_saving - actual_saving) < 1e-12, (
            f"Saving law mismatch: {theo_saving} vs {actual_saving}"
        )

        # Exact population E[U], E[R], Cov(U, R), and cov_threshold = (3 - E[R]) * E[U]
        mean_u = sum(assigned[i][0] for i in range(n_docs)) / n_docs
        mean_r = sum(eid_rect_counts[i] for i in range(n_docs)) / n_docs
        cov_ur = (
            sum((assigned[i][0] - mean_u) * (eid_rect_counts[i] - mean_r) for i in range(n_docs))
            / n_docs
        )
        cov_threshold = (3.0 - mean_r) * mean_u
        assert abs(fw - (mean_r + cov_ur / mean_u)) < 1e-12, (
            f"Covariance identity mismatch: F_w={fw} vs E[R]+Cov/E[U]={mean_r + cov_ur / mean_u}"
        )
        assert (cov_ur > cov_threshold) == (actual_saving > (2.0 / 3.0)), (
            f"Cov threshold mismatch: cov={cov_ur}, thresh={cov_threshold}, saving={actual_saving}"
        )

        # Allocated slots in ES posting lists vs TInv lists
        es_alloc_slots = sum(len(pl.eids) for pl in es._postings["t0"].values())
        tinv_alloc_slots = sum(len(pl) for pl in tinv._postings["t0"].values())

        tinv_ms: List[float] = []
        es_ms: List[float] = []
        exact_hits = 0
        max_err = 0.0
        for qi, (q, vq, tq) in enumerate(queries):
            if qi % 2 == 0:
                t0 = time.perf_counter()
                rt = tinv_early.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                tinv_ms.append((time.perf_counter() - t0) * 1000.0)
                t0 = time.perf_counter()
                re_ = es.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                es_ms.append((time.perf_counter() - t0) * 1000.0)
            else:
                t0 = time.perf_counter()
                re_ = es.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                es_ms.append((time.perf_counter() - t0) * 1000.0)
                t0 = time.perf_counter()
                rt = tinv_early.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                tinv_ms.append((time.perf_counter() - t0) * 1000.0)
            ok, err = _check_exact_agreement(rt, re_)
            if ok:
                exact_hits += 1
            if err > max_err:
                max_err = err

        assert exact_hits == n_queries, f"Exp1 {gkey}: exact {exact_hits}/{n_queries}"
        assert max_err < 1e-12, f"Exp1 {gkey}: max_err={max_err}"

        t_p50 = percentile(tinv_ms, 50)
        e_p50 = percentile(es_ms, 50)
        spd = t_p50 / max(1e-9, e_p50)

        row = {
            "key": gkey,
            "label": labels[gkey],
            "total_rects": total_rects,
            "R_over_n": round(r_over_n, 4),
            "mean_U": round(mean_u, 4),
            "mean_R": round(mean_r, 4),
            "cov_U_R": round(cov_ur, 4),
            "cov_threshold": round(cov_threshold, 4),
            "exceeds_two_thirds": actual_saving > (2.0 / 3.0),
            "P_rect": p_rect_meas,
            "P_shared": p_shared_meas,
            "F_w": round(fw, 4),
            "theoretical_saving_pct": round(theo_saving * 100.0, 2),
            "actual_saving_pct": round(actual_saving * 100.0, 2),
            "saving_exact_match": abs(theo_saving - actual_saving) < 1e-12,
            "tinv_alloc_slots": tinv_alloc_slots,
            "es_alloc_slots": es_alloc_slots,
            "tinv_early_p50_ms": round(t_p50, 3),
            "es_zero_p50_ms": round(e_p50, 3),
            "speedup": round(spd, 2),
            "exact_agreement": round(exact_hits / n_queries, 4),
            "max_score_diff": max_err,
        }
        groups_out.append(row)
        print(
            f"[Exp1] {gkey:11s}: R={total_rects:,} (E[R]={mean_r:.3f}, E[U]={mean_u:.3f}, "
            f"Cov={cov_ur:+.3f}, thresh={cov_threshold:.3f}), F_w={fw:.3f}, "
            f"saving={actual_saving*100:.2f}% (theo={theo_saving*100:.2f}%), "
            f"TInv-Early={t_p50:.3f}ms, ES-Zero={e_p50:.3f}ms, spd={spd:.2f}x",
            flush=True,
        )
        del tinv, es, tinv_early
        gc.collect()

    return {
        "n_docs": n_docs,
        "n_entities": n_entities,
        "p_fin": p_fin,
        "n_queries": n_queries,
        "total_rects": total_rects,
        "R_over_n": round(r_over_n, 4),
        "mean_U": groups_out[0]["mean_U"],
        "mean_R": groups_out[0]["mean_R"],
        "cov_threshold": groups_out[0]["cov_threshold"],
        "max_rects_per_write": max_delta_r,
        "linear_bound_verified": bound_violations == 0 and max_delta_r <= 3,
        "groups": groups_out,
    }


# ---------------------------------------------------------------------------
# Exp 2: Compact 2-Corner Split Delta Ablation
# ---------------------------------------------------------------------------


class _SplitDeltaHarness:
    """Faithful driver comparing Naive Rectangle Update vs Compact 2-Corner Delta on _DominanceStatIndex."""

    def __init__(self, mode: str, promoted_terms: Set[str], block_size: int = 256) -> None:
        assert mode in ("naive", "compact")
        self.mode = mode
        self.promoted = promoted_terms
        self._entity_rects: Dict[str, List[list]] = defaultdict(list)
        self._stat_N = _DominanceStatIndex(block_size=block_size)
        self._stat_DL = _DominanceStatIndex(block_size=block_size)
        self._stat_DF: Dict[str, _DominanceStatIndex] = {
            t: _DominanceStatIndex(block_size=block_size) for t in promoted_terms
        }
        self.total_events_all = 0
        self.total_events_N = 0
        self.max_events_per_write_all = 0
        self.max_events_per_write_N = 0

    def _emit_interval(
        self, eid: int, dl: int, prom_terms: List[str], v_l: float, v_r: float, tx: float, sign: int
    ) -> Tuple[int, int]:
        if v_l >= v_r:
            return 0, 0
        n_ev_N = 1
        self._stat_N.add(tx, v_l, sign, eid)
        self._stat_DL.add(tx, v_l, sign * dl, eid)
        if v_r < INF:
            self._stat_N.add(tx, v_r, -sign, eid)
            self._stat_DL.add(tx, v_r, -sign * dl, eid)
            n_ev_N = 2
        n_ev_all = n_ev_N * 2
        stat_df = self._stat_DF
        for term in prom_terms:
            idx = stat_df[term]
            idx.add(tx, v_l, sign, eid)
            if v_r < INF:
                idx.add(tx, v_r, -sign, eid)
            n_ev_all += n_ev_N
        return n_ev_all, n_ev_N

    def write(
        self,
        eid: int,
        ek: str,
        dl: int,
        prom_terms: List[str],
        vf: float,
        vt: float,
        tx: float,
    ) -> None:
        rects = self._entity_rects[ek]
        new_rects: List[list] = []
        w_ev_all = 0
        w_ev_N = 0
        is_compact = self.mode == "compact"

        for r in rects:
            if r[5] < INF:
                continue
            ov_l = max(r[3], vf)
            ov_r = min(r[4], vt)
            if ov_l >= ov_r:
                continue
            r[5] = tx
            if is_compact:
                ea, en = self._emit_interval(r[0], r[1], r[2], ov_l, ov_r, tx, -1)
                w_ev_all += ea
                w_ev_N += en
                if r[3] < vf:
                    new_rects.append([r[0], r[1], r[2], r[3], vf, INF])
                if vt < r[4]:
                    new_rects.append([r[0], r[1], r[2], vt, r[4], INF])
            else:
                # Naive: close entire old rect [r.vf, r.vt) + reopen each remnant rect
                ea, en = self._emit_interval(r[0], r[1], r[2], r[3], r[4], tx, -1)
                w_ev_all += ea
                w_ev_N += en
                if r[3] < vf:
                    new_rects.append([r[0], r[1], r[2], r[3], vf, INF])
                    ea, en = self._emit_interval(r[0], r[1], r[2], r[3], vf, tx, +1)
                    w_ev_all += ea
                    w_ev_N += en
                if vt < r[4]:
                    new_rects.append([r[0], r[1], r[2], vt, r[4], INF])
                    ea, en = self._emit_interval(r[0], r[1], r[2], vt, r[4], tx, +1)
                    w_ev_all += ea
                    w_ev_N += en

        new_rects.append([eid, dl, prom_terms, vf, vt, INF])
        rects.extend(new_rects)
        ea, en = self._emit_interval(eid, dl, prom_terms, vf, vt, tx, +1)
        w_ev_all += ea
        w_ev_N += en

        self.total_events_all += w_ev_all
        self.total_events_N += w_ev_N
        if w_ev_all > self.max_events_per_write_all:
            self.max_events_per_write_all = w_ev_all
        if w_ev_N > self.max_events_per_write_N:
            self.max_events_per_write_N = w_ev_N

    def query_all(self, vq: float, tq: float, terms: Sequence[str]) -> Tuple[int, int, List[int]]:
        n_val = self._stat_N.query(vq, tq)
        dl_val = self._stat_DL.query(vq, tq)
        df_vals = [self._stat_DF[t].query(vq, tq) for t in terms]
        return n_val, dl_val, df_vals


def run_exp2_split_delta_ablation(words: List[str], cdf: List[float]) -> dict:
    """20K docs, 1,000 entities, p_fin=0.5, promoted set = N + DL + top-200 DF terms."""
    n_docs = 20000
    n_entities = 1000
    vf_mod = 2000
    p_fin = 0.5

    rng = random.Random(82001)
    geom = random.Random(82002)
    seen_ent: Set[str] = set()
    raw_ops: List[Tuple[int, str, int, List[str], float, float, float]] = []
    df_counter: Counter = Counter()

    parsed_docs: List[Tuple[str, int, List[str], float, float, float]] = []
    for i in range(n_docs):
        ek = f"ent_{i % n_entities}"
        txt = sample_zipf_doc(rng, words, cdf, 10, 18)
        counts = Counter(tokenize(txt))
        dl = sum(counts.values())
        uterms = list(counts.keys())
        df_counter.update(uterms)
        tx = float(1000 + i)
        if ek not in seen_ent:
            seen_ent.add(ek)
            vf, vt = 1.0, INF
        else:
            vf = float(1 + geom.randint(0, vf_mod))
            width = geom.randint(20, 200)
            vt = vf + float(width) if geom.random() < p_fin else INF
        parsed_docs.append((ek, dl, uterms, vf, vt, tx))

    top200_terms = [t for t, _ in df_counter.most_common(200)]
    top200_set = set(top200_terms)
    for i, (ek, dl, uterms, vf, vt, tx) in enumerate(parsed_docs, 1):
        prom = [t for t in uterms if t in top200_set]
        raw_ops.append((i, ek, dl, prom, vf, vt, tx))

    # Run Naive vs Compact
    naive = _SplitDeltaHarness("naive", top200_set, block_size=256)
    t0 = time.perf_counter()
    for eid, ek, dl, prom, vf, vt, tx in raw_ops:
        naive.write(eid, ek, dl, prom, vf, vt, tx)
    naive_write_ms = (time.perf_counter() - t0) * 1000.0

    compact = _SplitDeltaHarness("compact", top200_set, block_size=256)
    t0 = time.perf_counter()
    for eid, ek, dl, prom, vf, vt, tx in raw_ops:
        compact.write(eid, ek, dl, prom, vf, vt, tx)
    compact_write_ms = (time.perf_counter() - t0) * 1000.0

    # Measure first-query latency across all 202 indexes (N, DL, top-200 DF) + verify exact equivalence
    q_rng = random.Random(82003)
    test_coords = [
        (float(q_rng.randint(10, vf_mod - 10)), float(1000 + q_rng.randint(4000, 18000)))
        for _ in range(30)
    ]

    t0 = time.perf_counter()
    ans_n0 = naive.query_all(test_coords[0][0], test_coords[0][1], top200_terms)
    naive_first_q_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    ans_c0 = compact.query_all(test_coords[0][0], test_coords[0][1], top200_terms)
    compact_first_q_ms = (time.perf_counter() - t0) * 1000.0
    assert ans_n0 == ans_c0, "Exp2: First query mismatch between Naive and Compact!"

    for vq, tq in test_coords[1:]:
        assert naive.query_all(vq, tq, top200_terms) == compact.query_all(vq, tq, top200_terms)

    ev_red_all_pct = (naive.total_events_all - compact.total_events_all) / max(1, naive.total_events_all) * 100.0
    ev_red_N_pct = (naive.total_events_N - compact.total_events_N) / max(1, naive.total_events_N) * 100.0
    write_speedup = naive_write_ms / max(1e-9, compact_write_ms)

    print(
        f"[Exp2] Naive: total_ev={naive.total_events_all:,} (N={naive.total_events_N:,}), "
        f"write={naive_write_ms:.1f}ms, first_q={naive_first_q_ms:.3f}ms | "
        f"Compact: total_ev={compact.total_events_all:,} (N={compact.total_events_N:,}, -{ev_red_all_pct:.1f}%), "
        f"write={compact_write_ms:.1f}ms ({write_speedup:.2f}x), first_q={compact_first_q_ms:.3f}ms",
        flush=True,
    )

    out = {
        "n_docs": n_docs,
        "n_entities": n_entities,
        "p_fin": p_fin,
        "promoted_df_terms": len(top200_terms),
        "exact_stat_agreement": 1.0,
        "naive": {
            "total_events_all": naive.total_events_all,
            "avg_events_per_write_all": round(naive.total_events_all / n_docs, 2),
            "max_events_per_write_all": naive.max_events_per_write_all,
            "total_events_N": naive.total_events_N,
            "avg_events_per_write_N": round(naive.total_events_N / n_docs, 3),
            "max_events_per_write_N": naive.max_events_per_write_N,
            "write_wall_ms": round(naive_write_ms, 2),
            "first_query_ms": round(naive_first_q_ms, 3),
        },
        "compact": {
            "total_events_all": compact.total_events_all,
            "avg_events_per_write_all": round(compact.total_events_all / n_docs, 2),
            "max_events_per_write_all": compact.max_events_per_write_all,
            "total_events_N": compact.total_events_N,
            "avg_events_per_write_N": round(compact.total_events_N / n_docs, 3),
            "max_events_per_write_N": compact.max_events_per_write_N,
            "write_wall_ms": round(compact_write_ms, 2),
            "first_query_ms": round(compact_first_q_ms, 3),
        },
        "event_reduction_all_pct": round(ev_red_all_pct, 2),
        "event_reduction_N_pct": round(ev_red_N_pct, 2),
        "write_speedup": round(write_speedup, 2),
    }
    del naive, compact
    gc.collect()
    return out


# ---------------------------------------------------------------------------
# Exp 3: 2x2 Reversal Attribution & True Crossover Sweep (Matched Tx-Early-Stop)
# ---------------------------------------------------------------------------


def _build_g1_docs(words: List[str], cdf: List[float], n_docs: int = 50000, n_entities: int = 2500) -> List[Tuple[str, str, float, float, float]]:
    """G1: 6-way style workload (50K docs, 2,500 entities, ~1.74 rects/doc)."""
    rng = random.Random(202605)
    docs: List[Tuple[str, str, float, float, float]] = []
    for i in range(n_docs):
        ek = f"ent_{i % n_entities}"
        txt = sample_zipf_doc(rng, words, cdf, 10, 18)
        vf = float(1 + (i % 4000))
        vt = vf + float(rng.randint(80, 600)) if (i % 10 < 3) else INF
        tx = float(1000 + i)
        docs.append((ek, txt, vf, vt, tx))
    return docs


def _build_g2_docs(words: List[str], cdf: List[float], n_docs: int = 50000, n_entities: int = 2500) -> List[Tuple[str, str, float, float, float]]:
    """G2: 9-cell mid-frag workload (50K docs, 2,500 entities, p_fin=0.45, ~2.38 rects/doc)."""
    rng = random.Random(202610)
    geom = random.Random(776)
    seen_ent: Set[str] = set()
    docs: List[Tuple[str, str, float, float, float]] = []
    for i in range(n_docs):
        ek = f"ent_{i % n_entities}"
        txt = sample_zipf_doc(rng, words, cdf, 10, 18)
        tx = float(1000 + i)
        if ek not in seen_ent:
            seen_ent.add(ek)
            vf, vt = 1.0, INF
        else:
            vf = float(1 + geom.randint(0, 4000))
            width = geom.randint(20, 200)
            vt = vf + float(width) if geom.random() < 0.45 else INF
        docs.append((ek, txt, vf, vt, tx))
    return docs


def _gen_q1_queries(words: List[str], n_docs: int = 50000, n_queries: int = 150) -> List[Tuple[str, float, float]]:
    """Q1: 6-way mixed skew queries (60 hot terms from 15..350, 85% hot + 15% tail)."""
    rng = random.Random(83001)
    hot_terms = rng.sample(words[15:350], k=60)
    qs = []
    for _ in range(n_queries):
        if rng.random() < 0.85:
            q = " ".join(rng.sample(hot_terms, k=2))
        else:
            q = " ".join(rng.sample(words[20:2000], k=2))
        vq = float(rng.randint(10, 3900))
        tq = float(1000 + rng.randint(int(n_docs * 0.2), int(n_docs * 0.85)))
        qs.append((q, vq, tq))
    return qs


def _gen_q2_queries(words: List[str], n_docs: int = 50000, n_queries: int = 150) -> List[Tuple[str, float, float]]:
    """Q2: 9-cell stratified queries (50 Ultra-Hot + 50 Mid-Freq + 50 Tail)."""
    rng = random.Random(83002)
    buckets = [words[0:10], words[40:151], words[500:2001]]
    qs = []
    for bi in range(3):
        per = n_queries // 3
        for _ in range(per):
            q = " ".join(rng.sample(buckets[bi], k=2))
            vq = float(rng.randint(10, 3990))
            tq = float(1000 + rng.randint(int(n_docs * 0.2), int(n_docs * 0.85)))
            qs.append((q, vq, tq))
    return qs


def run_exp3_attribution_and_crossover(words: List[str], cdf: List[float]) -> dict:
    """Part A: 2x2 Attribution Matrix (G1/G2 x Q1/Q2). Part B: 4-regime x 3-seed Crossover Sweep."""
    # --- Part A: 2x2 Attribution Matrix ---
    n_docs_a = 50000
    n_q_a = 150
    q_sets = {
        "Q1": ("Q1 (6-Way Skewed)", _gen_q1_queries(words, n_docs_a, n_q_a)),
        "Q2": ("Q2 (9-Cell Stratified)", _gen_q2_queries(words, n_docs_a, n_q_a)),
    }
    g_builders = {
        "G1": ("G1 (6-Way, 30\\% Finite)", _build_g1_docs),
        "G2": ("G2 (9-Cell, 45\\% Finite)", _build_g2_docs),
    }

    matrix_cells: List[dict] = []
    for gkey, (glabel, gfn) in g_builders.items():
        docs = gfn(words, cdf, n_docs_a, 2500)
        tinv = TemporalInvertedIndexBaseline()
        es = ChronoSnapshotStore(
            block_size=256,
            posting_block_size=128,
            cold_page_size=64,
            df_promote_threshold=32,
            adaptive_budget_events=0,
        )
        for ek, txt, vf, vt, tx in docs:
            tinv.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
            es.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
        tinv_early = TemporalInvertedEarlyStopBaseline(tinv, es)
        tinv_early.verify_tx_sorted("t0")

        sb = es.storage_breakdown()
        rects_per_doc = sb["rect_count"] / max(1, sb["evidence_count"])
        fw = tinv.posting_entries() / max(1, sb["posting_pairs"])

        for qkey, (qlabel, qlist) in q_sets.items():
            tinv_ms: List[float] = []
            es_ms: List[float] = []
            exact_hits = 0
            max_err = 0.0
            for qi, (q, vq, tq) in enumerate(qlist):
                if qi % 2 == 0:
                    t0 = time.perf_counter()
                    rt = tinv_early.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    tinv_ms.append((time.perf_counter() - t0) * 1000.0)
                    t0 = time.perf_counter()
                    re_ = es.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    es_ms.append((time.perf_counter() - t0) * 1000.0)
                else:
                    t0 = time.perf_counter()
                    re_ = es.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    es_ms.append((time.perf_counter() - t0) * 1000.0)
                    t0 = time.perf_counter()
                    rt = tinv_early.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    tinv_ms.append((time.perf_counter() - t0) * 1000.0)
                ok, err = _check_exact_agreement(rt, re_)
                if ok:
                    exact_hits += 1
                if err > max_err:
                    max_err = err

            assert exact_hits == n_q_a, f"Exp3A {gkey}x{qkey}: exact {exact_hits}/{n_q_a}"
            assert max_err < 1e-12, f"Exp3A {gkey}x{qkey}: max_err={max_err}"

            vis_ns, prs, pes, rchks, ms = [], [], [], [], []
            for q, vq, tq in qlist:
                vn, pr, pe, rc, mv = _count_work_matched(tinv, es, "t0", q, vq, tq)
                vis_ns.append(vn)
                prs.append(pr)
                pes.append(pe)
                rchks.append(rc)
                ms.append(mv)

            t_p50 = percentile(tinv_ms, 50)
            e_p50 = percentile(es_ms, 50)
            spd = t_p50 / max(1e-9, e_p50)
            cell = {
                "g_key": gkey,
                "g_label": glabel,
                "q_key": qkey,
                "q_label": qlabel,
                "rects_per_doc": round(rects_per_doc, 2),
                "F_w": round(fw, 2),
                "tinv_early_p50_ms": round(t_p50, 3),
                "es_zero_p50_ms": round(e_p50, 3),
                "speedup": round(spd, 2),
                "mean_visible_N": round(statistics.mean(vis_ns), 1),
                "mean_matches": round(statistics.mean(ms), 1),
                "mean_tinv_postings_visited": round(statistics.mean(prs), 1),
                "mean_es_postings_visited": round(statistics.mean(pes), 1),
                "mean_rects_checked": round(statistics.mean(rchks), 1),
                "exact_agreement": round(exact_hits / n_q_a, 4),
                "max_score_diff": max_err,
            }
            matrix_cells.append(cell)
            print(
                f"[Exp3A] {gkey}x{qkey} (R/n={rects_per_doc:.2f}): TInv-Early={t_p50:.3f}ms "
                f"ES-Zero={e_p50:.3f}ms spd={spd:.2f}x visN={cell['mean_visible_N']:.0f} "
                f"M={cell['mean_matches']:.1f} Pr={cell['mean_tinv_postings_visited']:.0f} "
                f"Pe={cell['mean_es_postings_visited']:.0f} Rchk={cell['mean_rects_checked']:.0f}",
                flush=True,
            )

        del tinv, es, tinv_early, docs
        gc.collect()

    # --- Part B: Controlled 5-Regime Unified-Geometry Sweep (30K docs, 5 seeds) ---
    n_docs_b = 30000
    n_ent_b = 1500
    vf_mod_b = 3000
    n_q_b = 150
    seeds_b = (83101, 83102, 83103, 83104, 83105)
    regimes = [
        {"key": "append_only", "label": "Append-Only", "mode": "append", "p_fin": 0.0},
        {"key": "full_replace", "label": "Full Replacement", "mode": "full_replace", "p_fin": 0.0},
        {"key": "suffix_replace", "label": "Suffix Replacement", "mode": "suffix", "p_fin": 0.0},
        {"key": "mid_retro", "label": "Medium Retroactive", "mode": "retro", "p_fin": 0.45},
        {"key": "high_retro", "label": "High Retroactive", "mode": "retro", "p_fin": 0.90},
    ]

    # Pre-generate ONE shared base operation sequence and ONE query list per seed
    # BEFORE running any regime (eliminates RNG short-circuit divergence across regimes).
    seed_base_ops: Dict[int, List[Tuple[int, int, str, float, float, float, float]]] = {}
    seed_queries: Dict[int, List[Tuple[str, float, float]]] = {}
    for seed in seeds_b:
        rng = random.Random(seed)
        geom = random.Random(seed + 999)
        base_ops: List[Tuple[int, int, str, float, float, float, float]] = []
        for i in range(n_docs_b):
            txt = sample_zipf_doc(rng, words, cdf, 10, 18)
            tx = float(1000 + i)
            valid_start = float(1 + geom.randint(0, vf_mod_b))
            width = float(geom.randint(20, 200))
            rand_p = geom.random()
            base_ops.append((i, i % n_ent_b, txt, tx, valid_start, width, rand_p))
        seed_base_ops[seed] = base_ops

        q_rng = random.Random(seed + 5000)
        seed_queries[seed] = [
            (
                " ".join(
                    q_rng.sample(
                        words[0:15] if qi < 50 else (words[40:151] if qi < 100 else words[500:2001]),
                        k=2,
                    )
                ),
                float(q_rng.randint(10, vf_mod_b - 10)),
                float(1000 + q_rng.randint(int(n_docs_b * 0.2), int(n_docs_b * 0.85))),
            )
            for qi in range(n_q_b)
        ]

    sweep_rows: List[dict] = []
    for reg in regimes:
        per_seed = []
        total_exact_hits = 0
        total_queries_reg = len(seeds_b) * n_q_b
        for seed in seeds_b:
            base_ops = seed_base_ops[seed]
            qlist = seed_queries[seed]
            seen_ent: Set[str] = set()

            tinv = TemporalInvertedIndexBaseline()
            es = ChronoSnapshotStore(
                block_size=256,
                posting_block_size=128,
                cold_page_size=64,
                df_promote_threshold=32,
                adaptive_budget_events=0,
            )
            mode = reg["mode"]
            p_fin = reg["p_fin"]
            for doc_id, entity_idx, txt, tx, valid_start, width, rand_p in base_ops:
                if mode == "append":
                    ek = f"ent_{doc_id}"
                    vf, vt = 1.0, INF
                elif mode == "full_replace":
                    ek = f"ent_{entity_idx}"
                    vf, vt = 1.0, INF
                else:
                    ek = f"ent_{entity_idx}"
                    if ek not in seen_ent:
                        seen_ent.add(ek)
                        vf, vt = 1.0, INF
                    elif mode == "suffix":
                        vf, vt = valid_start, INF
                    else:
                        vf = valid_start
                        vt = (valid_start + width) if (rand_p < p_fin) else INF
                tinv.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
                es.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)

            tinv_early = TemporalInvertedEarlyStopBaseline(tinv, es)
            tinv_early.verify_tx_sorted("t0")

            sb = es.storage_breakdown()
            tinv_post = tinv.posting_entries()
            es_post = sb["posting_pairs"]
            fw = tinv_post / max(1, es_post)
            post_red = (tinv_post - es_post) / max(1, tinv_post) * 100.0
            r_over_n = sb["rect_count"] / max(1, sb["evidence_count"])
            if mode in ("append", "full_replace"):
                assert abs(r_over_n - 1.0) < 1e-12, f"{mode} R/n={r_over_n} != 1.0"
                assert abs(fw - 1.0) < 1e-12, f"{mode} F_w={fw} != 1.0"

            tinv_ms: List[float] = []
            es_ms: List[float] = []
            exact_hits = 0
            max_err = 0.0
            for qi, (q, vq, tq) in enumerate(qlist):
                if qi % 2 == 0:
                    t0 = time.perf_counter()
                    rt = tinv_early.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    tinv_ms.append((time.perf_counter() - t0) * 1000.0)
                    t0 = time.perf_counter()
                    re_ = es.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    es_ms.append((time.perf_counter() - t0) * 1000.0)
                else:
                    t0 = time.perf_counter()
                    re_ = es.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    es_ms.append((time.perf_counter() - t0) * 1000.0)
                    t0 = time.perf_counter()
                    rt = tinv_early.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    tinv_ms.append((time.perf_counter() - t0) * 1000.0)
                ok, err = _check_exact_agreement(rt, re_)
                if ok:
                    exact_hits += 1
                if err > max_err:
                    max_err = err

            assert exact_hits == n_q_b, f"Exp3B {reg['key']} seed={seed}: {exact_hits}/{n_q_b}"
            assert max_err < 1e-12, f"Exp3B {reg['key']} seed={seed}: max_err={max_err}"
            total_exact_hits += exact_hits

            prs_s, pes_s, rchks_s, ms_s = [], [], [], []
            for q, vq, tq in qlist:
                _, pr, pe, rc, mv = _count_work_matched(tinv, es, "t0", q, vq, tq)
                prs_s.append(pr)
                pes_s.append(pe)
                rchks_s.append(rc)
                ms_s.append(mv)

            t_p50 = percentile(tinv_ms, 50)
            e_p50 = percentile(es_ms, 50)
            spd = t_p50 / max(1e-9, e_p50)
            per_seed.append(
                {
                    "seed": seed,
                    "F_w": round(fw, 3),
                    "R_over_n": round(r_over_n, 3),
                    "posting_reduction_pct": round(post_red, 2),
                    "tinv_early_p50_ms": round(t_p50, 3),
                    "es_zero_p50_ms": round(e_p50, 3),
                    "speedup": round(spd, 3),
                    "mean_tinv_postings_visited": round(statistics.mean(prs_s), 1),
                    "mean_es_postings_visited": round(statistics.mean(pes_s), 1),
                    "mean_rects_checked": round(statistics.mean(rchks_s), 1),
                    "mean_matches": round(statistics.mean(ms_s), 1),
                    "exact_agreement": round(exact_hits / n_q_b, 4),
                    "max_score_diff": max_err,
                }
            )
            del tinv, es, tinv_early
            gc.collect()

        spds = [s["speedup"] for s in per_seed]
        row = {
            "key": reg["key"],
            "label": reg["label"],
            "p_fin": reg["p_fin"],
            "F_w_mean": round(statistics.mean(s["F_w"] for s in per_seed), 2),
            "R_over_n_mean": round(statistics.mean(s["R_over_n"] for s in per_seed), 3),
            "posting_reduction_pct": round(statistics.mean(s["posting_reduction_pct"] for s in per_seed), 1),
            "tinv_early_p50_mean_ms": round(statistics.mean(s["tinv_early_p50_ms"] for s in per_seed), 3),
            "es_zero_p50_mean_ms": round(statistics.mean(s["es_zero_p50_ms"] for s in per_seed), 3),
            "speedup_mean": round(statistics.mean(spds), 2),
            "speedup_min": round(min(spds), 2),
            "speedup_max": round(max(spds), 2),
            "mean_tinv_postings_visited": round(statistics.mean(s["mean_tinv_postings_visited"] for s in per_seed), 1),
            "mean_es_postings_visited": round(statistics.mean(s["mean_es_postings_visited"] for s in per_seed), 1),
            "mean_rects_checked": round(statistics.mean(s["mean_rects_checked"] for s in per_seed), 1),
            "mean_matches": round(statistics.mean(s["mean_matches"] for s in per_seed), 1),
            "exact_agreement": round(total_exact_hits / total_queries_reg, 4),
            "max_score_diff": max(s["max_score_diff"] for s in per_seed),
            "per_seed": per_seed,
        }
        sweep_rows.append(row)
        print(
            f"[Exp3B] {reg['key']:14s}: F_w={row['F_w_mean']:.2f}, R/n={row['R_over_n_mean']:.3f}, "
            f"post_red={row['posting_reduction_pct']:.1f}%, "
            f"TInv-Early={row['tinv_early_p50_mean_ms']:.3f}ms, ES-Zero={row['es_zero_p50_mean_ms']:.3f}ms, "
            f"spd={row['speedup_mean']:.2f}x [{row['speedup_min']:.2f}x..{row['speedup_max']:.2f}x] "
            f"Pr={row['mean_tinv_postings_visited']:.0f} Pe={row['mean_es_postings_visited']:.0f} "
            f"Rchk={row['mean_rects_checked']:.0f} M={row['mean_matches']:.1f}",
            flush=True,
        )
    del seed_base_ops, seed_queries
    gc.collect()

    return {
        "part_a_2x2": {
            "n_docs": n_docs_a,
            "n_entities": 2500,
            "n_queries": n_q_a,
            "cells": matrix_cells,
        },
        "part_b_crossover_sweep": {
            "n_docs": n_docs_b,
            "n_entities": n_ent_b,
            "n_queries_per_seed": n_q_b,
            "seeds": list(seeds_b),
            "regimes": sweep_rows,
        },
    }


# ---------------------------------------------------------------------------
# Exp 4: Semi-Synthetic Bitemporal Corrections over Real LoCoMo-10 Text
# ---------------------------------------------------------------------------


def run_exp4_locomo_revisions() -> dict:
    """Real LoCoMo-10 utterances (5,882 turns) with injected retroactive corrections at 0%, 5%, 20%, 50%."""
    locomo_path = ROOT / "data" / "locomo10.json"
    data = json.loads(locomo_path.read_text(encoding="utf-8"))

    # Extract all 5,882 turns preserving conversation & chronological order
    # Each turn: (conv_idx, is_first_half, ek, raw_text, vf_orig)
    turns: List[Tuple[int, bool, str, str, float]] = []
    qa_queries: List[Tuple[int, str]] = []
    for ci, conv in enumerate(data):
        convo = conv["conversation"]
        days = sorted(
            int(k.split("_")[1])
            for k in convo.keys()
            if k.startswith("session_") and not k.endswith("_date_time")
        )
        mid = len(days) // 2
        turn_seq = 0
        for j, day in enumerate(days):
            is_early = j < mid
            for turn in convo.get(f"session_{day}", []):
                txt = f"{turn.get('speaker', '')}: {turn.get('text', '')}"
                ek = f"c{ci}_t{turn_seq}"
                vf = float(turn_seq * 10 + 1)
                turns.append((ci, is_early, ek, txt, vf))
                turn_seq += 1
        for qa in conv.get("qa", [])[:25]:
            q = qa.get("question", "")
            if q and tokenize(q):
                qa_queries.append((ci, q))

    n_turns = len(turns)
    n_queries = len(qa_queries)
    early_turns = [t for t in turns if t[1]]
    late_turns = [t for t in turns if not t[1]]
    # Historical query coordinate: after all early turns, valid_time covers all early turns
    max_early_vf = max(t[4] for t in early_turns)
    hist_vq = max_early_vf + 5.0

    rates = [0.0, 0.05, 0.20, 0.50]
    rows_out: List[dict] = []
    targeted_classes_out: List[dict] = []
    total_cross_conv_peers = 0

    for rate in rates:
        rng = random.Random(84000 + int(round(rate * 1000)))
        es = ChronoSnapshotStore(
            block_size=256,
            posting_block_size=128,
            cold_page_size=64,
            df_promote_threshold=32,
            adaptive_budget_events=0,
        )
        tinv = TemporalInvertedIndexBaseline()

        # Global BM25 tracker (tracks all docs written so far, ignoring bitemporal snapshot stats)
        global_docs_before: Dict[int, List[Tuple[int, Counter, int]]] = defaultdict(list)
        global_all_tf: List[Tuple[Counter, int]] = []

        tx_clock = 1000.0
        # 1. Ingest all early turns
        early_records: List[Tuple[int, str, str, float]] = []
        for ci, _, ek, txt, vf in early_turns:
            tenant = f"c{ci}"
            ev = es.write(tenant, ek, txt, valid_from=vf, valid_to=INF, tx_time=tx_clock)
            tinv.write(tenant, ek, txt, valid_from=vf, valid_to=INF, tx_time=tx_clock)
            tf = Counter(tokenize(txt))
            dl = sum(tf.values())
            global_docs_before[ci].append((ev.eid, tf, dl))
            global_all_tf.append((tf, dl))
            early_records.append((ci, ek, txt, vf))
            tx_clock += 1.0

        hist_tq = tx_clock - 0.5

        def _global_rank(ci: int, q: str, all_tfs: List[Tuple[Counter, int]]) -> List[int]:
            q_terms = sorted({t for t in tokenize(q) if t})
            if not q_terms:
                return []
            n_g = len(all_tfs)
            avgdl_g = (sum(dl for _, dl in all_tfs) / n_g) if n_g else 1.0
            df_g: Dict[str, int] = {t: 0 for t in q_terms}
            for tf, _ in all_tfs:
                for t in q_terms:
                    if t in tf:
                        df_g[t] += 1
            k1p1 = BM25_K1 + 1.0
            k1_1mb = BM25_K1 * (1.0 - BM25_B)
            k1_b_inv = (BM25_K1 * BM25_B) / (avgdl_g or 1.0)
            scored = []
            for eid, tf, dl in global_docs_before[ci]:
                sc = 0.0
                for t in q_terms:
                    f = tf.get(t, 0)
                    if f > 0:
                        df = df_g[t]
                        idf = math.log((n_g - df + 0.5) / (df + 0.5) + 1.0)
                        sc += (idf * k1p1 * f) / (f + k1_1mb + k1_b_inv * (dl or 1))
                if sc > 0.0:
                    scored.append((eid, sc))
            scored.sort(key=lambda kv: (-kv[1], kv[0]))
            return [eid for eid, _ in scored[:5]]

        # Snapshot BEFORE late turns & revisions
        es_before = [
            [ev.eid for ev, _ in es.recall(f"c{ci}", q, top_k=5, as_of_valid=hist_vq, as_of_tx=hist_tq)]
            for ci, q in qa_queries
        ]
        glob_before = [_global_rank(ci, q, global_all_tf) for ci, q in qa_queries]

        # 2. Ingest all late turns
        all_records: List[Tuple[int, str, str, float]] = list(early_records)
        for ci, _, ek, txt, vf in late_turns:
            tenant = f"c{ci}"
            es.write(tenant, ek, txt, valid_from=vf, valid_to=INF, tx_time=tx_clock)
            tinv.write(tenant, ek, txt, valid_from=vf, valid_to=INF, tx_time=tx_clock)
            tf = Counter(tokenize(txt))
            global_all_tf.append((tf, sum(tf.values())))
            all_records.append((ci, ek, txt, vf))
            tx_clock += 1.0

        # Group records strictly by conversation to guarantee zero cross-conversation peer mixing
        records_by_conv: Dict[int, List[Tuple[int, str, str, float]]] = defaultdict(list)
        for rec in all_records:
            records_by_conv[rec[0]].append(rec)

        # Equal-volume append-only control tracker (starts with identical early+late corpus)
        append_ctrl_all_tf: List[Tuple[Counter, int]] = list(global_all_tf)
        ctrl_rng = random.Random(84500 + int(round(rate * 1000)))

        # 3. Inject auditable retroactive bitemporal corrections at `rate`
        n_revisions = int(round(n_turns * rate))
        cross_conv_peers = 0
        injected_revs: List[Tuple[int, str, str, str, float, float, float, float, int]] = []
        rev_eids_by_tenant: Dict[str, Set[int]] = defaultdict(set)
        if n_revisions > 0:
            rev_targets = rng.sample(all_records, k=n_revisions)
            for ci, ek, orig_txt, vf_orig in rev_targets:
                tenant = f"c{ci}"
                # Bounded retroactive correction splitting [vf_orig, INF) -> 2 remnants + 1 new rect
                vf_rev = vf_orig + 2.0
                vt_rev = vf_orig + 6.0
                # Strictly sample peer utterance from the SAME conversation records_by_conv[ci]
                peer = rng.choice(records_by_conv[ci])
                if peer[0] != ci:
                    cross_conv_peers += 1
                rev_txt = f"{orig_txt} {peer[2][:80]}"
                tx_rev = tx_clock
                ev_rev = es.write(tenant, ek, rev_txt, valid_from=vf_rev, valid_to=vt_rev, tx_time=tx_rev)
                tinv.write(tenant, ek, rev_txt, valid_from=vf_rev, valid_to=vt_rev, tx_time=tx_rev)
                rev_eids_by_tenant[tenant].add(ev_rev.eid)
                injected_revs.append((ci, ek, orig_txt, rev_txt, vf_orig, vf_rev, vt_rev, tx_rev, ev_rev.eid))
                tf = Counter(tokenize(rev_txt))
                global_all_tf.append((tf, sum(tf.values())))

                # Equal-volume append-only control: append same-conv peer-derived utterance to fresh entity
                c_p1 = ctrl_rng.choice(records_by_conv[ci])
                c_p2 = ctrl_rng.choice(records_by_conv[ci])
                ctrl_txt = f"{c_p1[2]} {c_p2[2][:80]}"
                ctrl_tf = Counter(tokenize(ctrl_txt))
                append_ctrl_all_tf.append((ctrl_tf, sum(ctrl_tf.values())))
                tx_clock += 1.0

        assert cross_conv_peers == 0, f"Exp4 rate={rate}: cross_conv_peers={cross_conv_peers} != 0"
        total_cross_conv_peers += cross_conv_peers

        tinv_early = TemporalInvertedEarlyStopBaseline(tinv, es)
        for ci in range(len(data)):
            tinv_early.verify_tx_sorted(f"c{ci}")

        # 4. Snapshot AFTER late turns & revisions: measure drift & paired query P50
        glob_after = [_global_rank(ci, q, global_all_tf) for ci, q in qa_queries]
        ctrl_after = [_global_rank(ci, q, append_ctrl_all_tf) for ci, q in qa_queries]
        es_after: List[List[int]] = []
        tinv_ms: List[float] = []
        es_ms: List[float] = []
        exact_hits = 0
        max_err = 0.0

        # Query at final tx (includes all turns + revisions) for latency, and at hist_tq for drift
        final_tq = tx_clock - 0.5
        for qi, (ci, q) in enumerate(qa_queries):
            tenant = f"c{ci}"
            r_hist = es.recall(tenant, q, top_k=5, as_of_valid=hist_vq, as_of_tx=hist_tq)
            es_after.append([ev.eid for ev, _ in r_hist])

            vq_lat = hist_vq
            if qi % 2 == 0:
                t0 = time.perf_counter()
                rt = tinv_early.recall(tenant, q, top_k=10, as_of_valid=vq_lat, as_of_tx=final_tq)
                tinv_ms.append((time.perf_counter() - t0) * 1000.0)
                t0 = time.perf_counter()
                re_ = es.recall(tenant, q, top_k=10, as_of_valid=vq_lat, as_of_tx=final_tq)
                es_ms.append((time.perf_counter() - t0) * 1000.0)
            else:
                t0 = time.perf_counter()
                re_ = es.recall(tenant, q, top_k=10, as_of_valid=vq_lat, as_of_tx=final_tq)
                es_ms.append((time.perf_counter() - t0) * 1000.0)
                t0 = time.perf_counter()
                rt = tinv_early.recall(tenant, q, top_k=10, as_of_valid=vq_lat, as_of_tx=final_tq)
                tinv_ms.append((time.perf_counter() - t0) * 1000.0)

            ok, err = _check_exact_agreement(rt, re_)
            if ok:
                exact_hits += 1
            if err > max_err:
                max_err = err

        glob_top5_drift = sum(1 for a, b in zip(glob_before, glob_after) if a != b) / max(1, n_queries)
        glob_top1_flip = sum(1 for a, b in zip(glob_before, glob_after) if a[:1] != b[:1]) / max(1, n_queries)
        ctrl_top5_drift = sum(1 for a, b in zip(glob_before, ctrl_after) if a != b) / max(1, n_queries)
        ctrl_top1_flip = sum(1 for a, b in zip(glob_before, ctrl_after) if a[:1] != b[:1]) / max(1, n_queries)
        es_top5_drift = sum(1 for a, b in zip(es_before, es_after) if a != b) / max(1, n_queries)
        es_top1_flip = sum(1 for a, b in zip(es_before, es_after) if a[:1] != b[:1]) / max(1, n_queries)

        assert es_top5_drift == 0.0, f"Exp4 rate={rate}: ChronoLSM drift {es_top5_drift} != 0"
        assert exact_hits == n_queries, f"Exp4 rate={rate}: exact {exact_hits}/{n_queries}"
        assert max_err < 1e-12, f"Exp4 rate={rate}: max_err={max_err}"

        sb = es.storage_breakdown()
        tinv_post = tinv.posting_entries()
        es_post = sb["posting_pairs"]
        fw = tinv_post / max(1, es_post)
        post_red = (tinv_post - es_post) / max(1, tinv_post) * 100.0

        t_p50 = percentile(tinv_ms, 50)
        e_p50 = percentile(es_ms, 50)
        spd = t_p50 / max(1e-9, e_p50)

        row = {
            "revision_rate_pct": int(round(rate * 100)),
            "n_revisions": n_revisions,
            "total_writes": n_turns + n_revisions,
            "cross_conv_peers": cross_conv_peers,
            "rect_count": sb["rect_count"],
            "tinv_postings": tinv_post,
            "es_postings": es_post,
            "F_w": round(fw, 3),
            "posting_reduction_pct": round(post_red, 1),
            "global_top5_drift_pct": round(glob_top5_drift * 100.0, 1),
            "global_top1_flip_pct": round(glob_top1_flip * 100.0, 1),
            "append_ctrl_drift_pct": round(ctrl_top5_drift * 100.0, 1),
            "append_ctrl_top1_pct": round(ctrl_top1_flip * 100.0, 1),
            "chronolsm_top5_drift_pct": round(es_top5_drift * 100.0, 1),
            "chronolsm_top1_flip_pct": round(es_top1_flip * 100.0, 1),
            "tinv_early_p50_ms": round(t_p50, 3),
            "es_zero_p50_ms": round(e_p50, 3),
            "speedup": round(spd, 2),
            "exact_agreement": round(exact_hits / n_queries, 4),
            "max_score_diff": max_err,
        }
        rows_out.append(row)
        print(
            f"[Exp4] LoCoMo rev={row['revision_rate_pct']:2d}%: F_w={fw:.3f}, post_red={post_red:.1f}%, "
            f"GlobDrift={row['global_top5_drift_pct']:.1f}% (Top1={row['global_top1_flip_pct']:.1f}%), "
            f"AppendCtrl={row['append_ctrl_drift_pct']:.1f}% (Top1={row['append_ctrl_top1_pct']:.1f}%), "
            f"ChronoDrift=0.0%, TInv-Early={t_p50:.3f}ms, ES-Zero={e_p50:.3f}ms, spd={spd:.2f}x",
            flush=True,
        )

        # 5. At 50% revision rate, evaluate 4 Revision-Targeted Query Classes (50 queries each)
        if int(round(rate * 100)) == 50:
            tgt_rng = random.Random(84950)
            valid_revs = [r for r in injected_revs if len(set(tokenize(r[3]))) >= 2]
            class_defs = [
                ("historical", "Historical (pre-rev $t$)"),
                ("inside", "Inside ($[v_s, v_e)$)"),
                ("boundary", "Boundary ($\\{v_s, v_e\\}$)"),
                ("outside", "Outside ($v < v_s \\lor v > v_e$)"),
            ]
            n_tgt = 50
            for ckey, clabel in class_defs:
                sampled = tgt_rng.sample(valid_revs, k=n_tgt)
                c_tinv_ms: List[float] = []
                c_es_ms: List[float] = []
                c_exact_hits = 0
                c_stats_hits = 0
                c_max_err = 0.0
                c_vis_revs: List[int] = []
                c_topk_revs: List[int] = []
                c_prs: List[int] = []
                c_pes: List[int] = []
                c_rchks: List[int] = []

                for qi, (ci, _ek, orig_txt, rev_txt, vf_orig, vf_rev, vt_rev, tx_rev, _rev_eid) in enumerate(sampled):
                    tenant = f"c{ci}"
                    toks = sorted(set(tokenize(orig_txt if ckey in ("historical", "outside") else rev_txt)))
                    if len(toks) < 2:
                        toks = sorted(set(tokenize(rev_txt)))
                    q_toks = tgt_rng.sample(toks, k=min(2, len(toks)))
                    q = " ".join(q_toks)

                    if ckey == "historical":
                        vq = vf_rev + 1.0
                        tq = tx_rev - 0.5
                    elif ckey == "inside":
                        vq = vf_rev + 1.0
                        tq = final_tq
                    elif ckey == "boundary":
                        vq = vf_rev if (qi % 2 == 0) else vt_rev
                        tq = final_tq
                    else:  # outside
                        vq = (vf_orig + 0.5) if (qi % 2 == 0) else (vt_rev + 1.0)
                        tq = final_tq

                    if qi % 2 == 0:
                        t0 = time.perf_counter()
                        rt = tinv_early.recall(tenant, q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                        c_tinv_ms.append((time.perf_counter() - t0) * 1000.0)
                        t0 = time.perf_counter()
                        re_ = es.recall(tenant, q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                        c_es_ms.append((time.perf_counter() - t0) * 1000.0)
                    else:
                        t0 = time.perf_counter()
                        re_ = es.recall(tenant, q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                        c_es_ms.append((time.perf_counter() - t0) * 1000.0)
                        t0 = time.perf_counter()
                        rt = tinv_early.recall(tenant, q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                        c_tinv_ms.append((time.perf_counter() - t0) * 1000.0)

                    # Oracle verification (recall_oracle + snapshot_stats)
                    ro = es.recall_oracle(tenant, q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    ok_t, err_t = _check_exact_agreement(rt, re_)
                    ok_o, err_o = _check_exact_agreement([(ev.eid, sc) for ev, sc in ro], re_)
                    err_q = max(err_t, err_o)
                    if ok_t and ok_o and err_q < 1e-12:
                        c_exact_hits += 1
                    if err_q > c_max_err:
                        c_max_err = err_q

                    # Oracle snapshot_stats verification
                    vis_eids = es.visible_eids_at(tenant, vq, tq)
                    vis_docs = [es._evidence[eid] for eid in vis_eids if eid in es._evidence]
                    o_n = len(vis_docs)
                    o_avgdl = ((sum(d.dl for d in vis_docs) / o_n) or 1.0) if o_n else 1.0
                    q_terms_sorted = sorted(set(tokenize(q)))
                    o_df: Dict[str, int] = {}
                    for t in q_terms_sorted:
                        cnt = sum(1 for d in vis_docs if t in d.term_counts)
                        if cnt > 0:
                            o_df[t] = cnt
                    s_n, s_avgdl, s_df = es.snapshot_stats(tenant, q_terms_sorted, vq, tq)
                    if s_n == o_n and abs(s_avgdl - o_avgdl) < 1e-12 and s_df == o_df:
                        c_stats_hits += 1

                    # Revision visibility & top-k revision counts + work counters
                    rev_set = rev_eids_by_tenant[tenant]
                    c_vis_revs.append(sum(1 for eid in vis_eids if eid in rev_set))
                    c_topk_revs.append(sum(1 for ev, _ in re_ if ev.eid in rev_set))
                    _, pr, pe, rc, _ = _count_work_matched(tinv, es, tenant, q, vq, tq)
                    c_prs.append(pr)
                    c_pes.append(pe)
                    c_rchks.append(rc)

                assert c_exact_hits == n_tgt, f"Exp4 targeted {ckey}: exact {c_exact_hits}/{n_tgt}"
                assert c_stats_hits == n_tgt, f"Exp4 targeted {ckey}: stats {c_stats_hits}/{n_tgt}"
                assert c_max_err < 1e-12, f"Exp4 targeted {ckey}: max_err={c_max_err}"

                ct_p50 = percentile(c_tinv_ms, 50)
                ce_p50 = percentile(c_es_ms, 50)
                c_spd = ct_p50 / max(1e-9, ce_p50)
                crow = {
                    "key": ckey,
                    "label": clabel,
                    "n_queries": n_tgt,
                    "avg_visible_revs": round(statistics.mean(c_vis_revs), 2),
                    "avg_topk_revs": round(statistics.mean(c_topk_revs), 2),
                    "exact_agreement": round(c_exact_hits / n_tgt, 4),
                    "max_score_diff": c_max_err,
                    "stats_agreement": round(c_stats_hits / n_tgt, 4),
                    "tinv_early_p50_ms": round(ct_p50, 3),
                    "es_zero_p50_ms": round(ce_p50, 3),
                    "speedup": round(c_spd, 2),
                    "avg_pr": round(statistics.mean(c_prs), 1),
                    "avg_pe": round(statistics.mean(c_pes), 1),
                    "avg_rchk": round(statistics.mean(c_rchks), 1),
                }
                targeted_classes_out.append(crow)
                print(
                    f"[Exp4-Targeted] {ckey:10s}: vis_revs={crow['avg_visible_revs']:.2f}, "
                    f"topk_revs={crow['avg_topk_revs']:.2f}, TInv={ct_p50:.3f}ms, ES={ce_p50:.3f}ms, "
                    f"spd={c_spd:.2f}x, Pr={crow['avg_pr']:.0f}, Pe={crow['avg_pe']:.0f}, Rchk={crow['avg_rchk']:.0f}",
                    flush=True,
                )

        del es, tinv, tinv_early
        gc.collect()

    return {
        "dataset": "LoCoMo-10",
        "n_conversations": len(data),
        "n_turns": n_turns,
        "n_queries": n_queries,
        "cross_conv_peers": total_cross_conv_peers,
        "rows": rows_out,
        "targeted_classes": targeted_classes_out,
    }


# ---------------------------------------------------------------------------
# Exp 5: Cumulative Break-Even Replay (0 -> 8,000 queries) & System Cost Table
# ---------------------------------------------------------------------------


def run_exp5_breakeven_and_system_cost(words: List[str], cdf: List[float]) -> dict:
    """Part A: 30K docs, 300 warmup -> 8,000 eval queries cumulative replay.
    Part B: 50K docs disk WAL=False vs WAL=True bulk load, sustained write, mixed serial 1000 ops,
            cold restart recovery, and manifest size scaling across 500/1000/2500/5000 entities.
    """
    # --- Part A: Actual Cumulative Break-Even Replay (0 -> 8,000 queries) ---
    n_docs_a = 30000
    n_ent_a = 1500
    n_warmup = 300
    n_eval = 8000
    checkpoints = (500, 1000, 2000, 4000, 8000)

    rng = random.Random(85001)
    store = ChronoSnapshotStore(
        block_size=256,
        posting_block_size=128,
        cold_page_size=64,
        df_promote_threshold=32,
        adaptive_budget_events=0,
    )
    for i in range(n_docs_a):
        ek = f"ent_{i % n_ent_a}"
        txt = sample_zipf_doc(rng, words, cdf, 10, 18)
        vf = float(1 + (i % 3000))
        vt = vf + float(rng.randint(80, 600)) if (i % 10 < 3) else INF
        tx = float(1000 + i)
        store.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)

    hot_terms = rng.sample(words[15:350], k=60)

    def _gen_q() -> Tuple[List[str], float, float]:
        if rng.random() < 0.85:
            terms = rng.sample(hot_terms, k=2)
        else:
            terms = rng.sample(words[20:2000], k=2)
        vq = float(rng.randint(10, 2900))
        tq = float(1000 + rng.randint(int(n_docs_a * 0.2), int(n_docs_a * 0.85)))
        return terms, vq, tq

    warmup_qs = [_gen_q() for _ in range(n_warmup)]
    eval_qs = [_gen_q() for _ in range(n_eval)]

    # Warmup and freeze telemetry strictly (zero eval leakage!)
    for terms, vq, tq in warmup_qs:
        store.snapshot_stats("t0", terms, vq, tq)
    warmup_q_freq = dict(store._term_q_freq["t0"])
    warmup_s_freq = dict(store._term_stats_freq["t0"])
    assert sum(warmup_q_freq.values()) == 2 * n_warmup

    policy_defs = {
        "zero_budget": ("Zero-Budget (0)", 0),
        "frequency_100k": ("Frequency (100K)", 100000),
        "adaptive_100k": ("Adaptive (100K)", 100000),
        "frequency_300k": ("Frequency (300K)", 300000),
        "adaptive_300k": ("Adaptive (300K)", 300000),
    }
    orderings = [
        ("forward", ["zero_budget", "frequency_100k", "adaptive_100k", "frequency_300k", "adaptive_300k"]),
        ("reverse", ["zero_budget", "adaptive_300k", "frequency_300k", "adaptive_100k", "frequency_100k"]),
    ]

    per_order_results: Dict[str, Dict[str, dict]] = {"forward": {}, "reverse": {}}

    for order_name, pkeys in orderings:
        zero_cum_curve: List[float] = []
        ref_answers: List[Tuple[int, float, Dict[str, int]]] = []
        for pkey in pkeys:
            plabel, budget = policy_defs[pkey]
            # Reset promoted indexes and restore frozen warmup telemetry
            store._stat_DF["t0"].clear()
            store._term_q_freq["t0"].clear()
            store._term_q_freq["t0"].update(warmup_q_freq)
            store._term_stats_freq["t0"].clear()
            store._term_stats_freq["t0"].update(warmup_s_freq)
            store.adaptive_budget_events = budget

            t_prep0 = time.perf_counter()
            if pkey == "zero_budget":
                promoted = 0
                actual_ev = 0
            elif pkey.startswith("frequency"):
                info = _rebalance_frequency_policy(store, "t0", budget)
                promoted = info["promoted"]
                actual_ev = info["events_used"]
            else:
                info = store.rebalance_adaptive_index("t0", budget_events=budget)
                promoted = info["promoted"]
                actual_ev = info["events_used"]
            prep_ms = (time.perf_counter() - t_prep0) * 1000.0
            assert actual_ev <= budget, f"Exp5A {order_name}/{pkey}: {actual_ev} > {budget}"

            cum_ms = prep_ms
            cum_curve: List[float] = []
            cum_at: Dict[str, float] = {}
            exact_ok = 0

            for qi, (terms, vq, tq) in enumerate(eval_qs, 1):
                t0 = time.perf_counter()
                ans = store.snapshot_stats("t0", terms, vq, tq)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                cum_ms += dt_ms
                cum_curve.append(cum_ms)

                if pkey == "zero_budget":
                    zero_cum_curve.append(cum_ms)
                    ref_answers.append(ans)
                    exact_ok += 1
                else:
                    if ans == ref_answers[qi - 1]:
                        exact_ok += 1

                if qi in checkpoints:
                    cum_at[str(qi)] = round(cum_ms, 1)

            assert exact_ok == n_eval, f"Exp5A {order_name}/{pkey}: exact {exact_ok}/{n_eval}"

            if pkey == "zero_budget":
                first_be: Optional[int] = 0
                sust_be: Optional[int] = 0
            else:
                first_be = None
                for i in range(n_eval):
                    if cum_curve[i] <= zero_cum_curve[i]:
                        first_be = i + 1
                        break
                if cum_curve[-1] > zero_cum_curve[-1]:
                    sust_be = None
                else:
                    idx = n_eval - 1
                    while idx >= 0 and cum_curve[idx] <= zero_cum_curve[idx]:
                        idx -= 1
                    sust_be = idx + 2

            per_order_results[order_name][pkey] = {
                "promoted_terms": promoted,
                "actual_df_events": actual_ev,
                "prep_ms": round(prep_ms, 2),
                "cum_ms": cum_at,
                "q8k_ms": round(cum_curve[-1], 1),
                "first_breakeven_q": first_be,
                "sustained_breakeven_q": sust_be,
                "exact_agreement": round(exact_ok / n_eval, 4),
            }
            print(
                f"[Exp5A-{order_name:7s}] {pkey:15s}: prom={promoted:3d} ev={actual_ev:>7,d} "
                f"prep={prep_ms:6.1f}ms Q8K={cum_curve[-1]:6.1f}ms "
                f"firstBE={first_be} sustBE={sust_be}",
                flush=True,
            )
        del ref_answers, zero_cum_curve
        gc.collect()

    breakeven_rows: List[dict] = []
    for pkey in ("zero_budget", "frequency_100k", "adaptive_100k", "frequency_300k", "adaptive_300k"):
        plabel, budget = policy_defs[pkey]
        fwd = per_order_results["forward"][pkey]
        rev = per_order_results["reverse"][pkey]
        mean_q8k = round((fwd["q8k_ms"] + rev["q8k_ms"]) / 2.0, 1)
        mean_prep = round((fwd["prep_ms"] + rev["prep_ms"]) / 2.0, 2)
        sust_vals = [v for v in (fwd["sustained_breakeven_q"], rev["sustained_breakeven_q"]) if v is not None]
        if pkey == "zero_budget":
            sust_min: Optional[int] = 0
            sust_max: Optional[int] = 0
        elif len(sust_vals) == 2:
            sust_min = min(sust_vals)
            sust_max = max(sust_vals)
        else:
            sust_min = None
            sust_max = None

        row = {
            "key": pkey,
            "label": plabel,
            "budget_events": budget,
            "promoted_terms": fwd["promoted_terms"],
            "actual_df_events": fwd["actual_df_events"],
            "forward_prep_ms": fwd["prep_ms"],
            "reverse_prep_ms": rev["prep_ms"],
            "mean_prep_ms": mean_prep,
            "forward_q8k_ms": fwd["q8k_ms"],
            "reverse_q8k_ms": rev["q8k_ms"],
            "mean_q8k_ms": mean_q8k,
            "forward_cum_ms": fwd["cum_ms"],
            "reverse_cum_ms": rev["cum_ms"],
            "forward_first_breakeven_q": fwd["first_breakeven_q"],
            "reverse_first_breakeven_q": rev["first_breakeven_q"],
            "forward_sustained_breakeven_q": fwd["sustained_breakeven_q"],
            "reverse_sustained_breakeven_q": rev["sustained_breakeven_q"],
            "sustained_breakeven_min": sust_min,
            "sustained_breakeven_max": sust_max,
            "exact_agreement": round((fwd["exact_agreement"] + rev["exact_agreement"]) / 2.0, 4),
        }
        breakeven_rows.append(row)

    del store
    gc.collect()

    # --- Part B: System Cost Table (50K docs, sync_wal=False & True) ---
    n_docs_b = 50000
    n_ent_b = 2500
    n_sustained = 500
    n_mixed = 1000

    # Pre-generate 50K docs + 500 sustained writes + mixed workload ops deterministically
    sys_rng = random.Random(85002)
    base_docs = [
        (
            f"ent_{i % n_ent_b}",
            sample_zipf_doc(sys_rng, words, cdf, 10, 18),
            float(1 + (i % 4000)),
            (float(1 + (i % 4000)) + float(sys_rng.randint(80, 600))) if (i % 10 < 3) else INF,
            float(1000 + i),
        )
        for i in range(n_docs_b)
    ]
    sustained_docs = [
        (
            f"ent_{(n_docs_b + j) % n_ent_b}",
            sample_zipf_doc(sys_rng, words, cdf, 10, 18),
            float(1 + ((n_docs_b + j) % 4000)),
            INF,
            float(1000 + n_docs_b + j),
        )
        for j in range(n_sustained)
    ]
    # Mixed 1,000 ops: 900 reads, 90 writes, 10 erases
    mixed_types = ["read"] * 900 + ["write"] * 90 + ["erase"] * 10
    sys_rng.shuffle(mixed_types)
    mixed_queries = [
        (
            " ".join(sys_rng.sample(words[20:1500], k=2)),
            float(sys_rng.randint(10, 3900)),
            float(1000 + sys_rng.randint(10000, 45000)),
        )
        for _ in range(900)
    ]
    mixed_writes = [
        (
            f"ent_{(n_docs_b + n_sustained + j) % n_ent_b}",
            sample_zipf_doc(sys_rng, words, cdf, 10, 18),
            float(1 + ((n_docs_b + n_sustained + j) % 4000)),
            INF,
            float(1000 + n_docs_b + n_sustained + j),
        )
        for j in range(90)
    ]

    wal_modes_out: List[dict] = []
    for sync_flag in (False, True):
        with tempfile.TemporaryDirectory(prefix=f"chronolsm_r8_wal_{int(sync_flag)}_") as td:
            st = ChronoSnapshotStore(
                block_size=256,
                posting_block_size=128,
                cold_page_size=64,
                df_promote_threshold=32,
                adaptive_budget_events=0,
                data_dir=td,
                sync_wal=sync_flag,
            )
            t0 = time.perf_counter()
            eids: List[int] = []
            for ek, txt, vf, vt, tx in base_docs:
                ev = st.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
                eids.append(ev.eid)
            bulk_load_s = time.perf_counter() - t0

            # Sustained write P50/P99
            sus_ms: List[float] = []
            for ek, txt, vf, vt, tx in sustained_docs:
                t0 = time.perf_counter()
                ev = st.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
                sus_ms.append((time.perf_counter() - t0) * 1000.0)
                eids.append(ev.eid)

            # Checkpoint before mixed workload & cold restart test
            t_ck0 = time.perf_counter()
            st.checkpoint()
            ckpt_s = time.perf_counter() - t_ck0

            # Mixed serial workload (90% read / 9% write / 1% erase, 1,000 ops)
            erase_victims = random.Random(85003).sample(eids[:40000], k=10)
            r_i = w_i = e_i = 0
            all_mixed_ms: List[float] = []
            read_ms: List[float] = []
            write_ms: List[float] = []
            erase_ms: List[float] = []
            for op in mixed_types:
                if op == "read":
                    q, vq, tq = mixed_queries[r_i]
                    r_i += 1
                    t0 = time.perf_counter()
                    st.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    dt = (time.perf_counter() - t0) * 1000.0
                    read_ms.append(dt)
                elif op == "write":
                    ek, txt, vf, vt, tx = mixed_writes[w_i]
                    w_i += 1
                    t0 = time.perf_counter()
                    st.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
                    dt = (time.perf_counter() - t0) * 1000.0
                    write_ms.append(dt)
                else:
                    vid = erase_victims[e_i]
                    e_i += 1
                    t0 = time.perf_counter()
                    st.erase("t0", vid, mode="purge_all")
                    dt = (time.perf_counter() - t0) * 1000.0
                    erase_ms.append(dt)
                all_mixed_ms.append(dt)

            # Final checkpoint & cold restart recovery time
            st.checkpoint()
            st.close()
            del st
            gc.collect()

            t_rec0 = time.perf_counter()
            st_rec = ChronoSnapshotStore(
                block_size=256,
                posting_block_size=128,
                cold_page_size=64,
                df_promote_threshold=32,
                adaptive_budget_events=0,
                data_dir=td,
                sync_wal=sync_flag,
            )
            recovery_s = time.perf_counter() - t_rec0
            assert len(st_rec._evidence) == n_docs_b + n_sustained + 90 - 10
            st_rec.close()
            del st_rec
            gc.collect()

            row = {
                "sync_wal": sync_flag,
                "label": "\\texttt{sync\\_wal=True}" if sync_flag else "\\texttt{sync\\_wal=False}",
                "bulk_load_s": round(bulk_load_s, 3),
                "bulk_load_docs_s": round(n_docs_b / bulk_load_s, 1),
                "checkpoint_s": round(ckpt_s, 3),
                "sustained_write_p50_ms": round(percentile(sus_ms, 50), 3),
                "sustained_write_p99_ms": round(percentile(sus_ms, 99), 3),
                "mixed_all_p50_ms": round(percentile(all_mixed_ms, 50), 3),
                "mixed_all_p99_ms": round(percentile(all_mixed_ms, 99), 3),
                "mixed_read_p50_ms": round(percentile(read_ms, 50), 3),
                "mixed_read_p99_ms": round(percentile(read_ms, 99), 3),
                "mixed_write_p50_ms": round(percentile(write_ms, 50), 3),
                "mixed_write_p99_ms": round(percentile(write_ms, 99), 3),
                "mixed_erase_n": len(erase_ms),
                "mixed_erase_median_ms": round(statistics.median(erase_ms), 3),
                "mixed_erase_max_ms": round(max(erase_ms), 3),
                "post_checkpoint_reopen_s": round(recovery_s, 3),
            }
            wal_modes_out.append(row)
            print(
                f"[Exp5B] sync_wal={str(sync_flag):5s}: load={bulk_load_s:.2f}s ({row['bulk_load_docs_s']:.0f} docs/s), "
                f"sus_w P50/99={row['sustained_write_p50_ms']:.3f}/{row['sustained_write_p99_ms']:.3f}ms, "
                f"mixed P50/99={row['mixed_all_p50_ms']:.3f}/{row['mixed_all_p99_ms']:.3f}ms "
                f"(R={row['mixed_read_p50_ms']:.3f}, W={row['mixed_write_p50_ms']:.3f}, "
                f"E med/max={row['mixed_erase_median_ms']:.3f}/{row['mixed_erase_max_ms']:.3f}ms n={len(erase_ms)}), "
                f"reopen={recovery_s:.2f}s",
                flush=True,
            )

    # --- 3-State Disk Erase Breakdown at 50K docs (sync_wal=True, 5 trials each) ---
    erase_3state_out: List[dict] = []
    n_erase_trials = 5
    with tempfile.TemporaryDirectory(prefix="chronolsm_r9_erase3_") as td:
        st_e = ChronoSnapshotStore(
            block_size=256,
            posting_block_size=128,
            cold_page_size=64,
            df_promote_threshold=32,
            adaptive_budget_events=0,
            data_dir=td,
            sync_wal=True,
        )
        eids_e: List[int] = []
        for ek, txt, vf, vt, tx in base_docs:
            ev = st_e.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
            eids_e.append(ev.eid)
        st_e.checkpoint()

        e_rng = random.Random(85009)
        victim_pool = e_rng.sample(eids_e[:40000], k=n_erase_trials * 3)
        v_cursor = 0
        extra_tx = float(1000 + n_docs_b + 1000)

        state_defs = [
            ("clean_checkpoint", "Clean Checkpoint"),
            ("pending_staged", "Pending Staged (200 writes)"),
            ("dirty_rects", "Dirty Rectangles (Retroactive)"),
        ]
        for skey, slabel in state_defs:
            t_ms_list: List[float] = []
            pages_list: List[int] = []
            pbytes_list: List[int] = []
            rbytes_list: List[int] = []
            mbytes_list: List[int] = []
            tbytes_list: List[int] = []

            for tr in range(n_erase_trials):
                st_e.checkpoint()
                if skey == "pending_staged":
                    for j in range(200):
                        txt_s = sample_zipf_doc(e_rng, words, cdf, 10, 18)
                        st_e.write(
                            "t0",
                            f"staged_{tr}_{j}",
                            txt_s,
                            valid_from=1.0,
                            valid_to=INF,
                            tx_time=extra_tx,
                        )
                        extra_tx += 1.0
                elif skey == "dirty_rects":
                    txt_d = sample_zipf_doc(e_rng, words, cdf, 10, 18)
                    st_e.write(
                        "t0",
                        f"ent_{tr}",
                        txt_d,
                        valid_from=50.0,
                        valid_to=150.0,
                        tx_time=extra_tx,
                    )
                    extra_tx += 1.0

                vid = victim_pool[v_cursor]
                v_cursor += 1
                before_rects_file = st_e._rects_file
                before_page_files = dict(st_e._cold._page_files)

                t0 = time.perf_counter()
                stats = st_e.erase("t0", vid, mode="purge_all")
                dt_ms = (time.perf_counter() - t0) * 1000.0

                m_bytes = (Path(td) / "manifest.json").stat().st_size
                r_bytes = (
                    (Path(td) / st_e._rects_file).stat().st_size
                    if (st_e._rects_file != before_rects_file and st_e._rects_file)
                    else 0
                )
                p_bytes = 0
                pages_dir = st_e._cold.pages_dir
                assert pages_dir is not None
                for pid, fname in st_e._cold._page_files.items():
                    if before_page_files.get(pid) != fname:
                        p_bytes += (pages_dir / fname).stat().st_size

                if skey == "clean_checkpoint":
                    assert r_bytes == 0, f"Clean Checkpoint should not rewrite rects, got {r_bytes}B"
                    assert stats["pages_rewritten"] == 1, f"Expected 1 page rewritten, got {stats['pages_rewritten']}"
                else:
                    assert r_bytes > 0, f"{skey} should rewrite rects, got 0B"

                t_ms_list.append(dt_ms)
                pages_list.append(int(stats["pages_rewritten"]))
                pbytes_list.append(p_bytes)
                rbytes_list.append(r_bytes)
                mbytes_list.append(m_bytes)
                tbytes_list.append(p_bytes + r_bytes + m_bytes)

            erow = {
                "key": skey,
                "label": slabel,
                "n_trials": n_erase_trials,
                "median_ms": round(statistics.median(t_ms_list), 3),
                "pages_rewritten": int(round(statistics.median(pages_list))),
                "page_bytes": int(round(statistics.median(pbytes_list))),
                "rects_bytes": int(round(statistics.median(rbytes_list))),
                "manifest_bytes": int(round(statistics.median(mbytes_list))),
                "total_bytes": int(round(statistics.median(tbytes_list))),
            }
            erase_3state_out.append(erow)
            print(
                f"[Exp5B-Erase3] {skey:16s}: med={erow['median_ms']:.2f}ms, "
                f"pages={erow['pages_rewritten']}, page={erow['page_bytes']:,}B, "
                f"rects={erow['rects_bytes']:,}B, manifest={erow['manifest_bytes']:,}B, "
                f"total={erow['total_bytes']:,}B",
                flush=True,
            )

        st_e.close()
        del st_e
        gc.collect()

    # --- Manifest Size Scaling across 500, 1000, 2500, 5000 entities (fixed 50K docs) ---
    manifest_scaling: List[dict] = []
    for n_ent_m in (500, 1000, 2500, 5000):
        with tempfile.TemporaryDirectory(prefix=f"chronolsm_r8_man_{n_ent_m}_") as td:
            st = ChronoSnapshotStore(
                block_size=256,
                posting_block_size=128,
                cold_page_size=64,
                df_promote_threshold=32,
                adaptive_budget_events=0,
                data_dir=td,
                sync_wal=False,
            )
            for idx_d, (_, txt, vf, vt, tx) in enumerate(base_docs):
                st.write("t0", f"ent_{idx_d % n_ent_m}", txt, valid_from=vf, valid_to=vt, tx_time=tx)
            st.checkpoint()
            m_path = Path(td) / "manifest.json"
            m_bytes = m_path.stat().st_size
            rf_bytes = (Path(td) / st._rects_file).stat().st_size if st._rects_file else 0
            n_pages = len(st._cold._page_files)
            n_wms = len(st._entity_watermarks)
            st.close()
            del st
            gc.collect()

            manifest_scaling.append(
                {
                    "n_entities": n_ent_m,
                    "n_docs": n_docs_b,
                    "manifest_bytes": m_bytes,
                    "manifest_kib": round(m_bytes / 1024.0, 2),
                    "rects_file_kib": round(rf_bytes / 1024.0, 2),
                    "n_cold_pages": n_pages,
                    "n_watermarks": n_wms,
                }
            )
            print(
                f"[Exp5B-Manifest] entities={n_ent_m:4d}: manifest={m_bytes:,}B ({m_bytes/1024.0:.2f} KiB), "
                f"rects={rf_bytes/1024.0:.1f} KiB, pages={n_pages}, watermarks={n_wms}",
                flush=True,
            )

    return {
        "part_a_breakeven": {
            "n_docs": n_docs_a,
            "n_entities": n_ent_a,
            "n_warmup": n_warmup,
            "n_eval": n_eval,
            "checkpoints": list(checkpoints),
            "rows": breakeven_rows,
        },
        "part_b_system_cost": {
            "n_docs": n_docs_b,
            "n_entities": n_ent_b,
            "n_sustained_writes": n_sustained,
            "n_mixed_ops": n_mixed,
            "wal_modes": wal_modes_out,
            "erase_3state_breakdown": erase_3state_out,
            "manifest_scaling": manifest_scaling,
        },
    }


# ---------------------------------------------------------------------------
# Deterministic LaTeX Generators (paper/generated_r8_tables.tex & numbers.tex)
# ---------------------------------------------------------------------------


def _fmt_int(v: int) -> str:
    return f"{int(v):,}".replace(",", "{,}")


def _fmt_be_q(q: Optional[int], is_zero: bool = False) -> str:
    if is_zero:
        return "---"
    if q is None:
        return "$>8{,}000$"
    return _fmt_int(q)


def _fmt_be_range(q_min: Optional[int], q_max: Optional[int], is_zero: bool = False) -> str:
    if is_zero:
        return "---"
    if q_min is None or q_max is None:
        return "$>8{,}000$"
    return f"[{_fmt_int(q_min)}, {_fmt_int(q_max)}]"


def generate_r8_tables(results: dict, out_path: Path) -> None:
    meta = results["metadata"]
    e1 = results["exp1_fragmentation_law"]
    e2 = results["exp2_split_delta_ablation"]
    e3a = results["exp3_attribution_and_crossover"]["part_a_2x2"]
    e3b = results["exp3_attribution_and_crossover"]["part_b_crossover_sweep"]
    e4 = results["exp4_locomo_revisions"]
    e5a = results["exp5_breakeven_and_system_cost"]["part_a_breakeven"]
    e5b = results["exp5_breakeven_and_system_cost"]["part_b_system_cost"]

    # Dynamic exact-agreement computations (zero hardcoded 100.0% strings)
    e1_agree_pct = min(g["exact_agreement"] for g in e1["groups"]) * 100.0
    e2_agree_pct = e2["exact_stat_agreement"] * 100.0
    e3_agree_pct = min(
        min(c["exact_agreement"] for c in e3a["cells"]),
        min(r["exact_agreement"] for r in e3b["regimes"]),
    ) * 100.0
    e4_main_agree_pct = min(r["exact_agreement"] for r in e4["rows"]) * 100.0
    e4_tgt_agree_pct = min(c["exact_agreement"] for c in e4["targeted_classes"]) * 100.0
    e4_tgt_stats_pct = min(c["stats_agreement"] for c in e4["targeted_classes"]) * 100.0
    e5a_agree_pct = min(r["exact_agreement"] for r in e5a["rows"]) * 100.0

    lines: List[str] = [
        "% AUTO-GENERATED by bench/run_r8_high_score_study.py from bench/r8_high_score_results.json",
        f"% Timestamp (UTC): {meta['timestamp_utc']}",
        f"% snapshot_engine.py SHA256: {meta['snapshot_engine_sha256']}",
        "% DO NOT EDIT MANUALLY -- regenerate via: PYTHONHASHSEED=0 python3 -B bench/run_r8_high_score_study.py --regen-only",
        "",
    ]

    # Table 1: Exp 1 — Term-Weighted Fragmentation Law (F_w) & Linear Bound
    lines.extend([
        "\\newcommand{\\TableREightFragLaw}{%",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Term-weighted fragmentation law ($F_w = P_{{\\text{{rect}}}}/P_{{\\text{{shared}}}} = \\mathbb{{E}}[R] + \\text{{Cov}}(U,R)/\\mathbb{{E}}[U]$) and linear rectangle bound ($\\max \\Delta R = {e1['max_rects_per_write']}$, $R(n)/n = {e1['R_over_n']:.3f} \\le 3$) at $20\\text{{K}}$ docs ($1{{,}}000$ entities, $p_{{\\text{{fin}}}}{{=}}0.5$, identical $R={_fmt_int(e1['total_rects'])}$, $\\mathbb{{E}}[U]={e1['mean_U']:.2f}$, $\\mathbb{{E}}[R]={e1['mean_R']:.3f}$, threshold $\\text{{Cov}}^* = (3-\\mathbb{{E}}[R])\\mathbb{{E}}[U] = {e1['cov_threshold']:.2f}$; {e1['n_queries']} paired rotated queries, {e1_agree_pct:.1f}\\% exact top-$10$ agreement).}}",
        "\\label{tab:r8_frag_law}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrrrrr@{}}",
        "\\toprule",
        "Doc-Length Correlation & $P_{\\text{rect}}$ & $P_{\\text{shared}}$ & $\\text{Cov}(U,R)$ & $F_w$ & Theo.\\ $1{-}1/F_w$ & Actual Saving & TInv-Early P50 & ES-Zero P50 & Speedup \\\\",
        " & (Slots) & (Slots) & (Pop.) & ($P_{\\text{rect}}/P_{\\text{shared}}$) & (\\%) & (\\%) & (ms) & (ms) & (TInv/ES) \\\\",
        "\\midrule",
    ])
    for g in e1["groups"]:
        lines.append(
            f"{g['label']} & {_fmt_int(g['P_rect'])} & {_fmt_int(g['P_shared'])} & "
            f"{g['cov_U_R']:+.2f} & {g['F_w']:.3f} & {g['theoretical_saving_pct']:.2f}\\% & "
            f"{g['actual_saving_pct']:.2f}\\% & {g['tinv_early_p50_ms']:.3f} & "
            f"{g['es_zero_p50_ms']:.3f} & \\textbf{{{g['speedup']:.2f}$\\times$}} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "}",
        "",
    ])

    # Table 2: Exp 2 — Compact 2-Corner Split Delta Ablation
    n2 = e2["naive"]
    c2 = e2["compact"]
    lines.extend([
        "\\newcommand{\\TableREightSplitDelta}{%",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Isolated statistical-maintenance microbenchmark ($N + \\text{{DL}} + \\text{{top-}}{e2['promoted_df_terms']}\\text{{ DF}}$) comparing Naive Rectangle Update vs.\\ Compact 2-Corner Split Delta at $20\\text{{K}}$ docs ($1{{,}}000$ entities, $p_{{\\text{{fin}}}}{{=}}0.5$; {e2_agree_pct:.1f}\\% exact stat equivalence across all $202$ dominance indexes).}}",
        "\\label{tab:r8_split_delta}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrr@{}}",
        "\\toprule",
        "Update Algorithm & Total Events & Avg / Write & Max / Write & $N$-Only Events & Write Wall & 1st Query \\\\",
        " & ($N$+DL+200 DF) & (Events) & (Events) & (Events) & (ms) & (ms) \\\\",
        "\\midrule",
        f"Naive Rect Update & {_fmt_int(n2['total_events_all'])} & {n2['avg_events_per_write_all']:.2f} & {_fmt_int(n2['max_events_per_write_all'])} & {_fmt_int(n2['total_events_N'])} & {n2['write_wall_ms']:.1f} & {n2['first_query_ms']:.3f} \\\\",
        f"\\textbf{{Compact 2-Corner Delta}} & \\textbf{{{_fmt_int(c2['total_events_all'])}}} & \\textbf{{{c2['avg_events_per_write_all']:.2f}}} & \\textbf{{{_fmt_int(c2['max_events_per_write_all'])}}} & \\textbf{{{_fmt_int(c2['total_events_N'])}}} & \\textbf{{{c2['write_wall_ms']:.1f}}} & \\textbf{{{c2['first_query_ms']:.3f}}} \\\\",
        "\\midrule",
        f"Reduction / Speedup & \\textbf{{-{e2['event_reduction_all_pct']:.1f}\\%}} & --- & --- & \\textbf{{-{e2['event_reduction_N_pct']:.1f}\\%}} & \\textbf{{{e2['write_speedup']:.2f}$\\times$}} & --- \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
        "}",
        "",
    ])

    # Table 3: Exp 3 — 2x2 Reversal Attribution & 5-Regime Unified-Geometry Sweep
    n_seeds_b = len(e3b["seeds"])
    lines.extend([
        "\\newcommand{\\TableREightAttributionAndSweep}{%",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Matched tx-early-termination comparison (\\texttt{{TInv-Early}} vs.\\ \\texttt{{ES-Zero}}, {e3_agree_pct:.1f}\\% exact top-$10$ agreement, max score diff $< 10^{{-12}}$). Top: $2\\times 2$ workload/query attribution matrix at $50\\text{{K}}$ docs ($150$ queries/cell). Bottom: unified-geometry $5$-regime sweep at $30\\text{{K}}$ docs ({n_seeds_b} seeds $\\times$ $150$ queries; \\texttt{{Append-Only}} uses $30{{,}}000$ unique entities while the four version-revision regimes use $1{{,}}500$ entities with shared per-seed document/start/width streams; $M$ denotes cumulative term-level matches across query terms; 5-seed [min, max] ranges shown rather than confidence intervals).}}",
        "\\label{tab:r8_attribution_sweep}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llrrrrrrrr@{}}",
        "\\toprule",
        "\\multicolumn{10}{@{}l}{\\textbf{Part A: $2\\times 2$ Workload $\\times$ Query Attribution Matrix ($50\\text{K}$ docs, $2{,}500$ entities, $150$ queries/cell)}} \\\\",
        "\\midrule",
        "Geometry ($R/n$) & Query Set & TInv P50 & ES P50 & Speedup & Vis.\\ $N$ & Matches & $P_r$ & $P_e$ & $R_{\\text{chk}}$ \\\\",
        " &  & (ms) & (ms) & (TInv/ES) & (Mean) & (Mean) & (Visited) & (Visited) & (Mean) \\\\",
        "\\midrule",
    ])
    for c in e3a["cells"]:
        g_lbl = c["g_label"].replace("\\%", "%").replace("%", "\\%")
        lines.append(
            f"{g_lbl} ({c['rects_per_doc']:.2f}) & {c['q_label']} & {c['tinv_early_p50_ms']:.3f} & "
            f"{c['es_zero_p50_ms']:.3f} & \\textbf{{{c['speedup']:.2f}$\\times$}} & {c['mean_visible_N']:.0f} & "
            f"{c['mean_matches']:.1f} & {c['mean_tinv_postings_visited']:.0f} & "
            f"{c['mean_es_postings_visited']:.0f} & {c['mean_rects_checked']:.0f} \\\\"
        )
    lines.extend([
        "\\midrule",
        f"\\multicolumn{{10}}{{@{{}}l}}{{\\textbf{{Part B: Unified-Geometry 5-Regime Sweep ($30\\text{{K}}$ docs, {n_seeds_b} seeds $\\times$ $150$ queries; shared RNG stream per seed)}}}} \\\\",
        "\\midrule",
        "Regime & $F_w$ (Post.\\ Red.) & TInv P50 & ES P50 & Speedup & 5-Seed Range & $P_r$ & $P_e$ & $R_{\\text{chk}}$ & $M$ \\\\",
        "\\midrule",
    ])
    for r in e3b["regimes"]:
        lines.append(
            f"{r['label']} & {r['F_w_mean']:.2f} ({r['posting_reduction_pct']:.1f}\\%) & "
            f"{r['tinv_early_p50_mean_ms']:.3f} & {r['es_zero_p50_mean_ms']:.3f} & "
            f"\\textbf{{{r['speedup_mean']:.2f}$\\times$}} & "
            f"[{r['speedup_min']:.2f}$\\times$, {r['speedup_max']:.2f}$\\times$] & "
            f"{r['mean_tinv_postings_visited']:.0f} & {r['mean_es_postings_visited']:.0f} & "
            f"{r['mean_rects_checked']:.0f} & {r['mean_matches']:.1f} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "}",
        "",
    ])

    # Table 4: Exp 4 — Semi-Synthetic Bitemporal Corrections over Real LoCoMo-10 + Targeted Classes
    lines.extend([
        "\\newcommand{\\TableREightLoCoMoRevisions}{%",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Semi-synthetic retroactive bitemporal corrections over real \\textsc{{LoCoMo-10}} text ({_fmt_int(e4['n_turns'])} turns across {e4['n_conversations']} conversations, strictly same-conversation peers with {e4['cross_conv_peers']} cross-conversation mixes). Top: revision-rate sweep on {e4['n_queries']} natural QA queries with an equal-volume append-only control ({e4_main_agree_pct:.1f}\\% exact top-$10$ agreement). Bottom: 4 revision-targeted query classes at $50\\%$ rate ($50$ queries/class constructed from target-record terms, distinct from Part~A's natural QA set; {e4_tgt_agree_pct:.1f}\\% exact recall agreement vs.\\ \\texttt{{recall\\_oracle}} and \\texttt{{TInv-Early}}, {e4_tgt_stats_pct:.1f}\\% \\texttt{{snapshot\\_stats}} agreement).}}",
        "\\label{tab:r8_locomo_revisions}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrrrrr@{}}",
        "\\toprule",
        "\\multicolumn{10}{@{}l}{\\textbf{Part A: Revision-Rate Sweep \\& Equal-Volume Append-Only Control}} \\\\",
        "\\midrule",
        "Rev.\\ Rate & $F_w$ & Post.\\ Red. & Global Drift & Append Ctrl & \\sys{} Drift & TInv P50 & ES P50 & Speedup & Revisions \\\\",
        "(\\%) &  & (\\%) & Top-5 / Top-1 & Top-5 / Top-1 & Top-5 / Top-1 & (ms) & (ms) & (TInv/ES) & (Writes) \\\\",
        "\\midrule",
    ])
    for r in e4["rows"]:
        lines.append(
            f"{r['revision_rate_pct']}\\% & {r['F_w']:.3f} & {r['posting_reduction_pct']:.1f}\\% & "
            f"{r['global_top5_drift_pct']:.1f}\\% / {r['global_top1_flip_pct']:.1f}\\% & "
            f"{r['append_ctrl_drift_pct']:.1f}\\% / {r['append_ctrl_top1_pct']:.1f}\\% & "
            f"\\textbf{{{r['chronolsm_top5_drift_pct']:.1f}\\% / {r['chronolsm_top1_flip_pct']:.1f}\\%}} & "
            f"{r['tinv_early_p50_ms']:.3f} & {r['es_zero_p50_ms']:.3f} & "
            f"\\textbf{{{r['speedup']:.2f}$\\times$}} & {_fmt_int(r['n_revisions'])} \\\\"
        )
    lines.extend([
        "\\midrule",
        "\\multicolumn{10}{@{}l}{\\textbf{Part B: Revision-Targeted Query Classes at $50\\%$ Rate ($50$ Queries/Class)}} \\\\",
        "\\midrule",
        "Query Class & Vis.\\ Revs & Top-$k$ Revs & TInv P50 & ES P50 & Speedup & $P_r$ & $P_e$ & $R_{\\text{chk}}$ & Max $\\Delta$Score \\\\",
        "\\midrule",
    ])
    for c in e4["targeted_classes"]:
        lines.append(
            f"{c['label']} & {c['avg_visible_revs']:.2f} & {c['avg_topk_revs']:.2f} & "
            f"{c['tinv_early_p50_ms']:.3f} & {c['es_zero_p50_ms']:.3f} & "
            f"\\textbf{{{c['speedup']:.2f}$\\times$}} & {c['avg_pr']:.0f} & "
            f"{c['avg_pe']:.0f} & {c['avg_rchk']:.0f} & {c['max_score_diff']:.1e} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "}",
        "",
    ])

    # Table 5: Exp 5A — Balanced Forward/Reverse Break-Even Replay (0 -> 8,000 queries)
    lines.extend([
        "\\newcommand{\\TableREightBreakEven}{%",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Balanced Forward/Reverse cumulative wall-time replay ($0 \\to 8{{,}}000$ fresh Zipfian \\texttt{{snapshot\\_stats()}} queries after {e5a['n_warmup']} frozen warmup queries at $30\\text{{K}}$ docs; prep + lazy BIT build + query execution in ms; {e5a_agree_pct:.1f}\\% exact agreement). Both \\texttt{{Frequency}} and \\texttt{{Adaptive}} amortize over $8\\text{{K}}$ queries; Forward/Reverse order sensitivity prevents claiming universal Adaptive superiority.}}",
        "\\label{tab:r8_breakeven}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrrrr@{}}",
        "\\toprule",
        "Policy & Prom. & DF Events & Mean Prep & Fwd 8K & Rev 8K & Mean 8K & First BE & Sustained BE \\\\",
        " & Terms & ($\\le B$) & (ms) & (ms) & (ms) & (ms) & (Fwd / Rev) & ([Min, Max]) \\\\",
        "\\midrule",
    ])
    for r in e5a["rows"]:
        is_z = r["key"] == "zero_budget"
        first_str = "---" if is_z else (
            f"{_fmt_be_q(r['forward_first_breakeven_q'])} / {_fmt_be_q(r['reverse_first_breakeven_q'])}"
        )
        sust_str = _fmt_be_range(r["sustained_breakeven_min"], r["sustained_breakeven_max"], is_zero=is_z)
        lines.append(
            f"{r['label']} & {r['promoted_terms']} & {_fmt_int(r['actual_df_events'])} & "
            f"{r['mean_prep_ms']:.1f} & {r['forward_q8k_ms']:.1f} & {r['reverse_q8k_ms']:.1f} & "
            f"\\textbf{{{r['mean_q8k_ms']:.1f}}} & {first_str} & {sust_str} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "}",
        "",
    ])

    # Table 6: Exp 5B — Mixed Serial System Cost, 3-State Disk Erase Breakdown & Manifest Scaling
    lines.extend([
        "\\newcommand{\\TableREightSystemCost}{%",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{End-to-end persistence and serial mixed-workload cost at $50\\text{{K}}$ docs ($2{{,}}500$ entities, $500$ sustained writes, $1{{,}}000$ serial mixed ops: $90\\%$ read / $9\\%$ write / $1\\%$ erase with $n=10$ erase median/max, and post-checkpoint reopen), 3-state disk erase breakdown (\\texttt{{sync\\_wal=True}}, $5$ trials/state), and \\texttt{{manifest.json}} size scaling.}}",
        "\\label{tab:r8_system_cost}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrrr@{}}",
        "\\toprule",
        "WAL Mode & Bulk Load & Sustained Write & Mixed All & Mixed Read & Mixed Write & Mixed Erase ($n{=}10$) & Post-Ckpt Reopen \\\\",
        " & (s / docs/s) & P50 / P99 (ms) & P50 / P99 (ms) & P50 / P99 (ms) & P50 / P99 (ms) & Med / Max (ms) & (s) \\\\",
        "\\midrule",
    ])
    for w in e5b["wal_modes"]:
        lines.append(
            f"{w['label']} & {w['bulk_load_s']:.2f}s ({_fmt_int(int(round(w['bulk_load_docs_s'])))}/s) & "
            f"{w['sustained_write_p50_ms']:.3f} / {w['sustained_write_p99_ms']:.3f} & "
            f"{w['mixed_all_p50_ms']:.3f} / {w['mixed_all_p99_ms']:.3f} & "
            f"{w['mixed_read_p50_ms']:.3f} / {w['mixed_read_p99_ms']:.3f} & "
            f"{w['mixed_write_p50_ms']:.3f} / {w['mixed_write_p99_ms']:.3f} & "
            f"{w['mixed_erase_median_ms']:.3f} / {w['mixed_erase_max_ms']:.3f} & "
            f"{w['post_checkpoint_reopen_s']:.2f} \\\\"
        )
    lines.extend([
        "\\midrule",
        "\\multicolumn{8}{@{}l}{\\textbf{3-State Disk Erase Breakdown at $50\\text{K}$ Docs (\\texttt{sync\\_wal=True}, Median of $5$ Trials/State)}} \\\\",
        "\\midrule",
        "Erase State & Median (ms) & Pages RW & Page Bytes & Rects Bytes & Manifest Bytes & \\multicolumn{2}{c}{Total Bytes Written} \\\\",
        "\\midrule",
    ])
    for er in e5b["erase_3state_breakdown"]:
        lines.append(
            f"{er['label']} & {er['median_ms']:.2f} & {er['pages_rewritten']} & "
            f"{_fmt_int(er['page_bytes'])} & {_fmt_int(er['rects_bytes'])} & "
            f"{_fmt_int(er['manifest_bytes'])} & \\multicolumn{{2}}{{c}}{{{_fmt_int(er['total_bytes'])}}} \\\\"
        )
    lines.extend([
        "\\midrule",
        "\\multicolumn{8}{@{}l}{\\textbf{Manifest Size Scaling at $50\\text{K}$ Docs (Post-Checkpoint, \\texttt{sync\\_wal=False})}} \\\\",
        "\\midrule",
        "Entities & \\texttt{manifest.json} (KiB) & \\texttt{manifest.json} (Bytes) & Rects File (KiB) & Cold Pages & Watermarks & \\multicolumn{2}{c}{Bytes / Entity} \\\\",
        "\\midrule",
    ])
    for m in e5b["manifest_scaling"]:
        bpe = m["manifest_bytes"] / max(1, m["n_entities"])
        lines.append(
            f"{_fmt_int(m['n_entities'])} & {m['manifest_kib']:.2f} & {_fmt_int(m['manifest_bytes'])} & "
            f"{m['rects_file_kib']:.1f} & {m['n_cold_pages']} & {_fmt_int(m['n_watermarks'])} & "
            f"\\multicolumn{{2}}{{c}}{{{bpe:.1f}}} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "}",
        "",
    ])

    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_r8_numbers(results: dict, out_path: Path) -> None:
    meta = results["metadata"]
    e1 = results["exp1_fragmentation_law"]
    e2 = results["exp2_split_delta_ablation"]
    e3a = results["exp3_attribution_and_crossover"]["part_a_2x2"]
    e3b = results["exp3_attribution_and_crossover"]["part_b_crossover_sweep"]
    e4 = results["exp4_locomo_revisions"]
    e5a = results["exp5_breakeven_and_system_cost"]["part_a_breakeven"]
    e5b = results["exp5_breakeven_and_system_cost"]["part_b_system_cost"]

    min_exact_agree_pct = min(
        min(g["exact_agreement"] for g in e1["groups"]),
        e2["exact_stat_agreement"],
        min(c["exact_agreement"] for c in e3a["cells"]),
        min(r["exact_agreement"] for r in e3b["regimes"]),
        min(r["exact_agreement"] for r in e4["rows"]),
        min(c["exact_agreement"] for c in e4["targeted_classes"]),
        min(r["exact_agreement"] for r in e5a["rows"]),
    ) * 100.0
    tgt_stats_agree_pct = min(c["stats_agreement"] for c in e4["targeted_classes"]) * 100.0

    lines: List[str] = [
        "% AUTO-GENERATED by bench/run_r8_high_score_study.py from bench/r8_high_score_results.json",
        f"% Timestamp (UTC): {meta['timestamp_utc']}",
        f"% snapshot_engine.py SHA256: {meta['snapshot_engine_sha256']}",
        "% DO NOT EDIT MANUALLY -- regenerate via: PYTHONHASHSEED=0 python3 -B bench/run_r8_high_score_study.py --regen-only",
        "",
        "% --- Dynamic Global Agreement Macros ---",
        f"\\newcommand{{\\NumREightMinExactAgreementPct}}{{{min_exact_agree_pct:.1f}\\%}}",
        f"\\newcommand{{\\NumREightLoCoMoTargetedStatsAgreePct}}{{{tgt_stats_agree_pct:.1f}\\%}}",
        "",
        "% --- Exp 1: Term-Weighted Fragmentation Law & Linear Bound ---",
        f"\\newcommand{{\\NumREightFragTotalRects}}{{{_fmt_int(e1['total_rects'])}}}",
        f"\\newcommand{{\\NumREightFragROverN}}{{{e1['R_over_n']:.3f}}}",
        f"\\newcommand{{\\NumREightFragMaxDeltaR}}{{{e1['max_rects_per_write']}}}",
        f"\\newcommand{{\\NumREightFragMeanU}}{{{e1['mean_U']:.2f}}}",
        f"\\newcommand{{\\NumREightFragMeanR}}{{{e1['mean_R']:.3f}}}",
        f"\\newcommand{{\\NumREightFragPosCovThresh}}{{{e1['cov_threshold']:.2f}}}",
    ]
    gmap = {g["key"]: g for g in e1["groups"]}
    for k, tag in (("positive", "Pos"), ("independent", "Ind"), ("negative", "Neg")):
        g = gmap[k]
        lines.extend([
            f"\\newcommand{{\\NumREightFrag{tag}Fw}}{{{g['F_w']:.3f}}}",
            f"\\newcommand{{\\NumREightFrag{tag}Cov}}{{{g['cov_U_R']:+.2f}}}",
            f"\\newcommand{{\\NumREightFrag{tag}SavingPct}}{{{g['actual_saving_pct']:.2f}\\%}}",
            f"\\newcommand{{\\NumREightFrag{tag}Speedup}}{{{g['speedup']:.2f}$\\times$}}",
        ])

    lines.extend([
        "",
        "% --- Exp 2: Compact 2-Corner Split Delta Ablation ---",
        f"\\newcommand{{\\NumREightSplitNaiveEvents}}{{{_fmt_int(e2['naive']['total_events_all'])}}}",
        f"\\newcommand{{\\NumREightSplitCompactEvents}}{{{_fmt_int(e2['compact']['total_events_all'])}}}",
        f"\\newcommand{{\\NumREightSplitEventRedPct}}{{{e2['event_reduction_all_pct']:.1f}\\%}}",
        f"\\newcommand{{\\NumREightSplitNEventRedPct}}{{{e2['event_reduction_N_pct']:.1f}\\%}}",
        f"\\newcommand{{\\NumREightSplitWriteSpeedup}}{{{e2['write_speedup']:.2f}$\\times$}}",
        "",
        "% --- Exp 3A: 2x2 Attribution Matrix ---",
    ])
    for c in e3a["cells"]:
        tag = f"{c['g_key'].replace('1', 'One').replace('2', 'Two')}{c['q_key'].replace('1', 'One').replace('2', 'Two')}"
        lines.extend([
            f"\\newcommand{{\\NumREightAttr{tag}TInvMs}}{{{c['tinv_early_p50_ms']:.3f}}}",
            f"\\newcommand{{\\NumREightAttr{tag}EsMs}}{{{c['es_zero_p50_ms']:.3f}}}",
            f"\\newcommand{{\\NumREightAttr{tag}Speedup}}{{{c['speedup']:.2f}$\\times$}}",
        ])

    lines.extend(["", "% --- Exp 3B: Unified-Geometry 5-Regime Sweep ---"])
    rmap = {r["key"]: r for r in e3b["regimes"]}
    for k, tag in (
        ("append_only", "Append"),
        ("full_replace", "Replace"),
        ("suffix_replace", "Suffix"),
        ("mid_retro", "MidRetro"),
        ("high_retro", "HighRetro"),
    ):
        r = rmap[k]
        lines.extend([
            f"\\newcommand{{\\NumREightSweep{tag}Fw}}{{{r['F_w_mean']:.2f}}}",
            f"\\newcommand{{\\NumREightSweep{tag}PostRedPct}}{{{r['posting_reduction_pct']:.1f}\\%}}",
            f"\\newcommand{{\\NumREightSweep{tag}Speedup}}{{{r['speedup_mean']:.2f}$\\times$}}",
            f"\\newcommand{{\\NumREightSweep{tag}SpeedupRange}}{{[{r['speedup_min']:.2f}$\\times$, {r['speedup_max']:.2f}$\\times$]}}",
        ])

    lines.extend([
        "",
        "% --- Exp 4: LoCoMo-10 Semi-Synthetic Revisions & Targeted Query Classes ---",
        f"\\newcommand{{\\NumREightLoCoMoCrossConvPeers}}{{{e4['cross_conv_peers']}}}",
    ])
    for r in e4["rows"]:
        tag = {0: "Zero", 5: "Five", 20: "Twenty", 50: "Fifty"}[r["revision_rate_pct"]]
        lines.extend([
            f"\\newcommand{{\\NumREightLoCoMo{tag}Fw}}{{{r['F_w']:.3f}}}",
            f"\\newcommand{{\\NumREightLoCoMo{tag}PostRedPct}}{{{r['posting_reduction_pct']:.1f}\\%}}",
            f"\\newcommand{{\\NumREightLoCoMo{tag}GlobDriftPct}}{{{r['global_top5_drift_pct']:.1f}\\%}}",
            f"\\newcommand{{\\NumREightLoCoMo{tag}AppendCtrlDriftPct}}{{{r['append_ctrl_drift_pct']:.1f}\\%}}",
            f"\\newcommand{{\\NumREightLoCoMo{tag}Speedup}}{{{r['speedup']:.2f}$\\times$}}",
        ])
    for c in e4["targeted_classes"]:
        tag = {
            "historical": "Hist",
            "inside": "Inside",
            "boundary": "Bound",
            "outside": "Outside",
        }[c["key"]]
        lines.extend([
            f"\\newcommand{{\\NumREightLoCoMoTgt{tag}VisRevs}}{{{c['avg_visible_revs']:.2f}}}",
            f"\\newcommand{{\\NumREightLoCoMoTgt{tag}TopKRevs}}{{{c['avg_topk_revs']:.2f}}}",
            f"\\newcommand{{\\NumREightLoCoMoTgt{tag}Speedup}}{{{c['speedup']:.2f}$\\times$}}",
        ])

    lines.extend(["", "% --- Exp 5A: Balanced Forward/Reverse Break-Even Replay ---"])
    for r in e5a["rows"]:
        tag = {
            "zero_budget": "Zero",
            "frequency_100k": "FreqHundredK",
            "adaptive_100k": "AdapHundredK",
            "frequency_300k": "FreqThreeHundredK",
            "adaptive_300k": "AdapThreeHundredK",
        }[r["key"]]
        is_z = r["key"] == "zero_budget"
        sust_co = _fmt_be_range(r["sustained_breakeven_min"], r["sustained_breakeven_max"], is_zero=is_z)
        lines.extend([
            f"\\newcommand{{\\NumREightBe{tag}QEightKMs}}{{{r['mean_q8k_ms']:.1f}}}",
            f"\\newcommand{{\\NumREightBe{tag}FwdQEightKMs}}{{{r['forward_q8k_ms']:.1f}}}",
            f"\\newcommand{{\\NumREightBe{tag}RevQEightKMs}}{{{r['reverse_q8k_ms']:.1f}}}",
            f"\\newcommand{{\\NumREightBe{tag}Crossover}}{{{sust_co}}}",
        ])

    lines.extend(["", "% --- Exp 5B: System Cost, 3-State Disk Erase & Manifest Scaling ---"])
    for w in e5b["wal_modes"]:
        tag = "SyncTrue" if w["sync_wal"] else "SyncFalse"
        lines.extend([
            f"\\newcommand{{\\NumREightSys{tag}LoadS}}{{{w['bulk_load_s']:.2f}}}",
            f"\\newcommand{{\\NumREightSys{tag}SusWritePFiftyMs}}{{{w['sustained_write_p50_ms']:.3f}}}",
            f"\\newcommand{{\\NumREightSys{tag}MixedPFiftyMs}}{{{w['mixed_all_p50_ms']:.3f}}}",
            f"\\newcommand{{\\NumREightSys{tag}EraseMedMs}}{{{w['mixed_erase_median_ms']:.3f}}}",
            f"\\newcommand{{\\NumREightSys{tag}EraseMaxMs}}{{{w['mixed_erase_max_ms']:.3f}}}",
            f"\\newcommand{{\\NumREightSys{tag}RecoveryS}}{{{w['post_checkpoint_reopen_s']:.2f}}}",
            f"\\newcommand{{\\NumREightSys{tag}ReopenS}}{{{w['post_checkpoint_reopen_s']:.2f}}}",
        ])
    for er in e5b["erase_3state_breakdown"]:
        tag = {
            "clean_checkpoint": "Clean",
            "pending_staged": "Staged",
            "dirty_rects": "DirtyRects",
        }[er["key"]]
        lines.extend([
            f"\\newcommand{{\\NumREightErase{tag}MedMs}}{{{er['median_ms']:.2f}}}",
            f"\\newcommand{{\\NumREightErase{tag}TotalBytes}}{{{_fmt_int(er['total_bytes'])}}}",
            f"\\newcommand{{\\NumREightErase{tag}RectsBytes}}{{{_fmt_int(er['rects_bytes'])}}}",
        ])

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="R8 High-Score Structural & Crossover Experiments")
    parser.add_argument(
        "--regen-only",
        action="store_true",
        help="Regenerate paper/generated_r8_tables.tex and paper/generated_r8_numbers.tex from existing JSON",
    )
    args = parser.parse_args()

    json_path = ROOT / "bench" / "r8_high_score_results.json"
    tables_path = ROOT / "paper" / "generated_r8_tables.tex"
    numbers_path = ROOT / "paper" / "generated_r8_numbers.tex"

    if args.regen_only:
        results = json.loads(json_path.read_text(encoding="utf-8"))
        generate_r8_tables(results, tables_path)
        generate_r8_numbers(results, numbers_path)
        print(f"Regenerated {tables_path} and {numbers_path} from {json_path}", flush=True)
        return

    t_start = time.perf_counter()
    meta = collect_env_metadata()
    print(f"Starting R8 High-Score Study (snapshot_engine SHA256={meta['snapshot_engine_sha256']})", flush=True)

    words, cdf = build_zipf_vocab(10000, alpha=1.1)

    exp1 = run_exp1_fragmentation_law(words, cdf)
    exp2 = run_exp2_split_delta_ablation(words, cdf)
    exp3 = run_exp3_attribution_and_crossover(words, cdf)
    exp4 = run_exp4_locomo_revisions()
    exp5 = run_exp5_breakeven_and_system_cost(words, cdf)

    total_s = time.perf_counter() - t_start
    meta["total_runtime_s"] = round(total_s, 2)

    results = {
        "metadata": meta,
        "exp1_fragmentation_law": exp1,
        "exp2_split_delta_ablation": exp2,
        "exp3_attribution_and_crossover": exp3,
        "exp4_locomo_revisions": exp4,
        "exp5_breakeven_and_system_cost": exp5,
    }
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    generate_r8_tables(results, tables_path)
    generate_r8_numbers(results, numbers_path)
    print(f"R8 High-Score Study complete in {total_s:.1f}s -> {json_path}", flush=True)


if __name__ == "__main__":
    main()
