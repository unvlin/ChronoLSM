"""Crossover Heatmap, Post-Hoc Cost-Model Explanation, Leakage-Free ABBA Policy Study, and Isolated-Process RSS Study.

Produces:
  1. bench/crossover_policy_results.json
  2. paper/generated_crossover_tables.tex
     (defines \\TableCrossoverHeatmap, \\TablePolicyBudget, \\TableIsolatedRSS)
  3. paper/generated_crossover_numbers.tex
     (auto-generated \\newcommand macros for all crossover, ABBA policy + break-even, and isolated RSS numbers)

Experiments (all at 50K scale, 10K Zipfian vocabulary):
  - E01:     Strict Controlled-Variable 2D Crossover Heatmap (3 Fragmentation Tiers x 3 Term-Frequency Tiers = 9 cells).
             Fixed N=50K docs, 2,500 entities, identical document texts, identical initial open intervals,
             identical valid-time start & width sampling, and identical 100 paired rotated queries per cell;
             varies ONLY finite-interval probability p_fin in {0.15, 0.45, 0.90}.
             Reports post-hoc OLS operational cost explanation over (P_r, P_e, R_checked, M).
  - E04/E13: Leakage-Free ABBA Same-Budget Policy Study (Zero-Budget vs Frequency vs Adaptive at unified
             100,000 and 300,000 live DF-event budgets across 3 seeds in ABBA order: Freq->Adap->Adap->Freq).
             Warmup telemetry frozen strictly after 300 warmup queries (zero eval leakage).
             Reports first-pass, steady-state, prep+first total, and exact break-even query count Q_break-even.
  - E08:     Isolated-Process Peak RSS Breakdown at 50K via fresh subprocess workers
             measuring resource.getrusage(RUSAGE_SELF).ru_maxrss in MiB (unified 300K budget for Adaptive).
"""
from __future__ import annotations

import argparse
import bisect
import datetime
import gc
import hashlib
import json
import math
import os
import platform
import random
import resource
import statistics
import subprocess
import sys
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
    TemporalInvertedIndexedNDLBaseline,
    build_zipf_vocab,
    percentile,
    sample_zipf_doc,
)


# ---------------------------------------------------------------------------
# Pure-Python OLS Solver (Normal Equations with Gaussian Elimination)
# ---------------------------------------------------------------------------


def fit_ols(X: List[List[float]], y: List[float]) -> List[float]:
    """Solve min_w ||X w - y||_2^2 via normal equations (X^T X) w = X^T y."""
    m = len(X)
    p = len(X[0])
    # Build A = X^T X (p x p) and b = X^T y (p)
    A = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for i in range(m):
        xi = X[i]
        yi = y[i]
        for j in range(p):
            b[j] += xi[j] * yi
            for k in range(p):
                A[j][k] += xi[j] * xi[k]
    # Tiny ridge 1e-12 only if singular
    for j in range(p):
        A[j][j] += 1e-12
    # Gaussian elimination with partial pivoting
    aug = [A[j] + [b[j]] for j in range(p)]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        denom = aug[col][col]
        if abs(denom) < 1e-18:
            continue
        for k in range(col, p + 1):
            aug[col][k] /= denom
        for r in range(p):
            if r == col:
                continue
            factor = aug[r][col]
            for k in range(col, p + 1):
                aug[r][k] -= factor * aug[col][k]
    return [aug[j][p] for j in range(p)]


def predict_ols(w: List[float], X: List[List[float]]) -> List[float]:
    return [sum(wj * xij for wj, xij in zip(w, xi)) for xi in X]


def r2_score(y_true: List[float], y_pred: List[float]) -> float:
    mean_y = statistics.mean(y_true)
    ss_tot = sum((yt - mean_y) ** 2 for yt in y_true)
    ss_res = sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred))
    if ss_tot <= 1e-18:
        return 1.0 if ss_res <= 1e-18 else 0.0
    return 1.0 - ss_res / ss_tot


def mape_score(y_true: List[float], y_pred: List[float]) -> float:
    errs = [abs(yt - yp) / max(1e-9, abs(yt)) for yt, yp in zip(y_true, y_pred)]
    return 100.0 * statistics.mean(errs)


# ---------------------------------------------------------------------------
# Standalone TemporalInv + Indexed N/DL (for isolated-process RSS fairness)
# ---------------------------------------------------------------------------


class StandaloneTemporalInvIndexedNDL:
    """Standalone TemporalInv + Dual-BIT(N, DL) without holding a ChronoSnapshotStore."""

    def __init__(self, k1: float = BM25_K1, b: float = BM25_B, block_size: int = 256) -> None:
        self.k1 = k1
        self.b = b
        self._next_eid = 1
        self._entity_rects: Dict[Tuple[str, str], List[list]] = defaultdict(list)
        self._postings: Dict[str, Dict[str, List[list]]] = defaultdict(lambda: defaultdict(list))
        self._stat_N: Dict[str, _DominanceStatIndex] = defaultdict(
            lambda: _DominanceStatIndex(block_size=block_size)
        )
        self._stat_DL: Dict[str, _DominanceStatIndex] = defaultdict(
            lambda: _DominanceStatIndex(block_size=block_size)
        )

    def _emit_interval_delta(
        self, tenant: str, eid: int, dl: int, v_l: float, v_r: float, tx: float, sign: int
    ) -> None:
        if v_l >= v_r:
            return
        self._stat_N[tenant].add(tx, v_l, sign, eid)
        self._stat_DL[tenant].add(tx, v_l, sign * dl, eid)
        if v_r < INF:
            self._stat_N[tenant].add(tx, v_r, -sign, eid)
            self._stat_DL[tenant].add(tx, v_r, -sign * dl, eid)

    def write(
        self,
        tenant: str,
        entity_key: str,
        raw_content: str,
        valid_from: float,
        valid_to: float = INF,
        tx_time: float = 0.0,
    ) -> int:
        eid = self._next_eid
        self._next_eid += 1
        counts = dict(Counter(tokenize(raw_content)))
        dl = sum(counts.values())
        ek = (tenant, entity_key)
        rects = self._entity_rects[ek]
        t_post = self._postings[tenant]

        new_rects: List[list] = []
        for r in rects:
            if r[6] < INF:
                continue
            ov_l = max(r[3], valid_from)
            ov_r = min(r[4], valid_to)
            if ov_l >= ov_r:
                continue
            r[6] = tx_time
            self._emit_interval_delta(tenant, r[0], r[1], ov_l, ov_r, tx_time, sign=-1)
            if r[3] < valid_from:
                new_rects.append([r[0], r[1], r[2], r[3], valid_from, tx_time, INF])
            if valid_to < r[4]:
                new_rects.append([r[0], r[1], r[2], valid_to, r[4], tx_time, INF])

        nr_new = [eid, dl, counts, valid_from, valid_to, tx_time, INF]
        new_rects.append(nr_new)
        self._emit_interval_delta(tenant, eid, dl, valid_from, valid_to, tx_time, sign=+1)
        for nr in new_rects:
            rects.append(nr)
            for term, tf in nr[2].items():
                t_post[term].append([nr[0], tf, nr[1], nr[3], nr[4], nr[5], nr[6], nr])
        return eid

    def recall(
        self, tenant: str, query: str, top_k: int = 10, as_of_valid: float = 0.0, as_of_tx: float = 0.0
    ) -> List[Tuple[int, float]]:
        q_terms = sorted({t for t in tokenize(query) if t})
        if not q_terms or top_k <= 0:
            return []
        n_s = self._stat_N[tenant].query(as_of_valid, as_of_tx)
        if n_s <= 0:
            return []
        dl_s = self._stat_DL[tenant].query(as_of_valid, as_of_tx)
        avgdl = (dl_s / n_s) or 1.0
        k1p1 = self.k1 + 1.0
        k1_1mb = self.k1 * (1.0 - self.b)
        k1_b_inv = (self.k1 * self.b) / avgdl

        t_post = self._postings.get(tenant, {})
        contribs: Dict[int, List[float]] = defaultdict(list)
        for term in q_terms:
            plist = t_post.get(term)
            if not plist:
                continue
            matches = []
            for p in plist:
                ref_r = p[7]
                if ref_r[5] <= as_of_tx < ref_r[6] and ref_r[3] <= as_of_valid < ref_r[4]:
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

    def posting_entries(self) -> int:
        return sum(len(pl) for t_map in self._postings.values() for pl in t_map.values())

    def rect_count(self) -> int:
        return sum(len(v) for v in self._entity_rects.values())


# ---------------------------------------------------------------------------
# Exact Post-Timing Work Counters (never called inside timed loops)
# ---------------------------------------------------------------------------


def count_query_work(
    tinv: TemporalInvertedIndexBaseline,
    es: ChronoSnapshotStore,
    tenant: str,
    query: str,
    vq: float,
    tq: float,
) -> Tuple[int, int, int, int]:
    """Compute exact (P_r, P_e, R_checked, M) for one query without contaminating timings."""
    q_terms = sorted({t for t in tokenize(query) if t})
    t_post_inv = tinv._postings.get(tenant, {})
    t_post_es = es._postings.get(tenant, {})

    p_r = 0
    p_e = 0
    r_checked = 0
    m_vis = 0

    for term in q_terms:
        plist = t_post_inv.get(term)
        if plist:
            p_r += len(plist)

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
                p_e += 1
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
                rects = rrefs[i]
                for r in rects:
                    r_checked += 1
                    if r.tx_from <= tq < r.tx_to and r.valid_from <= vq < r.valid_to:
                        m_vis += 1
                        break
            if done:
                break
    return p_r, p_e, r_checked, m_vis


# ---------------------------------------------------------------------------
# Experiment 1 (E01): Strict Controlled-Variable 2D Crossover Heatmap
# ---------------------------------------------------------------------------


def run_crossover_heatmap(
    words: List[str],
    cdf: List[float],
    n_docs: int = 50000,
    n_queries_per_cell: int = 100,
) -> dict:
    """Strict controlled-variable 3 Fragmentation Tiers x 3 Term-Frequency Tiers = 9 cells at 50K docs.

    Controlled invariants across all 3 fragmentation tiers:
      - Fixed N = 50,000 docs, 2,500 entities
      - Identical Zipfian vocabulary and identical document texts (rng seed 202610)
      - Identical initial open intervals (init_open=True)
      - Identical valid-time start & width sampling (geom seed 776, vf_mod=4000, w in [20, 200])
      - Identical 100 paired rotated queries per frequency tier (q_rng seed 300000 + freq_idx)
    Sole varied factor: finite-interval probability p_fin in [0.15, 0.45, 0.90].
    """
    n_entities = 2500
    vf_mod = 4000
    w_lo, w_hi = 20, 200

    frag_tiers = [
        {"key": "low", "label": "Low", "p_fin": 0.15},
        {"key": "medium", "label": "Medium", "p_fin": 0.45},
        {"key": "high", "label": "High", "p_fin": 0.90},
    ]
    freq_tiers = [
        {"key": "ultra_hot", "label": "Ultra-Hot (0..9)", "words": words[0:10]},
        {"key": "mid_freq", "label": "Mid-Freq (40..150)", "words": words[40:151]},
        {"key": "tail", "label": "Tail (500..2000)", "words": words[500:2001]},
    ]

    # Pre-generate IDENTICAL query sets per frequency tier so all 3 fragmentation tiers run identical queries
    queries_by_freq: Dict[str, List[Tuple[str, float, float]]] = {}
    for fq_idx, fq in enumerate(freq_tiers):
        q_rng = random.Random(300000 + fq_idx)
        queries_by_freq[fq["key"]] = [
            (
                " ".join(q_rng.sample(fq["words"], k=2)),
                float(q_rng.randint(10, vf_mod - 10)),
                float(1000 + q_rng.randint(int(n_docs * 0.2), int(n_docs * 0.85))),
            )
            for _ in range(n_queries_per_cell)
        ]

    cells: List[dict] = []
    tier_summaries: Dict[str, dict] = {}

    for ft in frag_tiers:
        # IDENTICAL text and geometry PRNG streams for every fragmentation tier
        rng = random.Random(202610)
        geom = random.Random(776)
        bprob = ft["p_fin"]

        tinv = TemporalInvertedIndexBaseline()
        es = ChronoSnapshotStore(
            block_size=256,
            posting_block_size=128,
            cold_page_size=64,
            df_promote_threshold=32,
            adaptive_budget_events=0,
        )
        seen_ent: Set[str] = set()

        for i in range(n_docs):
            ek = f"ent_{i % n_entities}"
            txt = sample_zipf_doc(rng, words, cdf, 10, 18)
            tx = float(1000 + i)
            if ek not in seen_ent:
                seen_ent.add(ek)
                vf, vt = 1.0, INF
            else:
                vf = float(1 + geom.randint(0, vf_mod))
                width = geom.randint(w_lo, w_hi)
                vt = vf + float(width) if geom.random() < bprob else INF
            tinv.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
            es.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)

        tinv_ndl = TemporalInvertedIndexedNDLBaseline(tinv, es)
        sb = es.storage_breakdown()
        tinv_postings = tinv.posting_entries()
        es_postings = sb["posting_pairs"]
        avg_rects_per_ev = sb["rect_count"] / max(1, sb["evidence_count"])
        max_rects_single_ev = max((len(v) for v in es._eid_rects.values()), default=0)

        tier_summaries[ft["key"]] = {
            "label": ft["label"],
            "p_fin": bprob,
            "n_entities": n_entities,
            "avg_rects_per_ev": round(avg_rects_per_ev, 2),
            "max_rects_single_ev": max_rects_single_ev,
            "rect_count": sb["rect_count"],
            "tinv_postings": tinv_postings,
            "es_postings": es_postings,
            "posting_reduction_pct": round(100.0 * (1.0 - es_postings / max(1, tinv_postings)), 1),
        }
        print(
            f"[E01] Tier={ft['label']:6s} (p_fin={bprob:.2f}) rects/ev={avg_rects_per_ev:.2f} "
            f"(max_single={max_rects_single_ev}), tinv_post={tinv_postings:,}, "
            f"es_post={es_postings:,} (-{tier_summaries[ft['key']]['posting_reduction_pct']:.1f}%)",
            flush=True,
        )

        for fq in freq_tiers:
            q_list = queries_by_freq[fq["key"]]
            tinv_ms: List[float] = []
            es_ms: List[float] = []
            exact_hits = 0
            max_score_diff = 0.0

            for qi, (q, vq, tq) in enumerate(q_list):
                if qi % 2 == 0:
                    t0 = time.perf_counter()
                    r_tinv = tinv_ndl.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    tinv_ms.append((time.perf_counter() - t0) * 1000.0)

                    t0 = time.perf_counter()
                    r_es = es.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    es_ms.append((time.perf_counter() - t0) * 1000.0)
                else:
                    t0 = time.perf_counter()
                    r_es = es.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    es_ms.append((time.perf_counter() - t0) * 1000.0)

                    t0 = time.perf_counter()
                    r_tinv = tinv_ndl.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    tinv_ms.append((time.perf_counter() - t0) * 1000.0)

                ids_match = [eid for eid, _ in r_tinv] == [ev.eid for ev, _ in r_es]
                q_max_diff = 0.0
                for (_, sc_tinv), (_, sc_es) in zip(r_tinv, r_es):
                    d = abs(sc_tinv - sc_es)
                    if d > q_max_diff:
                        q_max_diff = d
                if q_max_diff > max_score_diff:
                    max_score_diff = q_max_diff
                if ids_match and q_max_diff < 1e-12:
                    exact_hits += 1

            # Post-timing exact work counts (uncontaminated)
            pr_list, pe_list, rc_list, m_list = [], [], [], []
            for q, vq, tq in q_list:
                pr, pe, rc, mv = count_query_work(tinv, es, "t0", q, vq, tq)
                pr_list.append(pr)
                pe_list.append(pe)
                rc_list.append(rc)
                m_list.append(mv)

            t_p50 = percentile(tinv_ms, 50)
            e_p50 = percentile(es_ms, 50)
            t_mean = statistics.mean(tinv_ms)
            e_mean = statistics.mean(es_ms)
            spd = t_p50 / max(1e-9, e_p50)
            agree = exact_hits / n_queries_per_cell
            assert exact_hits == n_queries_per_cell and max_score_diff < 1e-12, (
                f"Top-10 / score mismatch in {ft['key']}/{fq['key']}: "
                f"{exact_hits}/{n_queries_per_cell}, max_score_diff={max_score_diff:.3e}"
            )

            cell = {
                "frag_tier": ft["key"],
                "frag_label": ft["label"],
                "p_fin": bprob,
                "avg_rects_per_ev": round(avg_rects_per_ev, 2),
                "freq_tier": fq["key"],
                "freq_label": fq["label"],
                "n_queries": n_queries_per_cell,
                "exact_agreement": round(agree, 4),
                "max_score_diff": max_score_diff,
                "tinv_p50_ms": round(t_p50, 3),
                "es_p50_ms": round(e_p50, 3),
                "tinv_mean_ms": round(t_mean, 3),
                "es_mean_ms": round(e_mean, 3),
                "speedup_tinv_over_es": round(spd, 2),
                "actual_winner": "es" if e_p50 < t_p50 else "tinv",
                "tinv_postings": tinv_postings,
                "es_postings": es_postings,
                "mean_P_r": round(statistics.mean(pr_list), 1),
                "mean_P_e": round(statistics.mean(pe_list), 1),
                "mean_R_checked": round(statistics.mean(rc_list), 1),
                "mean_M": round(statistics.mean(m_list), 1),
            }
            cells.append(cell)
            print(
                f"  {fq['label']:18s}: tinv={t_p50:6.3f}ms  es={e_p50:6.3f}ms  "
                f"spd={spd:4.2f}x  P_r={cell['mean_P_r']:7.1f}  P_e={cell['mean_P_e']:7.1f}  "
                f"R_chk={cell['mean_R_checked']:7.1f}  M={cell['mean_M']:6.1f}  exact={agree*100:.1f}%",
                flush=True,
            )

        del tinv, es, tinv_ndl
        gc.collect()

    # Post-hoc OLS operational cost explanation across all 9 controlled cells
    # (Explanatory model of measured latency via P_r, P_e, R_checked, M; NOT an access-path selector)
    X_int_all = [[c["mean_P_r"], c["mean_M"], 1.0] for c in cells]
    y_int_all = [c["tinv_p50_ms"] for c in cells]
    w_int_all = fit_ols(X_int_all, y_int_all)
    pred_int_all = predict_ols(w_int_all, X_int_all)

    X_sh_all = [[c["mean_P_e"], c["mean_R_checked"], c["mean_M"], 1.0] for c in cells]
    y_sh_all = [c["es_p50_ms"] for c in cells]
    w_sh_all = fit_ols(X_sh_all, y_sh_all)
    pred_sh_all = predict_ols(w_sh_all, X_sh_all)

    post_hoc_eval = {
        "n_cells": len(cells),
        "interval_r2": round(r2_score(y_int_all, pred_int_all), 4),
        "shared_r2": round(r2_score(y_sh_all, pred_sh_all), 4),
        "interval_mape_pct": round(mape_score(y_int_all, pred_int_all), 2),
        "shared_mape_pct": round(mape_score(y_sh_all, pred_sh_all), 2),
    }

    print(
        f"[Post-Hoc OLS] 9-cell operational cost explanation: "
        f"R2_interval={post_hoc_eval['interval_r2']:.4f} (MAPE={post_hoc_eval['interval_mape_pct']:.1f}%), "
        f"R2_shared={post_hoc_eval['shared_r2']:.4f} (MAPE={post_hoc_eval['shared_mape_pct']:.1f}%)",
        flush=True,
    )

    return {
        "n_docs": n_docs,
        "n_entities": n_entities,
        "vocab_size": len(words),
        "n_queries_per_cell": n_queries_per_cell,
        "max_score_diff": max(c["max_score_diff"] for c in cells),
        "controlled_protocol": {
            "fixed_n_entities": n_entities,
            "fixed_vf_mod": vf_mod,
            "fixed_init_open": True,
            "fixed_width_range": [w_lo, w_hi],
            "varied_factor": "p_fin in [0.15, 0.45, 0.90]",
            "identical_texts_and_queries": True,
        },
        "tier_summaries": tier_summaries,
        "cells": cells,
        "cost_model": {
            "role": "post_hoc_operational_cost_explanation",
            "interval_coeffs": {
                "c1_Pr_ms_per_posting": w_int_all[0],
                "c2_M_ms_per_match": w_int_all[1],
                "c0_intercept_ms": w_int_all[2],
            },
            "shared_coeffs": {
                "c3_Pe_ms_per_posting": w_sh_all[0],
                "c4_Rchecked_ms_per_rect": w_sh_all[1],
                "c5_M_ms_per_match": w_sh_all[2],
                "c0_intercept_ms": w_sh_all[3],
            },
            "post_hoc_9cell": post_hoc_eval,
        },
    }


# ---------------------------------------------------------------------------
# Experiment 2 (E04-E06): Same-Budget Policy Study across 3 Seeds
# ---------------------------------------------------------------------------


def _rebalance_frequency_policy(
    store: ChronoSnapshotStore, tenant: str, budget_events: int
) -> Dict[str, int]:
    """Frequency-only baseline under the EXACT same strict DF-event budget."""
    if budget_events <= 0:
        store._stat_DF[tenant].clear()
        return {"promoted": 0, "events_used": 0}

    t_post = store._postings.get(tenant, {})
    q_freq = store._term_q_freq[tenant]
    candidates: List[Tuple[float, str, int]] = []
    for term, fq in q_freq.items():
        if fq <= 0.0:
            continue
        pl = t_post.get(term)
        if pl is None or pl.live_count <= 1:
            continue
        exact_events, _ = store._exact_term_event_cost(tenant, term)
        if exact_events <= 0 or exact_events > budget_events:
            continue
        candidates.append((fq, term, exact_events))

    # Pure frequency order (highest fq first, deterministic tie-break)
    candidates.sort(key=lambda x: (-x[0], x[1]))
    chosen: Set[str] = set()
    used = 0
    for _, term, exact_cost in candidates:
        if used + exact_cost <= budget_events:
            chosen.add(term)
            used += exact_cost

    for term in list(store._stat_DF[tenant].keys()):
        if term not in chosen:
            store.demote_term(tenant, term)

    actual_used = sum(idx.live_event_count() for idx in store._stat_DF[tenant].values())
    for term in chosen:
        if term in store._stat_DF[tenant]:
            continue
        idx = store._promote_term(tenant, term)
        c = idx.live_event_count()
        if actual_used + c > budget_events:
            store._stat_DF[tenant].pop(term, None)
        else:
            actual_used += c

    return {"promoted": len(store._stat_DF[tenant]), "events_used": actual_used}


def run_policy_budget_study(
    words: List[str],
    cdf: List[float],
    n_docs: int = 50000,
    n_entities: int = 2500,
    n_warmup: int = 300,
    n_eval: int = 500,
    seeds: Sequence[int] = (202605, 202606, 202607),
    budgets: Sequence[int] = (100000, 300000),
) -> dict:
    """Leakage-free ABBA same-budget policy study (Zero-Budget vs Frequency vs Adaptive).

    - Warmup telemetry is frozen IMMEDIATELY after 300 warmup queries (zero evaluation leakage;
      asserts sum(warmup_q_freq.values()) == 2 * n_warmup == 600).
    - Unified absolute budgets: 100,000 and 300,000 live DF events.
    - ABBA balanced execution order per seed & budget: Frequency -> Adaptive -> Adaptive -> Frequency.
    - Computes exact Break-Even Query Count: Q_be = C_prepare / (C_bar_zero - C_bar_policy)
      using exact mean per-query steady-state latencies.
    """
    def _btag(b: int) -> str:
        return f"{b // 1000}k" if b % 1000 == 0 else str(b)

    policy_keys = ["zero_budget"]
    for b in budgets:
        tag = _btag(b)
        policy_keys.append(f"frequency_{tag}")
        policy_keys.append(f"adaptive_{tag}")

    per_policy_runs: Dict[str, List[dict]] = {k: [] for k in policy_keys}
    eager_df_events_by_seed: List[int] = []

    for seed in seeds:
        rng = random.Random(seed)
        docs: List[Tuple[str, str, float, float, float]] = []
        for i in range(n_docs):
            ek = f"ent_{i % n_entities}"
            txt = sample_zipf_doc(rng, words, cdf, 10, 18)
            vf = float(1 + (i % 4000))
            vt = vf + float(rng.randint(80, 600)) if (i % 10 < 3) else INF
            tx = float(1000 + i)
            docs.append((ek, txt, vf, vt, tx))

        # Skewed hot-term workload (60 hot terms from ranks 15..350, 85% hot + 15% tail)
        hot_terms = rng.sample(words[15:350], k=60)

        def _gen_q() -> Tuple[List[str], float, float]:
            if rng.random() < 0.85:
                terms = rng.sample(hot_terms, k=2)
            else:
                terms = rng.sample(words[20:2000], k=2)
            vq = float(rng.randint(10, 3900))
            tq = float(1000 + rng.randint(int(n_docs * 0.2), int(n_docs * 0.85)))
            return terms, vq, tq

        warmup_qs = [_gen_q() for _ in range(n_warmup)]
        eval_qs = [_gen_q() for _ in range(n_eval)]

        base_store = ChronoSnapshotStore(
            block_size=256,
            posting_block_size=128,
            cold_page_size=64,
            df_promote_threshold=32,
            adaptive_budget_events=0,
        )
        for ek, txt, vf, vt, tx in docs:
            base_store.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)

        eager_df_events = sum(
            base_store._exact_term_event_cost("t0", term)[0]
            for term in base_store._postings["t0"].keys()
        )
        eager_df_events_by_seed.append(eager_df_events)

        # 1. Run ONLY the 300 warmup queries and FREEZE warmup telemetry IMMEDIATELY (ZERO eval leakage!)
        for terms, vq, tq in warmup_qs:
            base_store.snapshot_stats("t0", terms, vq, tq)

        warmup_q_freq = dict(base_store._term_q_freq["t0"])
        warmup_s_freq = dict(base_store._term_stats_freq["t0"])
        assert sum(warmup_q_freq.values()) == 2 * n_warmup, (
            f"Leakage check failed: sum(warmup_q_freq)={sum(warmup_q_freq.values())} != {2 * n_warmup}"
        )
        assert sum(warmup_s_freq.values()) == 2 * n_warmup, (
            f"Leakage check failed: sum(warmup_s_freq)={sum(warmup_s_freq.values())} != {2 * n_warmup}"
        )

        # 2. Evaluate Zero-Budget and capture exact reference answers
        ref_answers: List[Tuple[int, float, Dict[str, int]]] = []
        zb_p1_ms: List[float] = []
        for terms, vq, tq in eval_qs:
            t0 = time.perf_counter()
            ans = base_store.snapshot_stats("t0", terms, vq, tq)
            zb_p1_ms.append((time.perf_counter() - t0) * 1000.0)
            ref_answers.append(ans)

        zb_p2_ms: List[float] = []
        for terms, vq, tq in eval_qs:
            t0 = time.perf_counter()
            ans = base_store.snapshot_stats("t0", terms, vq, tq)
            zb_p2_ms.append((time.perf_counter() - t0) * 1000.0)
            assert ans == ref_answers[len(zb_p2_ms) - 1]

        zb_steady_mean = statistics.mean(zb_p2_ms)
        zb_first_mean = statistics.mean(zb_p1_ms)
        zb_first_total = sum(zb_p1_ms)

        per_policy_runs["zero_budget"].append(
            {
                "seed": seed,
                "budget_events": 0,
                "actual_df_events": 0,
                "promoted_terms": 0,
                "prep_ms": 0.0,
                "first_pass_p50_ms": percentile(zb_p1_ms, 50),
                "first_pass_p99_ms": percentile(zb_p1_ms, 99),
                "first_pass_mean_ms": zb_first_mean,
                "steady_p50_ms": percentile(zb_p2_ms, 50),
                "steady_p99_ms": percentile(zb_p2_ms, 99),
                "steady_mean_ms": zb_steady_mean,
                "prep_plus_first_total_ms": zb_first_total,
                "break_even_queries": 0.0,
                "break_even_full_queries": 0.0,
                "exact_agreement": 1.0,
            }
        )

        # 3. ABBA balanced order (Frequency -> Adaptive -> Adaptive -> Frequency) per budget
        for budget in budgets:
            tag = _btag(budget)
            abba_slots: Dict[str, List[dict]] = {"frequency": [], "adaptive": []}

            for kind in ("frequency", "adaptive", "adaptive", "frequency"):
                # Restore frozen post-warmup telemetry (strictly zero eval queries)
                base_store._stat_DF["t0"].clear()
                base_store._term_q_freq["t0"].clear()
                base_store._term_q_freq["t0"].update(warmup_q_freq)
                base_store._term_stats_freq["t0"].clear()
                base_store._term_stats_freq["t0"].update(warmup_s_freq)
                base_store.adaptive_budget_events = budget
                assert sum(base_store._term_q_freq["t0"].values()) == 2 * n_warmup

                t_prep0 = time.perf_counter()
                if kind == "frequency":
                    info = _rebalance_frequency_policy(base_store, "t0", budget)
                else:
                    info = base_store.rebalance_adaptive_index("t0", budget_events=budget)
                prep_ms = (time.perf_counter() - t_prep0) * 1000.0

                actual_df_ev = sum(
                    idx.live_event_count() for idx in base_store._stat_DF["t0"].values()
                )
                assert actual_df_ev <= budget, (
                    f"{kind}_{tag} seed={seed}: actual_df_events {actual_df_ev} > budget {budget}"
                )

                # Pass 1 (First-pass: includes any lazy BIT sort/build on first access)
                p1_ms: List[float] = []
                exact_ok = 0
                for idx_q, (terms, vq, tq) in enumerate(eval_qs):
                    t0 = time.perf_counter()
                    ans = base_store.snapshot_stats("t0", terms, vq, tq)
                    p1_ms.append((time.perf_counter() - t0) * 1000.0)
                    if ans == ref_answers[idx_q]:
                        exact_ok += 1
                assert exact_ok == n_eval, f"{kind}_{tag} seed={seed}: exact {exact_ok}/{n_eval}"

                # Pass 2 (Steady-state: all promoted BITs are built)
                p2_ms: List[float] = []
                for idx_q, (terms, vq, tq) in enumerate(eval_qs):
                    t0 = time.perf_counter()
                    ans = base_store.snapshot_stats("t0", terms, vq, tq)
                    p2_ms.append((time.perf_counter() - t0) * 1000.0)
                    assert ans == ref_answers[idx_q]

                abba_slots[kind].append(
                    {
                        "actual_df_events": actual_df_ev,
                        "promoted_terms": info["promoted"],
                        "prep_ms": prep_ms,
                        "first_pass_p50_ms": percentile(p1_ms, 50),
                        "first_pass_p99_ms": percentile(p1_ms, 99),
                        "first_pass_mean_ms": statistics.mean(p1_ms),
                        "steady_p50_ms": percentile(p2_ms, 50),
                        "steady_p99_ms": percentile(p2_ms, 99),
                        "steady_mean_ms": statistics.mean(p2_ms),
                        "prep_plus_first_total_ms": prep_ms + sum(p1_ms),
                        "exact_agreement": exact_ok / n_eval,
                    }
                )

            for kind in ("frequency", "adaptive"):
                pkey = f"{kind}_{tag}"
                slots = abba_slots[kind]
                # Average the two ABBA repetitions for this seed
                avg_prep = statistics.mean(s["prep_ms"] for s in slots)
                avg_steady_mean = statistics.mean(s["steady_mean_ms"] for s in slots)
                avg_prep_plus_first = statistics.mean(s["prep_plus_first_total_ms"] for s in slots)
                delta_c = zb_steady_mean - avg_steady_mean
                q_be = (avg_prep / delta_c) if delta_c > 1e-12 else float("inf")
                deficit_after_p1 = avg_prep_plus_first - zb_first_total
                q_be_full = (
                    (n_eval + deficit_after_p1 / delta_c) if delta_c > 1e-12 else float("inf")
                )

                run_row = {
                    "seed": seed,
                    "budget_events": budget,
                    "actual_df_events": slots[0]["actual_df_events"],
                    "promoted_terms": slots[0]["promoted_terms"],
                    "prep_ms": avg_prep,
                    "first_pass_p50_ms": statistics.mean(s["first_pass_p50_ms"] for s in slots),
                    "first_pass_p99_ms": statistics.mean(s["first_pass_p99_ms"] for s in slots),
                    "first_pass_mean_ms": statistics.mean(s["first_pass_mean_ms"] for s in slots),
                    "steady_p50_ms": statistics.mean(s["steady_p50_ms"] for s in slots),
                    "steady_p99_ms": statistics.mean(s["steady_p99_ms"] for s in slots),
                    "steady_mean_ms": avg_steady_mean,
                    "prep_plus_first_total_ms": avg_prep_plus_first,
                    "break_even_queries": q_be,
                    "break_even_full_queries": q_be_full,
                    "exact_agreement": min(s["exact_agreement"] for s in slots),
                    "abba_reps": slots,
                }
                per_policy_runs[pkey].append(run_row)
                print(
                    f"[E04-ABBA] seed={seed} {pkey:15s}: prom={run_row['promoted_terms']:3d} "
                    f"ev={run_row['actual_df_events']:>7,d}/{budget:>7,d} prep={avg_prep:6.2f}ms "
                    f"p1_P50/99={run_row['first_pass_p50_ms']:.3f}/{run_row['first_pass_p99_ms']:.3f}ms "
                    f"ss_P50/99={run_row['steady_p50_ms']:.3f}/{run_row['steady_p99_ms']:.3f}ms "
                    f"ss_mean={avg_steady_mean:.3f}ms tot1={run_row['prep_plus_first_total_ms']:.1f}ms "
                    f"Q_be={q_be:.0f}",
                    flush=True,
                )

        del base_store
        gc.collect()

    def _agg(runs: List[dict], field: str, dec: int = 3) -> dict:
        vals = [float(r[field]) for r in runs]
        return {
            "mean": round(statistics.mean(vals), dec),
            "std": round(statistics.stdev(vals), dec) if len(vals) > 1 else 0.0,
        }

    labels = {
        "zero_budget": "Zero-Budget (0)",
        "frequency_100k": "Frequency (100K Budget)",
        "adaptive_100k": "Adaptive (100K Budget)",
        "frequency_300k": "Frequency (300K Budget)",
        "adaptive_300k": "Adaptive (300K Budget)",
    }

    zb_steady_mean_overall = statistics.mean(r["steady_mean_ms"] for r in per_policy_runs["zero_budget"])

    summary_rows = []
    for pkey in policy_keys:
        runs = per_policy_runs[pkey]
        prep_agg = _agg(runs, "prep_ms", 2)
        ss_mean_agg = _agg(runs, "steady_mean_ms", 4)
        if pkey == "zero_budget":
            q_be_from_means = 0.0
        else:
            denom = zb_steady_mean_overall - statistics.mean(r["steady_mean_ms"] for r in runs)
            q_be_from_means = round(
                statistics.mean(r["prep_ms"] for r in runs) / denom, 1
            ) if denom > 1e-12 else None

        summary_rows.append(
            {
                "key": pkey,
                "label": labels.get(pkey, pkey),
                "budget_events": runs[0]["budget_events"],
                "actual_df_events": _agg(runs, "actual_df_events", 1),
                "promoted_terms": _agg(runs, "promoted_terms", 1),
                "prep_ms": prep_agg,
                "first_pass_p50_ms": _agg(runs, "first_pass_p50_ms", 3),
                "first_pass_p99_ms": _agg(runs, "first_pass_p99_ms", 3),
                "first_pass_mean_ms": _agg(runs, "first_pass_mean_ms", 4),
                "steady_p50_ms": _agg(runs, "steady_p50_ms", 3),
                "steady_p99_ms": _agg(runs, "steady_p99_ms", 3),
                "steady_mean_ms": ss_mean_agg,
                "prep_plus_first_total_ms": _agg(runs, "prep_plus_first_total_ms", 1),
                "break_even_queries": _agg(runs, "break_even_queries", 1),
                "break_even_full_queries": _agg(runs, "break_even_full_queries", 1),
                "break_even_queries_from_means": q_be_from_means,
                "exact_agreement": round(min(r["exact_agreement"] for r in runs), 4),
                "per_seed": runs,
            }
        )

    return {
        "n_docs": n_docs,
        "n_entities": n_entities,
        "n_warmup": n_warmup,
        "warmup_telemetry_total_terms": 2 * n_warmup,
        "zero_eval_leakage_verified": True,
        "n_eval": n_eval,
        "seeds": list(seeds),
        "budgets": list(budgets),
        "order": "ABBA (Frequency -> Adaptive -> Adaptive -> Frequency)",
        "eager_df_events_mean": round(statistics.mean(eager_df_events_by_seed), 1),
        "rows": summary_rows,
    }


# ---------------------------------------------------------------------------
# Experiment 3 (E08): Isolated-Process Peak RSS Breakdown at 50K
# ---------------------------------------------------------------------------


def _peak_rss_mib() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return ru / (1024.0 * 1024.0)
    return ru / 1024.0


def run_rss_worker(mode: str, n_docs: int = 50000, n_entities: int = 2500, seed: int = 202605) -> None:
    """Executed inside a fresh isolated subprocess to measure exact Peak RSS (MiB)."""
    words, cdf = build_zipf_vocab(10000, alpha=1.1)
    rng = random.Random(seed)
    docs: List[Tuple[str, str, float, float, float]] = []
    for i in range(n_docs):
        ek = f"ent_{i % n_entities}"
        txt = sample_zipf_doc(rng, words, cdf, 10, 18)
        vf = float(1 + (i % 4000))
        vt = vf + float(rng.randint(80, 600)) if (i % 10 < 3) else INF
        tx = float(1000 + i)
        docs.append((ek, txt, vf, vt, tx))

    hot_terms = rng.sample(words[15:350], k=60)
    warmup_qs = [
        (
            " ".join(rng.sample(hot_terms, k=2) if rng.random() < 0.85 else rng.sample(words[20:2000], k=2)),
            float(rng.randint(10, 3900)),
            float(1000 + rng.randint(int(n_docs * 0.2), int(n_docs * 0.85))),
        )
        for _ in range(300)
    ]
    eval_qs = warmup_qs[:50]

    if mode == "temporal_inv_indexed_ndl":
        store = StandaloneTemporalInvIndexedNDL(block_size=256)
        for ek, txt, vf, vt, tx in docs:
            store.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
        for q, vq, tq in eval_qs:
            store.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
        out = {
            "mode": mode,
            "label": "TemporalInv + Indexed $N$/DL (Standalone)",
            "peak_rss_mib": round(_peak_rss_mib(), 2),
            "posting_entries": store.posting_entries(),
            "df_events": 0,
            "promoted_terms": 0,
            "rect_count": store.rect_count(),
        }
    else:
        if mode == "evidence_sharing_ndl":
            store = ChronoSnapshotStore(
                block_size=256, posting_block_size=128, cold_page_size=64,
                df_promote_threshold=32, adaptive_budget_events=0,
            )
            label = "EvidenceSharing + Dual-BIT($N$,DL) (Budget=0)"
        elif mode == "static_hybrid_tau32":
            store = ChronoSnapshotStore(
                block_size=256, posting_block_size=128, cold_page_size=64,
                df_promote_threshold=32,
            )
            label = "Static Hybrid ($\\tau{=}32$)"
        elif mode == "adaptive_300k":
            store = ChronoSnapshotStore(
                block_size=256, posting_block_size=128, cold_page_size=64,
                df_promote_threshold=32, adaptive_budget_events=0,
            )
            label = "Adaptive \\sys{} (300K Budget)"
        elif mode == "eager_dual_bit_tau0":
            store = ChronoSnapshotStore(
                block_size=256, posting_block_size=128, cold_page_size=64,
                df_promote_threshold=0,
            )
            label = "Eager Dual-BIT ($\\tau{=}0$)"
        else:
            raise ValueError(f"Unknown RSS worker mode: {mode}")

        for ek, txt, vf, vt, tx in docs:
            store.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)

        if mode == "adaptive_300k":
            budget_300k = 300000
            store.adaptive_budget_events = budget_300k
            for q, vq, tq in warmup_qs:
                store.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
            store.rebalance_adaptive_index("t0", budget_events=budget_300k)
            assert store.storage_breakdown()["stat_DF_events"] <= budget_300k

        for q, vq, tq in eval_qs:
            store.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)

        sb = store.storage_breakdown()
        out = {
            "mode": mode,
            "label": label,
            "peak_rss_mib": round(_peak_rss_mib(), 2),
            "posting_entries": sb["posting_pairs"],
            "df_events": sb["stat_DF_events"],
            "promoted_terms": sb["promoted_terms"],
            "rect_count": sb["rect_count"],
        }

    print(json.dumps(out), flush=True)


def run_isolated_rss_study(n_docs: int = 50000, n_entities: int = 2500, seed: int = 202605) -> dict:
    modes = [
        "temporal_inv_indexed_ndl",
        "evidence_sharing_ndl",
        "adaptive_300k",
        "static_hybrid_tau32",
        "eager_dual_bit_tau0",
    ]
    rows: List[dict] = []
    script_path = Path(__file__).resolve()
    for mode in modes:
        proc = subprocess.run(
            [
                sys.executable,
                str(script_path),
                "--rss-worker",
                mode,
                "--n-docs",
                str(n_docs),
                "--n-entities",
                str(n_entities),
                "--seed",
                str(seed),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        line = proc.stdout.strip().splitlines()[-1]
        row = json.loads(line)
        rows.append(row)
        print(
            f"[E08 RSS] {mode:26s}: PeakRSS={row['peak_rss_mib']:6.2f} MiB, "
            f"postings={row['posting_entries']:>9,d}, df_ev={row['df_events']:>9,d}, "
            f"prom={row['promoted_terms']:>4d}",
            flush=True,
        )
    return {
        "n_docs": n_docs,
        "n_entities": n_entities,
        "seed": seed,
        "platform": platform.platform(),
        "ru_maxrss_unit": "bytes_to_MiB" if sys.platform == "darwin" else "KiB_to_MiB",
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Auto-Generate paper/generated_crossover_tables.tex
# ---------------------------------------------------------------------------


def generate_crossover_latex_tables(results: dict, out_path: Path) -> None:
    env = results["environment"]
    cross = results["crossover_heatmap"]
    cm = cross["cost_model"]
    pol = results["policy_budget_study"]
    rss = results["isolated_rss_50k"]

    lines: List[str] = [
        "% AUTO-GENERATED by bench/run_crossover_and_policy_study.py from bench/crossover_policy_results.json",
        f"% Timestamp (UTC): {env['timestamp_utc']}",
        f"% snapshot_engine.py SHA256: {env['snapshot_engine_sha256']}",
        "% DO NOT EDIT MANUALLY -- regenerate via: python3 bench/run_crossover_and_policy_study.py",
        "",
    ]

    # -----------------------------------------------------------------------
    # Table A: \TableCrossoverHeatmap (E01: Strict Controlled-Variable Sweep)
    # -----------------------------------------------------------------------
    ph_ev = cm["post_hoc_9cell"]
    min_cross_exact_pct = min(c["exact_agreement"] for c in cross["cells"]) * 100.0
    low_ts = cross["tier_summaries"]["low"]
    high_ts = cross["tier_summaries"]["high"]
    lines.extend([
        "\\newcommand{\\TableCrossoverHeatmap}{%",
        "\\begin{table*}[t]",
        "\\centering",
        (
            f"\\caption{{Controlled-variable 2D Crossover Heatmap at $50\\text{{K}}$ docs ($2{{,}}500$ entities, "
            f"$10\\text{{K}}$ Zipfian vocab, identical texts, identical valid-time starts/widths, and "
            f"${cross['n_queries_per_cell']}$ identical paired rotated queries/cell; "
            f"min exact top-$10$ agreement ${min_cross_exact_pct:.1f}\\%$): "
            f"\\texttt{{TemporalInv + Indexed N/DL}} vs.\\ \\texttt{{EvidenceSharing + Dual-BIT(N,DL)}} (\\texttt{{budget=0}}). "
            f"Varying only finite-interval probability $p_{{\\text{{fin}}}} \\in \\{{0.15, 0.45, 0.90\\}}$ sweeps "
            f"avg.\\ rects/evidence across ${low_ts['avg_rects_per_ev']:.2f}$--${high_ts['avg_rects_per_ev']:.2f}$ "
            f"while holding Ultra-Hot visible matches $M$ stable. "
            f"Operational work counters report exact mean postings visited ($P_r$, $P_e$), "
            f"rectangles checked ($R_{{\\text{{chk}}}}$), and visible matches ($M$) per query "
            f"(max BM25 score diff $< 10^{{-12}}$ across all $9$ cells).}}"
        ),
        "\\label{tab:crossover_heatmap}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llrrrrrrrrr@{}}",
        "\\toprule",
        "Frag.\\ Tier ($p_{\\text{fin}}$, R/Ev) & Term-Freq.\\ Tier & TInv P50 & ES P50 & Speedup & TInv / ES Postings & Mean $P_r$ & Mean $P_e$ & Mean $R_{\\text{chk}}$ & Mean $M$ & Exact \\\\",
        " & (Vocab Ranks) & (ms) & (ms) & (TInv/ES) & (Reduction) & (Visited) & (Visited) & (Rects) & (Matches) & Agree \\\\",
        "\\midrule",
    ])
    for i, c in enumerate(cross["cells"]):
        if i > 0 and i % 3 == 0:
            lines.append("\\midrule")
        ts = cross["tier_summaries"][c["frag_tier"]]
        frag_col = f"{c['frag_label']} ({c['p_fin']:.2f}, {c['avg_rects_per_ev']:.2f})" if i % 3 == 0 else ""
        post_col = (
            f"{c['tinv_postings']:,} / {c['es_postings']:,} (-{ts['posting_reduction_pct']:.1f}\\%)"
            if i % 3 == 0
            else ""
        )
        spd_str = (
            f"\\textbf{{{c['speedup_tinv_over_es']:.2f}$\\times$}}"
            if c["speedup_tinv_over_es"] > 1.0
            else f"{c['speedup_tinv_over_es']:.2f}$\\times$"
        )
        ex_str = f"{c['exact_agreement']*100:.1f}\\%"
        lines.append(
            f"{frag_col} & {c['freq_label']} & {c['tinv_p50_ms']:.3f} & {c['es_p50_ms']:.3f} & "
            f"{spd_str} & {post_col} & {c['mean_P_r']:,.1f} & {c['mean_P_e']:,.1f} & "
            f"{c['mean_R_checked']:,.1f} & {c['mean_M']:,.1f} & {ex_str} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "}",
        "",
    ])

    # -----------------------------------------------------------------------
    # Table B: \TablePolicyBudget (E04/E13: Leakage-Free ABBA Policy Study)
    # -----------------------------------------------------------------------
    min_pol_exact_pct = min(r["exact_agreement"] for r in pol["rows"]) * 100.0
    lines.extend([
        "\\newcommand{\\TablePolicyBudget}{%",
        "\\begin{table*}[t]",
        "\\centering",
        (
            f"\\caption{{Leakage-free ABBA same-budget DF-promotion policy study at $50\\text{{K}}$ docs ($2{{,}}500$ entities, "
            f"${len(pol['seeds'])}$ seeds, ${pol['n_warmup']}$ warmup queries frozen before evaluation + ${pol['n_eval']}$ evaluation "
            f"\\texttt{{snapshot\\_stats()}} queries in ABBA order \\texttt{{Freq}}$\\to$\\texttt{{Adap}}$\\to$\\texttt{{Adap}}$\\to$\\texttt{{Freq}}; "
            f"mean $\\pm$ std). Unified absolute budgets ($100\\text{{K}}$ and $300\\text{{K}}$ live DF events) enforce "
            f"$\\text{{DF events}} \\le \\text{{budget}}$ strictly with min ${min_pol_exact_pct:.1f}\\%$ exact agreement vs.\\ Zero-Budget. "
            f"$Q_{{\\text{{be}}}} = C_{{\\text{{prep}}}} / (\\overline{{C}}_{{\\text{{zero}}}} - \\overline{{C}}_{{\\text{{pol}}}})$ "
            f"denotes steady-state break-even query count.}}"
        ),
        "\\label{tab:policy_budget}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrrrr@{}}",
        "\\toprule",
        "Policy & Promoted & Actual DF Events & Prep & First-Pass P50 / P99 & Steady P50 / P99 & Prep + First-Pass & Break-Even & Exact \\\\",
        " & Terms & (Strict $\\le$ Budget) & (ms) & (ms) & (ms) & Total (ms) & $Q_{\\text{be}}$ & Agree \\\\",
        "\\midrule",
    ])
    for r in pol["rows"]:
        prom = f"{r['promoted_terms']['mean']:.1f}"
        ev = f"{r['actual_df_events']['mean']:,.0f}"
        prep = f"${r['prep_ms']['mean']:.2f} \\pm {r['prep_ms']['std']:.2f}$"
        fp = f"{r['first_pass_p50_ms']['mean']:.3f} / {r['first_pass_p99_ms']['mean']:.3f}"
        ss = f"{r['steady_p50_ms']['mean']:.3f} / {r['steady_p99_ms']['mean']:.3f}"
        tot = f"${r['prep_plus_first_total_ms']['mean']:.1f} \\pm {r['prep_plus_first_total_ms']['std']:.1f}$"
        if r["key"] == "zero_budget":
            qbe = "---"
        else:
            qbe = f"{r['break_even_queries']['mean']:,.0f}"
        ex = f"{r['exact_agreement']*100:.1f}\\%"
        lbl = f"\\textbf{{{r['label']}}}" if r["key"].startswith("adaptive") else r["label"]
        lines.append(f"{lbl} & {prom} & {ev} & {prep} & {fp} & {ss} & {tot} & {qbe} & {ex} \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "}",
        "",
    ])

    # -----------------------------------------------------------------------
    # Table C: \TableIsolatedRSS (E08)
    # -----------------------------------------------------------------------
    lines.extend([
        "\\newcommand{\\TableIsolatedRSS}{%",
        "\\begin{table}[t]",
        "\\centering",
        (
            f"\\caption{{Isolated-process Peak RSS breakdown at $50\\text{{K}}$ docs ($2{{,}}500$ entities, "
            f"fresh subprocess per configuration via \\texttt{{ru\\_maxrss}} after $50$ \\texttt{{recall()}} queries; "
            f"Adaptive uses the unified $300\\text{{K}}$ live DF-event budget).}}"
        ),
        "\\label{tab:isolated_rss}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Configuration & Peak RSS & Posting & DF Events & Promoted \\\\",
        " & (MiB) & Entries & (Live) & Terms \\\\",
        "\\midrule",
    ])
    for r in rss["rows"]:
        is_adap = r["mode"] == "adaptive_300k"
        lbl = f"\\textbf{{{r['label']}}}" if is_adap else r["label"]
        rss_str = f"\\textbf{{{r['peak_rss_mib']:.2f}}}" if is_adap else f"{r['peak_rss_mib']:.2f}"
        lines.append(
            f"{lbl} & {rss_str} & {r['posting_entries']:,} & {r['df_events']:,} & {r['promoted_terms']:,} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
        "}",
        "",
    ])

    out_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Auto-Generate paper/generated_crossover_numbers.tex
# ---------------------------------------------------------------------------


def _fmt_int_tex(val: float) -> str:
    return f"{int(round(val)):,}".replace(",", "{,}")


def generate_crossover_numbers_tex(results: dict, out_path: Path) -> None:
    """Emit auto-generated \\newcommand macros for all crossover, ABBA policy, and RSS numbers."""
    env = results["environment"]
    cross = results["crossover_heatmap"]
    cm = cross["cost_model"]
    pol = results["policy_budget_study"]
    rss = results["isolated_rss_50k"]

    lines: List[str] = [
        "% AUTO-GENERATED by bench/run_crossover_and_policy_study.py from bench/crossover_policy_results.json",
        f"% Timestamp (UTC): {env['timestamp_utc']}",
        f"% snapshot_engine.py SHA256: {env['snapshot_engine_sha256']}",
        "% DO NOT EDIT MANUALLY -- regenerate via: python3 bench/run_crossover_and_policy_study.py",
        "",
        "% --- E01: Controlled-Variable 2D Crossover Heatmap (50K docs, 2,500 entities) ---",
        f"\\newcommand{{\\NumCrossQueriesPerCell}}{{{cross['n_queries_per_cell']}}}",
    ]

    min_cross_exact = min(c["exact_agreement"] for c in cross["cells"]) * 100.0
    min_cross_spd = min(c["speedup_tinv_over_es"] for c in cross["cells"])
    max_cross_spd = max(c["speedup_tinv_over_es"] for c in cross["cells"])
    min_post_red = min(ts["posting_reduction_pct"] for ts in cross["tier_summaries"].values())
    max_post_red = max(ts["posting_reduction_pct"] for ts in cross["tier_summaries"].values())
    max_score_diff = float(cross.get("max_score_diff", max(c.get("max_score_diff", 0.0) for c in cross["cells"])))
    lines.extend([
        f"\\newcommand{{\\NumCrossMinExactPct}}{{{min_cross_exact:.1f}\\%}}",
        f"\\newcommand{{\\NumCrossMinSpeedup}}{{{min_cross_spd:.2f}$\\times$}}",
        f"\\newcommand{{\\NumCrossMaxSpeedup}}{{{max_cross_spd:.2f}$\\times$}}",
        f"\\newcommand{{\\NumCrossMinPostRed}}{{{min_post_red:.1f}\\%}}",
        f"\\newcommand{{\\NumCrossMaxPostRed}}{{{max_post_red:.1f}\\%}}",
        f"\\newcommand{{\\NumCrossMaxScoreDiff}}{{{max_score_diff:.2e}}}",
    ])

    tier_tex_names = {"low": "Low", "medium": "Med", "high": "High"}
    freq_tex_names = {"ultra_hot": "Hot", "mid_freq": "Mid", "tail": "Tail"}

    for tkey, tname in tier_tex_names.items():
        ts = cross["tier_summaries"][tkey]
        lines.extend([
            f"\\newcommand{{\\NumCross{tname}RectsPerEv}}{{{ts['avg_rects_per_ev']:.2f}}}",
            f"\\newcommand{{\\NumCross{tname}MaxRects}}{{{ts['max_rects_single_ev']}}}",
            f"\\newcommand{{\\NumCross{tname}TInvPostings}}{{{_fmt_int_tex(ts['tinv_postings'])}}}",
            f"\\newcommand{{\\NumCross{tname}ESPostings}}{{{_fmt_int_tex(ts['es_postings'])}}}",
            f"\\newcommand{{\\NumCross{tname}PostRedPct}}{{{ts['posting_reduction_pct']:.1f}\\%}}",
        ])

    for c in cross["cells"]:
        tn = tier_tex_names[c["frag_tier"]]
        fn = freq_tex_names[c["freq_tier"]]
        prefix = f"NumCross{tn}{fn}"
        lines.extend([
            f"\\newcommand{{\\{prefix}TInvPFiftyMs}}{{{c['tinv_p50_ms']:.3f}}}",
            f"\\newcommand{{\\{prefix}ESPFiftyMs}}{{{c['es_p50_ms']:.3f}}}",
            f"\\newcommand{{\\{prefix}Speedup}}{{{c['speedup_tinv_over_es']:.2f}$\\times$}}",
            f"\\newcommand{{\\{prefix}MeanPr}}{{{c['mean_P_r']:,.1f}}}".replace(",", "{,}"),
            f"\\newcommand{{\\{prefix}MeanPe}}{{{c['mean_P_e']:,.1f}}}".replace(",", "{,}"),
            f"\\newcommand{{\\{prefix}MeanRchk}}{{{c['mean_R_checked']:,.1f}}}".replace(",", "{,}"),
            f"\\newcommand{{\\{prefix}MeanM}}{{{c['mean_M']:,.1f}}}".replace(",", "{,}"),
        ])

    ph = cm["post_hoc_9cell"]
    lines.extend([
        f"\\newcommand{{\\NumCrossOlsIntervalRSq}}{{{ph['interval_r2']:.3f}}}",
        f"\\newcommand{{\\NumCrossOlsSharedRSq}}{{{ph['shared_r2']:.3f}}}",
        f"\\newcommand{{\\NumCrossOlsIntervalMapePct}}{{{ph['interval_mape_pct']:.1f}\\%}}",
        f"\\newcommand{{\\NumCrossOlsSharedMapePct}}{{{ph['shared_mape_pct']:.1f}\\%}}",
        "",
        "% --- E04/E13: Leakage-Free ABBA Same-Budget Policy Study (100K & 300K DF Events) ---",
        f"\\newcommand{{\\NumPolWarmupQueries}}{{{pol['n_warmup']}}}",
        f"\\newcommand{{\\NumPolEvalQueries}}{{{pol['n_eval']}}}",
        f"\\newcommand{{\\NumPolSeeds}}{{{len(pol['seeds'])}}}",
        f"\\newcommand{{\\NumPolEagerDfEventsMean}}{{{_fmt_int_tex(pol['eager_df_events_mean'])}}}",
    ])

    pol_tex_names = {
        "zero_budget": "Zero",
        "frequency_100k": "FreqHundredK",
        "adaptive_100k": "AdapHundredK",
        "frequency_300k": "FreqThreeHundredK",
        "adaptive_300k": "AdapThreeHundredK",
    }
    for r in pol["rows"]:
        pname = pol_tex_names[r["key"]]
        prefix = f"NumPol{pname}"
        lines.extend([
            f"\\newcommand{{\\{prefix}Promoted}}{{{r['promoted_terms']['mean']:.1f}}}",
            f"\\newcommand{{\\{prefix}DfEvents}}{{{_fmt_int_tex(r['actual_df_events']['mean'])}}}",
            f"\\newcommand{{\\{prefix}PrepMs}}{{{r['prep_ms']['mean']:.2f}}}",
            f"\\newcommand{{\\{prefix}PrepMeanStdMs}}{{${r['prep_ms']['mean']:.2f} \\pm {r['prep_ms']['std']:.2f}$}}",
            f"\\newcommand{{\\{prefix}FirstPFiftyMs}}{{{r['first_pass_p50_ms']['mean']:.3f}}}",
            f"\\newcommand{{\\{prefix}FirstPNineNineMs}}{{{r['first_pass_p99_ms']['mean']:.3f}}}",
            f"\\newcommand{{\\{prefix}SteadyPFiftyMs}}{{{r['steady_p50_ms']['mean']:.3f}}}",
            f"\\newcommand{{\\{prefix}SteadyPNineNineMs}}{{{r['steady_p99_ms']['mean']:.3f}}}",
            f"\\newcommand{{\\{prefix}SteadyMeanMs}}{{{r['steady_mean_ms']['mean']:.3f}}}",
            f"\\newcommand{{\\{prefix}PrepPlusFirstMs}}{{{r['prep_plus_first_total_ms']['mean']:.1f}}}",
            f"\\newcommand{{\\{prefix}BreakEvenQ}}{{{_fmt_int_tex(r['break_even_queries']['mean'])}}}",
            f"\\newcommand{{\\{prefix}BreakEvenFullQ}}{{{_fmt_int_tex(r.get('break_even_full_queries', r['break_even_queries'])['mean'])}}}",
            f"\\newcommand{{\\{prefix}ExactPct}}{{{r['exact_agreement']*100:.1f}\\%}}",
        ])

    pol_by_key = {r["key"]: r for r in pol["rows"]}
    be_full_vals = [
        pol_by_key[k].get("break_even_full_queries", pol_by_key[k]["break_even_queries"])["mean"]
        for k in ("frequency_100k", "adaptive_100k", "frequency_300k", "adaptive_300k")
        if k in pol_by_key
    ]
    lines.extend([
        f"\\newcommand{{\\NumBeFullFreqOne}}{{{_fmt_int_tex(pol_by_key['frequency_100k'].get('break_even_full_queries', pol_by_key['frequency_100k']['break_even_queries'])['mean'])}}}",
        f"\\newcommand{{\\NumBeFullAdapOne}}{{{_fmt_int_tex(pol_by_key['adaptive_100k'].get('break_even_full_queries', pol_by_key['adaptive_100k']['break_even_queries'])['mean'])}}}",
        f"\\newcommand{{\\NumBeFullFreqThree}}{{{_fmt_int_tex(pol_by_key['frequency_300k'].get('break_even_full_queries', pol_by_key['frequency_300k']['break_even_queries'])['mean'])}}}",
        f"\\newcommand{{\\NumBeFullAdapThree}}{{{_fmt_int_tex(pol_by_key['adaptive_300k'].get('break_even_full_queries', pol_by_key['adaptive_300k']['break_even_queries'])['mean'])}}}",
        f"\\newcommand{{\\NumBeRangeMin}}{{{_fmt_int_tex(min(be_full_vals))}}}",
        f"\\newcommand{{\\NumBeRangeMax}}{{{_fmt_int_tex(max(be_full_vals))}}}",
    ])

    lines.extend([
        "",
        "% --- E08: Isolated-Process Peak RSS Breakdown (50K docs, fresh subprocesses) ---",
    ])
    rss_tex_names = {
        "temporal_inv_indexed_ndl": "TInvIdxNdl",
        "evidence_sharing_ndl": "EvShareZero",
        "adaptive_300k": "AdapThreeHundredK",
        "static_hybrid_tau32": "StaticHybrid",
        "eager_dual_bit_tau0": "EagerDualBit",
    }
    rss_by_mode = {r["mode"]: r for r in rss["rows"]}
    for r in rss["rows"]:
        rname = rss_tex_names[r["mode"]]
        prefix = f"NumRss{rname}"
        lines.extend([
            f"\\newcommand{{\\{prefix}Mib}}{{{r['peak_rss_mib']:.2f}}}",
            f"\\newcommand{{\\{prefix}Postings}}{{{_fmt_int_tex(r['posting_entries'])}}}",
            f"\\newcommand{{\\{prefix}DfEvents}}{{{_fmt_int_tex(r['df_events'])}}}",
            f"\\newcommand{{\\{prefix}Promoted}}{{{_fmt_int_tex(r['promoted_terms'])}}}",
        ])

    tinv_rss = rss_by_mode["temporal_inv_indexed_ndl"]["peak_rss_mib"]
    zero_rss = rss_by_mode["evidence_sharing_ndl"]["peak_rss_mib"]
    adap_rss = rss_by_mode["adaptive_300k"]["peak_rss_mib"]
    eager_rss = rss_by_mode["eager_dual_bit_tau0"]["peak_rss_mib"]
    static_rss = rss_by_mode["static_hybrid_tau32"]["peak_rss_mib"]
    rss_save_vs_eager_pct = 100.0 * (1.0 - adap_rss / max(1e-9, eager_rss))
    rss_save_vs_static_pct = 100.0 * (1.0 - adap_rss / max(1e-9, static_rss))
    rss_zero_vs_tinv_pct = 100.0 * (1.0 - zero_rss / max(1e-9, tinv_rss))
    rss_zero_vs_eager_pct = 100.0 * (1.0 - zero_rss / max(1e-9, eager_rss))
    lines.extend([
        f"\\newcommand{{\\NumRssAdapSavingsVsEagerPct}}{{{rss_save_vs_eager_pct:.1f}\\%}}",
        f"\\newcommand{{\\NumRssAdapSavingsVsStaticPct}}{{{rss_save_vs_static_pct:.1f}\\%}}",
        f"\\newcommand{{\\NumRssZeroVsTinvPct}}{{{rss_zero_vs_tinv_pct:.1f}\\%}}",
        f"\\newcommand{{\\NumRssZeroVsEagerPct}}{{{rss_zero_vs_eager_pct:.1f}\\%}}",
        "",
    ])

    out_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="ChronoLSM Crossover, ABBA Policy, and Isolated RSS Study")
    parser.add_argument("--rss-worker", type=str, default=None, help="Internal subprocess mode for E08")
    parser.add_argument(
        "--regen-only",
        "--tables-only",
        dest="regen_only",
        action="store_true",
        help="Regenerate paper/generated_crossover_tables.tex and paper/generated_crossover_numbers.tex from existing JSON.",
    )
    parser.add_argument("--n-docs", type=int, default=50000)
    parser.add_argument("--n-entities", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=202605)
    args = parser.parse_args()

    json_out = ROOT / "bench" / "crossover_policy_results.json"
    tex_out = ROOT / "paper" / "generated_crossover_tables.tex"
    nums_out = ROOT / "paper" / "generated_crossover_numbers.tex"

    if args.regen_only:
        results = json.loads(json_out.read_text(encoding="utf-8"))
        generate_crossover_latex_tables(results, tex_out)
        generate_crossover_numbers_tex(results, nums_out)
        print(f"Regenerated {tex_out} & {nums_out} from {json_out}", flush=True)
        return

    if args.rss_worker is not None:
        run_rss_worker(args.rss_worker, n_docs=args.n_docs, n_entities=args.n_entities, seed=args.seed)
        return

    t_all = time.perf_counter()
    words, cdf = build_zipf_vocab(10000, alpha=1.1)

    engine_path = ROOT / "chrono_lsm" / "snapshot_engine.py"
    env = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "snapshot_engine_sha256": hashlib.sha256(engine_path.read_bytes()).hexdigest(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }

    print("=== Running E01: Strict Controlled-Variable 2D Crossover Heatmap ===", flush=True)
    crossover = run_crossover_heatmap(words, cdf, n_docs=args.n_docs, n_queries_per_cell=100)

    print("\n=== Running E04/E13: Leakage-Free ABBA Same-Budget Policy Study (3 seeds, 100K & 300K) ===", flush=True)
    policy = run_policy_budget_study(
        words, cdf, n_docs=args.n_docs, n_entities=args.n_entities,
        n_warmup=300, n_eval=500, seeds=(202605, 202606, 202607), budgets=(100000, 300000),
    )

    print("\n=== Running E08: Isolated-Process Peak RSS Breakdown (50K, Adaptive 300K) ===", flush=True)
    rss = run_isolated_rss_study(n_docs=args.n_docs, n_entities=args.n_entities, seed=202605)

    results = {
        "metadata": {
            "snapshot_engine_sha256": env["snapshot_engine_sha256"],
            "timestamp_utc": env["timestamp_utc"],
        },
        "environment": env,
        "total_runtime_s": round(time.perf_counter() - t_all, 2),
        "crossover_heatmap": crossover,
        "policy_budget_study": policy,
        "isolated_rss_50k": rss,
    }

    json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    generate_crossover_latex_tables(results, tex_out)

    generate_crossover_numbers_tex(results, nums_out)

    print(
        f"\nDONE in {results['total_runtime_s']:.1f}s -> {json_out}, {tex_out} & {nums_out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
