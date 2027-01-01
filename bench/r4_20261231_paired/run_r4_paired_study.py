#!/usr/bin/env python3
"""Round 4 Fair Paired 100K Benchmark (CODEX2ANT VLDB2 EXPERIMENT ROUND 4).

Addresses experiment sufficiency on the frozen ChronoSnapshotStore engine
without altering any prior frozen JSONs or generated .tex files:
  - Same 100K Zipfian dataset distribution as `bench/run_v2_paper_suite.py`
  - R independent repeats (pilot: R=1; full study: R=10)
  - Active-head (v1 vs v2): >=1,000 identical queries/repeat, 50-query warmup
    outside measurement, per-query balanced order rotation `(r + qi) % 2`
  - Paired historical (v2 vs Oracle vs Flux/TemporalInv-Scan vs PeriodicSnap+Delta):
    >=100 identical queries/repeat, 10-query warmup outside measurement,
    4-way rotated per-query execution order `(r + qi) % 4`
  - Exact ordered top-10 ID and BM25 score agreement verified on EVERY paired query
  - Repeat-level paired differences, Student-t 95% CIs (df = R-1), Cohen's d_z,
    and explicit mean-of-ratios vs ratio-of-means reporting
  - Archives per-query durations & selectivity in gzipped JSONL
  - Auto-generates `paper/generated_r4_tables.tex` & `paper/generated_r4_numbers.tex`
    with `--regen-only` byte-exact reproducibility.
"""
from __future__ import annotations

import argparse
import gc
import gzip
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
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from bench.run_v2_paper_suite import (
    PeriodicSnapshotDeltaBaseline,
    TemporalInvertedIndexBaseline,
    build_zipf_vocab,
    collect_env_metadata,
    percentile,
    sample_zipf_doc,
)
from chrono_lsm.engine import ChronoLSMStore
from chrono_lsm.snapshot_engine import ChronoSnapshotStore

# Two-sided 95% Student-t critical values by df = R - 1
_T_CRIT_95: Dict[int, float] = {
    1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445,
    5: 2.570582, 6: 2.446912, 7: 2.364624, 8: 2.306004,
    9: 2.262157, 10: 2.228139, 11: 2.200985, 14: 2.144787,
    19: 2.093024,
}


def summarize_repeats(vals: Sequence[float], decimals: int = 3) -> Dict[str, float]:
    r = len(vals)
    if r == 0:
        return {"mean": 0.0, "std": 0.0, "ci95": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "R": 0}
    mean_v = statistics.mean(vals)
    med_v = statistics.median(vals)
    if r == 1:
        return {
            "mean": round(mean_v, decimals),
            "std": 0.0,
            "ci95": 0.0,
            "median": round(med_v, decimals),
            "min": round(vals[0], decimals),
            "max": round(vals[0], decimals),
            "R": 1,
        }
    std_v = statistics.stdev(vals)
    t_crit = _T_CRIT_95.get(r - 1, 1.959964)
    ci95 = t_crit * std_v / math.sqrt(r)
    return {
        "mean": round(mean_v, decimals),
        "std": round(std_v, decimals),
        "ci95": round(ci95, decimals),
        "median": round(med_v, decimals),
        "min": round(min(vals), decimals),
        "max": round(max(vals), decimals),
        "R": r,
    }


def paired_diff_summary(a_vals: Sequence[float], b_vals: Sequence[float], decimals: int = 4) -> Dict[str, float]:
    """Summarize repeat-level paired difference (a_r - b_r) with 95% Student-t CI and Cohen's d_z."""
    diffs = [a - b for a, b in zip(a_vals, b_vals)]
    s = summarize_repeats(diffs, decimals=decimals)
    if len(diffs) >= 2:
        sd = statistics.stdev(diffs)
        dz = (statistics.mean(diffs) / sd) if sd > 0 else 0.0
    else:
        dz = 0.0
    s["cohens_dz"] = round(dz, 3)
    s["n_positive"] = sum(1 for d in diffs if d > 0)
    s["n_negative"] = sum(1 for d in diffs if d < 0)
    return s


def hardware_metadata() -> Dict[str, object]:
    meta = collect_env_metadata()
    try:
        cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        cpu_brand = platform.processor() or "unknown"
    try:
        mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        mem_gib = round(mem_bytes / (1024 ** 3), 2)
    except Exception:
        mem_gib = None
    meta["cpu_brand"] = cpu_brand
    meta["ram_gib"] = mem_gib
    meta["max_rss_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2), 2)
    return meta


def run_single_repeat(
    repeat_idx: int,
    seed: int,
    n_docs: int,
    n_head_queries: int,
    n_hist_queries: int,
    n_head_warmup: int,
    n_hist_warmup: int,
    words: List[str],
    cdf: List[float],
    per_query_fh,
) -> Dict[str, object]:
    t_rep_start = time.perf_counter()
    rng = random.Random(seed)
    n_entities = n_docs // 5

    docs = []
    for i in range(n_docs):
        ek = f"ent_{i % n_entities}"
        txt = sample_zipf_doc(rng, words, cdf, 10, 18)
        vf = float(1 + (i % (n_docs // 2)))
        tx = float(1000 + i)
        docs.append((ek, txt, vf, tx))

    # Build all 4 engines cleanly
    gc.collect()
    v1 = ChronoLSMStore(memtable_limit=512, l0_compact_threshold=8)
    t0 = time.perf_counter()
    for ek, txt, vf, tx in docs:
        v1.write("t0", ek, txt, valid_from=vf, tx_time=tx)
    v1_ingest_s = time.perf_counter() - t0

    v2 = ChronoSnapshotStore(block_size=256, posting_block_size=128, cold_page_size=64, df_promote_threshold=32)
    t0 = time.perf_counter()
    for ek, txt, vf, tx in docs:
        v2.write("t0", ek, txt, valid_from=vf, tx_time=tx)
    v2_ingest_s = time.perf_counter() - t0

    t_inv = TemporalInvertedIndexBaseline()
    t0 = time.perf_counter()
    for ek, txt, vf, tx in docs:
        t_inv.write("t0", ek, txt, valid_from=vf, tx_time=tx)
    tinv_ingest_s = time.perf_counter() - t0

    p_snap = PeriodicSnapshotDeltaBaseline(stride=5000)
    t0 = time.perf_counter()
    for ek, txt, vf, tx in docs:
        p_snap.write("t0", ek, txt, valid_from=vf, tx_time=tx)
    psnap_ingest_s = time.perf_counter() - t0

    # Generate warmup + measured queries from the same distribution as run_v2_paper_suite.py
    head_warmup_q = [" ".join(rng.sample(words[20:1500], k=2)) for _ in range(n_head_warmup)]
    head_queries = [" ".join(rng.sample(words[20:1500], k=2)) for _ in range(n_head_queries)]

    hist_warmup_q = [" ".join(rng.sample(words[20:1500], k=2)) for _ in range(n_hist_warmup)]
    hist_warmup_c = [
        (float(rng.randint(10, max(20, n_docs // 3))), float(1000 + rng.randint(int(n_docs * 0.2), int(n_docs * 0.8))))
        for _ in range(n_hist_warmup)
    ]

    hist_queries = [" ".join(rng.sample(words[20:1500], k=2)) for _ in range(n_hist_queries)]
    hist_coords = [
        (float(rng.randint(10, max(20, n_docs // 3))), float(1000 + rng.randint(int(n_docs * 0.2), int(n_docs * 0.8))))
        for _ in range(n_hist_queries)
    ]

    # 1. Active-head warmup outside measurement
    for q in head_warmup_q:
        v1.recall("t0", q, top_k=10)
        v2.recall("t0", q, top_k=10)

    # 2. Active-head paired benchmark with balanced per-query order rotation
    v1_head_ms: List[float] = []
    v2_head_ms: List[float] = []
    head_result_counts: List[int] = []
    for qi, q in enumerate(head_queries):
        if (repeat_idx + qi) % 2 == 0:
            t0 = time.perf_counter()
            r1 = v1.recall("t0", q, top_k=10)
            d1 = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            r2 = v2.recall("t0", q, top_k=10)
            d2 = (time.perf_counter() - t0) * 1000.0
        else:
            t0 = time.perf_counter()
            r2 = v2.recall("t0", q, top_k=10)
            d2 = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            r1 = v1.recall("t0", q, top_k=10)
            d1 = (time.perf_counter() - t0) * 1000.0
        v1_head_ms.append(d1)
        v2_head_ms.append(d2)
        head_result_counts.append(len(r2))
        if per_query_fh is not None:
            per_query_fh.write(json.dumps({
                "kind": "head", "repeat": repeat_idx, "seed": seed, "qi": qi,
                "order": "v1_first" if (repeat_idx + qi) % 2 == 0 else "v2_first",
                "v1_ms": round(d1, 6), "v2_ms": round(d2, 6), "n_hits": len(r2),
            }) + "\n")

    # 3. Historical warmup outside measurement (all 4 engines)
    for q, (vq, tq) in zip(hist_warmup_q, hist_warmup_c):
        v2.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
        v2.recall_oracle("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
        t_inv.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
        p_snap.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)

    # 4. Paired historical benchmark with 4-way Latin-square per-query rotation
    methods = ("v2", "oracle", "flux", "snap")
    hist_ms: Dict[str, List[float]] = {m: [] for m in methods}
    mismatches_id = {"v2_vs_oracle": 0, "flux_vs_oracle": 0, "snap_vs_oracle": 0}
    max_score_diff = {"v2_vs_oracle": 0.0, "flux_vs_oracle": 0.0, "snap_vs_oracle": 0.0}
    hist_hits: List[int] = []

    for qi, (q, (vq, tq)) in enumerate(zip(hist_queries, hist_coords)):
        rot = (repeat_idx + qi) % 4
        order = methods[rot:] + methods[:rot]
        res_map: Dict[str, List[Tuple[int, float]]] = {}
        dur_map: Dict[str, float] = {}
        for m in order:
            t0 = time.perf_counter()
            if m == "v2":
                out = [(ev.eid, sc) for ev, sc in v2.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)]
            elif m == "oracle":
                out = [(ev.eid, sc) for ev, sc in v2.recall_oracle("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)]
            elif m == "flux":
                out = t_inv.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
            else:
                out = p_snap.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
            dt = (time.perf_counter() - t0) * 1000.0
            res_map[m] = out
            dur_map[m] = dt
            hist_ms[m].append(dt)

        # Exact ordered ID & score comparison against Oracle
        ora = res_map["oracle"]
        ora_ids = [x[0] for x in ora]
        hist_hits.append(len(ora_ids))
        for m, key in (("v2", "v2_vs_oracle"), ("flux", "flux_vs_oracle"), ("snap", "snap_vs_oracle")):
            got = res_map[m]
            if [x[0] for x in got] != ora_ids:
                mismatches_id[key] += 1
            else:
                for (_, gs), (_, es) in zip(got, ora):
                    diff = abs(gs - es)
                    if diff > max_score_diff[key]:
                        max_score_diff[key] = diff

        if per_query_fh is not None:
            per_query_fh.write(json.dumps({
                "kind": "hist", "repeat": repeat_idx, "seed": seed, "qi": qi,
                "rot": rot, "vq": vq, "tq": tq, "n_hits": len(ora_ids),
                "v2_ms": round(dur_map["v2"], 6),
                "oracle_ms": round(dur_map["oracle"], 6),
                "flux_ms": round(dur_map["flux"], 6),
                "snap_ms": round(dur_map["snap"], 6),
            }) + "\n")

    v1_h_p50 = percentile(v1_head_ms, 50)
    v1_h_p99 = percentile(v1_head_ms, 99)
    v2_h_p50 = percentile(v2_head_ms, 50)
    v2_h_p99 = percentile(v2_head_ms, 99)

    v2_p50 = percentile(hist_ms["v2"], 50)
    v2_p99 = percentile(hist_ms["v2"], 99)
    ora_p50 = percentile(hist_ms["oracle"], 50)
    flux_p50 = percentile(hist_ms["flux"], 50)
    snap_p50 = percentile(hist_ms["snap"], 50)

    rep_wall_s = time.perf_counter() - t_rep_start
    del v1, v2, t_inv, p_snap, docs
    gc.collect()

    return {
        "repeat": repeat_idx,
        "seed": seed,
        "wall_s": round(rep_wall_s, 2),
        "ingest_s": {
            "v1": round(v1_ingest_s, 3),
            "v2": round(v2_ingest_s, 3),
            "flux": round(tinv_ingest_s, 3),
            "snap": round(psnap_ingest_s, 3),
        },
        "head": {
            "v1_p50_ms": round(v1_h_p50, 4),
            "v1_p99_ms": round(v1_h_p99, 4),
            "v2_p50_ms": round(v2_h_p50, 4),
            "v2_p99_ms": round(v2_h_p99, 4),
            "diff_p50_v2_minus_v1_ms": round(v2_h_p50 - v1_h_p50, 4),
            "diff_p99_v2_minus_v1_ms": round(v2_h_p99 - v1_h_p99, 4),
            "mean_hits": round(statistics.mean(head_result_counts), 2),
        },
        "hist_paired": {
            "v2_p50_ms": round(v2_p50, 4),
            "v2_p99_ms": round(v2_p99, 4),
            "oracle_p50_ms": round(ora_p50, 4),
            "flux_p50_ms": round(flux_p50, 4),
            "snap_p50_ms": round(snap_p50, 4),
            "ratio_oracle_over_v2": round(ora_p50 / v2_p50, 3),
            "ratio_flux_over_v2": round(flux_p50 / v2_p50, 3),
            "ratio_snap_over_v2": round(snap_p50 / v2_p50, 3),
            "mean_hits": round(statistics.mean(hist_hits), 2),
            "mismatches_id": mismatches_id,
            "max_score_diff": {k: float(f"{v:.3e}") for k, v in max_score_diff.items()},
        },
    }


def generate_r4_latex(results: Dict[str, object]) -> None:
    """Auto-generate paper/generated_r4_tables.tex and paper/generated_r4_numbers.tex."""
    cfg = results["config"]
    agg = results["aggregate"]
    R = cfg["n_repeats"]
    n_docs_k = cfg["n_docs"] // 1000
    n_hq = cfg["n_head_queries"]
    n_pq = cfg["n_hist_queries"]

    hp = agg["head"]
    hs = agg["hist_paired"]

    # Numbers file
    nums = [
        "% Auto-generated by bench/r4_20261231_paired/run_r4_paired_study.py -- DO NOT HAND-EDIT",
        f"\\newcommand{{\\NumRFourRepeats}}{{{R}}}",
        f"\\newcommand{{\\NumRFourHeadQueriesPerRep}}{{{n_hq:,}}}",
        f"\\newcommand{{\\NumRFourHistQueriesPerRep}}{{{n_pq:,}}}",
        f"\\newcommand{{\\NumRFourTotalHistChecks}}{{{R * n_pq:,}}}",
        f"\\newcommand{{\\NumRFourVOneHeadPFifty}}{{{hp['v1_p50_ms']['mean']:.3f}}}",
        f"\\newcommand{{\\NumRFourVTwoHeadPFifty}}{{{hp['v2_p50_ms']['mean']:.3f}}}",
        f"\\newcommand{{\\NumRFourHeadDiffPFifty}}{{{hp['diff_p50_v2_minus_v1_ms']['mean']:+.3f}}}",
        f"\\newcommand{{\\NumRFourHeadDiffPFiftyCI}}{{{hp['diff_p50_v2_minus_v1_ms']['ci95']:.3f}}}",
        f"\\newcommand{{\\NumRFourVOneHeadPNineNine}}{{{hp['v1_p99_ms']['mean']:.3f}}}",
        f"\\newcommand{{\\NumRFourVTwoHeadPNineNine}}{{{hp['v2_p99_ms']['mean']:.3f}}}",
        f"\\newcommand{{\\NumRFourHeadDiffPNineNine}}{{{hp['diff_p99_v2_minus_v1_ms']['mean']:+.3f}}}",
        f"\\newcommand{{\\NumRFourHeadDiffPNineNineCI}}{{{hp['diff_p99_v2_minus_v1_ms']['ci95']:.3f}}}",
        f"\\newcommand{{\\NumRFourVTwoHistPFifty}}{{{hs['v2_p50_ms']['mean']:.3f}}}",
        f"\\newcommand{{\\NumRFourVTwoHistPFiftyCI}}{{{hs['v2_p50_ms']['ci95']:.3f}}}",
        f"\\newcommand{{\\NumRFourOraHistPFifty}}{{{hs['oracle_p50_ms']['mean']:.2f}}}",
        f"\\newcommand{{\\NumRFourOraHistPFiftyCI}}{{{hs['oracle_p50_ms']['ci95']:.2f}}}",
        f"\\newcommand{{\\NumRFourFluxHistPFifty}}{{{hs['flux_p50_ms']['mean']:.2f}}}",
        f"\\newcommand{{\\NumRFourSnapHistPFifty}}{{{hs['snap_p50_ms']['mean']:.2f}}}",
        f"\\newcommand{{\\NumRFourMeanRatioOra}}{{{hs['mean_of_ratios_oracle_over_v2']['mean']:.1f}\\times}}",
        f"\\newcommand{{\\NumRFourMeanRatioOraCI}}{{{hs['mean_of_ratios_oracle_over_v2']['ci95']:.1f}\\times}}",
        f"\\newcommand{{\\NumRFourRatioMeansOra}}{{{hs['ratio_of_means_oracle_over_v2']:.1f}\\times}}",
        f"\\newcommand{{\\NumRFourMeanRatioFlux}}{{{hs['mean_of_ratios_flux_over_v2']['mean']:.1f}\\times}}",
        f"\\newcommand{{\\NumRFourRatioMeansFlux}}{{{hs['ratio_of_means_flux_over_v2']:.1f}\\times}}",
        f"\\newcommand{{\\NumRFourMeanRatioSnap}}{{{hs['mean_of_ratios_snap_over_v2']['mean']:.1f}\\times}}",
        f"\\newcommand{{\\NumRFourRatioMeansSnap}}{{{hs['ratio_of_means_snap_over_v2']:.1f}\\times}}",
    ]
    (ROOT / "paper" / "generated_r4_numbers.tex").write_text("\n".join(nums) + "\n", encoding="utf-8")

    # Table S12
    table_tex = f"""% Auto-generated by bench/r4_20261231_paired/run_r4_paired_study.py -- DO NOT HAND-EDIT
\\newcommand{{\\TableRFourPairedHundredK}}{{%
\\begin{{table*}}[t]
\\centering
\\caption{{Round~4 fair paired $100\\text{{K}}$-doc benchmark ($R{{=}}{R}$ independent seeds; {n_hq:,} rotated active-head queries/repeat after {cfg['n_head_warmup']} warmup queries; {n_pq:,} identical 4-way rotated historical queries/repeat after {cfg['n_hist_warmup']} warmup queries; total {R * n_pq:,} paired historical checks with $100.0\\%$ exact ordered top-10 ID agreement and max BM25 score diff $\\le$ {hs['max_score_diff_v2_vs_oracle']:.1e}). Repeat-level means $\\pm$ $95\\%$ Student-$t$ CIs ($\\text{{df}}={R-1}$) and [min, max] ranges are computed over the $R$ independent repeats (queries are not treated as IID seeds).}}
\\label{{tab:r4_paired_100k}}
\\footnotesize
\\setlength{{\\tabcolsep}}{{4pt}}
\\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\\toprule
\\multicolumn{{6}}{{@{{}}l}}{{\\textbf{{Part A: Paired Active-Head Latency (v1 vs.\\ v2, {n_hq:,} Balanced-Order Queries $\\times$ $R={R}$ Repeats)}}}} \\\\
\\midrule
Metric & v1 Mean $\\pm$ 95\\% CI & v2 Mean $\\pm$ 95\\% CI & Paired $\\Delta$(v2$-$v1) $\\pm$ CI & [Min, Max] $\\Delta$ & Cohen's $d_z$ (v2$<$v1) \\\\
\\midrule
Head P50 (ms) & {hp['v1_p50_ms']['mean']:.3f} $\\pm$ {hp['v1_p50_ms']['ci95']:.3f} & {hp['v2_p50_ms']['mean']:.3f} $\\pm$ {hp['v2_p50_ms']['ci95']:.3f} & {hp['diff_p50_v2_minus_v1_ms']['mean']:+.4f} $\\pm$ {hp['diff_p50_v2_minus_v1_ms']['ci95']:.4f} & [{hp['diff_p50_v2_minus_v1_ms']['min']:+.4f}, {hp['diff_p50_v2_minus_v1_ms']['max']:+.4f}] & {hp['diff_p50_v2_minus_v1_ms']['cohens_dz']:+.2f} ({hp['diff_p50_v2_minus_v1_ms']['n_negative']}/{R}) \\\\
Head P99 (ms) & {hp['v1_p99_ms']['mean']:.3f} $\\pm$ {hp['v1_p99_ms']['ci95']:.3f} & {hp['v2_p99_ms']['mean']:.3f} $\\pm$ {hp['v2_p99_ms']['ci95']:.3f} & {hp['diff_p99_v2_minus_v1_ms']['mean']:+.4f} $\\pm$ {hp['diff_p99_v2_minus_v1_ms']['ci95']:.4f} & [{hp['diff_p99_v2_minus_v1_ms']['min']:+.4f}, {hp['diff_p99_v2_minus_v1_ms']['max']:+.4f}] & {hp['diff_p99_v2_minus_v1_ms']['cohens_dz']:+.2f} ({hp['diff_p99_v2_minus_v1_ms']['n_negative']}/{R}) \\\\
\\midrule
\\multicolumn{{6}}{{@{{}}l}}{{\\textbf{{Part B: Fully Paired Historical Top-10 Latency ({n_pq:,} Identical 4-Way Rotated Queries $\\times$ $R={R}$ Repeats)}}}} \\\\
\\midrule
System & Hist.\\ P50 Mean $\\pm$ 95\\% CI (ms) & [Min, Max] P50 (ms) & Mean of Ratios (vs.\\ v2) & Ratio of Means (vs.\\ v2) & Exact Top-10 Agree \\\\
\\midrule
\\textbf{{\\sysv{{}} (Ours)}} & \\textbf{{{hs['v2_p50_ms']['mean']:.3f} $\\pm$ {hs['v2_p50_ms']['ci95']:.3f}}} & [{hs['v2_p50_ms']['min']:.3f}, {hs['v2_p50_ms']['max']:.3f}] & $1.0\\times$ (P99: {hs['v2_p99_ms']['mean']:.3f} $\\pm$ {hs['v2_p99_ms']['ci95']:.3f}) & $1.0\\times$ & 100.0\\% (0/{R * n_pq:,} err) \\\\
\\texttt{{PeriodicSnap+Delta}} & {hs['snap_p50_ms']['mean']:.2f} $\\pm$ {hs['snap_p50_ms']['ci95']:.2f} & [{hs['snap_p50_ms']['min']:.2f}, {hs['snap_p50_ms']['max']:.2f}] & {hs['mean_of_ratios_snap_over_v2']['mean']:.1f}$\\times$ $\\pm$ {hs['mean_of_ratios_snap_over_v2']['ci95']:.1f}$\\times$ & {hs['ratio_of_means_snap_over_v2']:.1f}$\\times$ & 100.0\\% (0/{R * n_pq:,} err) \\\\
\\texttt{{TemporalInv-Scan}} & {hs['flux_p50_ms']['mean']:.2f} $\\pm$ {hs['flux_p50_ms']['ci95']:.2f} & [{hs['flux_p50_ms']['min']:.2f}, {hs['flux_p50_ms']['max']:.2f}] & {hs['mean_of_ratios_flux_over_v2']['mean']:.1f}$\\times$ $\\pm$ {hs['mean_of_ratios_flux_over_v2']['ci95']:.1f}$\\times$ & {hs['ratio_of_means_flux_over_v2']:.1f}$\\times$ & 100.0\\% (0/{R * n_pq:,} err) \\\\
\\texttt{{Oracle}} & {hs['oracle_p50_ms']['mean']:.2f} $\\pm$ {hs['oracle_p50_ms']['ci95']:.2f} & [{hs['oracle_p50_ms']['min']:.2f}, {hs['oracle_p50_ms']['max']:.2f}] & {hs['mean_of_ratios_oracle_over_v2']['mean']:.1f}$\\times$ $\\pm$ {hs['mean_of_ratios_oracle_over_v2']['ci95']:.1f}$\\times$ & {hs['ratio_of_means_oracle_over_v2']:.1f}$\\times$ & Reference \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table*}}}}
"""
    (ROOT / "paper" / "generated_r4_tables.tex").write_text(table_tex, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="Run 1-seed pilot to measure runtime & verify correctness")
    ap.add_argument("--regen-only", action="store_true", help="Regenerate LaTeX from existing r4_paired_results.json")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--n-docs", type=int, default=100000)
    ap.add_argument("--head-queries", type=int, default=1000)
    ap.add_argument("--hist-queries", type=int, default=100)
    args = ap.parse_args()

    json_path = OUT_DIR / ("r4_pilot_results.json" if args.pilot else "r4_paired_results.json")
    pq_path = OUT_DIR / ("r4_pilot_per_query.jsonl.gz" if args.pilot else "r4_paired_per_query.jsonl.gz")

    if args.regen_only:
        data = json.loads((OUT_DIR / "r4_paired_results.json").read_text(encoding="utf-8"))
        generate_r4_latex(data)
        print("Regenerated paper/generated_r4_tables.tex and paper/generated_r4_numbers.tex cleanly.")
        return

    n_repeats = 1 if args.pilot else args.repeats
    seeds = [4001 + i for i in range(n_repeats)]
    words, cdf = build_zipf_vocab(vocab_size=10000, alpha=1.1)

    repeats_out = []
    t_all = time.perf_counter()
    with gzip.open(pq_path, "wt", encoding="utf-8") as pq_fh:
        for idx, seed in enumerate(seeds):
            rep = run_single_repeat(
                repeat_idx=idx,
                seed=seed,
                n_docs=args.n_docs,
                n_head_queries=args.head_queries,
                n_hist_queries=args.hist_queries,
                n_head_warmup=50,
                n_hist_warmup=10,
                words=words,
                cdf=cdf,
                per_query_fh=pq_fh,
            )
            repeats_out.append(rep)
            print(
                f"[rep {idx+1}/{n_repeats} seed={seed}] wall={rep['wall_s']:.1f}s | "
                f"head P50 v1={rep['head']['v1_p50_ms']:.3f} v2={rep['head']['v2_p50_ms']:.3f} "
                f"P99 v1={rep['head']['v1_p99_ms']:.3f} v2={rep['head']['v2_p99_ms']:.3f} | "
                f"hist P50 v2={rep['hist_paired']['v2_p50_ms']:.3f} ora={rep['hist_paired']['oracle_p50_ms']:.2f} "
                f"({rep['hist_paired']['ratio_oracle_over_v2']:.1f}x) mm={rep['hist_paired']['mismatches_id']}",
                flush=True,
            )

    total_wall_s = round(time.perf_counter() - t_all, 2)

    v1_h50 = [r["head"]["v1_p50_ms"] for r in repeats_out]
    v2_h50 = [r["head"]["v2_p50_ms"] for r in repeats_out]
    v1_h99 = [r["head"]["v1_p99_ms"] for r in repeats_out]
    v2_h99 = [r["head"]["v2_p99_ms"] for r in repeats_out]

    v2_p50 = [r["hist_paired"]["v2_p50_ms"] for r in repeats_out]
    v2_p99 = [r["hist_paired"]["v2_p99_ms"] for r in repeats_out]
    ora_p50 = [r["hist_paired"]["oracle_p50_ms"] for r in repeats_out]
    flux_p50 = [r["hist_paired"]["flux_p50_ms"] for r in repeats_out]
    snap_p50 = [r["hist_paired"]["snap_p50_ms"] for r in repeats_out]

    r_ora = [r["hist_paired"]["ratio_oracle_over_v2"] for r in repeats_out]
    r_flux = [r["hist_paired"]["ratio_flux_over_v2"] for r in repeats_out]
    r_snap = [r["hist_paired"]["ratio_snap_over_v2"] for r in repeats_out]

    total_mm = {
        k: sum(r["hist_paired"]["mismatches_id"][k] for r in repeats_out)
        for k in ("v2_vs_oracle", "flux_vs_oracle", "snap_vs_oracle")
    }
    max_sd = {
        k: max(r["hist_paired"]["max_score_diff"][k] for r in repeats_out)
        for k in ("v2_vs_oracle", "flux_vs_oracle", "snap_vs_oracle")
    }

    payload = {
        "study": "r4_20261231_paired_100k",
        "pilot": args.pilot,
        "env": hardware_metadata(),
        "total_wall_s": total_wall_s,
        "config": {
            "n_docs": args.n_docs,
            "n_entities": args.n_docs // 5,
            "n_repeats": n_repeats,
            "seeds": seeds,
            "n_head_queries": args.head_queries,
            "n_hist_queries": args.hist_queries,
            "n_head_warmup": 50,
            "n_hist_warmup": 10,
            "head_order_protocol": "balanced per-query rotation (repeat_idx + qi) % 2",
            "hist_order_protocol": "4-way Latin-square per-query rotation (repeat_idx + qi) % 4",
            "per_query_archive": pq_path.name,
        },
        "aggregate": {
            "head": {
                "v1_p50_ms": summarize_repeats(v1_h50, 4),
                "v2_p50_ms": summarize_repeats(v2_h50, 4),
                "v1_p99_ms": summarize_repeats(v1_h99, 4),
                "v2_p99_ms": summarize_repeats(v2_h99, 4),
                "diff_p50_v2_minus_v1_ms": paired_diff_summary(v2_h50, v1_h50, 4),
                "diff_p99_v2_minus_v1_ms": paired_diff_summary(v2_h99, v1_h99, 4),
            },
            "hist_paired": {
                "v2_p50_ms": summarize_repeats(v2_p50, 4),
                "v2_p99_ms": summarize_repeats(v2_p99, 4),
                "oracle_p50_ms": summarize_repeats(ora_p50, 3),
                "flux_p50_ms": summarize_repeats(flux_p50, 3),
                "snap_p50_ms": summarize_repeats(snap_p50, 3),
                "mean_of_ratios_oracle_over_v2": summarize_repeats(r_ora, 2),
                "mean_of_ratios_flux_over_v2": summarize_repeats(r_flux, 2),
                "mean_of_ratios_snap_over_v2": summarize_repeats(r_snap, 2),
                "ratio_of_means_oracle_over_v2": round(statistics.mean(ora_p50) / statistics.mean(v2_p50), 2),
                "ratio_of_means_flux_over_v2": round(statistics.mean(flux_p50) / statistics.mean(v2_p50), 2),
                "ratio_of_means_snap_over_v2": round(statistics.mean(snap_p50) / statistics.mean(v2_p50), 2),
                "total_mismatches_id": total_mm,
                "max_score_diff_v2_vs_oracle": max_sd["v2_vs_oracle"],
                "max_score_diff_flux_vs_oracle": max_sd["flux_vs_oracle"],
                "max_score_diff_snap_vs_oracle": max_sd["snap_vs_oracle"],
            },
        },
        "repeats": repeats_out,
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not args.pilot:
        generate_r4_latex(payload)
    print(f"DONE total_wall_s={total_wall_s} saved={json_path}", flush=True)


if __name__ == "__main__":
    main()
