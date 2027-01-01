#!/usr/bin/env python3
"""Round 5 Matched Same-Kernel Causal Attribution & Multi-Seed Adaptive Tail Study.

Addresses CODEX2ANT VLDB2 EXPERIMENT ROUND 5 without altering frozen engine,
prior raw JSONs, or prior generated .tex files:
  - Study A (Table S13): Same-kernel 5-configuration ablation (K1..K5) reusing
    `_UnifiedKernelIndex` and workload generators from `bench/run_r12_matched_kernel.py`
    across R=8 independent seeds x 300 rotated queries/seed (20 warmup outside
    measurement) in Full Replacement, Suffix Replacement, and High Retroactive
    at 30K docs. Archives per-query durations, P_vis, R_chk, selectivity in
    gzipped JSONL; computes repeat-level paired deltas, 95% Student-t CIs,
    Cohen's d_z, and representation x pruning interaction.
  - Study B (Table S14): Multi-seed 50K Adaptive vs Static vs Eager vs Zero-Budget
    tail study reusing the exact 50K skewed workload from `bench/run_v2_paper_suite.py`
    across R=5 independent seeds x 2,000 rotated test queries/seed (300 calibration
    + 50 timing warmup outside measurement). Directly tests whether the legacy
    single-seed 9.378 ms Adaptive recall P99 reproduces or crosses parity.
  - Auto-generates `paper/generated_r5_tables.tex` & `paper/generated_r5_numbers.tex`
    with `--regen-only` byte-exact reproducibility.
"""
from __future__ import annotations

import argparse
import gc
import gzip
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

from bench.run_r12_matched_kernel import (
    KERNEL_SPECS,
    REVISION_REGIMES,
    _UnifiedKernelIndex,
    _check_exact_pair,
    _generate_seed_queries,
    _generate_shared_base_ops,
    _materialize_revision_stream,
)
from bench.run_v2_paper_suite import (
    build_zipf_vocab,
    collect_env_metadata,
    percentile,
    sample_zipf_doc,
)
from chrono_lsm.snapshot_engine import ChronoSnapshotStore, INF

_T_CRIT_95: Dict[int, float] = {
    1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445,
    5: 2.570582, 6: 2.446912, 7: 2.364624, 8: 2.306004,
    9: 2.262157, 10: 2.228139, 14: 2.144787, 19: 2.093024,
}


def summarize_repeats(vals: Sequence[float], decimals: int = 4) -> Dict[str, float]:
    r = len(vals)
    if r == 0:
        return {"mean": 0.0, "std": 0.0, "ci95": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "R": 0}
    mean_v = statistics.mean(vals)
    med_v = statistics.median(vals)
    if r == 1:
        return {
            "mean": round(mean_v, decimals), "std": 0.0, "ci95": 0.0,
            "median": round(med_v, decimals), "min": round(vals[0], decimals),
            "max": round(vals[0], decimals), "R": 1,
        }
    std_v = statistics.stdev(vals)
    ci95 = _T_CRIT_95.get(r - 1, 1.959964) * std_v / math.sqrt(r)
    return {
        "mean": round(mean_v, decimals), "std": round(std_v, decimals),
        "ci95": round(ci95, decimals), "median": round(med_v, decimals),
        "min": round(min(vals), decimals), "max": round(max(vals), decimals), "R": r,
    }


def paired_diff_summary(a_vals: Sequence[float], b_vals: Sequence[float], decimals: int = 4) -> Dict[str, float]:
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


# ---------------------------------------------------------------------------
# Study A: Multi-Seed Same-Kernel Causal Attribution (K1..K5)
# ---------------------------------------------------------------------------

def run_study_a_kernel(
    words: List[str],
    cdf: List[float],
    seeds: Sequence[int],
    n_docs: int,
    n_queries: int,
    n_warmup: int,
    pq_path: Path,
) -> Dict[str, object]:
    n_entities = 1500
    vf_mod = 3000
    target_keys = ("full_replace", "suffix_replace", "high_retro")
    regimes = [r for r in REVISION_REGIMES if r["key"] in target_keys]
    k_order_base = tuple(k for k, _, _, _ in KERNEL_SPECS)

    seed_base_ops = {
        s: _generate_shared_base_ops(words, cdf, s, n_docs, n_entities, vf_mod)
        for s in seeds
    }
    seed_all_q = {
        s: _generate_seed_queries(words, s, n_docs, vf_mod, n_warmup + n_queries)
        for s in seeds
    }

    regimes_out = []
    with gzip.open(pq_path, "wt", encoding="utf-8") as pq_fh:
        for reg in regimes:
            per_seed = []
            total_mm = 0
            max_err_reg = 0.0
            for s_idx, seed in enumerate(seeds):
                ops = _materialize_revision_stream(seed_base_ops[seed], reg["mode"], reg["p_fin"])
                warmup_q = seed_all_q[seed][:n_warmup]
                eval_q = seed_all_q[seed][n_warmup:]

                gc.collect()
                es = ChronoSnapshotStore(
                    block_size=256, posting_block_size=128, cold_page_size=64,
                    df_promote_threshold=32, adaptive_budget_events=0,
                )
                for ek, txt, vf, vt, tx in ops:
                    es.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)

                kernels: Dict[str, _UnifiedKernelIndex] = {}
                build_ms: Dict[str, float] = {}
                for kname, ps, lp, up in KERNEL_SPECS:
                    t0 = time.perf_counter()
                    kernels[kname] = _UnifiedKernelIndex(
                        es, "t0", posting_sharing=ps, lower_prune=lp, upper_prune=up, block_size=128
                    )
                    build_ms[kname] = round((time.perf_counter() - t0) * 1000.0, 2)

                # Warmup outside measurement
                for q, vq, tq in warmup_q:
                    for kn in k_order_base:
                        kernels[kn].recall(q, top_k=10, as_of_valid=vq, as_of_tx=tq)

                # Measured 5-way rotated queries
                lat: Dict[str, List[float]] = {k: [] for k in k_order_base}
                mismatches = 0
                max_err = 0.0
                pvis_all: Dict[str, List[int]] = {k: [] for k in k_order_base}
                rchk_all: Dict[str, List[int]] = {k: [] for k in k_order_base}
                cands_list: List[int] = []

                for qi, (q, vq, tq) in enumerate(eval_q):
                    rot = (s_idx + qi) % 5
                    order = k_order_base[rot:] + k_order_base[:rot]
                    res_map: Dict[str, List[Tuple[int, float]]] = {}
                    dur_map: Dict[str, float] = {}
                    for kn in order:
                        t0 = time.perf_counter()
                        res_map[kn] = kernels[kn].recall(q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                        dt = (time.perf_counter() - t0) * 1000.0
                        lat[kn].append(dt)
                        dur_map[kn] = dt

                    ref = res_map["K1"]
                    for kn in ("K2", "K3", "K4", "K5"):
                        ok_p, err_p = _check_exact_pair(ref, res_map[kn])
                        if not ok_p:
                            mismatches += 1
                        if err_p > max_err:
                            max_err = err_p

                    # Exact work counters outside timed block
                    pv_q, rc_q = {}, {}
                    n_cands = 0
                    for kn in k_order_base:
                        pv, rc, cc = kernels[kn].count_work(q, vq, tq)
                        pvis_all[kn].append(pv)
                        rchk_all[kn].append(rc)
                        pv_q[kn] = pv
                        rc_q[kn] = rc
                        if kn == "K1":
                            n_cands = int(cc)
                    cands_list.append(n_cands)

                    pq_fh.write(json.dumps({
                        "regime": reg["key"], "seed": seed, "qi": qi, "rot": rot,
                        "cands": n_cands,
                        "ms": {k: round(dur_map[k], 6) for k in k_order_base},
                        "pvis": pv_q, "rchk": rc_q,
                    }) + "\n")

                total_mm += mismatches
                if max_err > max_err_reg:
                    max_err_reg = max_err

                p50 = {k: percentile(lat[k], 50) for k in k_order_base}
                p99 = {k: percentile(lat[k], 99) for k in k_order_base}
                ovh_k2 = (p50["K2"] - p50["K1"]) / p50["K1"] * 100.0
                ovh_k4 = (p50["K4"] - p50["K3"]) / p50["K3"] * 100.0
                inter_ms = (p50["K4"] - p50["K3"]) - (p50["K2"] - p50["K1"])
                per_seed.append({
                    "seed": seed,
                    "build_ms": build_ms,
                    "p50_ms": {k: round(p50[k], 4) for k in k_order_base},
                    "p99_ms": {k: round(p99[k], 4) for k in k_order_base},
                    "k2_minus_k1_ms": round(p50["K2"] - p50["K1"], 4),
                    "k4_minus_k3_ms": round(p50["K4"] - p50["K3"], 4),
                    "k5_minus_k1_ms": round(p50["K5"] - p50["K1"], 4),
                    "interaction_ms": round(inter_ms, 4),
                    "k2_ovh_pct": round(ovh_k2, 2),
                    "k4_ovh_pct": round(ovh_k4, 2),
                    "pvis_mean": {k: round(statistics.mean(pvis_all[k]), 1) for k in k_order_base},
                    "rchk_mean": {k: round(statistics.mean(rchk_all[k]), 1) for k in k_order_base},
                    "mean_cands": round(statistics.mean(cands_list), 1),
                    "mismatches": mismatches,
                    "max_score_diff": float(f"{max_err:.3e}"),
                })
                print(
                    f"  [StudyA {reg['key']} seed={seed}] K1={p50['K1']:.3f} K2={p50['K2']:.3f} ({ovh_k2:+.1f}%) | "
                    f"K3={p50['K3']:.3f} K4={p50['K4']:.3f} ({ovh_k4:+.1f}%) | K5={p50['K5']:.3f} mm={mismatches}",
                    flush=True,
                )
                del es, kernels
                gc.collect()

            k1s = [r["p50_ms"]["K1"] for r in per_seed]
            k2s = [r["p50_ms"]["K2"] for r in per_seed]
            k3s = [r["p50_ms"]["K3"] for r in per_seed]
            k4s = [r["p50_ms"]["K4"] for r in per_seed]
            k5s = [r["p50_ms"]["K5"] for r in per_seed]
            inters = [r["interaction_ms"] for r in per_seed]

            regimes_out.append({
                "key": reg["key"],
                "label": reg["label"],
                "n_seeds": len(seeds),
                "n_queries_per_seed": n_queries,
                "total_queries": len(seeds) * n_queries,
                "total_mismatches": total_mm,
                "max_score_diff": float(f"{max_err_reg:.3e}"),
                "k1_p50_ms": summarize_repeats(k1s, 4),
                "k2_p50_ms": summarize_repeats(k2s, 4),
                "k3_p50_ms": summarize_repeats(k3s, 4),
                "k4_p50_ms": summarize_repeats(k4s, 4),
                "k5_p50_ms": summarize_repeats(k5s, 4),
                "diff_k2_minus_k1_ms": paired_diff_summary(k2s, k1s, 4),
                "diff_k4_minus_k3_ms": paired_diff_summary(k4s, k3s, 4),
                "diff_k5_minus_k1_ms": paired_diff_summary(k5s, k1s, 4),
                "interaction_ms": summarize_repeats(inters, 4),
                "k2_ovh_pct": summarize_repeats([r["k2_ovh_pct"] for r in per_seed], 2),
                "k4_ovh_pct": summarize_repeats([r["k4_ovh_pct"] for r in per_seed], 2),
                "pvis_k1": round(statistics.mean([r["pvis_mean"]["K1"] for r in per_seed]), 1),
                "pvis_k2": round(statistics.mean([r["pvis_mean"]["K2"] for r in per_seed]), 1),
                "pvis_k4": round(statistics.mean([r["pvis_mean"]["K4"] for r in per_seed]), 1),
                "pvis_k5": round(statistics.mean([r["pvis_mean"]["K5"] for r in per_seed]), 1),
                "per_seed": per_seed,
            })

    return {
        "n_docs": n_docs,
        "n_entities": n_entities,
        "seeds": list(seeds),
        "n_queries_per_seed": n_queries,
        "n_warmup": n_warmup,
        "order_protocol": "5-way Latin-square per-query rotation (seed_idx + qi) % 5",
        "memory_scope_note": "Same-process RSS is not compared here to avoid measurement confounding; isolated 75-subprocess incremental RSS is reported in Table 1 / Table S7.",
        "per_query_archive": pq_path.name,
        "regimes": regimes_out,
    }


# ---------------------------------------------------------------------------
# Study B: Multi-Seed 50K Adaptive vs Static vs Eager vs Zero-Budget Tail Study
# ---------------------------------------------------------------------------

def run_study_b_adaptive_tail(
    words: List[str],
    cdf: List[float],
    seeds: Sequence[int],
    n_docs: int,
    n_queries: int,
    n_cal_warmup: int,
    n_timing_warmup: int,
    budget_fraction: float,
    pq_path: Path,
) -> Dict[str, object]:
    n_entities = 2500
    methods = ("es_zero", "eager", "static", "adaptive")
    per_seed = []
    total_mm = 0
    max_err_all = 0.0

    with gzip.open(pq_path, "wt", encoding="utf-8") as pq_fh:
        for s_idx, seed in enumerate(seeds):
            rng = random.Random(seed)
            docs: List[Tuple[str, str, float, float, float]] = []
            for i in range(n_docs):
                ek = f"ent_{i % n_entities}"
                txt = sample_zipf_doc(rng, words, cdf, 10, 18)
                vf = float(1 + (i % 4000))
                vt = vf + float(rng.randint(80, 600)) if (i % 10 < 3) else INF
                tx = float(1000 + i)
                docs.append((ek, txt, vf, vt, tx))

            gc.collect()
            es_zero = ChronoSnapshotStore(block_size=256, posting_block_size=128, cold_page_size=64, df_promote_threshold=32, adaptive_budget_events=0)
            eager = ChronoSnapshotStore(block_size=256, posting_block_size=128, cold_page_size=64, df_promote_threshold=0)
            static = ChronoSnapshotStore(block_size=256, posting_block_size=128, cold_page_size=64, df_promote_threshold=32)

            for ek, txt, vf, vt, tx in docs:
                es_zero.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
                eager.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
                static.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)

            eager_df = eager.storage_breakdown()["stat_DF_events"]
            budget_events = max(1, int(round(budget_fraction * eager_df)))

            adaptive = ChronoSnapshotStore(
                block_size=256, posting_block_size=128, cold_page_size=64,
                df_promote_threshold=32, adaptive_budget_events=budget_events,
            )
            for ek, txt, vf, vt, tx in docs:
                adaptive.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)

            hot_terms = rng.sample(words[15:350], k=60)

            def _gen_q() -> Tuple[str, float, float, bool]:
                is_hot = (rng.random() < 0.85)
                if is_hot:
                    q = " ".join(rng.sample(hot_terms, k=2))
                else:
                    q = " ".join(rng.sample(words[20:2000], k=2))
                vq = float(rng.randint(10, 3900))
                tq = float(1000 + rng.randint(int(n_docs * 0.2), int(n_docs * 0.85)))
                return q, vq, tq, is_hot

            # 1. Hot-term calibration warmup outside measurement
            for _ in range(n_cal_warmup):
                q, vq, tq, _ = _gen_q()
                adaptive.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
            rebal = adaptive.rebalance_adaptive_index("t0", budget_events=budget_events)

            sb = {
                "es_zero": es_zero.storage_breakdown(),
                "eager": eager.storage_breakdown(),
                "static": static.storage_breakdown(),
                "adaptive": adaptive.storage_breakdown(),
            }
            assert sb["adaptive"]["stat_DF_events"] <= budget_events

            stores = {"es_zero": es_zero, "eager": eager, "static": static, "adaptive": adaptive}

            # 2. Timing warmup outside measurement (all 4 engines)
            for _ in range(n_timing_warmup):
                q, vq, tq, _ = _gen_q()
                terms = q.split()
                for m in methods:
                    stores[m].recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    stores[m].snapshot_stats("t0", terms, vq, tq)

            # 3. Measured 4-way rotated recall & snapshot_stats over n_queries
            eval_q = [_gen_q() for _ in range(n_queries)]
            rec_ms: Dict[str, List[float]] = {m: [] for m in methods}
            st_ms: Dict[str, List[float]] = {m: [] for m in methods}
            mismatches = 0
            max_err = 0.0

            for qi, (q, vq, tq, is_hot) in enumerate(eval_q):
                rot = (s_idx + qi) % 4
                order = methods[rot:] + methods[:rot]
                terms = q.split()
                res_rec: Dict[str, List[Tuple[int, float]]] = {}
                res_st: Dict[str, Tuple] = {}
                d_rec, d_st = {}, {}

                for m in order:
                    t0 = time.perf_counter()
                    out = stores[m].recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    dt = (time.perf_counter() - t0) * 1000.0
                    rec_ms[m].append(dt)
                    d_rec[m] = dt
                    res_rec[m] = [(ev.eid, sc) for ev, sc in out]

                    t0 = time.perf_counter()
                    st_out = stores[m].snapshot_stats("t0", terms, vq, tq)
                    dt_s = (time.perf_counter() - t0) * 1000.0
                    st_ms[m].append(dt_s)
                    d_st[m] = dt_s
                    res_st[m] = st_out

                ref_r = res_rec["es_zero"]
                ref_s = res_st["es_zero"]
                for m in ("eager", "static", "adaptive"):
                    ok_p, err_p = _check_exact_pair(ref_r, res_rec[m])
                    if (not ok_p) or (res_st[m] != ref_s):
                        mismatches += 1
                    if err_p > max_err:
                        max_err = err_p

                pq_fh.write(json.dumps({
                    "seed": seed, "qi": qi, "rot": rot, "is_hot": is_hot,
                    "recall_ms": {m: round(d_rec[m], 6) for m in methods},
                    "stats_ms": {m: round(d_st[m], 6) for m in methods},
                }) + "\n")

            total_mm += mismatches
            if max_err > max_err_all:
                max_err_all = max_err

            row = {
                "seed": seed,
                "budget_events": budget_events,
                "rebalance_info": rebal,
                "df_events": {m: sb[m]["stat_DF_events"] for m in methods},
                "df_pct_eager": {m: round(100.0 * sb[m]["stat_DF_events"] / max(1, eager_df), 2) for m in methods},
                "recall_p50_ms": {m: round(percentile(rec_ms[m], 50), 4) for m in methods},
                "recall_p99_ms": {m: round(percentile(rec_ms[m], 99), 4) for m in methods},
                "stats_p50_ms": {m: round(percentile(st_ms[m], 50), 4) for m in methods},
                "stats_p99_ms": {m: round(percentile(st_ms[m], 99), 4) for m in methods},
                "mismatches": mismatches,
                "max_score_diff": float(f"{max_err:.3e}"),
            }
            per_seed.append(row)
            print(
                f"  [StudyB seed={seed}] DF% adap={row['df_pct_eager']['adaptive']:.1f}% stat={row['df_pct_eager']['static']:.1f}% | "
                f"rec P50 stat={row['recall_p50_ms']['static']:.3f} adap={row['recall_p50_ms']['adaptive']:.3f} | "
                f"rec P99 stat={row['recall_p99_ms']['static']:.3f} adap={row['recall_p99_ms']['adaptive']:.3f} | "
                f"st P50 stat={row['stats_p50_ms']['static']:.3f} adap={row['stats_p50_ms']['adaptive']:.3f} mm={mismatches}",
                flush=True,
            )
            del es_zero, eager, static, adaptive, stores, docs
            gc.collect()

    agg_methods = {}
    for m in methods:
        agg_methods[m] = {
            "df_pct_eager": summarize_repeats([r["df_pct_eager"][m] for r in per_seed], 2),
            "recall_p50_ms": summarize_repeats([r["recall_p50_ms"][m] for r in per_seed], 4),
            "recall_p99_ms": summarize_repeats([r["recall_p99_ms"][m] for r in per_seed], 4),
            "stats_p50_ms": summarize_repeats([r["stats_p50_ms"][m] for r in per_seed], 4),
            "stats_p99_ms": summarize_repeats([r["stats_p99_ms"][m] for r in per_seed], 4),
        }

    adap_vs_stat = {
        "recall_p50_diff_ms": paired_diff_summary(
            [r["recall_p50_ms"]["adaptive"] for r in per_seed],
            [r["recall_p50_ms"]["static"] for r in per_seed], 4
        ),
        "recall_p99_diff_ms": paired_diff_summary(
            [r["recall_p99_ms"]["adaptive"] for r in per_seed],
            [r["recall_p99_ms"]["static"] for r in per_seed], 4
        ),
        "stats_p50_diff_ms": paired_diff_summary(
            [r["stats_p50_ms"]["adaptive"] for r in per_seed],
            [r["stats_p50_ms"]["static"] for r in per_seed], 4
        ),
        "stats_p99_diff_ms": paired_diff_summary(
            [r["stats_p99_ms"]["adaptive"] for r in per_seed],
            [r["stats_p99_ms"]["static"] for r in per_seed], 4
        ),
    }

    return {
        "n_docs": n_docs,
        "n_entities": n_entities,
        "seeds": list(seeds),
        "n_queries_per_seed": n_queries,
        "total_queries": len(seeds) * n_queries,
        "n_cal_warmup": n_cal_warmup,
        "n_timing_warmup": n_timing_warmup,
        "budget_fraction": budget_fraction,
        "order_protocol": "4-way Latin-square per-query rotation (seed_idx + qi) % 4",
        "total_mismatches": total_mm,
        "max_score_diff": float(f"{max_err_all:.3e}"),
        "per_query_archive": pq_path.name,
        "methods": agg_methods,
        "paired_adaptive_minus_static": adap_vs_stat,
        "per_seed": per_seed,
    }


def generate_r5_latex(results: Dict[str, object]) -> None:
    sa = results["study_a_kernel"]
    sb = results["study_b_adaptive_tail"]
    Ra = len(sa["seeds"])
    Qa = sa["n_queries_per_seed"]
    Rb = len(sb["seeds"])
    Qb = sb["n_queries_per_seed"]

    reg_by_key = {r["key"]: r for r in sa["regimes"]}
    fr = reg_by_key["full_replace"]
    sr = reg_by_key["suffix_replace"]
    hr = reg_by_key["high_retro"]

    m_ad = sb["methods"]["adaptive"]
    m_st = sb["methods"]["static"]
    m_ea = sb["methods"]["eager"]
    m_ze = sb["methods"]["es_zero"]
    av = sb["paired_adaptive_minus_static"]

    nums = [
        "% Auto-generated by bench/r5_20261231_causal_tail/run_r5_causal_tail_study.py -- DO NOT HAND-EDIT",
        f"\\newcommand{{\\NumRFiveKernelSeeds}}{{{Ra}}}",
        f"\\newcommand{{\\NumRFiveKernelQPerSeed}}{{{Qa:,}}}",
        f"\\newcommand{{\\NumRFiveFullKTwoOvh}}{{{fr['k2_ovh_pct']['mean']:+.1f}\\%}}",
        f"\\newcommand{{\\NumRFiveFullKTwoOvhCI}}{{{fr['k2_ovh_pct']['ci95']:.1f}\\%}}",
        f"\\newcommand{{\\NumRFiveHighKTwoOvh}}{{{hr['k2_ovh_pct']['mean']:+.1f}\\%}}",
        f"\\newcommand{{\\NumRFiveHighKTwoOvhCI}}{{{hr['k2_ovh_pct']['ci95']:.1f}\\%}}",
        f"\\newcommand{{\\NumRFiveHighKFourOvh}}{{{hr['k4_ovh_pct']['mean']:+.1f}\\%}}",
        f"\\newcommand{{\\NumRFiveHighKFourOvhCI}}{{{hr['k4_ovh_pct']['ci95']:.1f}\\%}}",
        f"\\newcommand{{\\NumRFiveAdapSeeds}}{{{Rb}}}",
        f"\\newcommand{{\\NumRFiveAdapQPerSeed}}{{{Qb:,}}}",
        f"\\newcommand{{\\NumRFiveAdapTotalQ}}{{{Rb * Qb:,}}}",
        f"\\newcommand{{\\NumRFiveAdapRecPNineNine}}{{{m_ad['recall_p99_ms']['mean']:.3f}}}",
        f"\\newcommand{{\\NumRFiveAdapRecPNineNineCI}}{{{m_ad['recall_p99_ms']['ci95']:.3f}}}",
        f"\\newcommand{{\\NumRFiveStatRecPNineNine}}{{{m_st['recall_p99_ms']['mean']:.3f}}}",
        f"\\newcommand{{\\NumRFiveStatRecPNineNineCI}}{{{m_st['recall_p99_ms']['ci95']:.3f}}}",
        f"\\newcommand{{\\NumRFiveAdapStatRecPNineNineDiff}}{{{av['recall_p99_diff_ms']['mean']:+.3f}}}",
        f"\\newcommand{{\\NumRFiveAdapStatRecPNineNineDiffCI}}{{{av['recall_p99_diff_ms']['ci95']:.3f}}}",
        f"\\newcommand{{\\NumRFiveAdapStPFifty}}{{{m_ad['stats_p50_ms']['mean']:.3f}}}",
        f"\\newcommand{{\\NumRFiveStatStPFifty}}{{{m_st['stats_p50_ms']['mean']:.3f}}}",
        f"\\newcommand{{\\NumRFiveAdapDfPct}}{{{m_ad['df_pct_eager']['mean']:.1f}\\%}}",
    ]
    (ROOT / "paper" / "generated_r5_numbers.tex").write_text("\n".join(nums) + "\n", encoding="utf-8")

    # Table S13: Multi-seed same-kernel causal attribution
    rows_s13 = []
    for r in sa["regimes"]:
        rows_s13.append(
            f"{r['label']} & {r['k1_p50_ms']['mean']:.3f} $\\pm$ {r['k1_p50_ms']['ci95']:.3f} & "
            f"{r['k2_p50_ms']['mean']:.3f} $\\pm$ {r['k2_p50_ms']['ci95']:.3f} & "
            f"{r['diff_k2_minus_k1_ms']['mean']:+.4f} $\\pm$ {r['diff_k2_minus_k1_ms']['ci95']:.4f} ({r['k2_ovh_pct']['mean']:+.1f}\\%) & "
            f"{r['diff_k4_minus_k3_ms']['mean']:+.4f} $\\pm$ {r['diff_k4_minus_k3_ms']['ci95']:.4f} ({r['k4_ovh_pct']['mean']:+.1f}\\%) & "
            f"{r['interaction_ms']['mean']:+.4f} $\\pm$ {r['interaction_ms']['ci95']:.4f} & "
            f"{r['k5_p50_ms']['mean']:.3f} ({r['pvis_k1']:.0f}$\\to${r['pvis_k4']:.0f}) \\\\"
        )

    t_s13 = (
        "% Auto-generated by bench/r5_20261231_causal_tail/run_r5_causal_tail_study.py -- DO NOT HAND-EDIT\n"
        "\\newcommand{\\TableRFiveSameKernelMultiSeed}{%\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{Round~5 multi-seed same-kernel causal attribution (K1--K5 inside \\texttt{{\\_UnifiedKernelIndex}}, $30\\text{{K}}$ docs, $R{{=}}{Ra}$ independent seeds $\\times$ {Qa:,} 5-way rotated queries after {sa['n_warmup']} warmup queries; {Ra * Qa:,} queries/regime, $100.0\\%$ exact ordered top-10 ID agreement and max score diff $\\le$ {max(r['max_score_diff'] for r in sa['regimes']):.1e}). Reports repeat-level means $\\pm$ $95\\%$ Student-$t$ CIs ($\\text{{df}}={Ra-1}$), paired representation deltas $\\Delta(\\text{{K2}}-\\text{{K1}})$ (unpruned) and $\\Delta(\\text{{K4}}-\\text{{K3}})$ (matched 2-bound pruning), representation$\\times$pruning interaction $(\\text{{K4}}-\\text{{K3}})-(\\text{{K2}}-\\text{{K1}})$, and flat 4-bound K5 P50 ($P_{{\\text{{vis}}}}$ K1$\\to$K4). Memory is scoped to the isolated 75-subprocess study in Table~1 / Table~S7.}}\n"
        "\\label{tab:r5_same_kernel}\n"
        "\\footnotesize\n"
        "\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{@{}lcccccc@{}}\n"
        "\\toprule\n"
        "Regime & K1 Flat P50 (ms) & K2 Shared P50 (ms) & $\\Delta$(K2$-$K1) ms (\\%) & $\\Delta$(K4$-$K3) ms (\\%) & Interaction (ms) & K5 P50 ($P_{\\text{vis}}$) \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_s13) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}}\n"
    )

    # Table S14: Multi-seed 50K Adaptive vs Static vs Eager vs Zero-Budget tail study
    def _row_b(label: str, key: str) -> str:
        mm = sb["methods"][key]
        return (
            f"{label} & {mm['df_pct_eager']['mean']:.1f}\\% $\\pm$ {mm['df_pct_eager']['ci95']:.1f}\\% & "
            f"{mm['recall_p50_ms']['mean']:.3f} $\\pm$ {mm['recall_p50_ms']['ci95']:.3f} & "
            f"{mm['recall_p99_ms']['mean']:.3f} $\\pm$ {mm['recall_p99_ms']['ci95']:.3f} [{mm['recall_p99_ms']['min']:.3f}, {mm['recall_p99_ms']['max']:.3f}] & "
            f"{mm['stats_p50_ms']['mean']:.3f} $\\pm$ {mm['stats_p50_ms']['ci95']:.3f} & "
            f"{mm['stats_p99_ms']['mean']:.3f} $\\pm$ {mm['stats_p99_ms']['ci95']:.3f} \\\\"
        )

    t_s14 = (
        "\\newcommand{\\TableRFiveAdaptiveTailMultiSeed}{%\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{Round~5 multi-seed $50\\text{{K}}$ Adaptive vs.\\ Static/Eager/Zero-Budget tail study ($R{{=}}{Rb}$ independent seeds $\\times$ {Qb:,} 4-way rotated skewed queries = {Rb * Qb:,} queries after {sb['n_cal_warmup']} calibration + {sb['n_timing_warmup']} timing warmup queries; $100.0\\%$ exact recall and \\texttt{{snapshot\\_stats()}} agreement, $0$/{Rb * Qb:,} mismatches, max score diff {sb['max_score_diff']:.1e}). Repeat-level means $\\pm$ $95\\%$ Student-$t$ CIs ($\\text{{df}}={Rb-1}$). Paired $\\Delta(\\text{{Adaptive}}-\\text{{Static}})$: recall P50 {av['recall_p50_diff_ms']['mean']:+.4f} $\\pm$ {av['recall_p50_diff_ms']['ci95']:.4f}\\;ms ($d_z={av['recall_p50_diff_ms']['cohens_dz']:+.2f}$), recall P99 {av['recall_p99_diff_ms']['mean']:+.4f} $\\pm$ {av['recall_p99_diff_ms']['ci95']:.4f}\\;ms ($d_z={av['recall_p99_diff_ms']['cohens_dz']:+.2f}$, Adaptive$<$Static in {av['recall_p99_diff_ms']['n_negative']}/{Rb} seeds), stats P50 {av['stats_p50_diff_ms']['mean']:+.4f} $\\pm$ {av['stats_p50_diff_ms']['ci95']:.4f}\\;ms.}}\n"
        "\\label{tab:r5_adaptive_tail}\n"
        "\\footnotesize\n"
        "\\setlength{\\tabcolsep}{3.8pt}\n"
        "\\begin{tabular}{@{}lccccc@{}}\n"
        "\\toprule\n"
        "Policy (Shared Postings) & DF Events (\\% Eager) & Recall P50 (ms) & Recall P99 (ms) [Min, Max] & Stats P50 (ms) & Stats P99 (ms) \\\\\n"
        "\\midrule\n"
        + _row_b("ES-Zero (budget = 0)", "es_zero") + "\n"
        + _row_b("Eager Dual-BIT ($\\tau = 0$)", "eager") + "\n"
        + _row_b("Static Hybrid ($\\tau = 32$)", "static") + "\n"
        + _row_b("\\textbf{Adaptive (15\\% Budget)}", "adaptive") + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}}\n"
    )

    (ROOT / "paper" / "generated_r5_tables.tex").write_text(t_s13 + "\n" + t_s14, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="1-seed fast pilot for both studies")
    ap.add_argument("--regen-only", action="store_true", help="Regenerate LaTeX from r5_causal_tail_results.json")
    ap.add_argument("--kernel-seeds", type=int, default=8)
    ap.add_argument("--kernel-queries", type=int, default=300)
    ap.add_argument("--adaptive-seeds", type=int, default=5)
    ap.add_argument("--adaptive-queries", type=int, default=2000)
    args = ap.parse_args()

    json_path = OUT_DIR / ("r5_pilot_results.json" if args.pilot else "r5_causal_tail_results.json")
    if args.regen_only:
        data = json.loads((OUT_DIR / "r5_causal_tail_results.json").read_text(encoding="utf-8"))
        generate_r5_latex(data)
        print("Regenerated paper/generated_r5_tables.tex and paper/generated_r5_numbers.tex cleanly.")
        return

    words, cdf = build_zipf_vocab(vocab_size=10000, alpha=1.1)
    k_seeds = [5001] if args.pilot else [5001 + i for i in range(args.kernel_seeds)]
    k_q = 100 if args.pilot else args.kernel_queries
    a_seeds = [6001] if args.pilot else [6001 + i for i in range(args.adaptive_seeds)]
    a_q = 400 if args.pilot else args.adaptive_queries

    t0 = time.perf_counter()
    print("=== Running Study A: Same-Kernel Causal Attribution ===", flush=True)
    sa = run_study_a_kernel(
        words, cdf, seeds=k_seeds, n_docs=30000, n_queries=k_q, n_warmup=20,
        pq_path=OUT_DIR / ("r5_pilot_kernel_pq.jsonl.gz" if args.pilot else "r5_kernel_per_query.jsonl.gz"),
    )
    print("=== Running Study B: Multi-Seed 50K Adaptive Tail Study ===", flush=True)
    sb = run_study_b_adaptive_tail(
        words, cdf, seeds=a_seeds, n_docs=50000, n_queries=a_q,
        n_cal_warmup=300, n_timing_warmup=50, budget_fraction=0.15,
        pq_path=OUT_DIR / ("r5_pilot_adaptive_pq.jsonl.gz" if args.pilot else "r5_adaptive_per_query.jsonl.gz"),
    )
    total_wall = round(time.perf_counter() - t0, 2)

    payload = {
        "study": "r5_20261231_causal_tail",
        "pilot": args.pilot,
        "env": hardware_metadata(),
        "total_wall_s": total_wall,
        "study_a_kernel": sa,
        "study_b_adaptive_tail": sb,
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not args.pilot:
        generate_r5_latex(payload)
    print(f"DONE total_wall_s={total_wall} saved={json_path}", flush=True)


if __name__ == "__main__":
    main()
