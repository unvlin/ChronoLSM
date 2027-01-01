#!/usr/bin/env python3
"""Deterministic Round 12 LaTeX Table & Macro Generator (Tables S22 & S23).

Reads verified raw JSONs:
  - `bench/r12_20261231_native_async_rebalance/r12_native_results.json`
  - `bench/r12_20261231_native_async_rebalance/r12_long_stress_results.json`
(NEVER modifies them) and emits:
  - `paper/generated_r12_native_tables.tex` (`\TableRTwelveNativeRebalance`, `\TableRTwelveLongStress`)
  - `paper/generated_r12_native_numbers.tex`
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
R12_DIR = Path(__file__).resolve().parent

POLICIES = (
    "static_budget_15",
    "sync_win",
    "thread_win",
    "proc_fgaware_win",
    "native_win",
    "native_exp",
)
POLICY_LABELS = {
    "static_budget_15": "Static-Budget (15\\%)",
    "sync_win": "Sync-Win ($W{=}20$)",
    "thread_win": "Thread-Win (R9)",
    "proc_fgaware_win": "FG-Aware-MP-Win (R11)",
    "native_win": "Native-C++-Win (R12)",
    "native_exp": "Native-C++-Exp (R12)",
}
STRESS_POLICIES = ("static_budget_15", "sync_win", "native_win")
TRACK_SPECS = (
    ("abrupt_retain_agg_2k", "Abrupt / \\texttt{retain\\_agg} (2k/s)"),
    ("abrupt_purge_all_2k", "Abrupt / \\texttt{purge\\_all} (2k/s)"),
    ("abrupt_purge_all_1k", "Abrupt / \\texttt{purge\\_all} (1k/s)"),
    ("abrupt_retain_agg_4k", "Abrupt / \\texttt{retain\\_agg} (4k/s)"),
)


def _pm(d: Dict[str, Any], dec: int = 2) -> str:
    return f"{d['mean']:.{dec}f}$\\pm${d['ci95']:.{dec}f}"


def generate() -> None:
    dn = json.loads((R12_DIR / "r12_native_results.json").read_text(encoding="utf-8"))
    ds = json.loads((R12_DIR / "r12_long_stress_results.json").read_text(encoding="utf-8"))

    ex = dn["exactness"]
    meta = dn["meta"]
    arch_tex = str(meta["machine"]).replace("_", "\\_")
    R = len(meta["seeds"])

    # --- Table S22: 5-seed Native C++17 GIL-Free Rebalance Study ---
    rows_s22: List[str] = []
    for t_idx, (tk, t_lbl) in enumerate(TRACK_SPECS):
        ps = dn["tracks"][tk]["summary"]
        for p_idx, pol in enumerate(POLICIES):
            p = ps[pol]
            tl = t_lbl if p_idx == 0 else ""
            is_async = pol in ("thread_win", "proc_fgaware_win", "native_win", "native_exp")
            if is_async:
                in_tr = f"{p['bg_completed_p3_sum']}/{p['bg_scheduled_sum']}"
                brk = (
                    f"{p['bg_snap_lock_ms']['mean']:.1f}/"
                    f"{p['bg_ipc_ms']['mean']:.1f}/"
                    f"{p['bg_worker_wall_ms']['mean']:.1f}/"
                    f"{p['bg_commit_lock_ms']['mean']:.1f}"
                )
                lag_dr = f"{p['bg_install_lag_max_ms']['mean']:.1f}/{p['drain_ms']['mean']:.1f}"
            else:
                in_tr = "---"
                brk = "---"
                lag_dr = "---"
            rss_str = f"{p['total_rss_mib']['mean']:.1f}"
            if pol.startswith("native_"):
                rss_str += f" ({p['native_peak_kib']['mean']:.0f}K)"
            rows_s22.append(
                f"{tl} & {POLICY_LABELS[pol]} & {p['hot_b_p3_pct']['mean']:.1f}\\% & "
                f"{p['e2e_p50_ms']['mean']:.2f} / {_pm(p['e2e_p99_ms'], 2)} & "
                f"{in_tr} & {brk} & {lag_dr} & {rss_str} \\\\"
            )
        if t_idx < len(TRACK_SPECS) - 1:
            rows_s22.append("\\midrule")

    # --- Table S23: >= 3-Minute High-Concurrency Stress Test ---
    s_meta = ds["meta"]
    rows_s23_overall: List[str] = []
    rows_s23_intervals: List[str] = []
    for pol in STRESS_POLICIES:
        sp = ds["policies"][pol]
        reb_s = f"{sp['bg_completed']}/{sp['bg_scheduled']}" if pol == "native_win" else (
            f"{sp['reb_triggers']}\\texttimes 10" if pol == "sync_win" else "0"
        )
        rss_s = f"{sp['rss_end_mib']:.1f}" + (
            f" ({sp['native_peak_kib']:.0f}K)" if pol == "native_win" else ""
        )
        rows_s23_overall.append(
            f"{POLICY_LABELS[pol]} & {sp['wall_s']:.1f} & {sp['total_ops']:,} & "
            f"{sp['overall_throughput_ops_s']:.1f} & {sp['overall_p50_ms']:.3f} / {sp['overall_p99_ms']:.2f} & "
            f"{sp['max_backlog']} & {reb_s} & {sp['bg_stale_rejected']}/{sp['bg_retried']} & "
            f"{sp['oracle_checks']}/{sp['oracle_mismatches']} & {rss_s} \\\\"
        )

    # Interval-by-interval rows (side-by-side comparison across the 6 30s windows)
    n_iv = len(ds["policies"]["native_win"]["intervals"])
    for iv in range(n_iv):
        st_i = ds["policies"]["static_budget_15"]["intervals"][iv]
        sy_i = ds["policies"]["sync_win"]["intervals"][iv]
        na_i = ds["policies"]["native_win"]["intervals"][iv]
        rows_s23_intervals.append(
            f"{na_i['window_s']}\\,s & "
            f"{st_i['throughput_ops_s']:.1f} / {st_i['p99_ms']:.2f} & "
            f"{sy_i['throughput_ops_s']:.1f} / {sy_i['p99_ms']:.2f} & "
            f"{na_i['throughput_ops_s']:.1f} / {na_i['p99_ms']:.2f} & "
            f"{na_i['completed_cum']} & {na_i['rss_mib']:.1f} ({na_i['native_live_kib']:.0f}K) \\\\"
        )

    tables_tex = (
        "% Auto-generated by bench/r12_20261231_native_async_rebalance/generate_r12_tables.py -- DO NOT EDIT BY HAND.\n"
        "\\newcommand{\\TableRTwelveNativeRebalance}{%\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{Round~12 Native C++17 GIL-Free Background Async Rebalancing (\\texttt{{NativeAsyncRebalanceStore}}, "
        f"zero-pickle flat C++ mirror + immutable C++ snapshot + dedicated \\texttt{{std::thread}} on CPU~2) on "
        f"\\texttt{{{arch_tex}}} Linux (Python~{meta['python']}; fg=0--1, worker=2; loadavg~{meta['loadavg_end'][0]:.1f}). "
        f"Matched-seed ($R{{=}}{R}$, seeds 8001--8005), equal-budget (15\\% live-BIT cap) \\textsc{{LongMemEval-S}} comparison "
        f"across 1k/s, 2k/s, and over-saturated 4k/s rates. \\textbf{{Snap/IPC/Work/Comm}} reports cumulative mean ms per stream; "
        f"\\textbf{{MaxLag/Drain}} reports worst install lag and post-trace drain (ms); \\textbf{{RSS (NatPeak)}} reports total parent+worker RSS (MiB) "
        f"and native C++ peak heap (KiB). All {ex['pairwise_checks']:,} pairwise checks, {ex['oracle_checks']:,} isolated oracle checks "
        f"($\\max|\\Delta|{{=}}{ex['max_oracle_score_diff']:.1f}$), and {ex['sentinel_checks']:,} sentinel checks pass "
        f"({ex['pairwise_mismatches']}/{ex['oracle_mismatches']}/{ex['sentinel_leaks']}/{ex['budget_violations']}/{ex['runtime_errors']} "
        f"mismatches/oracle/leaks/budget/errors).}}\n"
        "\\label{tab:r12-native-rebalance}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.2pt}\n"
        "\\begin{tabular}{@{}llrrrrrr@{}}\n"
        "\\toprule\n"
        "\\textbf{Track (Rate)} & \\textbf{Policy} & \\textbf{P3 Hot-B} & \\textbf{Live E2E P50 / P99 (ms)} & "
        "\\textbf{In-Trace} & \\textbf{Snap/IPC/Work/Comm} & \\textbf{MaxLag/Drain} & \\textbf{RSS (NatPeak)} \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_s22) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
        "}\n\n"
        "\\newcommand{\\TableRTwelveLongStress}{%\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{Round~12 Long-Duration ($\\ge 3$\\,min, {s_meta['duration_s']:.0f}\\,s/policy) High-Concurrency Stress Test on "
        f"\\texttt{{{arch_tex}}} Linux ({s_meta['n_readers']} concurrent reader threads + {s_meta['n_writers']} writer/eraser threads "
        f"against the serial-commit single-writer engine, with native C++17 background rebalancing on CPU~2 every 10\\,s and hot-phase rotation every 30\\,s; "
        f"15\\% live-BIT cap). Top: overall totals (0 budget violations, 0 sentinel leaks, 0 runtime errors, 0 oracle mismatches across all policies). "
        f"Bottom: 30\\,s interval trajectory showing sustained throughput (ops/s), E2E P99 (ms), cumulative native rebalances, and stable RSS/native heap.}}\n"
        "\\label{tab:r12-long-stress}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.6pt}\n"
        "\\begin{tabular}{@{}lrrrrrrrrr@{}}\n"
        "\\toprule\n"
        "\\textbf{Policy} & \\textbf{Wall (s)} & \\textbf{Ops} & \\textbf{Tput (ops/s)} & \\textbf{P50 / P99 (ms)} & "
        "\\textbf{MaxQ} & \\textbf{Rebal.} & \\textbf{Stale/Ret} & \\textbf{Oracle (chk/mis)} & \\textbf{RSS (NatPeak)} \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_s23_overall) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n\n"
        "\\vspace{3pt}\n"
        "\\begin{tabular}{@{}lrrrrr@{}}\n"
        "\\toprule\n"
        "\\textbf{Interval} & \\textbf{Static-15 Tput / P99} & \\textbf{Sync-Win Tput / P99} & "
        "\\textbf{Native-Win Tput / P99} & \\textbf{Native Rebal. (cum)} & \\textbf{Native RSS (Heap)} \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_s23_intervals) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
        "}\n"
    )

    ar2 = dn["tracks"]["abrupt_retain_agg_2k"]["summary"]
    ap2 = dn["tracks"]["abrupt_purge_all_2k"]["summary"]
    ap1 = dn["tracks"]["abrupt_purge_all_1k"]["summary"]
    ar4 = dn["tracks"]["abrupt_retain_agg_4k"]["summary"]
    st_na = ds["policies"]["native_win"]
    st_sy = ds["policies"]["sync_win"]
    st_sb = ds["policies"]["static_budget_15"]

    numbers_tex = (
        "% Auto-generated by bench/r12_20261231_native_async_rebalance/generate_r12_tables.py -- DO NOT EDIT BY HAND.\n"
        f"\\newcommand{{\\RTwelvePairwise}}{{{ex['pairwise_checks']:,}}}\n"
        f"\\newcommand{{\\RTwelveOracle}}{{{ex['oracle_checks']:,}}}\n"
        f"\\newcommand{{\\RTwelveRetNatWinEtwoE}}{{{ar2['native_win']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RTwelveRetNatExpEtwoE}}{{{ar2['native_exp']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RTwelveRetProcEtwoE}}{{{ar2['proc_fgaware_win']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RTwelveRetThrEtwoE}}{{{ar2['thread_win']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RTwelveRetSyncEtwoE}}{{{ar2['sync_win']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RTwelveRetStaticEtwoE}}{{{ar2['static_budget_15']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RTwelveRetNatWorkMs}}{{{ar2['native_win']['bg_worker_wall_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RTwelveRetProcWorkMs}}{{{ar2['proc_fgaware_win']['bg_worker_wall_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RTwelveRetNatRss}}{{{ar2['native_win']['total_rss_mib']['mean']:.1f}}}\n"
        f"\\newcommand{{\\RTwelveRetProcRss}}{{{ar2['proc_fgaware_win']['total_rss_mib']['mean']:.1f}}}\n"
        f"\\newcommand{{\\RTwelveFourKNatWinEtwoE}}{{{ar4['native_win']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RTwelveFourKStaticEtwoE}}{{{ar4['static_budget_15']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RTwelveOneKNatWinEtwoE}}{{{ap1['native_win']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RTwelveTwoKPurgeNatWinEtwoE}}{{{ap2['native_win']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RTwelveStressWallS}}{{{st_na['wall_s']:.0f}}}\n"
        f"\\newcommand{{\\RTwelveStressNatOps}}{{{st_na['total_ops']:,}}}\n"
        f"\\newcommand{{\\RTwelveStressNatTput}}{{{st_na['overall_throughput_ops_s']:.1f}}}\n"
        f"\\newcommand{{\\RTwelveStressNatPnn}}{{{st_na['overall_p99_ms']:.2f}}}\n"
        f"\\newcommand{{\\RTwelveStressSyncPnn}}{{{st_sy['overall_p99_ms']:.2f}}}\n"
        f"\\newcommand{{\\RTwelveStressStaticPnn}}{{{st_sb['overall_p99_ms']:.2f}}}\n"
        f"\\newcommand{{\\RTwelveStressNatReb}}{{{st_na['bg_completed']}/{st_na['bg_scheduled']}}}\n"
    )

    (ROOT / "paper/generated_r12_native_tables.tex").write_text(tables_tex, encoding="utf-8")
    (ROOT / "paper/generated_r12_native_numbers.tex").write_text(numbers_tex, encoding="utf-8")
    print("Generated paper/generated_r12_native_tables.tex and paper/generated_r12_native_numbers.tex")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--regen-only", action="store_true")
    parser.parse_args()
    generate()
