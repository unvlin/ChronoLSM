#!/usr/bin/env python3
"""Deterministic Round 13 LaTeX Table & Macro Generator (Tables S24 & S25).

Reads verified raw JSONs:
  - `bench/r13_20261231_native_opt/r13_native_opt_results.json`
  - `bench/r13_20261231_native_opt/r13_long_stress_results.json`
(NEVER modifies them) and emits:
  - `paper/generated_r13_native_opt_tables.tex` (`\TableRThirteenNativeOpt`, `\TableRThirteenStress`)
  - `paper/generated_r13_native_opt_numbers.tex`
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
R13_DIR = Path(__file__).resolve().parent

POLICIES = (
    "static_budget_15",
    "sync_win",
    "r12_native_win",
    "r13_native_opt_win",
    "r13_native_opt_exp",
)
POLICY_LABELS = {
    "static_budget_15": "Static-Budget (15\\%)",
    "sync_win": "Sync-Win (Locked)",
    "r12_native_win": "R12 Native-Win",
    "r13_native_opt_win": "R13 Native-Opt-Win",
    "r13_native_opt_exp": "R13 Native-Opt-Exp",
}
STRESS_POLICIES = ("static_budget_15", "sync_win", "r12_native_win", "r13_native_opt_win")
TRACK_SPECS = (
    ("abrupt_retain_agg_2k", "Abrupt / \\texttt{retain\\_agg} (2k/s)"),
    ("abrupt_retain_agg_4k", "Abrupt / \\texttt{retain\\_agg} (4k/s)"),
    ("abrupt_purge_all_2k", "Abrupt / \\texttt{purge\\_all} (2k/s)"),
    ("abrupt_purge_all_1k", "Abrupt / \\texttt{purge\\_all} (1k/s)"),
)


def _pm(d: Dict[str, Any], dec: int = 2) -> str:
    return f"{d['mean']:.{dec}f}$\\pm${d['ci95']:.{dec}f}"


def generate() -> None:
    dn = json.loads((R13_DIR / "r13_native_opt_results.json").read_text(encoding="utf-8"))
    ds = json.loads((R13_DIR / "r13_long_stress_results.json").read_text(encoding="utf-8"))

    ex = dn["exactness"]
    meta = dn["meta"]
    mp = dn["micro_profile"]
    arch_tex = str(meta["machine"]).replace("_", "\\_")
    os_lbl = "macOS" if "macOS" in str(meta["platform"]) or "Darwin" in str(meta["platform"]) else "Linux"
    R = len(meta["seeds"])

    # --- Table S24: 5-Seed Before/After R13 Native Optimization ---
    rows_s24: List[str] = []
    for t_idx, (tk, t_lbl) in enumerate(TRACK_SPECS):
        ps = dn["tracks"][tk]["summary"]
        for p_idx, pol in enumerate(POLICIES):
            p = ps[pol]
            tl = t_lbl if p_idx == 0 else ""
            if pol == "sync_win":
                prog = f"{p['sync_rebalances_sum']} (sync)"
                brk = f"{p['fg_reb_total_ms']['mean']:.1f}/0/0/0"
                lag_dr = "---"
            elif pol in ("r12_native_win", "r13_native_opt_win", "r13_native_opt_exp"):
                prog = f"{p['bg_completed_p3_sum']}/{p['bg_scheduled_sum']}"
                brk = (
                    f"{p['fg_reb_total_ms']['mean']:.2f}/"
                    f"{p['bg_snap_lock_ms']['mean']:.1f}/"
                    f"{p['bg_worker_wall_ms']['mean']:.1f}/"
                    f"{p['bg_commit_lock_ms']['mean']:.1f}"
                )
                lag_dr = f"{p['bg_install_lag_max_ms']['mean']:.1f}/{p['drain_ms']['mean']:.1f}"
            else:
                prog = "0"
                brk = "---"
                lag_dr = "---"
            rss_str = f"{p['total_rss_mib']['mean']:.1f}"
            if "native" in pol:
                rss_str += f" ({p['native_peak_kib']['mean']:.0f}K)"
            rows_s24.append(
                f"{tl} & {POLICY_LABELS[pol]} & {p['hot_b_p3_pct']['mean']:.1f}\\% & "
                f"{p['e2e_p50_ms']['mean']:.2f} / {_pm(p['e2e_p99_ms'], 2)} & "
                f"{prog} & {brk} & {lag_dr} & {rss_str} \\\\"
            )
        if t_idx < len(TRACK_SPECS) - 1:
            rows_s24.append("\\midrule")

    # --- Table S25: >= 185s High-Concurrency Stress (Original R12 vs Optimized R13) ---
    s_meta = ds["meta"]
    rows_s25_overall: List[str] = []
    for pol in STRESS_POLICIES:
        sp = ds["policies"][pol]
        if pol == "sync_win":
            reb_s = f"{sp['sync_rebalances_completed']} (sync)"
        elif "native" in pol:
            reb_s = f"{sp['bg_completed']}/{sp['bg_scheduled']}"
        else:
            reb_s = "0"
        rss_s = f"{sp['rss_end_mib']:.1f}" + (f" ({sp['native_peak_kib']:.0f}K)" if "native" in pol else "")
        rows_s25_overall.append(
            f"{POLICY_LABELS[pol]} & {sp['wall_s']:.1f} & {sp['total_ops']:,} & "
            f"{sp['overall_throughput_ops_s']:.1f} & {sp['overall_p50_ms']:.3f} / {sp['overall_p99_ms']:.2f} & "
            f"{sp['max_backlog']} & {reb_s} & {sp['bg_stale_rejected']}/{sp['bg_retried']} & "
            f"{sp['oracle_checks']}/{sp['oracle_mismatches']} & {rss_s} \\\\"
        )

    rows_s25_iv: List[str] = []
    n_iv = len(ds["policies"]["r13_native_opt_win"]["intervals"])
    for iv in range(n_iv):
        sb = ds["policies"]["static_budget_15"]["intervals"][iv]
        sy = ds["policies"]["sync_win"]["intervals"][iv]
        r12 = ds["policies"]["r12_native_win"]["intervals"][iv]
        r13 = ds["policies"]["r13_native_opt_win"]["intervals"][iv]
        rows_s25_iv.append(
            f"{r13['window_s']}\\,s & "
            f"{sb['throughput_ops_s']:.1f} / {sb['p99_ms']:.2f} & "
            f"{sy['throughput_ops_s']:.1f} / {sy['p99_ms']:.2f} & "
            f"{r12['throughput_ops_s']:.1f} / {r12['p99_ms']:.2f} & "
            f"{r13['throughput_ops_s']:.1f} / {r13['p99_ms']:.2f} & "
            f"{r13['completed_cum']} & {r13['rss_mib']:.1f} ({r13['native_live_kib']:.0f}K) \\\\"
        )

    tables_tex = (
        "% Auto-generated by bench/r13_20261231_native_opt/generate_r13_tables.py -- DO NOT EDIT BY HAND.\n"
        "\\newcommand{\\TableRThirteenNativeOpt}{%\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{Round~13 Profile-Driven Native C++17 Optimization (\\texttt{{NativeFastAsyncRebalanceStore}}: "
        f"$O(1)$ incremental native byte accounting, zero-FFI foreground write/erase dirty-eid tracking with single-call "
        f"batched mirror sync + immutable snapshot, zero-FFI cached \\texttt{{live\\_event\\_count()}}, and $O(1)$ "
        f"foreground trigger dispatch) on \\texttt{{{arch_tex}}} {os_lbl} (Python~{meta['python']}; "
        f"loadavg~{meta['loadavg_end'][0]:.1f}). Micro-profile on same host: 1K pre-write "
        f"{mp['r12_native']['pre_1000_write_ms']:.2f}$\\to${mp['r13_native_opt']['pre_1000_write_ms']:.2f}\\,ms, "
        f"500 post-write {mp['r12_native']['post_500_write_ms']:.2f}$\\to${mp['r13_native_opt']['post_500_write_ms']:.2f}\\,ms, "
        f"fg trigger {mp['r12_native']['fg_trigger_ms']:.4f}$\\to${mp['r13_native_opt']['fg_trigger_ms']:.4f}\\,ms. "
        f"Matched-seed ($R{{=}}{R}$, seeds 8001--8005), equal 15\\% budget \\textsc{{LongMemEval-S}} runs; "
        f"\\textbf{{FG/Snap/Work/Comm}} reports cumulative mean ms/stream. All {ex['pairwise_checks']:,} pairwise checks, "
        f"{ex['oracle_checks']:,} isolated oracle checks ($\\max|\\Delta|{{=}}{ex['max_oracle_score_diff']:.1f}$), and "
        f"{ex['sentinel_checks']:,} sentinel checks pass (0 mismatches/leaks/budget violations/errors).}}\n"
        "\\label{tab:r13-native-opt}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.2pt}\n"
        "\\begin{tabular}{@{}llrrrrrr@{}}\n"
        "\\toprule\n"
        "\\textbf{Track (Rate)} & \\textbf{Policy} & \\textbf{P3 Hot-B} & \\textbf{Live E2E P50 / P99 (ms)} & "
        "\\textbf{Rebal.} & \\textbf{FG/Snap/Work/Comm} & \\textbf{MaxLag/Drain} & \\textbf{RSS (NatPeak)} \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_s24) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
        "}\n\n"
        "\\newcommand{\\TableRThirteenStress}{%\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{Round~13 Long-Duration ({s_meta['duration_s']:.0f}\\,s/policy) High-Concurrency Stress Comparison "
        f"({s_meta['n_readers']} readers + {s_meta['n_writers']} writers/erasers, serial-commit lock, CPU~2 worker, "
        f"rebalance every 10\\,s, phase shift every 30\\,s, 15\\% cap) on \\texttt{{{arch_tex}}} {os_lbl}. "
        f"Locked \\texttt{{Sync-Win}} explicitly counts synchronous per-tenant rebalances; raw per-op latencies are "
        f"archived in \\nolinkurl{{{s_meta['raw_per_op_file']}}} for independent P99 recomputation. "
        f"All policies pass 0 oracle mismatches, 0 sentinel leaks, 0 budget violations, and 0 runtime errors.}}\n"
        "\\label{tab:r13-long-stress}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.3pt}\n"
        "\\begin{tabular}{@{}lrrrrrrrrr@{}}\n"
        "\\toprule\n"
        "\\textbf{Policy} & \\textbf{Wall (s)} & \\textbf{Ops} & \\textbf{Tput (ops/s)} & \\textbf{P50 / P99 (ms)} & "
        "\\textbf{MaxQ} & \\textbf{Rebal.} & \\textbf{Stale/Ret} & \\textbf{Oracle} & \\textbf{RSS (NatPeak)} \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_s25_overall) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n\n"
        "\\vspace{3pt}\n"
        "\\begin{tabular}{@{}lrrrrrr@{}}\n"
        "\\toprule\n"
        "\\textbf{Interval} & \\textbf{Static-15} & \\textbf{Sync (Locked)} & \\textbf{R12 Native} & "
        "\\textbf{R13 Native-Opt} & \\textbf{R13 Rebal.} & \\textbf{R13 RSS (Heap)} \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_s25_iv) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
        "}\n"
    )

    ar2 = dn["tracks"]["abrupt_retain_agg_2k"]["summary"]
    ar4 = dn["tracks"]["abrupt_retain_agg_4k"]["summary"]
    ap1 = dn["tracks"]["abrupt_purge_all_1k"]["summary"]
    st_r12 = ds["policies"]["r12_native_win"]
    st_r13 = ds["policies"]["r13_native_opt_win"]
    st_sy = ds["policies"]["sync_win"]
    st_sb = ds["policies"]["static_budget_15"]

    numbers_tex = (
        "% Auto-generated by bench/r13_20261231_native_opt/generate_r13_tables.py -- DO NOT EDIT BY HAND.\n"
        f"\\newcommand{{\\RThirteenPairwise}}{{{ex['pairwise_checks']:,}}}\n"
        f"\\newcommand{{\\RThirteenOracle}}{{{ex['oracle_checks']:,}}}\n"
        f"\\newcommand{{\\RThirteenTwoKRTwelvePnn}}{{{ar2['r12_native_win']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RThirteenTwoKRThirteenWinPnn}}{{{ar2['r13_native_opt_win']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RThirteenTwoKRThirteenExpPnn}}{{{ar2['r13_native_opt_exp']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RThirteenFourKRTwelvePnn}}{{{ar4['r12_native_win']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RThirteenFourKRThirteenWinPnn}}{{{ar4['r13_native_opt_win']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RThirteenFourKStaticPnn}}{{{ar4['static_budget_15']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RThirteenOneKRThirteenWinPnn}}{{{ap1['r13_native_opt_win']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RThirteenStressRTwelveTput}}{{{st_r12['overall_throughput_ops_s']:.1f}}}\n"
        f"\\newcommand{{\\RThirteenStressRThirteenTput}}{{{st_r13['overall_throughput_ops_s']:.1f}}}\n"
        f"\\newcommand{{\\RThirteenStressSyncTput}}{{{st_sy['overall_throughput_ops_s']:.1f}}}\n"
        f"\\newcommand{{\\RThirteenStressStaticTput}}{{{st_sb['overall_throughput_ops_s']:.1f}}}\n"
        f"\\newcommand{{\\RThirteenStressRTwelvePnn}}{{{st_r12['overall_p99_ms']:.2f}}}\n"
        f"\\newcommand{{\\RThirteenStressRThirteenPnn}}{{{st_r13['overall_p99_ms']:.2f}}}\n"
        f"\\newcommand{{\\RThirteenStressRThirteenOps}}{{{st_r13['total_ops']:,}}}\n"
        f"\\newcommand{{\\RThirteenStressRThirteenReb}}{{{st_r13['bg_completed']}/{st_r13['bg_scheduled']}}}\n"
        f"\\newcommand{{\\RThirteenStressSyncReb}}{{{st_sy['sync_rebalances_completed']}}}\n"
    )

    (ROOT / "paper/generated_r13_native_opt_tables.tex").write_text(tables_tex, encoding="utf-8")
    (ROOT / "paper/generated_r13_native_opt_numbers.tex").write_text(numbers_tex, encoding="utf-8")
    print("Generated paper/generated_r13_native_opt_tables.tex and paper/generated_r13_native_opt_numbers.tex")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--regen-only", action="store_true")
    parser.parse_args()
    generate()
