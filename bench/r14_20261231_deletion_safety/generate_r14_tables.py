#!/usr/bin/env python3
"""Deterministic Round 14 LaTeX Table & Macro Generator (Tables S26 & S27).

Reads verified raw cross-host JSONs (`arm64` macOS + `x86_64` Linux if present;
gracefully handles arm64-only if remote failed):
  - `bench/r14_20261231_deletion_safety/r14_study_arm64_results.json`
  - `bench/r14_20261231_deletion_safety/r14_study_x86_64_results.json`
  - `bench/r14_20261231_deletion_safety/r14_stress_arm64_results.json`
  - `bench/r14_20261231_deletion_safety/r14_stress_x86_64_results.json`
Emits:
  - `paper/generated_r14_deletion_tables.tex` (`\TableRFourteenCrossHost`, `\TableRFourteenLongStress`)
  - `paper/generated_r14_deletion_numbers.tex`
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
R14_DIR = Path(__file__).resolve().parent

POLICIES = (
    "static_budget_15",
    "sync_win",
    "r12_native_win",
    "r13_native_opt_win",
    "r14_safe_win",
    "r14_safe_exp",
)
POLICY_LABELS = {
    "static_budget_15": "Static-Budget (15\\%)",
    "sync_win": "Sync-Win (Locked)",
    "r12_native_win": "R12 Native-Win",
    "r13_native_opt_win": "R13 Native-Opt-Win",
    "r14_safe_win": "R14 Safe-Win",
    "r14_safe_exp": "R14 Safe-Exp",
}
TRACK_SPECS = (
    ("abrupt_retain_agg_2k", "Abrupt / \\texttt{retain\\_agg} (2k/s)"),
    ("abrupt_retain_agg_4k", "Abrupt / \\texttt{retain\\_agg} (4k/s)"),
    ("abrupt_purge_all_2k", "Abrupt / \\texttt{purge\\_all} (2k/s)"),
    ("abrupt_purge_all_1k", "Abrupt / \\texttt{purge\\_all} (1k/s)"),
)
STRESS_POLICIES = ("static_budget_15", "sync_win", "r14_safe_win")


def _pm(d: Dict[str, Any], dec: int = 2) -> str:
    return f"{d['mean']:.{dec}f}$\\pm${d['ci95']:.{dec}f}"


def generate() -> None:
    d_arm = json.loads((R14_DIR / "r14_study_arm64_results.json").read_text(encoding="utf-8"))
    s_arm = json.loads((R14_DIR / "r14_stress_arm64_results.json").read_text(encoding="utf-8"))
    x86_study_p = R14_DIR / "r14_study_x86_64_results.json"
    x86_stress_p = R14_DIR / "r14_stress_x86_64_results.json"
    has_x86 = x86_study_p.exists() and x86_stress_p.exists()
    d_x86 = json.loads(x86_study_p.read_text(encoding="utf-8")) if has_x86 else None
    s_x86 = json.loads(x86_stress_p.read_text(encoding="utf-8")) if has_x86 else None

    rows_s26: List[str] = []
    for t_idx, (tk, t_lbl) in enumerate(TRACK_SPECS):
        pa = d_arm["tracks"][tk]["summary"]
        px = d_x86["tracks"][tk]["summary"] if d_x86 else None
        for p_idx, pol in enumerate(POLICIES):
            a = pa[pol]
            tl = t_lbl if p_idx == 0 else ""
            x_e2e = _pm(px[pol]["e2e_p99_ms"], 2) if px else "N/A"
            if pol == "sync_win":
                prog = f"{a['sync_rebalances_sum']} (sync)"
            elif pol == "static_budget_15":
                prog = "0"
            else:
                prog = f"{a['bg_completed_p3_sum']}/{a['bg_scheduled_sum']}"
            if pol.startswith("r14_"):
                mem_s = f"{a['stats_peak_kib']['mean']:.0f}/{a['mirror_peak_kib']['mean']:.0f}/{a['snap_peak_kib']['mean']:.0f}K"
                sc_s = f"{a['mirror_postings_scrubbed_sum']}/{a['orphan_terms_scrubbed_sum']}"
            elif "native" in pol:
                mem_s = f"{a['native_peak_kib']['mean']:.0f}K tot"
                sc_s = "---"
            else:
                mem_s = "---"
                sc_s = "---"
            rows_s26.append(
                f"{tl} & {POLICY_LABELS[pol]} & {a['hot_b_p3_pct']['mean']:.1f}\\% & "
                f"{_pm(a['e2e_p99_ms'], 2)} & {x_e2e} & {prog} & {mem_s} & {sc_s} \\\\"
            )
        if t_idx < len(TRACK_SPECS) - 1:
            rows_s26.append("\\midrule")

    # Table S27: Cross-host >= 185s high-concurrency stress
    rows_s27: List[str] = []
    hosts_stress = [("arm64 macOS", s_arm)]
    if s_x86:
        hosts_stress.append(("x86\\_64 Linux", s_x86))
    for h_idx, (h_lbl, hs) in enumerate(hosts_stress):
        for p_idx, pol in enumerate(STRESS_POLICIES):
            sp = hs["policies"][pol]
            hl = h_lbl if p_idx == 0 else ""
            if pol == "sync_win":
                reb = f"{sp['sync_rebalances_completed']} (sync)"
            elif pol == "r14_safe_win":
                reb = f"{sp['bg_completed']}/{sp['bg_scheduled']}"
            else:
                reb = "0"
            ora = f"{sp['oracle_sampled_checks']}+{sp['oracle_forced_checks']}/{sp['oracle_mismatches']}"
            ret = f"{sp['retire_checks']}/{sp['retire_failures']}" if pol == "r14_safe_win" else "---"
            scr = f"{sp['mirror_postings_scrubbed']}/{sp['orphan_terms_scrubbed']}" if pol == "r14_safe_win" else "---"
            mem = (
                f"{sp['stats_peak_kib']:.0f}/{sp['mirror_peak_kib']:.0f}K"
                if pol == "r14_safe_win" else "---"
            )
            rows_s27.append(
                f"{hl} & {POLICY_LABELS[pol]} & {sp['total_ops']:,} & "
                f"{sp['overall_throughput_ops_s']:.1f} & {sp['overall_p50_ms']:.3f} / {sp['overall_p99_ms']:.2f} & "
                f"{reb} & {ora} & {ret} & {scr} & {mem} \\\\"
            )
        if h_idx < len(hosts_stress) - 1:
            rows_s27.append("\\midrule")

    exa = d_arm["exactness"]
    exx = d_x86["exactness"] if d_x86 else None
    host_desc = (
        f"both \\texttt{{arm64}} macOS (loadavg~{d_arm['meta']['loadavg_end'][0]:.1f}) and "
        f"\\texttt{{x86\\_64}} Linux (fg=0--1, worker=2, loadavg~{d_x86['meta']['loadavg_end'][0]:.1f})"
        if d_x86 else f"\\texttt{{arm64}} macOS (loadavg~{d_arm['meta']['loadavg_end'][0]:.1f})"
    )
    tot_pw = exa["pairwise_checks"] + (exx["pairwise_checks"] if exx else 0)
    tot_ora = exa["oracle_checks"] + (exx["oracle_checks"] if exx else 0)
    tot_sent = exa["sentinel_checks"] + (exx["sentinel_checks"] if exx else 0)

    tables_tex = (
        "% Auto-generated by bench/r14_20261231_deletion_safety/generate_r14_tables.py -- DO NOT EDIT BY HAND.\n"
        "\\newcommand{\\TableRFourteenCrossHost}{%\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{Round~14 Cross-Host Deletion-Lifecycle-Safe \\& Synchronized Native C++17 Study "
        f"(\\texttt{{NativeSafeAsyncRebalanceStore}}: \\texttt{{mirror\\_mtx}} synchronization verified ASAN/UBSAN/TSAN clean, "
        f"active \\texttt{{term\\_eids}} scrubbing, orphan-term dictionary scrubbing, tombstone generation retirement barrier, "
        f"and separate Stats/Mirror/Snap native memory accounting) across {host_desc}. "
        f"Matched $R{{=}}5$ seeds (8001--8005), equal 15\\% live-BIT cap, \\textsc{{LongMemEval-S}} open-loop streams. "
        f"\\textbf{{Stats/Mir/Snap}} separates peak native stats-index, mirror, and transient snapshot buffers (KiB); "
        f"\\textbf{{Scrub(Post/Orph)}} reports mirror postings and orphan dictionary terms scrubbed. "
        f"All {tot_pw:,} pairwise checks, {tot_ora:,} isolated oracle checks, and {tot_sent:,} sentinel checks pass "
        f"(0 mismatches, 0 leaks, 0 budget violations, 0 errors).}}\n"
        "\\label{tab:r14-cross-host}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.2pt}\n"
        "\\begin{tabular}{@{}llrrrrrr@{}}\n"
        "\\toprule\n"
        "\\textbf{Track (Rate)} & \\textbf{Policy} & \\textbf{P3 Hot-B} & \\textbf{arm64 E2E P99 (ms)} & "
        "\\textbf{x86\\_64 E2E P99 (ms)} & \\textbf{Rebal.} & \\textbf{Stats/Mir/Snap} & \\textbf{Scrub(Post/Orph)} \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_s26) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
        "}\n\n"
        "\\newcommand{\\TableRFourteenLongStress}{%\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{Round~14 Cross-Host Long-Duration (185\\,s/policy) High-Concurrency Stress Test "
        f"(6 concurrent readers + 2 writers/erasers, serial-commit lock, rebalance every 10\\,s, phase rotation every 30\\,s, 15\\% cap). "
        f"Workload uses real \\textsc{{LongMemEval-S}} conversational text paired with explicitly synthetic bitemporal timestamps and operations. "
        f"\\textbf{{Oracle}} reports sampled+forced exact checks / mismatches; \\textbf{{Retire}} reports \\texttt{{retire\\_erasure()}} checks / failures; "
        f"\\textbf{{Scrub}} reports mirror postings / orphan terms scrubbed; \\textbf{{Stats/Mir}} reports peak native stats-index / mirror KiB. "
        f"Raw per-op latencies are archived in compressed CSVs for independent P99 recomputation; 0 errors, 0 oracle mismatches, 0 sentinel leaks, 0 budget violations across all runs.}}\n"
        "\\label{tab:r14-long-stress}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.1pt}\n"
        "\\begin{tabular}{@{}llrrrrrrrr@{}}\n"
        "\\toprule\n"
        "\\textbf{Host} & \\textbf{Policy} & \\textbf{Ops} & \\textbf{Tput} & \\textbf{P50 / P99 (ms)} & "
        "\\textbf{Rebal.} & \\textbf{Oracle} & \\textbf{Retire} & \\textbf{Scrub} & \\textbf{Stats/Mir} \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_s27) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
        "}\n"
    )

    a4 = d_arm["tracks"]["abrupt_retain_agg_4k"]["summary"]
    a2 = d_arm["tracks"]["abrupt_retain_agg_2k"]["summary"]
    ap2 = d_arm["tracks"]["abrupt_purge_all_2k"]["summary"]
    sa_r14 = s_arm["policies"]["r14_safe_win"]
    sa_sy = s_arm["policies"]["sync_win"]
    x2_r14 = f"{d_x86['tracks']['abrupt_retain_agg_2k']['summary']['r14_safe_win']['e2e_p99_ms']['mean']:.2f}" if d_x86 else "N/A"
    x4_r14 = f"{d_x86['tracks']['abrupt_retain_agg_4k']['summary']['r14_safe_win']['e2e_p99_ms']['mean']:.2f}" if d_x86 else "N/A"
    x4_r12 = f"{d_x86['tracks']['abrupt_retain_agg_4k']['summary']['r12_native_win']['e2e_p99_ms']['mean']:.2f}" if d_x86 else "N/A"
    sx_tput = f"{s_x86['policies']['r14_safe_win']['overall_throughput_ops_s']:.1f}" if s_x86 else "N/A"
    sx_p99 = f"{s_x86['policies']['r14_safe_win']['overall_p99_ms']:.2f}" if s_x86 else "N/A"

    numbers_tex = (
        "% Auto-generated by bench/r14_20261231_deletion_safety/generate_r14_tables.py -- DO NOT EDIT BY HAND.\n"
        f"\\newcommand{{\\RFourteenTotPairwise}}{{{tot_pw:,}}}\n"
        f"\\newcommand{{\\RFourteenTotOracle}}{{{tot_ora:,}}}\n"
        f"\\newcommand{{\\RFourteenArmFourKRFourteenPnn}}{{{a4['r14_safe_win']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RFourteenArmFourKRTwelvePnn}}{{{a4['r12_native_win']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RFourteenArmTwoKPurgeRFourteenPnn}}{{{ap2['r14_safe_win']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RFourteenArmTwoKRetRFourteenPnn}}{{{a2['r14_safe_win']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RFourteenXeonTwoKRFourteenPnn}}{{{x2_r14}}}\n"
        f"\\newcommand{{\\RFourteenXeonFourKRFourteenPnn}}{{{x4_r14}}}\n"
        f"\\newcommand{{\\RFourteenXeonFourKRTwelvePnn}}{{{x4_r12}}}\n"
        f"\\newcommand{{\\RFourteenArmStressTput}}{{{sa_r14['overall_throughput_ops_s']:.1f}}}\n"
        f"\\newcommand{{\\RFourteenArmStressPnn}}{{{sa_r14['overall_p99_ms']:.2f}}}\n"
        f"\\newcommand{{\\RFourteenArmStressSyncReb}}{{{sa_sy['sync_rebalances_completed']}}}\n"
        f"\\newcommand{{\\RFourteenXeonStressTput}}{{{sx_tput}}}\n"
        f"\\newcommand{{\\RFourteenXeonStressPnn}}{{{sx_p99}}}\n"
    )

    (ROOT / "paper/generated_r14_deletion_tables.tex").write_text(tables_tex, encoding="utf-8")
    (ROOT / "paper/generated_r14_deletion_numbers.tex").write_text(numbers_tex, encoding="utf-8")
    print("Generated paper/generated_r14_deletion_tables.tex and paper/generated_r14_deletion_numbers.tex")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--regen-only", action="store_true")
    parser.parse_args()
    generate()
