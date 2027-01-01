#!/usr/bin/env python3
"""Deterministic Round 7 LaTeX Table & Macro Generator (Tables S16 & S17).

Reads verified raw JSON artifacts (NEVER modifies them):
  - Table S16: Second-Machine Hardware Replication (x86_64 Linux Xeon Gold 6448Y
    vs. arm64 macOS Apple M5) on exact matched R4 (100K paired, R=5 vs R=10)
    and R6 (LoCoMo-10 online mixed, R=5 seeds 7001..7005).
  - Table S17: Independent LongMemEval-S Real-Text Corpus (10 tenants, 5,177-turn
    source pool, 2,841 preloaded + 1,500 mixed ops/stream x R=5 seeds) comparing
    ES-Zero, Static, Adaptive-Cum, Adaptive-Win (W=20), and Adaptive-Exp (H=10)
    with true open-loop arrival-to-completion E2E P50/P99 (rebalance included).

Emits:
  - paper/generated_r7_tables.tex (`\TableRSevenHardwareReplication`, `\TableRSevenLongMemEvalDecay`)
  - paper/generated_r7_numbers.tex
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
R7_DIR = Path(__file__).resolve().parent
HW_DIR = R7_DIR / "hw_rep_x86_64"

POLICIES = ("es_zero", "static_32", "adaptive_cum", "adaptive_win", "adaptive_exp")
POLICY_LABELS = {
    "es_zero": "ES-Zero (0\\%)",
    "static_32": "Static ($\\tau{=}32$)",
    "adaptive_cum": "Adaptive-Cum (15\\%)",
    "adaptive_win": "Adaptive-Win ($W{=}20$)",
    "adaptive_exp": "Adaptive-Exp ($H{=}10$)",
}
TRACK_SPECS = (
    ("abrupt_purge_all", "Abrupt / \\texttt{purge\\_all}"),
    ("gradual_purge_all", "Gradual / \\texttt{purge\\_all}"),
    ("abrupt_retain_agg", "Abrupt / \\texttt{retain\\_agg}"),
)


def _pm(d: Dict[str, Any], dec: int = 3) -> str:
    return f"{d['mean']:.{dec}f}$\\pm${d['ci95']:.{dec}f}"


def generate() -> None:
    r4_m5 = json.loads((ROOT / "bench/r4_20261231_paired/r4_paired_results.json").read_text(encoding="utf-8"))
    r6_m5 = json.loads((ROOT / "bench/r6_20261231_online_mixed/r6_online_mixed_results.json").read_text(encoding="utf-8"))
    r4_x86 = json.loads((HW_DIR / "r4_x86_64_results.json").read_text(encoding="utf-8"))
    r6_x86 = json.loads((HW_DIR / "r6_x86_64_results.json").read_text(encoding="utf-8"))
    hw_meta = json.loads((HW_DIR / "hw_metadata.json").read_text(encoding="utf-8"))
    r7_lme = json.loads((R7_DIR / "r7_longmemeval_results.json").read_text(encoding="utf-8"))

    # --- Table S16: Second-Machine Hardware Replication ---
    h_m5 = r4_m5["aggregate"]["head"]
    hp_m5 = r4_m5["aggregate"]["hist_paired"]
    h_x86 = r4_x86["aggregate"]["head"]
    hp_x86 = r4_x86["aggregate"]["hist_paired"]

    r6_m5_p = r6_m5["streams"]["purge_all"]["policy_summary"]
    r6_x86_p = r6_x86["streams"]["purge_all"]["policy_summary"]
    r6_m5_r = r6_m5["streams"]["retain_agg"]["policy_summary"]
    r6_x86_r = r6_x86["streams"]["retain_agg"]["policy_summary"]

    def _r6_row(host_lbl: str, stream_lbl: str, ps: Dict[str, Any], pol: str, pol_lbl: str) -> str:
        bo = ps[pol]["by_op"]
        return (
            f"{host_lbl} & {stream_lbl} & {pol_lbl} & "
            f"{ps[pol]['df_event_pct_p3']['mean']:.1f}\\% & "
            f"{bo['recall_hist']['p50_ms']['mean']:.3f} / {bo['recall_hist']['p99_ms']['mean']:.3f} & "
            f"{bo['snapshot_stats']['p50_ms']['mean']:.3f} / {bo['snapshot_stats']['p99_ms']['mean']:.3f} & "
            f"{bo['write']['p50_ms']['mean']:.3f} & "
            f"{bo['erase']['p50_ms']['mean']:.3f} \\\\"
        )

    r6_rows: List[str] = [
        _r6_row("arm64 M5 (Py 3.9)", "\\texttt{purge\\_all}", r6_m5_p, "static_32", "Static ($\\tau{=}32$)"),
        _r6_row("", "", r6_m5_p, "adaptive_15", "Adaptive (15\\%)"),
        _r6_row("x86\\_64 Xeon (Py 3.10)", "\\texttt{purge\\_all}", r6_x86_p, "static_32", "Static ($\\tau{=}32$)"),
        _r6_row("", "", r6_x86_p, "adaptive_15", "Adaptive (15\\%)"),
        "\\midrule",
        _r6_row("arm64 M5 (Py 3.9)", "\\texttt{retain\\_agg}", r6_m5_r, "static_32", "Static ($\\tau{=}32$)"),
        _r6_row("", "", r6_m5_r, "adaptive_15", "Adaptive (15\\%)"),
        _r6_row("x86\\_64 Xeon (Py 3.10)", "\\texttt{retain\\_agg}", r6_x86_r, "static_32", "Static ($\\tau{=}32$)"),
        _r6_row("", "", r6_x86_r, "adaptive_15", "Adaptive (15\\%)"),
    ]

    tab_s16 = (
        "\\newcommand{\\TableRSevenHardwareReplication}{%\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\caption{Round~7 Second-Machine Hardware Replication (frozen \\nolinkurl{snapshot_engine.py} SHA-256 \\texttt{dced5b1d\\dots}): "
        "\\textbf{arm64 macOS} (Apple~M5, 10~CPUs, 24\\,GiB RAM, Python~3.9.6) vs.\\ "
        "\\textbf{x86\\_64 Linux} (Intel Xeon Gold~6448Y, 128~logical CPUs, 2.0\\,TiB RAM, Linux~5.14, Python~3.10.12). "
        "Panel~A reproduces the Round~4 100K paired benchmark ($R{=}10$ on M5 vs.\\ $R{=}5$ matching seeds 4001--4005 on Xeon; $0$ mismatches, \\texttt{max\\_score\\_diff}=0.0). "
        "Panel~B reproduces the Round~6 LoCoMo-10 online mixed study ($R{=}5$ identical seeds 7001--7005; $22{,}444$ pairwise + $3{,}774$ oracle checks, $0$ mismatches on both hosts).}\n"
        "\\label{tab:r7-hw-replication}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{@{}lrrrrrr@{}}\n"
        "\\toprule\n"
        "\\multicolumn{7}{@{}l}{\\textbf{Panel A: Round~4 100K Paired Active-Head \\& 4-Way Rotated Historical Benchmark (mean $\\pm$ 95\\% Student-$t$ CI)}} \\\\\n"
        "\\midrule\n"
        "\\textbf{Host Architecture} & \\textbf{Head v1 P50} & \\textbf{Head v2 P50} & \\textbf{Hist v2 P50} & \\textbf{Oracle P50} & \\textbf{Oracle / v2} & \\textbf{Flux / v2} \\\\\n"
        "\\midrule\n"
        f"arm64 M5 ($R{{=}}10$) & {_pm(h_m5['v1_p50_ms'])} & {_pm(h_m5['v2_p50_ms'])} & {_pm(hp_m5['v2_p50_ms'])} & {_pm(hp_m5['oracle_p50_ms'], 1)} & {hp_m5['mean_of_ratios_oracle_over_v2']['mean']:.1f}$\\times$ & {hp_m5['mean_of_ratios_flux_over_v2']['mean']:.1f}$\\times$ \\\\\n"
        f"x86\\_64 Xeon ($R{{=}}5$) & {_pm(h_x86['v1_p50_ms'])} & {_pm(h_x86['v2_p50_ms'])} & {_pm(hp_x86['v2_p50_ms'])} & {_pm(hp_x86['oracle_p50_ms'], 1)} & {hp_x86['mean_of_ratios_oracle_over_v2']['mean']:.1f}$\\times$ & {hp_x86['mean_of_ratios_flux_over_v2']['mean']:.1f}$\\times$ \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}\n\n"
        "\\vspace{3pt}\n"
        "\\begin{tabular}{@{}lllrrrrr@{}}\n"
        "\\toprule\n"
        "\\multicolumn{8}{@{}l}{\\textbf{Panel B: Round~6 LoCoMo-10 Online Mixed Multi-Tenant Replication (P50 / P99 ms, mean over identical $R{=}5$ seeds)}} \\\\\n"
        "\\midrule\n"
        "\\textbf{Host Architecture} & \\textbf{Stream} & \\textbf{Policy} & \\textbf{DF Ev.} & \\textbf{Hist P50/P99} & \\textbf{Stats P50/P99} & \\textbf{Write P50} & \\textbf{Erase P50} \\\\\n"
        "\\midrule\n"
        + "\n".join(r6_rows) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
        "}\n"
    )

    # --- Table S17: Independent LongMemEval Decay/Window + Open-Loop E2E P99 ---
    c7 = r7_lme["corpus"]
    corr7 = r7_lme["correctness"]
    lme_rows: List[str] = []
    for t_idx, (tk, t_lbl) in enumerate(TRACK_SPECS):
        ps = r7_lme["tracks"][tk]["policy_summary"]
        for p_idx, pol in enumerate(POLICIES):
            p = ps[pol]
            tl = t_lbl if p_idx == 0 else ""
            lme_rows.append(
                f"{tl} & {POLICY_LABELS[pol]} & {p['df_event_pct_p3']['mean']:.1f}\\% & "
                f"{p['hotA_p3_pct']['mean']:.1f}\\% / {p['hotB_p3_pct']['mean']:.1f}\\% & "
                f"{p['stats_p3_p50_ms']['mean']:.3f} / {p['stats_p3_p99_ms']['mean']:.3f} & "
                f"{p['overall_svc_p50_ms']['mean']:.3f} / {p['overall_svc_p99_ms']['mean']:.3f} & "
                f"{p['overall_e2e_p50_ms']['mean']:.3f} / {p['overall_e2e_p99_ms']['mean']:.3f} & "
                f"{p['rebalance_total_ms']['mean']:.2f} \\\\"
            )
        if t_idx < len(TRACK_SPECS) - 1:
            lme_rows.append("\\midrule")

    tab_s17 = (
        "\\newcommand{\\TableRSevenLongMemEvalDecay}{%\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{Round~7 Independent \\textsc{{LongMemEval-S}} Real-Text Study ({c7['tenants']} tenants, "
        f"{c7['source_pool_turns']:,}-turn source pool; {c7['preload_turns']:,} preloaded, followed by "
        f"{c7['online_ops_per_stream']:,} mixed ops per seed/stream $\\times$ $R{{=}}{r7_lme['R']}$ seeds replayed under 5 policies; "
        f"isolated \\texttt{{TelemetryPolicySnapshotStore}} subclass over frozen \\nolinkurl{{snapshot_engine.py}}; "
        f"open-loop Poisson arrivals at $\\bar{{\\Delta}}{{=}}{c7['open_loop_mean_interarrival_ms']:.2f}$\\,ms, single-writer serial queue with synchronous rebalance included in service and E2E P99). "
        f"All {corr7['pairwise_checks']:,} pairwise checks, {corr7['oracle_hist_recall_checks'] + corr7['oracle_stats_checks']:,} isolated oracle checks, "
        f"and {corr7['sentinel_checks']:,} sentinel checks pass with {corr7['oracle_mismatches']} mismatches, {corr7['budget_violations']} budget violations, and {corr7['sentinel_leaks']} leaks.}}\n"
        "\\label{tab:r7-longmemeval-decay}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{3.0pt}\n"
        "\\begin{tabular}{@{}llrrrrrr@{}}\n"
        "\\toprule\n"
        "\\textbf{Drift / Erasure} & \\textbf{Policy} & \\textbf{DF Ev.} & \\textbf{P3 Hot-A / B} & \\textbf{P3 Stats P50/P99} & \\textbf{Svc P50/P99} & \\textbf{Open-Loop E2E P50/P99} & \\textbf{Reb. (ms)} \\\\\n"
        "\\midrule\n"
        + "\n".join(lme_rows) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
        "}\n"
    )

    tables_tex = (
        "% Auto-generated by bench/r7_20261231_hw_and_decay/generate_r7_tables.py -- DO NOT EDIT BY HAND.\n"
        + tab_s16 + "\n" + tab_s17
    )

    # Macros for main paper & supplement prose
    ap = r7_lme["tracks"]["abrupt_purge_all"]["policy_summary"]
    gp = r7_lme["tracks"]["gradual_purge_all"]["policy_summary"]
    ar = r7_lme["tracks"]["abrupt_retain_agg"]["policy_summary"]
    ap_pair = r7_lme["tracks"]["abrupt_purge_all"]["paired_comparisons"]
    tot_ora7 = corr7["oracle_hist_recall_checks"] + corr7["oracle_stats_checks"]

    numbers_tex = (
        "% Auto-generated by bench/r7_20261231_hw_and_decay/generate_r7_tables.py -- DO NOT EDIT BY HAND.\n"
        f"\\newcommand{{\\RSevenXeonOracleSpeedup}}{{{hp_x86['mean_of_ratios_oracle_over_v2']['mean']:.1f}\\times}}\n"
        f"\\newcommand{{\\RSevenXeonFluxSpeedup}}{{{hp_x86['mean_of_ratios_flux_over_v2']['mean']:.1f}\\times}}\n"
        f"\\newcommand{{\\RSevenXeonHistPFifty}}{{{hp_x86['v2_p50_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSevenXeonHeadVTwoPFifty}}{{{h_x86['v2_p50_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSevenXeonHeadVOnePFifty}}{{{h_x86['v1_p50_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSevenLmePoolTurns}}{{{c7['source_pool_turns']:,}}}\n"
        f"\\newcommand{{\\RSevenLmePreloadTurns}}{{{c7['preload_turns']:,}}}\n"
        f"\\newcommand{{\\RSevenLmeOnlineOps}}{{{c7['online_ops_per_stream']:,}}}\n"
        f"\\newcommand{{\\RSevenLmePairwiseChecks}}{{{corr7['pairwise_checks']:,}}}\n"
        f"\\newcommand{{\\RSevenLmeOracleChecks}}{{{tot_ora7:,}}}\n"
        f"\\newcommand{{\\RSevenLmeSentinelChecks}}{{{corr7['sentinel_checks']:,}}}\n"
        f"\\newcommand{{\\RSevenAbruptCumHotA}}{{{ap['adaptive_cum']['hotA_p3_pct']['mean']:.1f}\\%}}\n"
        f"\\newcommand{{\\RSevenAbruptCumHotB}}{{{ap['adaptive_cum']['hotB_p3_pct']['mean']:.1f}\\%}}\n"
        f"\\newcommand{{\\RSevenAbruptWinHotA}}{{{ap['adaptive_win']['hotA_p3_pct']['mean']:.1f}\\%}}\n"
        f"\\newcommand{{\\RSevenAbruptWinHotB}}{{{ap['adaptive_win']['hotB_p3_pct']['mean']:.1f}\\%}}\n"
        f"\\newcommand{{\\RSevenAbruptExpHotA}}{{{ap['adaptive_exp']['hotA_p3_pct']['mean']:.1f}\\%}}\n"
        f"\\newcommand{{\\RSevenAbruptExpHotB}}{{{ap['adaptive_exp']['hotB_p3_pct']['mean']:.1f}\\%}}\n"
        f"\\newcommand{{\\RSevenAbruptWinDF}}{{{ap['adaptive_win']['df_event_pct_p3']['mean']:.1f}\\%}}\n"
        f"\\newcommand{{\\RSevenAbruptExpDF}}{{{ap['adaptive_exp']['df_event_pct_p3']['mean']:.1f}\\%}}\n"
        f"\\newcommand{{\\RSevenAbruptWinEtwoE}}{{{ap['adaptive_win']['overall_e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RSevenAbruptExpEtwoE}}{{{ap['adaptive_exp']['overall_e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RSevenAbruptCumEtwoE}}{{{ap['adaptive_cum']['overall_e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RSevenAbruptWinVsCumEtwoEDiff}}{{{ap_pair['adaptive_win_vs_adaptive_cum']['delta_overall_e2e_p99_ms']['mean']:+.2f}\\pm{ap_pair['adaptive_win_vs_adaptive_cum']['delta_overall_e2e_p99_ms']['ci95']:.2f}}}\n"
        f"\\newcommand{{\\RSevenGradualStaticEtwoE}}{{{gp['static_32']['overall_e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RSevenGradualWinEtwoE}}{{{gp['adaptive_win']['overall_e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RSevenRetainStaticEtwoE}}{{{ar['static_32']['overall_e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RSevenRetainWinEtwoE}}{{{ar['adaptive_win']['overall_e2e_p99_ms']['mean']:.2f}}}\n"
    )

    (ROOT / "paper/generated_r7_tables.tex").write_text(tables_tex, encoding="utf-8")
    (ROOT / "paper/generated_r7_numbers.tex").write_text(numbers_tex, encoding="utf-8")
    print("Generated paper/generated_r7_tables.tex and paper/generated_r7_numbers.tex")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--regen-only", action="store_true")
    parser.parse_args()
    generate()
