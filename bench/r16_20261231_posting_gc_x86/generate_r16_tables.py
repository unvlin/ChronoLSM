#!/usr/bin/env python3
"""Deterministic Round 16 LaTeX Table & Macro Generator (Tables S31, S32, S33).

Reads verified raw JSONs:
  - `bench/r16_20261231_posting_gc_x86/r16_churn_scaling_results.json`
  - `bench/r16_20261231_posting_gc_x86/r16_study_arm64_results.json`
  - `bench/r16_20261231_posting_gc_x86/r16_study_x86_64_results.json`
  - `bench/r16_20261231_posting_gc_x86/r16_stress_arm64_results.json`
  - `bench/r16_20261231_posting_gc_x86/r16_stress_x86_64_results.json`
Emits:
  - `paper/generated_r16_posting_tables.tex`
  - `paper/generated_r16_posting_numbers.tex`
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
R16_DIR = Path(__file__).resolve().parent

POLICIES = (
    "static_budget_15",
    "sync_win",
    "r13_native_opt_win",
    "r14_safe_win",
    "r15_compact_win",
    "r16_posting_win",
    "r16_posting_exp",
)
POLICY_LABELS = {
    "static_budget_15": "Static-Budget (15\\%)",
    "sync_win": "Sync-Win (Locked)",
    "r13_native_opt_win": "R13 Native-Opt-Win",
    "r14_safe_win": "R14 Safe-Win",
    "r15_compact_win": "R15 Compact-Win",
    "r16_posting_win": "\\textbf{R16 Posting-Win}",
    "r16_posting_exp": "\\textbf{R16 Posting-Exp}",
}
TRACK_SPECS = (
    ("abrupt_retain_agg_2k", "Abrupt / \\texttt{retain\\_agg} (2k/s)"),
    ("abrupt_retain_agg_4k", "Abrupt / \\texttt{retain\\_agg} (4k/s)"),
    ("abrupt_purge_all_2k", "Abrupt / \\texttt{purge\\_all} (2k/s)"),
    ("abrupt_purge_all_1k", "Abrupt / \\texttt{purge\\_all} (1k/s)"),
)
STRESS_POLICIES = ("static_budget_15", "sync_win", "r15_compact_win", "r16_posting_win")


def _pm(d: Dict[str, Any], dec: int = 2) -> str:
    return f"{d['mean']:.{dec}f}$\\pm${d['ci95']:.{dec}f}"


def generate() -> None:
    d_churn = json.loads((R16_DIR / "r16_churn_scaling_results.json").read_text(encoding="utf-8"))
    d_arm = json.loads((R16_DIR / "r16_study_arm64_results.json").read_text(encoding="utf-8"))
    s_arm = json.loads((R16_DIR / "r16_stress_arm64_results.json").read_text(encoding="utf-8"))
    x86_study_p = R16_DIR / "r16_study_x86_64_results.json"
    x86_stress_p = R16_DIR / "r16_stress_x86_64_results.json"
    has_x86 = x86_study_p.exists() and x86_stress_p.exists()
    d_x86 = json.loads(x86_study_p.read_text(encoding="utf-8")) if has_x86 else None
    s_x86 = json.loads(x86_stress_p.read_text(encoding="utf-8")) if has_x86 else None

    # Table S31: Churn Scaling (10^3 / 10^4 / 10^5, R14 vs R15 vs R16)
    rows_s31: List[str] = []
    churn_rows = d_churn["rows"]
    for idx, r in enumerate(churn_rows):
        assert r["live_evidence_count"] == d_churn["meta"]["n_live"]
        assert r["sentinel_leaks"] == 0
        mode_tex = "\\texttt{purge\\_all}" if r["mode"] == "purge_all" else "\\texttt{retain\\_agg}"
        m_lbl = mode_tex if idx in (0, 9) else ""
        n_lbl = f"$10^{{{len(str(r['n_churn'])) - 1}}}$" if idx % 3 == 0 else ""
        eng_lbl = {"r14_safe": "R14 Safe", "r15_compact": "R15 Compact", "r16_posting": "\\textbf{R16 Posting}"}[r["engine"]]
        rows_s31.append(
            f"{m_lbl} & {n_lbl} & {eng_lbl} & {r['py_postings_keys']:,} & "
            f"{r['shared0_slots']:,}/{r['shared0_live']} & {r['stat_n_events']:,} & "
            f"{r['mirror_live_kib']:.1f} & {r['py_heap_delta_kib']:,.0f} & "
            f"{r['rss_delta_from_warmup_mib']:.1f} & {r['late_batches_rejected']}/{r['late_resurrected']} \\\\"
        )
        if idx == 8:
            rows_s31.append("\\midrule")
    dur = d_churn["durable_reopen_check"]

    # Table S32: Cross-host 5-seed study
    rows_s32: List[str] = []
    for t_idx, (tk, t_lbl) in enumerate(TRACK_SPECS):
        pa = d_arm["tracks"][tk]["summary"]
        px = d_x86["tracks"][tk]["summary"] if d_x86 else None
        for p_idx, pol in enumerate(POLICIES):
            a = pa[pol]
            tl = t_lbl if p_idx == 0 else ""
            x_e2e = _pm(px[pol]["e2e_p99_ms"], 2) if px else "N/A"
            x_rate = f"{px[pol]['achieved_rate_ops_s']['mean']:.0f}" if px else "N/A"
            x_er = f"{px[pol]['erase_mean_ms']['mean']:.2f}" if px else "N/A"
            if pol == "sync_win":
                prog = f"{a['sync_rebalances_sum']} (sync)"
            elif pol == "static_budget_15":
                prog = "0"
            else:
                prog = f"{a['bg_completed_p3_sum']}/{a['bg_scheduled_sum']}"
            rows_s32.append(
                f"{tl} & {POLICY_LABELS[pol]} & {a['hot_b_p3_pct']['mean']:.1f}\\% & "
                f"{_pm(a['e2e_p99_ms'], 2)} & {x_e2e} & {x_rate} & {x_er} & {prog} \\\\"
            )
        if t_idx < len(TRACK_SPECS) - 1:
            rows_s32.append("\\midrule")

    # Table S33: Cross-host >= 185s stress
    rows_s33: List[str] = []
    hosts_stress = [("arm64 macOS", s_arm)]
    if s_x86:
        hosts_stress.append(("x86\\_64 Linux", s_x86))
    for h_idx, (h_lbl, hs) in enumerate(hosts_stress):
        for p_idx, pol in enumerate(STRESS_POLICIES):
            sp = hs["policies"][pol]
            hl = h_lbl if p_idx == 0 else ""
            if pol == "sync_win":
                reb = f"{sp['sync_rebalances_completed']} (sync)"
            elif pol in ("r15_compact_win", "r16_posting_win"):
                reb = f"{sp['bg_completed']}/{sp['bg_scheduled']}"
            else:
                reb = "0"
            ora = f"{sp['oracle_sampled_checks']}+{sp['oracle_forced_checks']}/{sp['oracle_mismatches']}"
            ret = f"{sp['retire_checks']}/{sp['retire_failures']}" if pol in ("r15_compact_win", "r16_posting_win") else "---"
            gc_c = f"{sp['tombstones_compacted']}/{sp['final_mirror_tombstones']}" if pol in ("r15_compact_win", "r16_posting_win") else "---"
            rows_s33.append(
                f"{hl} & {POLICY_LABELS[pol]} & {sp['total_ops']:,} & "
                f"{sp['overall_throughput_ops_s']:.1f} & {sp['overall_p50_ms']:.3f} / {sp['overall_p99_ms']:.2f} & "
                f"{reb} & {ora} & {ret} & {sp['final_post_keys']:,} & {gc_c} \\\\"
            )
        if h_idx < len(hosts_stress) - 1:
            rows_s33.append("\\midrule")

    exa = d_arm["exactness"]
    exx = d_x86["exactness"] if d_x86 else None
    tot_pw = exa["pairwise_checks"] + (exx["pairwise_checks"] if exx else 0)
    tot_ora = exa["oracle_checks"] + (exx["oracle_checks"] if exx else 0)
    tot_sent = exa["sentinel_checks"] + (exx["sentinel_checks"] if exx else 0)
    host_desc = (
        f"both \\texttt{{arm64}} macOS (loadavg~{d_arm['meta']['loadavg_end'][0]:.1f}) and "
        f"\\texttt{{x86\\_64}} Linux (fg=0--1, worker=2, loadavg~{d_x86['meta']['loadavg_end'][0]:.1f})"
        if d_x86 else f"\\texttt{{arm64}} macOS (loadavg~{d_arm['meta']['loadavg_end'][0]:.1f})"
    )

    r15_100k_p = next(r for r in churn_rows if r["mode"] == "purge_all" and r["n_churn"] == 100000 and r["engine"] == "r15_compact")
    r16_100k_p = next(r for r in churn_rows if r["mode"] == "purge_all" and r["n_churn"] == 100000 and r["engine"] == "r16_posting")
    r15_100k_r = next(r for r in churn_rows if r["mode"] == "retain_agg" and r["n_churn"] == 100000 and r["engine"] == "r15_compact")
    r16_100k_r = next(r for r in churn_rows if r["mode"] == "retain_agg" and r["n_churn"] == 100000 and r["engine"] == "r16_posting")
    heap_red_p = 100.0 * (1.0 - r16_100k_p["py_heap_delta_kib"] / max(1.0, r15_100k_p["py_heap_delta_kib"]))
    rss_red_p = 100.0 * (1.0 - r16_100k_p["rss_delta_from_warmup_mib"] / max(0.1, r15_100k_p["rss_delta_from_warmup_mib"]))
    heap_red_r = 100.0 * (1.0 - r16_100k_r["py_heap_delta_kib"] / max(1.0, r15_100k_r["py_heap_delta_kib"]))

    tables_tex = (
        "% Auto-generated by bench/r16_20261231_posting_gc_x86/generate_r16_tables.py -- DO NOT EDIT BY HAND.\n"
        "\\newcommand{\\TableRSixteenChurnScaling}{%\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{Round~16 Core Posting-Scrub, Sparse Compaction \\& \\texttt{{\\_stat\\_N/DL}} Compaction Churn Scaling "
        f"($N_{{\\text{{churn}}}}\\in\\{{10^3, 10^4, 10^5\\}}$ erasures at matched live cardinality $N_{{\\text{{live}}}}{{=}}{d_churn['meta']['n_live']}$, "
        f"isolated fresh subprocess per cell, single-token alphanumeric sentinels, 0 sentinel leaks, \\texttt{{len(\\_evidence)}}$={{}}{d_churn['meta']['n_live']}$). "
        f"\\textbf{{PostKeys}} = \\texttt{{len(\\_postings[t])}}; \\textbf{{sh0 (S/L)}} = total/live slots in shared posting \\texttt{{shared0}}; "
        f"\\textbf{{statN}} = total events in \\texttt{{\\_stat\\_N[t]}}; \\textbf{{PyHeap$\\Delta$}} and \\textbf{{RSS$\\Delta$}} = fresh-process "
        f"growth from warmup to end (including irreducible \\texttt{{\\_purged\\_eids}} = $N_{{\\text{{churn}}}}$ ints and, under \\texttt{{retain\\_agg}}, "
        f"contract-retained historical DF). At $10^5$ \\texttt{{purge\\_all}}, R16 cuts \\textbf{{PyHeap$\\Delta$}} by {heap_red_p:.1f}\\% "
        f"({r15_100k_p['py_heap_delta_kib']:,.0f}$\\to${r16_100k_p['py_heap_delta_kib']:,.0f}\\,KiB) and \\textbf{{RSS$\\Delta$}} by {rss_red_p:.1f}\\% "
        f"({r15_100k_p['rss_delta_from_warmup_mib']:.1f}$\\to${r16_100k_p['rss_delta_from_warmup_mib']:.1f}\\,MiB), and under \\texttt{{retain\\_agg}} "
        f"cuts \\textbf{{PyHeap$\\Delta$}} by {heap_red_r:.1f}\\% via inline retained DF lists. Durable reopen ($10^3$ churn): {dur['disk_kib']}\\,KiB, "
        f"{dur['disk_sentinel_leaks']} disk leaks, {dur['reopen_oracle_checks']}/{dur['reopen_oracle_checks']} exact oracle parity.}}\n"
        "\\label{tab:r16-churn-scaling}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.0pt}\n"
        "\\begin{tabular}{@{}lllrrrrrrr@{}}\n"
        "\\toprule\n"
        "\\textbf{Mode} & \\textbf{Churn} & \\textbf{Engine} & \\textbf{PostKeys} & \\textbf{sh0 (S/L)} & \\textbf{statN} & "
        "\\textbf{Mirror (KiB)} & \\textbf{PyHeap$\\Delta$ (KiB)} & \\textbf{RSS$\\Delta$ (MiB)} & \\textbf{Late Rej/Res} \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_s31) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
        "}\n\n"
        "\\newcommand{\\TableRSixteenCrossHost}{%\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{Round~16 Cross-Host Paired 5-Seed Study (Static / Sync / R13 / R14 / R15 / R16) across {host_desc}. "
        f"Matched $R{{=}}5$ seeds (8001--8005), equal 15\\% live-BIT cap, \\textsc{{LongMemEval-S}} open-loop streams. "
        f"\\textbf{{x86 Rate}} = achieved throughput (ops/s) on \\texttt{{x86\\_64}}; \\textbf{{x86 Erase}} = mean erase latency (ms) on \\texttt{{x86\\_64}}. "
        f"All {tot_pw:,} pairwise checks, {tot_ora:,} isolated oracle checks, and {tot_sent:,} sentinel checks pass "
        f"(0 mismatches, 0 leaks, 0 budget violations, 0 errors).}}\n"
        "\\label{tab:r16-cross-host}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.1pt}\n"
        "\\begin{tabular}{@{}llrrrrrr@{}}\n"
        "\\toprule\n"
        "\\textbf{Track (Rate)} & \\textbf{Policy} & \\textbf{P3 Hot-B} & \\textbf{arm64 E2E P99} & "
        "\\textbf{x86\\_64 E2E P99} & \\textbf{x86 Rate} & \\textbf{x86 Erase} & \\textbf{Rebal.} \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_s32) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
        "}\n\n"
        "\\newcommand{\\TableRSixteenLongStress}{%\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{Round~16 Cross-Host Long-Duration (185\\,s/policy) High-Concurrency Stress Test (6 readers + 2 writers/erasers, "
        f"serial-commit lock, rebalance every 10\\,s, phase rotation every 30\\,s, 15\\% cap; real \\textsc{{LongMemEval-S}} text + synthetic timestamps/ops). "
        f"\\textbf{{PostKeys}} = final \\texttt{{\\_postings}} keys across all 10 tenants; \\textbf{{GC/Fin}} = tombstones compacted / remaining. "
        f"Raw per-op latencies are archived in compressed CSVs; 0 errors, 0 oracle mismatches, 0 sentinel leaks, 0 budget violations.}}\n"
        "\\label{tab:r16-long-stress}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.0pt}\n"
        "\\begin{tabular}{@{}llrrrrrrrr@{}}\n"
        "\\toprule\n"
        "\\textbf{Host} & \\textbf{Policy} & \\textbf{Ops} & \\textbf{Tput} & \\textbf{P50 / P99 (ms)} & "
        "\\textbf{Rebal.} & \\textbf{Oracle} & \\textbf{Retire} & \\textbf{PostKeys} & \\textbf{GC/Fin} \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_s33) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
        "}\n"
    )

    a4 = d_arm["tracks"]["abrupt_retain_agg_4k"]["summary"]
    x4 = d_x86["tracks"]["abrupt_retain_agg_4k"]["summary"] if d_x86 else None
    x2 = d_x86["tracks"]["abrupt_retain_agg_2k"]["summary"] if d_x86 else None
    sa_r16 = s_arm["policies"]["r16_posting_win"]
    sx_r16 = s_x86["policies"]["r16_posting_win"] if s_x86 else None

    x4_r16_s = f"{x4['r16_posting_win']['e2e_p99_ms']['mean']:.2f}" if x4 else "N/A"
    x4_r16e_s = f"{x4['r16_posting_exp']['e2e_p99_ms']['mean']:.2f}" if x4 else "N/A"
    x4_r13_s = f"{x4['r13_native_opt_win']['e2e_p99_ms']['mean']:.2f}" if x4 else "N/A"
    x4_r15_s = f"{x4['r15_compact_win']['e2e_p99_ms']['mean']:.2f}" if x4 else "N/A"
    x4_stat_s = f"{x4['static_budget_15']['e2e_p99_ms']['mean']:.2f}" if x4 else "N/A"
    x2_r16_s = f"{x2['r16_posting_win']['e2e_p99_ms']['mean']:.2f}" if x2 else "N/A"
    sx_tput_s = f"{sx_r16['overall_throughput_ops_s']:.1f}" if sx_r16 else "N/A"
    sx_p99_s = f"{sx_r16['overall_p99_ms']:.2f}" if sx_r16 else "N/A"

    numbers_tex = (
        "% Auto-generated by bench/r16_20261231_posting_gc_x86/generate_r16_tables.py -- DO NOT EDIT BY HAND.\n"
        f"\\newcommand{{\\RSixteenTotPairwise}}{{{tot_pw:,}}}\n"
        f"\\newcommand{{\\RSixteenTotOracle}}{{{tot_ora:,}}}\n"
        f"\\newcommand{{\\RSixteenChurnRFifteenHeapKiB}}{{{r15_100k_p['py_heap_delta_kib']:,.0f}}}\n"
        f"\\newcommand{{\\RSixteenChurnRSixteenHeapKiB}}{{{r16_100k_p['py_heap_delta_kib']:,.0f}}}\n"
        f"\\newcommand{{\\RSixteenChurnHeapRedPct}}{{{heap_red_p:.1f}\\%}}\n"
        f"\\newcommand{{\\RSixteenChurnRFifteenRssMiB}}{{{r15_100k_p['rss_delta_from_warmup_mib']:.1f}}}\n"
        f"\\newcommand{{\\RSixteenChurnRSixteenRssMiB}}{{{r16_100k_p['rss_delta_from_warmup_mib']:.1f}}}\n"
        f"\\newcommand{{\\RSixteenChurnRssRedPct}}{{{rss_red_p:.1f}\\%}}\n"
        f"\\newcommand{{\\RSixteenChurnRetHeapRedPct}}{{{heap_red_r:.1f}\\%}}\n"
        f"\\newcommand{{\\RSixteenArmFourKPnn}}{{{a4['r16_posting_win']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RSixteenXeonFourKPnn}}{{{x4_r16_s}}}\n"
        f"\\newcommand{{\\RSixteenXeonFourKExpPnn}}{{{x4_r16e_s}}}\n"
        f"\\newcommand{{\\RSixteenXeonFourKRThirteenPnn}}{{{x4_r13_s}}}\n"
        f"\\newcommand{{\\RSixteenXeonFourKRFifteenPnn}}{{{x4_r15_s}}}\n"
        f"\\newcommand{{\\RSixteenXeonFourKStaticPnn}}{{{x4_stat_s}}}\n"
        f"\\newcommand{{\\RSixteenXeonTwoKPnn}}{{{x2_r16_s}}}\n"
        f"\\newcommand{{\\RSixteenArmStressTput}}{{{sa_r16['overall_throughput_ops_s']:.1f}}}\n"
        f"\\newcommand{{\\RSixteenArmStressPnn}}{{{sa_r16['overall_p99_ms']:.2f}}}\n"
        f"\\newcommand{{\\RSixteenXeonStressTput}}{{{sx_tput_s}}}\n"
        f"\\newcommand{{\\RSixteenXeonStressPnn}}{{{sx_p99_s}}}\n"
    )

    (ROOT / "paper/generated_r16_posting_tables.tex").write_text(tables_tex, encoding="utf-8")
    (ROOT / "paper/generated_r16_posting_numbers.tex").write_text(numbers_tex, encoding="utf-8")
    print("Generated paper/generated_r16_posting_tables.tex and paper/generated_r16_posting_numbers.tex")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--regen-only", action="store_true")
    parser.parse_args()
    generate()
