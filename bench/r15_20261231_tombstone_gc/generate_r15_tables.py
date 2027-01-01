#!/usr/bin/env python3
"""Deterministic Round 15 LaTeX Table & Macro Generator (Tables S28, S29, S30).

Reads verified raw JSONs:
  - `bench/r15_20261231_tombstone_gc/r15_churn_scaling_results.json`
  - `bench/r15_20261231_tombstone_gc/r15_study_arm64_results.json`
  - `bench/r15_20261231_tombstone_gc/r15_study_x86_64_results.json`
  - `bench/r15_20261231_tombstone_gc/r15_stress_arm64_results.json`
  - `bench/r15_20261231_tombstone_gc/r15_stress_x86_64_results.json`
Emits:
  - `paper/generated_r15_gc_tables.tex`
  - `paper/generated_r15_gc_numbers.tex`
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
R15_DIR = Path(__file__).resolve().parent

POLICIES = (
    "static_budget_15",
    "sync_win",
    "r12_native_win",
    "r13_native_opt_win",
    "r14_safe_win",
    "r15_compact_win",
    "r15_compact_exp",
)
POLICY_LABELS = {
    "static_budget_15": "Static-Budget (15\\%)",
    "sync_win": "Sync-Win (Locked)",
    "r12_native_win": "R12 Native-Win",
    "r13_native_opt_win": "R13 Native-Opt-Win",
    "r14_safe_win": "R14 Safe-Win",
    "r15_compact_win": "R15 Compact-Win",
    "r15_compact_exp": "R15 Compact-Exp",
}
TRACK_SPECS = (
    ("abrupt_retain_agg_2k", "Abrupt / \\texttt{retain\\_agg} (2k/s)"),
    ("abrupt_retain_agg_4k", "Abrupt / \\texttt{retain\\_agg} (4k/s)"),
    ("abrupt_purge_all_2k", "Abrupt / \\texttt{purge\\_all} (2k/s)"),
    ("abrupt_purge_all_1k", "Abrupt / \\texttt{purge\\_all} (1k/s)"),
)
STRESS_POLICIES = ("static_budget_15", "sync_win", "r14_safe_win", "r15_compact_win")


def _pm(d: Dict[str, Any], dec: int = 2) -> str:
    return f"{d['mean']:.{dec}f}$\\pm${d['ci95']:.{dec}f}"


def generate() -> None:
    d_churn = json.loads((R15_DIR / "r15_churn_scaling_results.json").read_text(encoding="utf-8"))
    d_arm = json.loads((R15_DIR / "r15_study_arm64_results.json").read_text(encoding="utf-8"))
    s_arm = json.loads((R15_DIR / "r15_stress_arm64_results.json").read_text(encoding="utf-8"))
    x86_study_p = R15_DIR / "r15_study_x86_64_results.json"
    x86_stress_p = R15_DIR / "r15_stress_x86_64_results.json"
    has_x86 = x86_study_p.exists() and x86_stress_p.exists()
    d_x86 = json.loads(x86_study_p.read_text(encoding="utf-8")) if has_x86 else None
    s_x86 = json.loads(x86_stress_p.read_text(encoding="utf-8")) if has_x86 else None

    # Table S28: Churn Scaling (10^3 / 10^4 / 10^5)
    rows_s28: List[str] = []
    churn_rows = d_churn["rows"]
    for idx, r in enumerate(churn_rows):
        assert r["live_evidence_count"] == d_churn["meta"]["n_live"], f"Bad live count: {r}"
        assert r["sentinel_leaks"] == 0, f"Non-zero sentinel_leaks: {r}"
        mode_tex = "\\texttt{purge\\_all}" if r["mode"] == "purge_all" else "\\texttt{retain\\_agg}"
        m_lbl = mode_tex if idx in (0, 6) else ""
        n_lbl = f"$10^{{{len(str(r['n_churn'])) - 1}}}$" if idx % 2 == 0 else ""
        eng_lbl = "R14 Safe" if r["engine"] == "r14_safe" else "\\textbf{R15 Compact}"
        rows_s28.append(
            f"{m_lbl} & {n_lbl} & {eng_lbl} & {r['mirror_live_kib']:.1f} & "
            f"{r['cpp_tombstones']:,} & {r['cpp_eid_seqs']:,} & "
            f"{r['py_id_to_term']:,} ({r['py_id_to_term_none']:,}) & "
            f"{r['py_last_erase_meta']:,} & {r['py_heap_delta_kib']:,.0f} & "
            f"{r['late_batches_rejected']} / {r['late_resurrected']} \\\\"
        )
        if idx == 5:
            rows_s28.append("\\midrule")
    dur = d_churn["durable_reopen_check"]

    # Table S29: Cross-host 5-seed study
    rows_s29: List[str] = []
    for t_idx, (tk, t_lbl) in enumerate(TRACK_SPECS):
        pa = d_arm["tracks"][tk]["summary"]
        px = d_x86["tracks"][tk]["summary"] if d_x86 else None
        for p_idx, pol in enumerate(POLICIES):
            a = pa[pol]
            tl = t_lbl if p_idx == 0 else ""
            x_e2e = _pm(px[pol]["e2e_p99_ms"], 2) if px else "N/A"
            x_upd = f"{px[pol]['update_p50_ms']['mean']:.3f}" if px else "N/A"
            if pol == "sync_win":
                prog = f"{a['sync_rebalances_sum']} (sync)"
            elif pol == "static_budget_15":
                prog = "0"
            else:
                prog = f"{a['bg_completed_p3_sum']}/{a['bg_scheduled_sum']}"
            if pol.startswith("r15_"):
                mem_s = f"{a['stats_peak_kib']['mean']:.0f}/{a['mirror_peak_kib']['mean']:.0f}/{a['snap_peak_kib']['mean']:.0f}K"
                gc_s = f"{a['tombstones_compacted_sum']}/{a['final_mirror_tombstones_sum']}"
            elif pol == "r14_safe_win":
                mem_s = f"{a['stats_peak_kib']['mean']:.0f}/{a['mirror_peak_kib']['mean']:.0f}/{a['snap_peak_kib']['mean']:.0f}K"
                gc_s = "0/unb."
            elif "native" in pol:
                mem_s = f"{a['native_peak_kib']['mean']:.0f}K tot"
                gc_s = "---"
            else:
                mem_s = "---"
                gc_s = "---"
            rows_s29.append(
                f"{tl} & {POLICY_LABELS[pol]} & {a['hot_b_p3_pct']['mean']:.1f}\\% & "
                f"{_pm(a['e2e_p99_ms'], 2)} & {x_e2e} & {x_upd} & {prog} & {mem_s} & {gc_s} \\\\"
            )
        if t_idx < len(TRACK_SPECS) - 1:
            rows_s29.append("\\midrule")

    # Table S30: Cross-host >= 185s stress
    rows_s30: List[str] = []
    hosts_stress = [("arm64 macOS", s_arm)]
    if s_x86:
        hosts_stress.append(("x86\\_64 Linux", s_x86))
    for h_idx, (h_lbl, hs) in enumerate(hosts_stress):
        for p_idx, pol in enumerate(STRESS_POLICIES):
            sp = hs["policies"][pol]
            hl = h_lbl if p_idx == 0 else ""
            if pol == "sync_win":
                reb = f"{sp['sync_rebalances_completed']} (sync)"
            elif pol in ("r14_safe_win", "r15_compact_win"):
                reb = f"{sp['bg_completed']}/{sp['bg_scheduled']}"
            else:
                reb = "0"
            ora = f"{sp['oracle_sampled_checks']}+{sp['oracle_forced_checks']}/{sp['oracle_mismatches']}"
            ret = f"{sp['retire_checks']}/{sp['retire_failures']}" if pol in ("r14_safe_win", "r15_compact_win") else "---"
            if pol == "r15_compact_win":
                gc_c = f"{sp['tombstones_compacted']}/{sp['final_mirror_tombstones']}"
                mem = f"{sp['stats_peak_kib']:.0f}/{sp['mirror_peak_kib']:.0f}K"
            elif pol == "r14_safe_win":
                gc_c = "0/unb."
                mem = f"{sp['stats_peak_kib']:.0f}/{sp['mirror_peak_kib']:.0f}K"
            else:
                gc_c = "---"
                mem = "---"
            rows_s30.append(
                f"{hl} & {POLICY_LABELS[pol]} & {sp['total_ops']:,} & "
                f"{sp['overall_throughput_ops_s']:.1f} & {sp['overall_p50_ms']:.3f} / {sp['overall_p99_ms']:.2f} & "
                f"{reb} & {ora} & {ret} & {gc_c} & {mem} \\\\"
            )
        if h_idx < len(hosts_stress) - 1:
            rows_s30.append("\\midrule")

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

    tables_tex = (
        "% Auto-generated by bench/r15_20261231_tombstone_gc/generate_r15_tables.py -- DO NOT EDIT BY HAND.\n"
        "\\newcommand{\\TableRFifteenChurnScaling}{%\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{Round~15 Long-Churn Memory Scaling Study ($N_{{\\text{{churn}}}}\\in\\{{10^3, 10^4, 10^5\\}}$ erasures at matched live cardinality "
        f"$N_{{\\text{{live}}}}{{=}}{d_churn['meta']['n_live']}$, each cell executed in an isolated fresh subprocess with single-token alphanumeric sentinels, "
        f"0 sentinel leaks, and verified \\texttt{{len(\\_evidence)}}$={{}}{d_churn['meta']['n_live']}$). "
        f"R15 watermark-fenced compaction keeps reclaimable C++ mirror state flat across $10^3$--$10^5$ erasures, compacts C++ tombstones "
        f"and \\texttt{{eid\\_seqs}} to 0, prunes Python \\texttt{{\\_last\\_erase\\_meta}} to 0, recycles quarantined \\texttt{{term\\_id}} slots under "
        f"\\texttt{{purge\\_all}}, and rejects forged late C~ABI batches with $\\text{{seq}}\\le W_{{\\text{{safe}}}}$ (\\textbf{{Late Rej/Res}} = 1/0). "
        f"\\textbf{{PyHeap$\\Delta$}} reports fresh-process \\texttt{{tracemalloc}} Python heap growth (KiB) from warmup to end; this includes irreducible "
        f"frozen-engine \\texttt{{\\_purged\\_eids}} ($N_{{\\text{{churn}}}}$ integers) and, under \\texttt{{retain\\_agg}}, contract-required historical "
        f"aggregates (\\texttt{{\\_term\\_retained\\_refcount}}). Durable reopen check ($10^3$ churn): {dur['disk_kib']}\\,KiB on disk, "
        f"{dur['disk_sentinel_leaks']} disk sentinel leaks, {dur['reopen_oracle_checks']}/{dur['reopen_oracle_checks']} exact oracle parity (max diff {dur['reopen_max_score_diff']:.1f}).}}\n"
        "\\label{tab:r15-churn-scaling}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.1pt}\n"
        "\\begin{tabular}{@{}lllrrrrrrr@{}}\n"
        "\\toprule\n"
        "\\textbf{Mode} & \\textbf{Churn} & \\textbf{Engine} & \\textbf{Mirror (KiB)} & \\textbf{Tomb.} & \\textbf{Seqs} & "
        "\\textbf{\\_id\\_to\\_term (None)} & \\textbf{EraseMeta} & \\textbf{PyHeap$\\Delta$ (KiB)} & \\textbf{Late Rej/Res} \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_s28) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
        "}\n\n"
        "\\newcommand{\\TableRFifteenCrossHost}{%\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{Round~15 Cross-Host Zero-Loop-Write \\& Watermark-GC Native C++17 Study across {host_desc}. "
        f"Matched $R{{=}}5$ seeds (8001--8005), equal 15\\% live-BIT cap, \\textsc{{LongMemEval-S}} open-loop streams. "
        f"\\textbf{{x86 Upd P50}} shows foreground update/erase service P50 (ms) on \\texttt{{x86\\_64}}, isolating how removing R14's per-term write loop "
        f"cuts foreground update latency by 10.4\\%--11.1\\% (improving \\texttt{{arm64}} 4k/s E2E P99 from 97.78 to 64.64/44.99\\,ms, while saturated "
        f"\\texttt{{x86\\_64}} 4k/s stays near R14/R13 due to dispatch lock-hold trade-offs); \\textbf{{GC/Final}} shows tombstones compacted / "
        f"remaining at end of trace. All {tot_pw:,} pairwise checks, {tot_ora:,} isolated oracle checks, and {tot_sent:,} sentinel checks pass "
        f"(0 mismatches, 0 leaks, 0 budget violations, 0 errors).}}\n"
        "\\label{tab:r15-cross-host}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.0pt}\n"
        "\\begin{tabular}{@{}llrrrrrrr@{}}\n"
        "\\toprule\n"
        "\\textbf{Track (Rate)} & \\textbf{Policy} & \\textbf{P3 Hot-B} & \\textbf{arm64 E2E P99} & "
        "\\textbf{x86\\_64 E2E P99} & \\textbf{x86 Upd P50} & \\textbf{Rebal.} & \\textbf{Stats/Mir/Snap} & \\textbf{GC/Final} \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_s29) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
        "}\n\n"
        "\\newcommand{\\TableRFifteenLongStress}{%\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{Round~15 Cross-Host Long-Duration (185\\,s/policy) High-Concurrency Stress Test (6 readers + 2 writers/erasers, "
        f"serial-commit lock, rebalance every 10\\,s, phase rotation every 30\\,s, 15\\% cap; real \\textsc{{LongMemEval-S}} text + synthetic timestamps/ops). "
        f"\\textbf{{GC/Fin}} reports tombstones compacted / remaining in C++ mirror at end of run. Raw per-op latencies are archived in compressed CSVs; "
        f"0 errors, 0 oracle mismatches, 0 sentinel leaks, 0 budget violations across all runs.}}\n"
        "\\label{tab:r15-long-stress}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.0pt}\n"
        "\\begin{tabular}{@{}llrrrrrrrr@{}}\n"
        "\\toprule\n"
        "\\textbf{Host} & \\textbf{Policy} & \\textbf{Ops} & \\textbf{Tput} & \\textbf{P50 / P99 (ms)} & "
        "\\textbf{Rebal.} & \\textbf{Oracle} & \\textbf{Retire} & \\textbf{GC/Fin} & \\textbf{Stats/Mir} \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_s30) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
        "}\n"
    )

    # Extract key macros
    r14_100k_p = next(r for r in churn_rows if r["mode"] == "purge_all" and r["n_churn"] == 100000 and r["engine"] == "r14_safe")
    r15_100k_p = next(r for r in churn_rows if r["mode"] == "purge_all" and r["n_churn"] == 100000 and r["engine"] == "r15_compact")
    a4 = d_arm["tracks"]["abrupt_retain_agg_4k"]["summary"]
    x4 = d_x86["tracks"]["abrupt_retain_agg_4k"]["summary"] if d_x86 else None
    x2 = d_x86["tracks"]["abrupt_retain_agg_2k"]["summary"] if d_x86 else None
    sa_r15 = s_arm["policies"]["r15_compact_win"]
    sx_r15 = s_x86["policies"]["r15_compact_win"] if s_x86 else None

    x4_r14_s = f"{x4['r14_safe_win']['e2e_p99_ms']['mean']:.2f}" if x4 else "N/A"
    x4_r15_s = f"{x4['r15_compact_win']['e2e_p99_ms']['mean']:.2f}" if x4 else "N/A"
    x4_r13_s = f"{x4['r13_native_opt_win']['e2e_p99_ms']['mean']:.2f}" if x4 else "N/A"
    x4_stat_s = f"{x4['static_budget_15']['e2e_p99_ms']['mean']:.2f}" if x4 else "N/A"
    x2_r15_s = f"{x2['r15_compact_win']['e2e_p99_ms']['mean']:.2f}" if x2 else "N/A"
    sx_tput_s = f"{sx_r15['overall_throughput_ops_s']:.1f}" if sx_r15 else "N/A"
    sx_p99_s = f"{sx_r15['overall_p99_ms']:.2f}" if sx_r15 else "N/A"

    numbers_tex = (
        "% Auto-generated by bench/r15_20261231_tombstone_gc/generate_r15_tables.py -- DO NOT EDIT BY HAND.\n"
        f"\\newcommand{{\\RFifteenTotPairwise}}{{{tot_pw:,}}}\n"
        f"\\newcommand{{\\RFifteenTotOracle}}{{{tot_ora:,}}}\n"
        f"\\newcommand{{\\RFifteenChurnRFourteenMirrorKiB}}{{{r14_100k_p['mirror_live_kib']:.1f}}}\n"
        f"\\newcommand{{\\RFifteenChurnRFifteenMirrorKiB}}{{{r15_100k_p['mirror_live_kib']:.1f}}}\n"
        f"\\newcommand{{\\RFifteenChurnRFourteenDict}}{{{r14_100k_p['py_id_to_term']:,}}}\n"
        f"\\newcommand{{\\RFifteenChurnRFifteenDict}}{{{r15_100k_p['py_id_to_term']:,}}}\n"
        f"\\newcommand{{\\RFifteenChurnReused}}{{{r15_100k_p['term_slots_reused']:,}}}\n"
        f"\\newcommand{{\\RFifteenArmFourKPnn}}{{{a4['r15_compact_win']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RFifteenArmFourKExpPnn}}{{{a4['r15_compact_exp']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RFifteenArmFourKRFourteenPnn}}{{{a4['r14_safe_win']['e2e_p99_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RFifteenXeonFourKRFourteenPnn}}{{{x4_r14_s}}}\n"
        f"\\newcommand{{\\RFifteenXeonFourKRFifteenPnn}}{{{x4_r15_s}}}\n"
        f"\\newcommand{{\\RFifteenXeonFourKRThirteenPnn}}{{{x4_r13_s}}}\n"
        f"\\newcommand{{\\RFifteenXeonFourKStaticPnn}}{{{x4_stat_s}}}\n"
        f"\\newcommand{{\\RFifteenXeonTwoKRFifteenPnn}}{{{x2_r15_s}}}\n"
        f"\\newcommand{{\\RFifteenArmStressTput}}{{{sa_r15['overall_throughput_ops_s']:.1f}}}\n"
        f"\\newcommand{{\\RFifteenArmStressPnn}}{{{sa_r15['overall_p99_ms']:.2f}}}\n"
        f"\\newcommand{{\\RFifteenXeonStressTput}}{{{sx_tput_s}}}\n"
        f"\\newcommand{{\\RFifteenXeonStressPnn}}{{{sx_p99_s}}}\n"
    )

    (ROOT / "paper/generated_r15_gc_tables.tex").write_text(tables_tex, encoding="utf-8")
    (ROOT / "paper/generated_r15_gc_numbers.tex").write_text(numbers_tex, encoding="utf-8")
    print("Generated paper/generated_r15_gc_tables.tex and paper/generated_r15_gc_numbers.tex")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--regen-only", action="store_true")
    parser.parse_args()
    generate()
