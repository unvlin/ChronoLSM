"""Unified Paper Artifact Verifier for ChronoLSM v2.

Verifies:
  1. SHA256 of chrono_lsm/snapshot_engine.py matches the recorded snapshot_engine_sha256
     in bench/v2_paper_results.json, bench/crossover_policy_results.json,
     bench/r8_high_score_results.json, and bench/r11_physical_results.json.
  2. Byte-exact reproducibility of all generated LaTeX artifacts when re-running each
     benchmark script with --regen-only.

Exits non-zero if any hash mismatch, missing field, or stale .tex file is detected.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
ENGINE_PATH = ROOT / "chrono_lsm" / "snapshot_engine.py"


def compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_recorded_sha256(data: dict) -> Tuple[Optional[str], List[str]]:
    """Extract snapshot_engine_sha256 from metadata and/or environment; report inconsistencies."""
    errors: List[str] = []
    meta_sha = None
    env_sha = None
    if isinstance(data.get("metadata"), dict):
        meta_sha = data["metadata"].get("snapshot_engine_sha256")
    if isinstance(data.get("environment"), dict):
        env_sha = data["environment"].get("snapshot_engine_sha256")

    if meta_sha and env_sha and meta_sha != env_sha:
        errors.append(f"metadata.snapshot_engine_sha256 ({meta_sha}) != environment.snapshot_engine_sha256 ({env_sha})")
    recorded = meta_sha or env_sha
    if not recorded:
        errors.append("missing snapshot_engine_sha256 in both metadata and environment")
    return recorded, errors


def check_regen_byte_exact(
    script_path: Path,
    tex_paths: List[Path],
    label: str,
) -> List[str]:
    """Snapshot current .tex bytes, run script with --regen-only, and verify byte-exact equality."""
    errors: List[str] = []
    before: Dict[Path, bytes] = {}
    for p in tex_paths:
        if not p.exists():
            errors.append(f"[{label}] missing generated file: {p}")
            return errors
        before[p] = p.read_bytes()

    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    proc = subprocess.run(
        [sys.executable, "-B", str(script_path), "--regen-only"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        errors.append(
            f"[{label}] --regen-only failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
        return errors

    for p in tex_paths:
        if not p.exists():
            errors.append(f"[{label}] file disappeared after --regen-only: {p}")
            continue
        after_bytes = p.read_bytes()
        if after_bytes != before[p]:
            errors.append(
                f"[{label}] stale/non-reproducible .tex detected: {p.relative_to(ROOT)} "
                f"(before={len(before[p])}B, after={len(after_bytes)}B)"
            )
            # Restore original bytes so verification does not silently mutate stale artifacts
            p.write_bytes(before[p])
    return errors


def _mutate_agreements(obj: Any, target_val: float = 0.1) -> int:
    """Recursively mutate all exact_agreement / stats_agreement / exact_stat_agreement numeric fields."""
    mutated = 0
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("exact_agreement", "stats_agreement", "exact_stat_agreement") and isinstance(v, (int, float)):
                obj[k] = target_val
                mutated += 1
            else:
                mutated += _mutate_agreements(v, target_val)
    elif isinstance(obj, list):
        for item in obj:
            mutated += _mutate_agreements(item, target_val)
    return mutated


def check_r8_table_mutation(r8_json_path: Path) -> List[str]:
    """Verify R8 table/number generators dynamically reflect exact_agreement & stats_agreement (no hardcoded 100.0%)."""
    errors: List[str] = []
    if not r8_json_path.exists():
        return [f"[r8_mutation] missing JSON: {r8_json_path.relative_to(ROOT)}"]

    from bench.run_r8_high_score_study import generate_r8_numbers, generate_r8_tables

    orig_data = json.loads(r8_json_path.read_text(encoding="utf-8"))
    mutated_data = copy.deepcopy(orig_data)
    n_mut = _mutate_agreements(mutated_data, 0.1)
    if n_mut == 0:
        errors.append("[r8_mutation] no exact_agreement or stats_agreement fields found to mutate")
        return errors

    with tempfile.TemporaryDirectory(prefix="chronolsm_r8_mut_") as td:
        td_path = Path(td)
        orig_tbl = td_path / "orig_tables.tex"
        mut_tbl = td_path / "mut_tables.tex"
        orig_num = td_path / "orig_numbers.tex"
        mut_num = td_path / "mut_numbers.tex"

        generate_r8_tables(orig_data, orig_tbl)
        generate_r8_tables(mutated_data, mut_tbl)
        generate_r8_numbers(orig_data, orig_num)
        generate_r8_numbers(mutated_data, mut_num)

        orig_tbl_s = orig_tbl.read_text(encoding="utf-8")
        mut_tbl_s = mut_tbl.read_text(encoding="utf-8")
        orig_num_s = orig_num.read_text(encoding="utf-8")
        mut_num_s = mut_num.read_text(encoding="utf-8")

        if mut_tbl_s == orig_tbl_s:
            errors.append("[r8_mutation] generate_r8_tables output did NOT change when agreements were mutated to 0.1")
        if mut_num_s == orig_num_s:
            errors.append("[r8_mutation] generate_r8_numbers output did NOT change when agreements were mutated to 0.1")
        if "100.0\\%" in mut_tbl_s:
            errors.append("[r8_mutation] hardcoded '100.0\\%' survived in mutated generated_r8_tables.tex")
        if "100.0\\%" in mut_num_s:
            errors.append("[r8_mutation] hardcoded '100.0\\%' survived in mutated generated_r8_numbers.tex")

    return errors


def _mutate_max_score_diff(obj: Any, target_val: float = 0.1) -> int:
    """Recursively mutate all max_score_diff numeric fields."""
    mutated = 0
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "max_score_diff" and isinstance(v, (int, float)):
                obj[k] = target_val
                mutated += 1
            else:
                mutated += _mutate_max_score_diff(v, target_val)
    elif isinstance(obj, list):
        for item in obj:
            mutated += _mutate_max_score_diff(item, target_val)
    return mutated


def _check_generator_mutation(
    label: str,
    orig_data: dict,
    mutated_data: dict,
    gen_tables: Any,
    gen_numbers: Any,
    forbidden_substring: Optional[str] = None,
) -> List[str]:
    """Assert that running gen_tables & gen_numbers on mutated_data either raises ValueError or changes .tex bytes."""
    errors: List[str] = []
    with tempfile.TemporaryDirectory(prefix=f"chronolsm_{label}_mut_") as td:
        td_path = Path(td)
        orig_tbl = td_path / "orig_tables.tex"
        mut_tbl = td_path / "mut_tables.tex"
        orig_num = td_path / "orig_numbers.tex"
        mut_num = td_path / "mut_numbers.tex"

        gen_tables(orig_data, orig_tbl)
        gen_numbers(orig_data, orig_num)
        orig_tbl_s = orig_tbl.read_text(encoding="utf-8")
        orig_num_s = orig_num.read_text(encoding="utf-8")

        try:
            gen_tables(mutated_data, mut_tbl)
            mut_tbl_s = mut_tbl.read_text(encoding="utf-8")
            if mut_tbl_s == orig_tbl_s:
                errors.append(f"[{label}] tables generator did NOT change or raise ValueError on mutation")
            if forbidden_substring and forbidden_substring in mut_tbl_s:
                errors.append(f"[{label}] hardcoded {forbidden_substring!r} survived in mutated tables")
        except ValueError:
            pass  # Expected: dynamic validation rejected mutated metric

        try:
            gen_numbers(mutated_data, mut_num)
            mut_num_s = mut_num.read_text(encoding="utf-8")
            if mut_num_s == orig_num_s:
                errors.append(f"[{label}] numbers generator did NOT change or raise ValueError on mutation")
            if forbidden_substring and forbidden_substring in mut_num_s:
                errors.append(f"[{label}] hardcoded {forbidden_substring!r} survived in mutated numbers")
        except ValueError:
            pass  # Expected: dynamic validation rejected mutated metric
    return errors


def check_r11_table_mutation(r11_json_path: Path) -> List[str]:
    """Verify R11 generators dynamically react to exact_agreement=0.1 AND max_score_diff=0.1."""
    errors: List[str] = []
    if not r11_json_path.exists():
        return [f"[r11_mutation] missing JSON: {r11_json_path.relative_to(ROOT)}"]

    from bench.run_r11_physical_study import generate_r11_numbers, generate_r11_tables

    orig_data = json.loads(r11_json_path.read_text(encoding="utf-8"))

    mut_agree = copy.deepcopy(orig_data)
    if _mutate_agreements(mut_agree, 0.1) == 0:
        errors.append("[r11_mutation] no exact_agreement fields found to mutate")
    else:
        errors.extend(
            _check_generator_mutation(
                "r11_agree_mut", orig_data, mut_agree, generate_r11_tables, generate_r11_numbers, "100.0\\%"
            )
        )

    mut_diff = copy.deepcopy(orig_data)
    if _mutate_max_score_diff(mut_diff, 0.1) == 0:
        errors.append("[r11_mutation] no max_score_diff fields found to mutate")
    else:
        errors.extend(
            _check_generator_mutation(
                "r11_diff_mut", orig_data, mut_diff, generate_r11_tables, generate_r11_numbers, "< 10^{-12}"
            )
        )

    return errors


def check_r12_table_mutation(r12_json_path: Path) -> List[str]:
    """Verify R12 generators dynamically react to exact_agreement=0.1 AND max_score_diff=0.1."""
    errors: List[str] = []
    if not r12_json_path.exists():
        return [f"[r12_mutation] missing JSON: {r12_json_path.relative_to(ROOT)}"]

    from bench.run_r12_matched_kernel import generate_r12_numbers, generate_r12_tables

    orig_data = json.loads(r12_json_path.read_text(encoding="utf-8"))

    mut_agree = copy.deepcopy(orig_data)
    if _mutate_agreements(mut_agree, 0.1) == 0:
        errors.append("[r12_mutation] no exact_agreement fields found to mutate")
    else:
        errors.extend(
            _check_generator_mutation(
                "r12_agree_mut", orig_data, mut_agree, generate_r12_tables, generate_r12_numbers, "100.0\\%"
            )
        )

    mut_diff = copy.deepcopy(orig_data)
    if _mutate_max_score_diff(mut_diff, 0.1) == 0:
        errors.append("[r12_mutation] no max_score_diff fields found to mutate")
    else:
        errors.extend(
            _check_generator_mutation(
                "r12_diff_mut", orig_data, mut_diff, generate_r12_tables, generate_r12_numbers, "< 10^{-12}"
            )
        )

    return errors


def check_r12_latency_overhead_formula(r12_json_path: Path) -> List[str]:
    """Audit Study 1 latency overhead formula: 100.0 * (k2_p50_ms / k1_p50_ms - 1.0) within 1e-9."""
    errors: List[str] = []
    if not r12_json_path.exists():
        return [f"[r12_overhead] missing JSON: {r12_json_path.relative_to(ROOT)}"]

    data = json.loads(r12_json_path.read_text(encoding="utf-8"))
    s1 = data.get("study_1_same_kernel_2x2", {})
    regimes = s1.get("regimes", [])
    if not regimes:
        return ["[r12_overhead] study_1_same_kernel_2x2.regimes is empty"]

    for r in regimes:
        rk = r.get("key", "<unknown>")
        k1 = r.get("k1_p50_ms")
        k2 = r.get("k2_p50_ms")
        k3 = r.get("k3_p50_ms")
        k4 = r.get("k4_p50_ms")
        rec_k2_ovh = r.get("k2_overhead_vs_k1_pct")
        rec_k4_ovh = r.get("k4_overhead_vs_k3_pct")
        if None in (k1, k2, k3, k4, rec_k2_ovh, rec_k4_ovh):
            errors.append(f"[r12_overhead] {rk}: missing p50 or overhead fields")
            continue
        exp_k2 = 100.0 * (float(k2) / float(k1) - 1.0)
        exp_k4 = 100.0 * (float(k4) / float(k3) - 1.0)
        if abs(exp_k2 - float(rec_k2_ovh)) > 1e-9:
            errors.append(
                f"[r12_overhead] {rk}: k2_overhead_vs_k1_pct mismatch "
                f"(expected={exp_k2:.12f}, recorded={rec_k2_ovh:.12f})"
            )
        if abs(exp_k4 - float(rec_k4_ovh)) > 1e-9:
            errors.append(
                f"[r12_overhead] {rk}: k4_overhead_vs_k3_pct mismatch "
                f"(expected={exp_k4:.12f}, recorded={rec_k4_ovh:.12f})"
            )
    return errors


def _reconstruct_be_from_diff(diff_ms: List[float]) -> Tuple[Optional[int], Optional[int]]:
    """Independent standalone reconstruction of (first_be, sustained_be) from diff_ms[0..Q]."""
    n = len(diff_ms) - 1
    first_q: Optional[int] = None
    for q in range(1, n + 1):
        if diff_ms[q] <= 0.0:
            first_q = q
            break
    if diff_ms[n] > 0.0:
        sust_q: Optional[int] = None
    else:
        sust_q = n
        for q in range(n, 0, -1):
            if diff_ms[q] <= 0.0:
                sust_q = q
            else:
                break
    return first_q, sust_q


def _agg_be(vals: List[Optional[int]]) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    if any(v is None for v in vals):
        return None, None, None
    ints = sorted(int(v) for v in vals if v is not None)
    return int(round(statistics.median(ints))), ints[0], ints[-1]


def check_r12_breakeven_trajectories(r12_json_path: Path) -> List[str]:
    """Independently reconstruct Study 2 break-even points from per-query trajectories + mutate test."""
    errors: List[str] = []
    if not r12_json_path.exists():
        return [f"[r12_be_traj] missing JSON: {r12_json_path.relative_to(ROOT)}"]

    from bench.run_r12_matched_kernel import generate_r12_numbers, generate_r12_tables

    orig_data = json.loads(r12_json_path.read_text(encoding="utf-8"))
    s2 = orig_data.get("study_2_breakeven_replay", {})
    q_total = s2.get("q_total")
    regimes = s2.get("regimes", [])
    if not regimes or not isinstance(q_total, int):
        return ["[r12_be_traj] study_2_breakeven_replay missing regimes or q_total"]

    for reg in regimes:
        rk = reg.get("key", "<unknown>")
        per_seed = reg.get("per_seed", [])
        if not per_seed:
            errors.append(f"[r12_be_traj] {rk}: missing per_seed entries")
            continue

        fa_list: List[Optional[int]] = []
        sa_list: List[Optional[int]] = []
        fb_list: List[Optional[int]] = []
        sb_list: List[Optional[int]] = []

        for ps in per_seed:
            seed = ps.get("seed")
            traj = ps.get("trajectory")
            if not isinstance(traj, dict):
                errors.append(f"[r12_be_traj] {rk} seed={seed}: missing trajectory dict")
                continue
            da = traj.get("c_minus_a_ms")
            db = traj.get("c_minus_b_ms")
            if not isinstance(da, list) or len(da) != q_total + 1:
                errors.append(
                    f"[r12_be_traj] {rk} seed={seed}: c_minus_a_ms length "
                    f"{len(da) if isinstance(da, list) else None} != {q_total + 1}"
                )
                continue
            if not isinstance(db, list) or len(db) != q_total + 1:
                errors.append(
                    f"[r12_be_traj] {rk} seed={seed}: c_minus_b_ms length "
                    f"{len(db) if isinstance(db, list) else None} != {q_total + 1}"
                )
                continue

            fa, sa = _reconstruct_be_from_diff(da)
            fb, sb = _reconstruct_be_from_diff(db)
            fa_list.append(fa)
            sa_list.append(sa)
            fb_list.append(fb)
            sb_list.append(sb)

            checks = [
                ("first_breakeven_c_vs_a", fa),
                ("sustained_breakeven_c_vs_a", sa),
                ("first_breakeven_c_vs_b", fb),
                ("sustained_breakeven_c_vs_b", sb),
            ]
            for field, exp_val in checks:
                if ps.get(field) != exp_val:
                    errors.append(
                        f"[r12_be_traj] {rk} seed={seed}: {field} mismatch "
                        f"(reconstructed={exp_val}, recorded={ps.get(field)})"
                    )

        if len(fa_list) == len(per_seed):
            for prefix, vals in (
                ("first_breakeven_c_vs_a", fa_list),
                ("sustained_breakeven_c_vs_a", sa_list),
                ("first_breakeven_c_vs_b", fb_list),
                ("sustained_breakeven_c_vs_b", sb_list),
            ):
                med, lo, hi = _agg_be(vals)
                if reg.get(prefix) != med:
                    errors.append(
                        f"[r12_be_traj] {rk}: {prefix} median mismatch "
                        f"(reconstructed={med}, recorded={reg.get(prefix)})"
                    )
                if reg.get(f"{prefix}_min") != lo:
                    errors.append(
                        f"[r12_be_traj] {rk}: {prefix}_min mismatch "
                        f"(reconstructed={lo}, recorded={reg.get(f'{prefix}_min')})"
                    )
                if reg.get(f"{prefix}_max") != hi:
                    errors.append(
                        f"[r12_be_traj] {rk}: {prefix}_max mismatch "
                        f"(reconstructed={hi}, recorded={reg.get(f'{prefix}_max')})"
                    )

    # Mutation check: mutate sustained_breakeven_c_vs_a in memory and verify tables & numbers change
    mut_be = copy.deepcopy(orig_data)
    for reg in mut_be["study_2_breakeven_replay"]["regimes"]:
        orig_val = reg.get("sustained_breakeven_c_vs_a")
        reg["sustained_breakeven_c_vs_a"] = 999 if orig_val != 999 else 888
    errors.extend(
        _check_generator_mutation(
            "r12_be_mut", orig_data, mut_be, generate_r12_tables, generate_r12_numbers
        )
    )
    return errors


def main() -> int:
    if not ENGINE_PATH.exists():
        print(f"ERROR: engine file not found: {ENGINE_PATH}", file=sys.stderr)
        return 1

    engine_sha = compute_sha256(ENGINE_PATH)
    print(f"Engine: {ENGINE_PATH.relative_to(ROOT)}")
    print(f"SHA256: {engine_sha}")

    all_errors: List[str] = []

    # 1. Verify JSON engine SHA256 consistency (ALL five JSONs are REQUIRED)
    required_jsons = [
        ("v2_paper_suite", ROOT / "bench" / "v2_paper_results.json"),
        ("crossover_policy", ROOT / "bench" / "crossover_policy_results.json"),
        ("r8_high_score", ROOT / "bench" / "r8_high_score_results.json"),
        ("r11_physical", ROOT / "bench" / "r11_physical_results.json"),
        ("r12_matched_kernel", ROOT / "bench" / "r12_matched_kernel_results.json"),
    ]

    for label, jpath in required_jsons:
        if not jpath.exists():
            all_errors.append(f"[{label}] missing required JSON: {jpath.relative_to(ROOT)}")
            continue
        data = json.loads(jpath.read_text(encoding="utf-8"))
        recorded, errs = extract_recorded_sha256(data)
        for e in errs:
            all_errors.append(f"[{label}] {jpath.relative_to(ROOT)}: {e}")
        if recorded and recorded != engine_sha:
            all_errors.append(
                f"[{label}] SHA256 mismatch in {jpath.relative_to(ROOT)}: "
                f"recorded={recorded} != engine={engine_sha}"
            )
        elif recorded == engine_sha:
            print(f"  [OK] {jpath.relative_to(ROOT)} SHA256 matches engine")

    # 2. Verify byte-exact --regen-only reproducibility of all generated .tex files
    regen_targets: List[Tuple[str, Path, List[Path]]] = [
        (
            "v2_paper_suite",
            ROOT / "bench" / "run_v2_paper_suite.py",
            [
                ROOT / "paper" / "generated_tables.tex",
                ROOT / "paper" / "generated_numbers.tex",
            ],
        ),
        (
            "crossover_policy",
            ROOT / "bench" / "run_crossover_and_policy_study.py",
            [
                ROOT / "paper" / "generated_crossover_tables.tex",
                ROOT / "paper" / "generated_crossover_numbers.tex",
            ],
        ),
        (
            "r8_high_score",
            ROOT / "bench" / "run_r8_high_score_study.py",
            [
                ROOT / "paper" / "generated_r8_tables.tex",
                ROOT / "paper" / "generated_r8_numbers.tex",
            ],
        ),
        (
            "r11_physical",
            ROOT / "bench" / "run_r11_physical_study.py",
            [
                ROOT / "paper" / "generated_r11_tables.tex",
                ROOT / "paper" / "generated_r11_numbers.tex",
            ],
        ),
        (
            "r12_matched_kernel",
            ROOT / "bench" / "run_r12_matched_kernel.py",
            [
                ROOT / "paper" / "generated_r12_tables.tex",
                ROOT / "paper" / "generated_r12_numbers.tex",
            ],
        ),
    ]

    for label, script_path, tex_paths in regen_targets:
        errs = check_regen_byte_exact(script_path, tex_paths, label)
        if errs:
            all_errors.extend(errs)
        else:
            rels = ", ".join(str(p.relative_to(ROOT)) for p in tex_paths)
            print(f"  [OK] {label} --regen-only byte-exact: {rels}")

    # 3. Automated R8, R11 & R12 Table & Numbers Mutation Tests
    mut_errs = check_r8_table_mutation(ROOT / "bench" / "r8_high_score_results.json")
    if mut_errs:
        all_errors.extend(mut_errs)
    else:
        print("  [OK] r8_high_score mutation test passed (tables & numbers dynamically reflect agreement)")

    r11_mut_errs = check_r11_table_mutation(ROOT / "bench" / "r11_physical_results.json")
    if r11_mut_errs:
        all_errors.extend(r11_mut_errs)
    else:
        print("  [OK] r11_physical mutation test passed (agreement & max_score_diff dynamically verified)")

    r12_mut_errs = check_r12_table_mutation(ROOT / "bench" / "r12_matched_kernel_results.json")
    if r12_mut_errs:
        all_errors.extend(r12_mut_errs)
    else:
        print("  [OK] r12_matched_kernel mutation test passed (agreement & max_score_diff dynamically verified)")

    # 4. R14 Mathematical & Trajectory Audits (Latency Overhead Formula + Break-Even Reconstruction)
    r12_ovh_errs = check_r12_latency_overhead_formula(ROOT / "bench" / "r12_matched_kernel_results.json")
    if r12_ovh_errs:
        all_errors.extend(r12_ovh_errs)
    else:
        print("  [OK] r12_matched_kernel latency overhead formula verified within 1e-9 across all Study 1 regimes")

    r12_be_errs = check_r12_breakeven_trajectories(ROOT / "bench" / "r12_matched_kernel_results.json")
    if r12_be_errs:
        all_errors.extend(r12_be_errs)
    else:
        print("  [OK] r12_matched_kernel break-even trajectories reconstructed & mutated with exact equality")

    if all_errors:
        print("\nVERIFICATION FAILED:", file=sys.stderr)
        for err in all_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("\nALL ARTIFACT CHECKS PASSED (unified SHA256 + byte-exact .tex reproducibility + R8/R11/R12 mutation & R14 formula/trajectory audits).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
