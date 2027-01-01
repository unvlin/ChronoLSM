#!/usr/bin/env python3
"""R20 Provenance Runner — C5 Exact Disk Bytes & Isolated Subprocess RSS Metadata.

Closes the C5 provenance gaps identified in `chrono_source_audit.md`:
  1. Exact post-checkpoint disk byte counts (`manifest_bytes`, `cold_pages_bytes`,
     `rects_bytes`, `other_bytes`, `total_bytes`, plus per-file byte sizes) across
     all 6 Table 2 regimes x 3 designs (A, B, C), reusing the exact deterministic
     stream and checkpoint protocol from `bench/run_r12_matched_kernel.py`.
  2. Full 5x randomized-order isolated-subprocess RSS measurement (6 regimes x
     3 designs x 5 reps = 90 isolated subprocesses, shuffle_seed=12001) logging
     full per-subprocess provenance (`pid`, `timestamp_utc`, `hostname`, `platform`,
     `rss_before_bytes`, `rss_steady_bytes`, `rss_peak_bytes`, `steady_rss_mib`,
     `peak_rss_mib`, `rect_count`, `wall_s`) to `r20_c5_rss_subprocesses.jsonl.gz`.

Marked explicitly as a new R20 provenance run; never overwrites `bench/r12_matched_kernel_results.json`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import gzip
import hashlib
import json
import os
import platform
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from bench.run_r12_matched_kernel import (
    PerRectIndexDesign,
    STUDY_B_REGIMES,
    _build_stream_for_regime,
)
from chrono_lsm.snapshot_engine import ChronoSnapshotStore


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _rss_bytes_current() -> int:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
        return int(out) * 1024
    except Exception:
        return 0


def _rss_bytes_peak() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(ru)
    return int(ru) * 1024


def _worker_rss(design: str, regime_key: str) -> None:
    t0 = time.perf_counter()
    ts_start = dt.datetime.now(dt.timezone.utc).isoformat()
    gc.collect()
    rss_before = _rss_bytes_current()
    ops = _build_stream_for_regime(regime_key)
    if design in ("A", "B"):
        store: Any = PerRectIndexDesign(share_payload=(design == "B"), block_size=256, cold_page_size=64)
        for ek, txt, vf, vt, tx in ops:
            store.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
        rect_count = store.rect_count()
    else:
        store = ChronoSnapshotStore(
            block_size=256,
            posting_block_size=128,
            cold_page_size=64,
            df_promote_threshold=32,
            adaptive_budget_events=0,
        )
        for ek, txt, vf, vt, tx in ops:
            store.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
        rect_count = store.storage_breakdown()["rect_count"]
    del ops
    gc.collect()
    rss_steady = _rss_bytes_current()
    rss_peak = _rss_bytes_peak()
    mib = 1024.0 * 1024.0
    rec = {
        "design": design,
        "regime": regime_key,
        "pid": os.getpid(),
        "timestamp_utc": ts_start,
        "hostname": platform.node(),
        "platform": platform.platform(),
        "rect_count": rect_count,
        "rss_before_bytes": rss_before,
        "rss_steady_bytes": rss_steady,
        "rss_peak_bytes": rss_peak,
        "steady_rss_mib": round(rss_steady / mib, 4),
        "peak_rss_mib": round(rss_peak / mib, 4),
        "wall_s": round(time.perf_counter() - t0, 4),
    }
    print(json.dumps(rec))


def _decompose_disk_exact(out_dir: Path) -> Dict[str, Any]:
    cold_b = rects_b = manifest_b = other_b = 0
    files: List[Dict[str, Any]] = []
    pages_dir = out_dir / "pages"
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file():
            continue
        sz = p.stat().st_size
        rel = str(p.relative_to(out_dir))
        if p.parent == pages_dir and p.suffix == ".zlib":
            cat = "cold_pages"
            cold_b += sz
        elif p.name.startswith("rects_") and p.suffix == ".zlib":
            cat = "rects"
            rects_b += sz
        elif p.name == "manifest.json":
            cat = "manifest"
            manifest_b += sz
        else:
            cat = "other"
            other_b += sz
        files.append({"rel_path": rel, "category": cat, "bytes": sz})
    tot_b = cold_b + rects_b + manifest_b + other_b
    mib = 1024.0 * 1024.0
    return {
        "cold_pages_bytes": cold_b,
        "rects_bytes": rects_b,
        "manifest_bytes": manifest_b,
        "other_bytes": other_b,
        "total_bytes": tot_b,
        "cold_mib": round(cold_b / mib, 4),
        "rects_mib": round(rects_b / mib, 4),
        "manifest_mib": round(manifest_b / mib, 6),
        "other_mib": round(other_b / mib, 6),
        "total_disk_mib": round(tot_b / mib, 4),
        "n_files": len(files),
    }


def measure_exact_disk_all() -> Dict[str, Dict[str, Any]]:
    print("[R20-C5] Measuring exact post-checkpoint disk bytes (6 regimes x 3 designs)...", flush=True)
    disk_all: Dict[str, Dict[str, Any]] = {}
    for reg in STUDY_B_REGIMES:
        rkey = reg["key"]
        ops = _build_stream_for_regime(rkey)
        disk_all[rkey] = {}
        for dk in ("A", "B"):
            store = PerRectIndexDesign(share_payload=(dk == "B"), block_size=256, cold_page_size=64)
            for ek, txt, vf, vt, tx in ops:
                store.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
            with tempfile.TemporaryDirectory(prefix=f"r20_disk_{dk}_{rkey}_") as td:
                store.checkpoint_to_dir(Path(td), tenant="t0")
                disk_all[rkey][dk] = _decompose_disk_exact(Path(td))
            del store

        with tempfile.TemporaryDirectory(prefix=f"r20_disk_C_{rkey}_") as td:
            es = ChronoSnapshotStore(
                block_size=256,
                posting_block_size=128,
                cold_page_size=64,
                df_promote_threshold=32,
                adaptive_budget_events=0,
                data_dir=td,
                sync_wal=False,
            )
            for ek, txt, vf, vt, tx in ops:
                es.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
            es.checkpoint()
            es.close()
            disk_all[rkey]["C"] = _decompose_disk_exact(Path(td))
            del es
        del ops
        gc.collect()
        print(
            f"[R20-C5]   {rkey:10s}: manifest_bytes A={disk_all[rkey]['A']['manifest_bytes']} "
            f"B={disk_all[rkey]['B']['manifest_bytes']} C={disk_all[rkey]['C']['manifest_bytes']} | "
            f"total_bytes A={disk_all[rkey]['A']['total_bytes']} B={disk_all[rkey]['B']['total_bytes']} "
            f"C={disk_all[rkey]['C']['total_bytes']}",
            flush=True,
        )
    return disk_all


def run_rss_5x_with_provenance(run_id: str) -> Dict[str, Any]:
    print("[R20-C5] Running 5x randomized isolated-subprocess RSS (90 subprocesses) with full metadata...", flush=True)
    n_reps = 5
    shuffle_seed = 12001
    script_path = Path(__file__).resolve()
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"

    jobs: List[Tuple[int, str, str]] = []
    for rep in range(n_reps):
        for reg in STUDY_B_REGIMES:
            for dk in ("A", "B", "C"):
                jobs.append((rep, dk, reg["key"]))

    rng = random.Random(shuffle_seed)
    rng.shuffle(jobs)

    raw_path = OUT_DIR / "r20_c5_rss_subprocesses.jsonl.gz"
    rss_runs: Dict[str, Dict[str, List[float]]] = {
        reg["key"]: {"A": [], "B": [], "C": []} for reg in STUDY_B_REGIMES
    }
    t0 = time.perf_counter()

    with gzip.open(raw_path, "wt", encoding="utf-8") as gz:
        for job_idx, (rep, dk, rkey) in enumerate(jobs, 1):
            out = subprocess.check_output(
                [sys.executable, "-B", str(script_path), "--rss-worker", dk, rkey],
                cwd=str(ROOT),
                env=env,
                text=True,
            ).strip()
            rec = json.loads(out.splitlines()[-1])
            rec["run_id"] = run_id
            rec["job_idx"] = job_idx
            rec["rep"] = rep
            rec["shuffle_seed"] = shuffle_seed
            gz.write(json.dumps(rec) + "\n")
            rss_runs[rkey][dk].append(rec["steady_rss_mib"])
            if job_idx % 30 == 0 or job_idx == len(jobs):
                print(
                    f"[R20-C5-RSS] completed {job_idx}/{len(jobs)} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    summary_rows: List[Dict[str, Any]] = []
    for reg in STUDY_B_REGIMES:
        rkey = reg["key"]
        med_a = round(statistics.median(rss_runs[rkey]["A"]), 2)
        med_b = round(statistics.median(rss_runs[rkey]["B"]), 2)
        med_c = round(statistics.median(rss_runs[rkey]["C"]), 2)
        summary_rows.append({
            "regime": rkey,
            "label": reg["label"],
            "A_median_mib": med_a,
            "B_median_mib": med_b,
            "C_median_mib": med_c,
            "C_vs_A_reduction_pct": round((med_a - med_c) / max(1e-9, med_a) * 100.0, 1),
            "C_vs_B_reduction_pct": round((med_b - med_c) / max(1e-9, med_b) * 100.0, 1),
        })

    return {
        "n_reps": n_reps,
        "shuffle_seed": shuffle_seed,
        "total_subprocesses": len(jobs),
        "raw_file": raw_path.name,
        "regimes": summary_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rss-worker", nargs=2, metavar=("DESIGN", "REGIME"))
    args = parser.parse_args()
    if args.rss_worker:
        _worker_rss(args.rss_worker[0], args.rss_worker[1])
        return

    t0 = time.perf_counter()
    run_id = f"r20_c5_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    disk_exact = measure_exact_disk_all()
    rss_prov = run_rss_5x_with_provenance(run_id)

    summary = {
        "environment": {
            "run_id": run_id,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "hostname": platform.node(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version,
            "frozen_engine_sha256": _sha256_file(ROOT / "chrono_lsm" / "snapshot_engine.py"),
            "runner_sha256": _sha256_file(Path(__file__)),
        },
        "wall_s": round(time.perf_counter() - t0, 2),
        "exact_disk_bytes": disk_exact,
        "rss_5x_provenance": rss_prov,
    }
    out_json = OUT_DIR / "r20_c5_provenance_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R20-C5] ALL DONE in {summary['wall_s']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
