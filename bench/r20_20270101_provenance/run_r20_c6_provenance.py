#!/usr/bin/env python3
"""R20 Provenance Runner — C6 Churn Time-Series Heap/RSS & Per-Check Sentinel/Oracle Logs.

Closes the C6 provenance gaps identified in `chrono_source_audit.md` without wastefully
re-running the already-recomputed 4M-row R16 stress/study latency logs:
  1. Isolated-subprocess churn scaling at 10K and 100K write+erase cycles (n_live=500),
     comparing R15 Watermark-GC vs R16 Full-GC across BOTH policies (`purge_all` and
     `retain_agg`), with **3 independent seeds** (2001, 2002, 2003) per cell for
     seed-level Student-t 95% CIs (no query pseudoreplication).
  2. Logs a **per-checkpoint time-series** (every 5,000 cycles at 100K; every 1,000 cycles
     at 10K) of `(step, py_heap_kib, rss_mib, mirror_live_kib, py_postings_keys, live_evidence)`
     to `r20_c6_churn_timeseries.jsonl.gz`.
  3. Logs **every individual sentinel recall check** (expanded to 40 erased tokens per cell =
     80 current+historical recall checks per cell, with exact `query_token`, `current_ids`,
     `hist_ids`, `leak_detected`) AND **durable reopen 1K churn oracle checks** (50 historical
     & current queries with `query_id`, `store_ids`, `oracle_ids`, `store_scores`,
     `oracle_scores`, `max_score_diff`, `exact_match`, plus 20 disk-bytes sentinel checks)
     to `r20_c6_sentinel_oracle_checks.jsonl.gz`.

Never overwrites R16 archive files. Writes only to `bench/r20_20270101_provenance/`.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import gc
import gzip
import hashlib
import json
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
import zlib
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from bench.r10_20261231_mp_async_rebalance.mp_async_rebalance_store import _rss_mib_self
from bench.r15_20261231_tombstone_gc.native_compact_store import (
    NativeCompactAsyncRebalanceStore,
    build_and_load_native_v4_lib,
)
from bench.r16_20261231_posting_gc_x86.native_posting_compact_store import NativePostingCompactStore
_T_CRIT_95 = {
    1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582,
    6: 2.446912, 7: 2.364624, 8: 2.306004, 9: 2.262157, 10: 2.228139,
}


def t_crit_95(df: int) -> float:
    return _T_CRIT_95.get(df, 1.959964)
from chrono_lsm.engine import tokenize
from chrono_lsm.snapshot_engine import INF
from tests.test_snapshot_reference import ExhaustiveBitemporalReference


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _seed_ci(vals: List[float]) -> Dict[str, Any]:
    r = len(vals)
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if r > 1 else 0.0
    hw = t_crit_95(r - 1) * sd / math.sqrt(r) if r > 1 else 0.0
    return {
        "mean": round(m, 3),
        "std": round(sd, 3),
        "ci95_half": round(hw, 3),
        "min": round(min(vals), 3),
        "max": round(max(vals), 3),
        "n_seeds": r,
        "per_seed": [round(v, 3) for v in vals],
    }


def _run_churn_worker(engine_name: str, mode: str, n_churn: int, seed: int, n_live: int = 500) -> Dict[str, Any]:
    rng = random.Random(seed)
    gc.collect()
    tracemalloc.start()
    rss_start = _rss_mib_self()
    ts_start = dt.datetime.now(dt.timezone.utc).isoformat()
    build_and_load_native_v4_lib().clsm4_reset_peak_bytes()

    if engine_name == "r16_posting":
        store: Any = NativePostingCompactStore(
            telemetry_mode="sliding_window", window_size=20,
            df_promote_threshold=10**9, adaptive_budget_events=400, auto_gc_interval=4,
        )
    else:
        store = NativeCompactAsyncRebalanceStore(
            telemetry_mode="sliding_window", window_size=20,
            df_promote_threshold=10**9, adaptive_budget_events=400, auto_gc_interval=4,
        )

    t0 = time.perf_counter()
    live_q: Deque[Tuple[int, str]] = deque()
    tx = 1.0
    t_name = "tchurn"
    last_erased_eid = -1
    ts_rows: List[Dict[str, Any]] = []
    sentinel_rows: List[Dict[str, Any]] = []

    try:
        for i in range(n_live):
            u_tok = f"uinit{seed}i{i:06d}"
            if i == 0:
                assert tokenize(u_tok) == [u_tok]
            txt = f"shared{i % 20} commona {u_tok}"
            ev = store.write(t_name, f"ent{i % n_live}", txt, valid_from=0.0, valid_to=INF, tx_time=tx)
            live_q.append((ev.eid, u_tok))
            tx += 1.0
        store.flush_mirror([t_name])
        for k in range(5):
            store.recall(t_name, f"shared{k} commona", top_k=5, as_of_valid=1.0, as_of_tx=tx)
        store.schedule_async_rebalance([t_name], budget_events=400)
        store.drain_async_rebalances(timeout_s=10.0)
        gc.collect()
        rss_warm = _rss_mib_self()
        py_cur_warm, _ = tracemalloc.get_traced_memory()

        def _snap(step_num: int) -> None:
            py_c, _ = tracemalloc.get_traced_memory()
            nm = store.native_memory_stats()
            ts_rows.append({
                "engine": engine_name, "mode": mode, "n_churn": n_churn, "seed": seed,
                "pid": os.getpid(), "step": step_num,
                "py_heap_kib": round(py_c / 1024.0, 2),
                "py_heap_delta_kib": round((py_c - py_cur_warm) / 1024.0, 2),
                "rss_mib": round(_rss_mib_self(), 3),
                "rss_delta_mib": round(_rss_mib_self() - rss_warm, 3),
                "mirror_live_kib": round(nm["mirror_live_bytes"] / 1024.0, 2),
                "py_postings_keys": len(store._postings[t_name]),
                "live_evidence_count": len(store._evidence),
            })

        _snap(0)
        flush_every = 250
        reb_every = max(1000, n_churn // 10)
        sample_every = 5000 if n_churn >= 50000 else 1000
        # 40 erased tokens distributed across beginning, middle, and end
        sample_steps = set(range(1, 11)) | set(range(n_churn - 9, n_churn + 1))
        mid_stride = max(1, n_churn // 22)
        for s in range(mid_stride, n_churn, mid_stride):
            if len(sample_steps) < 40:
                sample_steps.add(s)
        sample_erased: List[Tuple[int, int, str]] = []

        for step in range(1, n_churn + 1):
            old_eid, old_tok = live_q.popleft()
            store.erase(t_name, old_eid, mode=mode)
            last_erased_eid = old_eid
            if step in sample_steps:
                sample_erased.append((step, old_eid, old_tok))

            u_tok = f"uchurn{seed}s{step:07d}"
            sh = rng.randrange(20)
            txt = f"shared{sh} commona {u_tok}"
            ev = store.write(t_name, f"ent{(n_live + step) % n_live}", txt, valid_from=0.0, valid_to=INF, tx_time=tx)
            live_q.append((ev.eid, u_tok))
            tx += 1.0

            if step % flush_every == 0:
                store.flush_mirror([t_name])
                store.gc_tombstones([t_name])
            if step % reb_every == 0:
                store.recall(t_name, f"shared{sh} commona", top_k=5, as_of_valid=1.0, as_of_tx=tx)
                store.schedule_async_rebalance([t_name], budget_events=400)
                store.drain_async_rebalances(timeout_s=10.0)
            if step % sample_every == 0:
                _snap(step)

        store.drain_async_rebalances(timeout_s=15.0)
        ret_last = store.retire_erasure(t_name, last_erased_eid, timeout_s=5.0)
        store.gc_tombstones([t_name])
        wall_s = time.perf_counter() - t0

        live_ev_len = len(store._evidence)
        assert live_ev_len == n_live
        sentinel_leaks = 0
        for check_idx, (erased_step, erased_eid, tok) in enumerate(sample_erased):
            assert erased_eid not in store._evidence
            cur_ids = [e.eid for e, _ in store.recall(t_name, tok, top_k=5)]
            hist_ids = [e.eid for e, _ in store.recall(t_name, tok, top_k=5, as_of_valid=1.0, as_of_tx=tx + 10.0)]
            leak = bool(cur_ids or hist_ids)
            if leak:
                sentinel_leaks += 1
            sentinel_rows.append({
                "check_type": "in_memory_churn_sentinel",
                "engine": engine_name, "mode": mode, "n_churn": n_churn, "seed": seed,
                "check_id": check_idx, "erased_step": erased_step, "erased_eid": erased_eid,
                "token": tok, "current_ids": cur_ids, "hist_ids": hist_ids, "leak_detected": leak,
            })

        # Forged late C ABI batch test
        t_id = store._tenant_to_id[t_name]
        d_eids = (ctypes.c_int64 * 1)(last_erased_eid)
        d_offs = (ctypes.c_int32 * 2)(0, 1)
        d_rects = (ctypes.c_double * 4)(0.0, INF, 1.0, INF)
        n_eids = (ctypes.c_int64 * 1)(last_erased_eid)
        n_toffs = (ctypes.c_int32 * 2)(0, 1)
        n_tids = (ctypes.c_int32 * 1)(0)
        store._lib.clsm4_mirror_sync_only(
            store._native_eng, t_id, 1,
            d_eids, d_offs, d_rects, 1,
            n_eids, n_toffs, n_tids, 1,
            None, None, None, 0,
        )
        ms = store.mirror_stats(t_name)
        late_rejected = ms["late_batches_rejected"]
        late_resurrected = int(store._lib.clsm4_mirror_contains_eid(store._native_eng, t_id, last_erased_eid) != 0)
        assert late_rejected >= 1 and late_resurrected == 0

        gc.collect()
        nm = store.native_memory_stats()
        py_cur_end, py_peak_end = tracemalloc.get_traced_memory()
        rss_end = _rss_mib_self()
        if ts_rows[-1]["step"] != n_churn:
            _snap(n_churn)

        cell = {
            "engine": engine_name, "mode": mode, "n_churn": n_churn, "seed": seed,
            "pid": os.getpid(), "timestamp_utc": ts_start,
            "n_live": n_live, "live_evidence_count": live_ev_len,
            "wall_s": round(wall_s, 3), "retired_last": bool(ret_last.get("retired")),
            "sentinel_tokens_tested": len(sample_erased),
            "sentinel_recall_checks": len(sample_erased) * 2,
            "sentinel_leaks": sentinel_leaks,
            "late_batches_rejected": late_rejected, "late_resurrected": late_resurrected,
            "mirror_live_kib": round(nm["mirror_live_bytes"] / 1024.0, 2),
            "py_postings_keys": len(store._postings[t_name]),
            "py_heap_warmup_kib": round(py_cur_warm / 1024.0, 2),
            "py_heap_end_kib": round(py_cur_end / 1024.0, 2),
            "py_heap_delta_kib": round((py_cur_end - py_cur_warm) / 1024.0, 2),
            "py_heap_peak_kib": round(py_peak_end / 1024.0, 2),
            "rss_start_mib": round(rss_start, 3),
            "rss_warmup_mib": round(rss_warm, 3),
            "rss_end_mib": round(rss_end, 3),
            "rss_delta_from_warmup_mib": round(rss_end - rss_warm, 3),
            "timeseries": ts_rows,
            "sentinel_checks_raw": sentinel_rows,
        }
        return cell
    finally:
        store.shutdown_async(drain=True)
        store._stat_DF.clear()
        del store
        gc.collect()
        tracemalloc.stop()


def run_durable_reopen_provenance(n_churn: int = 1000, n_live: int = 100) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    tmp = Path(tempfile.mkdtemp(prefix="clsm_r20_c6_reopen_"))
    ref = ExhaustiveBitemporalReference()
    live_q: Deque[Tuple[int, str]] = deque()
    erased_sentinels: List[Tuple[int, int, str]] = []
    raw_checks: List[Dict[str, Any]] = []
    try:
        store = NativePostingCompactStore(
            data_dir=str(tmp), sync_wal=False,
            telemetry_mode="sliding_window", window_size=20,
            df_promote_threshold=10**9, adaptive_budget_events=200,
        )
        tx = 1.0
        try:
            for i in range(n_live):
                tok = f"dinit{i:05d}"
                txt = f"alpha beta shared{i % 10} {tok}"
                ev = store.write("t1", f"e{i % n_live}", txt, valid_from=0.0, valid_to=INF, tx_time=tx)
                ref.record_write(ev.eid, "t1", f"e{i % n_live}", txt, 0.0, INF, tx)
                live_q.append((ev.eid, tok))
                tx += 1.0
            store.checkpoint()
            for step in range(1, n_churn + 1):
                old_eid, old_tok = live_q.popleft()
                mode = "purge_all" if step % 2 == 0 else "retain_agg"
                store.erase("t1", old_eid, mode=mode)
                ref.record_erase(old_eid, "t1", mode)
                if mode == "purge_all" and step % 50 == 0:
                    erased_sentinels.append((step, old_eid, old_tok))
                tok = f"dchurn{step:05d}"
                txt = f"alpha beta shared{step % 10} {tok}"
                ev = store.write("t1", f"e{(n_live + step) % n_live}", txt, valid_from=0.0, valid_to=INF, tx_time=tx)
                ref.record_write(ev.eid, "t1", f"e{(n_live + step) % n_live}", txt, 0.0, INF, tx)
                live_q.append((ev.eid, tok))
                tx += 1.0
            store.checkpoint()
        finally:
            store.shutdown_async(drain=True)
            store.close()

        # Reopen fresh store and verify disk sentinels + 50 oracle queries
        reopened = NativePostingCompactStore(
            data_dir=str(tmp), sync_wal=False,
            telemetry_mode="sliding_window", window_size=20,
            df_promote_threshold=10**9, adaptive_budget_events=200,
        )
        try:
            # Disk byte sentinel scan across manifest, wal, and decompressed cold pages
            all_blobs: List[bytes] = []
            for p in tmp.rglob("*"):
                if p.is_file():
                    raw_b = p.read_bytes()
                    all_blobs.append(raw_b)
                    if p.suffix == ".zlib":
                        try:
                            all_blobs.append(zlib.decompress(raw_b))
                        except Exception:
                            pass
            disk_leaks = 0
            for idx, (st, eid, tok) in enumerate(erased_sentinels):
                tb = tok.encode("utf-8")
                found_disk = any(tb in b for b in all_blobs)
                rec_ids = [e.eid for e, _ in reopened.recall("t1", tok, top_k=5)]
                leak = found_disk or bool(rec_ids)
                if leak:
                    disk_leaks += 1
                raw_checks.append({
                    "check_type": "durable_reopen_disk_sentinel",
                    "check_id": idx, "erased_step": st, "erased_eid": eid,
                    "token": tok, "found_in_disk_bytes": found_disk,
                    "recall_ids": rec_ids, "leak_detected": leak,
                })

            oracle_mismatches = 0
            max_sdiff = 0.0
            n_q = 50
            for qi in range(n_q):
                q = f"alpha shared{qi % 10}"
                tq = float(50 + qi * 20)
                vq = 1.0
                r_s = [(e.eid, round(s, 10)) for e, s in reopened.recall("t1", q, top_k=10, as_of_valid=vq, as_of_tx=tq)]
                r_o = [(eid, round(s, 10)) for eid, s in ref.recall("t1", q, top_k=10, v_q=vq, t_q=tq)]
                ids_s = [x for x, _ in r_s]
                ids_o = [x for x, _ in r_o]
                sdiff = max((abs(a - b) for (_, a), (_, b) in zip(r_s, r_o)), default=0.0) if len(r_s) == len(r_o) else float("inf")
                ok = (ids_s == ids_o) and (sdiff < 1e-9)
                if not ok:
                    oracle_mismatches += 1
                max_sdiff = max(max_sdiff, sdiff)
                raw_checks.append({
                    "check_type": "durable_reopen_oracle_query",
                    "query_id": qi, "query_terms": q, "valid_time": vq, "tx_time": tq,
                    "store_ids": ids_s, "oracle_ids": ids_o,
                    "store_scores": [s for _, s in r_s],
                    "oracle_scores": [s for _, s in r_o],
                    "max_score_diff": sdiff, "exact_match": ok,
                })
        finally:
            reopened.shutdown_async(drain=True)
            reopened.close()

        return {
            "n_churn": n_churn, "n_live": n_live,
            "disk_sentinel_checks": len(erased_sentinels),
            "disk_sentinel_leaks": disk_leaks,
            "oracle_queries": n_q,
            "oracle_mismatches": oracle_mismatches,
            "max_score_diff": max_sdiff,
        }, raw_checks
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=4, metavar=("ENGINE", "MODE", "NCHURN", "SEED"))
    parser.add_argument("--finalize-reopen-only", action="store_true")
    args = parser.parse_args()
    if args.worker:
        eng, mode, nc, sd = args.worker
        res = _run_churn_worker(eng, mode, int(nc), int(sd))
        print(json.dumps(res))
        return

    t0 = time.perf_counter()
    ts_path = OUT_DIR / "r20_c6_churn_timeseries.jsonl.gz"
    chk_path = OUT_DIR / "r20_c6_sentinel_oracle_checks.jsonl.gz"
    seeds = [2001, 2002, 2003]
    churn_levels = [10000, 100000]
    engines = ["r15_compact", "r16_posting"]
    modes = ["purge_all", "retain_agg"]

    if args.finalize_reopen_only:
        ts_rows = [json.loads(l) for l in gzip.open(ts_path, "rt", encoding="utf-8")]
        chk_rows = [json.loads(l) for l in gzip.open(chk_path, "rt", encoding="utf-8")]
        run_id = ts_rows[0]["run_id"]
        reopen_sum, reopen_raw = run_durable_reopen_provenance(n_churn=1000, n_live=100)
        for row in reopen_raw:
            row["run_id"] = run_id
            chk_rows.append(row)
        with gzip.open(chk_path, "wt", encoding="utf-8") as gz_chk:
            for row in chk_rows:
                gz_chk.write(json.dumps(row) + "\n")
        print(
            f"[R20-C6] Durable reopen: disk_leaks={reopen_sum['disk_sentinel_leaks']}/{reopen_sum['disk_sentinel_checks']} "
            f"oracle_mismatches={reopen_sum['oracle_mismatches']}/{reopen_sum['oracle_queries']} max_err={reopen_sum['max_score_diff']}",
            flush=True,
        )
        # Reconstruct aggregates directly from persisted timeseries & sentinel raw logs
        by_key: Dict[str, Dict[int, Dict[str, Any]]] = {}
        for r in ts_rows:
            k = f"{r['n_churn']}_{r['mode']}_{r['engine']}"
            if r["step"] == r["n_churn"]:
                by_key.setdefault(k, {})[r["seed"]] = r
        sent_by_key: Dict[str, List[Dict[str, Any]]] = {}
        for r in chk_rows:
            if r.get("check_type") == "in_memory_churn_sentinel":
                k = f"{r['n_churn']}_{r['mode']}_{r['engine']}"
                sent_by_key.setdefault(k, []).append(r)
        agg: Dict[str, Any] = {}
        for n_churn in churn_levels:
            for mode in modes:
                for eng in engines:
                    key = f"{n_churn}_{mode}_{eng}"
                    end_rows = [by_key[key][sd] for sd in seeds]
                    s_rows = sent_by_key.get(key, [])
                    agg[key] = {
                        "n_seeds": len(end_rows),
                        "py_heap_delta_kib": _seed_ci([r["py_heap_delta_kib"] for r in end_rows]),
                        "rss_delta_from_warmup_mib": _seed_ci([r["rss_delta_mib"] for r in end_rows]),
                        "mirror_live_kib": _seed_ci([r["mirror_live_kib"] for r in end_rows]),
                        "py_postings_keys": [r["py_postings_keys"] for r in end_rows],
                        "sentinel_tokens_tested_total": len(s_rows),
                        "sentinel_recall_checks_total": len(s_rows) * 2,
                        "sentinel_leaks_total": sum(1 for r in s_rows if r["leak_detected"]),
                    }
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
            "seeds": seeds,
            "churn_levels": churn_levels,
            "timeseries_file": ts_path.name,
            "timeseries_rows": len(ts_rows),
            "checks_file": chk_path.name,
            "checks_rows": len(chk_rows),
            "aggregates": agg,
            "durable_reopen": reopen_sum,
        }
        out_json = OUT_DIR / "r20_c6_provenance_summary.json"
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[R20-C6] FINALIZED -> {out_json}", flush=True)
        return

    run_id = f"r20_c6_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    script_path = Path(__file__).resolve()
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"

    seeds = [2001, 2002, 2003]
    churn_levels = [10000, 100000]
    engines = ["r15_compact", "r16_posting"]
    modes = ["purge_all", "retain_agg"]

    ts_path = OUT_DIR / "r20_c6_churn_timeseries.jsonl.gz"
    chk_path = OUT_DIR / "r20_c6_sentinel_oracle_checks.jsonl.gz"

    cells_by_key: Dict[str, List[Dict[str, Any]]] = {}
    total_ts = 0
    total_chk = 0

    with gzip.open(ts_path, "wt", encoding="utf-8") as gz_ts, \
         gzip.open(chk_path, "wt", encoding="utf-8") as gz_chk:

        for n_churn in churn_levels:
            for mode in modes:
                for eng in engines:
                    key = f"{n_churn}_{mode}_{eng}"
                    cells_by_key[key] = []
                    for sd in seeds:
                        out = subprocess.check_output(
                            [sys.executable, "-B", str(script_path), "--worker", eng, mode, str(n_churn), str(sd)],
                            cwd=str(ROOT), env=env, text=True,
                        ).strip()
                        rec = json.loads(out.splitlines()[-1])
                        for row in rec.pop("timeseries"):
                            row["run_id"] = run_id
                            gz_ts.write(json.dumps(row) + "\n")
                            total_ts += 1
                        for row in rec.pop("sentinel_checks_raw"):
                            row["run_id"] = run_id
                            gz_chk.write(json.dumps(row) + "\n")
                            total_chk += 1
                        cells_by_key[key].append(rec)
                        print(
                            f"[R20-C6] n={n_churn:6d} {mode:10s} {eng:11s} seed={sd}: "
                            f"heap_delta={rec['py_heap_delta_kib']:8.1f}KiB rss_delta={rec['rss_delta_from_warmup_mib']:6.2f}MiB "
                            f"keys={rec['py_postings_keys']:6d} leaks={rec['sentinel_leaks']} ({rec['wall_s']}s)",
                            flush=True,
                        )

        reopen_sum, reopen_raw = run_durable_reopen_provenance(n_churn=1000, n_live=100)
        for row in reopen_raw:
            row["run_id"] = run_id
            gz_chk.write(json.dumps(row) + "\n")
            total_chk += 1
        print(
            f"[R20-C6] Durable reopen: disk_leaks={reopen_sum['disk_sentinel_leaks']}/{reopen_sum['disk_sentinel_checks']} "
            f"oracle_mismatches={reopen_sum['oracle_mismatches']}/{reopen_sum['oracle_queries']} max_err={reopen_sum['max_score_diff']}",
            flush=True,
        )

    agg: Dict[str, Any] = {}
    for key, clist in cells_by_key.items():
        agg[key] = {
            "n_seeds": len(clist),
            "py_heap_delta_kib": _seed_ci([c["py_heap_delta_kib"] for c in clist]),
            "rss_delta_from_warmup_mib": _seed_ci([c["rss_delta_from_warmup_mib"] for c in clist]),
            "mirror_live_kib": _seed_ci([c["mirror_live_kib"] for c in clist]),
            "py_postings_keys": [c["py_postings_keys"] for c in clist],
            "sentinel_checks_total": sum(c["sentinel_recall_checks"] for c in clist),
            "sentinel_leaks_total": sum(c["sentinel_leaks"] for c in clist),
            "late_resurrected_total": sum(c["late_resurrected"] for c in clist),
            "cells": clist,
        }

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
        "seeds": seeds,
        "churn_levels": churn_levels,
        "timeseries_file": ts_path.name,
        "timeseries_rows": total_ts,
        "checks_file": chk_path.name,
        "checks_rows": total_chk,
        "aggregates": agg,
        "durable_reopen": reopen_sum,
    }
    out_json = OUT_DIR / "r20_c6_provenance_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R20-C6] ALL DONE in {summary['wall_s']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
