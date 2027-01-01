#!/usr/bin/env python3
"""Round 15 Cross-Host (x86_64 Linux & arm64 macOS) Matched 5-Seed Open-Loop Study.

Compares 7 counterbalanced policies under equal 15% live-BIT budget on LongMemEval-S
(5 seeds 8001..8005, 4 tracks: 2k/4k retain_agg, 2k/1k purge_all):
  1. `static_budget_15`
  2. `sync_win`          (locked, explicitly counting `sync_rebalances_completed`)
  3. `r12_native_win`
  4. `r13_native_opt_win`
  5. `r14_safe_win`
  6. `r15_compact_win`   (R15 zero-loop write + watermark-fenced tombstone GC, W=20)
  7. `r15_compact_exp`   (R15 zero-loop write + watermark-fenced tombstone GC, H=10)
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import os
import platform
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from bench.r10_20261231_mp_async_rebalance.mp_async_rebalance_store import _rss_mib_self
from bench.r12_20261231_native_async_rebalance.native_async_store import (
    NativeAsyncRebalanceStore,
    build_and_load_native_lib,
)
from bench.r13_20261231_native_opt.native_fast_store import (
    NativeFastAsyncRebalanceStore,
    build_and_load_native_v2_lib,
)
from bench.r14_20261231_deletion_safety.native_safe_store import (
    NativeSafeAsyncRebalanceStore,
    build_and_load_native_v3_lib,
)
from bench.r15_20261231_tombstone_gc.native_compact_store import (
    NativeCompactAsyncRebalanceStore,
    build_and_load_native_v4_lib,
)
from bench.r7_20261231_hw_and_decay.run_r7_longmemeval_decay_study import (
    HALF_LIFE_PER_TENANT,
    WINDOW_SIZE_PER_TENANT,
    build_longmemeval_stream,
    paired_diff_summary,
    run_isolated_oracle_check,
    summarize_repeats,
)
from bench.r8_20261231_fair_budget_live_ol.run_r8_fair_budget_live_ol import (
    _promote_static_fixed_budget,
    _total_df_events,
    load_or_extract_tenants,
)
from bench.r9_20261231_async_rebalance.async_rebalance_store import AsyncRebalanceSnapshotStore
from bench.run_v2_paper_suite import percentile

POLICIES = (
    "static_budget_15",
    "sync_win",
    "r12_native_win",
    "r13_native_opt_win",
    "r14_safe_win",
    "r15_compact_win",
    "r15_compact_exp",
)

R15_TRACKS = (
    ("abrupt_retain_agg_2k", "abrupt", "retain_agg", 2000.0, "Abrupt / \\texttt{retain\\_agg} (2k/s)"),
    ("abrupt_retain_agg_4k", "abrupt", "retain_agg", 4000.0, "Abrupt / \\texttt{retain\\_agg} (4k/s)"),
    ("abrupt_purge_all_2k", "abrupt", "purge_all", 2000.0, "Abrupt / \\texttt{purge\\_all} (2k/s)"),
    ("abrupt_purge_all_1k", "abrupt", "purge_all", 1000.0, "Abrupt / \\texttt{purge\\_all} (1k/s)"),
)


def execute_policy_r15(
    workload: Dict[str, Any],
    policy: str,
    target_rate_ops_s: float,
    rebalance_points: Tuple[int, ...],
    worker_cpus: Optional[List[int]] = None,
) -> Dict[str, Any]:
    tenants = workload["tenants"]
    is_sync = policy == "sync_win"
    is_r12 = policy == "r12_native_win"
    is_r13 = policy == "r13_native_opt_win"
    is_r14 = policy == "r14_safe_win"
    is_r15 = policy in ("r15_compact_win", "r15_compact_exp")
    is_async = is_r12 or is_r13 or is_r14 or is_r15

    q: "queue.Queue[Optional[Tuple[Dict[str, Any], float, float]]]" = queue.Queue()

    if is_r12:
        build_and_load_native_lib().clsm_native_reset_peak_bytes()
    elif is_r13:
        build_and_load_native_v2_lib().clsm2_native_reset_peak_bytes()
    elif is_r14:
        build_and_load_native_v3_lib().clsm3_reset_peak_bytes()
    elif is_r15:
        build_and_load_native_v4_lib().clsm4_reset_peak_bytes()

    if policy == "static_budget_15":
        store: Any = AsyncRebalanceSnapshotStore(
            telemetry_mode="cumulative", df_promote_threshold=10**9, adaptive_budget_events=0
        )
    elif policy == "sync_win":
        store = AsyncRebalanceSnapshotStore(
            telemetry_mode="sliding_window", window_size=WINDOW_SIZE_PER_TENANT,
            df_promote_threshold=10**9, adaptive_budget_events=0,
        )
    elif policy == "r12_native_win":
        store = NativeAsyncRebalanceStore(
            worker_cpus=worker_cpus, fg_queue_depth_fn=q.qsize,
            telemetry_mode="sliding_window", window_size=WINDOW_SIZE_PER_TENANT,
            df_promote_threshold=10**9, adaptive_budget_events=0,
        )
    elif policy == "r13_native_opt_win":
        store = NativeFastAsyncRebalanceStore(
            worker_cpus=worker_cpus, fg_queue_depth_fn=q.qsize,
            telemetry_mode="sliding_window", window_size=WINDOW_SIZE_PER_TENANT,
            df_promote_threshold=10**9, adaptive_budget_events=0,
        )
    elif policy == "r14_safe_win":
        store = NativeSafeAsyncRebalanceStore(
            worker_cpus=worker_cpus, fg_queue_depth_fn=q.qsize,
            telemetry_mode="sliding_window", window_size=WINDOW_SIZE_PER_TENANT,
            df_promote_threshold=10**9, adaptive_budget_events=0,
        )
    elif policy == "r15_compact_win":
        store = NativeCompactAsyncRebalanceStore(
            worker_cpus=worker_cpus, fg_queue_depth_fn=q.qsize,
            telemetry_mode="sliding_window", window_size=WINDOW_SIZE_PER_TENANT,
            df_promote_threshold=10**9, adaptive_budget_events=0,
        )
    elif policy == "r15_compact_exp":
        store = NativeCompactAsyncRebalanceStore(
            worker_cpus=worker_cpus, fg_queue_depth_fn=q.qsize,
            telemetry_mode="exp_decay", half_life=HALF_LIFE_PER_TENANT,
            df_promote_threshold=10**9, adaptive_budget_events=0,
        )
    else:
        raise ValueError(f"Unknown policy: {policy}")

    try:
        t_pre0 = time.perf_counter()
        for op in workload["preload_ops"]:
            ev = store.write(
                op["tenant"], op["entity_key"], op["text"],
                valid_from=op["valid_from"], valid_to=op["valid_to"], tx_time=op["tx_time"],
            )
            assert ev.eid == op["expected_eid"]
        if is_r13 or is_r14 or is_r15:
            store.flush_mirror(tenants)
        preload_ms = (time.perf_counter() - t_pre0) * 1000.0

        _, _, tot_pre_ev, _ = _total_df_events(store, tenants)
        budget_per_tenant = max(1, int((tot_pre_ev / max(1, len(tenants))) * 0.15))
        store.adaptive_budget_events = budget_per_tenant
        budget_violations = 0
        if policy == "static_budget_15":
            budget_violations += _promote_static_fixed_budget(store, tenants, budget_per_tenant)

        for tid in tenants:
            store.recall(tid, "user assistant", top_k=5)
            store.recall(tid, "user assistant", top_k=5, as_of_valid=10.0, as_of_tx=10.0)
            store.reset_telemetry(tid)

        scale = 2000.0 / target_rate_ops_s
        online_ops = workload["online_ops"]
        sched_offsets_s = [(op["t_arr_ms"] * scale) / 1000.0 for op in online_ops]

        per_op_records: List[Dict[str, Any]] = []
        query_outputs: Dict[int, Any] = {}
        phase_df_snapshots: Dict[str, Dict[str, float]] = {}
        phase_completed: Dict[str, int] = {}
        erased_sentinels: List[Tuple[str, str]] = []
        errors: List[str] = []
        fg_reb_total_ms = 0.0
        sync_rebalances_completed = 0

        reb_set = set(rebalance_points)
        ops_per_phase = workload["ops_per_phase"]
        phase_ends = {
            ops_per_phase - 1: "phase1_end",
            2 * ops_per_phase - 1: "phase2_end",
            3 * ops_per_phase - 1: "phase3_end",
        }

        gc.collect()
        t0_live = time.perf_counter()

        def producer() -> None:
            try:
                for op, off_s in zip(online_ops, sched_offsets_s):
                    target_t = t0_live + off_s
                    while True:
                        rem = target_t - time.perf_counter()
                        if rem <= 0.0:
                            break
                        if rem > 0.0004:
                            time.sleep(rem - 0.0002)
                    t_enq = time.perf_counter()
                    q.put((op, target_t, t_enq))
            except Exception as exc:
                errors.append(f"producer: {exc!r}")
            finally:
                q.put(None)

        prod_thread = threading.Thread(target=producer, daemon=True)
        prod_thread.start()

        while True:
            item = q.get()
            if item is None:
                break
            op, t_sched, t_enq = item
            t_start = time.perf_counter()
            oidx = op["op_idx"]

            reb_ms = 0.0
            if oidx in reb_set:
                if is_sync:
                    tr0 = time.perf_counter()
                    with store._lock:
                        for tid in tenants:
                            res = store.rebalance_adaptive_index(tid, budget_events=budget_per_tenant)
                            sync_rebalances_completed += 1
                            if int(res.get("events_used", 0)) > budget_per_tenant:
                                budget_violations += 1
                    reb_ms = (time.perf_counter() - tr0) * 1000.0
                    fg_reb_total_ms += reb_ms
                elif is_async:
                    tr0 = time.perf_counter()
                    store.schedule_async_rebalance(tenants, budget_events=budget_per_tenant)
                    reb_ms = (time.perf_counter() - tr0) * 1000.0
                    fg_reb_total_ms += reb_ms

            kind = op["op"]
            tid = op["tenant"]
            top0 = time.perf_counter()
            if kind == "recall_head":
                res = store.recall(tid, op["query"], top_k=10)
                op_ms = (time.perf_counter() - top0) * 1000.0
                query_outputs[oidx] = [(ev.eid, sc) for ev, sc in res]
            elif kind == "recall_hist":
                res = store.recall(tid, op["query"], top_k=10, as_of_valid=op["v_q"], as_of_tx=op["t_q"])
                op_ms = (time.perf_counter() - top0) * 1000.0
                query_outputs[oidx] = [(ev.eid, sc) for ev, sc in res]
            elif kind == "snapshot_stats":
                n_v, avgdl_v, dfs_v = store.snapshot_stats(tid, op["terms"], op["v_q"], op["t_q"])
                op_ms = (time.perf_counter() - top0) * 1000.0
                query_outputs[oidx] = (n_v, avgdl_v, dict(dfs_v))
            elif kind == "write":
                ev = store.write(
                    tid, op["entity_key"], op["text"],
                    valid_from=op["valid_from"], valid_to=op["valid_to"], tx_time=op["tx_time"],
                )
                op_ms = (time.perf_counter() - top0) * 1000.0
                assert ev.eid == op["expected_eid"]
            elif kind == "erase":
                store.erase(tid, op["eid"], mode=op["mode"])
                op_ms = (time.perf_counter() - top0) * 1000.0
                if op.get("sentinel"):
                    erased_sentinels.append((tid, op["sentinel"]))

            t_done = time.perf_counter()
            per_op_records.append({
                "op_idx": oidx,
                "phase": op["phase"],
                "op": kind,
                "prod_lag_ms": round(max(0.0, (t_enq - t_sched) * 1000.0), 4),
                "q_wait_ms": round(max(0.0, (t_start - t_sched) * 1000.0), 4),
                "op_ms": round(op_ms, 4),
                "reb_ms": round(reb_ms, 4),
                "e2e_ms": round(max(0.0, (t_done - t_sched) * 1000.0), 4),
            })

            if oidx in phase_ends:
                pname = phase_ends[oidx]
                with store._lock:
                    phase_completed[pname] = sync_rebalances_completed if is_sync else int(store.async_stats["completed"])
                    prom_a = prom_b = tot_a = tot_b = 0
                    for t_k in tenants:
                        promoted = set(store._stat_DF[t_k].keys())
                        if sum(idx.live_event_count() for idx in store._stat_DF[t_k].values()) > budget_per_tenant:
                            budget_violations += 1
                        ha = set(workload["hot_sets"][t_k]["A"])
                        hb = set(workload["hot_sets"][t_k]["B"])
                        tot_a += len(ha)
                        tot_b += len(hb)
                        prom_a += len(promoted & ha)
                        prom_b += len(promoted & hb)
                    phase_df_snapshots[pname] = {
                        "hot_a_cov_pct": round(100.0 * prom_a / max(1, tot_a), 2),
                        "hot_b_cov_pct": round(100.0 * prom_b / max(1, tot_b), 2),
                    }

        prod_thread.join(timeout=10.0)
        wall_online_ms = (time.perf_counter() - t0_live) * 1000.0
        drain_ms = store.drain_async_rebalances(timeout_s=30.0) if is_async else 0.0
        if is_r14 or is_r15:
            store.flush_mirror(tenants)
        if is_r15:
            store.gc_tombstones(tenants)

        sentinel_leaks = 0
        for tid_s, sent in erased_sentinels:
            if store.recall(tid_s, sent, top_k=5):
                sentinel_leaks += 1
            if store.recall(tid_s, sent, top_k=5, as_of_valid=1e9, as_of_tx=1e9):
                sentinel_leaks += 1

        with store._lock:
            for t_k in tenants:
                if sum(idx.live_event_count() for idx in store._stat_DF[t_k].values()) > budget_per_tenant:
                    budget_violations += 1

        df_ev, _, tot_ev, _ = _total_df_events(store, tenants)
        rss_mib = _rss_mib_self()
        ast = dict(store.async_stats)
        lags = list(ast.get("install_lags_ms", []))

        stats_peak_kib = mirror_peak_kib = snap_peak_kib = nat_peak_kib = 0.0
        final_tombstones = 0
        if is_r12 or is_r13:
            nm = store.native_memory_stats()
            nat_peak_kib = round(nm["peak_native_bytes"] / 1024.0, 2)
        elif is_r14 or is_r15:
            nm = store.native_memory_stats()
            stats_peak_kib = round(nm["stats_peak_bytes"] / 1024.0, 2)
            mirror_peak_kib = round(nm["mirror_peak_bytes"] / 1024.0, 2)
            snap_peak_kib = round(nm["snap_peak_bytes"] / 1024.0, 2)
            nat_peak_kib = round(nm["peak_native_bytes"] / 1024.0, 2)
            if is_r15:
                final_tombstones = sum(store.mirror_stats(t_k)["tombstones"] for t_k in tenants)

        if is_async:
            if ast.get("max_live_events_observed", 0) > budget_per_tenant:
                budget_violations += 1
            if ast.get("native_peak_transient_events", 0) > budget_per_tenant:
                budget_violations += 1

        e2e_all = [r["e2e_ms"] for r in per_op_records]
        op_all = [r["op_ms"] for r in per_op_records]
        w_ops = [r["op_ms"] for r in per_op_records if r["op"] in ("write", "erase")]

        return {
            "policy": policy,
            "preload_ms": round(preload_ms, 2),
            "wall_online_ms": round(wall_online_ms, 2),
            "achieved_rate_ops_s": round(len(online_ops) / max(1e-6, wall_online_ms / 1000.0), 1),
            "e2e_p50_ms": round(percentile(e2e_all, 50.0), 4),
            "e2e_p99_ms": round(percentile(e2e_all, 99.0), 4),
            "op_p50_ms": round(percentile(op_all, 50.0), 4),
            "update_p50_ms": round(percentile(w_ops, 50.0), 4) if w_ops else 0.0,
            "fg_reb_total_ms": round(fg_reb_total_ms, 3),
            "drain_ms": round(drain_ms, 3),
            "sync_rebalances_completed": sync_rebalances_completed,
            "bg_scheduled": int(ast.get("scheduled", 0)),
            "bg_completed": int(ast.get("completed", 0)),
            "bg_completed_p3": int(phase_completed.get("phase3_end", 0)),
            "bg_snap_lock_ms": round(float(ast.get("snap_lock_ms", 0.0)), 3),
            "bg_worker_wall_ms": round(float(ast.get("worker_wall_ms", 0.0)), 3),
            "bg_commit_lock_ms": round(float(ast.get("commit_lock_ms", 0.0)), 3),
            "bg_install_lag_max_ms": round(max(lags), 3) if lags else 0.0,
            "orphan_terms_scrubbed": int(ast.get("orphan_terms_scrubbed", 0)),
            "mirror_postings_scrubbed": int(ast.get("mirror_postings_scrubbed", 0)),
            "tombstones_compacted": int(ast.get("tombstones_compacted", 0)),
            "term_slots_reused": int(ast.get("term_slots_reused", 0)),
            "final_mirror_tombstones": int(final_tombstones),
            "stats_peak_kib": stats_peak_kib,
            "mirror_peak_kib": mirror_peak_kib,
            "snap_peak_kib": snap_peak_kib,
            "native_peak_kib": nat_peak_kib,
            "df_bit_pct": round(100.0 * df_ev / max(1, tot_ev), 2),
            "budget_violations": int(budget_violations),
            "sentinel_checks": len(erased_sentinels) * 2,
            "sentinel_leaks": int(sentinel_leaks),
            "errors": errors,
            "total_rss_mib": rss_mib,
            "phase_df": phase_df_snapshots,
            "query_outputs": query_outputs,
            "per_op_records": per_op_records,
        }
    finally:
        store.shutdown_async(drain=True)
        store._stat_DF.clear()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="8001,8002,8003,8004,8005")
    parser.add_argument("--fg-cpus", type=str, default="0,1")
    parser.add_argument("--worker-cpus", type=str, default="2")
    parser.add_argument("--subset-json", type=str, default="")
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    fg_cpus = [int(x.strip()) for x in args.fg_cpus.split(",") if x.strip()]
    worker_cpus = [int(x.strip()) for x in args.worker_cpus.split(",") if x.strip()]
    if hasattr(os, "sched_setaffinity") and fg_cpus:
        try:
            os.sched_setaffinity(0, set(fg_cpus))
        except Exception as exc:
            print(f"WARN: sched_setaffinity failed: {exc}")

    build_and_load_native_lib(force_rebuild=True)
    build_and_load_native_v2_lib(force_rebuild=True)
    build_and_load_native_v3_lib(force_rebuild=True)
    build_and_load_native_v4_lib(force_rebuild=True)

    arch = platform.machine()
    subset_path = Path(args.subset_json) if args.subset_json else None
    tenants, tenant_turns, tenant_vocab = load_or_extract_tenants(subset_json=subset_path)
    ops_per_phase = 500
    rebalance_points = (max(1, ops_per_phase // 5), ops_per_phase + (ops_per_phase // 2), 2 * ops_per_phase)

    out_per_op_path = OUT_DIR / f"r15_study_{arch}_per_op.jsonl.gz"
    out_json_path = OUT_DIR / f"r15_study_{arch}_results.json"

    all_tracks: Dict[str, Any] = {}
    tot_pw = tot_pw_mis = tot_ora = tot_ora_mis = 0
    max_ora_diff = 0.0
    tot_sent = tot_sent_leaks = tot_bud_viol = tot_err = 0

    t_all0 = time.perf_counter()
    with gzip.open(out_per_op_path, "wt", encoding="utf-8") as gz_fp:
        for track_id, shift_mode, erase_mode, rate_ops_s, label_tex in R15_TRACKS:
            print(f"\n=== [{arch}] Track: {track_id} (rate={rate_ops_s:.0f} ops/s) ===", flush=True)
            seed_rows: List[Dict[str, Any]] = []
            for s_idx, seed in enumerate(seeds):
                wl = build_longmemeval_stream(
                    seed=seed, tenants=tenants, tenant_turns=tenant_turns,
                    tenant_vocab=tenant_vocab, drift_mode=shift_mode,
                    erasure_mode=erase_mode, ops_per_phase=ops_per_phase,
                )
                rot = s_idx % len(POLICIES)
                order = POLICIES[rot:] + POLICIES[:rot]
                pol_res: Dict[str, Dict[str, Any]] = {}
                for pol in order:
                    res = execute_policy_r15(
                        wl, policy=pol, target_rate_ops_s=rate_ops_s,
                        rebalance_points=rebalance_points, worker_cpus=worker_cpus,
                    )
                    pol_res[pol] = res
                    tot_sent += res["sentinel_checks"]
                    tot_sent_leaks += res["sentinel_leaks"]
                    tot_bud_viol += res["budget_violations"]
                    tot_err += len(res["errors"])
                    for rec in res["per_op_records"]:
                        gz_fp.write(json.dumps({"track": track_id, "seed": seed, "policy": pol, **rec}) + "\n")

                ref_q = pol_res["static_budget_15"]["query_outputs"]
                for pol in POLICIES:
                    if pol == "static_budget_15":
                        continue
                    cand_q = pol_res[pol]["query_outputs"]
                    for oidx, exp_val in ref_q.items():
                        tot_pw += 1
                        if cand_q.get(oidx) != exp_val:
                            tot_pw_mis += 1

                ora = run_isolated_oracle_check(wl, pol_res["r15_compact_win"]["query_outputs"], oracle_stride=5)
                tot_ora += int(ora["checked_hist_recall"]) + int(ora["checked_stats"])
                tot_ora_mis += int(ora["mismatches"])
                max_ora_diff = max(max_ora_diff, float(ora["max_score_diff"]))

                compact = {pol: {k: v for k, v in r.items() if k not in ("query_outputs", "per_op_records")} for pol, r in pol_res.items()}
                print(
                    f"  seed={seed} | E2E P99 (ms): "
                    f"Stat={compact['static_budget_15']['e2e_p99_ms']:.2f} "
                    f"Sync={compact['sync_win']['e2e_p99_ms']:.2f} "
                    f"R13={compact['r13_native_opt_win']['e2e_p99_ms']:.2f} "
                    f"R14={compact['r14_safe_win']['e2e_p99_ms']:.2f} "
                    f"R15W={compact['r15_compact_win']['e2e_p99_ms']:.2f} "
                    f"R15E={compact['r15_compact_exp']['e2e_p99_ms']:.2f} | "
                    f"updP50: R14={compact['r14_safe_win']['update_p50_ms']:.3f} R15={compact['r15_compact_win']['update_p50_ms']:.3f} "
                    f"HotB={compact['r15_compact_win']['phase_df']['phase3_end']['hot_b_cov_pct']:.1f}%",
                    flush=True,
                )
                seed_rows.append({"seed": seed, "order": list(order), "policies": compact})

            agg: Dict[str, Any] = {}
            for pol in POLICIES:
                rp = [sr["policies"][pol] for sr in seed_rows]
                agg[pol] = {
                    "e2e_p50_ms": summarize_repeats([r["e2e_p50_ms"] for r in rp]),
                    "e2e_p99_ms": summarize_repeats([r["e2e_p99_ms"] for r in rp]),
                    "update_p50_ms": summarize_repeats([r["update_p50_ms"] for r in rp]),
                    "achieved_rate_ops_s": summarize_repeats([r["achieved_rate_ops_s"] for r in rp]),
                    "fg_reb_total_ms": summarize_repeats([r["fg_reb_total_ms"] for r in rp]),
                    "drain_ms": summarize_repeats([r["drain_ms"] for r in rp]),
                    "bg_snap_lock_ms": summarize_repeats([r["bg_snap_lock_ms"] for r in rp]),
                    "bg_worker_wall_ms": summarize_repeats([r["bg_worker_wall_ms"] for r in rp]),
                    "bg_commit_lock_ms": summarize_repeats([r["bg_commit_lock_ms"] for r in rp]),
                    "bg_install_lag_max_ms": summarize_repeats([r["bg_install_lag_max_ms"] for r in rp]),
                    "hot_b_p3_pct": summarize_repeats([r["phase_df"]["phase3_end"]["hot_b_cov_pct"] for r in rp]),
                    "total_rss_mib": summarize_repeats([r["total_rss_mib"] for r in rp]),
                    "stats_peak_kib": summarize_repeats([r["stats_peak_kib"] for r in rp]),
                    "mirror_peak_kib": summarize_repeats([r["mirror_peak_kib"] for r in rp]),
                    "snap_peak_kib": summarize_repeats([r["snap_peak_kib"] for r in rp]),
                    "native_peak_kib": summarize_repeats([r["native_peak_kib"] for r in rp]),
                    "sync_rebalances_sum": sum(r["sync_rebalances_completed"] for r in rp),
                    "bg_scheduled_sum": sum(r["bg_scheduled"] for r in rp),
                    "bg_completed_p3_sum": sum(r["bg_completed_p3"] for r in rp),
                    "orphan_terms_scrubbed_sum": sum(r["orphan_terms_scrubbed"] for r in rp),
                    "mirror_postings_scrubbed_sum": sum(r["mirror_postings_scrubbed"] for r in rp),
                    "tombstones_compacted_sum": sum(r["tombstones_compacted"] for r in rp),
                    "term_slots_reused_sum": sum(r["term_slots_reused"] for r in rp),
                    "final_mirror_tombstones_sum": sum(r["final_mirror_tombstones"] for r in rp),
                }

            paired = {
                "r15_win_vs_r14_e2e_p99": paired_diff_summary(
                    [sr["policies"]["r15_compact_win"]["e2e_p99_ms"] for sr in seed_rows],
                    [sr["policies"]["r14_safe_win"]["e2e_p99_ms"] for sr in seed_rows],
                ),
                "r15_win_vs_r13_e2e_p99": paired_diff_summary(
                    [sr["policies"]["r15_compact_win"]["e2e_p99_ms"] for sr in seed_rows],
                    [sr["policies"]["r13_native_opt_win"]["e2e_p99_ms"] for sr in seed_rows],
                ),
                "r15_win_vs_sync_e2e_p99": paired_diff_summary(
                    [sr["policies"]["r15_compact_win"]["e2e_p99_ms"] for sr in seed_rows],
                    [sr["policies"]["sync_win"]["e2e_p99_ms"] for sr in seed_rows],
                ),
                "r15_win_vs_static_e2e_p99": paired_diff_summary(
                    [sr["policies"]["r15_compact_win"]["e2e_p99_ms"] for sr in seed_rows],
                    [sr["policies"]["static_budget_15"]["e2e_p99_ms"] for sr in seed_rows],
                ),
            }
            all_tracks[track_id] = {
                "label_tex": label_tex,
                "target_rate_ops_s": rate_ops_s,
                "seeds": seed_rows,
                "summary": agg,
                "paired_diffs": paired,
            }

    payload = {
        "meta": {
            "platform": platform.platform(),
            "machine": arch,
            "python": sys.version.split()[0],
            "fg_cpus": fg_cpus,
            "worker_cpus": worker_cpus,
            "loadavg_end": os.getloadavg() if hasattr(os, "getloadavg") else None,
            "seeds": seeds,
            "policies": list(POLICIES),
            "total_wall_s": round(time.perf_counter() - t_all0, 2),
        },
        "exactness": {
            "pairwise_checks": tot_pw,
            "pairwise_mismatches": tot_pw_mis,
            "oracle_checks": tot_ora,
            "oracle_mismatches": tot_ora_mis,
            "max_oracle_score_diff": max_ora_diff,
            "sentinel_checks": tot_sent,
            "sentinel_leaks": tot_sent_leaks,
            "budget_violations": tot_bud_viol,
            "runtime_errors": tot_err,
        },
        "tracks": all_tracks,
    }
    out_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nDONE R15 [{arch}] 5-seed study in {payload['meta']['total_wall_s']}s -> {out_json_path}", flush=True)
    print("EXACTNESS:", json.dumps(payload["exactness"]), flush=True)


if __name__ == "__main__":
    main()
