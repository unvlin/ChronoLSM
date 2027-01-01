#!/usr/bin/env python3
"""Round 12 Native C++17 GIL-Free Background Async Rebalancing Study (x86_64 Linux).

Matched-seed, equal-budget (15% live-BIT cap) comparison of 6 counterbalanced policies
on real LongMemEval-S (10 tenants, 5,177-turn pool, 2,841 preloaded + 1,500 online ops)
across 5 seeds (8001..8005) and 4 tracks (1k/s, 2k/s, 4k/s):
  1. `static_budget_15`  (0 rebalances, 15% cap)
  2. `sync_win`          (synchronous Sliding-Window W=20, 15% cap)
  3. `thread_win`        (R9 Python thread-backed async Win)
  4. `proc_fgaware_win`  (R11 coalescing foreground-aware MP-Win)
  5. `native_win`        (R12 C++17 GIL-free native Win, zero pickle)
  6. `native_exp`        (R12 C++17 GIL-free native Exp, zero pickle)

Reports true scheduled wall-clock open-loop E2E P50/P99 + 95% CIs, producer lag,
completed/in-trace jobs, Hot-B coverage, install lag, snap/IPC/worker/commit/drain
breakdown, actual parent+worker RSS, native heap bytes, CPU time, and 100% oracle/
pairwise/sentinel/budget exactness.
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
from bench.r11_20261231_fg_aware_mp.fg_aware_mp_store import FGAwareMPAsyncStore
from bench.r11_20261231_fg_aware_mp.run_r11_fg_aware_study import (
    FROZEN_FG_Q_THRESH,
    FROZEN_MAX_DEFER_MS,
    FROZEN_STAGGER_MS,
)
from bench.r12_20261231_native_async_rebalance.native_async_store import (
    NativeAsyncRebalanceStore,
    build_and_load_native_lib,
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
    aggregate_seed_metrics,
    load_or_extract_tenants,
)
from bench.r9_20261231_async_rebalance.async_rebalance_store import AsyncRebalanceSnapshotStore
from bench.run_v2_paper_suite import percentile

POLICIES = (
    "static_budget_15",
    "sync_win",
    "thread_win",
    "proc_fgaware_win",
    "native_win",
    "native_exp",
)

R12_TRACKS = (
    ("abrupt_retain_agg_2k", "abrupt", "retain_agg", 2000.0, "Abrupt / \\texttt{retain\\_agg} (2k/s)"),
    ("abrupt_purge_all_2k", "abrupt", "purge_all", 2000.0, "Abrupt / \\texttt{purge\\_all} (2k/s)"),
    ("abrupt_purge_all_1k", "abrupt", "purge_all", 1000.0, "Abrupt / \\texttt{purge\\_all} (1k/s)"),
    ("abrupt_retain_agg_4k", "abrupt", "retain_agg", 4000.0, "Abrupt / \\texttt{retain\\_agg} (4k/s)"),
)


def execute_policy_live_r12(
    workload: Dict[str, Any],
    policy: str,
    target_rate_ops_s: float,
    rebalance_points: Tuple[int, ...],
    worker_cpus: Optional[List[int]] = None,
) -> Dict[str, Any]:
    tenants = workload["tenants"]
    is_sync = policy == "sync_win"
    is_async = policy in ("thread_win", "proc_fgaware_win", "native_win", "native_exp")
    is_native = policy in ("native_win", "native_exp")

    q: "queue.Queue[Optional[Tuple[Dict[str, Any], float, float]]]" = queue.Queue()

    lib = None
    if is_native:
        lib = build_and_load_native_lib()
        lib.clsm_native_reset_peak_bytes()

    if policy == "static_budget_15":
        store: Any = AsyncRebalanceSnapshotStore(
            telemetry_mode="cumulative", df_promote_threshold=10**9, adaptive_budget_events=0
        )
    elif policy == "sync_win":
        store = AsyncRebalanceSnapshotStore(
            telemetry_mode="sliding_window", window_size=WINDOW_SIZE_PER_TENANT,
            df_promote_threshold=10**9, adaptive_budget_events=0,
        )
    elif policy == "thread_win":
        store = AsyncRebalanceSnapshotStore(
            bg_pace_ms=2.0,
            telemetry_mode="sliding_window", window_size=WINDOW_SIZE_PER_TENANT,
            df_promote_threshold=10**9, adaptive_budget_events=0,
        )
    elif policy == "proc_fgaware_win":
        store = FGAwareMPAsyncStore(
            fg_queue_depth_fn=q.qsize,
            fg_q_thresh=FROZEN_FG_Q_THRESH,
            stagger_ms=FROZEN_STAGGER_MS,
            max_defer_ms=FROZEN_MAX_DEFER_MS,
            worker_cpus=worker_cpus,
            telemetry_mode="sliding_window", window_size=WINDOW_SIZE_PER_TENANT,
            df_promote_threshold=10**9, adaptive_budget_events=0,
        )
    elif policy == "native_win":
        store = NativeAsyncRebalanceStore(
            worker_cpus=worker_cpus,
            fg_queue_depth_fn=q.qsize,
            telemetry_mode="sliding_window", window_size=WINDOW_SIZE_PER_TENANT,
            df_promote_threshold=10**9, adaptive_budget_events=0,
        )
    elif policy == "native_exp":
        store = NativeAsyncRebalanceStore(
            worker_cpus=worker_cpus,
            fg_queue_depth_fn=q.qsize,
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
                    for tid in tenants:
                        res = store.rebalance_adaptive_index(tid, budget_events=budget_per_tenant)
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
            else:
                raise ValueError(f"Unknown op: {kind}")

            t_done = time.perf_counter()
            prod_lag_ms = max(0.0, (t_enq - t_sched) * 1000.0)
            q_wait_ms = max(0.0, (t_start - t_sched) * 1000.0)
            e2e_ms = max(0.0, (t_done - t_sched) * 1000.0)

            per_op_records.append({
                "op_idx": oidx,
                "phase": op["phase"],
                "op": kind,
                "t_arr_ms": round(op["t_arr_ms"] * scale, 4),
                "prod_lag_ms": round(prod_lag_ms, 4),
                "q_wait_ms": round(q_wait_ms, 4),
                "op_ms": round(op_ms, 4),
                "reb_ms": round(reb_ms, 4),
                "e2e_ms": round(e2e_ms, 4),
            })

            if oidx in phase_ends:
                pname = phase_ends[oidx]
                with store._lock:
                    phase_completed[pname] = int(store.async_stats["completed"])
                    prom_a = prom_b = tot_a = tot_b = 0
                    for t_k in tenants:
                        promoted = set(store._stat_DF[t_k].keys())
                        cur_ev = sum(idx.live_event_count() for idx in store._stat_DF[t_k].values())
                        if cur_ev > budget_per_tenant:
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

        sentinel_leaks = 0
        for tid_s, sent in erased_sentinels:
            if store.recall(tid_s, sent, top_k=5):
                sentinel_leaks += 1
            if store.recall(tid_s, sent, top_k=5, as_of_valid=1e9, as_of_tx=1e9):
                sentinel_leaks += 1

        # Verify budget post-drain as well
        with store._lock:
            for t_k in tenants:
                cur_ev = sum(idx.live_event_count() for idx in store._stat_DF[t_k].values())
                if cur_ev > budget_per_tenant:
                    budget_violations += 1

        df_ev, _, tot_ev, n_prom = _total_df_events(store, tenants)
        df_pct = 100.0 * df_ev / max(1, tot_ev)
        parent_rss_mib = _rss_mib_self()
        worker_rss_mib = float(store.async_stats.get("worker_peak_rss_mib", 0.0))
        total_rss_mib = round(parent_rss_mib + worker_rss_mib, 2)
        ast = dict(store.async_stats)
        lags = list(ast.get("install_lags_ms", []))

        nat_live_kib = 0.0
        nat_peak_kib = 0.0
        if is_native:
            nm = store.native_memory_stats()
            nat_live_kib = round(nm["live_native_bytes"] / 1024.0, 2)
            nat_peak_kib = round(nm["peak_native_bytes"] / 1024.0, 2)
            if ast.get("max_live_events_observed", 0) > budget_per_tenant:
                budget_violations += 1
            if ast.get("native_peak_transient_events", 0) > budget_per_tenant:
                budget_violations += 1

        e2e_all = [r["e2e_ms"] for r in per_op_records]
        op_all = [r["op_ms"] for r in per_op_records]
        prod_all = [r["prod_lag_ms"] for r in per_op_records]
        qwait_all = [r["q_wait_ms"] for r in per_op_records]
        p3_e2e = [r["e2e_ms"] for r in per_op_records if r["phase"] == 3]

        return {
            "policy": policy,
            "preload_ms": round(preload_ms, 2),
            "wall_online_ms": round(wall_online_ms, 2),
            "achieved_rate_ops_s": round(len(online_ops) / max(1e-6, wall_online_ms / 1000.0), 1),
            "e2e_p50_ms": round(percentile(e2e_all, 50.0), 4),
            "e2e_p99_ms": round(percentile(e2e_all, 99.0), 4),
            "p3_e2e_p99_ms": round(percentile(p3_e2e, 99.0), 4),
            "op_p50_ms": round(percentile(op_all, 50.0), 4),
            "op_p99_ms": round(percentile(op_all, 99.0), 4),
            "qwait_p99_ms": round(percentile(qwait_all, 99.0), 4),
            "prod_lag_p99_ms": round(percentile(prod_all, 99.0), 4),
            "fg_reb_total_ms": round(fg_reb_total_ms, 3),
            "drain_ms": round(drain_ms, 3),
            "bg_scheduled": int(ast.get("scheduled", 0)),
            "bg_completed": int(ast.get("completed", 0)),
            "bg_completed_p1": int(phase_completed.get("phase1_end", 0)),
            "bg_completed_p2": int(phase_completed.get("phase2_end", 0)),
            "bg_completed_p3": int(phase_completed.get("phase3_end", 0)),
            "bg_stale_rejected": int(ast.get("stale_rejected", 0)),
            "bg_retried": int(ast.get("retried", 0)),
            "bg_cancelled": int(ast.get("cancelled", 0)),
            "bg_coalesced_dedups": int(ast.get("coalesced_dedups", 0)),
            "bg_snap_lock_ms": round(float(ast.get("snap_lock_ms", 0.0)), 3),
            "bg_ipc_ms": round(float(ast.get("ipc_send_ms", 0.0)) + float(ast.get("ipc_recv_ms", 0.0)), 3),
            "bg_worker_wall_ms": round(float(ast.get("worker_wall_ms", ast.get("bg_wall_ms", 0.0))), 3),
            "bg_worker_cpu_ms": round(float(ast.get("worker_cpu_ms", ast.get("bg_cpu_ms", 0.0))), 3),
            "bg_commit_lock_ms": round(float(ast.get("commit_lock_ms", 0.0)), 3),
            "bg_install_lag_p50_ms": round(percentile(lags, 50.0), 3) if lags else 0.0,
            "bg_install_lag_max_ms": round(max(lags), 3) if lags else 0.0,
            "native_live_kib": nat_live_kib,
            "native_peak_kib": nat_peak_kib,
            "native_peak_transient_events": int(ast.get("native_peak_transient_events", 0)),
            "df_bit_events": int(df_ev),
            "total_df_events": int(tot_ev),
            "df_bit_pct": round(df_pct, 2),
            "promoted_terms_final": int(n_prom),
            "budget_per_tenant": int(budget_per_tenant),
            "budget_violations": int(budget_violations),
            "sentinel_checks": len(erased_sentinels) * 2,
            "sentinel_leaks": int(sentinel_leaks),
            "errors": errors,
            "parent_rss_mib": parent_rss_mib,
            "worker_rss_mib": worker_rss_mib,
            "total_rss_mib": total_rss_mib,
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
    parser.add_argument("--subset-json", type=str, default=str(ROOT / "bench/r8_20261231_fair_budget_live_ol/longmemeval_10tenant_subset.json"))
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    fg_cpus = [int(x.strip()) for x in args.fg_cpus.split(",") if x.strip()]
    worker_cpus = [int(x.strip()) for x in args.worker_cpus.split(",") if x.strip()]

    if hasattr(os, "sched_setaffinity") and fg_cpus:
        try:
            os.sched_setaffinity(0, set(fg_cpus))
        except Exception as exc:
            print(f"WARN: sched_setaffinity failed: {exc}")

    # Pre-compile native library before timing
    build_and_load_native_lib(force_rebuild=True)

    subset_path = Path(args.subset_json) if args.subset_json else None
    tenants, tenant_turns, tenant_vocab = load_or_extract_tenants(subset_json=subset_path)
    ops_per_phase = 500
    rebalance_points = (max(1, ops_per_phase // 5), ops_per_phase + (ops_per_phase // 2), 2 * ops_per_phase)

    out_per_op_path = OUT_DIR / "r12_native_per_op.jsonl.gz"
    out_json_path = OUT_DIR / "r12_native_results.json"

    all_tracks: Dict[str, Any] = {}
    tot_pairwise = 0
    tot_pairwise_mismatches = 0
    tot_oracle_checks = 0
    tot_oracle_mismatches = 0
    max_oracle_score_diff = 0.0
    tot_sentinels = 0
    tot_sentinel_leaks = 0
    tot_budget_violations = 0
    tot_errors = 0

    t_all0 = time.perf_counter()
    with gzip.open(out_per_op_path, "wt", encoding="utf-8") as gz_fp:
        for track_id, shift_mode, erase_mode, rate_ops_s, label_tex in R12_TRACKS:
            print(f"\n=== Track: {track_id} (rate={rate_ops_s:.0f} ops/s, erase={erase_mode}) ===", flush=True)
            seed_rows: List[Dict[str, Any]] = []
            for s_idx, seed in enumerate(seeds):
                wl = build_longmemeval_stream(
                    seed=seed, tenants=tenants, tenant_turns=tenant_turns,
                    tenant_vocab=tenant_vocab, drift_mode=shift_mode,
                    erasure_mode=erase_mode, ops_per_phase=ops_per_phase,
                )
                # Counterbalanced rotation of policies across seeds
                rot = s_idx % len(POLICIES)
                order = POLICIES[rot:] + POLICIES[:rot]

                pol_res: Dict[str, Dict[str, Any]] = {}
                for pol in order:
                    res = execute_policy_live_r12(
                        wl, policy=pol, target_rate_ops_s=rate_ops_s,
                        rebalance_points=rebalance_points, worker_cpus=worker_cpus,
                    )
                    pol_res[pol] = res
                    tot_sentinels += res["sentinel_checks"]
                    tot_sentinel_leaks += res["sentinel_leaks"]
                    tot_budget_violations += res["budget_violations"]
                    tot_errors += len(res["errors"])

                    for rec in res["per_op_records"]:
                        rec_out = dict(rec)
                        rec_out["track"] = track_id
                        rec_out["seed"] = seed
                        rec_out["policy"] = pol
                        gz_fp.write(json.dumps(rec_out) + "\n")

                # 100% pairwise exactness vs static_budget_15
                ref_q = pol_res["static_budget_15"]["query_outputs"]
                for pol in POLICIES:
                    if pol == "static_budget_15":
                        continue
                    cand_q = pol_res[pol]["query_outputs"]
                    for oidx, exp_val in ref_q.items():
                        tot_pairwise += 1
                        if cand_q.get(oidx) != exp_val:
                            tot_pairwise_mismatches += 1

                # Isolated oracle check on seed
                ora = run_isolated_oracle_check(wl, pol_res["native_win"]["query_outputs"], oracle_stride=5)
                tot_oracle_checks += int(ora["checked_hist_recall"]) + int(ora["checked_stats"])
                tot_oracle_mismatches += int(ora["mismatches"])
                if float(ora["max_score_diff"]) > max_oracle_score_diff:
                    max_oracle_score_diff = float(ora["max_score_diff"])

                # Strip heavy per-op/query payloads from summary JSON
                compact_pols: Dict[str, Any] = {}
                for pol, res in pol_res.items():
                    c = {k: v for k, v in res.items() if k not in ("query_outputs", "per_op_records")}
                    compact_pols[pol] = c

                print(
                    f"  seed={seed} | E2E P99 (ms): "
                    f"Static={compact_pols['static_budget_15']['e2e_p99_ms']:.2f} "
                    f"Sync={compact_pols['sync_win']['e2e_p99_ms']:.2f} "
                    f"Thr={compact_pols['thread_win']['e2e_p99_ms']:.2f} "
                    f"Proc={compact_pols['proc_fgaware_win']['e2e_p99_ms']:.2f} "
                    f"NatWin={compact_pols['native_win']['e2e_p99_ms']:.2f} "
                    f"NatExp={compact_pols['native_exp']['e2e_p99_ms']:.2f} | "
                    f"NatWin done={compact_pols['native_win']['bg_completed_p3']}/{compact_pols['native_win']['bg_scheduled']} "
                    f"HotB={compact_pols['native_win']['phase_df']['phase3_end']['hot_b_cov_pct']:.1f}% "
                    f"RSS={compact_pols['native_win']['total_rss_mib']:.1f}MiB",
                    flush=True,
                )
                seed_rows.append({"seed": seed, "order": list(order), "policies": compact_pols})

            # Aggregate across seeds
            agg_policies: Dict[str, Any] = {}
            for pol in POLICIES:
                rows_p = [sr["policies"][pol] for sr in seed_rows]
                agg_policies[pol] = {
                    "e2e_p50_ms": summarize_repeats([r["e2e_p50_ms"] for r in rows_p]),
                    "e2e_p99_ms": summarize_repeats([r["e2e_p99_ms"] for r in rows_p]),
                    "p3_e2e_p99_ms": summarize_repeats([r["p3_e2e_p99_ms"] for r in rows_p]),
                    "op_p50_ms": summarize_repeats([r["op_p50_ms"] for r in rows_p]),
                    "op_p99_ms": summarize_repeats([r["op_p99_ms"] for r in rows_p]),
                    "qwait_p99_ms": summarize_repeats([r["qwait_p99_ms"] for r in rows_p]),
                    "prod_lag_p99_ms": summarize_repeats([r["prod_lag_p99_ms"] for r in rows_p]),
                    "achieved_rate_ops_s": summarize_repeats([r["achieved_rate_ops_s"] for r in rows_p]),
                    "fg_reb_total_ms": summarize_repeats([r["fg_reb_total_ms"] for r in rows_p]),
                    "drain_ms": summarize_repeats([r["drain_ms"] for r in rows_p]),
                    "bg_snap_lock_ms": summarize_repeats([r["bg_snap_lock_ms"] for r in rows_p]),
                    "bg_ipc_ms": summarize_repeats([r["bg_ipc_ms"] for r in rows_p]),
                    "bg_worker_wall_ms": summarize_repeats([r["bg_worker_wall_ms"] for r in rows_p]),
                    "bg_worker_cpu_ms": summarize_repeats([r["bg_worker_cpu_ms"] for r in rows_p]),
                    "bg_commit_lock_ms": summarize_repeats([r["bg_commit_lock_ms"] for r in rows_p]),
                    "bg_install_lag_p50_ms": summarize_repeats([r["bg_install_lag_p50_ms"] for r in rows_p]),
                    "bg_install_lag_max_ms": summarize_repeats([r["bg_install_lag_max_ms"] for r in rows_p]),
                    "hot_b_p3_pct": summarize_repeats([r["phase_df"]["phase3_end"]["hot_b_cov_pct"] for r in rows_p]),
                    "df_bit_pct": summarize_repeats([r["df_bit_pct"] for r in rows_p]),
                    "total_rss_mib": summarize_repeats([r["total_rss_mib"] for r in rows_p]),
                    "native_peak_kib": summarize_repeats([r["native_peak_kib"] for r in rows_p]),
                    "bg_scheduled_sum": sum(r["bg_scheduled"] for r in rows_p),
                    "bg_completed_sum": sum(r["bg_completed"] for r in rows_p),
                    "bg_completed_p3_sum": sum(r["bg_completed_p3"] for r in rows_p),
                    "bg_stale_sum": sum(r["bg_stale_rejected"] for r in rows_p),
                    "bg_retried_sum": sum(r["bg_retried"] for r in rows_p),
                    "bg_dedup_sum": sum(r["bg_coalesced_dedups"] for r in rows_p),
                }

            paired = {
                "native_win_vs_static_e2e_p99": paired_diff_summary(
                    [sr["policies"]["native_win"]["e2e_p99_ms"] for sr in seed_rows],
                    [sr["policies"]["static_budget_15"]["e2e_p99_ms"] for sr in seed_rows],
                ),
                "native_win_vs_sync_e2e_p99": paired_diff_summary(
                    [sr["policies"]["native_win"]["e2e_p99_ms"] for sr in seed_rows],
                    [sr["policies"]["sync_win"]["e2e_p99_ms"] for sr in seed_rows],
                ),
                "native_win_vs_thread_e2e_p99": paired_diff_summary(
                    [sr["policies"]["native_win"]["e2e_p99_ms"] for sr in seed_rows],
                    [sr["policies"]["thread_win"]["e2e_p99_ms"] for sr in seed_rows],
                ),
                "native_win_vs_proc_e2e_p99": paired_diff_summary(
                    [sr["policies"]["native_win"]["e2e_p99_ms"] for sr in seed_rows],
                    [sr["policies"]["proc_fgaware_win"]["e2e_p99_ms"] for sr in seed_rows],
                ),
                "native_exp_vs_static_e2e_p99": paired_diff_summary(
                    [sr["policies"]["native_exp"]["e2e_p99_ms"] for sr in seed_rows],
                    [sr["policies"]["static_budget_15"]["e2e_p99_ms"] for sr in seed_rows],
                ),
                "native_exp_vs_proc_e2e_p99": paired_diff_summary(
                    [sr["policies"]["native_exp"]["e2e_p99_ms"] for sr in seed_rows],
                    [sr["policies"]["proc_fgaware_win"]["e2e_p99_ms"] for sr in seed_rows],
                ),
            }

            all_tracks[track_id] = {
                "label_tex": label_tex,
                "shift_mode": shift_mode,
                "erase_mode": erase_mode,
                "target_rate_ops_s": rate_ops_s,
                "seeds": seed_rows,
                "summary": agg_policies,
                "paired_diffs": paired,
            }

    total_wall_s = round(time.perf_counter() - t_all0, 2)
    payload = {
        "meta": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "fg_cpus": fg_cpus,
            "worker_cpus": worker_cpus,
            "loadavg_end": os.getloadavg() if hasattr(os, "getloadavg") else None,
            "seeds": seeds,
            "policies": list(POLICIES),
            "rebalance_points": list(rebalance_points),
            "total_wall_s": total_wall_s,
        },
        "exactness": {
            "pairwise_checks": tot_pairwise,
            "pairwise_mismatches": tot_pairwise_mismatches,
            "oracle_checks": tot_oracle_checks,
            "oracle_mismatches": tot_oracle_mismatches,
            "max_oracle_score_diff": max_oracle_score_diff,
            "sentinel_checks": tot_sentinels,
            "sentinel_leaks": tot_sentinel_leaks,
            "budget_violations": tot_budget_violations,
            "runtime_errors": tot_errors,
        },
        "tracks": all_tracks,
    }
    out_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nDONE R12 5-seed study in {total_wall_s}s -> {out_json_path}", flush=True)
    print("EXACTNESS:", json.dumps(payload["exactness"]), flush=True)


if __name__ == "__main__":
    main()
