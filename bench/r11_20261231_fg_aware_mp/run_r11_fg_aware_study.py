#!/usr/bin/env python3
"""Round 11 Coalescing Foreground-Aware Process-Backed Async Rebalancing Study (x86_64 Linux).

Strict Pilot-Then-Freeze Protocol:
  - Held-out pilot seed (`--pilot-seed 9001`, disjoint from measured seeds 8001..8005)
    validates frozen parameters: `fg_q_thresh=2, stagger_ms=4.0, max_defer_ms=25.0`.
  - Main measured study runs R=5 seeds (8001..8005) on x86_64 Linux with explicit
    non-conflicting CPU affinity (fg=[0,1], worker=[2]), comparing 5 counterbalanced
    policies across `abrupt_retain_agg_2k`, `abrupt_purge_all_2k`, and `abrupt_purge_all_1k`:
      1. `static_budget_15`     (0 rebalances, 15% live-BIT cap)
      2. `sync_win`             (synchronous Sliding-Window W=20, 15% cap)
      3. `proc_unthrottled_win` (R10 unthrottled process-backed MP-Win)
      4. `proc_fgaware_win`     (R11 coalescing foreground-aware MP-Win)
      5. `proc_fgaware_exp`     (R11 coalescing foreground-aware MP-Exp)

Tracks explicit progress (rebalances committed before P1/P2/trace-end), dedups,
admission defers, starvation overrides, worst install lag, drain, Hot-B coverage,
live-BIT DF %, snap/IPC/commit ms, peak total RSS, live E2E P50/P99 + paired CIs,
and 100% oracle/pairwise/sentinel/budget exactness.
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

from bench.r10_20261231_mp_async_rebalance.mp_async_rebalance_store import (
    MPAsyncRebalanceSnapshotStore,
    _rss_mib_self,
)
from bench.r11_20261231_fg_aware_mp.fg_aware_mp_store import FGAwareMPAsyncStore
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
    "proc_unthrottled_win",
    "proc_fgaware_win",
    "proc_fgaware_exp",
)

R11_TRACKS = (
    ("abrupt_retain_agg_2k", "abrupt", "retain_agg", 2000.0, "Abrupt / \\texttt{retain\\_agg} (2k/s)"),
    ("abrupt_purge_all_2k", "abrupt", "purge_all", 2000.0, "Abrupt / \\texttt{purge\\_all} (2k/s)"),
    ("abrupt_purge_all_1k", "abrupt", "purge_all", 1000.0, "Abrupt / \\texttt{purge\\_all} (1k/s)"),
)

# Frozen after held-out pilot seed 9001
FROZEN_FG_Q_THRESH = 2
FROZEN_STAGGER_MS = 4.0
FROZEN_MAX_DEFER_MS = 25.0


def execute_policy_live_r11(
    workload: Dict[str, Any],
    policy: str,
    target_rate_ops_s: float,
    rebalance_points: Tuple[int, ...],
    worker_cpus: Optional[List[int]] = None,
) -> Dict[str, Any]:
    tenants = workload["tenants"]
    is_sync = policy == "sync_win"
    is_async = policy in ("proc_unthrottled_win", "proc_fgaware_win", "proc_fgaware_exp")
    is_fgaware = policy in ("proc_fgaware_win", "proc_fgaware_exp")

    q: "queue.Queue[Optional[Tuple[Dict[str, Any], float, float]]]" = queue.Queue()

    if policy == "static_budget_15":
        store: Any = AsyncRebalanceSnapshotStore(
            telemetry_mode="cumulative", df_promote_threshold=10**9, adaptive_budget_events=0
        )
    elif policy == "sync_win":
        store = AsyncRebalanceSnapshotStore(
            telemetry_mode="sliding_window", window_size=WINDOW_SIZE_PER_TENANT,
            df_promote_threshold=10**9, adaptive_budget_events=0,
        )
    elif policy == "proc_unthrottled_win":
        store = MPAsyncRebalanceSnapshotStore(
            worker_cpus=worker_cpus, bg_pace_ms=0.0,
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
    elif policy == "proc_fgaware_exp":
        store = FGAwareMPAsyncStore(
            fg_queue_depth_fn=q.qsize,
            fg_q_thresh=FROZEN_FG_Q_THRESH,
            stagger_ms=FROZEN_STAGGER_MS,
            max_defer_ms=FROZEN_MAX_DEFER_MS,
            worker_cpus=worker_cpus,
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

        # Untimed warmup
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
                raise ValueError(f"Unknown op kind: {kind}")

            t_done = time.perf_counter()
            per_op_records.append({
                "op_idx": oidx,
                "phase": op["phase"],
                "subphase": op["subphase"],
                "op": kind,
                "tenant": tid,
                "prod_lag_ms": round(max(0.0, (t_enq - t_sched) * 1000.0), 5),
                "queue_wait_ms": round(max(0.0, (t_start - t_sched) * 1000.0), 5),
                "op_ms": round(op_ms, 5),
                "rebalance_ms": round(reb_ms, 5),
                "service_ms": round((t_done - t_start) * 1000.0, 5),
                "e2e_ms": round((t_done - t_sched) * 1000.0, 5),
            })

            if oidx in phase_ends:
                pname = phase_ends[oidx]
                with store._lock:
                    phase_completed[pname] = int(store.async_stats["completed"])
                    hot_a_tot = hot_a_prom = hot_b_tot = hot_b_prom = 0
                    for t_i in tenants:
                        prom_set = store._stat_DF[t_i]
                        ha = workload["hot_sets"][t_i]["A"]
                        hb = workload["hot_sets"][t_i]["B"]
                        hot_a_tot += len(ha)
                        hot_a_prom += sum(1 for w in ha if w in prom_set)
                        hot_b_tot += len(hb)
                        hot_b_prom += sum(1 for w in hb if w in prom_set)
                phase_df_snapshots[pname] = {
                    "hotA_promoted_pct": round(100.0 * hot_a_prom / max(1, hot_a_tot), 1),
                    "hotB_promoted_pct": round(100.0 * hot_b_prom / max(1, hot_b_tot), 1),
                }

        prod_thread.join()
        live_wall_s = time.perf_counter() - t0_live
        achieved_rate = len(per_op_records) / max(1e-9, live_wall_s)

        with store._lock:
            completed_in_trace = int(store.async_stats["completed"])

        drain_ms = store.drain_async_rebalances(timeout_s=30.0) if is_async else 0.0

        with store._lock:
            lb_end, _, tot_ev_end, max_t_lb_end = _total_df_events(store, tenants)
            if max_t_lb_end > budget_per_tenant:
                budget_violations += 1
            df_pct_end = round((100.0 * lb_end / tot_ev_end) if tot_ev_end > 0 else 0.0, 2)
            ast = dict(store.async_stats)
            lags = list(ast.get("install_lags_ms", []))

        fg_rss = _rss_mib_self()
        w_rss = float(ast.get("worker_peak_rss_mib", 0.0)) if is_async else 0.0

        sentinel_leaks = 0
        for s_tid, sent_tok in erased_sentinels:
            if store.recall(s_tid, sent_tok, top_k=5):
                sentinel_leaks += 1

        return {
            "policy": policy,
            "preload_ms": round(preload_ms, 3),
            "live_wall_s": round(live_wall_s, 4),
            "achieved_rate_ops_s": round(achieved_rate, 1),
            "fg_rebalance_ms": round(fg_reb_total_ms, 4),
            "async_scheduled": ast["scheduled"],
            "completed_in_trace": completed_in_trace,
            "async_completed": ast["completed"],
            "phase_completed": phase_completed,
            "coalesced_dedups": int(ast.get("coalesced_dedups", 0)),
            "admission_defers": int(ast.get("admission_defers", 0)),
            "starvation_overrides": int(ast.get("starvation_overrides", 0)),
            "async_stale_rejected": ast["stale_rejected"],
            "async_retried": ast["retried"],
            "snap_lock_ms": round(ast["snap_lock_ms"], 3),
            "commit_lock_ms": round(ast["commit_lock_ms"], 3),
            "ipc_ms": round(float(ast.get("ipc_send_ms", 0.0)) + float(ast.get("ipc_recv_ms", 0.0)), 3),
            "worker_cpu_ms": round(float(ast.get("worker_cpu_ms", ast["bg_cpu_ms"])), 3),
            "install_lag_p50_ms": round(percentile(lags, 50), 3) if lags else 0.0,
            "install_lag_max_ms": round(max(lags), 3) if lags else 0.0,
            "drain_ms": round(drain_ms, 3),
            "fg_peak_rss_mib": fg_rss,
            "worker_peak_rss_mib": round(w_rss, 2),
            "total_peak_rss_mib": round(fg_rss + w_rss, 2),
            "end_df_event_pct": df_pct_end,
            "budget_violations": budget_violations,
            "sentinel_checks": len(erased_sentinels),
            "sentinel_leaks": sentinel_leaks,
            "errors": errors,
            "phase_df_snapshots": phase_df_snapshots,
            "per_op_records": per_op_records,
            "query_outputs": query_outputs,
        }
    finally:
        store.shutdown_async(drain=False, timeout_s=5.0)


def check_pairwise_parity(outputs_by_policy: Dict[str, Dict[int, Any]]) -> Tuple[int, int, float]:
    base = outputs_by_policy["static_budget_15"]
    checked = mismatches = 0
    max_diff = 0.0
    for pol in POLICIES[1:]:
        other = outputs_by_policy[pol]
        for oidx, bval in base.items():
            checked += 1
            oval = other[oidx]
            if isinstance(bval, tuple) and len(bval) == 3 and isinstance(bval[2], dict):
                bn, ba, bdf = bval
                on, oa, odf = oval
                if bn != on or abs(ba - oa) > 1e-9 or bdf != odf:
                    mismatches += 1
            else:
                if [x[0] for x in bval] != [x[0] for x in oval]:
                    mismatches += 1
                else:
                    for (_, bs), (_, os_) in zip(bval, oval):
                        d = abs(bs - os_)
                        if d > max_diff:
                            max_diff = d
                        if d > 1e-9:
                            mismatches += 1
                            break
    return checked, mismatches, max_diff


def run_study(
    seeds: List[int],
    ops_per_phase: int = 500,
    oracle_stride: int = 4,
    subset_json: Optional[Path] = None,
    fg_cpus: Optional[List[int]] = None,
    worker_cpus: Optional[List[int]] = None,
    is_pilot: bool = False,
) -> Dict[str, Any]:
    affinity_info: Dict[str, Any] = {"fg_cpus": None, "worker_cpus": worker_cpus}
    if fg_cpus and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, set(fg_cpus))
            affinity_info["fg_cpus"] = sorted(os.sched_getaffinity(0))
        except Exception as exc:
            affinity_info["fg_error"] = str(exc)

    loadavg_start = list(os.getloadavg()) if hasattr(os, "getloadavg") else []
    tenants, tenant_turns, tenant_vocab = load_or_extract_tenants(subset_json)
    total_pool_turns = sum(len(v) for v in tenant_turns.values())

    raw_jsonl_path = OUT_DIR / ("r11_pilot_per_op.jsonl.gz" if is_pilot else "r11_fg_aware_mp_per_op.jsonl.gz")
    tracks_summary: Dict[str, Any] = {}
    tot_pw_chk = tot_pw_mm = tot_ora_rec = tot_ora_st = tot_ora_mm = 0
    tot_budget_viol = tot_sent_chk = tot_sent_leaks = tot_errors = 0
    global_max_diff = 0.0

    t0_all = time.perf_counter()
    with gzip.open(raw_jsonl_path, "wt", encoding="utf-8") as gz_out:
        for track_key, drift_mode, erase_mode, target_rate, _ in R11_TRACKS:
            seed_runs: List[Dict[str, Any]] = []
            for s_idx, seed in enumerate(seeds):
                wl = build_longmemeval_stream(
                    seed=seed, tenants=tenants, tenant_turns=tenant_turns,
                    tenant_vocab=tenant_vocab, drift_mode=drift_mode,
                    erasure_mode=erase_mode, ops_per_phase=ops_per_phase,
                )
                rot = s_idx % len(POLICIES)
                pol_order = list(POLICIES[rot:]) + list(POLICIES[:rot])
                reb_pts = (max(1, ops_per_phase // 5), ops_per_phase + (ops_per_phase // 2), 2 * ops_per_phase)

                pol_runs: Dict[str, Any] = {}
                outputs_by_pol: Dict[str, Dict[int, Any]] = {}
                for pol in pol_order:
                    res = execute_policy_live_r11(
                        wl, pol, target_rate_ops_s=target_rate,
                        rebalance_points=reb_pts, worker_cpus=worker_cpus,
                    )
                    metrics = aggregate_seed_metrics(res["per_op_records"])
                    for rec in res["per_op_records"]:
                        gz_out.write(json.dumps({
                            "track": track_key, "seed": seed, "policy": pol, **rec,
                        }) + "\n")
                    outputs_by_pol[pol] = res["query_outputs"]
                    tot_budget_viol += res["budget_violations"]
                    tot_sent_chk += res["sentinel_checks"]
                    tot_sent_leaks += res["sentinel_leaks"]
                    tot_errors += len(res["errors"])
                    pol_runs[pol] = {
                        k: v for k, v in res.items() if k not in ("per_op_records", "query_outputs")
                    }
                    pol_runs[pol]["metrics"] = metrics

                pw_chk, pw_mm, pw_diff = check_pairwise_parity(outputs_by_pol)
                tot_pw_chk += pw_chk
                tot_pw_mm += pw_mm
                global_max_diff = max(global_max_diff, pw_diff)

                ora = run_isolated_oracle_check(wl, outputs_by_pol["proc_fgaware_win"], oracle_stride=oracle_stride)
                tot_ora_rec += ora["checked_hist_recall"]
                tot_ora_st += ora["checked_stats"]
                tot_ora_mm += ora["mismatches"]
                global_max_diff = max(global_max_diff, ora["max_score_diff"])

                seed_runs.append({
                    "seed": seed, "policy_order": pol_order,
                    "preload_count": wl["preload_count"], "online_count": wl["online_count"],
                    "pairwise_checked": pw_chk, "pairwise_mismatches": pw_mm,
                    "oracle": ora, "policies": pol_runs,
                })
                fgw = pol_runs["proc_fgaware_win"]
                print(
                    f"[{track_key}] seed={seed} pw_mm={pw_mm} ora_mm={ora['mismatches']} "
                    f"e2eP99(SB15/SWin/UnthMP/FGWin/FGExp)="
                    f"{pol_runs['static_budget_15']['metrics']['e2e_p99_ms']:.2f}/"
                    f"{pol_runs['sync_win']['metrics']['e2e_p99_ms']:.2f}/"
                    f"{pol_runs['proc_unthrottled_win']['metrics']['e2e_p99_ms']:.2f}/"
                    f"{fgw['metrics']['e2e_p99_ms']:.2f}/"
                    f"{pol_runs['proc_fgaware_exp']['metrics']['e2e_p99_ms']:.2f}ms "
                    f"FGWin(inTr={fgw['completed_in_trace']}/{fgw['async_scheduled']} def={fgw['admission_defers']} ovr={fgw['starvation_overrides']})",
                    flush=True,
                )

            pol_agg: Dict[str, Any] = {}
            for pol in POLICIES:
                pol_agg[pol] = {
                    "achieved_rate_ops_s": summarize_repeats([sr["policies"][pol]["achieved_rate_ops_s"] for sr in seed_runs], 1),
                    "prod_lag_p99_ms": summarize_repeats([sr["policies"][pol]["metrics"]["prod_lag_p99_ms"] for sr in seed_runs], 2),
                    "df_event_pct_end": summarize_repeats([sr["policies"][pol]["end_df_event_pct"] for sr in seed_runs], 2),
                    "hotA_p3_pct": summarize_repeats([sr["policies"][pol]["phase_df_snapshots"]["phase3_end"]["hotA_promoted_pct"] for sr in seed_runs], 1),
                    "hotB_p3_pct": summarize_repeats([sr["policies"][pol]["phase_df_snapshots"]["phase3_end"]["hotB_promoted_pct"] for sr in seed_runs], 1),
                    "snap_lock_ms": summarize_repeats([sr["policies"][pol]["snap_lock_ms"] for sr in seed_runs], 2),
                    "commit_lock_ms": summarize_repeats([sr["policies"][pol]["commit_lock_ms"] for sr in seed_runs], 2),
                    "ipc_ms": summarize_repeats([sr["policies"][pol]["ipc_ms"] for sr in seed_runs], 2),
                    "install_lag_p50_ms": summarize_repeats([sr["policies"][pol]["install_lag_p50_ms"] for sr in seed_runs], 1),
                    "install_lag_max_ms": summarize_repeats([sr["policies"][pol]["install_lag_max_ms"] for sr in seed_runs], 1),
                    "drain_ms": summarize_repeats([sr["policies"][pol]["drain_ms"] for sr in seed_runs], 1),
                    "total_peak_rss_mib": max(sr["policies"][pol]["total_peak_rss_mib"] for sr in seed_runs),
                    "scheduled_sum": sum(sr["policies"][pol]["async_scheduled"] for sr in seed_runs),
                    "completed_in_trace_sum": sum(sr["policies"][pol]["completed_in_trace"] for sr in seed_runs),
                    "completed_sum": sum(sr["policies"][pol]["async_completed"] for sr in seed_runs),
                    "completed_p1_mean": round(sum(sr["policies"][pol]["phase_completed"].get("phase1_end", 0) for sr in seed_runs) / len(seed_runs), 1),
                    "completed_p2_mean": round(sum(sr["policies"][pol]["phase_completed"].get("phase2_end", 0) for sr in seed_runs) / len(seed_runs), 1),
                    "dedups_sum": sum(sr["policies"][pol]["coalesced_dedups"] for sr in seed_runs),
                    "defers_sum": sum(sr["policies"][pol]["admission_defers"] for sr in seed_runs),
                    "starvation_overrides_sum": sum(sr["policies"][pol]["starvation_overrides"] for sr in seed_runs),
                    "stale_sum": sum(sr["policies"][pol]["async_stale_rejected"] for sr in seed_runs),
                    "e2e_p50_ms": summarize_repeats([sr["policies"][pol]["metrics"]["e2e_p50_ms"] for sr in seed_runs], 2),
                    "e2e_p99_ms": summarize_repeats([sr["policies"][pol]["metrics"]["e2e_p99_ms"] for sr in seed_runs], 2),
                    "per_seed_e2e_p99_ms": [sr["policies"][pol]["metrics"]["e2e_p99_ms"] for sr in seed_runs],
                }

            paired: Dict[str, Any] = {}
            for a_pol, b_pol in (
                ("proc_fgaware_win", "proc_unthrottled_win"),
                ("proc_fgaware_win", "sync_win"),
                ("proc_fgaware_win", "static_budget_15"),
                ("proc_fgaware_exp", "proc_unthrottled_win"),
                ("proc_fgaware_exp", "sync_win"),
                ("proc_fgaware_exp", "static_budget_15"),
            ):
                paired[f"{a_pol}_vs_{b_pol}"] = {
                    "delta_e2e_p99_ms": paired_diff_summary(
                        [sr["policies"][a_pol]["metrics"]["e2e_p99_ms"] for sr in seed_runs],
                        [sr["policies"][b_pol]["metrics"]["e2e_p99_ms"] for sr in seed_runs],
                    ),
                }

            tracks_summary[track_key] = {
                "drift_mode": drift_mode, "erasure_mode": erase_mode,
                "target_rate_ops_s": target_rate, "seed_runs": seed_runs,
                "policy_summary": pol_agg, "paired_comparisons": paired,
            }

    loadavg_end = list(os.getloadavg()) if hasattr(os, "getloadavg") else []
    return {
        "study": "r11_fg_aware_coalescing_mp_async",
        "is_pilot": is_pilot,
        "frozen_params": {
            "fg_q_thresh": FROZEN_FG_Q_THRESH,
            "stagger_ms": FROZEN_STAGGER_MS,
            "max_defer_ms": FROZEN_MAX_DEFER_MS,
        },
        "env": {
            "arch": platform.machine(), "os": platform.platform(),
            "python": platform.python_version(), "cpu_count": os.cpu_count(),
            "affinity": affinity_info,
            "loadavg_start": [round(x, 2) for x in loadavg_start],
            "loadavg_end": [round(x, 2) for x in loadavg_end],
        },
        "corpus": {
            "source": "data/longmemeval_s_cleaned.json", "tenants": len(tenants),
            "source_pool_turns": total_pool_turns,
            "preload_turns": tracks_summary["abrupt_retain_agg_2k"]["seed_runs"][0]["preload_count"],
            "online_ops_per_stream": ops_per_phase * 3,
        },
        "seeds": seeds, "R": len(seeds), "oracle_stride": oracle_stride,
        "correctness": {
            "pairwise_checks": tot_pw_chk, "pairwise_mismatches": tot_pw_mm,
            "oracle_hist_recall_checks": tot_ora_rec, "oracle_stats_checks": tot_ora_st,
            "oracle_mismatches": tot_ora_mm, "max_score_diff": global_max_diff,
            "budget_violations": tot_budget_viol, "sentinel_checks": tot_sent_chk,
            "sentinel_leaks": tot_sent_leaks, "runtime_errors": tot_errors,
        },
        "elapsed_sec": round(time.perf_counter() - t0_all, 2),
        "tracks": tracks_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-seed", type=int, default=None, help="Run held-out pilot seed (e.g. 9001)")
    parser.add_argument("--subset-json", type=Path, default=None)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--ops-per-phase", type=int, default=500)
    parser.add_argument("--oracle-stride", type=int, default=4)
    parser.add_argument("--fg-cpus", type=str, default="0,1")
    parser.add_argument("--worker-cpus", type=str, default="2")
    args = parser.parse_args()

    fg_c = [int(x) for x in args.fg_cpus.split(",") if x.strip()] if args.fg_cpus else None
    wk_c = [int(x) for x in args.worker_cpus.split(",") if x.strip()] if args.worker_cpus else None

    if args.pilot_seed is not None:
        data = run_study(
            [args.pilot_seed], ops_per_phase=args.ops_per_phase,
            oracle_stride=args.oracle_stride, subset_json=args.subset_json,
            fg_cpus=fg_c, worker_cpus=wk_c, is_pilot=True,
        )
        out_path = OUT_DIR / "r11_pilot_9001_results.json"
    else:
        data = run_study(
            [8001 + i for i in range(args.seeds)], ops_per_phase=args.ops_per_phase,
            oracle_stride=args.oracle_stride, subset_json=args.subset_json,
            fg_cpus=fg_c, worker_cpus=wk_c, is_pilot=False,
        )
        out_path = OUT_DIR / "r11_fg_aware_mp_results.json"

    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Finished in {data['elapsed_sec']}s -> {out_path}")
    print("Correctness:", json.dumps(data["correctness"]))
    for tk, _, _, _, _ in R11_TRACKS:
        print(f"=== {tk} ===")
        ps = data["tracks"][tk]["policy_summary"]
        for pol in POLICIES:
            p = ps[pol]
            print(
                f"  {pol:20s} DF={p['df_event_pct_end']['mean']:4.1f}% hotB={p['hotB_p3_pct']['mean']:4.1f}% "
                f"e2e99={p['e2e_p99_ms']['mean']:6.2f}±{p['e2e_p99_ms']['ci95']:5.2f}ms "
                f"inTr={p['completed_in_trace_sum']:3d}/{p['scheduled_sum']:3d} "
                f"lagMax={p['install_lag_max_ms']['mean']:5.1f}ms drain={p['drain_ms']['mean']:4.1f}ms "
                f"def/ovr={p['defers_sum']}/{p['starvation_overrides_sum']} ipc={p['ipc_ms']['mean']:4.1f}ms"
            )


if __name__ == "__main__":
    main()
