#!/usr/bin/env python3
"""Round 9 Live Open-Loop Background Async Rebalancing Study (x86_64 Linux).

Compares on the exact R8 LongMemEval-S 10-tenant 5,177-turn source pool,
matching R=5 seeds (8001..8005), identical 15% per-tenant live-BIT budget,
and direct live wall-clock open-loop producer-consumer scheduling (2k/s & 1k/s):
  - `static_budget_15` (0 rebalances, 15% live-BIT budget)
  - `sync_cum`         (synchronous Cumulative, 15% budget)
  - `sync_win`         (synchronous Sliding-Window W=20, 15% budget)
  - `sync_exp`         (synchronous Exponential-Decay H=10, 15% budget)
  - `async_win`        (background async Sliding-Window W=20, 15% budget)
  - `async_exp`        (background async Exponential-Decay H=10, 15% budget)

Tracks scheduled-arrival-to-completion live E2E P50/P99, queue wait, producer lag,
achieved arrival rate, background CPU/wall/snap-lock/commit-lock/install-lag ms,
scheduled/completed/stale/retried counts, separate post-run drain time, peak RSS,
100% cross-policy parity, isolated ExhaustiveBitemporalReference oracle checks,
strict live-BIT budget enforcement, and erased sentinel leak checks.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import os
import platform
import queue
import resource
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from bench.r7_20261231_hw_and_decay.run_r7_longmemeval_decay_study import (
    HALF_LIFE_PER_TENANT,
    WINDOW_SIZE_PER_TENANT,
    build_longmemeval_stream,
    paired_diff_summary,
    run_isolated_oracle_check,
    summarize_repeats,
)
from bench.r8_20261231_fair_budget_live_ol.run_r8_fair_budget_live_ol import (
    TRACKS,
    _promote_static_fixed_budget,
    _total_df_events,
    aggregate_seed_metrics,
    load_or_extract_tenants,
)
from bench.r9_20261231_async_rebalance.async_rebalance_store import AsyncRebalanceSnapshotStore
from bench.run_v2_paper_suite import percentile

POLICIES = (
    "static_budget_15",
    "sync_cum",
    "sync_win",
    "sync_exp",
    "async_win",
    "async_exp",
)
POLICY_LABELS = {
    "static_budget_15": "Static-Budget (15\\%)",
    "sync_cum": "Sync-Cum (15\\%)",
    "sync_win": "Sync-Win ($W{=}20$)",
    "sync_exp": "Sync-Exp ($H{=}10$)",
    "async_win": "Async-Win ($W{=}20$)",
    "async_exp": "Async-Exp ($H{=}10$)",
}


def _peak_rss_mib() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB
    if sys.platform == "darwin":
        return round(ru / (1024.0 * 1024.0), 2)
    return round(ru / 1024.0, 2)


def execute_policy_live_r9(
    workload: Dict[str, Any],
    policy: str,
    target_rate_ops_s: float,
    rebalance_points: Tuple[int, ...],
) -> Dict[str, Any]:
    tenants = workload["tenants"]
    is_async = policy in ("async_win", "async_exp")
    is_sync = policy in ("sync_cum", "sync_win", "sync_exp")

    if policy == "static_budget_15":
        store = AsyncRebalanceSnapshotStore(
            telemetry_mode="cumulative", df_promote_threshold=10**9, adaptive_budget_events=0
        )
    elif policy == "sync_cum":
        store = AsyncRebalanceSnapshotStore(
            telemetry_mode="cumulative", df_promote_threshold=10**9, adaptive_budget_events=0
        )
    elif policy in ("sync_win", "async_win"):
        store = AsyncRebalanceSnapshotStore(
            telemetry_mode="sliding_window", window_size=WINDOW_SIZE_PER_TENANT,
            df_promote_threshold=10**9, adaptive_budget_events=0,
        )
    elif policy in ("sync_exp", "async_exp"):
        store = AsyncRebalanceSnapshotStore(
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

        q: "queue.Queue[Optional[Tuple[Dict[str, Any], float, float]]]" = queue.Queue()
        per_op_records: List[Dict[str, Any]] = []
        query_outputs: Dict[int, Any] = {}
        phase_df_snapshots: Dict[str, Dict[str, float]] = {}
        erased_sentinels: List[Tuple[str, str]] = []
        errors: List[str] = []
        fg_reb_total_ms = 0.0
        sync_reb_count = 0

        reb_set = set(rebalance_points)
        ops_per_phase = workload["ops_per_phase"]
        phase_ends = {
            ops_per_phase - 1: "phase1_end",
            ops_per_phase + (ops_per_phase // 2) - 1: "phase2a_end",
            2 * ops_per_phase - 1: "phase2b_end",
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
                    sync_reb_count += 1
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
                with store._lock:
                    hot_a_tot = hot_a_prom = hot_b_tot = hot_b_prom = 0
                    for t_i in tenants:
                        prom_set = store._stat_DF[t_i]
                        ha = workload["hot_sets"][t_i]["A"]
                        hb = workload["hot_sets"][t_i]["B"]
                        hot_a_tot += len(ha)
                        hot_a_prom += sum(1 for w in ha if w in prom_set)
                        hot_b_tot += len(hb)
                        hot_b_prom += sum(1 for w in hb if w in prom_set)
                phase_df_snapshots[phase_ends[oidx]] = {
                    "hotA_promoted_pct": round(100.0 * hot_a_prom / max(1, hot_a_tot), 1),
                    "hotB_promoted_pct": round(100.0 * hot_b_prom / max(1, hot_b_tot), 1),
                }

        prod_thread.join()
        live_wall_s = time.perf_counter() - t0_live
        achieved_rate = len(per_op_records) / max(1e-9, live_wall_s)

        # Drain any remaining background jobs AFTER live run and report drain_ms separately
        drain_ms = store.drain_async_rebalances(timeout_s=30.0) if is_async else 0.0

        with store._lock:
            lb_end, prom_ev_end, tot_ev_end, max_t_lb_end = _total_df_events(store, tenants)
            if max_t_lb_end > budget_per_tenant:
                budget_violations += 1
            df_pct_end = round((100.0 * lb_end / tot_ev_end) if tot_ev_end > 0 else 0.0, 2)
            ast = dict(store.async_stats)
            lags = list(ast.get("install_lags_ms", []))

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
            "sync_rebalance_count": sync_reb_count,
            "async_scheduled": ast["scheduled"],
            "async_completed": ast["completed"],
            "async_stale_rejected": ast["stale_rejected"],
            "async_retried": ast["retried"],
            "bg_wall_ms": round(ast["bg_wall_ms"], 3),
            "bg_cpu_ms": round(ast["bg_cpu_ms"], 3),
            "snap_lock_ms": round(ast["snap_lock_ms"], 3),
            "commit_lock_ms": round(ast["commit_lock_ms"], 3),
            "install_lag_p50_ms": round(percentile(lags, 50), 3) if lags else 0.0,
            "install_lag_max_ms": round(max(lags), 3) if lags else 0.0,
            "drain_ms": round(drain_ms, 3),
            "peak_rss_mib": _peak_rss_mib(),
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
    checked = 0
    mismatches = 0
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
) -> Dict[str, Any]:
    tenants, tenant_turns, tenant_vocab = load_or_extract_tenants(subset_json)
    total_pool_turns = sum(len(v) for v in tenant_turns.values())

    raw_jsonl_path = OUT_DIR / "r9_async_rebalance_per_op.jsonl.gz"
    tracks_summary: Dict[str, Any] = {}
    tot_pw_chk = tot_pw_mm = tot_ora_rec = tot_ora_st = tot_ora_mm = 0
    tot_budget_viol = tot_sent_chk = tot_sent_leaks = tot_errors = 0
    global_max_diff = 0.0

    t0_all = time.perf_counter()
    with gzip.open(raw_jsonl_path, "wt", encoding="utf-8") as gz_out:
        for track_key, drift_mode, erase_mode, target_rate, _ in TRACKS:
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
                    res = execute_policy_live_r9(
                        wl, pol, target_rate_ops_s=target_rate, rebalance_points=reb_pts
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

                ora = run_isolated_oracle_check(wl, outputs_by_pol["async_win"], oracle_stride=oracle_stride)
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
                print(
                    f"[{track_key}] seed={seed} pw_mm={pw_mm} ora_mm={ora['mismatches']} "
                    f"e2eP99(SB15/SWin/AWin/AExp)={pol_runs['static_budget_15']['metrics']['e2e_p99_ms']:.2f}/"
                    f"{pol_runs['sync_win']['metrics']['e2e_p99_ms']:.2f}/"
                    f"{pol_runs['async_win']['metrics']['e2e_p99_ms']:.2f}/"
                    f"{pol_runs['async_exp']['metrics']['e2e_p99_ms']:.2f}ms "
                    f"bg(comp/stale/drain)={pol_runs['async_win']['async_completed']}/"
                    f"{pol_runs['async_win']['async_stale_rejected']}/{pol_runs['async_win']['drain_ms']:.1f}ms",
                    flush=True,
                )

            pol_agg: Dict[str, Any] = {}
            for pol in POLICIES:
                pol_agg[pol] = {
                    "achieved_rate_ops_s": summarize_repeats([sr["policies"][pol]["achieved_rate_ops_s"] for sr in seed_runs], 1),
                    "prod_lag_p99_ms": summarize_repeats([sr["policies"][pol]["metrics"]["prod_lag_p99_ms"] for sr in seed_runs], 3),
                    "df_event_pct_end": summarize_repeats([sr["policies"][pol]["end_df_event_pct"] for sr in seed_runs], 2),
                    "hotA_p3_pct": summarize_repeats([sr["policies"][pol]["phase_df_snapshots"]["phase3_end"]["hotA_promoted_pct"] for sr in seed_runs], 1),
                    "hotB_p3_pct": summarize_repeats([sr["policies"][pol]["phase_df_snapshots"]["phase3_end"]["hotB_promoted_pct"] for sr in seed_runs], 1),
                    "fg_rebalance_ms": summarize_repeats([sr["policies"][pol]["fg_rebalance_ms"] for sr in seed_runs], 2),
                    "bg_wall_ms": summarize_repeats([sr["policies"][pol]["bg_wall_ms"] for sr in seed_runs], 2),
                    "bg_cpu_ms": summarize_repeats([sr["policies"][pol]["bg_cpu_ms"] for sr in seed_runs], 2),
                    "snap_lock_ms": summarize_repeats([sr["policies"][pol]["snap_lock_ms"] for sr in seed_runs], 2),
                    "commit_lock_ms": summarize_repeats([sr["policies"][pol]["commit_lock_ms"] for sr in seed_runs], 2),
                    "install_lag_p50_ms": summarize_repeats([sr["policies"][pol]["install_lag_p50_ms"] for sr in seed_runs], 2),
                    "install_lag_max_ms": summarize_repeats([sr["policies"][pol]["install_lag_max_ms"] for sr in seed_runs], 2),
                    "drain_ms": summarize_repeats([sr["policies"][pol]["drain_ms"] for sr in seed_runs], 2),
                    "async_scheduled_sum": sum(sr["policies"][pol]["async_scheduled"] for sr in seed_runs),
                    "async_completed_sum": sum(sr["policies"][pol]["async_completed"] for sr in seed_runs),
                    "async_stale_sum": sum(sr["policies"][pol]["async_stale_rejected"] for sr in seed_runs),
                    "async_retried_sum": sum(sr["policies"][pol]["async_retried"] for sr in seed_runs),
                    "e2e_p50_ms": summarize_repeats([sr["policies"][pol]["metrics"]["e2e_p50_ms"] for sr in seed_runs], 3),
                    "e2e_p99_ms": summarize_repeats([sr["policies"][pol]["metrics"]["e2e_p99_ms"] for sr in seed_runs], 3),
                    "queue_wait_p99_ms": summarize_repeats([sr["policies"][pol]["metrics"]["queue_wait_p99_ms"] for sr in seed_runs], 3),
                    "stats_p3_p50_ms": summarize_repeats([sr["policies"][pol]["metrics"]["stats_p3_p50_ms"] for sr in seed_runs], 4),
                    "stats_p3_p99_ms": summarize_repeats([sr["policies"][pol]["metrics"]["stats_p3_p99_ms"] for sr in seed_runs], 4),
                    "per_seed_e2e_p99_ms": [sr["policies"][pol]["metrics"]["e2e_p99_ms"] for sr in seed_runs],
                }

            paired: Dict[str, Any] = {}
            for a_pol, b_pol in (
                ("async_win", "sync_win"),
                ("async_exp", "sync_exp"),
                ("async_win", "static_budget_15"),
                ("async_exp", "static_budget_15"),
            ):
                paired[f"{a_pol}_vs_{b_pol}"] = {
                    "delta_e2e_p99_ms": paired_diff_summary(
                        [sr["policies"][a_pol]["metrics"]["e2e_p99_ms"] for sr in seed_runs],
                        [sr["policies"][b_pol]["metrics"]["e2e_p99_ms"] for sr in seed_runs],
                    ),
                    "delta_stats_p3_p50_ms": paired_diff_summary(
                        [sr["policies"][a_pol]["metrics"]["stats_p3_p50_ms"] for sr in seed_runs],
                        [sr["policies"][b_pol]["metrics"]["stats_p3_p50_ms"] for sr in seed_runs],
                    ),
                }

            tracks_summary[track_key] = {
                "drift_mode": drift_mode,
                "erasure_mode": erase_mode,
                "target_rate_ops_s": target_rate,
                "seed_runs": seed_runs,
                "policy_summary": pol_agg,
                "paired_comparisons": paired,
            }

    return {
        "study": "r9_live_open_loop_async_rebalance",
        "env": {
            "arch": platform.machine(),
            "os": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "peak_rss_mib": _peak_rss_mib(),
        },
        "corpus": {
            "source": "data/longmemeval_s_cleaned.json",
            "tenants": len(tenants),
            "source_pool_turns": total_pool_turns,
            "preload_turns": tracks_summary["abrupt_purge_all_2k"]["seed_runs"][0]["preload_count"],
            "online_ops_per_stream": ops_per_phase * 3,
            "ops_per_phase": ops_per_phase,
            "window_size_per_tenant": WINDOW_SIZE_PER_TENANT,
            "half_life_per_tenant": HALF_LIFE_PER_TENANT,
        },
        "seeds": seeds,
        "R": len(seeds),
        "oracle_stride": oracle_stride,
        "correctness": {
            "pairwise_checks": tot_pw_chk,
            "pairwise_mismatches": tot_pw_mm,
            "oracle_hist_recall_checks": tot_ora_rec,
            "oracle_stats_checks": tot_ora_st,
            "oracle_mismatches": tot_ora_mm,
            "max_score_diff": global_max_diff,
            "budget_violations": tot_budget_viol,
            "sentinel_checks": tot_sent_chk,
            "sentinel_leaks": tot_sent_leaks,
            "runtime_errors": tot_errors,
        },
        "elapsed_sec": round(time.perf_counter() - t0_all, 2),
        "tracks": tracks_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--subset-json", type=Path, default=None)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--ops-per-phase", type=int, default=500)
    parser.add_argument("--oracle-stride", type=int, default=4)
    args = parser.parse_args()

    seed_list = [8001] if args.pilot else [8001 + i for i in range(args.seeds)]
    data = run_study(
        seed_list, ops_per_phase=args.ops_per_phase,
        oracle_stride=args.oracle_stride, subset_json=args.subset_json,
    )
    out_path = OUT_DIR / ("r9_pilot_results.json" if args.pilot else "r9_async_rebalance_results.json")
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Finished in {data['elapsed_sec']}s -> {out_path} (peak_rss={data['env']['peak_rss_mib']} MiB)")
    print("Correctness:", json.dumps(data["correctness"]))
    for tk, _, _, _, _ in TRACKS:
        print(f"=== {tk} ===")
        ps = data["tracks"][tk]["policy_summary"]
        for pol in POLICIES:
            p = ps[pol]
            print(
                f"  {pol:17s} DF={p['df_event_pct_end']['mean']:4.1f}% "
                f"hotA/B={p['hotA_p3_pct']['mean']:4.1f}%/{p['hotB_p3_pct']['mean']:4.1f}% "
                f"e2eP50/99={p['e2e_p50_ms']['mean']:.3f}/{p['e2e_p99_ms']['mean']:.2f}ms "
                f"fgReb={p['fg_rebalance_ms']['mean']:5.1f}ms bgCPU={p['bg_cpu_ms']['mean']:5.1f}ms "
                f"lag50={p['install_lag_p50_ms']['mean']:5.1f}ms drain={p['drain_ms']['mean']:4.1f}ms"
            )


if __name__ == "__main__":
    main()
