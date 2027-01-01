#!/usr/bin/env python3
"""Round 8 Fair Same-Budget Static Baseline & Direct Live Wall-Clock Open-Loop Study.

Addresses CODEX2ANT VLDB2 ROUND 8 without altering frozen `snapshot_engine.py`
or any R1-R7 raw JSONs / generated `.tex` files:
  1. Fair Same-Budget Static Baseline (`static_budget_15`):
     Distinguishes unconstrained `static_unconstrained` (tau=32, budget=None, ~37.6% DF)
     from a fair fixed-ranking `static_budget_15` that promotes highest-DF terms at
     preload strictly up to the IDENTICAL 15% per-tenant corner-event budget, sets
     `store.adaptive_budget_events = budget_per_tenant` so incremental writes/erases
     enforce the exact same continuous strict budget cap, and performs 0 rebalances.
  2. Direct Live Wall-Clock Open-Loop Producer-Consumer Measurement:
     Uses a live producer thread pacing deterministic Poisson arrivals via
     `time.perf_counter()` and a single-writer FIFO consumer thread executing each
     operation (including synchronous rebalances on triggering ops). Measures actual
     scheduled-arrival-to-completion latency `live_e2e_ms = (t_done - t_sched) * 1000`,
     actual queue wait `(t_start - t_sched) * 1000`, actual service time `(t_done - t_start) * 1000`,
     producer scheduling lag `(t_enq - t_sched) * 1000`, and achieved arrival rate.
  3. Workloads & Offered Loads (matching R7 LongMemEval-S 10-tenant 5,177-turn pool,
     R=5 matching seeds 8001..8005, 1,500 mixed ops/stream):
       - `abrupt_purge_all_2k`  (2,000 ops/s, mean inter-arrival 0.50 ms)
       - `gradual_purge_all_2k` (2,000 ops/s, mean inter-arrival 0.50 ms)
       - `abrupt_retain_agg_2k` (2,000 ops/s, mean inter-arrival 0.50 ms)
       - `abrupt_purge_all_1k`  (1,000 ops/s, mean inter-arrival 1.00 ms, lower load)
  4. Exactness & Strict Budget Verification:
     100% pairwise parity across all 6 policies, isolated ExhaustiveBitemporalReference
     oracle verification, continuous per-tenant budget verification through writes/erases,
     and erased sentinel leak checks.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import platform
import queue
import random
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from bench.r7_20261231_hw_and_decay.decay_policy_store import TelemetryPolicySnapshotStore
from bench.r7_20261231_hw_and_decay.run_r7_longmemeval_decay_study import (
    HALF_LIFE_PER_TENANT,
    WINDOW_SIZE_PER_TENANT,
    build_longmemeval_stream,
    load_longmemeval_tenants,
    paired_diff_summary,
    run_isolated_oracle_check,
    summarize_repeats,
)
from bench.run_v2_paper_suite import collect_env_metadata, percentile
from chrono_lsm.snapshot_engine import INF

POLICIES = (
    "es_zero",
    "static_unconstrained",
    "static_budget_15",
    "adaptive_cum",
    "adaptive_win",
    "adaptive_exp",
)
POLICY_LABELS = {
    "es_zero": "ES-Zero (0\\%)",
    "static_unconstrained": "Static-Unconst ($\\tau{=}32$)",
    "static_budget_15": "Static-Budget (15\\%)",
    "adaptive_cum": "Adaptive-Cum (15\\%)",
    "adaptive_win": "Adaptive-Win ($W{=}20$)",
    "adaptive_exp": "Adaptive-Exp ($H{=}10$)",
}

TRACKS = (
    ("abrupt_purge_all_2k", "abrupt", "purge_all", 2000.0, "Abrupt / \\texttt{purge\\_all} (2k/s)"),
    ("gradual_purge_all_2k", "gradual", "purge_all", 2000.0, "Gradual / \\texttt{purge\\_all} (2k/s)"),
    ("abrupt_retain_agg_2k", "abrupt", "retain_agg", 2000.0, "Abrupt / \\texttt{retain\\_agg} (2k/s)"),
    ("abrupt_purge_all_1k", "abrupt", "purge_all", 1000.0, "Abrupt / \\texttt{purge\\_all} (1k/s)"),
)


def _exact_tenant_df_events(store: TelemetryPolicySnapshotStore, tenant: str) -> Tuple[int, int, int]:
    """Return (actual_live_bit_events, rect_corner_promoted_events, rect_corner_total_events)."""
    live_bit = sum(idx.live_event_count() for idx in store._stat_DF[tenant].values())
    prom_rc = 0
    tot_rc = 0
    prom_set = store._stat_DF[tenant]
    for term in store._postings[tenant].keys():
        ev, _ = store._exact_term_event_cost(tenant, term)
        tot_rc += ev
        if term in prom_set:
            prom_rc += ev
    return live_bit, prom_rc, tot_rc


def _total_df_events(store: TelemetryPolicySnapshotStore, tenants: List[str]) -> Tuple[int, int, int, int]:
    """Return (live_bit_tot, rect_corner_prom_tot, rect_corner_all_tot, max_tenant_live_bit)."""
    lb_tot = 0
    prom_tot = 0
    all_tot = 0
    max_lb = 0
    for tid in tenants:
        lb, p, t = _exact_tenant_df_events(store, tid)
        lb_tot += lb
        prom_tot += p
        all_tot += t
        if lb > max_lb:
            max_lb = lb
    return lb_tot, prom_tot, all_tot, max_lb


def _promote_static_fixed_budget(
    store: TelemetryPolicySnapshotStore,
    tenants: List[str],
    budget_per_tenant: int,
) -> int:
    """Promote highest-DF terms at preload strictly within `budget_per_tenant` per tenant.

    Fixed ranking (descending posting count `live_count`, tie-break lexicographically);
    no query telemetry and zero online rebalances.
    """
    violations = 0
    for tid in tenants:
        t_post = store._postings.get(tid, {})
        candidates: List[Tuple[int, str, int]] = []
        for term, pl in t_post.items():
            if pl.live_count <= 1:
                continue
            ev, _ = store._exact_term_event_cost(tid, term)
            if 0 < ev <= budget_per_tenant:
                candidates.append((pl.live_count, term, ev))
        # Deterministic fixed ranking: highest posting count first
        candidates.sort(key=lambda x: (-x[0], x[1]))
        used = 0
        for _, term, ev in candidates:
            if used + ev <= budget_per_tenant:
                store._promote_term(tid, term)
                used += ev
        lb_check, _, _ = _exact_tenant_df_events(store, tid)
        if lb_check > budget_per_tenant:
            violations += 1
    return violations


def load_or_extract_tenants(subset_json: Optional[Path] = None) -> Tuple[List[str], Dict[str, List[str]], Dict[str, Tuple[List[str], List[str], List[str]]]]:
    if subset_json is not None and subset_json.exists():
        d = json.loads(subset_json.read_text(encoding="utf-8"))
        return (
            d["tenants"],
            d["tenant_turns"],
            {k: tuple(v) for k, v in d["tenant_vocab"].items()},
        )
    return load_longmemeval_tenants(num_tenants=10)


def execute_policy_live_open_loop(
    workload: Dict[str, Any],
    policy: str,
    target_rate_ops_s: float,
    rebalance_points: Tuple[int, ...],
) -> Dict[str, Any]:
    """Execute preload + live wall-clock producer-consumer open-loop stream."""
    tenants = workload["tenants"]
    if policy == "es_zero":
        store = TelemetryPolicySnapshotStore(
            telemetry_mode="cumulative", df_promote_threshold=10**9, adaptive_budget_events=0
        )
    elif policy == "static_unconstrained":
        store = TelemetryPolicySnapshotStore(
            telemetry_mode="cumulative", df_promote_threshold=32, adaptive_budget_events=None
        )
    elif policy == "static_budget_15":
        store = TelemetryPolicySnapshotStore(
            telemetry_mode="cumulative", df_promote_threshold=10**9, adaptive_budget_events=0
        )
    elif policy == "adaptive_cum":
        store = TelemetryPolicySnapshotStore(
            telemetry_mode="cumulative", df_promote_threshold=10**9, adaptive_budget_events=0
        )
    elif policy == "adaptive_win":
        store = TelemetryPolicySnapshotStore(
            telemetry_mode="sliding_window", window_size=WINDOW_SIZE_PER_TENANT,
            df_promote_threshold=10**9, adaptive_budget_events=0,
        )
    elif policy == "adaptive_exp":
        store = TelemetryPolicySnapshotStore(
            telemetry_mode="exp_decay", half_life=HALF_LIFE_PER_TENANT,
            df_promote_threshold=10**9, adaptive_budget_events=0,
        )
    else:
        raise ValueError(f"Unknown policy: {policy}")

    t_pre0 = time.perf_counter()
    for op in workload["preload_ops"]:
        ev = store.write(
            op["tenant"], op["entity_key"], op["text"],
            valid_from=op["valid_from"], valid_to=op["valid_to"], tx_time=op["tx_time"],
        )
        assert ev.eid == op["expected_eid"]
    preload_ms = (time.perf_counter() - t_pre0) * 1000.0

    is_budgeted = policy in ("static_budget_15", "adaptive_cum", "adaptive_win", "adaptive_exp")
    is_adaptive = policy in ("adaptive_cum", "adaptive_win", "adaptive_exp")
    budget_per_tenant = 0
    budget_violations = 0
    if is_budgeted:
        _, _, tot_pre_ev, _ = _total_df_events(store, tenants)
        budget_per_tenant = max(1, int((tot_pre_ev / max(1, len(tenants))) * 0.15))
        store.adaptive_budget_events = budget_per_tenant
        if policy == "static_budget_15":
            budget_violations += _promote_static_fixed_budget(store, tenants, budget_per_tenant)

    # Untimed warmup (outside live open-loop schedule)
    warmup_ops = 0
    for tid in tenants:
        store.recall(tid, "user assistant", top_k=5)
        store.recall(tid, "user assistant", top_k=5, as_of_valid=10.0, as_of_tx=10.0)
        store.reset_telemetry(tid)
        warmup_ops += 2

    # Rescale deterministic R7 Poisson arrival offsets to `target_rate_ops_s`
    scale = 2000.0 / target_rate_ops_s
    online_ops = workload["online_ops"]
    sched_offsets_s = [(op["t_arr_ms"] * scale) / 1000.0 for op in online_ops]

    q: "queue.Queue[Optional[Tuple[Dict[str, Any], float, float]]]" = queue.Queue()
    per_op_records: List[Dict[str, Any]] = []
    query_outputs: Dict[int, Any] = {}
    rebalance_log: List[Dict[str, Any]] = []
    phase_df_snapshots: Dict[str, Dict[str, float]] = {}
    erased_sentinels: List[Tuple[str, str]] = []
    errors: List[str] = []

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

    # Single-writer FIFO consumer executes directly on main thread
    while True:
        item = q.get()
        if item is None:
            break
        op, t_sched, t_enq = item
        t_start = time.perf_counter()
        oidx = op["op_idx"]

        reb_ms = 0.0
        if is_adaptive and oidx in reb_set:
            tr0 = time.perf_counter()
            used_tot = 0
            prom_tot = 0
            for tid in tenants:
                res = store.rebalance_adaptive_index(tid, budget_events=budget_per_tenant)
                u_ev = int(res.get("events_used", 0))
                if u_ev > budget_per_tenant:
                    budget_violations += 1
                used_tot += u_ev
                prom_tot += int(res.get("promoted", 0))
            reb_ms = (time.perf_counter() - tr0) * 1000.0
            rebalance_log.append({
                "op_idx": oidx, "rebalance_ms": round(reb_ms, 4),
                "events_used": used_tot, "promoted_terms": prom_tot,
                "budget_per_tenant": budget_per_tenant,
            })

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
        prod_lag_ms = max(0.0, (t_enq - t_sched) * 1000.0)
        queue_wait_ms = max(0.0, (t_start - t_sched) * 1000.0)
        service_ms = (t_done - t_start) * 1000.0
        e2e_ms = (t_done - t_sched) * 1000.0

        per_op_records.append({
            "op_idx": oidx,
            "phase": op["phase"],
            "subphase": op["subphase"],
            "op": kind,
            "tenant": tid,
            "prod_lag_ms": round(prod_lag_ms, 5),
            "queue_wait_ms": round(queue_wait_ms, 5),
            "op_ms": round(op_ms, 5),
            "rebalance_ms": round(reb_ms, 5),
            "service_ms": round(service_ms, 5),
            "e2e_ms": round(e2e_ms, 5),
        })

        # Note: snapshot DF accounting strictly AFTER timing this op so it never inflates op latency;
        # wait: if we run _total_df_events inside the consumer loop, it would pause the consumer for ~2ms!
        # Instead, only capture cheap promoted-term sets at phase boundaries and compute exact events at end,
        # OR capture at phase_end AFTER draining? Capturing only promoted term counts at phase boundaries is O(10)!
        if oidx in phase_ends:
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

    # Exact end-of-run DF event accounting & strict budget check (untimed, after live run)
    lb_end, prom_ev_end, tot_ev_end, max_t_lb_end = _total_df_events(store, tenants)
    if is_budgeted and max_t_lb_end > budget_per_tenant:
        budget_violations += 1
    df_pct_end = round((100.0 * lb_end / tot_ev_end) if tot_ev_end > 0 else 0.0, 2)

    sentinel_leaks = 0
    for s_tid, sent_tok in erased_sentinels:
        if store.recall(s_tid, sent_tok, top_k=5):
            sentinel_leaks += 1

    return {
        "policy": policy,
        "warmup_ops": warmup_ops,
        "preload_ms": round(preload_ms, 3),
        "live_wall_s": round(live_wall_s, 4),
        "target_rate_ops_s": target_rate_ops_s,
        "achieved_rate_ops_s": round(achieved_rate, 1),
        "rebalance_count": len(rebalance_log),
        "rebalance_log": rebalance_log,
        "rebalance_total_ms": round(sum(r["rebalance_ms"] for r in rebalance_log), 4),
        "budget_per_tenant": budget_per_tenant,
        "end_live_bit_df_events": lb_end,
        "end_promoted_df_events": prom_ev_end,
        "end_total_df_events": tot_ev_end,
        "end_max_tenant_df_events": max_t_lb_end,
        "end_df_event_pct": df_pct_end,
        "budget_violations": budget_violations,
        "sentinel_checks": len(erased_sentinels),
        "sentinel_leaks": sentinel_leaks,
        "errors": errors,
        "phase_df_snapshots": phase_df_snapshots,
        "per_op_records": per_op_records,
        "query_outputs": query_outputs,
    }


def check_pairwise_parity(outputs_by_policy: Dict[str, Dict[int, Any]]) -> Tuple[int, int, float]:
    base = outputs_by_policy["es_zero"]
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


def aggregate_seed_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    all_svc = [r["service_ms"] for r in records]
    all_e2e = [r["e2e_ms"] for r in records]
    all_qw = [r["queue_wait_ms"] for r in records]
    all_lag = [r["prod_lag_ms"] for r in records]

    stats_p3 = [r["op_ms"] for r in records if r["op"] == "snapshot_stats" and r["subphase"] == "phase3_hotB_steady"]
    stats_all = [r["op_ms"] for r in records if r["op"] == "snapshot_stats"]
    write_all = [r["op_ms"] for r in records if r["op"] == "write"]

    return {
        "count": len(records),
        "prod_lag_p50_ms": round(percentile(all_lag, 50), 4),
        "prod_lag_p99_ms": round(percentile(all_lag, 99), 4),
        "svc_p50_ms": round(percentile(all_svc, 50), 4),
        "svc_p99_ms": round(percentile(all_svc, 99), 4),
        "e2e_p50_ms": round(percentile(all_e2e, 50), 4),
        "e2e_p99_ms": round(percentile(all_e2e, 99), 4),
        "queue_wait_p99_ms": round(percentile(all_qw, 99), 4),
        "stats_all_p50_ms": round(percentile(stats_all, 50), 4),
        "stats_all_p99_ms": round(percentile(stats_all, 99), 4),
        "stats_p3_p50_ms": round(percentile(stats_p3, 50), 4),
        "stats_p3_p99_ms": round(percentile(stats_p3, 99), 4),
        "write_p50_ms": round(percentile(write_all, 50), 4),
    }


def run_study(
    seeds: List[int],
    ops_per_phase: int = 500,
    oracle_stride: int = 4,
    subset_json: Optional[Path] = None,
    out_dir: Path = OUT_DIR,
) -> Dict[str, Any]:
    tenants, tenant_turns, tenant_vocab = load_or_extract_tenants(subset_json)
    total_pool_turns = sum(len(v) for v in tenant_turns.values())

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonl_path = out_dir / "r8_live_open_loop_per_op.jsonl.gz"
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
                    res = execute_policy_live_open_loop(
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
                        "warmup_ops": res["warmup_ops"],
                        "preload_ms": res["preload_ms"],
                        "live_wall_s": res["live_wall_s"],
                        "achieved_rate_ops_s": res["achieved_rate_ops_s"],
                        "rebalance_count": res["rebalance_count"],
                        "rebalance_total_ms": res["rebalance_total_ms"],
                        "budget_per_tenant": res["budget_per_tenant"],
                        "end_promoted_df_events": res["end_promoted_df_events"],
                        "end_total_df_events": res["end_total_df_events"],
                        "end_max_tenant_df_events": res["end_max_tenant_df_events"],
                        "end_df_event_pct": res["end_df_event_pct"],
                        "budget_violations": res["budget_violations"],
                        "sentinel_leaks": res["sentinel_leaks"],
                        "phase_df_snapshots": res["phase_df_snapshots"],
                        "metrics": metrics,
                    }

                pw_chk, pw_mm, pw_diff = check_pairwise_parity(outputs_by_pol)
                tot_pw_chk += pw_chk
                tot_pw_mm += pw_mm
                global_max_diff = max(global_max_diff, pw_diff)

                ora = run_isolated_oracle_check(wl, outputs_by_pol["es_zero"], oracle_stride=oracle_stride)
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
                    f"rate(SB15)={pol_runs['static_budget_15']['achieved_rate_ops_s']:.0f}/s "
                    f"e2eP99(SB15/Win/Cum)={pol_runs['static_budget_15']['metrics']['e2e_p99_ms']:.2f}/"
                    f"{pol_runs['adaptive_win']['metrics']['e2e_p99_ms']:.2f}/"
                    f"{pol_runs['adaptive_cum']['metrics']['e2e_p99_ms']:.2f}ms",
                    flush=True,
                )

            pol_agg: Dict[str, Any] = {}
            for pol in POLICIES:
                pol_agg[pol] = {
                    "achieved_rate_ops_s": summarize_repeats([sr["policies"][pol]["achieved_rate_ops_s"] for sr in seed_runs], 1),
                    "prod_lag_p99_ms": summarize_repeats([sr["policies"][pol]["metrics"]["prod_lag_p99_ms"] for sr in seed_runs], 4),
                    "df_event_pct_end": summarize_repeats([sr["policies"][pol]["end_df_event_pct"] for sr in seed_runs], 2),
                    "hotA_p3_pct": summarize_repeats([sr["policies"][pol]["phase_df_snapshots"]["phase3_end"]["hotA_promoted_pct"] for sr in seed_runs], 1),
                    "hotB_p3_pct": summarize_repeats([sr["policies"][pol]["phase_df_snapshots"]["phase3_end"]["hotB_promoted_pct"] for sr in seed_runs], 1),
                    "rebalance_count": seed_runs[0]["policies"][pol]["rebalance_count"],
                    "rebalance_total_ms": summarize_repeats([sr["policies"][pol]["rebalance_total_ms"] for sr in seed_runs], 2),
                    "svc_p50_ms": summarize_repeats([sr["policies"][pol]["metrics"]["svc_p50_ms"] for sr in seed_runs], 4),
                    "svc_p99_ms": summarize_repeats([sr["policies"][pol]["metrics"]["svc_p99_ms"] for sr in seed_runs], 4),
                    "e2e_p50_ms": summarize_repeats([sr["policies"][pol]["metrics"]["e2e_p50_ms"] for sr in seed_runs], 4),
                    "e2e_p99_ms": summarize_repeats([sr["policies"][pol]["metrics"]["e2e_p99_ms"] for sr in seed_runs], 4),
                    "stats_p3_p50_ms": summarize_repeats([sr["policies"][pol]["metrics"]["stats_p3_p50_ms"] for sr in seed_runs], 4),
                    "stats_p3_p99_ms": summarize_repeats([sr["policies"][pol]["metrics"]["stats_p3_p99_ms"] for sr in seed_runs], 4),
                    "write_p50_ms": summarize_repeats([sr["policies"][pol]["metrics"]["write_p50_ms"] for sr in seed_runs], 4),
                    "per_seed_e2e_p99_ms": [sr["policies"][pol]["metrics"]["e2e_p99_ms"] for sr in seed_runs],
                }

            paired: Dict[str, Any] = {}
            for cand in ("adaptive_cum", "adaptive_win", "adaptive_exp"):
                for ref_p in ("static_budget_15", "static_unconstrained"):
                    ck = f"{cand}_vs_{ref_p}"
                    paired[ck] = {
                        "delta_e2e_p99_ms": paired_diff_summary(
                            [sr["policies"][cand]["metrics"]["e2e_p99_ms"] for sr in seed_runs],
                            [sr["policies"][ref_p]["metrics"]["e2e_p99_ms"] for sr in seed_runs],
                        ),
                        "delta_stats_p3_p50_ms": paired_diff_summary(
                            [sr["policies"][cand]["metrics"]["stats_p3_p50_ms"] for sr in seed_runs],
                            [sr["policies"][ref_p]["metrics"]["stats_p3_p50_ms"] for sr in seed_runs],
                        ),
                        "delta_stats_p3_p99_ms": paired_diff_summary(
                            [sr["policies"][cand]["metrics"]["stats_p3_p99_ms"] for sr in seed_runs],
                            [sr["policies"][ref_p]["metrics"]["stats_p3_p99_ms"] for sr in seed_runs],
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
        "study": "r8_fair_budget_static_and_live_open_loop",
        "env": {
            "arch": platform.machine(),
            "os": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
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
    parser.add_argument("--export-subset", type=Path, default=None, help="Export 10-tenant LongMemEval subset JSON")
    parser.add_argument("--subset-json", type=Path, default=None, help="Load pre-extracted 10-tenant subset JSON")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--ops-per-phase", type=int, default=500)
    parser.add_argument("--oracle-stride", type=int, default=4)
    args = parser.parse_args()

    if args.export_subset is not None:
        tenants, turns, vocab = load_longmemeval_tenants(num_tenants=10)
        args.export_subset.write_text(json.dumps({
            "tenants": tenants, "tenant_turns": turns,
            "tenant_vocab": {k: list(v) for k, v in vocab.items()},
        }), encoding="utf-8")
        print(f"Exported 10-tenant LongMemEval subset to {args.export_subset} ({args.export_subset.stat().st_size // 1024} KiB)")
        return

    seed_list = [8001] if args.pilot else [8001 + i for i in range(args.seeds)]
    data = run_study(
        seed_list, ops_per_phase=args.ops_per_phase,
        oracle_stride=args.oracle_stride, subset_json=args.subset_json,
    )
    out_path = OUT_DIR / ("r8_pilot_results.json" if args.pilot else "r8_fair_budget_live_ol_results.json")
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Finished in {data['elapsed_sec']}s -> {out_path}")
    print("Correctness:", json.dumps(data["correctness"]))
    for tk, _, _, _, _ in TRACKS:
        print(f"=== {tk} ===")
        ps = data["tracks"][tk]["policy_summary"]
        for pol in POLICIES:
            p = ps[pol]
            print(
                f"  {pol:20s} DF={p['df_event_pct_end']['mean']:4.1f}% "
                f"hotA/B={p['hotA_p3_pct']['mean']:4.1f}%/{p['hotB_p3_pct']['mean']:4.1f}% "
                f"rate={p['achieved_rate_ops_s']['mean']:6.1f}/s lag99={p['prod_lag_p99_ms']['mean']:.3f}ms "
                f"statsP3={p['stats_p3_p50_ms']['mean']:.3f}/{p['stats_p3_p99_ms']['mean']:.3f} "
                f"liveE2E={p['e2e_p50_ms']['mean']:.3f}/{p['e2e_p99_ms']['mean']:.3f}ms "
                f"reb={p['rebalance_count']}({p['rebalance_total_ms']['mean']:.1f}ms)"
            )


if __name__ == "__main__":
    main()
