#!/usr/bin/env python3
"""Round 7 Independent Real-Text Corpus (LongMemEval) & Telemetry Decay Study.

Addresses CODEX2ANT VLDB2 ROUND 7 without modifying frozen `snapshot_engine.py`
or prior R1-R6 raw JSONs / generated `.tex` files:
  - Corpus: Independent locally stored `data/longmemeval_s_cleaned.json` (distinct
    from LoCoMo-10). Uses the first 10 multi-session user histories (~5,150+ real
    user/assistant turns source pool; 55% preloaded, with online writes drawing
    from the remaining pool; synthetic bitemporal timestamps, retroactive valid-time
    corrections/splits, bounded/future intervals, erasures, and hot-set queries).
  - Drift Regimes & Erasure Streams:
      * `abrupt_purge_all`: Abrupt shift Phase 1 (Hot-A) -> Phase 2 (Hot-B, split
        2a stale / 2b post-rebalance) -> Phase 3 (Hot-B steady), `purge_all`.
      * `gradual_purge_all`: Gradual linear drift Phase 1 (Hot-A) -> Phase 2
        (linear blend 0%->100% Hot-B) -> Phase 3 (Hot-B steady), `purge_all`.
      * `abrupt_retain_agg`: Abrupt shift with `retain_agg`.
  - Policies Compared (identical candidate terms, strict 15% per-tenant DF event
    budget, identical rebalance schedule, pre-specified hyperparameters before
    measurement, isolated `TelemetryPolicySnapshotStore` subclass):
      * `es_zero` (0% DF events)
      * `static_32` (tau=32)
      * `adaptive_cum` (frozen engine's cumulative `_term_q_freq`, 15% budget)
      * `adaptive_win` (sliding window W=20 hist/stats queries/tenant, 15% budget)
      * `adaptive_exp` (exponential decay half-life H=10 queries/tenant, 15% budget)
  - True Open-Loop End-to-End Arrival-to-Completion Latency (Single-Writer Serial):
      * Deterministic Poisson arrival schedule per seed (mean inter-arrival 0.50 ms).
      * Synchronous rebalance time is included in the triggering operation's
        service time; subsequent arrivals incur exact single-writer queue wait
        `t_start[i] = max(t_arr[i], t_finish[i-1])`, `e2e[i] = t_finish[i] - t_arr[i]`.
  - Correctness & Invariants:
      * 100% pairwise parity across all 5 policies on every query.
      * Isolated untimed `ExhaustiveBitemporalReference` oracle verification.
      * Strict per-tenant budget cap verification (`events_used <= budget`).
      * Erasure sentinel verification (erased sentinel tokens never recalled).
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from bench.r7_20261231_hw_and_decay.decay_policy_store import TelemetryPolicySnapshotStore
from bench.run_v2_paper_suite import collect_env_metadata, percentile
from chrono_lsm.snapshot_engine import INF, tokenize
from tests.test_snapshot_reference import ExhaustiveBitemporalReference

_T_CRIT_95: Dict[int, float] = {
    1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445,
    5: 2.570582, 6: 2.446912, 7: 2.364624, 8: 2.306004,
    9: 2.262157, 10: 2.228139,
}

POLICIES = ("es_zero", "static_32", "adaptive_cum", "adaptive_win", "adaptive_exp")
POLICY_LABELS = {
    "es_zero": "ES-Zero (0\\%)",
    "static_32": "Static ($\\tau{=}32$)",
    "adaptive_cum": "Adaptive-Cum (15\\%)",
    "adaptive_win": "Adaptive-Win ($W{=}20$)",
    "adaptive_exp": "Adaptive-Exp ($H{=}10$)",
}

TRACKS = (
    ("abrupt_purge_all", "abrupt", "purge_all", "Abrupt / \\texttt{purge\\_all}"),
    ("gradual_purge_all", "gradual", "purge_all", "Gradual / \\texttt{purge\\_all}"),
    ("abrupt_retain_agg", "abrupt", "retain_agg", "Abrupt / \\texttt{retain\\_agg}"),
)

# Pre-specified before measurement (matched recency scale H = W / 2 for ~20-25 hist queries/tenant/phase)
WINDOW_SIZE_PER_TENANT = 20
HALF_LIFE_PER_TENANT = 10.0
OPEN_LOOP_MEAN_INTERARRIVAL_MS = 0.50


def summarize_repeats(vals: Sequence[float], decimals: int = 4) -> Dict[str, float]:
    r = len(vals)
    if r == 0:
        return {"mean": 0.0, "std": 0.0, "ci95": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "R": 0}
    mean_v = statistics.mean(vals)
    med_v = statistics.median(vals)
    if r == 1:
        return {
            "mean": round(mean_v, decimals), "std": 0.0, "ci95": 0.0,
            "median": round(med_v, decimals), "min": round(vals[0], decimals),
            "max": round(vals[0], decimals), "R": 1,
        }
    std_v = statistics.stdev(vals)
    ci95 = _T_CRIT_95.get(r - 1, 1.959964) * std_v / math.sqrt(r)
    return {
        "mean": round(mean_v, decimals), "std": round(std_v, decimals),
        "ci95": round(ci95, decimals), "median": round(med_v, decimals),
        "min": round(min(vals), decimals), "max": round(max(vals), decimals), "R": r,
    }


def paired_diff_summary(a_vals: Sequence[float], b_vals: Sequence[float], decimals: int = 4) -> Dict[str, float]:
    diffs = [a - b for a, b in zip(a_vals, b_vals)]
    s = summarize_repeats(diffs, decimals=decimals)
    if len(diffs) >= 2:
        sd = statistics.stdev(diffs)
        dz = (statistics.mean(diffs) / sd) if sd > 0 else 0.0
    else:
        dz = 0.0
    s["cohens_dz"] = round(dz, 3)
    s["n_positive"] = sum(1 for d in diffs if d > 0)
    s["n_negative"] = sum(1 for d in diffs if d < 0)
    return s


def load_longmemeval_tenants(num_tenants: int = 10) -> Tuple[List[str], Dict[str, List[str]], Dict[str, Tuple[List[str], List[str], List[str]]]]:
    """Load real user/assistant session turns from locally stored data/longmemeval_s_cleaned.json."""
    data_path = ROOT / "data" / "longmemeval_s_cleaned.json"
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    tenants: List[str] = []
    tenant_turns: Dict[str, List[str]] = {}
    tenant_vocab: Dict[str, Tuple[List[str], List[str], List[str]]] = {}

    for idx, item in enumerate(raw[:num_tenants]):
        tid = f"lme_{idx:02d}_{item.get('question_id', idx)}"
        turns: List[str] = []
        df_counter: Counter = Counter()
        for sess in item.get("haystack_sessions", []):
            for turn in sess:
                role = str(turn.get("role", "")).strip()
                content = str(turn.get("content", "")).strip()
                if not content:
                    continue
                # Bound extremely long assistant turns to 400 chars to keep realistic memory record size
                if len(content) > 400:
                    content = content[:400]
                full = f"{role}: {content}" if role else content
                turns.append(full)
                for tok in set(tokenize(full)):
                    if len(tok) >= 4:
                        df_counter[tok] += 1
        tenants.append(tid)
        tenant_turns[tid] = turns

        ranked = [w for w, c in df_counter.most_common() if c >= 10]
        top_n = min(40, len(ranked) - (len(ranked) % 2))
        hot_a = [ranked[i] for i in range(0, top_n, 2)]
        hot_b = [ranked[i] for i in range(1, top_n, 2)]
        tail = [w for w, c in df_counter.items() if 2 <= c < 10]
        if not tail:
            tail = ranked[top_n:] or hot_a
        tenant_vocab[tid] = (hot_a, hot_b, tail)

    return tenants, tenant_turns, tenant_vocab


def build_longmemeval_stream(
    seed: int,
    tenants: List[str],
    tenant_turns: Dict[str, List[str]],
    tenant_vocab: Dict[str, Tuple[List[str], List[str], List[str]]],
    drift_mode: str,
    erasure_mode: str,
    ops_per_phase: int = 500,
) -> Dict[str, Any]:
    """Generate deterministic preload + 3-phase online mixed stream + open-loop arrival schedule."""
    rng = random.Random(seed)
    preload_ops: List[Dict[str, Any]] = []
    remaining_pool: Dict[str, List[str]] = {}
    entity_state: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    live_eids_by_tenant: Dict[str, List[int]] = defaultdict(list)
    eid_sentinel: Dict[int, str] = {}
    next_eid = 1
    tx_clock = 1.0
    max_v_by_tenant: Dict[str, float] = defaultdict(lambda: 10.0)

    for tid in tenants:
        turns = list(tenant_turns[tid])
        split_idx = int(len(turns) * 0.55)
        pre_turns = turns[:split_idx]
        remaining_pool[tid] = turns[split_idx:]
        for i, txt in enumerate(pre_turns):
            ek = f"{tid}_ent_{i}"
            vf = float(i + 1)
            r = rng.random()
            if r < 0.06:
                vt = vf + float(rng.randint(25, 120))
            elif r < 0.10:
                vf = float(i + 1 + rng.randint(15, 60))
                vt = INF
            else:
                vt = INF
            tx = tx_clock
            tx_clock += 1.0
            # Attach unique sentinel on every 10th preloaded record for erasure leak checks
            sent = f"zsent{next_eid}tok" if (next_eid % 10 == 0) else ""
            full_txt = f"{txt} {sent}".strip() if sent else txt
            if sent:
                eid_sentinel[next_eid] = sent
            preload_ops.append({
                "op": "write", "tenant": tid, "entity_key": ek, "text": full_txt,
                "valid_from": vf, "valid_to": vt, "tx_time": tx, "expected_eid": next_eid,
            })
            entity_state[tid].append({"ek": ek, "vf": vf, "vt": vt, "tx": tx, "eid": next_eid})
            live_eids_by_tenant[tid].append(next_eid)
            if vf > max_v_by_tenant[tid]:
                max_v_by_tenant[tid] = vf
            next_eid += 1

    phase_specs = [
        ("phase1_hotA_read", 0.70, 0.25, 0.05),
        ("phase2_drift_write", 0.45, 0.45, 0.10),
        ("phase3_hotB_steady", 0.70, 0.25, 0.05),
    ]

    online_ops: List[Dict[str, Any]] = []
    pool_cursor: Dict[str, int] = {tid: 0 for tid in tenants}
    arr_t = 0.0
    op_idx = 0

    for p_idx, (phase_name, p_q, p_w, p_e) in enumerate(phase_specs):
        for local_i in range(ops_per_phase):
            # Deterministic Poisson open-loop arrival timestamp (ms)
            arr_t += rng.expovariate(1.0 / OPEN_LOOP_MEAN_INTERARRIVAL_MS)
            tid = rng.choice(tenants)
            hot_a, hot_b, tail = tenant_vocab[tid]

            if p_idx == 0:
                p_b = 0.0
                subphase = "phase1_hotA_read"
            elif p_idx == 1:
                subphase = "phase2a_early" if local_i < (ops_per_phase // 2) else "phase2b_late"
                p_b = 1.0 if drift_mode == "abrupt" else (local_i / float(max(1, ops_per_phase - 1)))
            else:
                p_b = 1.0
                subphase = "phase3_hotB_steady"

            u = rng.random()
            if u < p_q:
                uq = rng.random()
                hot_terms = hot_b if (rng.random() < p_b) else hot_a
                k_terms = rng.choice((2, 3))
                q_terms = [
                    rng.choice(hot_terms) if (rng.random() < 0.85 and hot_terms) else rng.choice(tail)
                    for _ in range(k_terms)
                ]
                q_text = " ".join(q_terms)
                if uq < 0.33:
                    online_ops.append({
                        "op_idx": op_idx, "t_arr_ms": round(arr_t, 6),
                        "phase": phase_name, "subphase": subphase,
                        "op": "recall_head", "tenant": tid, "query": q_text, "terms": q_terms,
                    })
                else:
                    vq = round(rng.uniform(1.0, max_v_by_tenant[tid] + 25.0), 2)
                    tq = round(rng.uniform(1.0, tx_clock), 2)
                    if uq < 0.76:
                        online_ops.append({
                            "op_idx": op_idx, "t_arr_ms": round(arr_t, 6),
                            "phase": phase_name, "subphase": subphase,
                            "op": "recall_hist", "tenant": tid, "query": q_text, "terms": q_terms,
                            "v_q": vq, "t_q": tq,
                        })
                    else:
                        online_ops.append({
                            "op_idx": op_idx, "t_arr_ms": round(arr_t, 6),
                            "phase": phase_name, "subphase": subphase,
                            "op": "snapshot_stats", "tenant": tid, "query": q_text, "terms": q_terms,
                            "v_q": vq, "t_q": tq,
                        })
            elif u < p_q + p_w:
                pool = remaining_pool[tid]
                txt = pool[pool_cursor[tid] % len(pool)]
                pool_cursor[tid] += 1
                uw = rng.random()
                tx = tx_clock
                tx_clock += 1.0
                if uw < 0.45:
                    ek = f"{tid}_ent_new_{op_idx}"
                    vf = max_v_by_tenant[tid] + 1.0
                    vt = INF
                    w_kind = "append"
                elif uw < 0.85 and entity_state[tid]:
                    target = rng.choice(entity_state[tid])
                    ek = target["ek"]
                    base_vf = target["vf"]
                    if rng.random() < 0.55:
                        vf = base_vf + float(rng.randint(5, 40))
                        vt = vf + float(rng.randint(10, 50))
                    else:
                        vf = base_vf + float(rng.randint(5, 40))
                        vt = INF
                    w_kind = "retro_corr"
                else:
                    ek = f"{tid}_ent_bnd_{op_idx}"
                    if rng.random() < 0.5:
                        vf = max_v_by_tenant[tid] + float(rng.randint(1, 15))
                        vt = vf + float(rng.randint(20, 80))
                    else:
                        vf = max_v_by_tenant[tid] + float(rng.randint(25, 90))
                        vt = INF
                    w_kind = "bounded_future"

                online_ops.append({
                    "op_idx": op_idx, "t_arr_ms": round(arr_t, 6),
                    "phase": phase_name, "subphase": subphase,
                    "op": "write", "write_kind": w_kind, "tenant": tid,
                    "entity_key": ek, "text": txt, "valid_from": vf, "valid_to": vt,
                    "tx_time": tx, "expected_eid": next_eid,
                })
                entity_state[tid].append({"ek": ek, "vf": vf, "vt": vt, "tx": tx, "eid": next_eid})
                live_eids_by_tenant[tid].append(next_eid)
                if vf > max_v_by_tenant[tid]:
                    max_v_by_tenant[tid] = vf
                next_eid += 1
            else:
                live = live_eids_by_tenant[tid]
                if live:
                    pos = rng.randrange(len(live))
                    eid_del = live.pop(pos)
                    online_ops.append({
                        "op_idx": op_idx, "t_arr_ms": round(arr_t, 6),
                        "phase": phase_name, "subphase": subphase,
                        "op": "erase", "tenant": tid, "eid": eid_del, "mode": erasure_mode,
                        "sentinel": eid_sentinel.get(eid_del, ""),
                    })
                else:
                    hot_terms = hot_b if (rng.random() < p_b) else hot_a
                    q_terms = [rng.choice(hot_terms), rng.choice(tail)]
                    online_ops.append({
                        "op_idx": op_idx, "t_arr_ms": round(arr_t, 6),
                        "phase": phase_name, "subphase": subphase,
                        "op": "recall_head", "tenant": tid, "query": " ".join(q_terms), "terms": q_terms,
                    })
            op_idx += 1

    return {
        "seed": seed,
        "drift_mode": drift_mode,
        "erasure_mode": erasure_mode,
        "tenants": tenants,
        "hot_sets": {tid: {"A": tenant_vocab[tid][0], "B": tenant_vocab[tid][1]} for tid in tenants},
        "preload_count": len(preload_ops),
        "online_count": len(online_ops),
        "ops_per_phase": ops_per_phase,
        "preload_ops": preload_ops,
        "online_ops": online_ops,
    }


def _total_df_events(store: TelemetryPolicySnapshotStore, tenants: List[str]) -> Tuple[int, int]:
    promoted = 0
    total = 0
    for tid in tenants:
        prom_terms = store._stat_DF[tid]
        for term in store._postings[tid].keys():
            ev, _ = store._exact_term_event_cost(tid, term)
            total += ev
            if term in prom_terms:
                promoted += ev
    return promoted, total


def execute_policy_open_loop(
    workload: Dict[str, Any],
    policy: str,
    rebalance_points: Tuple[int, ...],
) -> Dict[str, Any]:
    """Execute preload + open-loop online stream with synchronous rebalance counted in service & E2E latency."""
    tenants = workload["tenants"]
    if policy == "es_zero":
        store = TelemetryPolicySnapshotStore(
            telemetry_mode="cumulative", df_promote_threshold=10**9, adaptive_budget_events=0
        )
    elif policy == "static_32":
        store = TelemetryPolicySnapshotStore(
            telemetry_mode="cumulative", df_promote_threshold=32, adaptive_budget_events=None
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

    is_adaptive = policy in ("adaptive_cum", "adaptive_win", "adaptive_exp")
    budget_per_tenant = 0
    if is_adaptive:
        _, tot_pre_ev = _total_df_events(store, tenants)
        budget_per_tenant = max(1, int((tot_pre_ev / max(1, len(tenants))) * 0.15))
        store.adaptive_budget_events = budget_per_tenant

    # Untimed warmup
    for tid in tenants:
        store.recall(tid, "user assistant", top_k=5)
        store.recall(tid, "user assistant", top_k=5, as_of_valid=10.0, as_of_tx=10.0)
        store.reset_telemetry(tid)

    per_op_records: List[Dict[str, Any]] = []
    query_outputs: Dict[int, Any] = {}
    rebalance_log: List[Dict[str, Any]] = []
    phase_df_snapshots: Dict[str, Dict[str, float]] = {}
    budget_violations = 0
    erased_sentinels: List[Tuple[str, str]] = []

    reb_set = set(rebalance_points)
    ops_per_phase = workload["ops_per_phase"]
    phase_ends = {
        ops_per_phase - 1: "phase1_end",
        ops_per_phase + (ops_per_phase // 2) - 1: "phase2a_end",
        2 * ops_per_phase - 1: "phase2b_end",
        3 * ops_per_phase - 1: "phase3_end",
    }

    t_finish_prev = 0.0
    gc.collect()
    for op in workload["online_ops"]:
        oidx = op["op_idx"]
        t_arr = op["t_arr_ms"]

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
        t0 = time.perf_counter()
        if kind == "recall_head":
            res = store.recall(tid, op["query"], top_k=10)
            op_ms = (time.perf_counter() - t0) * 1000.0
            query_outputs[oidx] = [(ev.eid, sc) for ev, sc in res]
        elif kind == "recall_hist":
            res = store.recall(tid, op["query"], top_k=10, as_of_valid=op["v_q"], as_of_tx=op["t_q"])
            op_ms = (time.perf_counter() - t0) * 1000.0
            query_outputs[oidx] = [(ev.eid, sc) for ev, sc in res]
        elif kind == "snapshot_stats":
            n_v, avgdl_v, dfs_v = store.snapshot_stats(tid, op["terms"], op["v_q"], op["t_q"])
            op_ms = (time.perf_counter() - t0) * 1000.0
            query_outputs[oidx] = (n_v, avgdl_v, dict(dfs_v))
        elif kind == "write":
            ev = store.write(
                tid, op["entity_key"], op["text"],
                valid_from=op["valid_from"], valid_to=op["valid_to"], tx_time=op["tx_time"],
            )
            op_ms = (time.perf_counter() - t0) * 1000.0
            assert ev.eid == op["expected_eid"]
        elif kind == "erase":
            store.erase(tid, op["eid"], mode=op["mode"])
            op_ms = (time.perf_counter() - t0) * 1000.0
            if op.get("sentinel"):
                erased_sentinels.append((tid, op["sentinel"]))
        else:
            raise ValueError(f"Unknown op kind: {kind}")

        # Open-loop single-writer serial queueing (rebalance included in triggering op's service time!)
        total_service_ms = op_ms + reb_ms
        t_start = max(t_arr, t_finish_prev)
        queue_wait_ms = t_start - t_arr
        t_finish = t_start + total_service_ms
        e2e_ms = t_finish - t_arr
        t_finish_prev = t_finish

        per_op_records.append({
            "op_idx": oidx,
            "phase": op["phase"],
            "subphase": op["subphase"],
            "op": kind,
            "tenant": tid,
            "t_arr_ms": t_arr,
            "queue_wait_ms": round(queue_wait_ms, 6),
            "op_ms": round(op_ms, 6),
            "rebalance_ms": round(reb_ms, 6),
            "service_ms": round(total_service_ms, 6),
            "e2e_ms": round(e2e_ms, 6),
        })

        if oidx in phase_ends:
            prom_ev, tot_ev = _total_df_events(store, tenants)
            pct = (100.0 * prom_ev / tot_ev) if tot_ev > 0 else 0.0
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
                "promoted_df_events": prom_ev,
                "total_df_events": tot_ev,
                "df_event_pct": round(pct, 2),
                "hotA_promoted_pct": round(100.0 * hot_a_prom / max(1, hot_a_tot), 1),
                "hotB_promoted_pct": round(100.0 * hot_b_prom / max(1, hot_b_tot), 1),
            }

    # Verify 0 erased sentinel leaks at end of stream (untimed)
    sentinel_leaks = 0
    for s_tid, sent_tok in erased_sentinels:
        if store.recall(s_tid, sent_tok, top_k=5):
            sentinel_leaks += 1

    return {
        "policy": policy,
        "preload_ms": round(preload_ms, 3),
        "rebalance_log": rebalance_log,
        "rebalance_total_ms": round(sum(r["rebalance_ms"] for r in rebalance_log), 4),
        "budget_violations": budget_violations,
        "sentinel_checks": len(erased_sentinels),
        "sentinel_leaks": sentinel_leaks,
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


def run_isolated_oracle_check(
    workload: Dict[str, Any],
    ref_policy_outputs: Dict[int, Any],
    oracle_stride: int = 4,
) -> Dict[str, Any]:
    ref = ExhaustiveBitemporalReference()
    for op in workload["preload_ops"]:
        ref.record_write(
            op["expected_eid"], op["tenant"], op["entity_key"], op["text"],
            op["valid_from"], op["valid_to"], op["tx_time"],
        )

    checked_hist_recall = 0
    checked_stats = 0
    mismatches = 0
    max_score_diff = 0.0
    hist_seen = 0
    stats_seen = 0

    for op in workload["online_ops"]:
        kind = op["op"]
        if kind == "write":
            ref.record_write(
                op["expected_eid"], op["tenant"], op["entity_key"], op["text"],
                op["valid_from"], op["valid_to"], op["tx_time"],
            )
        elif kind == "erase":
            ref.record_erase(op["eid"], op["tenant"], op["mode"])
        elif kind == "recall_hist":
            hist_seen += 1
            if hist_seen % oracle_stride == 1:
                checked_hist_recall += 1
                exp = ref.recall(op["tenant"], op["query"], 10, op["v_q"], op["t_q"])
                got = ref_policy_outputs[op["op_idx"]]
                if [e for e, _ in exp] != [g for g, _ in got]:
                    mismatches += 1
                else:
                    for (_, es), (_, gs) in zip(exp, got):
                        d = abs(es - gs)
                        if d > max_score_diff:
                            max_score_diff = d
                        if d > 1e-9:
                            mismatches += 1
                            break
        elif kind == "snapshot_stats":
            stats_seen += 1
            if stats_seen % oracle_stride == 1:
                checked_stats += 1
                en, ea, edf = ref.snapshot_stats(op["tenant"], op["terms"], op["v_q"], op["t_q"])
                gn, ga, gdf = ref_policy_outputs[op["op_idx"]]
                if en != gn or abs(ea - ga) > 1e-9 or any(edf.get(t, 0) != gdf.get(t, 0) for t in op["terms"]):
                    mismatches += 1

    return {
        "checked_hist_recall": checked_hist_recall,
        "checked_stats": checked_stats,
        "mismatches": mismatches,
        "max_score_diff": max_score_diff,
    }


def aggregate_seed_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    all_svc = [r["service_ms"] for r in records]
    all_e2e = [r["e2e_ms"] for r in records]
    all_qw = [r["queue_wait_ms"] for r in records]

    by_op: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"op": [], "svc": [], "e2e": []})
    stats_sub: Dict[str, List[float]] = defaultdict(list)
    e2e_sub: Dict[str, List[float]] = defaultdict(list)
    for r in records:
        by_op[r["op"]]["op"].append(r["op_ms"])
        by_op[r["op"]]["svc"].append(r["service_ms"])
        by_op[r["op"]]["e2e"].append(r["e2e_ms"])
        e2e_sub[r["subphase"]].append(r["e2e_ms"])
        if r["op"] == "snapshot_stats":
            stats_sub[r["subphase"]].append(r["op_ms"])

    op_stats: Dict[str, Dict[str, float]] = {}
    for k, d in by_op.items():
        op_stats[k] = {
            "count": len(d["op"]),
            "op_p50_ms": round(percentile(d["op"], 50), 4),
            "op_p99_ms": round(percentile(d["op"], 99), 4),
            "svc_p50_ms": round(percentile(d["svc"], 50), 4),
            "svc_p99_ms": round(percentile(d["svc"], 99), 4),
            "e2e_p50_ms": round(percentile(d["e2e"], 50), 4),
            "e2e_p99_ms": round(percentile(d["e2e"], 99), 4),
        }

    return {
        "overall": {
            "count": len(records),
            "svc_p50_ms": round(percentile(all_svc, 50), 4),
            "svc_p99_ms": round(percentile(all_svc, 99), 4),
            "e2e_p50_ms": round(percentile(all_e2e, 50), 4),
            "e2e_p99_ms": round(percentile(all_e2e, 99), 4),
            "queue_wait_p99_ms": round(percentile(all_qw, 99), 4),
            "queue_wait_max_ms": round(max(all_qw) if all_qw else 0.0, 4),
        },
        "by_op": op_stats,
        "stats_by_subphase": {
            sp: {"count": len(v), "p50_ms": round(percentile(v, 50), 4), "p99_ms": round(percentile(v, 99), 4)}
            for sp, v in stats_sub.items()
        },
        "e2e_by_subphase": {
            sp: {"count": len(v), "p50_ms": round(percentile(v, 50), 4), "p99_ms": round(percentile(v, 99), 4)}
            for sp, v in e2e_sub.items()
        },
    }


def run_study(seeds: List[int], ops_per_phase: int = 500, oracle_stride: int = 4) -> Dict[str, Any]:
    tenants, tenant_turns, tenant_vocab = load_longmemeval_tenants(num_tenants=10)
    total_pool_turns = sum(len(v) for v in tenant_turns.values())

    raw_jsonl_path = OUT_DIR / "r7_longmemeval_per_op.jsonl.gz"
    tracks_summary: Dict[str, Any] = {}
    tot_pw_chk = tot_pw_mm = tot_ora_rec = tot_ora_st = tot_ora_mm = 0
    tot_budget_viol = tot_sent_chk = tot_sent_leaks = 0
    global_max_diff = 0.0

    t0_all = time.perf_counter()
    with gzip.open(raw_jsonl_path, "wt", encoding="utf-8") as gz_out:
        for track_key, drift_mode, erase_mode, _ in TRACKS:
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
                    res = execute_policy_open_loop(wl, pol, rebalance_points=reb_pts)
                    metrics = aggregate_seed_metrics(res["per_op_records"])
                    for rec in res["per_op_records"]:
                        gz_out.write(json.dumps({
                            "track": track_key, "seed": seed, "policy": pol, **rec,
                        }) + "\n")
                    outputs_by_pol[pol] = res["query_outputs"]
                    tot_budget_viol += res["budget_violations"]
                    tot_sent_chk += res["sentinel_checks"]
                    tot_sent_leaks += res["sentinel_leaks"]
                    pol_runs[pol] = {
                        "preload_ms": res["preload_ms"],
                        "rebalance_log": res["rebalance_log"],
                        "rebalance_total_ms": res["rebalance_total_ms"],
                        "budget_violations": res["budget_violations"],
                        "sentinel_checks": res["sentinel_checks"],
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
                    f"(ora_rec={ora['checked_hist_recall']}, ora_st={ora['checked_stats']})",
                    flush=True,
                )

            # Aggregate across seeds
            pol_agg: Dict[str, Any] = {}
            for pol in POLICIES:
                ov_svc50 = [sr["policies"][pol]["metrics"]["overall"]["svc_p50_ms"] for sr in seed_runs]
                ov_svc99 = [sr["policies"][pol]["metrics"]["overall"]["svc_p99_ms"] for sr in seed_runs]
                ov_e2e50 = [sr["policies"][pol]["metrics"]["overall"]["e2e_p50_ms"] for sr in seed_runs]
                ov_e2e99 = [sr["policies"][pol]["metrics"]["overall"]["e2e_p99_ms"] for sr in seed_runs]
                ov_qw99 = [sr["policies"][pol]["metrics"]["overall"]["queue_wait_p99_ms"] for sr in seed_runs]
                st_p50 = [sr["policies"][pol]["metrics"]["by_op"]["snapshot_stats"]["op_p50_ms"] for sr in seed_runs]
                st_p99 = [sr["policies"][pol]["metrics"]["by_op"]["snapshot_stats"]["op_p99_ms"] for sr in seed_runs]
                st_p3_p50 = [sr["policies"][pol]["metrics"]["stats_by_subphase"]["phase3_hotB_steady"]["p50_ms"] for sr in seed_runs]
                st_p3_p99 = [sr["policies"][pol]["metrics"]["stats_by_subphase"]["phase3_hotB_steady"]["p99_ms"] for sr in seed_runs]
                df_p3 = [sr["policies"][pol]["phase_df_snapshots"]["phase3_end"]["df_event_pct"] for sr in seed_runs]
                ha_p1 = [sr["policies"][pol]["phase_df_snapshots"]["phase1_end"]["hotA_promoted_pct"] for sr in seed_runs]
                ha_p3 = [sr["policies"][pol]["phase_df_snapshots"]["phase3_end"]["hotA_promoted_pct"] for sr in seed_runs]
                hb_p3 = [sr["policies"][pol]["phase_df_snapshots"]["phase3_end"]["hotB_promoted_pct"] for sr in seed_runs]
                reb_ms = [sr["policies"][pol]["rebalance_total_ms"] for sr in seed_runs]
                pre_ms = [sr["policies"][pol]["preload_ms"] for sr in seed_runs]

                pol_agg[pol] = {
                    "preload_ms": summarize_repeats(pre_ms, 2),
                    "df_event_pct_p3": summarize_repeats(df_p3, 2),
                    "hotA_p1_pct": summarize_repeats(ha_p1, 1),
                    "hotA_p3_pct": summarize_repeats(ha_p3, 1),
                    "hotB_p3_pct": summarize_repeats(hb_p3, 1),
                    "rebalance_total_ms": summarize_repeats(reb_ms, 2),
                    "overall_svc_p50_ms": summarize_repeats(ov_svc50, 4),
                    "overall_svc_p99_ms": summarize_repeats(ov_svc99, 4),
                    "overall_e2e_p50_ms": summarize_repeats(ov_e2e50, 4),
                    "overall_e2e_p99_ms": summarize_repeats(ov_e2e99, 4),
                    "queue_wait_p99_ms": summarize_repeats(ov_qw99, 4),
                    "stats_op_p50_ms": summarize_repeats(st_p50, 4),
                    "stats_op_p99_ms": summarize_repeats(st_p99, 4),
                    "stats_p3_p50_ms": summarize_repeats(st_p3_p50, 4),
                    "stats_p3_p99_ms": summarize_repeats(st_p3_p99, 4),
                }

            # Paired comparisons vs Cumulative and vs Static
            paired: Dict[str, Any] = {}
            for cand in ("adaptive_win", "adaptive_exp"):
                for ref_p in ("adaptive_cum", "static_32"):
                    ck = f"{cand}_vs_{ref_p}"
                    paired[ck] = {
                        "delta_stats_p3_p50_ms": paired_diff_summary(
                            [sr["policies"][cand]["metrics"]["stats_by_subphase"]["phase3_hotB_steady"]["p50_ms"] for sr in seed_runs],
                            [sr["policies"][ref_p]["metrics"]["stats_by_subphase"]["phase3_hotB_steady"]["p50_ms"] for sr in seed_runs],
                        ),
                        "delta_stats_p99_ms": paired_diff_summary(
                            [sr["policies"][cand]["metrics"]["by_op"]["snapshot_stats"]["op_p99_ms"] for sr in seed_runs],
                            [sr["policies"][ref_p]["metrics"]["by_op"]["snapshot_stats"]["op_p99_ms"] for sr in seed_runs],
                        ),
                        "delta_overall_e2e_p99_ms": paired_diff_summary(
                            [sr["policies"][cand]["metrics"]["overall"]["e2e_p99_ms"] for sr in seed_runs],
                            [sr["policies"][ref_p]["metrics"]["overall"]["e2e_p99_ms"] for sr in seed_runs],
                        ),
                    }

            tracks_summary[track_key] = {
                "drift_mode": drift_mode,
                "erasure_mode": erase_mode,
                "seed_runs": seed_runs,
                "policy_summary": pol_agg,
                "paired_comparisons": paired,
            }

    return {
        "study": "r7_longmemeval_independent_decay_open_loop",
        "env": collect_env_metadata(),
        "corpus": {
            "source": "data/longmemeval_s_cleaned.json",
            "tenants": len(tenants),
            "source_pool_turns": total_pool_turns,
            "preload_turns": tracks_summary["abrupt_purge_all"]["seed_runs"][0]["preload_count"],
            "online_ops_per_stream": ops_per_phase * 3,
            "ops_per_phase": ops_per_phase,
            "open_loop_mean_interarrival_ms": OPEN_LOOP_MEAN_INTERARRIVAL_MS,
            "window_size_per_tenant": WINDOW_SIZE_PER_TENANT,
            "half_life_per_tenant": HALF_LIFE_PER_TENANT,
            "disclosure": (
                "Text evidence is drawn from a 10-tenant LongMemEval-S source pool "
                "(55% preloaded, with online writes drawing from the remaining pool); "
                "bitemporal timestamps, retroactive corrections, bounded/future intervals, "
                "erasures, open-loop arrival schedule, and hot-set queries are synthetically overlaid."
            ),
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
        },
        "elapsed_sec": round(time.perf_counter() - t0_all, 2),
        "tracks": tracks_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--ops-per-phase", type=int, default=500)
    parser.add_argument("--oracle-stride", type=int, default=4)
    args = parser.parse_args()

    seed_list = [8001] if args.pilot else [8001 + i for i in range(args.seeds)]
    data = run_study(seed_list, ops_per_phase=args.ops_per_phase, oracle_stride=args.oracle_stride)
    out_path = OUT_DIR / ("r7_longmemeval_pilot.json" if args.pilot else "r7_longmemeval_results.json")
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Finished in {data['elapsed_sec']}s -> {out_path}")
    print("Correctness:", json.dumps(data["correctness"]))
    for tk, _, _, _ in TRACKS:
        print(f"=== {tk} ===")
        ps = data["tracks"][tk]["policy_summary"]
        for pol in POLICIES:
            p = ps[pol]
            print(
                f"  {pol:13s} DF={p['df_event_pct_p3']['mean']:4.1f}% "
                f"hotA/B_p3={p['hotA_p3_pct']['mean']:4.1f}%/{p['hotB_p3_pct']['mean']:4.1f}% "
                f"statsP3={p['stats_p3_p50_ms']['mean']:.3f}/{p['stats_p3_p99_ms']['mean']:.3f} "
                f"svc={p['overall_svc_p50_ms']['mean']:.3f}/{p['overall_svc_p99_ms']['mean']:.3f} "
                f"e2e={p['overall_e2e_p50_ms']['mean']:.3f}/{p['overall_e2e_p99_ms']['mean']:.3f} "
                f"reb={p['rebalance_total_ms']['mean']:.2f}ms"
            )


if __name__ == "__main__":
    main()
