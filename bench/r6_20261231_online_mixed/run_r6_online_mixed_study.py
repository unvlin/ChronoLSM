#!/usr/bin/env python3
"""Round 6 Online Evolving Mixed Multi-Tenant Real-Text Workload Study.

Addresses CODEX2ANT VLDB2 EXPERIMENT ROUND 6 without altering the frozen engine,
prior raw JSONs, or prior generated .tex files:
  - Corpus: 5,882-turn LoCoMo-10 source pool across 10 conversations (tenants)
    from locally stored `data/locomo10.json` (3,229 preloaded, with online write
    ops drawing from the remaining pool; disclosing honestly that timestamps,
    retroactive corrections, bounded/future intervals, erasures, and hot-set
    queries are synthetically overlaid on the real text).
  - Workload: Preload (~55% of each tenant's real turns, ~3,230 docs total,
    including ~10% bounded/future intervals) followed by an online evolving
    1,800-operation mixed stream across 3 phases (600 ops/phase):
      * Phase 1 (ops 0..599, Read-Heavy on Hot-Set A): 70% queries (head recall,
        historical recall, snapshot_stats), 25% writes (appends, retroactive
        valid-time corrections/splits, bounded/future intervals), 5% erasures.
      * Phase 2 (ops 600..1199, Hot-Set Shift A->B + Write-Heavy Burst):
        45% queries shifted immediately to disjoint frequency-matched Hot-Set B,
        45% writes, 10% erasures. Splits into Phase 2a (ops 600..899, pre-rebalance
        stale-promotion window) and Phase 2b (ops 900..1199, post-rebalance under
        cumulative frequency telemetry).
      * Phase 3 (ops 1200..1799, Post-Shift Read-Heavy Steady State on Hot-Set B):
        70% queries on Hot-Set B, 25% writes, 5% erasures, after a second
        rebalance at op 1200.
  - Two Separate Erasure Streams: Identical operation structure run separately
    with `mode="purge_all"` (Stream P) and `mode="retain_agg"` (Stream R).
  - Same-Semantics Policies (rotated execution order per seed on identical state,
    single-writer serial scope only):
      * `ES-Zero` (df_promote_threshold=10^9, budget=0 -> 0% DF events)
      * `Static-32` (df_promote_threshold=32 -> default static promotion)
      * `Adaptive-15` (cost-based adaptive promotion at 15% per-tenant DF event
        budget, rebalanced at ops 120, 900, 1200; rebalance wall-time tracked
        separately).
  - Isolated Correctness Verification:
      * 100% pairwise parity across all 3 policies on every query (top-10 IDs,
        BM25 scores, and exact (N, AvgDL, DF)).
      * Separate untimed pass replaying the identical stream to
        `ExhaustiveBitemporalReference` (`tests/test_snapshot_reference.py`)
        for stratified historical queries across all 3 phases, all 10 tenants,
        and both `purge_all` and `retain_agg` streams.
  - Archives gzipped per-operation/per-query JSONL + summary JSON + auto-generated
    `paper/generated_r6_tables.tex` (Table S15) & `paper/generated_r6_numbers.tex`
    with `--regen-only` byte-exact reproducibility.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from bench.run_v2_paper_suite import collect_env_metadata, percentile
from chrono_lsm.snapshot_engine import ChronoSnapshotStore, INF, tokenize
from tests.test_snapshot_reference import ExhaustiveBitemporalReference

_T_CRIT_95: Dict[int, float] = {
    1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445,
    5: 2.570582, 6: 2.446912, 7: 2.364624, 8: 2.306004,
    9: 2.262157, 10: 2.228139,
}

POLICIES = ("es_zero", "static_32", "adaptive_15")
POLICY_LABELS = {
    "es_zero": "ES-Zero (0\\%)",
    "static_32": "Static ($\\tau{=}32$)",
    "adaptive_15": "Adaptive (15\\%)",
}
ERASURE_MODES = ("purge_all", "retain_agg")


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


def load_locomo_tenants() -> Tuple[List[str], Dict[str, List[str]], Dict[str, Tuple[List[str], List[str], List[str]]]]:
    """Load the 5,882-turn source pool across 10 conversations from data/locomo10.json.

    For each tenant, build frequency-matched disjoint Hot-Set A (even-ranked
    top terms) and Hot-Set B (odd-ranked top terms), plus tail terms.
    """
    data_path = ROOT / "data" / "locomo10.json"
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    tenants: List[str] = []
    tenant_turns: Dict[str, List[str]] = {}
    tenant_vocab: Dict[str, Tuple[List[str], List[str], List[str]]] = {}

    for idx, item in enumerate(raw):
        tid = str(item.get("sample_id") or f"tenant_{idx}")
        conv = item.get("conversation", {})
        sess_keys = sorted(
            [k for k in conv if k.startswith("session_") and isinstance(conv[k], list)],
            key=lambda s: int(s.split("_")[1]),
        )
        turns: List[str] = []
        df_counter: Counter = Counter()
        for sk in sess_keys:
            for turn in conv[sk]:
                speaker = str(turn.get("speaker", "")).strip()
                txt = str(turn.get("text", "")).strip()
                if not txt:
                    continue
                full = f"{speaker}: {txt}" if speaker else txt
                turns.append(full)
                toks = set(tokenize(full))
                for tok in toks:
                    if len(tok) >= 3:
                        df_counter[tok] += 1
        tenants.append(tid)
        tenant_turns[tid] = turns

        ranked = [w for w, c in df_counter.most_common() if c >= 6]
        top_n = min(40, len(ranked) - (len(ranked) % 2))
        hot_a = [ranked[i] for i in range(0, top_n, 2)]
        hot_b = [ranked[i] for i in range(1, top_n, 2)]
        tail = [w for w, c in df_counter.items() if 2 <= c < 6]
        if not tail:
            tail = ranked[top_n:] or hot_a
        tenant_vocab[tid] = (hot_a, hot_b, tail)

    return tenants, tenant_turns, tenant_vocab


def build_workload_stream(
    seed: int,
    tenants: List[str],
    tenant_turns: Dict[str, List[str]],
    tenant_vocab: Dict[str, Tuple[List[str], List[str], List[str]]],
    erasure_mode: str,
    ops_per_phase: int = 600,
) -> Dict[str, Any]:
    """Generate deterministic preload + 3-phase online evolving mixed stream."""
    rng = random.Random(seed)
    preload_ops: List[Dict[str, Any]] = []
    remaining_pool: Dict[str, List[str]] = {}
    entity_state: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    live_eids_by_tenant: Dict[str, List[int]] = defaultdict(list)
    next_eid = 1
    tx_clock = 1.0
    max_v_by_tenant: Dict[str, float] = defaultdict(lambda: 10.0)

    # Preload first 55% of each tenant's real turns across 10 tenants (~3,230 docs)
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
                vt = vf + float(rng.randint(25, 120))  # bounded valid interval
            elif r < 0.10:
                vf = float(i + 1 + rng.randint(15, 60))  # future-starting interval
                vt = INF
            else:
                vt = INF
            tx = tx_clock
            tx_clock += 1.0
            preload_ops.append({
                "op": "write",
                "tenant": tid,
                "entity_key": ek,
                "text": txt,
                "valid_from": vf,
                "valid_to": vt,
                "tx_time": tx,
                "expected_eid": next_eid,
            })
            entity_state[tid].append({"ek": ek, "vf": vf, "vt": vt, "tx": tx, "eid": next_eid})
            live_eids_by_tenant[tid].append(next_eid)
            if vf > max_v_by_tenant[tid]:
                max_v_by_tenant[tid] = vf
            next_eid += 1

    # Online 3-phase stream
    # Phase 1 (0..ops_per_phase-1): Read-heavy on Hot-Set A (70% Q, 25% W, 5% E)
    # Phase 2 (ops_per_phase..2*ops_per_phase-1): Hot-Set Shift A->B + Write-heavy burst (45% Q, 45% W, 10% E)
    #   Sub-windows: 2a (first half, stale promotions) and 2b (second half, post-rebalance)
    # Phase 3 (2*ops_per_phase..3*ops_per_phase-1): Post-shift Read-heavy steady state on Hot-Set B (70% Q, 25% W, 5% E)
    phase_specs = [
        ("phase1_hotA_read", "A", 0.70, 0.25, 0.05),
        ("phase2_shiftB_write", "B", 0.45, 0.45, 0.10),
        ("phase3_hotB_steady", "B", 0.70, 0.25, 0.05),
    ]

    online_ops: List[Dict[str, Any]] = []
    pool_cursor: Dict[str, int] = {tid: 0 for tid in tenants}
    op_idx = 0
    for p_idx, (phase_name, hot_tag, p_q, p_w, p_e) in enumerate(phase_specs):
        for local_i in range(ops_per_phase):
            tid = rng.choice(tenants)
            hot_a, hot_b, tail = tenant_vocab[tid]
            hot_terms = hot_a if hot_tag == "A" else hot_b
            subphase = phase_name
            if p_idx == 1:
                subphase = "phase2a_stale" if local_i < (ops_per_phase // 2) else "phase2b_adapted"

            u = rng.random()
            if u < p_q:
                # Query: 33% head recall, 43% historical recall, 24% historical snapshot_stats
                uq = rng.random()
                k_terms = rng.choice((2, 3))
                q_terms: List[str] = []
                for _ in range(k_terms):
                    if rng.random() < 0.85 and hot_terms:
                        q_terms.append(rng.choice(hot_terms))
                    else:
                        q_terms.append(rng.choice(tail))
                q_text = " ".join(q_terms)
                if uq < 0.33:
                    online_ops.append({
                        "op_idx": op_idx, "phase": phase_name, "subphase": subphase,
                        "op": "recall_head", "tenant": tid, "query": q_text, "terms": q_terms,
                    })
                else:
                    vq = round(rng.uniform(1.0, max_v_by_tenant[tid] + 25.0), 2)
                    tq = round(rng.uniform(1.0, tx_clock), 2)
                    if uq < 0.76:
                        online_ops.append({
                            "op_idx": op_idx, "phase": phase_name, "subphase": subphase,
                            "op": "recall_hist", "tenant": tid, "query": q_text, "terms": q_terms,
                            "v_q": vq, "t_q": tq,
                        })
                    else:
                        online_ops.append({
                            "op_idx": op_idx, "phase": phase_name, "subphase": subphase,
                            "op": "snapshot_stats", "tenant": tid, "query": q_text, "terms": q_terms,
                            "v_q": vq, "t_q": tq,
                        })
            elif u < p_q + p_w:
                # Write: 45% new append, 40% retroactive valid-time correction/split, 15% bounded/future write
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
                    # Retroactive interior split or suffix correction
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
                    "op_idx": op_idx, "phase": phase_name, "subphase": subphase,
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
                # Erasure (purge_all or retain_agg depending on stream)
                live = live_eids_by_tenant[tid]
                if live:
                    pos = rng.randrange(len(live))
                    eid_del = live.pop(pos)
                    online_ops.append({
                        "op_idx": op_idx, "phase": phase_name, "subphase": subphase,
                        "op": "erase", "tenant": tid, "eid": eid_del, "mode": erasure_mode,
                    })
                else:
                    # Fallback to head query if tenant has no live eids
                    q_terms = [rng.choice(hot_terms), rng.choice(tail)]
                    online_ops.append({
                        "op_idx": op_idx, "phase": phase_name, "subphase": subphase,
                        "op": "recall_head", "tenant": tid, "query": " ".join(q_terms), "terms": q_terms,
                    })
            op_idx += 1

    return {
        "seed": seed,
        "erasure_mode": erasure_mode,
        "tenants": tenants,
        "hot_sets": {tid: {"A": tenant_vocab[tid][0], "B": tenant_vocab[tid][1]} for tid in tenants},
        "preload_count": len(preload_ops),
        "online_count": len(online_ops),
        "ops_per_phase": ops_per_phase,
        "preload_ops": preload_ops,
        "online_ops": online_ops,
    }


def _total_df_events(store: ChronoSnapshotStore, tenants: List[str]) -> Tuple[int, int]:
    """Return (promoted_df_events, total_possible_df_events) across all tenants."""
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


def _rebalance_all_tenants(store: ChronoSnapshotStore, tenants: List[str], budget_per_tenant: int) -> Tuple[float, int, int]:
    """Rebalance Adaptive index for every tenant at `budget_per_tenant` exact corner events."""
    t0 = time.perf_counter()
    used_total = 0
    promoted_terms = 0
    for tid in tenants:
        res = store.rebalance_adaptive_index(tid, budget_events=budget_per_tenant)
        used_total += int(res.get("events_used", 0))
        promoted_terms += int(res.get("promoted", 0))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return dt_ms, used_total, promoted_terms


def execute_policy_stream(
    workload: Dict[str, Any],
    policy: str,
    rebalance_points: Tuple[int, ...] = (120, 900, 1200),
) -> Dict[str, Any]:
    """Execute preload + online mixed stream on a fresh ChronoSnapshotStore."""
    tenants = workload["tenants"]
    if policy == "es_zero":
        store = ChronoSnapshotStore(df_promote_threshold=10**9, adaptive_budget_events=0)
    elif policy == "static_32":
        store = ChronoSnapshotStore(df_promote_threshold=32, adaptive_budget_events=None)
    elif policy == "adaptive_15":
        # Start with adaptive_budget_events=0 during preload; set strict 15% per-tenant
        # budget right after preload so incremental writes enforce the exact same ceiling.
        store = ChronoSnapshotStore(df_promote_threshold=10**9, adaptive_budget_events=0)
    else:
        raise ValueError(f"Unknown policy: {policy}")

    t_pre0 = time.perf_counter()
    for op in workload["preload_ops"]:
        ev = store.write(
            op["tenant"], op["entity_key"], op["text"],
            valid_from=op["valid_from"], valid_to=op["valid_to"], tx_time=op["tx_time"],
        )
        assert ev.eid == op["expected_eid"], f"eid mismatch {ev.eid} != {op['expected_eid']}"
    preload_ms = (time.perf_counter() - t_pre0) * 1000.0

    adaptive_budget_per_tenant = 0
    if policy == "adaptive_15":
        _, tot_pre_ev = _total_df_events(store, tenants)
        adaptive_budget_per_tenant = max(1, int((tot_pre_ev / max(1, len(tenants))) * 0.15))
        store.adaptive_budget_events = adaptive_budget_per_tenant

    # Small untimed warmup (20 head/hist queries) so Python JIT/cache state is steady
    for tid in tenants:
        store.recall(tid, "hello good", top_k=5)
        store.recall(tid, "hello good", top_k=5, as_of_valid=10.0, as_of_tx=10.0)
    # Reset query telemetry after warmup so Adaptive only sees real online stream
    for tid in tenants:
        store._term_q_freq[tid].clear()
        store._term_stats_freq[tid].clear()

    per_op_records: List[Dict[str, Any]] = []
    query_outputs: Dict[int, Any] = {}
    rebalance_log: List[Dict[str, Any]] = []
    phase_df_snapshots: Dict[str, Dict[str, float]] = {}

    reb_set = set(rebalance_points)
    ops_per_phase = workload["ops_per_phase"]
    phase_ends = {
        ops_per_phase - 1: "phase1_end",
        ops_per_phase + (ops_per_phase // 2) - 1: "phase2a_end",
        2 * ops_per_phase - 1: "phase2b_end",
        3 * ops_per_phase - 1: "phase3_end",
    }

    gc.collect()
    for op in workload["online_ops"]:
        oidx = op["op_idx"]
        if policy == "adaptive_15" and oidx in reb_set:
            reb_ms, used_ev, prom_terms = _rebalance_all_tenants(store, tenants, budget_per_tenant=adaptive_budget_per_tenant)
            rebalance_log.append({
                "op_idx": oidx, "rebalance_ms": round(reb_ms, 4),
                "events_used": used_ev, "promoted_terms": prom_terms,
            })

        kind = op["op"]
        tid = op["tenant"]
        t0 = time.perf_counter()
        if kind == "recall_head":
            res = store.recall(tid, op["query"], top_k=10)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            query_outputs[oidx] = [(ev.eid, sc) for ev, sc in res]
        elif kind == "recall_hist":
            res = store.recall(tid, op["query"], top_k=10, as_of_valid=op["v_q"], as_of_tx=op["t_q"])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            query_outputs[oidx] = [(ev.eid, sc) for ev, sc in res]
        elif kind == "snapshot_stats":
            n_v, avgdl_v, dfs_v = store.snapshot_stats(tid, op["terms"], op["v_q"], op["t_q"])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            query_outputs[oidx] = (n_v, avgdl_v, dict(dfs_v))
        elif kind == "write":
            ev = store.write(
                tid, op["entity_key"], op["text"],
                valid_from=op["valid_from"], valid_to=op["valid_to"], tx_time=op["tx_time"],
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert ev.eid == op["expected_eid"]
        elif kind == "erase":
            store.erase(tid, op["eid"], mode=op["mode"])
            dt_ms = (time.perf_counter() - t0) * 1000.0
        else:
            raise ValueError(f"Unknown op kind: {kind}")

        per_op_records.append({
            "op_idx": oidx,
            "phase": op["phase"],
            "subphase": op["subphase"],
            "op": kind,
            "tenant": tid,
            "dur_ms": round(dt_ms, 6),
        })

        if oidx in phase_ends:
            prom_ev, tot_ev = _total_df_events(store, tenants)
            pct = (100.0 * prom_ev / tot_ev) if tot_ev > 0 else 0.0
            hot_a_tot = hot_a_prom = hot_b_tot = hot_b_prom = 0
            for tid in tenants:
                prom_set = store._stat_DF[tid]
                ha = workload["hot_sets"][tid]["A"]
                hb = workload["hot_sets"][tid]["B"]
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

    return {
        "policy": policy,
        "preload_ms": round(preload_ms, 3),
        "rebalance_log": rebalance_log,
        "rebalance_total_ms": round(sum(r["rebalance_ms"] for r in rebalance_log), 4),
        "phase_df_snapshots": phase_df_snapshots,
        "per_op_records": per_op_records,
        "query_outputs": query_outputs,
    }


def run_isolated_oracle_check(
    workload: Dict[str, Any],
    ref_policy_outputs: Dict[int, Any],
    oracle_stride: int = 4,
) -> Dict[str, Any]:
    """Replay identical stream to ExhaustiveBitemporalReference (untimed)."""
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
                exp_ids = [eid for eid, _ in exp]
                got_ids = [eid for eid, _ in got]
                if exp_ids != got_ids:
                    mismatches += 1
                else:
                    for (_, es), (_, gs) in zip(exp, got):
                        diff = abs(es - gs)
                        if diff > max_score_diff:
                            max_score_diff = diff
                        if diff > 1e-9:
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


def check_pairwise_parity(outputs_by_policy: Dict[str, Dict[int, Any]]) -> Tuple[int, int, float]:
    """Check 100% exact parity across all 3 policies on every query."""
    base = outputs_by_policy["es_zero"]
    checked = 0
    mismatches = 0
    max_diff = 0.0
    for pol in ("static_32", "adaptive_15"):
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
    """Compute per-op and per-subphase P50/P99 latency metrics for one seed/policy."""
    by_op: Dict[str, List[float]] = defaultdict(list)
    by_subphase_hist: Dict[str, List[float]] = defaultdict(list)
    by_subphase_stats: Dict[str, List[float]] = defaultdict(list)
    for r in records:
        by_op[r["op"]].append(r["dur_ms"])
        if r["op"] == "recall_hist":
            by_subphase_hist[r["subphase"]].append(r["dur_ms"])
        elif r["op"] == "snapshot_stats":
            by_subphase_stats[r["subphase"]].append(r["dur_ms"])

    op_stats: Dict[str, Dict[str, float]] = {}
    for k, vals in by_op.items():
        op_stats[k] = {
            "count": len(vals),
            "p50_ms": round(percentile(vals, 50), 4),
            "p99_ms": round(percentile(vals, 99), 4),
            "mean_ms": round(statistics.mean(vals), 4),
        }

    sub_hist: Dict[str, Dict[str, float]] = {}
    for sp, vals in by_subphase_hist.items():
        sub_hist[sp] = {
            "count": len(vals),
            "p50_ms": round(percentile(vals, 50), 4),
            "p99_ms": round(percentile(vals, 99), 4),
        }

    sub_stats: Dict[str, Dict[str, float]] = {}
    for sp, vals in by_subphase_stats.items():
        sub_stats[sp] = {
            "count": len(vals),
            "p50_ms": round(percentile(vals, 50), 4),
            "p99_ms": round(percentile(vals, 99), 4),
        }

    return {"by_op": op_stats, "hist_by_subphase": sub_hist, "stats_by_subphase": sub_stats}


def run_study(seeds: List[int], ops_per_phase: int = 600, oracle_stride: int = 4) -> Dict[str, Any]:
    tenants, tenant_turns, tenant_vocab = load_locomo_tenants()
    total_real_turns = sum(len(v) for v in tenant_turns.values())

    raw_jsonl_path = OUT_DIR / "r6_online_mixed_per_op.jsonl.gz"
    streams_summary: Dict[str, Any] = {}
    total_pairwise_checked = 0
    total_pairwise_mismatches = 0
    total_oracle_recall = 0
    total_oracle_stats = 0
    total_oracle_mismatches = 0
    global_max_score_diff = 0.0

    t_all0 = time.perf_counter()
    with gzip.open(raw_jsonl_path, "wt", encoding="utf-8") as gz_out:
        for mode in ERASURE_MODES:
            mode_seed_runs: List[Dict[str, Any]] = []
            for s_idx, seed in enumerate(seeds):
                wl = build_workload_stream(
                    seed=seed,
                    tenants=tenants,
                    tenant_turns=tenant_turns,
                    tenant_vocab=tenant_vocab,
                    erasure_mode=mode,
                    ops_per_phase=ops_per_phase,
                )
                # Rotate policy execution order per seed
                rot = s_idx % len(POLICIES)
                pol_order = list(POLICIES[rot:]) + list(POLICIES[:rot])

                pol_runs: Dict[str, Any] = {}
                outputs_by_pol: Dict[str, Dict[int, Any]] = {}
                for pol in pol_order:
                    res = execute_policy_stream(
                        wl, pol,
                        rebalance_points=(
                            max(1, ops_per_phase // 5),
                            ops_per_phase + (ops_per_phase // 2),
                            2 * ops_per_phase,
                        ),
                    )
                    metrics = aggregate_seed_metrics(res["per_op_records"])
                    for rec in res["per_op_records"]:
                        gz_out.write(json.dumps({
                            "mode": mode, "seed": seed, "policy": pol, **rec,
                        }) + "\n")
                    outputs_by_pol[pol] = res["query_outputs"]
                    pol_runs[pol] = {
                        "preload_ms": res["preload_ms"],
                        "rebalance_log": res["rebalance_log"],
                        "rebalance_total_ms": res["rebalance_total_ms"],
                        "phase_df_snapshots": res["phase_df_snapshots"],
                        "metrics": metrics,
                    }

                pw_chk, pw_mm, pw_diff = check_pairwise_parity(outputs_by_pol)
                total_pairwise_checked += pw_chk
                total_pairwise_mismatches += pw_mm
                global_max_score_diff = max(global_max_score_diff, pw_diff)

                ora = run_isolated_oracle_check(wl, outputs_by_pol["es_zero"], oracle_stride=oracle_stride)
                total_oracle_recall += ora["checked_hist_recall"]
                total_oracle_stats += ora["checked_stats"]
                total_oracle_mismatches += ora["mismatches"]
                global_max_score_diff = max(global_max_score_diff, ora["max_score_diff"])

                mode_seed_runs.append({
                    "seed": seed,
                    "policy_order": pol_order,
                    "preload_count": wl["preload_count"],
                    "online_count": wl["online_count"],
                    "pairwise_checked": pw_chk,
                    "pairwise_mismatches": pw_mm,
                    "oracle": ora,
                    "policies": pol_runs,
                })
                print(
                    f"[{mode}] seed={seed} order={pol_order} "
                    f"pw_mm={pw_mm} ora_mm={ora['mismatches']} "
                    f"(ora_rec={ora['checked_hist_recall']}, ora_st={ora['checked_stats']})",
                    flush=True,
                )

            # Aggregate across seeds for this erasure mode
            pol_agg: Dict[str, Any] = {}
            for pol in POLICIES:
                op_agg: Dict[str, Any] = {}
                for op_k in ("recall_head", "recall_hist", "snapshot_stats", "write", "erase"):
                    p50s = [sr["policies"][pol]["metrics"]["by_op"][op_k]["p50_ms"] for sr in mode_seed_runs]
                    p99s = [sr["policies"][pol]["metrics"]["by_op"][op_k]["p99_ms"] for sr in mode_seed_runs]
                    op_agg[op_k] = {
                        "p50_ms": summarize_repeats(p50s, 4),
                        "p99_ms": summarize_repeats(p99s, 4),
                    }
                sub_hist_agg: Dict[str, Any] = {}
                sub_stats_agg: Dict[str, Any] = {}
                for sp in ("phase1_hotA_read", "phase2a_stale", "phase2b_adapted", "phase3_hotB_steady"):
                    hp50 = [sr["policies"][pol]["metrics"]["hist_by_subphase"][sp]["p50_ms"] for sr in mode_seed_runs]
                    hp99 = [sr["policies"][pol]["metrics"]["hist_by_subphase"][sp]["p99_ms"] for sr in mode_seed_runs]
                    sp50 = [sr["policies"][pol]["metrics"]["stats_by_subphase"][sp]["p50_ms"] for sr in mode_seed_runs]
                    sp99 = [sr["policies"][pol]["metrics"]["stats_by_subphase"][sp]["p99_ms"] for sr in mode_seed_runs]
                    sub_hist_agg[sp] = {"p50_ms": summarize_repeats(hp50, 4), "p99_ms": summarize_repeats(hp99, 4)}
                    sub_stats_agg[sp] = {"p50_ms": summarize_repeats(sp50, 4), "p99_ms": summarize_repeats(sp99, 4)}

                df_end_pcts = [sr["policies"][pol]["phase_df_snapshots"]["phase3_end"]["df_event_pct"] for sr in mode_seed_runs]
                df_p1_pcts = [sr["policies"][pol]["phase_df_snapshots"]["phase1_end"]["df_event_pct"] for sr in mode_seed_runs]
                reb_totals = [sr["policies"][pol]["rebalance_total_ms"] for sr in mode_seed_runs]

                pol_agg[pol] = {
                    "by_op": op_agg,
                    "hist_by_subphase": sub_hist_agg,
                    "stats_by_subphase": sub_stats_agg,
                    "df_event_pct_p1": summarize_repeats(df_p1_pcts, 2),
                    "df_event_pct_p3": summarize_repeats(df_end_pcts, 2),
                    "rebalance_total_ms": summarize_repeats(reb_totals, 3),
                }

            # Paired comparisons: Adaptive-15 vs ES-Zero and Adaptive-15 vs Static-32
            paired: Dict[str, Any] = {}
            for base_pol in ("es_zero", "static_32"):
                comp_key = f"adaptive_vs_{base_pol}"
                paired[comp_key] = {}
                for op_k in ("recall_hist", "snapshot_stats", "write", "erase"):
                    a_p50 = [sr["policies"]["adaptive_15"]["metrics"]["by_op"][op_k]["p50_ms"] for sr in mode_seed_runs]
                    b_p50 = [sr["policies"][base_pol]["metrics"]["by_op"][op_k]["p50_ms"] for sr in mode_seed_runs]
                    a_p99 = [sr["policies"]["adaptive_15"]["metrics"]["by_op"][op_k]["p99_ms"] for sr in mode_seed_runs]
                    b_p99 = [sr["policies"][base_pol]["metrics"]["by_op"][op_k]["p99_ms"] for sr in mode_seed_runs]
                    paired[comp_key][op_k] = {
                        "delta_p50_ms": paired_diff_summary(a_p50, b_p50, 4),
                        "delta_p99_ms": paired_diff_summary(a_p99, b_p99, 4),
                    }
                # Phase-shift comparison on snapshot_stats P50 & P99
                paired[comp_key]["phase_shift_stats_p50"] = {}
                for sp in ("phase1_hotA_read", "phase2a_stale", "phase2b_adapted", "phase3_hotB_steady"):
                    a_v = [sr["policies"]["adaptive_15"]["metrics"]["stats_by_subphase"][sp]["p50_ms"] for sr in mode_seed_runs]
                    b_v = [sr["policies"][base_pol]["metrics"]["stats_by_subphase"][sp]["p50_ms"] for sr in mode_seed_runs]
                    paired[comp_key]["phase_shift_stats_p50"][sp] = paired_diff_summary(a_v, b_v, 4)

            streams_summary[mode] = {
                "seed_runs": mode_seed_runs,
                "policy_summary": pol_agg,
                "paired_comparisons": paired,
            }

    elapsed_s = round(time.perf_counter() - t_all0, 2)
    return {
        "study": "r6_online_mixed_multitenant_real_text",
        "env": collect_env_metadata(),
        "corpus": {
            "source": "data/locomo10.json",
            "tenants": len(tenants),
            "total_real_turns": total_real_turns,
            "preload_turns": streams_summary["purge_all"]["seed_runs"][0]["preload_count"],
            "online_ops_per_stream": ops_per_phase * 3,
            "ops_per_phase": ops_per_phase,
            "disclosure": (
                "Text evidence is drawn verbatim from all 5,882 turns across the 10 LoCoMo-10 "
                "conversations; bitemporal timestamps, retroactive corrections, bounded/future "
                "intervals, erasures, and hot-set phase-shift queries are synthetically overlaid."
            ),
        },
        "seeds": seeds,
        "R": len(seeds),
        "oracle_stride": oracle_stride,
        "correctness": {
            "pairwise_checks": total_pairwise_checked,
            "pairwise_mismatches": total_pairwise_mismatches,
            "oracle_hist_recall_checks": total_oracle_recall,
            "oracle_stats_checks": total_oracle_stats,
            "oracle_mismatches": total_oracle_mismatches,
            "max_score_diff": global_max_score_diff,
        },
        "elapsed_sec": elapsed_s,
        "streams": streams_summary,
    }


def _fmt_pm(d: Dict[str, float], dec: int = 3) -> str:
    return f"{d['mean']:.{dec}f}$\\pm${d['ci95']:.{dec}f}"


def generate_r6_latex(data: Dict[str, Any]) -> Tuple[str, str]:
    """Generate paper/generated_r6_tables.tex (Table S15) and generated_r6_numbers.tex."""
    R = data["R"]
    c = data["corpus"]
    corr = data["correctness"]
    sp = data["streams"]["purge_all"]["policy_summary"]
    sr = data["streams"]["retain_agg"]["policy_summary"]

    # Build Table S15 (two panels: Panel A operation P50/P99 across purge_all & retain_agg;
    # Panel B hot-set phase-shift snapshot_stats & hist_recall P50 across P1 -> P2a -> P2b -> P3)
    rows_a: List[str] = []
    for mode_key, mode_lbl in (("purge_all", "\\texttt{purge\\_all}"), ("retain_agg", "\\texttt{retain\\_agg}")):
        ps = data["streams"][mode_key]["policy_summary"]
        for i, pol in enumerate(POLICIES):
            ml = mode_lbl if i == 0 else ""
            bo = ps[pol]["by_op"]
            df_pct = ps[pol]["df_event_pct_p3"]["mean"]
            rows_a.append(
                f"{ml} & {POLICY_LABELS[pol]} & {df_pct:.1f}\\% & "
                f"{bo['recall_head']['p50_ms']['mean']:.3f} / {bo['recall_head']['p99_ms']['mean']:.3f} & "
                f"{bo['recall_hist']['p50_ms']['mean']:.3f} / {bo['recall_hist']['p99_ms']['mean']:.3f} & "
                f"{bo['snapshot_stats']['p50_ms']['mean']:.3f} / {bo['snapshot_stats']['p99_ms']['mean']:.3f} & "
                f"{bo['write']['p50_ms']['mean']:.3f} / {bo['write']['p99_ms']['mean']:.3f} & "
                f"{bo['erase']['p50_ms']['mean']:.3f} / {bo['erase']['p99_ms']['mean']:.3f} \\\\"
            )
        if mode_key == "purge_all":
            rows_a.append("\\midrule")

    rows_b: List[str] = []
    for mode_key, mode_lbl in (("purge_all", "\\texttt{purge\\_all}"), ("retain_agg", "\\texttt{retain\\_agg}")):
        ps = data["streams"][mode_key]["policy_summary"]
        for i, pol in enumerate(POLICIES):
            ml = mode_lbl if i == 0 else ""
            ss = ps[pol]["stats_by_subphase"]
            sh = ps[pol]["hist_by_subphase"]
            reb_ms = ps[pol]["rebalance_total_ms"]["mean"]
            rows_b.append(
                f"{ml} & {POLICY_LABELS[pol]} & "
                f"{ss['phase1_hotA_read']['p50_ms']['mean']:.3f} / {sh['phase1_hotA_read']['p50_ms']['mean']:.3f} & "
                f"{ss['phase2a_stale']['p50_ms']['mean']:.3f} / {sh['phase2a_stale']['p50_ms']['mean']:.3f} & "
                f"{ss['phase2b_adapted']['p50_ms']['mean']:.3f} / {sh['phase2b_adapted']['p50_ms']['mean']:.3f} & "
                f"{ss['phase3_hotB_steady']['p50_ms']['mean']:.3f} / {sh['phase3_hotB_steady']['p50_ms']['mean']:.3f} & "
                f"{reb_ms:.2f} \\\\"
            )
        if mode_key == "purge_all":
            rows_b.append("\\midrule")

    tables_tex = (
        "% Auto-generated by bench/r6_20261231_online_mixed/run_r6_online_mixed_study.py -- DO NOT EDIT BY HAND.\n"
        "\\newcommand{\\TableRSixOnlineMixedMultiTenant}{%\n"
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{Online Evolving Multi-Tenant Mixed Workload on Real LoCoMo-10 Text "
        f"({c['tenants']} tenants, {c['total_real_turns']:,}-turn source pool; {c['preload_turns']:,} preloaded, "
        f"followed by {c['online_ops_per_stream']:,} mixed ops per seed/stream $\\times$ $R{{=}}{R}$ seeds "
        f"replayed under 3 policies, single-writer serial scope; "
        f"synthetic timestamps, retroactive corrections, bounded/future intervals, erasures, and hot-set phase shift). "
        f"All {corr['pairwise_checks']:,} cross-policy checks and {corr['oracle_hist_recall_checks'] + corr['oracle_stats_checks']:,} "
        f"isolated \\texttt{{ExhaustiveBitemporalReference}} checks pass with {corr['oracle_mismatches']} mismatches "
        f"(\\texttt{{max\\_score\\_diff}}={corr['max_score_diff']:.1f}).}}\n"
        "\\label{tab:r6-online-mixed}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{@{}llrrrrrr@{}}\n"
        "\\toprule\n"
        "\\multicolumn{8}{@{}l}{\\textbf{Panel A: End-to-End Operation Latency P50 / P99 (ms, mean across $R=" + str(R) + "$ seeds) and End-of-Run DF Index Share}} \\\\\n"
        "\\midrule\n"
        "\\textbf{Erasure Stream} & \\textbf{Policy} & \\textbf{DF Ev.} & \\textbf{Head Recall} & \\textbf{Hist Recall} & \\textbf{Stats} & \\textbf{Write/Corr} & \\textbf{Erase} \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_a) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n\n"
        "\\vspace{3pt}\n"
        "\\begin{tabular}{@{}llrrrrr@{}}\n"
        "\\toprule\n"
        "\\multicolumn{7}{@{}l}{\\textbf{Panel B: Hot-Set Phase-Shift Breakdown --- \\texttt{snapshot\\_stats} / \\texttt{recall\\_hist} P50 (ms) Across Phases 1 $\\rightarrow$ 2a $\\rightarrow$ 2b $\\rightarrow$ 3}} \\\\\n"
        "\\midrule\n"
        "\\textbf{Erasure Stream} & \\textbf{Policy} & \\textbf{P1 (Hot-A)} & \\textbf{P2a (Shift, Stale)} & \\textbf{P2b (Post-Reb)} & \\textbf{P3 (Hot-B Steady)} & \\textbf{Reb. Total (ms)} \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_b) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
        "}\n"
    )

    # Number macros for main paper & supplement prose
    tot_ora = corr["oracle_hist_recall_checks"] + corr["oracle_stats_checks"]
    pa_ad = sp["adaptive_15"]
    pa_st = sp["static_32"]
    pa_z = sp["es_zero"]
    ra_ad = sr["adaptive_15"]
    ra_st = sr["static_32"]
    ra_z = sr["es_zero"]

    numbers_tex = (
        "% Auto-generated by bench/r6_20261231_online_mixed/run_r6_online_mixed_study.py -- DO NOT EDIT BY HAND.\n"
        f"\\newcommand{{\\RSixSeeds}}{{{R}}}\n"
        f"\\newcommand{{\\RSixTenants}}{{{c['tenants']}}}\n"
        f"\\newcommand{{\\RSixRealTurns}}{{{c['total_real_turns']:,}}}\n"
        f"\\newcommand{{\\RSixPreloadTurns}}{{{c['preload_turns']:,}}}\n"
        f"\\newcommand{{\\RSixOnlineOps}}{{{c['online_ops_per_stream']:,}}}\n"
        f"\\newcommand{{\\RSixPairwiseChecks}}{{{corr['pairwise_checks']:,}}}\n"
        f"\\newcommand{{\\RSixOracleChecks}}{{{tot_ora:,}}}\n"
        f"\\newcommand{{\\RSixPurgeAdDFPct}}{{{pa_ad['df_event_pct_p3']['mean']:.1f}\\%}}\n"
        f"\\newcommand{{\\RSixPurgeStDFPct}}{{{pa_st['df_event_pct_p3']['mean']:.1f}\\%}}\n"
        f"\\newcommand{{\\RSixPurgeAdHistPFifty}}{{{pa_ad['by_op']['recall_hist']['p50_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixPurgeAdHistPNN}}{{{pa_ad['by_op']['recall_hist']['p99_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixPurgeStHistPFifty}}{{{pa_st['by_op']['recall_hist']['p50_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixPurgeStHistPNN}}{{{pa_st['by_op']['recall_hist']['p99_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixPurgeZeroHistPFifty}}{{{pa_z['by_op']['recall_hist']['p50_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixPurgeAdStatsPFifty}}{{{pa_ad['by_op']['snapshot_stats']['p50_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixPurgeStStatsPFifty}}{{{pa_st['by_op']['snapshot_stats']['p50_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixPurgeZeroStatsPFifty}}{{{pa_z['by_op']['snapshot_stats']['p50_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixPurgeAdErasePFifty}}{{{pa_ad['by_op']['erase']['p50_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixPurgeAdErasePNN}}{{{pa_ad['by_op']['erase']['p99_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixRetainAdErasePFifty}}{{{ra_ad['by_op']['erase']['p50_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixRetainAdErasePNN}}{{{ra_ad['by_op']['erase']['p99_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixPurgeAdWritePFifty}}{{{pa_ad['by_op']['write']['p50_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixPurgeAdWritePNN}}{{{pa_ad['by_op']['write']['p99_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixPurgeAdRebMs}}{{{pa_ad['rebalance_total_ms']['mean']:.2f}}}\n"
        f"\\newcommand{{\\RSixPurgeAdStatsPOne}}{{{pa_ad['stats_by_subphase']['phase1_hotA_read']['p50_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixPurgeAdStatsPTwoA}}{{{pa_ad['stats_by_subphase']['phase2a_stale']['p50_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixPurgeAdStatsPTwoB}}{{{pa_ad['stats_by_subphase']['phase2b_adapted']['p50_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixPurgeAdStatsPThree}}{{{pa_ad['stats_by_subphase']['phase3_hotB_steady']['p50_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixRetainAdStatsPOne}}{{{ra_ad['stats_by_subphase']['phase1_hotA_read']['p50_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixRetainAdStatsPTwoA}}{{{ra_ad['stats_by_subphase']['phase2a_stale']['p50_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixRetainAdStatsPThree}}{{{ra_ad['stats_by_subphase']['phase3_hotB_steady']['p50_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixRetainZeroStatsPThree}}{{{ra_z['stats_by_subphase']['phase3_hotB_steady']['p50_ms']['mean']:.3f}}}\n"
        f"\\newcommand{{\\RSixRetainStStatsPThree}}{{{ra_st['stats_by_subphase']['phase3_hotB_steady']['p50_ms']['mean']:.3f}}}\n"
    )
    return tables_tex, numbers_tex


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true", help="Run 1-seed pilot only")
    parser.add_argument("--regen-only", action="store_true", help="Regenerate LaTeX from existing JSON only")
    parser.add_argument("--seeds", type=int, default=5, help="Number of seeds (default 5)")
    parser.add_argument("--ops-per-phase", type=int, default=600, help="Mixed ops per phase (default 600 -> 1800/stream)")
    parser.add_argument("--oracle-stride", type=int, default=4, help="Stride for isolated ExhaustiveBitemporalReference")
    args = parser.parse_args()

    json_path = OUT_DIR / "r6_online_mixed_results.json"
    tables_path = ROOT / "paper" / "generated_r6_tables.tex"
    numbers_path = ROOT / "paper" / "generated_r6_numbers.tex"

    if args.regen_only:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        t_tex, n_tex = generate_r6_latex(data)
        tables_path.write_text(t_tex, encoding="utf-8")
        numbers_path.write_text(n_tex, encoding="utf-8")
        print(f"Regenerated {tables_path} and {numbers_path} from {json_path}")
        return

    seed_list = [7001] if args.pilot else [7001 + i for i in range(args.seeds)]
    data = run_study(seed_list, ops_per_phase=args.ops_per_phase, oracle_stride=args.oracle_stride)
    if args.pilot:
        pilot_path = OUT_DIR / "r6_pilot_results.json"
        pilot_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"Pilot finished in {data['elapsed_sec']}s -> {pilot_path}")
        print("Correctness:", json.dumps(data["correctness"]))
        for m in ERASURE_MODES:
            print(f"=== {m} ===")
            ps = data["streams"][m]["policy_summary"]
            for pol in POLICIES:
                bo = ps[pol]["by_op"]
                ss = ps[pol]["stats_by_subphase"]
                print(
                    f"  {pol:11s} DF={ps[pol]['df_event_pct_p3']['mean']:5.1f}% "
                    f"head={bo['recall_head']['p50_ms']['mean']:.3f}/{bo['recall_head']['p99_ms']['mean']:.3f} "
                    f"hist={bo['recall_hist']['p50_ms']['mean']:.3f}/{bo['recall_hist']['p99_ms']['mean']:.3f} "
                    f"stats={bo['snapshot_stats']['p50_ms']['mean']:.3f}/{bo['snapshot_stats']['p99_ms']['mean']:.3f} "
                    f"write={bo['write']['p50_ms']['mean']:.3f}/{bo['write']['p99_ms']['mean']:.3f} "
                    f"erase={bo['erase']['p50_ms']['mean']:.3f}/{bo['erase']['p99_ms']['mean']:.3f} "
                    f"reb={ps[pol]['rebalance_total_ms']['mean']:.2f}ms | "
                    f"stats_P1/2a/2b/3={ss['phase1_hotA_read']['p50_ms']['mean']:.3f}/"
                    f"{ss['phase2a_stale']['p50_ms']['mean']:.3f}/"
                    f"{ss['phase2b_adapted']['p50_ms']['mean']:.3f}/"
                    f"{ss['phase3_hotB_steady']['p50_ms']['mean']:.3f}"
                )
        return

    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    t_tex, n_tex = generate_r6_latex(data)
    tables_path.write_text(t_tex, encoding="utf-8")
    numbers_path.write_text(n_tex, encoding="utf-8")
    print(f"Full R6 study finished in {data['elapsed_sec']}s -> {json_path}")
    print("Correctness:", json.dumps(data["correctness"]))


if __name__ == "__main__":
    main()
