#!/usr/bin/env python3
"""R20 Provenance Runner — Figure 2 (RQ1 LoCoMo-10 + Revision Sweep + RQ2 Scale).

Re-runs the exact frozen-engine protocols from `bench/run_v2_paper_suite.py` and
`bench/run_r8_high_score_study.py` while archiving COMPLETE per-query raw records
(`.jsonl.gz`) for every baseline and ChronoLSM v2:
  1. Part A: Real LoCoMo-10 (5,882 turns, 250 natural QA queries)
     - Full 5,882-turn independent ID mapping (v1 vs v2)
     - Per-query before/after ordered IDs & scores (v1, v2, Oracle, TemporalInv, Snap+Delta)
     - Explicit same-tenant vs cross-tenant future-write attribution
  2. Part B: LoCoMo-10 Revision Sweep (0%, 5%, 20%, 50% retroactive corrections, 250 QA)
     - Per-query before/after ordered IDs & scores (Global, Equal-Volume Append Control,
       ChronoLSM v2, Oracle)
  3. Part C: RQ2 Scale (10K / 50K / 100K docs; 5 / 5 / 3 repeats)
     - Explicit 10 warmup queries logged with warmup=True (excluded from aggregates)
     - 1,000 full fast queries/repeat for v1 head, v2 head, v2 historical, v2 stats-only
     - Exact matched subset (first 30 / 30 / 25 queries/coords) evaluated across
       (v2, Oracle, TemporalInv, PeriodicSnap+Delta) in counterbalanced order (qi % 4)
     - Per-call query_id, seed, repeat, subset, coords, ordered_ids, ordered_scores,
       oracle_ordered_ids, exact_id_match, max_score_diff, latency_ms, error
     - Repeat-level means, Student-t 95% CIs, and repeat-level paired speedup ratios
       computed strictly on the matched subset, alongside full 1,000-query v2 stats.

Preserves all historical JSONs untouched. Writes only to `bench/r20_20270101_provenance/`.
"""
from __future__ import annotations

import datetime as dt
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
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from bench.run_v2_paper_suite import (
    PeriodicSnapshotDeltaBaseline,
    TemporalInvertedIndexBaseline,
    build_zipf_vocab,
    percentile,
    sample_zipf_doc,
)

_T_CRIT_95 = {
    1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582,
    6: 2.446912, 7: 2.364624, 8: 2.306004, 9: 2.262157, 10: 2.228139,
}


def t_crit_95(df: int) -> float:
    return _T_CRIT_95.get(df, 1.959964)
from chrono_lsm.engine import ChronoLSMStore, tokenize
from chrono_lsm.snapshot_engine import ChronoSnapshotStore, INF


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _repeat_ci(vals: List[float]) -> Dict[str, Any]:
    r = len(vals)
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if r > 1 else 0.0
    hw = t_crit_95(r - 1) * sd / math.sqrt(r) if r > 1 else 0.0
    return {
        "mean": round(m, 6),
        "std": round(sd, 6),
        "ci95_half": round(hw, 6),
        "ci95_low": round(m - hw, 6),
        "ci95_high": round(m + hw, 6),
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
        "repeats": r,
        "per_repeat": [round(v, 6) for v in vals],
    }


def _max_score_diff(
    res: List[Tuple[int, float]], oracle: List[Tuple[int, float]]
) -> float:
    if len(res) != len(oracle):
        return float("inf")
    m = 0.0
    for (_, s1), (_, s2) in zip(res, oracle):
        d = abs(s1 - s2)
        if d > m:
            m = d
    return m


# ---------------------------------------------------------------------------
# Part A: Real LoCoMo-10 (5,882 turns, 250 QA) + ID mapping + same/cross-tenant
# ---------------------------------------------------------------------------


def run_part_a_locomo(run_id: str) -> Dict[str, Any]:
    print("[R20-PartA] Running real LoCoMo-10 (5,882 turns, 250 QA) with full per-query raw logs...", flush=True)
    locomo_path = ROOT / "data" / "locomo10.json"
    data = json.loads(locomo_path.read_text(encoding="utf-8"))

    v1 = ChronoLSMStore()
    v2 = ChronoSnapshotStore(block_size=128, df_promote_threshold=32)
    t_inv = TemporalInvertedIndexBaseline()
    p_snap = PeriodicSnapshotDeltaBaseline(stride=500)

    # Separate stores for same-tenant-only vs cross-tenant-only attribution
    v1_same_per_tenant: Dict[str, ChronoLSMStore] = {}
    v1_cross_per_tenant: Dict[str, ChronoLSMStore] = {}

    conv_mid_tx: Dict[str, float] = {}
    conv_queries: Dict[str, List[str]] = defaultdict(list)
    first_half_writes: List[Tuple[int, str, str, str, float]] = []
    second_half_writes: List[Tuple[int, str, str, str, float]] = []

    tx = 100.0
    turn_idx = 0
    for ci, conv in enumerate(data):
        tenant = f"conv_{ci}"
        convo = conv["conversation"]
        session_nums = sorted(
            int(k.split("_")[1])
            for k in convo.keys()
            if k.startswith("session_") and not k.endswith("_date_time")
        )
        mid = len(session_nums) // 2
        for s_idx, s_num in enumerate(session_nums):
            turns = convo.get(f"session_{s_num}", [])
            for ti, turn in enumerate(turns):
                text = f"{turn.get('speaker', '')}: {turn.get('text', '')}"
                ek = f"s{s_num}_t{ti}"
                tx += 1.0
                turn_idx += 1
                if s_idx < mid:
                    first_half_writes.append((turn_idx, tenant, ek, text, tx))
                    conv_mid_tx[tenant] = tx
                else:
                    second_half_writes.append((turn_idx, tenant, ek, text, tx))
        for qa in conv.get("qa", [])[:25]:
            q = qa.get("question", "")
            if q:
                conv_queries[tenant].append(q)

    id_map_path = OUT_DIR / "r20_locomo_id_mapping.jsonl.gz"
    id_map_rows: List[Dict[str, Any]] = []
    id_mismatches = 0

    for tidx, tenant, ek, text, w_tx in first_half_writes:
        r1 = v1.write(tenant, ek, text, valid_from=w_tx, tx_time=w_tx)
        e2 = v2.write(tenant, ek, text, valid_from=w_tx, tx_time=w_tx)
        t_inv.write(tenant, ek, text, valid_from=w_tx, tx_time=w_tx)
        p_snap.write(tenant, ek, text, valid_from=w_tx, tx_time=w_tx)
        match = (r1.doc_id == e2.eid)
        if not match:
            id_mismatches += 1
        id_map_rows.append({
            "run_id": run_id,
            "turn_idx": tidx,
            "phase": "first_half",
            "tenant": tenant,
            "entity_key": ek,
            "tx_time": w_tx,
            "v1_doc_id": r1.doc_id,
            "v2_eid": e2.eid,
            "exact_id_match": match,
        })

    q_list: List[Tuple[int, str, str, float]] = []
    qi_counter = 0
    for tenant, qs in conv_queries.items():
        for q in qs:
            q_list.append((qi_counter, tenant, q, conv_mid_tx[tenant]))
            qi_counter += 1

    # Capture BEFORE state
    before_records: Dict[int, Dict[str, Any]] = {}
    for qi, tenant, q, mt in q_list:
        r1 = [(r.doc_id, round(s, 12)) for r, s in v1.recall(tenant, q, top_k=5, as_of_valid=mt, as_of_tx=mt)]
        r2 = [(e.eid, round(s, 12)) for e, s in v2.recall(tenant, q, top_k=5, as_of_valid=mt, as_of_tx=mt)]
        ro = [(e.eid, round(s, 12)) for e, s in v2.recall_oracle(tenant, q, top_k=5, as_of_valid=mt, as_of_tx=mt)]
        rt = [(eid, round(s, 12)) for eid, s in t_inv.recall(tenant, q, top_k=5, as_of_valid=mt, as_of_tx=mt)]
        rp = [(eid, round(s, 12)) for eid, s in p_snap.recall(tenant, q, top_k=5, as_of_valid=mt, as_of_tx=mt)]
        before_records[qi] = {
            "v1": r1, "v2": r2, "oracle": ro, "tinv": rt, "psnap": rp,
        }

    # Build same-tenant-only and cross-tenant-only attribution stores (10 tenants)
    tenants = sorted(conv_queries.keys())
    v1_same_after: Dict[int, List[int]] = {}
    v1_cross_after: Dict[int, List[int]] = {}
    for tgt_tenant in tenants:
        s_same = ChronoLSMStore()
        s_cross = ChronoLSMStore()
        for _, tenant, ek, text, w_tx in first_half_writes:
            s_same.write(tenant, ek, text, valid_from=w_tx, tx_time=w_tx)
            s_cross.write(tenant, ek, text, valid_from=w_tx, tx_time=w_tx)
        for _, tenant, ek, text, w_tx in second_half_writes:
            if tenant == tgt_tenant:
                s_same.write(tenant, ek, text, valid_from=w_tx, tx_time=w_tx)
            else:
                s_cross.write(tenant, ek, text, valid_from=w_tx, tx_time=w_tx)
        for qi, tenant, q, mt in q_list:
            if tenant == tgt_tenant:
                v1_same_after[qi] = [r.doc_id for r, _ in s_same.recall(tenant, q, top_k=5, as_of_valid=mt, as_of_tx=mt)]
                v1_cross_after[qi] = [r.doc_id for r, _ in s_cross.recall(tenant, q, top_k=5, as_of_valid=mt, as_of_tx=mt)]
        del s_same, s_cross

    # Apply second-half writes to main stores
    for tidx, tenant, ek, text, w_tx in second_half_writes:
        r1 = v1.write(tenant, ek, text, valid_from=w_tx, tx_time=w_tx)
        e2 = v2.write(tenant, ek, text, valid_from=w_tx, tx_time=w_tx)
        t_inv.write(tenant, ek, text, valid_from=w_tx, tx_time=w_tx)
        p_snap.write(tenant, ek, text, valid_from=w_tx, tx_time=w_tx)
        match = (r1.doc_id == e2.eid)
        if not match:
            id_mismatches += 1
        id_map_rows.append({
            "run_id": run_id,
            "turn_idx": tidx,
            "phase": "second_half",
            "tenant": tenant,
            "entity_key": ek,
            "tx_time": w_tx,
            "v1_doc_id": r1.doc_id,
            "v2_eid": e2.eid,
            "exact_id_match": match,
        })

    with gzip.open(id_map_path, "wt", encoding="utf-8") as f:
        for row in id_map_rows:
            f.write(json.dumps(row) + "\n")

    # Capture AFTER state & latencies
    per_q_path = OUT_DIR / "r20_locomo_drift_per_query.jsonl.gz"
    per_q_rows: List[Dict[str, Any]] = []
    t_v1, t_v2, t_or, t_ti, t_ps = [], [], [], [], []
    max_score_err_before = 0.0
    max_score_err_after = 0.0

    for qi, tenant, q, mt in q_list:
        b = before_records[qi]

        t0 = time.perf_counter()
        r1 = [(r.doc_id, round(s, 12)) for r, s in v1.recall(tenant, q, top_k=5, as_of_valid=mt, as_of_tx=mt)]
        lat_v1 = (time.perf_counter() - t0) * 1000.0
        t_v1.append(lat_v1)

        t0 = time.perf_counter()
        r2 = [(e.eid, round(s, 12)) for e, s in v2.recall(tenant, q, top_k=5, as_of_valid=mt, as_of_tx=mt)]
        lat_v2 = (time.perf_counter() - t0) * 1000.0
        t_v2.append(lat_v2)

        t0 = time.perf_counter()
        ro = [(e.eid, round(s, 12)) for e, s in v2.recall_oracle(tenant, q, top_k=5, as_of_valid=mt, as_of_tx=mt)]
        lat_or = (time.perf_counter() - t0) * 1000.0
        t_or.append(lat_or)

        t0 = time.perf_counter()
        rt = [(eid, round(s, 12)) for eid, s in t_inv.recall(tenant, q, top_k=5, as_of_valid=mt, as_of_tx=mt)]
        lat_ti = (time.perf_counter() - t0) * 1000.0
        t_ti.append(lat_ti)

        t0 = time.perf_counter()
        rp = [(eid, round(s, 12)) for eid, s in p_snap.recall(tenant, q, top_k=5, as_of_valid=mt, as_of_tx=mt)]
        lat_ps = (time.perf_counter() - t0) * 1000.0
        t_ps.append(lat_ps)

        err_b = _max_score_diff(b["v2"], b["oracle"])
        err_a = _max_score_diff(r2, ro)
        max_score_err_before = max(max_score_err_before, err_b)
        max_score_err_after = max(max_score_err_after, err_a)

        v1_b_ids = [x for x, _ in b["v1"]]
        v1_a_ids = [x for x, _ in r1]
        v2_b_ids = [x for x, _ in b["v2"]]
        v2_a_ids = [x for x, _ in r2]
        or_b_ids = [x for x, _ in b["oracle"]]
        or_a_ids = [x for x, _ in ro]
        ti_b_ids = [x for x, _ in b["tinv"]]
        ti_a_ids = [x for x, _ in rt]
        ps_b_ids = [x for x, _ in b["psnap"]]
        ps_a_ids = [x for x, _ in rp]

        row = {
            "run_id": run_id,
            "query_id": qi,
            "tenant": tenant,
            "question": q,
            "as_of_valid": mt,
            "as_of_tx": mt,
            "v1_before_ids": v1_b_ids,
            "v1_after_ids": v1_a_ids,
            "v1_same_tenant_after_ids": v1_same_after[qi],
            "v1_cross_tenant_after_ids": v1_cross_after[qi],
            "v2_before_ids": v2_b_ids,
            "v2_after_ids": v2_a_ids,
            "oracle_before_ids": or_b_ids,
            "oracle_after_ids": or_a_ids,
            "tinv_before_ids": ti_b_ids,
            "tinv_after_ids": ti_a_ids,
            "psnap_before_ids": ps_b_ids,
            "psnap_after_ids": ps_a_ids,
            "v2_before_scores": [s for _, s in b["v2"]],
            "v2_after_scores": [s for _, s in r2],
            "oracle_before_scores": [s for _, s in b["oracle"]],
            "oracle_after_scores": [s for _, s in ro],
            "v2_max_score_diff_before": err_b,
            "v2_max_score_diff_after": err_a,
            "v1_drift_before_vs_after": (v1_b_ids != v1_a_ids),
            "v1_top1_flip": (v1_b_ids[:1] != v1_a_ids[:1]),
            "v1_same_tenant_drift": (v1_b_ids != v1_same_after[qi]),
            "v1_cross_tenant_drift": (v1_b_ids != v1_cross_after[qi]),
            "v1_before_oracle_match": (v1_b_ids == or_b_ids),
            "v1_after_oracle_match": (v1_a_ids == or_a_ids),
            "v2_drift_before_vs_after": (v2_b_ids != v2_a_ids),
            "v2_before_oracle_match": (v2_b_ids == or_b_ids),
            "v2_after_oracle_match": (v2_a_ids == or_a_ids),
            "oracle_drift_before_vs_after": (or_b_ids != or_a_ids),
            "latency_ms": {
                "v1": round(lat_v1, 6),
                "v2": round(lat_v2, 6),
                "oracle": round(lat_or, 6),
                "tinv": round(lat_ti, 6),
                "psnap": round(lat_ps, 6),
            },
            "error": None,
        }
        per_q_rows.append(row)

    with gzip.open(per_q_path, "wt", encoding="utf-8") as f:
        for row in per_q_rows:
            f.write(json.dumps(row) + "\n")

    nq = len(per_q_rows)
    summary = {
        "dataset": "LoCoMo-10",
        "total_turns": turn_idx,
        "n_queries": nq,
        "id_mapping_total": len(id_map_rows),
        "id_mapping_exact": len(id_map_rows) - id_mismatches,
        "id_mapping_mismatches": id_mismatches,
        "v1_drift_count": sum(1 for r in per_q_rows if r["v1_drift_before_vs_after"]),
        "v1_drift_pct": round(100.0 * sum(1 for r in per_q_rows if r["v1_drift_before_vs_after"]) / nq, 2),
        "v1_top1_flip_count": sum(1 for r in per_q_rows if r["v1_top1_flip"]),
        "v1_top1_flip_pct": round(100.0 * sum(1 for r in per_q_rows if r["v1_top1_flip"]) / nq, 2),
        "v1_same_tenant_drift_count": sum(1 for r in per_q_rows if r["v1_same_tenant_drift"]),
        "v1_same_tenant_drift_pct": round(100.0 * sum(1 for r in per_q_rows if r["v1_same_tenant_drift"]) / nq, 2),
        "v1_cross_tenant_drift_count": sum(1 for r in per_q_rows if r["v1_cross_tenant_drift"]),
        "v1_cross_tenant_drift_pct": round(100.0 * sum(1 for r in per_q_rows if r["v1_cross_tenant_drift"]) / nq, 2),
        "v1_before_oracle_match_count": sum(1 for r in per_q_rows if r["v1_before_oracle_match"]),
        "v1_before_oracle_match_pct": round(100.0 * sum(1 for r in per_q_rows if r["v1_before_oracle_match"]) / nq, 2),
        "v1_after_oracle_match_count": sum(1 for r in per_q_rows if r["v1_after_oracle_match"]),
        "v1_after_oracle_match_pct": round(100.0 * sum(1 for r in per_q_rows if r["v1_after_oracle_match"]) / nq, 2),
        "v2_drift_count": sum(1 for r in per_q_rows if r["v2_drift_before_vs_after"]),
        "v2_before_oracle_match_count": sum(1 for r in per_q_rows if r["v2_before_oracle_match"]),
        "v2_after_oracle_match_count": sum(1 for r in per_q_rows if r["v2_after_oracle_match"]),
        "v2_max_score_diff_before": max_score_err_before,
        "v2_max_score_diff_after": max_score_err_after,
        "oracle_drift_count": sum(1 for r in per_q_rows if r["oracle_drift_before_vs_after"]),
        "p50_ms": {
            "v1": round(percentile(t_v1, 50), 4),
            "v2": round(percentile(t_v2, 50), 4),
            "oracle": round(percentile(t_or, 50), 4),
            "tinv": round(percentile(t_ti, 50), 4),
            "psnap": round(percentile(t_ps, 50), 4),
        },
        "raw_files": {
            "id_mapping": id_map_path.name,
            "per_query": per_q_path.name,
        },
    }
    print(
        f"[R20-PartA] DONE: turns={turn_idx} id_match={summary['id_mapping_exact']}/{summary['id_mapping_total']} "
        f"v1_drift={summary['v1_drift_pct']}% (same={summary['v1_same_tenant_drift_pct']}%, cross={summary['v1_cross_tenant_drift_pct']}%) "
        f"v1_before_oracle={summary['v1_before_oracle_match_pct']}% v1_after_oracle={summary['v1_after_oracle_match_pct']}% "
        f"v2_exact={summary['v2_after_oracle_match_count']}/{nq} max_err={max_score_err_after}",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Part B: LoCoMo-10 Revision Sweep (0%, 5%, 20%, 50%) — Figure 2 Panel A
# ---------------------------------------------------------------------------


def run_part_b_locomo_revisions(run_id: str) -> Dict[str, Any]:
    print("[R20-PartB] Running LoCoMo-10 revision sweep (0/5/20/50%) with per-query raw logs...", flush=True)
    locomo_path = ROOT / "data" / "locomo10.json"
    data = json.loads(locomo_path.read_text(encoding="utf-8"))

    early_turns: List[Tuple[int, int, str, str, float]] = []
    late_turns: List[Tuple[int, int, str, str, float]] = []
    qa_queries: List[Tuple[int, str]] = []
    n_turns = 0
    for ci, conv in enumerate(data):
        convo = conv["conversation"]
        session_nums = sorted(
            int(k.split("_")[1])
            for k in convo.keys()
            if k.startswith("session_") and not k.endswith("_date_time")
        )
        mid = len(session_nums) // 2
        for s_idx, s_num in enumerate(session_nums):
            turns = convo.get(f"session_{s_num}", [])
            for ti, turn in enumerate(turns):
                txt = f"{turn.get('speaker', '')}: {turn.get('text', '')}"
                ek = f"s{s_num}_t{ti}"
                vf = float(s_num * 1000 + ti)
                n_turns += 1
                if s_idx < mid:
                    early_turns.append((ci, s_num, ek, txt, vf))
                else:
                    late_turns.append((ci, s_num, ek, txt, vf))
        for qa in conv.get("qa", [])[:25]:
            q = qa.get("question", "")
            if q:
                qa_queries.append((ci, q))

    n_queries = len(qa_queries)
    raw_path = OUT_DIR / "r20_locomo_revisions_per_query.jsonl.gz"
    all_raw_rows: List[Dict[str, Any]] = []
    rows_out: List[Dict[str, Any]] = []

    for rate in (0.0, 0.05, 0.20, 0.50):
        rng = random.Random(84000 + int(round(rate * 1000)))
        es = ChronoSnapshotStore(block_size=256, posting_block_size=128, df_promote_threshold=10**9)
        tinv = TemporalInvertedIndexBaseline()

        global_all_tf: List[Tuple[Counter, int]] = []
        early_by_conv: Dict[int, List[Tuple[int, Counter, int]]] = defaultdict(list)
        early_records: List[Tuple[int, str, str, float]] = []

        tx_clock = 1000.0
        for ci, _, ek, txt, vf in early_turns:
            tenant = f"c{ci}"
            ev = es.write(tenant, ek, txt, valid_from=vf, valid_to=INF, tx_time=tx_clock)
            tinv.write(tenant, ek, txt, valid_from=vf, valid_to=INF, tx_time=tx_clock)
            tf = Counter(tokenize(txt))
            dl = sum(tf.values())
            global_all_tf.append((tf, dl))
            early_by_conv[ci].append((ev.eid, tf, dl))
            early_records.append((ci, ek, txt, vf))
            tx_clock += 1.0

        hist_tq = tx_clock - 0.5
        hist_vq = 1e9

        def _global_rank(ci: int, query: str, pool: List[Tuple[Counter, int]]) -> List[int]:
            q_terms = list(dict.fromkeys(tokenize(query)))
            N = len(pool)
            avgdl = sum(dl for _, dl in pool) / max(1, N)
            k1, b = 1.5, 0.75
            k1p1 = k1 + 1.0
            k1_1mb = k1 * (1.0 - b)
            k1_b_inv = (k1 * b) / max(1e-9, avgdl)
            df_map = {t: sum(1 for tf, _ in pool if t in tf) for t in q_terms}
            scored = []
            for eid, tf, dl in early_by_conv[ci]:
                sc = 0.0
                for t in q_terms:
                    f = tf.get(t, 0)
                    if f > 0:
                        df = df_map[t]
                        idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
                        sc += (idf * k1p1 * f) / (f + k1_1mb + k1_b_inv * (dl or 1))
                if sc > 0.0:
                    scored.append((eid, sc))
            scored.sort(key=lambda kv: (-kv[1], kv[0]))
            return [eid for eid, _ in scored[:5]]

        es_before = [
            [(ev.eid, round(sc, 12)) for ev, sc in es.recall(f"c{ci}", q, top_k=5, as_of_valid=hist_vq, as_of_tx=hist_tq)]
            for ci, q in qa_queries
        ]
        glob_before = [_global_rank(ci, q, global_all_tf) for ci, q in qa_queries]

        all_records: List[Tuple[int, str, str, float]] = list(early_records)
        for ci, _, ek, txt, vf in late_turns:
            tenant = f"c{ci}"
            es.write(tenant, ek, txt, valid_from=vf, valid_to=INF, tx_time=tx_clock)
            tinv.write(tenant, ek, txt, valid_from=vf, valid_to=INF, tx_time=tx_clock)
            tf = Counter(tokenize(txt))
            global_all_tf.append((tf, sum(tf.values())))
            all_records.append((ci, ek, txt, vf))
            tx_clock += 1.0

        records_by_conv: Dict[int, List[Tuple[int, str, str, float]]] = defaultdict(list)
        for rec in all_records:
            records_by_conv[rec[0]].append(rec)

        append_ctrl_all_tf: List[Tuple[Counter, int]] = list(global_all_tf)
        ctrl_rng = random.Random(84500 + int(round(rate * 1000)))

        n_revisions = int(round(n_turns * rate))
        if n_revisions > 0:
            rev_targets = rng.sample(all_records, k=n_revisions)
            for ci, ek, orig_txt, vf_orig in rev_targets:
                tenant = f"c{ci}"
                vf_rev = vf_orig + 2.0
                vt_rev = vf_orig + 6.0
                peer = rng.choice(records_by_conv[ci])
                assert peer[0] == ci
                rev_txt = f"{orig_txt} {peer[2][:80]}"
                tx_rev = tx_clock
                es.write(tenant, ek, rev_txt, valid_from=vf_rev, valid_to=vt_rev, tx_time=tx_rev)
                tinv.write(tenant, ek, rev_txt, valid_from=vf_rev, valid_to=vt_rev, tx_time=tx_rev)
                tf = Counter(tokenize(rev_txt))
                global_all_tf.append((tf, sum(tf.values())))

                c_p1 = ctrl_rng.choice(records_by_conv[ci])
                c_p2 = ctrl_rng.choice(records_by_conv[ci])
                ctrl_txt = f"{c_p1[2]} {c_p2[2][:80]}"
                ctrl_tf = Counter(tokenize(ctrl_txt))
                append_ctrl_all_tf.append((ctrl_tf, sum(ctrl_tf.values())))
                tx_clock += 1.0

        glob_after = [_global_rank(ci, q, global_all_tf) for ci, q in qa_queries]
        ctrl_after = [_global_rank(ci, q, append_ctrl_all_tf) for ci, q in qa_queries]

        rate_pct = int(round(rate * 100))
        glob_drift_cnt = ctrl_drift_cnt = v2_drift_cnt = 0
        glob_top1_cnt = ctrl_top1_cnt = v2_oracle_exact = 0
        max_err = 0.0

        for qi, (ci, q) in enumerate(qa_queries):
            tenant = f"c{ci}"
            r_v2 = [(ev.eid, round(sc, 12)) for ev, sc in es.recall(tenant, q, top_k=5, as_of_valid=hist_vq, as_of_tx=hist_tq)]
            r_or = [(ev.eid, round(sc, 12)) for ev, sc in es.recall_oracle(tenant, q, top_k=5, as_of_valid=hist_vq, as_of_tx=hist_tq)]
            err = _max_score_diff(r_v2, r_or)
            max_err = max(max_err, err)

            v2_b_ids = [x for x, _ in es_before[qi]]
            v2_a_ids = [x for x, _ in r_v2]
            or_a_ids = [x for x, _ in r_or]

            gd = (glob_before[qi] != glob_after[qi])
            cd = (glob_before[qi] != ctrl_after[qi])
            vd = (v2_b_ids != v2_a_ids)
            gt1 = (glob_before[qi][:1] != glob_after[qi][:1])
            ct1 = (glob_before[qi][:1] != ctrl_after[qi][:1])
            v2_ok = (v2_a_ids == or_a_ids)

            glob_drift_cnt += int(gd)
            ctrl_drift_cnt += int(cd)
            v2_drift_cnt += int(vd)
            glob_top1_cnt += int(gt1)
            ctrl_top1_cnt += int(ct1)
            v2_oracle_exact += int(v2_ok)

            all_raw_rows.append({
                "run_id": run_id,
                "revision_rate_pct": rate_pct,
                "query_id": qi,
                "tenant": tenant,
                "question": q,
                "as_of_valid": hist_vq,
                "as_of_tx": hist_tq,
                "glob_before_ids": glob_before[qi],
                "glob_after_ids": glob_after[qi],
                "append_ctrl_after_ids": ctrl_after[qi],
                "v2_before_ids": v2_b_ids,
                "v2_after_ids": v2_a_ids,
                "oracle_after_ids": or_a_ids,
                "v2_after_scores": [s for _, s in r_v2],
                "oracle_after_scores": [s for _, s in r_or],
                "max_score_diff": err,
                "glob_drift": gd,
                "append_ctrl_drift": cd,
                "v2_drift": vd,
                "glob_top1_flip": gt1,
                "append_ctrl_top1_flip": ct1,
                "v2_oracle_exact": v2_ok,
                "error": None,
            })

        sb = es.storage_breakdown()
        tinv_post = tinv.posting_entries()
        es_post = sb["posting_pairs"]
        row_sum = {
            "revision_rate_pct": rate_pct,
            "n_revisions": n_revisions,
            "F_w": round(tinv_post / max(1, es_post), 3),
            "posting_reduction_pct": round((tinv_post - es_post) / max(1, tinv_post) * 100.0, 1),
            "global_top5_drift_pct": round(100.0 * glob_drift_cnt / n_queries, 1),
            "global_top1_flip_pct": round(100.0 * glob_top1_cnt / n_queries, 1),
            "append_ctrl_drift_pct": round(100.0 * ctrl_drift_cnt / n_queries, 1),
            "append_ctrl_top1_pct": round(100.0 * ctrl_top1_cnt / n_queries, 1),
            "chronolsm_top5_drift_pct": round(100.0 * v2_drift_cnt / n_queries, 1),
            "v2_oracle_exact_count": v2_oracle_exact,
            "max_score_diff": max_err,
        }
        rows_out.append(row_sum)
        print(
            f"[R20-PartB] rev={rate_pct:2d}%: glob={row_sum['global_top5_drift_pct']}% "
            f"ctrl={row_sum['append_ctrl_drift_pct']}% v2_drift={row_sum['chronolsm_top5_drift_pct']}% "
            f"v2_exact={v2_oracle_exact}/{n_queries} max_err={max_err}",
            flush=True,
        )

    with gzip.open(raw_path, "wt", encoding="utf-8") as f:
        for row in all_raw_rows:
            f.write(json.dumps(row) + "\n")

    return {
        "dataset": "LoCoMo-10",
        "n_turns": n_turns,
        "n_queries": n_queries,
        "rows": rows_out,
        "raw_file": raw_path.name,
        "raw_rows": len(all_raw_rows),
    }


# ---------------------------------------------------------------------------
# Part C: RQ2 Scale (10K/50K/100K, 5/5/3 repeats) — Figure 2 Panel B
# ---------------------------------------------------------------------------


def run_part_c_scale(run_id: str) -> Dict[str, Any]:
    print("[R20-PartC] Running RQ2 Scale (10K/50K/100K; 5/5/3 repeats) with full per-query raw logs...", flush=True)
    scale_configs = [
        (10000, 5, 1000, 30),
        (50000, 5, 1000, 30),
        (100000, 3, 1000, 25),
    ]
    n_warmup = 10
    raw_path = OUT_DIR / "r20_scale_per_query.jsonl.gz"

    baseline_configs = {
        "v1_global": {"memtable_limit": 512, "l0_compact_threshold": 8},
        "v2_chronolsm": {"block_size": 256, "posting_block_size": 128, "cold_page_size": 64, "df_promote_threshold": 32},
        "oracle": {"exact_full_scan_on_v2_rects": True},
        "temporal_inv_flux": {"posting_per_rect_temporal_scan": True},
        "periodic_snap_delta": {"stride": 5000},
    }

    scale_summaries: Dict[str, Any] = {}
    total_raw_rows = 0

    words_10k, cdf_10k = build_zipf_vocab(10000, alpha=1.1)

    with gzip.open(raw_path, "wt", encoding="utf-8") as gz:
        def _emit(rec: Dict[str, Any]) -> None:
            nonlocal total_raw_rows
            gz.write(json.dumps(rec) + "\n")
            total_raw_rows += 1

        for n_docs, n_repeats, n_fast, n_slow in scale_configs:
            print(f"[R20-PartC] === Scale {n_docs} docs ({n_repeats} repeats, {n_fast} fast, {n_slow} matched) ===", flush=True)
            rep_v1_head_p50, rep_v1_head_p99 = [], []
            rep_v2_head_p50, rep_v2_head_p99 = [], []
            rep_v2_hist_full_p50, rep_v2_hist_full_p99 = [], []
            rep_v2_stats_full_p50 = []

            rep_v2_matched_p50, rep_oracle_p50, rep_tinv_p50, rep_psnap_p50 = [], [], [], []
            rep_ratio_or_v2, rep_ratio_ti_v2, rep_ratio_ps_v2 = [], [], []
            total_matched_checked = 0
            total_v2_exact = total_tinv_exact = total_psnap_exact = 0
            max_score_diff_all = 0.0

            for rep in range(n_repeats):
                seed = 7000 + n_docs + rep * 37
                t_rep0 = time.perf_counter()
                rng = random.Random(seed)
                n_entities = n_docs // 5
                docs = []
                for i in range(n_docs):
                    ek = f"ent_{i % n_entities}"
                    txt = sample_zipf_doc(rng, words_10k, cdf_10k, 10, 18)
                    vf = float(1 + (i % (n_docs // 2)))
                    tx = float(1000 + i)
                    docs.append((ek, txt, vf, tx))
                words = words_10k

                v1 = ChronoLSMStore(memtable_limit=512, l0_compact_threshold=8)
                for ek, txt, vf, tx in docs:
                    v1.write("t0", ek, txt, valid_from=vf, tx_time=tx)

                v2 = ChronoSnapshotStore(block_size=256, posting_block_size=128, cold_page_size=64, df_promote_threshold=32)
                for ek, txt, vf, tx in docs:
                    v2.write("t0", ek, txt, valid_from=vf, tx_time=tx)

                t_inv = TemporalInvertedIndexBaseline()
                for ek, txt, vf, tx in docs:
                    t_inv.write("t0", ek, txt, valid_from=vf, tx_time=tx)

                p_snap = PeriodicSnapshotDeltaBaseline(stride=5000)
                for ek, txt, vf, tx in docs:
                    p_snap.write("t0", ek, txt, valid_from=vf, tx_time=tx)

                # Same query & coordinate generation as run_v2_paper_suite.py
                queries = [" ".join(rng.sample(words[20:1500], k=2)) for _ in range(n_fast)]
                coords = [
                    (
                        float(rng.randint(10, max(20, n_docs // 3))),
                        float(1000 + rng.randint(int(n_docs * 0.2), int(n_docs * 0.8))),
                    )
                    for _ in range(n_fast)
                ]

                # Explicit warmup (10 queries, excluded from aggregates)
                for wi in range(n_warmup):
                    wq = queries[wi]
                    wvq, wtq = coords[wi]
                    t0 = time.perf_counter()
                    r1 = v1.recall("t0", wq, top_k=10)
                    _emit({
                        "run_id": run_id, "n_docs": n_docs, "repeat": rep, "seed": seed,
                        "query_id": wi, "subset": "warmup", "query_type": "head",
                        "engine": "v1_global", "warmup": True, "execution_slot": 0,
                        "query_terms": wq, "valid_time": None, "tx_time": None,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 6),
                        "ordered_ids": [r.doc_id for r, _ in r1],
                        "error": None,
                    })
                    t0 = time.perf_counter()
                    r2 = v2.recall("t0", wq, top_k=10, as_of_valid=wvq, as_of_tx=wtq)
                    _emit({
                        "run_id": run_id, "n_docs": n_docs, "repeat": rep, "seed": seed,
                        "query_id": wi, "subset": "warmup", "query_type": "historical",
                        "engine": "v2_chronolsm", "warmup": True, "execution_slot": 1,
                        "query_terms": wq, "valid_time": wvq, "tx_time": wtq,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 6),
                        "ordered_ids": [e.eid for e, _ in r2],
                        "error": None,
                    })

                # 1. Full 1,000 active-head queries (counterbalanced v1 vs v2 per qi % 2)
                v1_head_ms: List[float] = []
                v2_head_ms: List[float] = []
                for qi, q in enumerate(queries):
                    order = ("v1_global", "v2_chronolsm") if (qi % 2 == 0) else ("v2_chronolsm", "v1_global")
                    for slot, eng in enumerate(order):
                        t0 = time.perf_counter()
                        if eng == "v1_global":
                            res = v1.recall("t0", q, top_k=10)
                            lat = (time.perf_counter() - t0) * 1000.0
                            v1_head_ms.append(lat)
                            ids = [r.doc_id for r, _ in res]
                            scs = [round(s, 10) for _, s in res]
                        else:
                            res = v2.recall("t0", q, top_k=10)
                            lat = (time.perf_counter() - t0) * 1000.0
                            v2_head_ms.append(lat)
                            ids = [e.eid for e, _ in res]
                            scs = [round(s, 10) for _, s in res]
                        _emit({
                            "run_id": run_id, "n_docs": n_docs, "repeat": rep, "seed": seed,
                            "query_id": qi, "subset": "full", "query_type": "head",
                            "engine": eng, "warmup": False, "execution_slot": slot,
                            "query_terms": q, "valid_time": None, "tx_time": None,
                            "latency_ms": round(lat, 6),
                            "ordered_ids": ids, "ordered_scores": scs,
                            "error": None,
                        })

                # 2. Full 1,000 historical queries (v2 full recall + v2 stats-only)
                v2_hist_full_ms: List[float] = []
                v2_stats_ms: List[float] = []
                for qi, (q, (vq, tq)) in enumerate(zip(queries, coords)):
                    t0 = time.perf_counter()
                    res = v2.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    lat = (time.perf_counter() - t0) * 1000.0
                    v2_hist_full_ms.append(lat)
                    _emit({
                        "run_id": run_id, "n_docs": n_docs, "repeat": rep, "seed": seed,
                        "query_id": qi, "subset": "full", "query_type": "historical",
                        "engine": "v2_chronolsm", "warmup": False, "execution_slot": 0,
                        "query_terms": q, "valid_time": vq, "tx_time": tq,
                        "latency_ms": round(lat, 6),
                        "ordered_ids": [e.eid for e, _ in res],
                        "ordered_scores": [round(s, 10) for _, s in res],
                        "error": None,
                    })

                    t0 = time.perf_counter()
                    st = v2.snapshot_stats("t0", q.split(), vq, tq)
                    lat_s = (time.perf_counter() - t0) * 1000.0
                    v2_stats_ms.append(lat_s)
                    _emit({
                        "run_id": run_id, "n_docs": n_docs, "repeat": rep, "seed": seed,
                        "query_id": qi, "subset": "full", "query_type": "stats_only",
                        "engine": "v2_chronolsm", "warmup": False, "execution_slot": 1,
                        "query_terms": q, "valid_time": vq, "tx_time": tq,
                        "latency_ms": round(lat_s, 6),
                        "stats_N": st[0],
                        "error": None,
                    })

                # 3. Matched subset (first n_slow queries/coords): counterbalanced 4-way
                v2_m_ms, or_m_ms, ti_m_ms, ps_m_ms = [], [], [], []
                engines_4 = ["v2_chronolsm", "oracle", "temporal_inv_flux", "periodic_snap_delta"]
                for qi in range(n_slow):
                    q = queries[qi]
                    vq, tq = coords[qi]
                    rot = qi % 4
                    order4 = engines_4[rot:] + engines_4[:rot]
                    call_out: Dict[str, Tuple[float, List[Tuple[int, float]], int]] = {}
                    for slot, eng in enumerate(order4):
                        t0 = time.perf_counter()
                        if eng == "v2_chronolsm":
                            raw_r = [(e.eid, s) for e, s in v2.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)]
                        elif eng == "oracle":
                            raw_r = [(e.eid, s) for e, s in v2.recall_oracle("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)]
                        elif eng == "temporal_inv_flux":
                            raw_r = [(eid, s) for eid, s in t_inv.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)]
                        else:
                            raw_r = [(eid, s) for eid, s in p_snap.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)]
                        lat = (time.perf_counter() - t0) * 1000.0
                        call_out[eng] = (lat, raw_r, slot)

                    or_res = call_out["oracle"][1]
                    or_ids = [x for x, _ in or_res]

                    v2_m_ms.append(call_out["v2_chronolsm"][0])
                    or_m_ms.append(call_out["oracle"][0])
                    ti_m_ms.append(call_out["temporal_inv_flux"][0])
                    ps_m_ms.append(call_out["periodic_snap_delta"][0])

                    total_matched_checked += 1
                    for eng in engines_4:
                        lat, raw_r, slot = call_out[eng]
                        ids = [x for x, _ in raw_r]
                        scs = [round(s, 10) for _, s in raw_r]
                        exact = (ids == or_ids)
                        sdiff = _max_score_diff(raw_r, or_res)
                        if eng == "v2_chronolsm":
                            total_v2_exact += int(exact)
                            max_score_diff_all = max(max_score_diff_all, sdiff)
                        elif eng == "temporal_inv_flux":
                            total_tinv_exact += int(exact)
                        elif eng == "periodic_snap_delta":
                            total_psnap_exact += int(exact)

                        _emit({
                            "run_id": run_id, "n_docs": n_docs, "repeat": rep, "seed": seed,
                            "query_id": qi, "subset": "matched", "query_type": "historical",
                            "engine": eng, "warmup": False, "execution_slot": slot,
                            "query_terms": q, "valid_time": vq, "tx_time": tq,
                            "latency_ms": round(lat, 6),
                            "ordered_ids": ids,
                            "ordered_scores": scs,
                            "oracle_ordered_ids": or_ids,
                            "exact_id_match": exact,
                            "max_score_diff": sdiff,
                            "error": None,
                        })

                rep_v1_head_p50.append(percentile(v1_head_ms, 50))
                rep_v1_head_p99.append(percentile(v1_head_ms, 99))
                rep_v2_head_p50.append(percentile(v2_head_ms, 50))
                rep_v2_head_p99.append(percentile(v2_head_ms, 99))
                rep_v2_hist_full_p50.append(percentile(v2_hist_full_ms, 50))
                rep_v2_hist_full_p99.append(percentile(v2_hist_full_ms, 99))
                rep_v2_stats_full_p50.append(percentile(v2_stats_ms, 50))

                p50_v2m = percentile(v2_m_ms, 50)
                p50_orm = percentile(or_m_ms, 50)
                p50_tim = percentile(ti_m_ms, 50)
                p50_psm = percentile(ps_m_ms, 50)
                rep_v2_matched_p50.append(p50_v2m)
                rep_oracle_p50.append(p50_orm)
                rep_tinv_p50.append(p50_tim)
                rep_psnap_p50.append(p50_psm)
                rep_ratio_or_v2.append(p50_orm / max(1e-9, p50_v2m))
                rep_ratio_ti_v2.append(p50_tim / max(1e-9, p50_v2m))
                rep_ratio_ps_v2.append(p50_psm / max(1e-9, p50_v2m))

                print(
                    f"[R20-PartC]   n={n_docs} rep={rep+1}/{n_repeats} seed={seed}: "
                    f"head v1/v2={rep_v1_head_p50[-1]:.3f}/{rep_v2_head_p50[-1]:.3f}ms "
                    f"hist v2_full={rep_v2_hist_full_p50[-1]:.3f}ms v2_matched={p50_v2m:.3f}ms "
                    f"snap={p50_psm:.2f}ms flux={p50_tim:.2f}ms oracle={p50_orm:.2f}ms "
                    f"({time.perf_counter()-t_rep0:.1f}s)",
                    flush=True,
                )

                del v1, v2, t_inv, p_snap, docs
                gc.collect()

            scale_summaries[str(n_docs)] = {
                "n_docs": n_docs,
                "repeats": n_repeats,
                "warmup_queries_per_repeat": n_warmup,
                "fast_queries_per_repeat": n_fast,
                "slow_queries_per_repeat": n_slow,
                "matched_queries_total": total_matched_checked,
                "oracle_exact_v2": total_v2_exact,
                "oracle_exact_tinv": total_tinv_exact,
                "oracle_exact_psnap": total_psnap_exact,
                "oracle_exact_pct": round(100.0 * total_v2_exact / max(1, total_matched_checked), 2),
                "max_score_diff_v2": max_score_diff_all,
                "head_latency_ms": {
                    "v1_p50": _repeat_ci(rep_v1_head_p50),
                    "v1_p99": _repeat_ci(rep_v1_head_p99),
                    "v2_p50": _repeat_ci(rep_v2_head_p50),
                    "v2_p99": _repeat_ci(rep_v2_head_p99),
                },
                "hist_latency_ms": {
                    "v2_full_p50": _repeat_ci(rep_v2_hist_full_p50),
                    "v2_full_p99": _repeat_ci(rep_v2_hist_full_p99),
                    "v2_stats_full_p50": _repeat_ci(rep_v2_stats_full_p50),
                    "v2_matched_p50": _repeat_ci(rep_v2_matched_p50),
                    "oracle_matched_p50": _repeat_ci(rep_oracle_p50),
                    "temporal_inv_flux_matched_p50": _repeat_ci(rep_tinv_p50),
                    "periodic_snap_delta_matched_p50": _repeat_ci(rep_psnap_p50),
                },
                "matched_paired_ratios": {
                    "oracle_over_v2": _repeat_ci(rep_ratio_or_v2),
                    "flux_over_v2": _repeat_ci(rep_ratio_ti_v2),
                    "snap_over_v2": _repeat_ci(rep_ratio_ps_v2),
                },
            }

    return {
        "baseline_configs": baseline_configs,
        "scales": scale_summaries,
        "raw_file": raw_path.name,
        "raw_rows": total_raw_rows,
    }


def main() -> None:
    t0 = time.perf_counter()
    run_id = f"r20_fig2_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    env_info = {
        "run_id": run_id,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version,
        "frozen_engine_sha256": _sha256_file(ROOT / "chrono_lsm" / "snapshot_engine.py"),
        "runner_sha256": _sha256_file(Path(__file__)),
    }

    part_a = run_part_a_locomo(run_id)
    part_b = run_part_b_locomo_revisions(run_id)
    part_c = run_part_c_scale(run_id)

    summary = {
        "environment": env_info,
        "wall_s": round(time.perf_counter() - t0, 2),
        "part_a_locomo": part_a,
        "part_b_locomo_revisions": part_b,
        "part_c_scale": part_c,
    }
    out_json = OUT_DIR / "r20_fig2_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R20-FIG2] ALL DONE in {summary['wall_s']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
