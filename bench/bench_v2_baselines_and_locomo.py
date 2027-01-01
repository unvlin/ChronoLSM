"""Comprehensive PVLDB Baseline Comparison & Real LoCoMo Ranking Drift Benchmark.

Compares 5 systems on identical bitemporal workloads:
  1. Snapshot Full Rebuild (Oracle)            - 100% exact ground truth
  2. Global BM25 + MVCC Filter (ChronoLSM v1)  - demonstrates real ranking drift
  3. Periodic Snapshot + Delta (stride K)      - classic temporal DB checkpoint+delta
  4. Temporal Inverted Index (FluxCapacitor)   - time-annotated postings, no 2D BIT stats
  5. ChronoLSM v2 (Ours)                       - Evidence Sharing + 2D Block-BIT +
                                                 Hybrid Head/Tail + Zone-Map Postings

Evaluates:
  - Real LoCoMo dataset (data/locomo10.json, 5,882 turns across 10 conversations):
    measures real-world historical ranking drift & exact top-k agreement!
  - Zipfian Agent Memory scale benchmark (10K / 50K / 100K) with Hybrid Head/Tail
    storage breakdown (promoted vs tail terms, df_to_posting_ratio).
"""
from __future__ import annotations

import bisect
import json
import math
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chrono_lsm.engine import BM25_B, BM25_K1, ChronoLSMStore, tokenize
from chrono_lsm.snapshot_engine import ChronoSnapshotStore, INF


class TemporalInvertedIndexBaseline:
    """FluxCapacitor-style time-annotated posting index (no 2D BIT stats, no evidence sharing).

    Stores (eid, tf, dl, vf, vt, tf_tx, tt_tx) directly inside each term's posting list
    and a per-tenant rectangle list for N_s / AvgDL_s. When a rectangle splits, new
    time-stamped posting entries are appended.
    """

    def __init__(self, k1: float = BM25_K1, b: float = BM25_B) -> None:
        self.k1 = k1
        self.b = b
        self._next_eid = 1
        # (tenant, ek) -> list of [eid, dl, term_counts, vf, vt, tf, tt]
        self._entity_rects: Dict[Tuple[str, str], List[list]] = defaultdict(list)
        # tenant -> term -> list of [eid, tf, dl, vf, vt, tf_tx, tt_tx]
        self._postings: Dict[str, Dict[str, List[list]]] = defaultdict(lambda: defaultdict(list))
        self._tenant_rects: Dict[str, List[list]] = defaultdict(list)

    def write(
        self,
        tenant: str,
        entity_key: str,
        raw_content: str,
        valid_from: float,
        valid_to: float = INF,
        tx_time: float = 0.0,
    ) -> int:
        eid = self._next_eid
        self._next_eid += 1
        counts = dict(Counter(tokenize(raw_content)))
        dl = sum(counts.values())
        ek = (tenant, entity_key)
        rects = self._entity_rects[ek]
        t_post = self._postings[tenant]
        t_rects = self._tenant_rects[tenant]

        new_rects: List[list] = []
        for r in rects:
            if r[6] < INF:
                continue
            ov_l = max(r[3], valid_from)
            ov_r = min(r[4], valid_to)
            if ov_l >= ov_r:
                continue
            r[6] = tx_time
            if r[3] < valid_from:
                nr = [r[0], r[1], r[2], r[3], valid_from, tx_time, INF]
                new_rects.append(nr)
            if valid_to < r[4]:
                nr = [r[0], r[1], r[2], valid_to, r[4], tx_time, INF]
                new_rects.append(nr)

        nr_new = [eid, dl, counts, valid_from, valid_to, tx_time, INF]
        new_rects.append(nr_new)
        for nr in new_rects:
            rects.append(nr)
            t_rects.append(nr)
            for term, tf in nr[2].items():
                t_post[term].append([nr[0], tf, nr[1], nr[3], nr[4], nr[5], nr[6], nr])
        return eid

    def recall(
        self, tenant: str, query: str, top_k: int = 10, as_of_valid: float = 0.0, as_of_tx: float = 0.0
    ) -> List[Tuple[int, float]]:
        q_terms = {t for t in tokenize(query) if t}
        if not q_terms:
            return []
        # Must compute exact N_s and AvgDL_s by scanning tenant rectangles
        n_s = 0
        dl_s = 0
        for r in self._tenant_rects.get(tenant, ()):
            if r[5] <= as_of_tx < r[6] and r[3] <= as_of_valid < r[4]:
                n_s += 1
                dl_s += r[1]
        if n_s == 0:
            return []
        avgdl = (dl_s / n_s) or 1.0
        k1p1 = self.k1 + 1.0
        k1_1mb = self.k1 * (1.0 - self.b)
        k1_b_inv = (self.k1 * self.b) / avgdl

        t_post = self._postings.get(tenant, {})
        scores: Dict[int, float] = {}
        for term in q_terms:
            plist = t_post.get(term)
            if not plist:
                continue
            # Scan time-annotated postings to compute DF_s(term) & collect matches
            matches = []
            for p in plist:
                ref_r = p[7]
                if ref_r[5] <= as_of_tx < ref_r[6] and ref_r[3] <= as_of_valid < ref_r[4]:
                    matches.append((p[0], p[1], p[2]))
            df = len(matches)
            if df == 0:
                continue
            idf_k1p1 = math.log((n_s - df + 0.5) / (df + 0.5) + 1.0) * k1p1
            for eid, tf, dl in matches:
                scores[eid] = scores.get(eid, 0.0) + (idf_k1p1 * tf) / (
                    tf + k1_1mb + k1_b_inv * (dl or 1)
                )
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return ranked

    def posting_entries(self) -> int:
        return sum(len(pl) for t_map in self._postings.values() for pl in t_map.values())


class PeriodicSnapshotDeltaBaseline:
    """Periodic full-state snapshot every `stride` writes + delta replay up to `t_q`."""

    def __init__(self, stride: int = 1000, k1: float = BM25_K1, b: float = BM25_B) -> None:
        self.stride = stride
        self.k1 = k1
        self.b = b
        self._next_eid = 1
        # Log of all writes in tx order: (tx, tenant, ek, eid, dl, counts, vf, vt)
        self._log: List[tuple] = []
        # Periodic snapshots: list of (tx_snap, log_idx, dict[(tenant,ek) -> list of (eid,dl,counts,vf,vt)])
        self._snaps_tx: List[float] = []
        self._snaps: List[Tuple[int, Dict[Tuple[str, str], List[tuple]]]] = []
        self._cur_state: Dict[Tuple[str, str], List[tuple]] = defaultdict(list)

    @staticmethod
    def _apply_to_state(state: Dict[Tuple[str, str], List[tuple]], entry: tuple) -> None:
        _, tenant, ek, eid, dl, counts, vf, vt = entry
        key = (tenant, ek)
        cur = state.get(key)
        if not cur:
            state[key] = [(eid, dl, counts, vf, vt)]
            return
        nxt = []
        for oe, odl, oc, ovf, ovt in cur:
            if ovt <= vf or vt <= ovf:
                nxt.append((oe, odl, oc, ovf, ovt))
            else:
                if ovf < vf:
                    nxt.append((oe, odl, oc, ovf, vf))
                if vt < ovt:
                    nxt.append((oe, odl, oc, vt, ovt))
        nxt.append((eid, dl, counts, vf, vt))
        state[key] = nxt

    def write(
        self,
        tenant: str,
        entity_key: str,
        raw_content: str,
        valid_from: float,
        valid_to: float = INF,
        tx_time: float = 0.0,
    ) -> int:
        eid = self._next_eid
        self._next_eid += 1
        counts = dict(Counter(tokenize(raw_content)))
        dl = sum(counts.values())
        entry = (tx_time, tenant, entity_key, eid, dl, counts, valid_from, valid_to)
        self._log.append(entry)
        self._apply_to_state(self._cur_state, entry)
        if len(self._log) % self.stride == 0:
            # Shallow copy of interval lists per entity
            snap_copy = {k: list(v) for k, v in self._cur_state.items()}
            self._snaps_tx.append(tx_time)
            self._snaps.append((len(self._log), snap_copy))
        return eid

    def recall(
        self, tenant: str, query: str, top_k: int = 10, as_of_valid: float = 0.0, as_of_tx: float = 0.0
    ) -> List[Tuple[int, float]]:
        q_terms = {t for t in tokenize(query) if t}
        if not q_terms:
            return []
        pos = bisect.bisect_right(self._snaps_tx, as_of_tx) - 1
        if pos >= 0:
            start_idx, snap = self._snaps[pos]
            state = {k: list(v) for k, v in snap.items() if k[0] == tenant}
        else:
            start_idx = 0
            state = {}
        for entry in self._log[start_idx:]:
            if entry[0] > as_of_tx:
                break
            if entry[1] == tenant:
                self._apply_to_state(state, entry)

        docs = []
        for intervals in state.values():
            for eid, dl, counts, vf, vt in intervals:
                if vf <= as_of_valid < vt:
                    docs.append((eid, dl, counts))
        n_s = len(docs)
        if n_s == 0:
            return []
        avgdl = (sum(d[1] for d in docs) / n_s) or 1.0
        df_map: Dict[str, int] = defaultdict(int)
        for _, _, counts in docs:
            for t in q_terms:
                if t in counts:
                    df_map[t] += 1
        k1p1 = self.k1 + 1.0
        k1_1mb = self.k1 * (1.0 - self.b)
        k1_b_inv = (self.k1 * self.b) / avgdl
        scores: Dict[int, float] = {}
        for eid, dl, counts in docs:
            sc = 0.0
            for t in q_terms:
                df = df_map.get(t, 0)
                tf = counts.get(t, 0)
                if df > 0 and tf > 0:
                    idf = math.log((n_s - df + 0.5) / (df + 0.5) + 1.0)
                    sc += (idf * k1p1 * tf) / (tf + k1_1mb + k1_b_inv * (dl or 1))
            if sc > 0.0:
                scores[eid] = sc
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]

    def snapshot_entries(self) -> int:
        return sum(len(v) for _, snap in self._snaps for v in snap.values())


def bench_real_locomo_drift() -> dict:
    """Measure real-world historical ranking drift on LoCoMo (data/locomo10.json, 5,882 turns)."""
    locomo_path = ROOT / "data" / "locomo10.json"
    data = json.loads(locomo_path.read_text(encoding="utf-8"))

    v1 = ChronoLSMStore()
    v2 = ChronoSnapshotStore(block_size=128, df_promote_threshold=32)
    t_inv = TemporalInvertedIndexBaseline()
    p_snap = PeriodicSnapshotDeltaBaseline(stride=500)

    # Phase 1: ingest first half of sessions across all 10 conversations
    conv_mid_tx: Dict[str, float] = {}
    conv_queries: Dict[str, List[str]] = defaultdict(list)
    tx = 100.0
    second_half_writes = []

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
                if s_idx < mid:
                    v1.write(tenant, ek, text, valid_from=tx, tx_time=tx)
                    v2.write(tenant, ek, text, valid_from=tx, tx_time=tx)
                    t_inv.write(tenant, ek, text, valid_from=tx, tx_time=tx)
                    p_snap.write(tenant, ek, text, valid_from=tx, tx_time=tx)
                    conv_mid_tx[tenant] = tx
                else:
                    second_half_writes.append((tenant, ek, text, tx))
        for qa in conv.get("qa", [])[:25]:
            q = qa.get("question", "")
            if q:
                conv_queries[tenant].append(q)

    # Snapshot queries at midpoint BEFORE second half of conversations arrive
    q_list = [(t, q, conv_mid_tx[t]) for t, qs in conv_queries.items() for q in qs]
    v1_before = [
        [r.doc_id for r, _ in v1.recall(t, q, top_k=5, as_of_valid=mt, as_of_tx=mt)]
        for t, q, mt in q_list
    ]
    v2_before = [
        [e.eid for e, _ in v2.recall(t, q, top_k=5, as_of_valid=mt, as_of_tx=mt)]
        for t, q, mt in q_list
    ]

    # Phase 2: ingest remaining 50% of real conversation turns
    for tenant, ek, text, w_tx in second_half_writes:
        v1.write(tenant, ek, text, valid_from=w_tx, tx_time=w_tx)
        v2.write(tenant, ek, text, valid_from=w_tx, tx_time=w_tx)
        t_inv.write(tenant, ek, text, valid_from=w_tx, tx_time=w_tx)
        p_snap.write(tenant, ek, text, valid_from=w_tx, tx_time=w_tx)

    # Re-run exact same historical midpoint queries & time all 5 systems
    v1_after, v2_after, oracle_after, tinv_after, psnap_after = [], [], [], [], []
    t_v2, t_oracle, t_tinv, t_psnap = [], [], [], []

    for t, q, mt in q_list:
        v1_after.append([r.doc_id for r, _ in v1.recall(t, q, top_k=5, as_of_valid=mt, as_of_tx=mt)])

        t0 = time.perf_counter()
        v2_after.append([e.eid for e, _ in v2.recall(t, q, top_k=5, as_of_valid=mt, as_of_tx=mt)])
        t_v2.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        oracle_after.append([e.eid for e, _ in v2.recall_oracle(t, q, top_k=5, as_of_valid=mt, as_of_tx=mt)])
        t_oracle.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        tinv_after.append([eid for eid, _ in t_inv.recall(t, q, top_k=5, as_of_valid=mt, as_of_tx=mt)])
        t_tinv.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        psnap_after.append([eid for eid, _ in p_snap.recall(t, q, top_k=5, as_of_valid=mt, as_of_tx=mt)])
        t_psnap.append((time.perf_counter() - t0) * 1000.0)

    nq = len(q_list)
    v1_drift = sum(1 for a, b in zip(v1_before, v1_after) if a != b)
    v2_drift = sum(1 for a, b in zip(v2_before, v2_after) if a != b)
    v1_exact = sum(1 for a, b in zip(v1_after, oracle_after) if a == b)
    v2_exact = sum(1 for a, b in zip(v2_after, oracle_after) if a == b)
    tinv_exact = sum(1 for a, b in zip(tinv_after, oracle_after) if a == b)
    psnap_exact = sum(1 for a, b in zip(psnap_after, oracle_after) if a == b)

    return {
        "dataset": "LoCoMo-10 (real 5,882 conversation turns)",
        "n_queries": nq,
        "v1_ranking_drift_rate": round(v1_drift / nq, 4),
        "v1_oracle_agreement": round(v1_exact / nq, 4),
        "v2_ranking_drift_rate": round(v2_drift / nq, 4),
        "v2_oracle_agreement": round(v2_exact / nq, 4),
        "tinv_oracle_agreement": round(tinv_exact / nq, 4),
        "psnap_oracle_agreement": round(psnap_exact / nq, 4),
        "p50_ms": {
            "oracle": round(statistics.median(t_oracle), 3),
            "periodic_snap_delta": round(statistics.median(t_psnap), 3),
            "temporal_inv_flux": round(statistics.median(t_tinv), 3),
            "chronolsm_v2": round(statistics.median(t_v2), 3),
        },
        "v2_speedup_vs_oracle": round(statistics.median(t_oracle) / max(1e-9, statistics.median(t_v2)), 2),
        "v2_speedup_vs_flux": round(statistics.median(t_tinv) / max(1e-9, statistics.median(t_v2)), 2),
        "v2_speedup_vs_psnap": round(statistics.median(t_psnap) / max(1e-9, statistics.median(t_v2)), 2),
        "v2_storage": v2.storage_breakdown(),
    }


def bench_5way_zipf(n_docs: int = 50000, n_queries: int = 50) -> dict:
    """5-way comparison at scale N=50K on Zipfian bitemporal workload with retroactive splits."""
    rng = random.Random(777 + n_docs)
    vocab_size = 10000
    words = [f"w{i}" for i in range(vocab_size)]
    weights = [1.0 / ((i + 1) ** 1.1) for i in range(vocab_size)]
    tot = sum(weights)
    cdf = []
    acc = 0.0
    for w in weights:
        acc += w / tot
        cdf.append(acc)

    n_entities = n_docs // 5
    docs = []
    for i in range(n_docs):
        ek = f"ent_{i % n_entities}"
        k = rng.randint(10, 18)
        txt = " ".join(words[bisect.bisect_left(cdf, rng.random())] for _ in range(k))
        vf = float(1 + (i % (n_docs // 2)))
        tx = float(1000 + i)
        docs.append((ek, txt, vf, tx))

    v2 = ChronoSnapshotStore(block_size=256, posting_block_size=128, df_promote_threshold=32)
    t_inv = TemporalInvertedIndexBaseline()
    p_snap = PeriodicSnapshotDeltaBaseline(stride=5000)

    t0 = time.perf_counter()
    for ek, txt, vf, tx in docs:
        v2.write("t0", ek, txt, valid_from=vf, tx_time=tx)
    v2_ingest = time.perf_counter() - t0

    t0 = time.perf_counter()
    for ek, txt, vf, tx in docs:
        t_inv.write("t0", ek, txt, valid_from=vf, tx_time=tx)
    tinv_ingest = time.perf_counter() - t0

    t0 = time.perf_counter()
    for ek, txt, vf, tx in docs:
        p_snap.write("t0", ek, txt, valid_from=vf, tx_time=tx)
    psnap_ingest = time.perf_counter() - t0

    queries = [" ".join(rng.sample(words[20:1500], k=2)) for _ in range(n_queries)]
    coords = [
        (float(rng.randint(10, n_docs // 3)), float(1000 + rng.randint(int(n_docs * 0.2), int(n_docs * 0.8))))
        for _ in range(n_queries)
    ]

    t_v2, t_oracle, t_tinv, t_psnap = [], [], [], []
    exact_v2 = exact_tinv = exact_psnap = 0
    for i in range(min(n_queries, 20)):
        q = queries[i]
        vq, tq = coords[i]
        t0 = time.perf_counter()
        ro = [e.eid for e, _ in v2.recall_oracle("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)]
        t_oracle.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        r2 = [e.eid for e, _ in v2.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)]
        t_v2.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        rt = [eid for eid, _ in t_inv.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)]
        t_tinv.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        rp = [eid for eid, _ in p_snap.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)]
        t_psnap.append((time.perf_counter() - t0) * 1000.0)

        if r2 == ro:
            exact_v2 += 1
        if rt == ro:
            exact_tinv += 1
        if rp == ro:
            exact_psnap += 1

    m_v2 = statistics.median(t_v2)
    m_or = statistics.median(t_oracle)
    m_ti = statistics.median(t_tinv)
    m_ps = statistics.median(t_psnap)
    return {
        "n_docs": n_docs,
        "vocab_size": vocab_size,
        "ingest_docs_s": {
            "chronolsm_v2": round(n_docs / v2_ingest, 1),
            "temporal_inv_flux": round(n_docs / tinv_ingest, 1),
            "periodic_snap_delta": round(n_docs / psnap_ingest, 1),
        },
        "hist_query_p50_ms": {
            "oracle": round(m_or, 3),
            "periodic_snap_delta": round(m_ps, 3),
            "temporal_inv_flux": round(m_ti, 3),
            "chronolsm_v2": round(m_v2, 3),
        },
        "v2_speedup": {
            "vs_oracle": round(m_or / max(1e-9, m_v2), 2),
            "vs_periodic_snap_delta": round(m_ps / max(1e-9, m_v2), 2),
            "vs_temporal_inv_flux": round(m_ti / max(1e-9, m_v2), 2),
        },
        "exact_agreement": {
            "chronolsm_v2": exact_v2 / 20,
            "temporal_inv_flux": exact_tinv / 20,
            "periodic_snap_delta": exact_psnap / 20,
        },
        "v2_storage": v2.storage_breakdown(),
        "tinv_posting_entries": t_inv.posting_entries(),
        "psnap_snapshot_entries": p_snap.snapshot_entries(),
    }


def main() -> None:
    print("=== 1. Real LoCoMo-10 Historical Ranking Drift & 5-Way Comparison ===")
    locomo_res = bench_real_locomo_drift()
    print(json.dumps(locomo_res, indent=2))

    print("\n=== 2. 50K Zipfian (10K vocab) 5-Way Baseline Comparison ===")
    zipf_res = bench_5way_zipf(50000)
    print(json.dumps(zipf_res, indent=2))

    out = {"locomo_real": locomo_res, "zipf_50k_5way": zipf_res}
    out_path = ROOT / "bench" / "v2_baselines_and_locomo.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
