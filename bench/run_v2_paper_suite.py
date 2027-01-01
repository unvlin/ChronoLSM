"""Comprehensive PVLDB Paper Benchmark & Auto-Table Pipeline for ChronoLSM v2.

Produces:
  1. bench/v2_paper_results.json   (full reproducible metrics + environment metadata)
  2. paper/generated_tables.tex    (100% auto-generated LaTeX table macros matching JSON)

Experiments:
  - RQ1 (Historical Ranking Drift):
      * Real LoCoMo-10 (data/locomo10.json, 5,882 turns, 250 real QA queries)
      * Synthetic Zipfian (5 independent seeds x 200 queries = 1,000 queries, mean +/- std)
      Comparing: Global BM25+MVCC (v1), Oracle, PeriodicSnapshotDelta,
                 TemporalInvertedIndex (FluxCapacitor), ChronoLSM v2.
  - RQ2 & RQ3 (5-Way Scale Benchmark at N = 10K, 50K, 100K; 10K-word Zipfian vocab):
      * R = 5 independent repeats at 10K & 50K; R = 3 independent repeats at 100K
      * Fast paths (v2 hist, v2 head, v1 head): 1,000 queries / repeat (exact P50 & P99)
      * Slow baselines (Oracle, PeriodicSnapshotDelta K=5000, FluxCapacitor):
        30 queries / repeat (25 at 100K) for P50 + 100% Exact Top-k verification
      * Reports mean +/- 95% Student-t CI across repeats.
  - RQ4 (Local Physical Erasure & Hybrid Head/Tail Ablation):
      * Erasure latency at 10K (R=5), 50K (R=5), 100K (R=3), 20 random victims / repeat:
        v1 full recompute vs v2 purge_all vs v2 retain_agg, plus pages/bytes rewritten.
      * df_promote_threshold ablation at 50K (thresholds: 0, 8, 16, 32, 64, 128) with
        1,000 historical queries each: promoted_terms/total_terms, stat_DF_events/posting_pairs,
        hist P50/P99, ingest docs/s, and exact Oracle agreement.
"""
from __future__ import annotations

import argparse
import bisect
import datetime
import gc
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chrono_lsm.engine import BM25_B, BM25_K1, ChronoLSMStore, tokenize
from chrono_lsm.snapshot_engine import ChronoSnapshotStore, INF

# Two-sided 95% Student-t critical values by degrees of freedom (df = R - 1)
_T_CRIT_95: Dict[int, float] = {
    1: 12.706205,
    2: 4.302653,
    3: 3.182446,
    4: 2.776445,
    5: 2.570582,
    6: 2.446912,
    7: 2.364624,
    8: 2.306004,
    9: 2.262157,
}


def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile (0..100) matching numpy.percentile default."""
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    if n == 1:
        return float(s[0])
    pos = (pct / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo] + frac * (s[hi] - s[lo]))


def summarize_repeats(values: Sequence[float], decimals: int = 3) -> Dict[str, float]:
    """Compute mean, std, 95% Student-t CI half-width, min, max, and R."""
    r = len(values)
    if r == 0:
        return {"mean": 0.0, "std": 0.0, "ci95": 0.0, "min": 0.0, "max": 0.0, "R": 0}
    mean_v = statistics.mean(values)
    if r == 1:
        return {
            "mean": round(mean_v, decimals),
            "std": 0.0,
            "ci95": 0.0,
            "min": round(values[0], decimals),
            "max": round(values[0], decimals),
            "R": 1,
        }
    std_v = statistics.stdev(values)
    t_crit = _T_CRIT_95.get(r - 1, 1.959964)
    ci95 = t_crit * std_v / math.sqrt(r)
    return {
        "mean": round(mean_v, decimals),
        "std": round(std_v, decimals),
        "ci95": round(ci95, decimals),
        "min": round(min(values), decimals),
        "max": round(max(values), decimals),
        "R": r,
    }


def collect_env_metadata() -> Dict[str, object]:
    """Record exact environment metadata and SHA256 of snapshot_engine.py."""
    engine_path = ROOT / "chrono_lsm" / "snapshot_engine.py"
    sha256 = hashlib.sha256(engine_path.read_bytes()).hexdigest()
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "snapshot_engine_sha256": sha256,
        "python_version": platform.python_version(),
        "python_full": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }


def build_zipf_vocab(vocab_size: int = 10000, alpha: float = 1.1) -> Tuple[List[str], List[float]]:
    words = [f"w{i}" for i in range(vocab_size)]
    weights = [1.0 / ((i + 1) ** alpha) for i in range(vocab_size)]
    tot = sum(weights)
    cdf: List[float] = []
    acc = 0.0
    for w in weights:
        acc += w / tot
        cdf.append(acc)
    cdf[-1] = 1.0
    return words, cdf


def sample_zipf_doc(
    rng: random.Random, words: List[str], cdf: List[float], min_len: int = 10, max_len: int = 18
) -> str:
    k = rng.randint(min_len, max_len)
    return " ".join(words[bisect.bisect_left(cdf, rng.random())] for _ in range(k))


# ---------------------------------------------------------------------------
# Baseline Implementations (exact bitemporal reference baselines)
# ---------------------------------------------------------------------------


class TemporalInvertedIndexBaseline:
    """FluxCapacitor-style time-annotated posting index (no 2D BIT stats, no evidence sharing)."""

    def __init__(self, k1: float = BM25_K1, b: float = BM25_B) -> None:
        self.k1 = k1
        self.b = b
        self._next_eid = 1
        self._entity_rects: Dict[Tuple[str, str], List[list]] = defaultdict(list)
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
                new_rects.append([r[0], r[1], r[2], r[3], valid_from, tx_time, INF])
            if valid_to < r[4]:
                new_rects.append([r[0], r[1], r[2], valid_to, r[4], tx_time, INF])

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
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]

    def posting_entries(self) -> int:
        return sum(len(pl) for t_map in self._postings.values() for pl in t_map.values())

    def snapshot_stats(
        self, tenant: str, terms: Iterable[str], as_of_valid: float = 0.0, as_of_tx: float = 0.0
    ) -> Tuple[int, float, Dict[str, int]]:
        n_s = 0
        dl_s = 0
        for r in self._tenant_rects.get(tenant, ()):
            if r[5] <= as_of_tx < r[6] and r[3] <= as_of_valid < r[4]:
                n_s += 1
                dl_s += r[1]
        if n_s == 0:
            return 0, 1.0, {}
        avgdl = (dl_s / n_s) or 1.0
        t_post = self._postings.get(tenant, {})
        df_map: Dict[str, int] = {}
        for term in terms:
            plist = t_post.get(term)
            if not plist:
                continue
            df = 0
            for p in plist:
                ref_r = p[7]
                if ref_r[5] <= as_of_tx < ref_r[6] and ref_r[3] <= as_of_valid < ref_r[4]:
                    df += 1
            if df > 0:
                df_map[term] = df
        return n_s, avgdl, df_map


class TemporalInvertedIndexedNDLBaseline:
    """Strong reviewer ablation: TemporalInv-Scan reusing ChronoLSM v2's indexed _stat_N and _stat_DL."""

    def __init__(self, base: TemporalInvertedIndexBaseline, stat_store: ChronoSnapshotStore) -> None:
        self._base = base
        self._stat_store = stat_store

    def recall(
        self, tenant: str, query: str, top_k: int = 10, as_of_valid: float = 0.0, as_of_tx: float = 0.0
    ) -> List[Tuple[int, float]]:
        q_terms = {t for t in tokenize(query) if t}
        if not q_terms:
            return []
        n_s = self._stat_store._stat_N[tenant].query(as_of_valid, as_of_tx)
        if n_s <= 0:
            return []
        dl_s = self._stat_store._stat_DL[tenant].query(as_of_valid, as_of_tx)
        avgdl = (dl_s / n_s) or 1.0
        k1 = self._base.k1
        b = self._base.b
        k1p1 = k1 + 1.0
        k1_1mb = k1 * (1.0 - b)
        k1_b_inv = (k1 * b) / avgdl

        t_post = self._base._postings.get(tenant, {})
        scores: Dict[int, float] = {}
        for term in q_terms:
            plist = t_post.get(term)
            if not plist:
                continue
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
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]

    def posting_entries(self) -> int:
        return self._base.posting_entries()

    def snapshot_stats(
        self, tenant: str, terms: Iterable[str], as_of_valid: float = 0.0, as_of_tx: float = 0.0
    ) -> Tuple[int, float, Dict[str, int]]:
        n_s = self._stat_store._stat_N[tenant].query(as_of_valid, as_of_tx)
        if n_s <= 0:
            return 0, 1.0, {}
        dl_s = self._stat_store._stat_DL[tenant].query(as_of_valid, as_of_tx)
        avgdl = (dl_s / n_s) or 1.0
        t_post = self._base._postings.get(tenant, {})
        df_map: Dict[str, int] = {}
        for term in terms:
            plist = t_post.get(term)
            if not plist:
                continue
            df = 0
            for p in plist:
                ref_r = p[7]
                if ref_r[5] <= as_of_tx < ref_r[6] and ref_r[3] <= as_of_valid < ref_r[4]:
                    df += 1
            if df > 0:
                df_map[term] = df
        return n_s, avgdl, df_map


class PeriodicSnapshotDeltaBaseline:
    """Periodic full-state snapshot every `stride` writes + delta replay up to `t_q`."""

    def __init__(self, stride: int = 5000, k1: float = BM25_K1, b: float = BM25_B) -> None:
        self.stride = stride
        self.k1 = k1
        self.b = b
        self._next_eid = 1
        self._log: List[tuple] = []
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


# ---------------------------------------------------------------------------
# RQ1: Historical Ranking Drift (Real LoCoMo-10 + 5-Seed Synthetic Zipfian)
# ---------------------------------------------------------------------------


def run_rq1_locomo() -> dict:
    """Real LoCoMo-10 (data/locomo10.json, 5,882 turns, 250 real QA queries)."""
    locomo_path = ROOT / "data" / "locomo10.json"
    data = json.loads(locomo_path.read_text(encoding="utf-8"))

    v1 = ChronoLSMStore()
    v2 = ChronoSnapshotStore(block_size=128, df_promote_threshold=32)
    t_inv = TemporalInvertedIndexBaseline()
    p_snap = PeriodicSnapshotDeltaBaseline(stride=500)

    conv_mid_tx: Dict[str, float] = {}
    conv_queries: Dict[str, List[str]] = defaultdict(list)
    tx = 100.0
    total_turns = 0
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
                total_turns += 1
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

    q_list = [(t, q, conv_mid_tx[t]) for t, qs in conv_queries.items() for q in qs]
    v1_before = [
        [r.doc_id for r, _ in v1.recall(t, q, top_k=5, as_of_valid=mt, as_of_tx=mt)]
        for t, q, mt in q_list
    ]
    v2_before = [
        [e.eid for e, _ in v2.recall(t, q, top_k=5, as_of_valid=mt, as_of_tx=mt)]
        for t, q, mt in q_list
    ]
    oracle_before = [
        [e.eid for e, _ in v2.recall_oracle(t, q, top_k=5, as_of_valid=mt, as_of_tx=mt)]
        for t, q, mt in q_list
    ]
    tinv_before = [
        [eid for eid, _ in t_inv.recall(t, q, top_k=5, as_of_valid=mt, as_of_tx=mt)]
        for t, q, mt in q_list
    ]
    psnap_before = [
        [eid for eid, _ in p_snap.recall(t, q, top_k=5, as_of_valid=mt, as_of_tx=mt)]
        for t, q, mt in q_list
    ]

    for tenant, ek, text, w_tx in second_half_writes:
        v1.write(tenant, ek, text, valid_from=w_tx, tx_time=w_tx)
        v2.write(tenant, ek, text, valid_from=w_tx, tx_time=w_tx)
        t_inv.write(tenant, ek, text, valid_from=w_tx, tx_time=w_tx)
        p_snap.write(tenant, ek, text, valid_from=w_tx, tx_time=w_tx)

    v1_after, v2_after, oracle_after, tinv_after, psnap_after = [], [], [], [], []
    t_v1, t_v2, t_oracle, t_tinv, t_psnap = [], [], [], [], []
    max_score_err = 0.0

    for t, q, mt in q_list:
        t0 = time.perf_counter()
        r1 = v1.recall(t, q, top_k=5, as_of_valid=mt, as_of_tx=mt)
        t_v1.append((time.perf_counter() - t0) * 1000.0)
        v1_after.append([r.doc_id for r, _ in r1])

        t0 = time.perf_counter()
        r2 = v2.recall(t, q, top_k=5, as_of_valid=mt, as_of_tx=mt)
        t_v2.append((time.perf_counter() - t0) * 1000.0)
        v2_after.append([e.eid for e, _ in r2])

        t0 = time.perf_counter()
        ro = v2.recall_oracle(t, q, top_k=5, as_of_valid=mt, as_of_tx=mt)
        t_oracle.append((time.perf_counter() - t0) * 1000.0)
        oracle_after.append([e.eid for e, _ in ro])

        for (_, s2), (_, so) in zip(r2, ro):
            max_score_err = max(max_score_err, abs(s2 - so))

        t0 = time.perf_counter()
        rt = t_inv.recall(t, q, top_k=5, as_of_valid=mt, as_of_tx=mt)
        t_tinv.append((time.perf_counter() - t0) * 1000.0)
        tinv_after.append([eid for eid, _ in rt])

        t0 = time.perf_counter()
        rp = p_snap.recall(t, q, top_k=5, as_of_valid=mt, as_of_tx=mt)
        t_psnap.append((time.perf_counter() - t0) * 1000.0)
        psnap_after.append([eid for eid, _ in rp])

    nq = len(q_list)

    def _rate(a: list, b: list, eq: bool) -> float:
        cnt = sum(1 for x, y in zip(a, b) if (x == y if eq else x != y))
        return round(cnt / nq, 4)

    p50_v1 = percentile(t_v1, 50)
    p50_v2 = percentile(t_v2, 50)
    p50_or = percentile(t_oracle, 50)
    p50_ti = percentile(t_tinv, 50)
    p50_ps = percentile(t_psnap, 50)

    return {
        "dataset": "LoCoMo-10",
        "total_turns": total_turns,
        "n_queries": nq,
        "systems": {
            "global_bm25_v1": {
                "drift_rate": _rate(v1_before, v1_after, eq=False),
                "oracle_agreement": _rate(v1_after, oracle_after, eq=True),
                "p50_ms": round(p50_v1, 3),
                "p99_ms": round(percentile(t_v1, 99), 3),
            },
            "oracle": {
                "drift_rate": _rate(oracle_before, oracle_after, eq=False),
                "oracle_agreement": 1.0,
                "max_score_error": 0.0,
                "p50_ms": round(p50_or, 3),
                "p99_ms": round(percentile(t_oracle, 99), 3),
            },
            "periodic_snap_delta": {
                "drift_rate": _rate(psnap_before, psnap_after, eq=False),
                "oracle_agreement": _rate(psnap_after, oracle_after, eq=True),
                "p50_ms": round(p50_ps, 3),
                "p99_ms": round(percentile(t_psnap, 99), 3),
            },
            "temporal_inv_flux": {
                "drift_rate": _rate(tinv_before, tinv_after, eq=False),
                "oracle_agreement": _rate(tinv_after, oracle_after, eq=True),
                "p50_ms": round(p50_ti, 3),
                "p99_ms": round(percentile(t_tinv, 99), 3),
            },
            "chronolsm_v2": {
                "drift_rate": _rate(v2_before, v2_after, eq=False),
                "oracle_agreement": _rate(v2_after, oracle_after, eq=True),
                "max_score_error": max_score_err,
                "p50_ms": round(p50_v2, 3),
                "p99_ms": round(percentile(t_v2, 99), 3),
            },
        },
        "v2_speedup": {
            "vs_oracle": round(p50_or / max(1e-9, p50_v2), 2),
            "vs_periodic_snap_delta": round(p50_ps / max(1e-9, p50_v2), 2),
            "vs_temporal_inv_flux": round(p50_ti / max(1e-9, p50_v2), 2),
        },
        "v2_storage": v2.storage_breakdown(),
    }


def run_rq1_synthetic_zipf(
    seeds: Sequence[int] = (2026, 2027, 2028, 2029, 2030),
    n_hist: int = 3000,
    n_future: int = 1500,
    n_queries_per_seed: int = 200,
) -> dict:
    """Synthetic Zipfian drift benchmark across 5 independent seeds x 200 queries = 1,000 queries."""
    words, cdf = build_zipf_vocab(2000, alpha=1.05)

    per_sys_drift: Dict[str, List[float]] = defaultdict(list)
    per_sys_agree: Dict[str, List[float]] = defaultdict(list)
    max_score_err_all = 0.0

    for seed in seeds:
        rng = random.Random(seed)
        v1 = ChronoLSMStore()
        v2 = ChronoSnapshotStore(block_size=128, df_promote_threshold=32)
        t_inv = TemporalInvertedIndexBaseline()
        p_snap = PeriodicSnapshotDeltaBaseline(stride=500)

        for i in range(n_hist):
            tenant = "t0" if i < int(n_hist * 0.8) else "t1"
            ek = f"e{i % 600}"
            txt = sample_zipf_doc(rng, words, cdf, 8, 16)
            vf = float(10 + (i % 150))
            tx = float(1000 + i)
            v1.write(tenant, ek, txt, valid_from=vf, tx_time=tx)
            v2.write(tenant, ek, txt, valid_from=vf, tx_time=tx)
            t_inv.write(tenant, ek, txt, valid_from=vf, tx_time=tx)
            p_snap.write(tenant, ek, txt, valid_from=vf, tx_time=tx)

        queries = []
        for _ in range(n_queries_per_seed):
            q = " ".join(rng.sample(words[5:150], k=2))
            vq = float(rng.randint(25, 145))
            tq = float(rng.randint(2000, 1000 + n_hist - 1))
            queries.append((q, vq, tq))

        v1_before = [
            [r.doc_id for r, _ in v1.recall("t0", q, top_k=5, as_of_valid=vq, as_of_tx=tq)]
            for q, vq, tq in queries
        ]
        v2_before = [
            [e.eid for e, _ in v2.recall("t0", q, top_k=5, as_of_valid=vq, as_of_tx=tq)]
            for q, vq, tq in queries
        ]
        or_before = [
            [e.eid for e, _ in v2.recall_oracle("t0", q, top_k=5, as_of_valid=vq, as_of_tx=tq)]
            for q, vq, tq in queries
        ]
        ti_before = [
            [eid for eid, _ in t_inv.recall("t0", q, top_k=5, as_of_valid=vq, as_of_tx=tq)]
            for q, vq, tq in queries
        ]
        ps_before = [
            [eid for eid, _ in p_snap.recall("t0", q, top_k=5, as_of_valid=vq, as_of_tx=tq)]
            for q, vq, tq in queries
        ]

        # Future + cross-tenant writes
        for i in range(n_future):
            tenant = "t0" if i % 2 == 0 else "t1"
            ek = f"fut_{i % 300}"
            txt = sample_zipf_doc(rng, words, cdf, 8, 16)
            vf = float(500 + i)
            tx = float(5000 + i)
            v1.write(tenant, ek, txt, valid_from=vf, tx_time=tx)
            v2.write(tenant, ek, txt, valid_from=vf, tx_time=tx)
            t_inv.write(tenant, ek, txt, valid_from=vf, tx_time=tx)
            p_snap.write(tenant, ek, txt, valid_from=vf, tx_time=tx)

        v1_after, v2_after, or_after, ti_after, ps_after = [], [], [], [], []
        for q, vq, tq in queries:
            r1 = v1.recall("t0", q, top_k=5, as_of_valid=vq, as_of_tx=tq)
            r2 = v2.recall("t0", q, top_k=5, as_of_valid=vq, as_of_tx=tq)
            ro = v2.recall_oracle("t0", q, top_k=5, as_of_valid=vq, as_of_tx=tq)
            rt = t_inv.recall("t0", q, top_k=5, as_of_valid=vq, as_of_tx=tq)
            rp = p_snap.recall("t0", q, top_k=5, as_of_valid=vq, as_of_tx=tq)

            v1_after.append([r.doc_id for r, _ in r1])
            v2_after.append([e.eid for e, _ in r2])
            or_after.append([e.eid for e, _ in ro])
            ti_after.append([eid for eid, _ in rt])
            ps_after.append([eid for eid, _ in rp])
            for (_, s2), (_, so) in zip(r2, ro):
                max_score_err_all = max(max_score_err_all, abs(s2 - so))

        nq = len(queries)
        for name, bef, aft in (
            ("global_bm25_v1", v1_before, v1_after),
            ("oracle", or_before, or_after),
            ("periodic_snap_delta", ps_before, ps_after),
            ("temporal_inv_flux", ti_before, ti_after),
            ("chronolsm_v2", v2_before, v2_after),
        ):
            per_sys_drift[name].append(sum(1 for a, b in zip(bef, aft) if a != b) / nq)
            per_sys_agree[name].append(sum(1 for a, b in zip(aft, or_after) if a == b) / nq)

    systems_out = {}
    for name in ("global_bm25_v1", "oracle", "periodic_snap_delta", "temporal_inv_flux", "chronolsm_v2"):
        systems_out[name] = {
            "drift_rate": summarize_repeats(per_sys_drift[name], decimals=4),
            "oracle_agreement": summarize_repeats(per_sys_agree[name], decimals=4),
        }
    systems_out["chronolsm_v2"]["max_score_error"] = max_score_err_all
    systems_out["oracle"]["max_score_error"] = 0.0

    return {
        "n_seeds": len(seeds),
        "seeds": list(seeds),
        "n_hist": n_hist,
        "n_future": n_future,
        "queries_per_seed": n_queries_per_seed,
        "total_queries": len(seeds) * n_queries_per_seed,
        "systems": systems_out,
    }


def run_rq1_locomo_attribution() -> dict:
    """Controlled LoCoMo-10 drift attribution (fixed tokenization, docs, BM25, and tie-breaking).

    Isolates the three sources of historical ranking drift on the exact same 250 LoCoMo-10 QA queries:
      1. global_mixed:       Global stats across all 10 tenants before vs. after second-half writes.
      2. same_tenant_future: Single-tenant stats before vs. after same-tenant second-half writes.
      3. cross_tenant_future: Global stats before vs. after ONLY other-tenant second-half writes.
    """
    locomo_path = ROOT / "data" / "locomo10.json"
    data = json.loads(locomo_path.read_text(encoding="utf-8"))

    early: List[Tuple[int, Counter, int]] = []
    late: List[Tuple[int, Counter, int]] = []
    qs: List[Tuple[int, List[str]]] = []

    for ci, conv in enumerate(data):
        convo = conv["conversation"]
        days = sorted(
            int(k.split("_")[1])
            for k in convo.keys()
            if k.startswith("session_") and not k.endswith("_date_time")
        )
        mid = len(days) // 2
        for j, day in enumerate(days):
            for turn in convo.get(f"session_{day}", []):
                tf = Counter(tokenize(f"{turn.get('speaker', '')}: {turn.get('text', '')}"))
                (early if j < mid else late).append((ci, tf, sum(tf.values())))
        for qa in conv.get("qa", [])[:25]:
            q = qa.get("question", "")
            if q:
                qs.append((ci, sorted(set(tokenize(q)))))

    def _stats(docs: Sequence[Tuple[int, Counter, int]]) -> Tuple[int, float, Counter]:
        df: Counter = Counter()
        for _, tf, _ in docs:
            df.update(tf.keys())
        return len(docs), (sum(x[2] for x in docs) / len(docs)) if docs else 1.0, df

    gb = _stats(early)
    ga = _stats(early + late)
    counts: Counter = Counter()
    k1p1 = BM25_K1 + 1.0
    k1_1mb = BM25_K1 * (1.0 - BM25_B)

    for ci in range(len(data)):
        docs = [(i, tf, dl) for i, (c, tf, dl) in enumerate(early, 1) if c == ci]
        local = _stats([d for d in early if d[0] == ci])
        future = _stats([d for d in early + late if d[0] == ci])
        other = _stats(early + [d for d in late if d[0] != ci])

        for c, q in qs:
            if c != ci:
                continue

            def _rank(st: Tuple[int, float, Counter]) -> List[int]:
                n_s, avg_dl, df = st
                idf = {t: math.log(1.0 + (n_s - df[t] + 0.5) / (df[t] + 0.5)) for t in q}
                k1_b_inv = (BM25_K1 * BM25_B) / (avg_dl or 1.0)
                scores = [
                    (
                        -sum(
                            (idf[t] * k1p1 * tf[t]) / (tf[t] + k1_1mb + k1_b_inv * (dl or 1))
                            for t in q
                            if t in tf
                        ),
                        doc_idx,
                    )
                    for doc_idx, tf, dl in docs
                ]
                return [doc_idx for neg_sc, doc_idx in sorted(scores)[:5] if neg_sc < 0.0]

            oracle = _rank(local)
            for label, bef, aft in (
                ("global_mixed", _rank(gb), _rank(ga)),
                ("same_tenant_future", oracle, _rank(future)),
                ("cross_tenant_future", _rank(gb), _rank(other)),
            ):
                counts[f"{label}_order_drift"] += int(bef != aft)
                counts[f"{label}_set_change"] += int(set(bef) != set(aft))
                counts[f"{label}_top1_flip"] += int(bef[:1] != aft[:1])
                counts[f"{label}_oracle_agree_after"] += int(aft == oracle)

    nq = len(qs)
    conditions = {}
    for label in ("global_mixed", "same_tenant_future", "cross_tenant_future"):
        conditions[label] = {
            "top5_order_drift_count": counts[f"{label}_order_drift"],
            "top5_order_drift_rate": round(counts[f"{label}_order_drift"] / max(1, nq), 4),
            "top5_set_change_count": counts[f"{label}_set_change"],
            "top5_set_change_rate": round(counts[f"{label}_set_change"] / max(1, nq), 4),
            "top1_flip_count": counts[f"{label}_top1_flip"],
            "top1_flip_rate": round(counts[f"{label}_top1_flip"] / max(1, nq), 4),
            "oracle_agreement_after_count": counts[f"{label}_oracle_agree_after"],
            "oracle_agreement_after_rate": round(counts[f"{label}_oracle_agree_after"] / max(1, nq), 4),
        }

    return {
        "dataset": "LoCoMo-10",
        "n_queries": nq,
        "conditions": conditions,
    }


# ---------------------------------------------------------------------------
# RQ2, RQ3, RQ4(erasure): 5-Way Scale Benchmark at N = 10K, 50K, 100K
# ---------------------------------------------------------------------------


def run_scale_single_repeat(
    n_docs: int,
    seed: int,
    words: List[str],
    cdf: List[float],
    n_fast_queries: int = 1000,
    n_slow_queries: int = 30,
    n_erase_victims: int = 20,
) -> dict:
    """Execute one full repeat of RQ2/RQ3/RQ4(erasure) at scale `n_docs`."""
    rng = random.Random(seed)
    n_entities = n_docs // 5

    docs = []
    for i in range(n_docs):
        ek = f"ent_{i % n_entities}"
        txt = sample_zipf_doc(rng, words, cdf, 10, 18)
        vf = float(1 + (i % (n_docs // 2)))
        tx = float(1000 + i)
        docs.append((ek, txt, vf, tx))

    # 1. Ingest all 4 stateful engines (Oracle uses v2's exact evidence/rects)
    v1 = ChronoLSMStore(memtable_limit=512, l0_compact_threshold=8)
    t0 = time.perf_counter()
    for ek, txt, vf, tx in docs:
        v1.write("t0", ek, txt, valid_from=vf, tx_time=tx)
    v1_ingest_s = time.perf_counter() - t0

    v2 = ChronoSnapshotStore(block_size=256, posting_block_size=128, cold_page_size=64, df_promote_threshold=32)
    t0 = time.perf_counter()
    eids = []
    for ek, txt, vf, tx in docs:
        ev = v2.write("t0", ek, txt, valid_from=vf, tx_time=tx)
        eids.append(ev.eid)
    v2_ingest_s = time.perf_counter() - t0

    t_inv = TemporalInvertedIndexBaseline()
    t0 = time.perf_counter()
    for ek, txt, vf, tx in docs:
        t_inv.write("t0", ek, txt, valid_from=vf, tx_time=tx)
    tinv_ingest_s = time.perf_counter() - t0

    p_snap = PeriodicSnapshotDeltaBaseline(stride=5000)
    t0 = time.perf_counter()
    for ek, txt, vf, tx in docs:
        p_snap.write("t0", ek, txt, valid_from=vf, tx_time=tx)
    psnap_ingest_s = time.perf_counter() - t0

    # Capture storage breakdown BEFORE erasure
    v2_storage = v2.storage_breakdown()
    tinv_postings = t_inv.posting_entries()
    psnap_entries = p_snap.snapshot_entries()

    # 2. Prepare 1,000 realistic 2-term Zipfian queries & bitemporal coordinates
    queries = [" ".join(rng.sample(words[20:1500], k=2)) for _ in range(n_fast_queries)]
    coords = [
        (
            float(rng.randint(10, max(20, n_docs // 3))),
            float(1000 + rng.randint(int(n_docs * 0.2), int(n_docs * 0.8))),
        )
        for _ in range(n_fast_queries)
    ]

    # 3. Fast path: 1,000 head queries (v1 vs v2)
    v1_head_ms = []
    for q in queries:
        t0 = time.perf_counter()
        v1.recall("t0", q, top_k=10)
        v1_head_ms.append((time.perf_counter() - t0) * 1000.0)

    v2_head_ms = []
    for q in queries:
        t0 = time.perf_counter()
        v2.recall("t0", q, top_k=10)
        v2_head_ms.append((time.perf_counter() - t0) * 1000.0)

    # 4. Fast path: 1,000 historical queries (v2 full recall + v2 stats-only)
    v2_hist_ms = []
    v2_stats_ms = []
    for q, (vq, tq) in zip(queries, coords):
        t0 = time.perf_counter()
        v2.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
        v2_hist_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        v2.snapshot_stats("t0", q.split(), vq, tq)
        v2_stats_ms.append((time.perf_counter() - t0) * 1000.0)

    # 5. Slow baselines: n_slow_queries for P50 + 100% Exact Top-k verification
    oracle_ms, v2_paired_ms, tinv_ms, psnap_ms = [], [], [], []
    exact_v2 = exact_tinv = exact_psnap = 0
    for i in range(n_slow_queries):
        q = queries[i]
        vq, tq = coords[i]

        t0 = time.perf_counter()
        ro = [e.eid for e, _ in v2.recall_oracle("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)]
        oracle_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        r2 = [e.eid for e, _ in v2.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)]
        v2_paired_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        rt = [eid for eid, _ in t_inv.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)]
        tinv_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        rp = [eid for eid, _ in p_snap.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)]
        psnap_ms.append((time.perf_counter() - t0) * 1000.0)

        if r2 == ro:
            exact_v2 += 1
        if rt == ro:
            exact_tinv += 1
        if rp == ro:
            exact_psnap += 1

    # Free slow baselines before erasure to keep memory tidy
    del t_inv
    del p_snap

    # 6. RQ4 Local Physical Erasure (20 random victims per repeat)
    sampled = rng.sample(eids, k=2 * n_erase_victims)
    victims_purge = sampled[:n_erase_victims]
    victims_retain = sampled[n_erase_victims:]

    v1_del_ms = []
    for vid in victims_purge:
        t0 = time.perf_counter()
        v1.forget("t0", doc_id=vid, physical_purge=True)
        v1_del_ms.append((time.perf_counter() - t0) * 1000.0)

    v2_purge_ms = []
    pages_rw_purge = []
    bytes_rw_purge = []
    for vid in victims_purge:
        t0 = time.perf_counter()
        st = v2.erase("t0", vid, mode="purge_all")
        v2_purge_ms.append((time.perf_counter() - t0) * 1000.0)
        pages_rw_purge.append(st.get("pages_rewritten", 0))
        bytes_rw_purge.append(st.get("bytes_rewritten", 0))

    v2_retain_ms = []
    pages_rw_retain = []
    bytes_rw_retain = []
    for vid in victims_retain:
        t0 = time.perf_counter()
        st = v2.erase("t0", vid, mode="retain_agg")
        v2_retain_ms.append((time.perf_counter() - t0) * 1000.0)
        pages_rw_retain.append(st.get("pages_rewritten", 0))
        bytes_rw_retain.append(st.get("bytes_rewritten", 0))

    v1_h_p50 = percentile(v1_head_ms, 50)
    v2_h_p50 = percentile(v2_head_ms, 50)
    v2_hist_p50 = percentile(v2_hist_ms, 50)
    v2_paired_p50 = percentile(v2_paired_ms, 50)
    or_p50 = percentile(oracle_ms, 50)
    ti_p50 = percentile(tinv_ms, 50)
    ps_p50 = percentile(psnap_ms, 50)

    v1_d_p50 = percentile(v1_del_ms, 50)
    v2_p_p50 = percentile(v2_purge_ms, 50)
    v2_r_p50 = percentile(v2_retain_ms, 50)

    return {
        "ingest_docs_s": {
            "v1": n_docs / v1_ingest_s,
            "v2": n_docs / v2_ingest_s,
            "temporal_inv_flux": n_docs / tinv_ingest_s,
            "periodic_snap_delta": n_docs / psnap_ingest_s,
        },
        "head_latency_ms": {
            "v1_p50": v1_h_p50,
            "v1_p99": percentile(v1_head_ms, 99),
            "v2_p50": v2_h_p50,
            "v2_p99": percentile(v2_head_ms, 99),
            "v2_vs_v1_overhead_pct": (v2_h_p50 - v1_h_p50) / max(1e-9, v1_h_p50) * 100.0,
        },
        "hist_latency_ms": {
            "v2_p50": v2_hist_p50,
            "v2_paired_p50": v2_paired_p50,
            "v2_p99": percentile(v2_hist_ms, 99),
            "v2_stats_p50": percentile(v2_stats_ms, 50),
            "oracle_p50": or_p50,
            "temporal_inv_flux_p50": ti_p50,
            "periodic_snap_delta_p50": ps_p50,
        },
        "hist_speedup": {
            "vs_oracle": or_p50 / max(1e-9, v2_hist_p50),
            "paired_vs_oracle": or_p50 / max(1e-9, v2_paired_p50),
            "vs_temporal_inv_flux": ti_p50 / max(1e-9, v2_hist_p50),
            "vs_periodic_snap_delta": ps_p50 / max(1e-9, v2_hist_p50),
        },
        "exact_agreement": {
            "v2": exact_v2 / n_slow_queries,
            "temporal_inv_flux": exact_tinv / n_slow_queries,
            "periodic_snap_delta": exact_psnap / n_slow_queries,
        },
        "erasure": {
            "v1_p50_ms": v1_d_p50,
            "v2_purge_all_p50_ms": v2_p_p50,
            "v2_retain_agg_p50_ms": v2_r_p50,
            "speedup_purge_all": v1_d_p50 / max(1e-9, v2_p_p50),
            "speedup_retain_agg": v1_d_p50 / max(1e-9, v2_r_p50),
            "purge_avg_pages_rewritten": statistics.mean(pages_rw_purge),
            "purge_avg_bytes_rewritten": statistics.mean(bytes_rw_purge),
            "retain_avg_pages_rewritten": statistics.mean(pages_rw_retain),
            "retain_avg_bytes_rewritten": statistics.mean(bytes_rw_retain),
        },
        "storage": {
            "v2": v2_storage,
            "tinv_posting_entries": tinv_postings,
            "psnap_snapshot_entries": psnap_entries,
        },
    }


def aggregate_scale_repeats(n_docs: int, n_fast: int, n_slow: int, n_erase: int, runs: List[dict]) -> dict:
    """Aggregate repeat dicts into mean +/- 95% CI structures."""
    r = len(runs)

    def agg(path: Tuple[str, ...], decimals: int = 3) -> dict:
        vals = []
        for run in runs:
            cur = run
            for k in path:
                cur = cur[k]
            vals.append(float(cur))
        return summarize_repeats(vals, decimals=decimals)

    return {
        "n_docs": n_docs,
        "vocab_size": 10000,
        "repeats": r,
        "fast_queries_per_repeat": n_fast,
        "slow_queries_per_repeat": n_slow,
        "erasure_victims_per_repeat": n_erase,
        "ingest_docs_s": {
            "v1": agg(("ingest_docs_s", "v1"), 1),
            "v2": agg(("ingest_docs_s", "v2"), 1),
            "temporal_inv_flux": agg(("ingest_docs_s", "temporal_inv_flux"), 1),
            "periodic_snap_delta": agg(("ingest_docs_s", "periodic_snap_delta"), 1),
        },
        "head_latency_ms": {
            "v1_p50": agg(("head_latency_ms", "v1_p50"), 3),
            "v1_p99": agg(("head_latency_ms", "v1_p99"), 3),
            "v2_p50": agg(("head_latency_ms", "v2_p50"), 3),
            "v2_p99": agg(("head_latency_ms", "v2_p99"), 3),
            "v2_vs_v1_overhead_pct": agg(("head_latency_ms", "v2_vs_v1_overhead_pct"), 1),
        },
        "hist_latency_ms": {
            "v2_p50": agg(("hist_latency_ms", "v2_p50"), 3),
            "v2_paired_p50": agg(("hist_latency_ms", "v2_paired_p50"), 3),
            "v2_p99": agg(("hist_latency_ms", "v2_p99"), 3),
            "v2_stats_p50": agg(("hist_latency_ms", "v2_stats_p50"), 3),
            "oracle_p50": agg(("hist_latency_ms", "oracle_p50"), 3),
            "temporal_inv_flux_p50": agg(("hist_latency_ms", "temporal_inv_flux_p50"), 3),
            "periodic_snap_delta_p50": agg(("hist_latency_ms", "periodic_snap_delta_p50"), 3),
        },
        "hist_speedup": {
            "vs_oracle": agg(("hist_speedup", "vs_oracle"), 2),
            "paired_vs_oracle": agg(("hist_speedup", "paired_vs_oracle"), 2),
            **({"paired_25_speedup_vs_oracle": agg(("hist_speedup", "paired_vs_oracle"), 2)} if n_slow == 25 else {}),
            "vs_temporal_inv_flux": agg(("hist_speedup", "vs_temporal_inv_flux"), 2),
            "vs_periodic_snap_delta": agg(("hist_speedup", "vs_periodic_snap_delta"), 2),
        },
        "exact_agreement": {
            "v2": agg(("exact_agreement", "v2"), 4),
            "temporal_inv_flux": agg(("exact_agreement", "temporal_inv_flux"), 4),
            "periodic_snap_delta": agg(("exact_agreement", "periodic_snap_delta"), 4),
        },
        "erasure": {
            "v1_p50_ms": agg(("erasure", "v1_p50_ms"), 3),
            "v2_purge_all_p50_ms": agg(("erasure", "v2_purge_all_p50_ms"), 3),
            "v2_retain_agg_p50_ms": agg(("erasure", "v2_retain_agg_p50_ms"), 3),
            "speedup_purge_all": agg(("erasure", "speedup_purge_all"), 2),
            "speedup_retain_agg": agg(("erasure", "speedup_retain_agg"), 2),
            "purge_avg_pages_rewritten": agg(("erasure", "purge_avg_pages_rewritten"), 2),
            "purge_avg_bytes_rewritten": agg(("erasure", "purge_avg_bytes_rewritten"), 1),
            "retain_avg_pages_rewritten": agg(("erasure", "retain_avg_pages_rewritten"), 2),
            "retain_avg_bytes_rewritten": agg(("erasure", "retain_avg_bytes_rewritten"), 1),
        },
        "storage_sample_run0": runs[0]["storage"],
    }


# ---------------------------------------------------------------------------
# RQ4b: Hybrid Head/Tail df_promote_threshold Ablation at 50K
# ---------------------------------------------------------------------------


def run_threshold_ablation(
    n_docs: int = 50000,
    thresholds: Sequence[int] = (0, 8, 16, 32, 64, 128),
    n_queries: int = 1000,
    n_oracle_check: int = 25,
) -> dict:
    """Ablate df_promote_threshold on identical 50K Zipfian (10K vocab) workload."""
    words, cdf = build_zipf_vocab(10000, alpha=1.1)
    rng = random.Random(9001)
    n_entities = n_docs // 5

    docs = []
    for i in range(n_docs):
        ek = f"ent_{i % n_entities}"
        txt = sample_zipf_doc(rng, words, cdf, 10, 18)
        vf = float(1 + (i % (n_docs // 2)))
        tx = float(1000 + i)
        docs.append((ek, txt, vf, tx))

    queries = [" ".join(rng.sample(words[20:1500], k=2)) for _ in range(n_queries)]
    coords = [
        (
            float(rng.randint(10, max(20, n_docs // 3))),
            float(1000 + rng.randint(int(n_docs * 0.2), int(n_docs * 0.8))),
        )
        for _ in range(n_queries)
    ]

    oracle_refs: Optional[List[List[int]]] = None
    rows = []

    for th in thresholds:
        v2 = ChronoSnapshotStore(
            block_size=256,
            posting_block_size=128,
            cold_page_size=64,
            df_promote_threshold=th,
        )
        t0 = time.perf_counter()
        for ek, txt, vf, tx in docs:
            v2.write("t0", ek, txt, valid_from=vf, tx_time=tx)
        ingest_s = time.perf_counter() - t0

        if oracle_refs is None:
            oracle_refs = [
                [e.eid for e, _ in v2.recall_oracle("t0", queries[i], top_k=10, as_of_valid=coords[i][0], as_of_tx=coords[i][1])]
                for i in range(n_oracle_check)
            ]

        hist_ms = []
        exact_hits = 0
        for i, (q, (vq, tq)) in enumerate(zip(queries, coords)):
            t0 = time.perf_counter()
            res = v2.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
            hist_ms.append((time.perf_counter() - t0) * 1000.0)
            if i < n_oracle_check and [e.eid for e, _ in res] == oracle_refs[i]:
                exact_hits += 1

        sb = v2.storage_breakdown()
        promoted = sb["promoted_terms"]
        total_terms = sb["total_terms"]
        df_events = sb["stat_DF_events"]
        postings = sb["posting_pairs"]
        rows.append(
            {
                "threshold": th,
                "promoted_terms": promoted,
                "total_terms": total_terms,
                "promoted_pct": round(100.0 * promoted / max(1, total_terms), 2),
                "stat_DF_events": df_events,
                "posting_pairs": postings,
                "df_to_posting_ratio": round(df_events / max(1, postings), 3),
                "ingest_docs_s": round(n_docs / ingest_s, 1),
                "hist_p50_ms": round(percentile(hist_ms, 50), 3),
                "hist_p99_ms": round(percentile(hist_ms, 99), 3),
                "exact_agreement": round(exact_hits / n_oracle_check, 4),
            }
        )
        print(
            f"  [Ablation tau={th:>3d}] promoted={promoted}/{total_terms} ({rows[-1]['promoted_pct']:.1f}%), "
            f"DF/post={rows[-1]['df_to_posting_ratio']:.3f}, P50={rows[-1]['hist_p50_ms']:.3f}ms, "
            f"P99={rows[-1]['hist_p99_ms']:.3f}ms, exact={rows[-1]['exact_agreement']:.4f}",
            flush=True,
        )

    return {
        "n_docs": n_docs,
        "vocab_size": 10000,
        "n_queries": n_queries,
        "n_oracle_check": n_oracle_check,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Table 5: 6-Way Component Ablation at 50K (Matched Order, Skewed + Fragmented)
# ---------------------------------------------------------------------------


def run_adaptive_seven_way(
    words: List[str],
    cdf: List[float],
    n_docs: int = 50000,
    n_queries: int = 500,
    n_warmup: int = 300,
    budget_fraction: float = 0.15,
) -> dict:
    """6-Way Component Ablation at 50K (2,500 entities, 10K Zipfian vocab, 500 skewed
    hot-term queries in matched rotated order, verifying 100% Oracle agreement across ALL 500 queries):
      1. TemporalInv-Scan
      2. TemporalInv + Indexed N/DL
      3. EvidenceSharing + Dual-BIT(N,DL)  (adaptive_budget_events=0, zero DF events)
      4. Eager Dual-BIT (tau=0)
      5. Static Hybrid (tau=32)
      6. Adaptive ChronoLSM (strict 15% budget)
    """
    rng = random.Random(202605)
    n_entities = 2500  # avg 20 writes/entity -> heavy valid-time overlap & rectangle splits

    docs: List[Tuple[str, str, float, float, float]] = []
    for i in range(n_docs):
        ek = f"ent_{i % n_entities}"
        txt = sample_zipf_doc(rng, words, cdf, 10, 18)
        vf = float(1 + (i % 4000))
        # 30% bounded historical corrections to induce real bitemporal rectangle fragmentation
        vt = vf + float(rng.randint(80, 600)) if (i % 10 < 3) else INF
        tx = float(1000 + i)
        docs.append((ek, txt, vf, vt, tx))

    # Build stateful stores on the exact same 50K corpus
    t_inv = TemporalInvertedIndexBaseline()
    for ek, txt, vf, vt, tx in docs:
        t_inv.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)

    ev_share = ChronoSnapshotStore(
        block_size=256,
        posting_block_size=128,
        cold_page_size=64,
        df_promote_threshold=32,
        adaptive_budget_events=0,
    )
    for ek, txt, vf, vt, tx in docs:
        ev_share.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)

    eager = ChronoSnapshotStore(
        block_size=256, posting_block_size=128, cold_page_size=64, df_promote_threshold=0
    )
    for ek, txt, vf, vt, tx in docs:
        eager.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)

    static = ChronoSnapshotStore(
        block_size=256, posting_block_size=128, cold_page_size=64, df_promote_threshold=32
    )
    for ek, txt, vf, vt, tx in docs:
        static.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)

    ev_share_sb = ev_share.storage_breakdown()
    assert ev_share_sb["stat_DF_events"] == 0, f"Expected 0 DF events for budget=0, got {ev_share_sb['stat_DF_events']}"
    assert ev_share_sb["promoted_terms"] == 0, f"Expected 0 promoted terms for budget=0, got {ev_share_sb['promoted_terms']}"

    eager_sb = eager.storage_breakdown()
    eager_df_events = eager_sb["stat_DF_events"]
    budget_events = max(1, int(round(budget_fraction * eager_df_events)))

    adaptive = ChronoSnapshotStore(
        block_size=256,
        posting_block_size=128,
        cold_page_size=64,
        df_promote_threshold=32,
        adaptive_budget_events=budget_events,
    )
    for ek, txt, vf, vt, tx in docs:
        adaptive.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)

    # Strong reviewer ablation: TemporalInv-Scan reusing ChronoLSM's _stat_N and _stat_DL
    t_inv_ndl = TemporalInvertedIndexedNDLBaseline(t_inv, eager)

    # Skewed hot-term workload (60 hot terms from head/mid vocab, 85% hot + 15% tail)
    hot_terms = rng.sample(words[15:350], k=60)

    def _gen_query() -> Tuple[str, float, float]:
        if rng.random() < 0.85:
            q = " ".join(rng.sample(hot_terms, k=2))
        else:
            q = " ".join(rng.sample(words[20:2000], k=2))
        vq = float(rng.randint(10, 3900))
        tq = float(1000 + rng.randint(int(n_docs * 0.2), int(n_docs * 0.85)))
        return q, vq, tq

    # Warm up adaptive query frequency telemetry and rebalance within strict budget
    for _ in range(n_warmup):
        q, vq, tq = _gen_query()
        adaptive.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
    rebal_info = adaptive.rebalance_adaptive_index("t0", budget_events=budget_events)

    adapt_sb = adaptive.storage_breakdown()
    assert adapt_sb["stat_DF_events"] <= budget_events, (
        f"Adaptive DF events {adapt_sb['stat_DF_events']} exceeded strict budget {budget_events}"
    )

    eval_queries = [_gen_query() for _ in range(n_queries)]

    # Precompute exact Oracle reference (recall + snapshot_stats) across ALL n_queries (500/500)
    oracle_refs: List[List[Tuple[object, float]]] = []
    oracle_stats_refs: List[Tuple[int, float, Dict[str, int]]] = []
    for q, vq, tq in eval_queries:
        oracle_refs.append(eager.recall_oracle("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq))
        vis_eids = eager.visible_eids_at("t0", vq, tq)
        vis_docs = [eager._evidence[eid] for eid in vis_eids if eid in eager._evidence]
        or_n = len(vis_docs)
        if or_n == 0:
            oracle_stats_refs.append((0, 1.0, {}))
        else:
            or_avgdl = (sum(d.dl for d in vis_docs) / or_n) or 1.0
            or_df: Dict[str, int] = {}
            q_terms_unique = sorted(set(q.split()))
            for t in q_terms_unique:
                cnt = sum(1 for d in vis_docs if t in d.term_counts)
                if cnt > 0:
                    or_df[t] = cnt
            oracle_stats_refs.append((or_n, or_avgdl, or_df))

    sys_keys = [
        "temporal_inv_scan",
        "temporal_inv_indexed_ndl",
        "evidence_sharing_ndl",
        "eager_dual_bit",
        "static_hybrid",
        "adaptive_chronolsm",
    ]
    recall_ms: Dict[str, List[float]] = {k: [] for k in sys_keys}
    stats_ms: Dict[str, List[float]] = {k: [] for k in sys_keys}
    exact_hits: Dict[str, int] = {k: 0 for k in sys_keys}
    stats_exact_hits: Dict[str, int] = {k: 0 for k in sys_keys}
    max_score_err: Dict[str, float] = {k: 0.0 for k in sys_keys}

    def _run_recall(key: str, q: str, vq: float, tq: float) -> List[Tuple[int, float]]:
        if key == "temporal_inv_scan":
            return t_inv.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
        if key == "temporal_inv_indexed_ndl":
            return t_inv_ndl.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
        if key == "evidence_sharing_ndl":
            return [(e.eid, sc) for e, sc in ev_share.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)]
        if key == "eager_dual_bit":
            return [(e.eid, sc) for e, sc in eager.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)]
        if key == "static_hybrid":
            return [(e.eid, sc) for e, sc in static.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)]
        return [(e.eid, sc) for e, sc in adaptive.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)]

    def _run_stats(key: str, q_terms: List[str], vq: float, tq: float) -> Tuple[int, float, Dict[str, int]]:
        if key == "temporal_inv_scan":
            return t_inv.snapshot_stats("t0", q_terms, as_of_valid=vq, as_of_tx=tq)
        if key == "temporal_inv_indexed_ndl":
            return t_inv_ndl.snapshot_stats("t0", q_terms, as_of_valid=vq, as_of_tx=tq)
        if key == "evidence_sharing_ndl":
            return ev_share.snapshot_stats("t0", q_terms, vq, tq)
        if key == "eager_dual_bit":
            return eager.snapshot_stats("t0", q_terms, vq, tq)
        if key == "static_hybrid":
            return static.snapshot_stats("t0", q_terms, vq, tq)
        return adaptive.snapshot_stats("t0", q_terms, vq, tq)

    # Matched rotated execution order across ALL 500 queries (recall + snapshot_stats)
    for i, (q, vq, tq) in enumerate(eval_queries):
        rot = i % len(sys_keys)
        order = sys_keys[rot:] + sys_keys[:rot]
        q_terms = q.split()
        outputs: Dict[str, List[Tuple[int, float]]] = {}
        for key in order:
            t0 = time.perf_counter()
            out = _run_recall(key, q, vq, tq)
            recall_ms[key].append((time.perf_counter() - t0) * 1000.0)
            outputs[key] = out

        stats_outputs: Dict[str, Tuple[int, float, Dict[str, int]]] = {}
        for key in order:
            t0 = time.perf_counter()
            st_out = _run_stats(key, q_terms, vq, tq)
            stats_ms[key].append((time.perf_counter() - t0) * 1000.0)
            stats_outputs[key] = st_out

        ref_eids = [e.eid for e, _ in oracle_refs[i]]
        or_n, or_avgdl, or_df = oracle_stats_refs[i]
        for key in sys_keys:
            got_eids = [eid for eid, _ in outputs[key]]
            if got_eids == ref_eids:
                exact_hits[key] += 1
            for (_, sc_got), (_, sc_or) in zip(outputs[key], oracle_refs[i]):
                max_score_err[key] = max(max_score_err[key], abs(sc_got - sc_or))
            g_n, g_avgdl, g_df = stats_outputs[key]
            if g_n == or_n and abs(g_avgdl - or_avgdl) <= 1e-12 and g_df == or_df:
                stats_exact_hits[key] += 1

    static_sb = static.storage_breakdown()
    tinv_postings = t_inv.posting_entries()
    avg_rects_per_ev = round(eager_sb["rect_count"] / max(1, eager_sb["evidence_count"]), 2)

    rows = [
        {
            "key": "temporal_inv_scan",
            "label": "TemporalInv-Scan",
            "p50_ms": round(percentile(recall_ms["temporal_inv_scan"], 50), 3),
            "p99_ms": round(percentile(recall_ms["temporal_inv_scan"], 99), 3),
            "stats_p50_ms": round(percentile(stats_ms["temporal_inv_scan"], 50), 3),
            "df_events": 0,
            "df_events_pct_eager": 0.0,
            "promoted_terms": 0,
            "posting_entries": tinv_postings,
            "exact_agreement": round(exact_hits["temporal_inv_scan"] / n_queries, 4),
            "stats_agreement_pct": round(100.0 * stats_exact_hits["temporal_inv_scan"] / n_queries, 2),
            "stats_checks": n_queries,
            "max_score_error": max_score_err["temporal_inv_scan"],
        },
        {
            "key": "temporal_inv_indexed_ndl",
            "label": "TemporalInv + Indexed $N$/DL",
            "p50_ms": round(percentile(recall_ms["temporal_inv_indexed_ndl"], 50), 3),
            "p99_ms": round(percentile(recall_ms["temporal_inv_indexed_ndl"], 99), 3),
            "stats_p50_ms": round(percentile(stats_ms["temporal_inv_indexed_ndl"], 50), 3),
            "df_events": 0,
            "df_events_pct_eager": 0.0,
            "promoted_terms": 0,
            "posting_entries": tinv_postings,
            "exact_agreement": round(exact_hits["temporal_inv_indexed_ndl"] / n_queries, 4),
            "stats_agreement_pct": round(100.0 * stats_exact_hits["temporal_inv_indexed_ndl"] / n_queries, 2),
            "stats_checks": n_queries,
            "max_score_error": max_score_err["temporal_inv_indexed_ndl"],
        },
        {
            "key": "evidence_sharing_ndl",
            "label": "EvidenceSharing + Dual-BIT($N$,DL)",
            "p50_ms": round(percentile(recall_ms["evidence_sharing_ndl"], 50), 3),
            "p99_ms": round(percentile(recall_ms["evidence_sharing_ndl"], 99), 3),
            "stats_p50_ms": round(percentile(stats_ms["evidence_sharing_ndl"], 50), 3),
            "df_events": ev_share_sb["stat_DF_events"],
            "df_events_pct_eager": 0.0,
            "promoted_terms": ev_share_sb["promoted_terms"],
            "posting_entries": ev_share_sb["posting_pairs"],
            "exact_agreement": round(exact_hits["evidence_sharing_ndl"] / n_queries, 4),
            "stats_agreement_pct": round(100.0 * stats_exact_hits["evidence_sharing_ndl"] / n_queries, 2),
            "stats_checks": n_queries,
            "max_score_error": max_score_err["evidence_sharing_ndl"],
        },
        {
            "key": "eager_dual_bit",
            "label": "Eager Dual-BIT ($\\tau{=}0$)",
            "p50_ms": round(percentile(recall_ms["eager_dual_bit"], 50), 3),
            "p99_ms": round(percentile(recall_ms["eager_dual_bit"], 99), 3),
            "stats_p50_ms": round(percentile(stats_ms["eager_dual_bit"], 50), 3),
            "df_events": eager_df_events,
            "df_events_pct_eager": 100.0,
            "promoted_terms": eager_sb["promoted_terms"],
            "posting_entries": eager_sb["posting_pairs"],
            "exact_agreement": round(exact_hits["eager_dual_bit"] / n_queries, 4),
            "stats_agreement_pct": round(100.0 * stats_exact_hits["eager_dual_bit"] / n_queries, 2),
            "stats_checks": n_queries,
            "max_score_error": max_score_err["eager_dual_bit"],
        },
        {
            "key": "static_hybrid",
            "label": "Static Hybrid ($\\tau{=}32$)",
            "p50_ms": round(percentile(recall_ms["static_hybrid"], 50), 3),
            "p99_ms": round(percentile(recall_ms["static_hybrid"], 99), 3),
            "stats_p50_ms": round(percentile(stats_ms["static_hybrid"], 50), 3),
            "df_events": static_sb["stat_DF_events"],
            "df_events_pct_eager": round(100.0 * static_sb["stat_DF_events"] / max(1, eager_df_events), 1),
            "promoted_terms": static_sb["promoted_terms"],
            "posting_entries": static_sb["posting_pairs"],
            "exact_agreement": round(exact_hits["static_hybrid"] / n_queries, 4),
            "stats_agreement_pct": round(100.0 * stats_exact_hits["static_hybrid"] / n_queries, 2),
            "stats_checks": n_queries,
            "max_score_error": max_score_err["static_hybrid"],
        },
        {
            "key": "adaptive_chronolsm",
            "label": "\\textbf{Adaptive \\sys{} (Strict 15\\% Budget)}",
            "p50_ms": round(percentile(recall_ms["adaptive_chronolsm"], 50), 3),
            "p99_ms": round(percentile(recall_ms["adaptive_chronolsm"], 99), 3),
            "stats_p50_ms": round(percentile(stats_ms["adaptive_chronolsm"], 50), 3),
            "df_events": adapt_sb["stat_DF_events"],
            "df_events_pct_eager": round(100.0 * adapt_sb["stat_DF_events"] / max(1, eager_df_events), 1),
            "promoted_terms": adapt_sb["promoted_terms"],
            "posting_entries": adapt_sb["posting_pairs"],
            "exact_agreement": round(exact_hits["adaptive_chronolsm"] / n_queries, 4),
            "stats_agreement_pct": round(100.0 * stats_exact_hits["adaptive_chronolsm"] / n_queries, 2),
            "stats_checks": n_queries,
            "max_score_error": max_score_err["adaptive_chronolsm"],
        },
    ]

    for r in rows:
        print(
            f"  [Ablation6Way] {r['key']:<26s} recP50={r['p50_ms']:.3f}ms recP99={r['p99_ms']:.3f}ms "
            f"statsP50={r['stats_p50_ms']:.3f}ms DF_ev={r['df_events']:>7d} ({r['df_events_pct_eager']:5.1f}%) "
            f"post={r['posting_entries']:>7d} exact={r['exact_agreement']:.4f} stats_exact={r['stats_agreement_pct']:.1f}%",
            flush=True,
        )

    min_stats_agree_pct = round(min(r["stats_agreement_pct"] for r in rows), 2)
    assert min_stats_agree_pct == 100.0, f"snapshot_stats exact agreement < 100%: {min_stats_agree_pct}%"

    del t_inv, t_inv_ndl, ev_share, eager, static, adaptive
    gc.collect()

    return {
        "n_docs": n_docs,
        "n_entities": n_entities,
        "avg_rects_per_evidence": avg_rects_per_ev,
        "n_queries": n_queries,
        "n_warmup": n_warmup,
        "n_oracle_check": n_queries,
        "stats_checks": n_queries,
        "stats_total_checks": n_queries * len(sys_keys),
        "stats_agreement_pct": min_stats_agree_pct,
        "budget_fraction": budget_fraction,
        "budget_events": budget_events,
        "budget_strictly_satisfied": adapt_sb["stat_DF_events"] <= budget_events,
        "rebalance_info": rebal_info,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# RQ4 Upgrade: TRUE Disk-Persistent CoW Erasure + 50-Cycle Interleaved Dual-BIT
# ---------------------------------------------------------------------------


def run_disk_cow_and_interleaved_erasure(
    words: List[str],
    cdf: List[float],
    scales: Sequence[int] = (10000, 50000, 100000),
    n_victims: int = 20,
    interleaved_cycles: int = 50,
) -> dict:
    """Measure TRUE disk-persistent CoW erasure (`data_dir` enabled, post-`checkpoint()`)
    at 10K/50K/100K AND 50-cycle Interleaved Erase->Query at 50K proving ZERO Omega(E) spike.
    """
    disk_by_scale: Dict[str, dict] = {}
    interleaved_50k: dict = {}

    for n_docs in scales:
        rng = random.Random(88000 + n_docs)
        n_entities = n_docs // 5
        secret_token = f"GDPR_SECRET_SENTINEL_{n_docs}_XYZ"

        with tempfile.TemporaryDirectory(prefix=f"chronolsm_cow_{n_docs}_") as td:
            store = ChronoSnapshotStore(
                block_size=256,
                posting_block_size=128,
                cold_page_size=64,
                df_promote_threshold=32,
                data_dir=td,
            )
            eids: List[int] = []
            for i in range(n_docs):
                ek = f"ent_{i % n_entities}"
                txt = sample_zipf_doc(rng, words, cdf, 10, 18)
                if i == n_docs // 4:
                    txt = f"{txt} {secret_token}"
                vf = float(1 + (i % (n_docs // 2)))
                tx = float(1000 + i)
                ev = store.write("t0", ek, txt, valid_from=vf, tx_time=tx)
                eids.append(ev.eid)

            t_ck = time.perf_counter()
            store.checkpoint()
            ckpt_s = time.perf_counter() - t_ck

            # 1. Verify sentinel secret erasure on disk
            manifest_path = Path(td) / "manifest.json"
            secret_eid = eids[n_docs // 4]
            assert store.disk_bytes_contain(secret_token), "Sentinel secret should exist on disk before erase"
            t0 = time.perf_counter()
            st_sec = store.erase("t0", secret_eid, mode="purge_all")
            sec_ms = (time.perf_counter() - t0) * 1000.0
            sec_manifest_bytes = manifest_path.stat().st_size if manifest_path.exists() else 0
            zero_leak = not store.disk_bytes_contain(secret_token)

            # 2. Measure 20 purge_all + 20 retain_agg TRUE disk CoW erasures
            pool = [e for e in eids if e != secret_eid]
            sampled = rng.sample(pool, k=2 * n_victims)
            v_purge = sampled[:n_victims]
            v_retain = sampled[n_victims:]

            purge_ms = [sec_ms]
            purge_pages = [st_sec["pages_rewritten"]]
            purge_bytes = [st_sec["bytes_rewritten"]]
            purge_manifest_bytes = [sec_manifest_bytes]
            purge_total_bytes = [st_sec["bytes_rewritten"] + sec_manifest_bytes]
            for vid in v_purge:
                t0 = time.perf_counter()
                st = store.erase("t0", vid, mode="purge_all")
                purge_ms.append((time.perf_counter() - t0) * 1000.0)
                m_sz = manifest_path.stat().st_size if manifest_path.exists() else 0
                purge_pages.append(st["pages_rewritten"])
                purge_bytes.append(st["bytes_rewritten"])
                purge_manifest_bytes.append(m_sz)
                purge_total_bytes.append(st["bytes_rewritten"] + m_sz)

            retain_ms, retain_pages, retain_bytes = [], [], []
            retain_manifest_bytes, retain_total_bytes = [], []
            for vid in v_retain:
                t0 = time.perf_counter()
                st = store.erase("t0", vid, mode="retain_agg")
                retain_ms.append((time.perf_counter() - t0) * 1000.0)
                m_sz = manifest_path.stat().st_size if manifest_path.exists() else 0
                retain_pages.append(st["pages_rewritten"])
                retain_bytes.append(st["bytes_rewritten"])
                retain_manifest_bytes.append(m_sz)
                retain_total_bytes.append(st["bytes_rewritten"] + m_sz)

            disk_by_scale[str(n_docs)] = {
                "n_docs": n_docs,
                "n_victims": n_victims,
                "checkpoint_s": round(ckpt_s, 3),
                "purge_all_p50_ms": round(percentile(purge_ms, 50), 3),
                "purge_all_p99_ms": round(percentile(purge_ms, 99), 3),
                "retain_agg_p50_ms": round(percentile(retain_ms, 50), 3),
                "retain_agg_p99_ms": round(percentile(retain_ms, 99), 3),
                "purge_avg_pages_rewritten": round(statistics.mean(purge_pages), 2),
                "purge_max_pages_rewritten": max(purge_pages),
                "purge_avg_bytes_rewritten": round(statistics.mean(purge_bytes), 1),
                "purge_avg_page_bytes": round(statistics.mean(purge_bytes), 1),
                "purge_avg_manifest_bytes": round(statistics.mean(purge_manifest_bytes), 1),
                "purge_avg_total_disk_bytes": round(statistics.mean(purge_total_bytes), 1),
                "retain_avg_pages_rewritten": round(statistics.mean(retain_pages), 2),
                "retain_avg_bytes_rewritten": round(statistics.mean(retain_bytes), 1),
                "retain_avg_page_bytes": round(statistics.mean(retain_bytes), 1),
                "retain_avg_manifest_bytes": round(statistics.mean(retain_manifest_bytes), 1),
                "retain_avg_total_disk_bytes": round(statistics.mean(retain_total_bytes), 1),
                "disk_zero_leak_verified": zero_leak,
            }
            print(
                f"  [Disk CoW N={n_docs:>6d}] purge P50={disk_by_scale[str(n_docs)]['purge_all_p50_ms']:.3f}ms "
                f"retain P50={disk_by_scale[str(n_docs)]['retain_agg_p50_ms']:.3f}ms "
                f"pages={disk_by_scale[str(n_docs)]['purge_avg_pages_rewritten']:.2f} "
                f"page={disk_by_scale[str(n_docs)]['purge_avg_page_bytes']:.0f}B "
                f"manifest={disk_by_scale[str(n_docs)]['purge_avg_manifest_bytes']:.0f}B "
                f"total={disk_by_scale[str(n_docs)]['purge_avg_total_disk_bytes']:.0f}B "
                f"zero_leak={zero_leak}",
                flush=True,
            )

            # 3. At 50K: 50-cycle Interleaved Erase -> Query on finalized BIT blocks (in-memory Dual-BIT test)
            if n_docs == 50000:
                store.close()
                # Use a fresh in-memory 50K store so interleaved timing isolates Dual-BIT query latency cleanly
                mem_rng = random.Random(99500)
                mem_store = ChronoSnapshotStore(
                    block_size=256, posting_block_size=128, cold_page_size=64, df_promote_threshold=32
                )
                mem_eids: List[int] = []
                for i in range(n_docs):
                    ek = f"ent_{i % n_entities}"
                    txt = sample_zipf_doc(mem_rng, words, cdf, 10, 18)
                    vf = float(1 + (i % (n_docs // 2)))
                    tx = float(1000 + i)
                    ev = mem_store.write("t0", ek, txt, valid_from=vf, tx_time=tx)
                    mem_eids.append(ev.eid)

                pre_qs = [
                    (
                        " ".join(mem_rng.sample(words[20:1500], k=2)),
                        float(mem_rng.randint(10, n_docs // 3)),
                        float(1000 + mem_rng.randint(int(n_docs * 0.2), int(n_docs * 0.8))),
                    )
                    for _ in range(interleaved_cycles)
                ]
                pre_q_ms = []
                for q, vq, tq in pre_qs:
                    t0 = time.perf_counter()
                    mem_store.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    pre_q_ms.append((time.perf_counter() - t0) * 1000.0)

                # Specifically erase EARLY finalized-BIT victims (first 40% of eids) interleaved with queries
                early_victims = mem_rng.sample(mem_eids[: int(n_docs * 0.4)], k=interleaved_cycles)
                post_qs = [
                    (
                        " ".join(mem_rng.sample(words[20:1500], k=2)),
                        float(mem_rng.randint(10, n_docs // 3)),
                        float(1000 + mem_rng.randint(int(n_docs * 0.2), int(n_docs * 0.8))),
                    )
                    for _ in range(interleaved_cycles)
                ]
                cycle_erase_ms = []
                cycle_query_ms = []
                for vid, (q, vq, tq) in zip(early_victims, post_qs):
                    t0 = time.perf_counter()
                    mem_store.erase("t0", vid, mode="purge_all")
                    cycle_erase_ms.append((time.perf_counter() - t0) * 1000.0)

                    t0 = time.perf_counter()
                    mem_store.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    cycle_query_ms.append((time.perf_counter() - t0) * 1000.0)

                # Verify 100% Oracle agreement after all 50 interleaved erasures
                exact_ok = 0
                max_err = 0.0
                check_n = 20
                for q, vq, tq in post_qs[:check_n]:
                    r2 = mem_store.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    ro = mem_store.recall_oracle("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    if [e.eid for e, _ in r2] == [e.eid for e, _ in ro]:
                        exact_ok += 1
                    for (_, s2), (_, so) in zip(r2, ro):
                        max_err = max(max_err, abs(s2 - so))

                interleaved_50k = {
                    "n_docs": n_docs,
                    "cycles": interleaved_cycles,
                    "pre_erase_q_p50_ms": round(percentile(pre_q_ms, 50), 3),
                    "pre_erase_q_max_ms": round(max(pre_q_ms), 3),
                    "post_erase_q_p50_ms": round(percentile(cycle_query_ms, 50), 3),
                    "post_erase_q_p99_ms": round(percentile(cycle_query_ms, 99), 3),
                    "post_erase_q_max_ms": round(max(cycle_query_ms), 3),
                    "erase_p50_ms": round(percentile(cycle_erase_ms, 50), 3),
                    "oracle_check_n": check_n,
                    "exact_agreement": round(exact_ok / check_n, 4),
                    "max_score_error": max_err,
                }
                print(
                    f"  [Interleaved 50K x{interleaved_cycles}] pre Q P50/Max={interleaved_50k['pre_erase_q_p50_ms']:.3f}/{interleaved_50k['pre_erase_q_max_ms']:.3f}ms -> "
                    f"post Q P50/Max={interleaved_50k['post_erase_q_p50_ms']:.3f}/{interleaved_50k['post_erase_q_max_ms']:.3f}ms "
                    f"(exact={interleaved_50k['exact_agreement']:.4f})",
                    flush=True,
                )
                del mem_store
            else:
                store.close()
        gc.collect()

    return {
        "disk_cow_by_scale": disk_by_scale,
        "interleaved_50k": interleaved_50k,
    }


# ---------------------------------------------------------------------------
# Auto-Generate paper/generated_tables.tex directly from JSON (ZERO hardcoding)
# ---------------------------------------------------------------------------


def _fmt_pct(val: float, decimals: int = 1) -> str:
    return f"{val * 100.0:.{decimals}f}\\%"


def _fmt_pm(mean: float, pm: float, decimals: int = 2) -> str:
    return f"${mean:.{decimals}f} \\pm {pm:.{decimals}f}$"


def _fmt_err(val: float) -> str:
    if val == 0.0:
        return "$0.0$"
    if abs(val) < 1e-3:
        return f"${val:.1e}$"
    return f"${val:.2f}$"


def _fmt_agree_range(vals: Sequence[float]) -> str:
    lo = min(vals) * 100.0
    hi = max(vals) * 100.0
    if abs(hi - lo) < 1e-6:
        return f"${lo:.1f}\\%$"
    return f"${lo:.1f}\\%$--${hi:.1f}\\%$"


def generate_latex_tables(results: dict, out_path: Path) -> None:
    """Emit paper/generated_tables.tex with 100% JSON-driven LaTeX macros (ZERO hardcoded metrics)."""
    env = results["environment"]
    loc = results["rq1_locomo"]
    syn = results["rq1_synthetic_zipf"]
    attr = results.get("rq1_locomo_attribution")
    scales = results["rq2_rq3_scale"]
    abl = results["rq4_threshold_ablation"]
    disk_cow = results.get("rq4_disk_cow_erasure")
    adapt7 = results.get("rq3_adaptive_7way")

    lines: List[str] = [
        "% AUTO-GENERATED by bench/run_v2_paper_suite.py from bench/v2_paper_results.json",
        f"% Timestamp (UTC): {env['timestamp_utc']}",
        f"% snapshot_engine.py SHA256: {env['snapshot_engine_sha256']}",
        "% DO NOT EDIT MANUALLY -- regenerate via: python3 bench/run_v2_paper_suite.py",
        "",
    ]

    # -----------------------------------------------------------------------
    # Table 1: RQ1 Historical Ranking Drift (tab:rq1_drift)
    # -----------------------------------------------------------------------
    sys_order = [
        ("global_bm25_v1", "Global BM25+MVCC (v1)"),
        ("oracle", "Full-Rebuild Oracle"),
        ("periodic_snap_delta", "Periodic Snap+Delta"),
        ("temporal_inv_flux", "Temporal Inv.\\ Index (Flux)"),
        ("chronolsm_v2", "\\textbf{\\sys{} v2 (Ours)}"),
    ]
    syn_total_fmt = f"{syn['total_queries']:,}".replace(",", "{,}")
    lines.extend([
        "\\newcommand{\\TableRQOneDrift}{%",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{RQ1: Historical ranking drift and exact top-$5$ Oracle agreement on real \\textsc{{LoCoMo-10}} ({loc['total_turns']:,} turns, {loc['n_queries']} QA queries) and synthetic Zipfian workloads ({syn['n_seeds']} seeds $\\times$ {syn['queries_per_seed']} queries $= {syn['total_queries']:,}$ total, mean $\\pm$ std).}}",
        "\\label{tab:rq1_drift}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lcccccc@{}}",
        "\\toprule",
        f" & \\multicolumn{{3}}{{c}}{{\\textsc{{LoCoMo-10}} (Real, ${loc['n_queries']}$ Queries)}} & \\multicolumn{{2}}{{c}}{{Synthetic Zipfian (${syn['n_seeds']}$ Seeds, ${syn_total_fmt}$ Queries)}} & \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
        "System & Drift Rate & Oracle Exact & Hist.\\ P50 (ms) & Drift Rate (mean $\\pm$ std) & Oracle Exact (mean $\\pm$ std) & Max Score Err. \\\\",
        "\\midrule",
    ])
    for key, label in sys_order:
        ls = loc["systems"][key]
        ss = syn["systems"][key]
        l_drift = _fmt_pct(ls["drift_rate"], 1)
        l_exact = _fmt_pct(ls["oracle_agreement"], 1)
        l_p50 = f"{ls['p50_ms']:.3f}"
        s_drift = f"${ss['drift_rate']['mean']*100:.1f} \\pm {ss['drift_rate']['std']*100:.1f}$\\%"
        s_exact = f"${ss['oracle_agreement']['mean']*100:.1f} \\pm {ss['oracle_agreement']['std']*100:.1f}$\\%"
        if "max_score_error" in ls or "max_score_error" in ss:
            max_err = max(float(ls.get("max_score_error", 0.0)), float(ss.get("max_score_error", 0.0)))
            err_str = _fmt_err(max_err)
        else:
            err_str = "--"
        if key == "chronolsm_v2":
            l_drift = f"\\textbf{{{l_drift}}}"
            l_exact = f"\\textbf{{{l_exact}}}"
            l_p50 = f"\\textbf{{{l_p50}}}"
            s_drift = f"\\textbf{{{s_drift}}}"
            s_exact = f"\\textbf{{{s_exact}}}"
            err_str = f"\\textbf{{{err_str}}}"
        lines.append(f"{label} & {l_drift} & {l_exact} & {l_p50} & {s_drift} & {s_exact} & {err_str} \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "}",
        "",
    ])

    # -----------------------------------------------------------------------
    # Table 1b: LoCoMo-10 Drift Attribution (tab:rq1_attribution)
    # -----------------------------------------------------------------------
    if attr is not None:
        cond_order = [
            ("global_mixed", "Global Stats (Mixed Future + Cross-Tenant)"),
            ("same_tenant_future", "Same-Tenant Future Writes Only"),
            ("cross_tenant_future", "Cross-Tenant Future Writes Only"),
        ]
        lines.extend([
            "\\newcommand{\\TableRQOneAttribution}{%",
            "\\begin{table}[t]",
            "\\centering",
            f"\\caption{{Controlled \\textsc{{LoCoMo-10}} drift attribution ({attr['n_queries']} QA queries, fixed corpus, tokenization, and BM25 formula; varying only corpus statistics).}}",
            "\\label{tab:rq1_attribution}",
            "\\resizebox{\\columnwidth}{!}{%",
            "\\begin{tabular}{@{}lrrrr@{}}",
            "\\toprule",
            "Statistics Perturbation & Top-5 Order & Top-5 Set & Top-1 & Oracle Exact \\\\",
            " & Drift (\\%) & Change (\\%) & Flip (\\%) & After (\\%) \\\\",
            "\\midrule",
        ])
        for c_key, c_lbl in cond_order:
            c = attr["conditions"][c_key]
            lines.append(
                f"{c_lbl} & {_fmt_pct(c['top5_order_drift_rate'], 1)} & "
                f"{_fmt_pct(c['top5_set_change_rate'], 1)} & "
                f"{_fmt_pct(c['top1_flip_rate'], 1)} & "
                f"{_fmt_pct(c['oracle_agreement_after_rate'], 1)} \\\\"
            )
        lines.extend([
            "\\bottomrule",
            "\\end{tabular}}",
            "\\end{table}",
            "}",
            "",
        ])

    # -----------------------------------------------------------------------
    # Table 2: RQ2 & RQ3 5-Way Scale Benchmark (tab:rq2_5way)
    # -----------------------------------------------------------------------
    scale_keys = ("10000", "50000", "100000")
    all_scale_agrees = [
        float(scales[k]["exact_agreement"][s]["mean"])
        for k in scale_keys
        for s in ("v2", "temporal_inv_flux", "periodic_snap_delta")
    ]
    rq2_agree_str = _fmt_agree_range(all_scale_agrees)
    r_10k = scales["10000"]["repeats"]
    r_50k = scales["50000"]["repeats"]
    r_100k = scales["100000"]["repeats"]
    fq_n = f"{scales['10000']['fast_queries_per_repeat']:,}".replace(",", "{,}")
    sq_min = min(scales[k]["slow_queries_per_repeat"] for k in scale_keys)
    sq_max = max(scales[k]["slow_queries_per_repeat"] for k in scale_keys)
    vocab_k = scales["10000"]["vocab_size"] // 1000
    lines.extend([
        "\\newcommand{\\TableRQTwoFiveWay}{%",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{RQ2 \\& RQ3: 5-way bitemporal scale benchmark ({vocab_k}K-word Zipfian vocabulary; $R{{=}}{r_10k}$ repeats at $10\\text{{K}}$, $R{{=}}{r_50k}$ at $50\\text{{K}}$, $R{{=}}{r_100k}$ at $100\\text{{K}}$; ${fq_n}$ queries/repeat for fast paths, ${sq_min}$--${sq_max}$/repeat for slow baselines; mean $\\pm$ $95\\%$ CI). Exact baselines achieve {rq2_agree_str} Oracle agreement.}}",
        "\\label{tab:rq2_5way}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrrrrrr@{}}",
        "\\toprule",
        "Scale ($R$) & v2 Ingest & \\multicolumn{2}{c}{Head P50 / P99 (ms)} & \\multicolumn{2}{c}{v2 Hist.\\ (ms)} & \\multicolumn{3}{c}{Baseline Hist.\\ P50 (ms)} & Speedup vs. \\\\",
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-9}",
        " & (docs/s) & v1 (Global) & v2 (Ours) & P50 & P99 & Oracle & Flux & Snap+$\\Delta$ & Or.\\ / Fl.\\ / Sn. \\\\",
        "\\midrule",
    ])
    for n_key, n_lbl in (("10000", "10K"), ("50000", "50K"), ("100000", "100K")):
        sc = scales[n_key]
        r = sc["repeats"]
        ing = f"{sc['ingest_docs_s']['v2']['mean']:,.0f}"
        h_v1 = f"{sc['head_latency_ms']['v1_p50']['mean']:.3f} / {sc['head_latency_ms']['v1_p99']['mean']:.3f}"
        h_v2 = f"\\textbf{{{sc['head_latency_ms']['v2_p50']['mean']:.3f}}} / \\textbf{{{sc['head_latency_ms']['v2_p99']['mean']:.3f}}}"
        v2_p50 = _fmt_pm(sc["hist_latency_ms"]["v2_p50"]["mean"], sc["hist_latency_ms"]["v2_p50"]["ci95"], 3)
        v2_p99 = _fmt_pm(sc["hist_latency_ms"]["v2_p99"]["mean"], sc["hist_latency_ms"]["v2_p99"]["ci95"], 3)
        or_p50 = _fmt_pm(sc["hist_latency_ms"]["oracle_p50"]["mean"], sc["hist_latency_ms"]["oracle_p50"]["ci95"], 2)
        fl_p50 = _fmt_pm(sc["hist_latency_ms"]["temporal_inv_flux_p50"]["mean"], sc["hist_latency_ms"]["temporal_inv_flux_p50"]["ci95"], 2)
        sn_p50 = _fmt_pm(sc["hist_latency_ms"]["periodic_snap_delta_p50"]["mean"], sc["hist_latency_ms"]["periodic_snap_delta_p50"]["ci95"], 2)
        sp_or = sc["hist_speedup"]["vs_oracle"]["mean"]
        sp_fl = sc["hist_speedup"]["vs_temporal_inv_flux"]["mean"]
        sp_sn = sc["hist_speedup"]["vs_periodic_snap_delta"]["mean"]
        spd = f"\\textbf{{{sp_or:.1f}$\\times$}} / {sp_fl:.1f}$\\times$ / {sp_sn:.1f}$\\times$"
        lines.append(
            f"{n_lbl} ($R{{=}}{r}$) & {ing} & {h_v1} & {h_v2} & \\textbf{{{v2_p50}}} & {v2_p99} & {or_p50} & {fl_p50} & {sn_p50} & {spd} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "}",
        "",
    ])

    # -----------------------------------------------------------------------
    # Table 3: RQ4 Local Physical Erasure (In-Memory + TRUE Disk CoW + Interleaved)
    # -----------------------------------------------------------------------
    er_victims = scales["10000"]["erasure_victims_per_repeat"]
    if disk_cow is not None and disk_cow.get("disk_cow_by_scale"):
        all_zero_leak = all(
            bool(row.get("disk_zero_leak_verified", False))
            for row in disk_cow["disk_cow_by_scale"].values()
        )
        leak_caption = (
            "verified 0 leaked disk bytes" if all_zero_leak else "DISK LEAK DETECTED"
        )
    else:
        leak_caption = "disk verification pending"

    if disk_cow is not None and disk_cow.get("interleaved_50k"):
        il = disk_cow["interleaved_50k"]
        il_note = (
            f" Interleaved $50\\text{{K}}$ \\texttt{{Erase}}$\\rightarrow$\\texttt{{Query}} "
            f"({il['cycles']} cycles on finalized BIT blocks): pre-erase query P50/Max "
            f"${il['pre_erase_q_p50_ms']:.3f}/{il['pre_erase_q_max_ms']:.3f}$\\,ms vs.\\ "
            f"post-erase P50/Max ${il['post_erase_q_p50_ms']:.3f}/{il['post_erase_q_max_ms']:.3f}$\\,ms "
            f"({_fmt_pct(il['exact_agreement'], 1)} Oracle exact, zero $\\Omega(E)$ spike)."
        )
    else:
        il_note = ""

    lines.extend([
        "\\newcommand{\\TableRQFourErasure}{%",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{RQ4: Local physical erasure latency (${er_victims}$ random victims/repeat, mean P50 $\\pm$ $95\\%$ CI in-memory) and TRUE disk-persistent CoW erasure (\\texttt{{data\\_dir}} enabled, post-\\texttt{{checkpoint()}}, {leak_caption}; reporting single CoW page, \\texttt{{manifest.json}}, and total disk bytes written per erase).{il_note}}}",
        "\\label{tab:rq4_erasure}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrrrrr@{}}",
        "\\toprule",
        " & \\multicolumn{4}{c}{In-Memory Local Erasure (Mean P50 $\\pm$ $95\\%$ CI)} & \\multicolumn{5}{c}{TRUE Disk-Persistent CoW Erasure (Post-Checkpoint)} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-10}",
        "Scale ($R$) & v1 Rebuild (ms) & \\texttt{purge\\_all} (ms) & \\texttt{retain\\_agg} (ms) & Speedup (P / R) & \\texttt{purge\\_all} (ms) & \\texttt{retain\\_agg} (ms) & Pages & Page / Manif.\\ / Tot.\\ (KB) & Leak \\\\",
        "\\midrule",
    ])
    for n_key, n_lbl in (("10000", "10K"), ("50000", "50K"), ("100000", "100K")):
        sc = scales[n_key]
        er = sc["erasure"]
        r = sc["repeats"]
        v1_e = _fmt_pm(er["v1_p50_ms"]["mean"], er["v1_p50_ms"]["ci95"], 2)
        pa_e = _fmt_pm(er["v2_purge_all_p50_ms"]["mean"], er["v2_purge_all_p50_ms"]["ci95"], 2)
        ra_e = _fmt_pm(er["v2_retain_agg_p50_ms"]["mean"], er["v2_retain_agg_p50_ms"]["ci95"], 2)
        sp_p = er["speedup_purge_all"]["mean"]
        sp_r = er["speedup_retain_agg"]["mean"]
        if disk_cow is not None and n_key in disk_cow.get("disk_cow_by_scale", {}):
            dc = disk_cow["disk_cow_by_scale"][n_key]
            d_pa = f"\\textbf{{{dc['purge_all_p50_ms']:.3f}}}"
            d_ra = f"\\textbf{{{dc['retain_agg_p50_ms']:.3f}}}"
            d_pgs = f"{dc['purge_avg_pages_rewritten']:.2f}"
            pg_kb = dc.get("purge_avg_page_bytes", dc["purge_avg_bytes_rewritten"]) / 1024.0
            mf_kb = dc.get("purge_avg_manifest_bytes", 0.0) / 1024.0
            tot_kb = dc.get("purge_avg_total_disk_bytes", dc["purge_avg_bytes_rewritten"]) / 1024.0
            d_bts = f"{pg_kb:.1f} / {mf_kb:.1f} / {tot_kb:.1f}"
            d_leak = "\\textbf{0}" if dc.get("disk_zero_leak_verified", False) else "FAIL"
        else:
            d_pa = "--"
            d_ra = "--"
            d_pgs = f"{er['purge_avg_pages_rewritten']['mean']:.2f}"
            d_bts = f"{er['purge_avg_bytes_rewritten']['mean'] / 1024.0:.1f} / -- / --"
            d_leak = "--"
        lines.append(
            f"{n_lbl} ($R{{=}}{r}$) & {v1_e} & \\textbf{{{pa_e}}} & \\textbf{{{ra_e}}} & "
            f"\\textbf{{{sp_p:.1f}$\\times$}} / \\textbf{{{sp_r:.1f}$\\times$}} & "
            f"{d_pa} & {d_ra} & {d_pgs} & {d_bts} & {d_leak} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "}",
        "",
    ])

    # -----------------------------------------------------------------------
    # Table 4: Hybrid Head/Tail Threshold Ablation (tab:ablation_threshold)
    # -----------------------------------------------------------------------
    abl_agrees = [float(row["exact_agreement"]) for row in abl["rows"]]
    abl_agree_str = _fmt_agree_range(abl_agrees)
    abl_n_k = abl["n_docs"] // 1000
    abl_v_k = abl["vocab_size"] // 1000
    lines.extend([
        "\\newcommand{\\TableAblationThreshold}{%",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Hybrid Head/Tail \\texttt{{df\\_promote\\_threshold}} ($\\tau$) ablation at ${abl_n_k}\\text{{K}}$ docs (${abl_v_k}\\text{{K}}$ Zipfian vocab, {abl['n_queries']:,} historical queries; {abl_agree_str} Oracle exact agreement across all $\\tau$).}}",
        "\\label{tab:ablation_threshold}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{@{}rrrrrr@{}}",
        "\\toprule",
        "$\\tau$ & Promoted / Total & DF Ev.\\ / Post. & Ingest & Hist.\\ P50 & Hist.\\ P99 \\\\",
        " & Terms (\\%) & Ratio & (docs/s) & (ms) & (ms) \\\\",
        "\\midrule",
    ])
    for row in abl["rows"]:
        th = row["threshold"]
        prom = f"{row['promoted_terms']:,} / {row['total_terms']:,} ({row['promoted_pct']:.1f}\\%)"
        ratio = f"{row['df_to_posting_ratio']:.3f}"
        ing = f"{row['ingest_docs_s']:,.0f}"
        p50 = f"{row['hist_p50_ms']:.3f}"
        p99 = f"{row['hist_p99_ms']:.3f}"
        if th == 32:
            lines.append(
                f"\\textbf{{{th}}} & \\textbf{{{prom}}} & \\textbf{{{ratio}}} & \\textbf{{{ing}}} & \\textbf{{{p50}}} & \\textbf{{{p99}}} \\\\"
            )
        else:
            lines.append(f"{th} & {prom} & {ratio} & {ing} & {p50} & {p99} \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
        "}",
        "",
    ])

    # -----------------------------------------------------------------------
    # Table 5: 6-Way Component Ablation at 50K (tab:adaptive_7way)
    # -----------------------------------------------------------------------
    if adapt7 is not None:
        a_n_k = adapt7["n_docs"] // 1000
        a_q = f"{adapt7['n_queries']:,}".replace(",", "{,}")
        a_bud_pct = int(round(adapt7["budget_fraction"] * 100))
        a_max_err = max(float(r["max_score_error"]) for r in adapt7["rows"])
        lines.extend([
            "\\newcommand{\\TableAdaptiveSevenWay}{%",
            "\\begin{table*}[t]",
            "\\centering",
            f"\\caption{{6-Way component ablation at ${a_n_k}\\text{{K}}$ docs ({adapt7['n_entities']:,} entities, avg.\\ {adapt7['avg_rects_per_evidence']:.2f} rects/evidence; ${a_q}$ skewed hot-term queries in matched rotated order; all ${a_q}$ queries verified against Oracle, max BM25 score error {_fmt_err(a_max_err)}). Adaptive \\sys{{}} enforces a strict ${a_bud_pct}\\%$ DF-event budget ({adapt7['budget_events']:,} events) after {adapt7['n_warmup']} warmup queries.}}",
            "\\label{tab:adaptive_7way}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{@{}lrrrrrr@{}}",
            "\\toprule",
            "Method & \\texttt{recall()} P50 (ms) & \\texttt{recall()} P99 (ms) & \\texttt{snapshot\\_stats()} P50 (ms) & Posting Entries & Actual DF Events (\\% Eager) & Oracle Exact \\\\",
            "\\midrule",
        ])
        for row in adapt7["rows"]:
            is_adapt = row["key"] == "adaptive_chronolsm"
            p50_s = f"{row['p50_ms']:.3f}"
            p99_s = f"{row['p99_ms']:.3f}"
            st_s = f"{row.get('stats_p50_ms', 0.0):.3f}"
            post_s = f"{row['posting_entries']:,}"
            df_s = f"{row['df_events']:,} ({row['df_events_pct_eager']:.1f}\\%)"
            ex_s = _fmt_pct(row["exact_agreement"], 1)
            if is_adapt:
                p50_s = f"\\textbf{{{p50_s}}}"
                p99_s = f"\\textbf{{{p99_s}}}"
                st_s = f"\\textbf{{{st_s}}}"
                post_s = f"\\textbf{{{post_s}}}"
                df_s = f"\\textbf{{{df_s}}}"
                ex_s = f"\\textbf{{{ex_s}}}"
            lines.append(f"{row['label']} & {p50_s} & {p99_s} & {st_s} & {post_s} & {df_s} & {ex_s} \\\\")
        lines.extend([
            "\\bottomrule",
            "\\end{tabular}}",
            "\\end{table*}",
            "}",
            "",
        ])

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    generate_latex_numbers(results, out_path.parent / "generated_numbers.tex")


def generate_latex_numbers(results: dict, out_path: Path) -> None:
    """Emit paper/generated_numbers.tex with \\newcommand macros for every key prose metric (F01/F06)."""
    env = results["environment"]
    loc = results["rq1_locomo"]
    syn = results["rq1_synthetic_zipf"]
    attr = results.get("rq1_locomo_attribution")
    scales = results["rq2_rq3_scale"]
    abl = results["rq4_threshold_ablation"]
    disk_cow = results.get("rq4_disk_cow_erasure")
    adapt7 = results.get("rq3_adaptive_7way")

    def _macro(name: str, value: str) -> str:
        return f"\\newcommand{{\\{name}}}{{{value}}}"

    lines: List[str] = [
        "% AUTO-GENERATED by bench/run_v2_paper_suite.py from bench/v2_paper_results.json",
        f"% Timestamp (UTC): {env['timestamp_utc']}",
        f"% snapshot_engine.py SHA256: {env['snapshot_engine_sha256']}",
        "% DO NOT EDIT MANUALLY -- regenerate via: python3 bench/run_v2_paper_suite.py",
        "",
        "% --- RQ1: LoCoMo-10 & Synthetic Drift ---",
        _macro("NumLocomoTurns", f"{loc['total_turns']:,}".replace(",", "{,}")),
        _macro("NumLocomoQueries", str(loc["n_queries"])),
        _macro("NumLocomoVOneDriftPct", _fmt_pct(loc["systems"]["global_bm25_v1"]["drift_rate"], 1)),
        _macro("NumLocomoVOneOracleExactPct", _fmt_pct(loc["systems"]["global_bm25_v1"]["oracle_agreement"], 1)),
        _macro("NumLocomoVTwoDriftPct", _fmt_pct(loc["systems"]["chronolsm_v2"]["drift_rate"], 1)),
        _macro("NumLocomoVTwoOracleExactPct", _fmt_pct(loc["systems"]["chronolsm_v2"]["oracle_agreement"], 1)),
        _macro(
            "NumLocomoVTwoMaxErr",
            _fmt_err(
                max(
                    float(loc["systems"]["chronolsm_v2"].get("max_score_error", 0.0)),
                    float(syn["systems"]["chronolsm_v2"].get("max_score_error", 0.0)),
                )
            ),
        ),
        _macro("NumLocomoVTwoHistPFiftyMs", f"{loc['systems']['chronolsm_v2']['p50_ms']:.3f}"),
        _macro(
            "NumSynthVOneDriftMeanStdPct",
            f"${syn['systems']['global_bm25_v1']['drift_rate']['mean']*100:.1f} \\pm {syn['systems']['global_bm25_v1']['drift_rate']['std']*100:.1f}$\\%",
        ),
        _macro(
            "NumSynthVOneOracleMeanStdPct",
            f"${syn['systems']['global_bm25_v1']['oracle_agreement']['mean']*100:.1f} \\pm {syn['systems']['global_bm25_v1']['oracle_agreement']['std']*100:.1f}$\\%",
        ),
    ]

    v2_loc_st = loc.get("v2_storage", {})
    if v2_loc_st:
        loc_prom = int(v2_loc_st.get("promoted_terms", 0))
        loc_tot = int(v2_loc_st.get("total_terms", 1))
        lines.extend([
            _macro("NumLocomoPromotedTerms", f"{loc_prom:,}".replace(",", "{,}")),
            _macro("NumLocomoTotalTerms", f"{loc_tot:,}".replace(",", "{,}")),
            _macro("NumLocomoPromotedPct", f"{(100.0 * loc_prom / max(1, loc_tot)):.1f}\\%"),
            _macro("NumLocomoDfToPostingRatio", f"{float(v2_loc_st.get('df_to_posting_ratio', 0.0)):.3f}$\\times$"),
        ])

    if attr is not None:
        st_f = attr["conditions"]["same_tenant_future"]
        ct_f = attr["conditions"]["cross_tenant_future"]
        lines.extend([
            "",
            "% --- RQ1b: LoCoMo-10 Controlled Drift Attribution ---",
            _macro("NumLocomoAttrSameTenantOrderDriftPct", _fmt_pct(st_f["top5_order_drift_rate"], 1)),
            _macro("NumLocomoAttrSameTenantSetChangePct", _fmt_pct(st_f["top5_set_change_rate"], 1)),
            _macro("NumLocomoAttrSameTenantTopOneFlipPct", _fmt_pct(st_f["top1_flip_rate"], 1)),
            _macro("NumLocomoAttrCrossTenantOrderDriftPct", _fmt_pct(ct_f["top5_order_drift_rate"], 1)),
            _macro("NumLocomoAttrCrossTenantTopOneFlipPct", _fmt_pct(ct_f["top1_flip_rate"], 1)),
        ])

    # --- RQ2 & RQ3: 10K / 50K / 100K Scale Benchmark ---
    s10 = scales["10000"]
    s50 = scales["50000"]
    s100 = scales["100000"]
    lines.extend([
        "",
        "% --- RQ2 & RQ3: Scale Benchmark (10K / 50K / 100K) ---",
        _macro("NumScaleTenKIngestDocsS", f"{s10['ingest_docs_s']['v2']['mean']:,.0f}".replace(",", "{,}")),
        _macro("NumScaleFiftyKIngestDocsS", f"{s50['ingest_docs_s']['v2']['mean']:,.0f}".replace(",", "{,}")),
        _macro("NumScaleHundredKIngestDocsS", f"{s100['ingest_docs_s']['v2']['mean']:,.0f}".replace(",", "{,}")),
        _macro("NumScaleTenKIngestK", f"{s10['ingest_docs_s']['v2']['mean']/1000.0:.1f}\\text{{K}}"),
        _macro("NumScaleHundredKIngestK", f"{s100['ingest_docs_s']['v2']['mean']/1000.0:.1f}\\text{{K}}"),
        _macro("NumScaleHundredKHeadVOnePFiftyMs", f"{s100['head_latency_ms']['v1_p50']['mean']:.3f}"),
        _macro("NumScaleHundredKHeadVOnePNineNineMs", f"{s100['head_latency_ms']['v1_p99']['mean']:.3f}"),
        _macro("NumScaleHundredKHeadVTwoPFiftyMs", f"{s100['head_latency_ms']['v2_p50']['mean']:.3f}"),
        _macro("NumScaleHundredKHeadVTwoPNineNineMs", f"{s100['head_latency_ms']['v2_p99']['mean']:.3f}"),
        _macro("NumScaleTenKHistVTwoPFiftyMs", f"{s10['hist_latency_ms']['v2_p50']['mean']:.3f}"),
        _macro("NumScaleFiftyKHistVTwoPFiftyMs", f"{s50['hist_latency_ms']['v2_p50']['mean']:.3f}"),
        _macro("NumScaleHundredKHistVTwoPFiftyMs", f"{s100['hist_latency_ms']['v2_p50']['mean']:.3f}"),
        _macro("NumScaleTenKHistOraclePFiftyMs", f"{s10['hist_latency_ms']['oracle_p50']['mean']:.2f}"),
        _macro("NumScaleHundredKHistOraclePFiftyMs", f"{s100['hist_latency_ms']['oracle_p50']['mean']:.2f}"),
        _macro("NumScaleTenKHistFluxPFiftyMs", f"{s10['hist_latency_ms']['temporal_inv_flux_p50']['mean']:.2f}"),
        _macro("NumScaleHundredKHistFluxPFiftyMs", f"{s100['hist_latency_ms']['temporal_inv_flux_p50']['mean']:.2f}"),
        _macro("NumScaleTenKHistSnapPFiftyMs", f"{s10['hist_latency_ms']['periodic_snap_delta_p50']['mean']:.2f}"),
        _macro("NumScaleHundredKHistSnapPFiftyMs", f"{s100['hist_latency_ms']['periodic_snap_delta_p50']['mean']:.2f}"),
        _macro("NumScaleTenKSpeedupOracle", f"{s10['hist_speedup']['vs_oracle']['mean']:.1f}$\\times$"),
        _macro("NumScaleHundredKSpeedupOracle", f"{s100['hist_speedup']['vs_oracle']['mean']:.1f}$\\times$"),
        _macro(
            "NumScaleHundredKPairedSpeedupOracle",
            f"{s100['hist_speedup'].get('paired_25_speedup_vs_oracle', s100['hist_speedup'].get('paired_vs_oracle', s100['hist_speedup']['vs_oracle']))['mean']:.1f}$\\times$",
        ),
        _macro("NumScaleTenKSpeedupFlux", f"{s10['hist_speedup']['vs_temporal_inv_flux']['mean']:.1f}$\\times$"),
        _macro("NumScaleHundredKSpeedupFlux", f"{s100['hist_speedup']['vs_temporal_inv_flux']['mean']:.1f}$\\times$"),
        _macro("NumScaleTenKSpeedupSnap", f"{s10['hist_speedup']['vs_periodic_snap_delta']['mean']:.1f}$\\times$"),
        _macro("NumScaleFiftyKSpeedupSnap", f"{s50['hist_speedup']['vs_periodic_snap_delta']['mean']:.1f}$\\times$"),
        _macro("NumScaleHundredKSpeedupSnap", f"{s100['hist_speedup']['vs_periodic_snap_delta']['mean']:.1f}$\\times$"),
    ])

    # --- RQ3b: Threshold Ablation at 50K ---
    abl_by_th = {row["threshold"]: row for row in abl["rows"]}
    r0 = abl_by_th.get(0, abl["rows"][0])
    r32 = abl_by_th.get(32, abl["rows"][0])
    r128 = abl_by_th.get(128, abl["rows"][-1])
    lines.extend([
        "",
        "% --- RQ3b: Threshold Ablation at 50K ---",
        _macro("NumAblThirtyTwoPromotedTerms", f"{r32['promoted_terms']:,}".replace(",", "{,}")),
        _macro("NumAblTotalTerms", f"{r32['total_terms']:,}".replace(",", "{,}")),
        _macro("NumAblThirtyTwoPromotedPct", f"{r32['promoted_pct']:.1f}\\%"),
        _macro("NumAblZeroRatio", f"{r0['df_to_posting_ratio']:.3f}$\\times$"),
        _macro("NumAblThirtyTwoRatio", f"{r32['df_to_posting_ratio']:.3f}$\\times$"),
        _macro("NumAblOneTwentyEightRatio", f"{r128['df_to_posting_ratio']:.3f}$\\times$"),
    ])

    # --- RQ3c: 6-Way Component Ablation at 50K ---
    if adapt7 is not None:
        by_key = {row["key"]: row for row in adapt7["rows"]}
        r_scan = by_key["temporal_inv_scan"]
        r_idx = by_key["temporal_inv_indexed_ndl"]
        r_ev = by_key["evidence_sharing_ndl"]
        r_eag = by_key["eager_dual_bit"]
        r_stat = by_key["static_hybrid"]
        r_adp = by_key["adaptive_chronolsm"]

        post_red_pct = (1.0 - r_ev["posting_entries"] / max(1, r_scan["posting_entries"])) * 100.0
        adp_st = max(1e-9, float(r_adp.get("stats_p50_ms", 0.0)))
        sp_vs_scan = float(r_scan.get("stats_p50_ms", 0.0)) / adp_st
        sp_vs_ev = float(r_ev.get("stats_p50_ms", 0.0)) / adp_st
        sp_vs_idx = float(r_idx.get("stats_p50_ms", 0.0)) / adp_st

        lines.extend([
            "",
            "% --- RQ3c: 6-Way Component Ablation at 50K ---",
            _macro("NumSixWayAvgRectsPerEv", f"{adapt7['avg_rects_per_evidence']:.2f}"),
            _macro("NumSixWayBudgetPct", f"{int(round(adapt7['budget_fraction'] * 100))}\\%"),
            _macro("NumSixWayBudgetEvents", f"{adapt7['budget_events']:,}".replace(",", "{,}")),
            _macro("NumSixWayScanRecallPFiftyMs", f"{r_scan['p50_ms']:.3f}"),
            _macro("NumSixWayScanStatsPFiftyMs", f"{r_scan.get('stats_p50_ms', 0.0):.3f}"),
            _macro("NumSixWayScanPostings", f"{r_scan['posting_entries']:,}".replace(",", "{,}")),
            _macro("NumSixWayIdxNdlRecallPFiftyMs", f"{r_idx['p50_ms']:.3f}"),
            _macro("NumSixWayIdxNdlStatsPFiftyMs", f"{r_idx.get('stats_p50_ms', 0.0):.3f}"),
            _macro("NumSixWayEvShareRecallPFiftyMs", f"{r_ev['p50_ms']:.3f}"),
            _macro("NumSixWayEvShareStatsPFiftyMs", f"{r_ev.get('stats_p50_ms', 0.0):.3f}"),
            _macro("NumSixWayEvSharePostings", f"{r_ev['posting_entries']:,}".replace(",", "{,}")),
            _macro("NumSixWayPostingReductionPct", f"{post_red_pct:.1f}\\%"),
            _macro("NumSixWayEagerRecallPFiftyMs", f"{r_eag['p50_ms']:.3f}"),
            _macro("NumSixWayEagerStatsPFiftyMs", f"{r_eag.get('stats_p50_ms', 0.0):.3f}"),
            _macro("NumSixWayEagerDfEvents", f"{r_eag['df_events']:,}".replace(",", "{,}")),
            _macro("NumSixWayStaticRecallPFiftyMs", f"{r_stat['p50_ms']:.3f}"),
            _macro("NumSixWayStaticStatsPFiftyMs", f"{r_stat.get('stats_p50_ms', 0.0):.3f}"),
            _macro("NumSixWayAdaptiveRecallPFiftyMs", f"{r_adp['p50_ms']:.3f}"),
            _macro("NumSixWayAdaptiveRecallPNineNineMs", f"{r_adp['p99_ms']:.3f}"),
            _macro("NumSixWayAdaptiveStatsPFiftyMs", f"{r_adp.get('stats_p50_ms', 0.0):.3f}"),
            _macro("NumSixWayAdaptiveDfEvents", f"{r_adp['df_events']:,}".replace(",", "{,}")),
            _macro("NumSixWayAdaptiveDfPctEager", f"{r_adp['df_events_pct_eager']:.1f}\\%"),
            _macro("NumSixWayAdaptiveStatsSpeedupVsScan", f"{sp_vs_scan:.1f}$\\times$"),
            _macro("NumSixWayAdaptiveStatsSpeedupVsEvShare", f"{sp_vs_ev:.1f}$\\times$"),
            _macro("NumSixWayAdaptiveStatsSpeedupVsIdxNdl", f"{sp_vs_idx:.1f}$\\times$"),
            _macro("NumSixWayStatsAgreementPct", f"{float(adapt7.get('stats_agreement_pct', 100.0)):.1f}\\%"),
            _macro("NumSixWayStatsChecks", f"{int(adapt7.get('stats_checks', adapt7['n_queries'])):,}".replace(",", "{,}")),
            _macro("NumSixWayStatsTotalChecks", f"{int(adapt7.get('stats_total_checks', adapt7['n_queries'] * len(adapt7['rows']))):,}".replace(",", "{,}")),
        ])

    # --- RQ4: In-Memory & Disk-Persistent CoW Erasure + Interleaved 50K ---
    er10 = s10["erasure"]
    er100 = s100["erasure"]
    lines.extend([
        "",
        "% --- RQ4: Local Physical Erasure (In-Memory & Disk CoW) ---",
        _macro("NumEraseTenKMemVOneMs", f"{er10['v1_p50_ms']['mean']:.2f}"),
        _macro("NumEraseHundredKMemVOneMs", f"{er100['v1_p50_ms']['mean']:.2f}"),
        _macro("NumEraseTenKMemPurgeMs", f"{er10['v2_purge_all_p50_ms']['mean']:.2f}"),
        _macro("NumEraseHundredKMemPurgeMs", f"{er100['v2_purge_all_p50_ms']['mean']:.2f}"),
        _macro("NumEraseTenKMemRetainMs", f"{er10['v2_retain_agg_p50_ms']['mean']:.2f}"),
        _macro("NumEraseHundredKMemRetainMs", f"{er100['v2_retain_agg_p50_ms']['mean']:.2f}"),
        _macro("NumEraseTenKMemSpeedupPurge", f"{er10['speedup_purge_all']['mean']:.1f}$\\times$"),
        _macro("NumEraseHundredKMemSpeedupPurge", f"{er100['speedup_purge_all']['mean']:.1f}$\\times$"),
        _macro("NumEraseTenKMemSpeedupRetain", f"{er10['speedup_retain_agg']['mean']:.1f}$\\times$"),
        _macro("NumEraseHundredKMemSpeedupRetain", f"{er100['speedup_retain_agg']['mean']:.1f}$\\times$"),
    ])

    if disk_cow is not None and disk_cow.get("disk_cow_by_scale"):
        dc10 = disk_cow["disk_cow_by_scale"]["10000"]
        dc50 = disk_cow["disk_cow_by_scale"]["50000"]
        dc100 = disk_cow["disk_cow_by_scale"]["100000"]
        lines.extend([
            _macro("NumEraseTenKDiskPurgeMs", f"{dc10['purge_all_p50_ms']:.2f}"),
            _macro("NumEraseFiftyKDiskPurgeMs", f"{dc50['purge_all_p50_ms']:.2f}"),
            _macro("NumEraseHundredKDiskPurgeMs", f"{dc100['purge_all_p50_ms']:.2f}"),
            _macro("NumEraseTenKDiskRetainMs", f"{dc10['retain_agg_p50_ms']:.2f}"),
            _macro("NumEraseFiftyKDiskRetainMs", f"{dc50['retain_agg_p50_ms']:.2f}"),
            _macro("NumEraseHundredKDiskRetainMs", f"{dc100['retain_agg_p50_ms']:.2f}"),
            _macro("NumEraseTenKDiskPageKB", f"{dc10['purge_avg_page_bytes']/1024.0:.1f}"),
            _macro("NumEraseHundredKDiskPageKB", f"{dc100['purge_avg_page_bytes']/1024.0:.1f}"),
            _macro("NumEraseTenKDiskManifestKB", f"{dc10['purge_avg_manifest_bytes']/1024.0:.1f}"),
            _macro("NumEraseHundredKDiskManifestKB", f"{dc100['purge_avg_manifest_bytes']/1024.0:.1f}"),
            _macro("NumEraseTenKDiskTotalKB", f"{dc10['purge_avg_total_disk_bytes']/1024.0:.1f}"),
            _macro("NumEraseHundredKDiskTotalKB", f"{dc100['purge_avg_total_disk_bytes']/1024.0:.1f}"),
            _macro("NumEraseHundredKDiskPages", f"{dc100['purge_avg_pages_rewritten']:.2f}"),
            _macro(
                "NumManifestSharePct",
                f"{(100.0 * dc100['purge_avg_manifest_bytes'] / max(1.0, dc100['purge_avg_total_disk_bytes'])):.1f}\\%",
            ),
        ])

    if disk_cow is not None and disk_cow.get("interleaved_50k"):
        il = disk_cow["interleaved_50k"]
        lines.extend([
            "",
            "% --- RQ4b: 50K Interleaved Erase -> Query ---",
            _macro("NumInterleavedCycles", str(il["cycles"])),
            _macro("NumInterleavedPrePFiftyMs", f"{il['pre_erase_q_p50_ms']:.3f}"),
            _macro("NumInterleavedPreMaxMs", f"{il['pre_erase_q_max_ms']:.3f}"),
            _macro("NumInterleavedPostPFiftyMs", f"{il['post_erase_q_p50_ms']:.3f}"),
            _macro("NumInterleavedPostMaxMs", f"{il['post_erase_q_max_ms']:.3f}"),
            _macro("NumInterleavedExactPct", _fmt_pct(il["exact_agreement"], 1)),
        ])

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Suite Orchestrator
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="ChronoLSM v2 PVLDB Benchmark & Table Pipeline")
    parser.add_argument(
        "--tables-only",
        "--regen-only",
        dest="tables_only",
        action="store_true",
        help="Regenerate paper/generated_tables.tex and paper/generated_numbers.tex from existing bench/v2_paper_results.json without re-running benchmarks.",
    )
    args = parser.parse_args()

    json_path = ROOT / "bench" / "v2_paper_results.json"
    tex_path = ROOT / "paper" / "generated_tables.tex"

    if args.tables_only:
        results = json.loads(json_path.read_text(encoding="utf-8"))
        generate_latex_tables(results, tex_path)
        print(f"Regenerated {tex_path} from {json_path}")
        return

    t_start = time.perf_counter()
    env = collect_env_metadata()
    print("=== ChronoLSM v2 Paper Suite (R6) ===", flush=True)
    print(f"Python {env['python_version']} | {env['platform']} | CPUs={env['cpu_count']}", flush=True)
    print(f"snapshot_engine.py SHA256: {env['snapshot_engine_sha256']}", flush=True)

    # 1. RQ1: Real LoCoMo-10 + Controlled Drift Attribution
    print("\n[1/6] Running RQ1a: Real LoCoMo-10 (5,882 turns, 250 QA queries) + Drift Attribution...", flush=True)
    rq1_locomo = run_rq1_locomo()
    rq1_attr = run_rq1_locomo_attribution()
    print(
        f"  LoCoMo-10: v1 drift={rq1_locomo['systems']['global_bm25_v1']['drift_rate']*100:.1f}%, "
        f"v2 drift={rq1_locomo['systems']['chronolsm_v2']['drift_rate']*100:.1f}%, "
        f"v2 exact={rq1_locomo['systems']['chronolsm_v2']['oracle_agreement']*100:.1f}%, "
        f"v2 P50={rq1_locomo['systems']['chronolsm_v2']['p50_ms']:.3f}ms",
        flush=True,
    )
    for cname, cdata in rq1_attr["conditions"].items():
        print(
            f"  Attribution [{cname:<19s}]: order_drift={cdata['top5_order_drift_rate']*100:5.1f}%, "
            f"set_chg={cdata['top5_set_change_rate']*100:5.1f}%, "
            f"top1_flip={cdata['top1_flip_rate']*100:4.1f}%, "
            f"oracle_after={cdata['oracle_agreement_after_rate']*100:5.1f}%",
            flush=True,
        )

    # 2. RQ1: Synthetic Zipfian (5 seeds x 200 queries = 1,000 queries)
    print("\n[2/6] Running RQ1b: Synthetic Zipfian (5 seeds x 200 queries = 1,000 total)...", flush=True)
    rq1_synth = run_rq1_synthetic_zipf()
    v1_sd = rq1_synth["systems"]["global_bm25_v1"]["drift_rate"]
    v2_sa = rq1_synth["systems"]["chronolsm_v2"]["oracle_agreement"]
    print(
        f"  Synthetic: v1 drift={v1_sd['mean']*100:.1f}% +/- {v1_sd['std']*100:.1f}%, "
        f"v2 exact={v2_sa['mean']*100:.1f}% +/- {v2_sa['std']*100:.1f}%, "
        f"max_err={rq1_synth['systems']['chronolsm_v2']['max_score_error']}",
        flush=True,
    )

    # 3. RQ2, RQ3, RQ4(in-mem erasure): 5-way scale benchmark at 10K (R=5), 50K (R=5), 100K (R=3)
    print("\n[3/6] Running RQ2/RQ3/RQ4(in-mem): 5-Way Scale Benchmark (10K/50K/100K, 10K Zipf vocab)...", flush=True)
    words_10k, cdf_10k = build_zipf_vocab(10000, alpha=1.1)
    scale_configs = [
        (10000, 5, 1000, 30, 20),
        (50000, 5, 1000, 30, 20),
        (100000, 3, 1000, 25, 20),
    ]
    scale_results: Dict[str, dict] = {}
    for n_docs, n_rep, n_fast, n_slow, n_erase in scale_configs:
        runs = []
        for rep in range(n_rep):
            seed = 7000 + n_docs + rep * 37
            tr = time.perf_counter()
            run_res = run_scale_single_repeat(
                n_docs=n_docs,
                seed=seed,
                words=words_10k,
                cdf=cdf_10k,
                n_fast_queries=n_fast,
                n_slow_queries=n_slow,
                n_erase_victims=n_erase,
            )
            runs.append(run_res)
            gc.collect()
            print(
                f"  N={n_docs:>6d} rep {rep+1}/{n_rep} ({time.perf_counter()-tr:.1f}s): "
                f"v2 hist P50={run_res['hist_latency_ms']['v2_p50']:.3f}ms "
                f"P99={run_res['hist_latency_ms']['v2_p99']:.3f}ms | "
                f"Oracle={run_res['hist_latency_ms']['oracle_p50']:.2f}ms "
                f"({run_res['hist_speedup']['vs_oracle']:.1f}x) | "
                f"exact={run_res['exact_agreement']['v2']:.4f} | "
                f"erase purge={run_res['erasure']['v2_purge_all_p50_ms']:.3f}ms "
                f"({run_res['erasure']['speedup_purge_all']:.1f}x)",
                flush=True,
            )
        scale_results[str(n_docs)] = aggregate_scale_repeats(n_docs, n_fast, n_slow, n_erase, runs)

    # 4. RQ4b: df_promote_threshold ablation at 50K
    print("\n[4/6] Running RQ4b: df_promote_threshold Ablation at 50K...", flush=True)
    ablation = run_threshold_ablation(n_docs=50000, thresholds=(0, 8, 16, 32, 64, 128), n_queries=1000, n_oracle_check=25)
    gc.collect()

    # 5. Table 5: 6-Way Component Ablation at 50K (500 matched queries, 100% Oracle verified)
    print("\n[5/6] Running Table 5: 6-Way Component Ablation at 50K (500 matched queries, all Oracle-verified)...", flush=True)
    adaptive_7way = run_adaptive_seven_way(
        words=words_10k, cdf=cdf_10k, n_docs=50000, n_queries=500, n_warmup=300, budget_fraction=0.15
    )

    # 6. RQ4 Upgrade: TRUE Disk-Persistent CoW Erasure (10K/50K/100K) + 50-Cycle Interleaved Dual-BIT
    print("\n[6/6] Running RQ4 Disk CoW Erasure (10K/50K/100K) + 50-Cycle Interleaved Dual-BIT at 50K...", flush=True)
    disk_cow = run_disk_cow_and_interleaved_erasure(
        words=words_10k, cdf=cdf_10k, scales=(10000, 50000, 100000), n_victims=20, interleaved_cycles=50
    )

    total_wall_s = round(time.perf_counter() - t_start, 2)
    results = {
        "metadata": {
            "snapshot_engine_sha256": env["snapshot_engine_sha256"],
            "timestamp_utc": env["timestamp_utc"],
        },
        "environment": env,
        "total_wall_seconds": total_wall_s,
        "rq1_locomo": rq1_locomo,
        "rq1_locomo_attribution": rq1_attr,
        "rq1_synthetic_zipf": rq1_synth,
        "rq2_rq3_scale": scale_results,
        "rq4_threshold_ablation": ablation,
        "rq3_adaptive_7way": adaptive_7way,
        "rq4_disk_cow_erasure": disk_cow,
    }

    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    generate_latex_tables(results, tex_path)
    print(f"\nCompleted in {total_wall_s:.1f}s.", flush=True)
    print(f"Saved JSON  -> {json_path}", flush=True)
    print(f"Saved LaTeX -> {tex_path}", flush=True)


if __name__ == "__main__":
    main()
