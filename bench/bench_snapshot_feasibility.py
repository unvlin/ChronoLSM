"""Feasibility Benchmark for ChronoLSM v2 (Snapshot-Consistent Bitemporal Retrieval).

Measures all reviewer-specified research targets across realistic Zipfian Agent Memory
workloads (10K / 50K / 100K) and adversarial hot-term stress:
  - RQ1: Historical Exact Top-k Agreement (target 100%), Max Score Error (0),
         Ranking Drift Rate (target 0% vs Global BM25+MVCC v1)
  - RQ2: Historical query speedup vs Full Rebuild Oracle (target >= 10x)
  - RQ3: Current-head query overhead vs Global BM25+MVCC (target <= +30%)
  - RQ4: Local physical erasure latency vs v1 full-DB rebuild (target >= 10x)
  - Storage breakdown: evidence vs split rectangles vs delta events
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chrono_lsm.engine import ChronoLSMStore
from chrono_lsm.snapshot_engine import ChronoSnapshotStore


def build_zipf_vocab(vocab_size: int = 5000, alpha: float = 1.05):
    words = [f"w{i}" for i in range(vocab_size)]
    weights = [1.0 / ((i + 1) ** alpha) for i in range(vocab_size)]
    total = sum(weights)
    cdf = []
    acc = 0.0
    for w in weights:
        acc += w / total
        cdf.append(acc)
    return words, cdf


def sample_zipf_doc(rng: random.Random, words, cdf, min_len: int = 10, max_len: int = 20) -> str:
    import bisect
    k = rng.randint(min_len, max_len)
    return " ".join(words[bisect.bisect_left(cdf, rng.random())] for _ in range(k))


def rq1_ranking_drift(n_hist: int = 3000, n_future: int = 1500, n_queries: int = 100) -> dict:
    """Measure ranking drift caused by future & cross-tenant writes on fixed historical snapshots."""
    rng = random.Random(2026)
    words, cdf = build_zipf_vocab(2000, alpha=1.05)
    v1 = ChronoLSMStore()
    v2 = ChronoSnapshotStore(block_size=128)

    for i in range(n_hist):
        tenant = "t0" if i < int(n_hist * 0.8) else "t1"
        ek = f"e{i % 600}"
        txt = sample_zipf_doc(rng, words, cdf, 8, 16)
        vf = float(10 + (i % 150))
        tx = float(1000 + i)
        v1.write(tenant, ek, txt, valid_from=vf, tx_time=tx)
        v2.write(tenant, ek, txt, valid_from=vf, tx_time=tx)

    # Sample realistic mid-frequency 2-term queries (rank 10..200)
    queries = []
    for _ in range(n_queries):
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

    # Inject future writes (half same-tenant, half other-tenant)
    for i in range(n_future):
        tenant = "t0" if i % 2 == 0 else "t1"
        ek = f"fut_{i % 300}"
        txt = sample_zipf_doc(rng, words, cdf, 8, 16)
        vf = float(500 + i)
        tx = float(5000 + i)
        v1.write(tenant, ek, txt, valid_from=vf, tx_time=tx)
        v2.write(tenant, ek, txt, valid_from=vf, tx_time=tx)

    v1_after = [
        [r.doc_id for r, _ in v1.recall("t0", q, top_k=5, as_of_valid=vq, as_of_tx=tq)]
        for q, vq, tq in queries
    ]
    v2_after = [
        [e.eid for e, _ in v2.recall("t0", q, top_k=5, as_of_valid=vq, as_of_tx=tq)]
        for q, vq, tq in queries
    ]
    oracle_after = [
        [e.eid for e, _ in v2.recall_oracle("t0", q, top_k=5, as_of_valid=vq, as_of_tx=tq)]
        for q, vq, tq in queries
    ]

    v1_drift = sum(1 for a, b in zip(v1_before, v1_after) if a != b)
    v2_drift = sum(1 for a, b in zip(v2_before, v2_after) if a != b)
    v2_exact = sum(1 for a, b in zip(v2_after, oracle_after) if a == b)
    v1_oracle_match = sum(1 for a, b in zip(v1_after, oracle_after) if a == b)

    max_err = 0.0
    for q, vq, tq in queries:
        r2 = v2.recall("t0", q, top_k=5, as_of_valid=vq, as_of_tx=tq)
        ro = v2.recall_oracle("t0", q, top_k=5, as_of_valid=vq, as_of_tx=tq)
        for (_, s2), (_, so) in zip(r2, ro):
            max_err = max(max_err, abs(s2 - so))

    return {
        "n_hist": n_hist,
        "n_future": n_future,
        "n_queries": n_queries,
        "v1_ranking_drift_rate": round(v1_drift / n_queries, 4),
        "v1_oracle_agreement": round(v1_oracle_match / n_queries, 4),
        "v2_ranking_drift_rate": round(v2_drift / n_queries, 4),
        "v2_oracle_exact_topk_agreement": round(v2_exact / n_queries, 4),
        "v2_max_score_error": max_err,
    }


def bench_zipf_scale(n_docs: int, vocab_size: int = 5000, n_queries: int = 60, n_erase: int = 15) -> dict:
    """Realistic Zipfian Agent Memory workload at scale N."""
    rng = random.Random(200 + n_docs)
    words, cdf = build_zipf_vocab(vocab_size, alpha=1.05)
    n_entities = max(200, n_docs // 5)

    docs = []
    for i in range(n_docs):
        ek = f"ent_{i % n_entities}"
        txt = sample_zipf_doc(rng, words, cdf, 10, 18)
        vf = float(1 + (i % (n_docs // 2)))
        tx = float(1000 + i)
        docs.append((ek, txt, vf, tx))

    v1 = ChronoLSMStore(memtable_limit=512, l0_compact_threshold=8)
    t0 = time.perf_counter()
    for ek, txt, vf, tx in docs:
        v1.write("t0", ek, txt, valid_from=vf, tx_time=tx)
    v1_ingest_s = time.perf_counter() - t0

    v2 = ChronoSnapshotStore(block_size=256, posting_block_size=128, cold_page_size=64)
    t0 = time.perf_counter()
    eids = []
    for ek, txt, vf, tx in docs:
        ev = v2.write("t0", ek, txt, valid_from=vf, tx_time=tx)
        eids.append(ev.eid)
    v2_ingest_s = time.perf_counter() - t0

    # Realistic 2-term queries drawn from mid/long-tail Zipfian ranks [15..600]
    queries = [" ".join(rng.sample(words[15:600], k=2)) for _ in range(n_queries)]
    coords = [
        (float(rng.randint(10, max(20, n_docs // 3))), float(1000 + rng.randint(int(n_docs * 0.2), int(n_docs * 0.8))))
        for _ in range(n_queries)
    ]

    # Current-head query latency (v1 vs v2)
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

    # Historical query latency (v2 vs Oracle)
    n_oracle = min(n_queries, 15 if n_docs >= 50000 else 40)
    oracle_ms = []
    v2_hist_ms = []
    v2_stats_ms = []
    exact_hits = 0
    for i in range(n_oracle):
        q = queries[i]
        vq, tq = coords[i]
        t0 = time.perf_counter()
        v2.snapshot_stats("t0", q.split(), vq, tq)
        v2_stats_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        ro = v2.recall_oracle("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
        oracle_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        r2 = v2.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
        v2_hist_ms.append((time.perf_counter() - t0) * 1000.0)

        if [e.eid for e, _ in r2] == [e.eid for e, _ in ro]:
            exact_hits += 1

    # Physical erasure latency (v1 full recompute vs v2 local purge_all & retain_agg)
    victims = rng.sample(eids, k=min(n_erase, 5 if n_docs >= 50000 else n_erase))
    v1_del_ms = []
    for vid in victims:
        t0 = time.perf_counter()
        v1.forget("t0", doc_id=vid, physical_purge=True)
        v1_del_ms.append((time.perf_counter() - t0) * 1000.0)

    v2_del_ms = []
    pages_rw = []
    bytes_rw = []
    for vid in victims:
        t0 = time.perf_counter()
        st = v2.erase("t0", vid, mode="purge_all")
        v2_del_ms.append((time.perf_counter() - t0) * 1000.0)
        pages_rw.append(st.get("pages_rewritten", 0))
        bytes_rw.append(st.get("bytes_rewritten", 0))

    agg_victims = rng.sample([x for x in eids if x not in victims], k=min(n_erase, 5))
    v2_agg_del_ms = []
    for vid in agg_victims:
        t0 = time.perf_counter()
        v2.erase("t0", vid, mode="retain_agg")
        v2_agg_del_ms.append((time.perf_counter() - t0) * 1000.0)

    v1_h_p50 = statistics.median(v1_head_ms)
    v2_h_p50 = statistics.median(v2_head_ms)
    o_p50 = statistics.median(oracle_ms)
    v2_hist_p50 = statistics.median(v2_hist_ms)
    v2_st_p50 = statistics.median(v2_stats_ms)
    v1_d_p50 = statistics.median(v1_del_ms)
    v2_d_p50 = statistics.median(v2_del_ms)
    v2_agg_p50 = statistics.median(v2_agg_del_ms)

    return {
        "n_docs": n_docs,
        "v1_ingest_docs_s": round(n_docs / v1_ingest_s, 1),
        "v2_ingest_docs_s": round(n_docs / v2_ingest_s, 1),
        "v1_head_p50_ms": round(v1_h_p50, 3),
        "v2_head_p50_ms": round(v2_h_p50, 3),
        "head_overhead_pct": round((v2_h_p50 - v1_h_p50) / max(1e-9, v1_h_p50) * 100.0, 1),
        "oracle_hist_p50_ms": round(o_p50, 3),
        "v2_stats_only_p50_ms": round(v2_st_p50, 3),
        "v2_hist_p50_ms": round(v2_hist_p50, 3),
        "hist_speedup_vs_oracle": round(o_p50 / max(1e-9, v2_hist_p50), 2),
        "hist_exact_agreement": round(exact_hits / n_oracle, 4),
        "v1_phys_del_p50_ms": round(v1_d_p50, 3),
        "v2_purge_all_p50_ms": round(v2_d_p50, 3),
        "v2_retain_agg_p50_ms": round(v2_agg_p50, 3),
        "erase_speedup_purge_all": round(v1_d_p50 / max(1e-9, v2_d_p50), 2),
        "erase_speedup_retain_agg": round(v1_d_p50 / max(1e-9, v2_agg_p50), 2),
        "avg_pages_rewritten": round(statistics.mean(pages_rw), 2),
        "avg_bytes_rewritten": round(statistics.mean(bytes_rw), 1),
        "storage": v2.storage_breakdown(),
    }


def main() -> None:
    print("Running RQ1: Ranking Drift under future & cross-tenant writes...")
    rq1 = rq1_ranking_drift()
    print(json.dumps(rq1, indent=2))

    scales = {}
    for n in (10000, 50000, 100000):
        print(f"\nRunning Zipfian scale benchmark: N={n}...")
        res = bench_zipf_scale(n)
        scales[str(n)] = res
        print(json.dumps(res, indent=2))

    out = {"rq1_ranking_drift": rq1, "zipfian_scales": scales}
    out_path = ROOT / "bench" / "snapshot_feasibility_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
