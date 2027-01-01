"""Recall@10 / NDCG@10 vs Latency Pareto benchmark for ChronoLSM prune_ratio."""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chrono_lsm.engine import ChronoLSMStore  # noqa: E402

VOCAB = [
    "account", "billing", "invoice", "refund", "budget", "campaign", "region",
    "shanghai", "beijing", "tokyo", "latency", "timeout", "policy", "quota",
    "model", "qwen", "deepseek", "token", "memory", "version", "expire", "update",
    "customer", "ticket", "resolved", "pending", "alert", "discount", "tier", "vip",
]


def ndcg_at_k(pred_ids: List[int], gold_ids: List[int], k: int = 10) -> float:
    gold_rank = {did: (k - idx) for idx, did in enumerate(gold_ids[:k])}
    dcg = sum((2 ** gold_rank[did] - 1) / math.log2(i + 2) for i, did in enumerate(pred_ids[:k]) if did in gold_rank)
    idcg = sum((2 ** (k - i) - 1) / math.log2(i + 2) for i in range(min(k, len(gold_ids))))
    return dcg / idcg if idcg > 0 else 0.0


def main() -> None:
    rng = random.Random(2026)
    n_docs = 50000
    n_queries = 40
    store = ChronoLSMStore(memtable_limit=512, l0_compact_threshold=16, cold_page_size=64)
    for i in range(n_docs):
        # Skewed term repetition so impact-sorted postings differ meaningfully.
        words = rng.choices(VOCAB, k=16)
        if i % 25 == 0:
            focus = rng.choice(VOCAB[:10])
            words[:4] = [focus] * 4
        store.write("t1", f"e_{i}", f"sess_{i % 500} " + " ".join(words), valid_from=float(i), tx_time=float(i))
    store.compact()

    queries = [" ".join(rng.choices(VOCAB[:10], k=3)) for _ in range(n_queries)]
    gold = [[r.doc_id for r, _ in store.recall("t1", q, top_k=10, prune_ratio=None)] for q in queries]

    ratios: List[Optional[float]] = [0.05, 0.1, 0.25, 0.5, 1.0, None]
    results = []
    for pr in ratios:
        lats = []
        recalls = []
        ndcgs = []
        for q, g in zip(queries, gold):
            t0 = time.perf_counter()
            pred = [r.doc_id for r, _ in store.recall("t1", q, top_k=10, prune_ratio=pr)]
            lats.append((time.perf_counter() - t0) * 1000.0)
            recalls.append(len(set(pred) & set(g)) / max(1, len(g)))
            ndcgs.append(ndcg_at_k(pred, g, k=10))
        lats.sort()
        row = {
            "prune_ratio": "exact" if pr is None else pr,
            "p50_ms": round(lats[len(lats) // 2], 2),
            "p99_ms": round(lats[min(len(lats) - 1, int(math.ceil(0.99 * len(lats))) - 1)], 2),
            "recall_at_10": round(sum(recalls) / len(recalls), 4),
            "ndcg_at_10": round(sum(ndcgs) / len(ndcgs), 4),
        }
        results.append(row)
        print(json.dumps(row))

    out = ROOT / "bench" / "pareto_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
