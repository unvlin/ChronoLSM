"""Benchmark ChronoLSM vs memhub's generation-invalidated static LexicalIndex."""
from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chrono_lsm.engine import ChronoLSMStore  # noqa: E402

_bm25_spec = importlib.util.spec_from_file_location(
    "memhub_bm25", ROOT / "baselines" / "memhub" / "memhub" / "retrieval" / "bm25.py"
)
_memhub_bm25 = importlib.util.module_from_spec(_bm25_spec)
_bm25_spec.loader.exec_module(_memhub_bm25)
LexicalIndex = _memhub_bm25.LexicalIndex
tokenize = _memhub_bm25.tokenize

VOCAB = [
    "account", "billing", "invoice", "refund", "budget", "campaign", "region",
    "shanghai", "beijing", "tokyo", "latency", "timeout", "policy", "quota",
    "model", "qwen", "deepseek", "token", "memory", "version", "expire", "update",
    "customer", "ticket", "resolved", "pending", "alert", "discount", "tier", "vip",
]


def gen_doc(rng: random.Random, idx: int) -> str:
    words = rng.choices(VOCAB, k=18)
    return f"session_{idx % 500} entity_{idx % 200} " + " ".join(words)


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = min(len(s) - 1, int(math.ceil(p / 100.0 * len(s))) - 1)
    return s[max(0, k)]


def run_scale(n_docs: int, n_ops: int = 40, seed: int = 42) -> dict:
    rng = random.Random(seed + n_docs)
    docs = [gen_doc(rng, i) for i in range(n_docs)]
    queries = [" ".join(rng.choices(VOCAB, k=3)) for _ in range(n_ops)]

    # --- Baseline: memhub static LexicalIndex invalidated on every write ---
    memhub_docs = list(docs)
    _ = LexicalIndex(memhub_docs)  # warm initial build
    mh_write_read_ms: List[float] = []
    for i in range(n_ops):
        new_doc = gen_doc(rng, n_docs + i)
        t0 = time.perf_counter()
        memhub_docs.append(new_doc)
        # Exact mirror of hybrid_engine._LexicalCache.get() on generation bump:
        idx = LexicalIndex(memhub_docs)
        _ = idx.scores(tokenize(queries[i]))
        mh_write_read_ms.append((time.perf_counter() - t0) * 1000.0)

    mh_steady_read_ms: List[float] = []
    for q in queries:
        t0 = time.perf_counter()
        _ = idx.scores(tokenize(q))
        mh_steady_read_ms.append((time.perf_counter() - t0) * 1000.0)

    # --- ChronoLSM: incremental hot MemTable + compressed cold pages ---
    store = ChronoLSMStore(memtable_limit=512, l0_compact_threshold=16, cold_page_size=64)
    for i, d in enumerate(docs):
        store.write("t1", f"e_{i}", d, valid_from=float(i), tx_time=float(i))

    cl_write_read_ms: List[float] = []
    for i in range(n_ops):
        new_doc = gen_doc(rng, n_docs + i)
        t0 = time.perf_counter()
        store.write("t1", f"e_{n_docs + i}", new_doc, valid_from=float(n_docs + i), tx_time=float(n_docs + i))
        _ = store.recall("t1", queries[i], top_k=10)
        cl_write_read_ms.append((time.perf_counter() - t0) * 1000.0)

    cl_steady_read_ms: List[float] = []
    cl_pruned_read_ms: List[float] = []
    for q in queries:
        t0 = time.perf_counter()
        _ = store.recall("t1", q, top_k=10)
        cl_steady_read_ms.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        _ = store.recall("t1", q, top_k=10, prune_ratio=0.25)
        cl_pruned_read_ms.append((time.perf_counter() - t1) * 1000.0)

    t0 = time.perf_counter()
    purged = store.forget("t1", entity_key="e_0", physical_purge=True)
    forget_ms = (time.perf_counter() - t0) * 1000.0

    st = store.stats()
    return {
        "n_docs": n_docs,
        "memhub_write_read_p50_ms": round(pct(mh_write_read_ms, 50), 2),
        "memhub_write_read_p99_ms": round(pct(mh_write_read_ms, 99), 2),
        "chrono_write_read_p50_ms": round(pct(cl_write_read_ms, 50), 2),
        "chrono_write_read_p99_ms": round(pct(cl_write_read_ms, 99), 2),
        "write_read_p99_speedup": round(pct(mh_write_read_ms, 99) / max(pct(cl_write_read_ms, 99), 1e-6), 1),
        "memhub_steady_read_p50_ms": round(pct(mh_steady_read_ms, 50), 2),
        "chrono_exact_read_p50_ms": round(pct(cl_steady_read_ms, 50), 2),
        "chrono_pruned_read_p50_ms": round(pct(cl_pruned_read_ms, 50), 2),
        "gdpr_forget_ms": round(forget_ms, 3),
        "gdpr_purged": purged,
        "cold_raw_mb": round(st["cold_raw_bytes"] / (1024 * 1024), 3),
        "cold_comp_mb": round(st["cold_compressed_bytes"] / (1024 * 1024), 3),
        "compression_ratio": st["compression_ratio"],
        "segments": st["segments"],
        "compactions": st["compactions"],
    }


def main() -> None:
    results = []
    for n in (1000, 10000, 50000):
        res = run_scale(n, n_ops=25 if n == 50000 else 40)
        results.append(res)
        print(json.dumps(res, ensure_ascii=False))
    out_path = ROOT / "bench" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
