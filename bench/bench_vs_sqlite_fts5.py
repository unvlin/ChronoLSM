"""Head-to-head systems benchmark: ChronoLSM vs SQLite FTS5 (C engine, WAL mode) vs memhub LexicalIndex.

Tests real DB baseline fairness across 1K -> 10K -> 50K -> 100K records:
- Bulk ingest throughput (docs/sec)
- Write-after-read mixed OLTP latency (P50 / P99 ms)
- Steady-state BM25 read latency (P50 / P99 ms)
- Single-entity physical delete + disk footprint (MB)
"""
from __future__ import annotations

import importlib.util
import json
import math
import random
import sqlite3
import sys
import tempfile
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
    return f"session_{idx % 500} entity_{idx % 200} " + " ".join(rng.choices(VOCAB, k=18))


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[max(0, min(len(s) - 1, int(math.ceil(p / 100.0 * len(s))) - 1))]


def dir_size_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024 * 1024)


def run_scale(n_docs: int, n_ops: int = 30, seed: int = 42) -> dict:
    rng = random.Random(seed + n_docs)
    docs = [gen_doc(rng, i) for i in range(n_docs)]
    queries = [" ".join(rng.choices(VOCAB, k=3)) for _ in range(n_ops)]
    fts_queries = [" OR ".join(q.split()) for q in queries]

    with tempfile.TemporaryDirectory() as td:
        # 1. SQLite FTS5 (C engine, WAL mode)
        db_dir = Path(td) / "sqlite"
        db_dir.mkdir()
        db_path = db_dir / "mem.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("CREATE TABLE docs (id INTEGER PRIMARY KEY, entity TEXT, content TEXT);")
        conn.execute("CREATE INDEX idx_docs_entity ON docs(entity);")
        conn.execute("CREATE VIRTUAL TABLE docs_fts USING fts5(content, content='docs', content_rowid='id');")
        conn.execute(
            "CREATE TRIGGER docs_ai AFTER INSERT ON docs BEGIN "
            "INSERT INTO docs_fts(rowid, content) VALUES (new.id, new.content); END;"
        )
        conn.execute(
            "CREATE TRIGGER docs_ad AFTER DELETE ON docs BEGIN "
            "INSERT INTO docs_fts(docs_fts, rowid, content) VALUES('delete', old.id, old.content); END;"
        )

        t0 = time.perf_counter()
        conn.executemany(
            "INSERT INTO docs (id, entity, content) VALUES (?, ?, ?)",
            [(i + 1, f"e_{i}", d) for i, d in enumerate(docs)],
        )
        conn.commit()
        fts_ingest_s = time.perf_counter() - t0

        fts_wr_ms = []
        for i in range(n_ops):
            nd = gen_doc(rng, n_docs + i)
            t1 = time.perf_counter()
            conn.execute("INSERT INTO docs (id, entity, content) VALUES (?, ?, ?)", (n_docs + i + 1, f"e_{n_docs + i}", nd))
            conn.commit()
            _ = conn.execute(
                "SELECT rowid, bm25(docs_fts) FROM docs_fts WHERE docs_fts MATCH ? ORDER BY 2 LIMIT 10",
                (fts_queries[i],),
            ).fetchall()
            fts_wr_ms.append((time.perf_counter() - t1) * 1000.0)

        fts_read_ms = []
        for q in fts_queries:
            t1 = time.perf_counter()
            _ = conn.execute(
                "SELECT rowid, bm25(docs_fts) FROM docs_fts WHERE docs_fts MATCH ? ORDER BY 2 LIMIT 10",
                (q,),
            ).fetchall()
            fts_read_ms.append((time.perf_counter() - t1) * 1000.0)

        t1 = time.perf_counter()
        conn.execute("DELETE FROM docs WHERE entity = ?", ("e_0",))
        conn.commit()
        fts_del_ms = (time.perf_counter() - t1) * 1000.0
        fts_mb = dir_size_mb(db_dir)
        conn.close()

        # 2. ChronoLSM (pure Python, WAL + compressed cold pages + bg compaction)
        cl_dir = Path(td) / "chrono"
        with ChronoLSMStore(
            memtable_limit=512,
            l0_compact_threshold=16,
            cold_page_size=64,
            data_dir=cl_dir,
            background_compaction=True,
        ) as store:
            t0 = time.perf_counter()
            for i, d in enumerate(docs):
                store.write("t1", f"e_{i}", d, valid_from=float(i), tx_time=float(i))
            store.checkpoint()
            store.wait_compaction()
            cl_ingest_s = time.perf_counter() - t0

            cl_wr_exact_ms = []
            cl_wr_pruned_ms = []
            for i in range(n_ops):
                nd = gen_doc(rng, n_docs + i)
                t1 = time.perf_counter()
                store.write("t1", f"e_{n_docs + i}", nd, valid_from=float(n_docs + i), tx_time=float(n_docs + i))
                _ = store.recall("t1", queries[i], top_k=10)
                cl_wr_exact_ms.append((time.perf_counter() - t1) * 1000.0)
                t2 = time.perf_counter()
                _ = store.recall("t1", queries[i], top_k=10, prune_ratio=0.25)
                cl_wr_pruned_ms.append((time.perf_counter() - t2) * 1000.0)

            cl_read_exact_ms = []
            cl_read_pruned_ms = []
            for q in queries:
                t1 = time.perf_counter()
                _ = store.recall("t1", q, top_k=10)
                cl_read_exact_ms.append((time.perf_counter() - t1) * 1000.0)
                t2 = time.perf_counter()
                _ = store.recall("t1", q, top_k=10, prune_ratio=0.25)
                cl_read_pruned_ms.append((time.perf_counter() - t2) * 1000.0)

            # Packed array('Q') (8B doc_id) + array('I') (4B tf) = 12 bytes/entry on 64-bit platforms
            posting_pairs = sum(
                sum(len(pl[0]) if seg.sealed else len(pl) for pl in seg.postings.values())
                for seg in [store._memtable] + store._segments
            )
            est_idx_mb = (posting_pairs * 12) / (1024 * 1024)

            t1 = time.perf_counter()
            store.forget("t1", entity_key="e_0", physical_purge=True)
            cl_del_ms = (time.perf_counter() - t1) * 1000.0
            cl_mb = dir_size_mb(cl_dir)

        # 3. memhub LexicalIndex (skip rebuild loop at 100k to keep runtime sane)
        mh_wr_p99 = None
        mh_read_p50 = None
        if n_docs <= 50000:
            mh_docs = list(docs)
            idx = LexicalIndex(mh_docs)
            mh_wr_ms = []
            for i in range(min(n_ops, 15)):
                mh_docs.append(gen_doc(rng, n_docs + i))
                t1 = time.perf_counter()
                idx = LexicalIndex(mh_docs)
                _ = idx.scores(tokenize(queries[i]))
                mh_wr_ms.append((time.perf_counter() - t1) * 1000.0)
            mh_read_ms = []
            for q in queries:
                t1 = time.perf_counter()
                _ = idx.scores(tokenize(q))
                mh_read_ms.append((time.perf_counter() - t1) * 1000.0)
            mh_wr_p99 = round(pct(mh_wr_ms, 99), 2)
            mh_read_p50 = round(pct(mh_read_ms, 50), 2)

    return {
        "n_docs": n_docs,
        "sqlite_fts5": {
            "ingest_docs_s": round(n_docs / fts_ingest_s, 0),
            "write_read_p50_ms": round(pct(fts_wr_ms, 50), 2),
            "write_read_p99_ms": round(pct(fts_wr_ms, 99), 2),
            "read_p50_ms": round(pct(fts_read_ms, 50), 2),
            "read_p99_ms": round(pct(fts_read_ms, 99), 2),
            "delete_ms": round(fts_del_ms, 2),
            "disk_mb": round(fts_mb, 2),
        },
        "chrono_lsm_py": {
            "ingest_docs_s": round(n_docs / cl_ingest_s, 0),
            "write_read_exact_p50_ms": round(pct(cl_wr_exact_ms, 50), 2),
            "write_read_exact_p99_ms": round(pct(cl_wr_exact_ms, 99), 2),
            "write_read_pruned_p99_ms": round(pct(cl_wr_pruned_ms, 99), 2),
            "read_exact_p50_ms": round(pct(cl_read_exact_ms, 50), 2),
            "read_pruned_p50_ms": round(pct(cl_read_pruned_ms, 50), 2),
            "delete_ms": round(cl_del_ms, 2),
            "cold_disk_mb": round(cl_mb, 2),
            "est_idx_mem_mb": round(est_idx_mb, 2),
            "total_cold_plus_idx_mb": round(cl_mb + est_idx_mb, 2),
        },
        "memhub_static": {
            "write_read_p99_ms": mh_wr_p99,
            "read_p50_ms": mh_read_p50,
        },
    }


def main() -> None:
    results = []
    for n in (1000, 10000, 50000, 100000):
        res = run_scale(n, n_ops=25 if n >= 50000 else 30)
        results.append(res)
        print(json.dumps(res))
    out = ROOT / "bench" / "sqlite_fts5_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
