"""Isolated subprocess Peak RSS measurement: ChronoLSM vs SQLite 3.51 FTS5 (10K / 50K / 100K).

Runs each (engine, n_docs) pair in a fresh Python subprocess so ru_maxrss reflects
true uncontaminated peak resident memory (bytes), fixing WorkBuddy's footprint critique.
"""
from __future__ import annotations

import json
import random
import resource
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOCAB = [
    "account", "billing", "invoice", "refund", "budget", "campaign", "region",
    "shanghai", "beijing", "tokyo", "latency", "timeout", "policy", "quota",
    "model", "qwen", "deepseek", "token", "memory", "version", "expire", "update",
    "customer", "ticket", "resolved", "pending", "alert", "discount", "tier", "vip",
]


def _worker(engine: str, n_docs: int) -> dict:
    sys.path.insert(0, str(ROOT))
    rng = random.Random(42 + n_docs)
    docs = [f"session_{i % 500} entity_{i % 200} " + " ".join(rng.choices(VOCAB, k=18)) for i in range(n_docs)]
    base_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)

    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "db"
        d.mkdir()
        if engine == "sqlite_fts5":
            conn = sqlite3.connect(str(d / "mem.db"))
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("CREATE TABLE docs (id INTEGER PRIMARY KEY, entity TEXT, content TEXT);")
            conn.execute("CREATE VIRTUAL TABLE docs_fts USING fts5(content, content='docs', content_rowid='id');")
            conn.execute(
                "CREATE TRIGGER docs_ai AFTER INSERT ON docs BEGIN "
                "INSERT INTO docs_fts(rowid, content) VALUES (new.id, new.content); END;"
            )
            conn.executemany(
                "INSERT INTO docs (id, entity, content) VALUES (?, ?, ?)",
                [(i + 1, f"e_{i}", txt) for i, txt in enumerate(docs)],
            )
            conn.commit()
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            disk_mb = sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) / (1024 * 1024)
            conn.close()
        else:
            from chrono_lsm.engine import ChronoLSMStore

            with ChronoLSMStore(memtable_limit=512, l0_compact_threshold=16, cold_page_size=64, data_dir=d) as s:
                for i, txt in enumerate(docs):
                    s.write("t1", f"e_{i}", txt, valid_from=float(i), tx_time=float(i))
                s.checkpoint()
                s.compact()
                disk_mb = sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) / (1024 * 1024)

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    return {
        "engine": engine,
        "n_docs": n_docs,
        "base_rss_mb": round(base_rss_mb, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "disk_mb_checkpointed": round(disk_mb, 2),
    }


def main() -> None:
    if len(sys.argv) == 3:
        print(json.dumps(_worker(sys.argv[1], int(sys.argv[2]))))
        return
    rows = []
    for n in (10000, 50000, 100000):
        for eng in ("sqlite_fts5", "chrono_lsm"):
            out = subprocess.check_output([sys.executable, __file__, eng, str(n)], text=True).strip()
            row = json.loads(out)
            rows.append(row)
            print(out)
    (ROOT / "bench" / "rss_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
