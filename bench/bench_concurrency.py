"""Reproducible multi-threaded R/W stress benchmark: ChronoLSM_sync vs ChronoLSM_bg vs lazy memhub.

Fixes WorkBuddy review items:
- Archives BOTH ChronoLSM_sync and ChronoLSM_bg in concurrency_results.json.
- Uses memtable_limit=32, l0_compact_threshold=4 so L0->L1 compaction ACTUALLY triggers
  during the concurrent measurement phase (and logs compactions_during_run).
- Models memhub's real lazy rebuild on read after generation bump (not rebuild inside write lock).
- Reports read_p99_ms alongside read_p50_ms and write_p99_ms.
"""
from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
import threading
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
]


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[max(0, min(len(s) - 1, int(math.ceil(p / 100.0 * len(s))) - 1))]


def run_chrono(
    n_init: int,
    n_writers: int,
    n_readers: int,
    ops_per_thread: int,
    background_compaction: bool,
) -> dict:
    rng = random.Random(7)
    store = ChronoLSMStore(
        memtable_limit=32,
        l0_compact_threshold=4,
        cold_page_size=64,
        background_compaction=background_compaction,
    )
    for i in range(n_init):
        store.write("t1", f"e_{i}", " ".join(rng.choices(VOCAB, k=16)), valid_from=float(i), tx_time=float(i))
    store.wait_compaction()
    c_before = store.stats()["compactions"]

    r_lat: List[float] = []
    w_lat: List[float] = []
    lock = threading.Lock()

    def writer(wid: int) -> None:
        local_rng = random.Random(100 + wid)
        local_lat: List[float] = []
        for i in range(ops_per_thread):
            txt = " ".join(local_rng.choices(VOCAB, k=16))
            t0 = time.perf_counter()
            store.write("t1", f"w_{wid}_{i}", txt, valid_from=float(n_init + i), tx_time=float(n_init + i))
            local_lat.append((time.perf_counter() - t0) * 1000.0)
        with lock:
            w_lat.extend(local_lat)

    def reader(rid: int) -> None:
        local_rng = random.Random(200 + rid)
        local_lat: List[float] = []
        for _ in range(ops_per_thread):
            q = " ".join(local_rng.choices(VOCAB, k=3))
            t0 = time.perf_counter()
            _ = store.recall("t1", q, top_k=10)
            local_lat.append((time.perf_counter() - t0) * 1000.0)
        with lock:
            r_lat.extend(local_lat)

    t_start = time.perf_counter()
    threads = [threading.Thread(target=writer, args=(w,)) for w in range(n_writers)]
    threads += [threading.Thread(target=reader, args=(r,)) for r in range(n_readers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall_s = time.perf_counter() - t_start
    store.wait_compaction()
    c_after = store.stats()["compactions"]
    store.close()
    total_ops = (n_writers + n_readers) * ops_per_thread
    return {
        "engine": "ChronoLSM_bg" if background_compaction else "ChronoLSM_sync",
        "n_init": n_init,
        "writers": n_writers,
        "readers": n_readers,
        "compactions_during_run": c_after - c_before,
        "throughput_ops_s": round(total_ops / wall_s, 1),
        "write_p50_ms": round(pct(w_lat, 50), 2),
        "write_p99_ms": round(pct(w_lat, 99), 2),
        "read_p50_ms": round(pct(r_lat, 50), 2),
        "read_p99_ms": round(pct(r_lat, 99), 2),
    }


def run_memhub_lazy(n_init: int, n_writers: int, n_readers: int, ops_per_thread: int) -> dict:
    """Mirrors memhub _LexicalCache.get(): writes bump generation, reads lazily rebuild."""
    rng = random.Random(7)
    docs = [" ".join(rng.choices(VOCAB, k=16)) for _ in range(n_init)]
    state = {"idx": LexicalIndex(docs), "gen": 0, "built_gen": 0}
    rw_lock = threading.Lock()
    r_lat: List[float] = []
    w_lat: List[float] = []
    stat_lock = threading.Lock()
    rebuilds = [0]

    def writer(wid: int) -> None:
        local_rng = random.Random(100 + wid)
        local_lat: List[float] = []
        for _ in range(ops_per_thread):
            txt = " ".join(local_rng.choices(VOCAB, k=16))
            t0 = time.perf_counter()
            with rw_lock:
                docs.append(txt)
                state["gen"] += 1
            local_lat.append((time.perf_counter() - t0) * 1000.0)
        with stat_lock:
            w_lat.extend(local_lat)

    def reader(rid: int) -> None:
        local_rng = random.Random(200 + rid)
        local_lat: List[float] = []
        for _ in range(ops_per_thread):
            q = tokenize(" ".join(local_rng.choices(VOCAB, k=3)))
            t0 = time.perf_counter()
            with rw_lock:
                if state["built_gen"] != state["gen"]:
                    state["idx"] = LexicalIndex(docs)
                    state["built_gen"] = state["gen"]
                    rebuilds[0] += 1
                _ = state["idx"].scores(q)
            local_lat.append((time.perf_counter() - t0) * 1000.0)
        with stat_lock:
            r_lat.extend(local_lat)

    t_start = time.perf_counter()
    threads = [threading.Thread(target=writer, args=(w,)) for w in range(n_writers)]
    threads += [threading.Thread(target=reader, args=(r,)) for r in range(n_readers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall_s = time.perf_counter() - t_start
    total_ops = (n_writers + n_readers) * ops_per_thread
    return {
        "engine": "memhub_lazy_rebuild",
        "n_init": n_init,
        "writers": n_writers,
        "readers": n_readers,
        "compactions_during_run": rebuilds[0],
        "throughput_ops_s": round(total_ops / wall_s, 1),
        "write_p50_ms": round(pct(w_lat, 50), 2),
        "write_p99_ms": round(pct(w_lat, 99), 2),
        "read_p50_ms": round(pct(r_lat, 50), 2),
        "read_p99_ms": round(pct(r_lat, 99), 2),
    }


def main() -> None:
    results = []
    for nw, nr in ((1, 4), (4, 8)):
        ops = 40
        sy = run_chrono(10000, nw, nr, ops_per_thread=ops, background_compaction=False)
        bg = run_chrono(10000, nw, nr, ops_per_thread=ops, background_compaction=True)
        mh = run_memhub_lazy(10000, nw, nr, ops_per_thread=ops)
        results.extend([sy, bg, mh])
        print(json.dumps(sy))
        print(json.dumps(bg))
        print(json.dumps(mh))
    out = ROOT / "bench" / "concurrency_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
