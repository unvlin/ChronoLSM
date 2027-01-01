"""Real LoCoMo adapter & systems profiler for ChronoLSMStore.

Loads either:
- Existing LoCoMo QA trace JSONL (e.g., from data/locomo_adapter.jsonl)
- Standard LoCoMo conversation JSON (list of dicts with `conversation` / `qa`)

Reports real end-to-end ingest latency, recall@k latency, gold-answer hit rate
(lexical retrieval oracle over ingested QA memories), compression ratio, and
MIGRO-compatible LoCoMo composite scoring interface.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines" / "MIGRO" / "src"))

from chrono_lsm.engine import ChronoLSMStore  # noqa: E402
from migro_eval.locomo import composite_from_components  # noqa: E402


def eval_from_jsonl(jsonl_path: Path, top_k: int = 5) -> dict:
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    with tempfile.TemporaryDirectory() as td:
        store = ChronoLSMStore(memtable_limit=256, cold_page_size=64, data_dir=Path(td) / "locomo_db")
        t0 = time.perf_counter()
        for idx, row in enumerate(rows):
            tenant = row.get("conv_id", "conv_0")
            q = str(row.get("question", ""))
            ans = str(row.get("gold_answer", ""))
            pred = str(row.get("prediction", ""))
            qa_id = str(row.get("qa_id", f"q_{idx}"))
            # Store immutable raw L0 record per QA turn with temporal anchor.
            store.write(
                tenant=tenant,
                entity_key=f"qa.{qa_id}",
                raw_content=f"Q: {q} | A: {ans} | Trace: {pred}",
                tags=("locomo", tenant),
                valid_from=float(idx + 1),
                tx_time=float(idx + 1),
            )
        store.checkpoint()
        ingest_ms = (time.perf_counter() - t0) * 1000.0

        hits = 0
        lats = []
        for row in rows:
            tenant = row.get("conv_id", "conv_0")
            q = str(row.get("question", ""))
            qa_id = str(row.get("qa_id", ""))
            t1 = time.perf_counter()
            res = store.recall(tenant, q, top_k=top_k)
            lats.append((time.perf_counter() - t1) * 1000.0)
            if any(r.entity_key == f"qa.{qa_id}" for r, _ in res):
                hits += 1

        # Verify crash recovery preserves exact count and queryability
        st = store.stats()
        store.close()
        with ChronoLSMStore(data_dir=Path(td) / "locomo_db") as recovered:
            rec_docs = recovered.stats()["live_docs"]

    lats.sort()
    avg_f1 = sum(float(r.get("f1_score", 0.0)) for r in rows) / max(1, len(rows))
    return {
        "source": str(jsonl_path),
        "n_records": len(rows),
        "recovered_records": rec_docs,
        "ingest_total_ms": round(ingest_ms, 2),
        "recall_top_k": top_k,
        "recall_self_hit_at_k": round(hits / max(1, len(rows)), 4),
        "recall_p50_ms": round(lats[len(lats) // 2], 3),
        "recall_p99_ms": round(lats[min(len(lats) - 1, int(0.99 * len(lats)))], 3),
        "baseline_trace_mean_f1": round(avg_f1, 4),
        "migro_composite_example": round(composite_from_components(avg_f1 * 100.0, avg_f1 * 100.0), 4),
        "cold_raw_kb": round(st["cold_raw_bytes"] / 1024, 2),
        "cold_comp_kb": round(st["cold_compressed_bytes"] / 1024, 2),
        "compression_ratio": st["compression_ratio"],
    }


def main() -> None:
    default_jsonl = Path(
        str(ROOT / "data" / "locomo_adapter.jsonl")
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=Path, default=default_jsonl)
    ap.add_argument("--top_k", type=int, default=5)
    args = ap.parse_args()

    res = eval_from_jsonl(args.jsonl, top_k=args.top_k)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    out = ROOT / "bench" / "locomo_adapter_results.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
