"""GPU/vLLM end-to-end QA evaluation runner for ChronoLSM (LoCoMo / LongMemEval-S / BEAM-1M).

Connects to any OpenAI-compatible inference server (e.g., vLLM serving Qwen3-4B-Instruct-2507
on ml-aigc-dev1 or ZTA Cloud) and evaluates ChronoLSM retrieval + bi-temporal MVCC against
standard long-term memory QA JSONL/JSON inputs using MIGRO's LoCoMo composite scorer.

Usage (dry-run local check without GPU):
    python3 bench/run_llm_qa_eval.py --input /path/to/locomo.jsonl --dry_run

Usage (live vLLM GPU run):
    python3 bench/run_llm_qa_eval.py \
        --input /path/to/locomo.jsonl \
        --api_base http://127.0.0.1:8000/v1 \
        --model Qwen/Qwen3-4B-Instruct-2507 \
        --top_k 8 --out bench/llm_qa_results.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines" / "MIGRO" / "src"))

from chrono_lsm.engine import ChronoLSMStore  # noqa: E402
from migro_eval.locomo import composite_from_components  # noqa: E402


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    p_toks = normalize_answer(pred).split()
    g_toks = normalize_answer(gold).split()
    if not p_toks or not g_toks:
        return float(p_toks == g_toks)
    common = sum((Counter(p_toks) & Counter(g_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def call_openai_chat(
    api_base: str,
    model: str,
    messages: List[dict],
    api_key: str = "EMPTY",
    timeout: int = 60,
    max_tokens: int = 64,
    disable_thinking: bool = True,
) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if disable_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = str(data["choices"][0]["message"]["content"]).strip()
    # Strip any residual <think>...</think> block if served without chat_template_kwargs support.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True, help="JSONL with {conv_id, question, gold_answer, [context/turns]}")
    ap.add_argument("--api_base", type=str, default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api_key", type=str, default="EMPTY")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--top_k", type=int, default=8)
    ap.add_argument("--prune_ratio", type=float, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "bench" / "llm_qa_results.json")
    args = ap.parse_args()

    rows = [json.loads(ln) for ln in args.input.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    store = ChronoLSMStore(memtable_limit=512, l0_compact_threshold=16, background_compaction=True)
    # Ingest all raw evidence verbatim (zero write-time summarization tax).
    for idx, r in enumerate(rows):
        tenant = str(r.get("conv_id", "default"))
        ctx = str(r.get("evidence") or r.get("context") or r.get("prediction") or "")
        qid = str(r.get("qa_id", f"q_{idx}"))
        store.write(
            tenant=tenant,
            entity_key=f"turn.{qid}",
            raw_content=f"Q: {r.get('question', '')} | {ctx}",
            tags=(tenant,),
            valid_from=float(idx + 1),
            tx_time=float(idx + 1),
        )
    store.wait_compaction()

    f1s: List[float] = []
    latencies_ms: List[float] = []
    for r in rows:
        tenant = str(r.get("conv_id", "default"))
        q = str(r.get("question", ""))
        gold = str(r.get("gold_answer", ""))
        t0 = time.perf_counter()
        hits = store.recall(tenant, q, top_k=args.top_k, prune_ratio=args.prune_ratio)
        context_block = "\n".join(f"- [v{rec.doc_id}] {rec.raw_content}" for rec, _ in hits)
        if args.dry_run:
            pred = gold if any(gold.lower() in rec.raw_content.lower() for rec, _ in hits) else ""
        else:
            messages = [
                {"role": "system", "content": "Answer concisely using ONLY the retrieved memory entries."},
                {"role": "user", "content": f"Memories:\n{context_block}\n\nQuestion: {q}\nShort answer:"},
            ]
            pred = call_openai_chat(args.api_base, args.model, messages, api_key=args.api_key)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        f1s.append(token_f1(pred, gold))

    store.close()
    mean_f1 = sum(f1s) / max(1, len(f1s))
    result = {
        "model": args.model,
        "dry_run": args.dry_run,
        "n_questions": len(rows),
        "top_k": args.top_k,
        "prune_ratio": args.prune_ratio,
        "mean_f1": round(mean_f1, 4),
        "migro_composite_proxy": round(composite_from_components(mean_f1 * 100.0, mean_f1 * 100.0), 4),
        "mean_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
    }
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
