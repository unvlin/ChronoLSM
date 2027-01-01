"""Official LongMemEval-S (500 questions, ~115K tokens/history) benchmark for ChronoLSM.

Ingests each question's `haystack_sessions` verbatim into ChronoLSM (zero write-time
LLM calls), measures real per-history compressed storage MB, session-level Evidence Recall@K,
retrieval latency, and end-to-end QA accuracy via a local OpenAI/vLLM endpoint.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if (ROOT.parent / "chrono_lsm").exists():
    sys.path.insert(0, str(ROOT.parent))

from chrono_lsm.engine import ChronoLSMStore  # noqa: E402


def normalize_answer(s: str) -> str:
    s = str(s).lower()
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


def call_vllm(api_base: str, model: str, messages: List[dict], max_tokens: int = 128, timeout: int = 90) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    body = {"model": model, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens}
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"]).strip()


def judge_answer(api_base: str, model: str, q: str, gold: str, pred: str, qtype: str) -> bool:
    if qtype.endswith("_abs"):
        low = pred.lower()
        return any(
            m in low
            for m in ("do not have", "don't have", "not mention", "no information", "cannot", "never mention", "didn't mention", "not provide")
        )
    # Fast exact/substring check first
    ng, np = normalize_answer(gold), normalize_answer(pred)
    if ng and (ng == np or ng in np):
        return True
    messages = [
        {
            "role": "system",
            "content": (
                "You evaluate whether a candidate answer is factually correct compared to a reference answer. "
                "Reply with ONLY 'YES' or 'NO'."
            ),
        },
        {
            "role": "user",
            "content": f"Question: {q}\nReference Answer: {gold}\nCandidate Answer: {pred}\nCorrect?",
        },
    ]
    verdict = call_vllm(api_base, model, messages, max_tokens=8).upper()
    return verdict.startswith("YES")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "longmemeval_s_cleaned.json")
    ap.add_argument("--api_base", type=str, default="http://127.0.0.1:18412/v1")
    ap.add_argument("--model", type=str, default="Qwen2.5-7B-Instruct")
    ap.add_argument("--top_k", type=int, default=8)
    ap.add_argument("--max_session_chars", type=int, default=2800)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--retrieval_only", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "bench" / "longmemeval_s_results.json")
    args = ap.parse_args()

    data = json.loads(args.data.read_text(encoding="utf-8"))
    if args.limit > 0:
        data = data[: args.limit]

    prepared: List[Tuple[dict, str, float]] = []
    ev_hits = 0
    ev_total = 0
    ingest_ms_list = []
    recall_ms_list = []
    raw_mb_list = []
    comp_mb_list = []

    for qi, item in enumerate(data):
        qid = str(item.get("question_id", f"q_{qi}"))
        q = str(item["question"])
        sessions = item.get("haystack_sessions", [])
        s_ids = item.get("haystack_session_ids", [f"s_{i}" for i in range(len(sessions))])
        s_dates = item.get("haystack_dates", [""] * len(sessions))
        gold_sids = {str(x) for x in item.get("answer_session_ids", []) if x}

        store = ChronoLSMStore(memtable_limit=128, l0_compact_threshold=16, cold_page_size=32)
        t0 = time.perf_counter()
        for si, (sid, dt, turns) in enumerate(zip(s_ids, s_dates, sessions)):
            body = "\n".join(f"{t.get('role', '')}: {t.get('content', '')}" for t in turns)
            full = f"[{dt}] {body}"
            store.write(
                tenant="u",
                entity_key=str(sid),
                raw_content=full,
                tags=(str(sid),),
                valid_from=float(si + 1),
                tx_time=float(si + 1),
                auto_supersede_active=False,
            )
        ingest_ms_list.append((time.perf_counter() - t0) * 1000.0)
        store._cold_store.flush_all()
        st = store.stats()
        raw_mb_list.append(st["cold_raw_bytes"] / (1024 * 1024))
        comp_mb_list.append(st["cold_compressed_bytes"] / (1024 * 1024))

        t1 = time.perf_counter()
        hits = store.recall("u", q, top_k=args.top_k)
        recall_ms_list.append((time.perf_counter() - t1) * 1000.0)
        hit_sids = {r.entity_key for r, _ in hits}
        if gold_sids:
            ev_total += 1
            if gold_sids & hit_sids:
                ev_hits += 1

        ordered = sorted(hits, key=lambda pair: pair[0].valid_from)
        ctx = "\n\n".join(rec.raw_content[: args.max_session_chars] for rec, _ in ordered)
        prepared.append((item, ctx, len(hit_sids & gold_sids) / max(1, len(gold_sids))))

    recall_ms_list.sort()
    ingest_ms_list.sort()
    summary: Dict[str, object] = {
        "n_questions": len(data),
        "top_k": args.top_k,
        "session_evidence_recall_at_k": round(ev_hits / max(1, ev_total), 4),
        "avg_raw_mb_per_history": round(sum(raw_mb_list) / max(1, len(raw_mb_list)), 3),
        "avg_comp_mb_per_history": round(sum(comp_mb_list) / max(1, len(comp_mb_list)), 3),
        "compression_ratio": round(sum(raw_mb_list) / max(1e-9, sum(comp_mb_list)), 2),
        "ingest_p50_ms": round(ingest_ms_list[len(ingest_ms_list) // 2], 2),
        "recall_p50_ms": round(recall_ms_list[len(recall_ms_list) // 2], 3),
        "recall_p99_ms": round(recall_ms_list[min(len(recall_ms_list) - 1, int(0.99 * len(recall_ms_list)))], 3),
    }

    if not args.retrieval_only:
        t_qa = time.perf_counter()

        def _solve(entry: Tuple[dict, str, float]) -> Tuple[str, bool, float]:
            item, ctx, _ = entry
            q = str(item["question"])
            gold = str(item["answer"])
            qtype = str(item.get("question_type", "unknown"))
            qdate = str(item.get("question_date", ""))
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You answer questions strictly based on the retrieved past conversation sessions. "
                        "Be concise and accurate. If the information is not present in the sessions, say you do not have that information."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Current date: {qdate}\n\nSessions:\n{ctx}\n\nQuestion: {q}\nAnswer:",
                },
            ]
            pred = call_vllm(args.api_base, args.model, messages, max_tokens=128)
            ok = judge_answer(args.api_base, args.model, q, gold, pred, qtype)
            return qtype, ok, token_f1(pred, gold)

        by_type: Dict[str, List[float]] = defaultdict(list)
        all_ok: List[float] = []
        all_f1: List[float] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            for qtype, ok, f1 in ex.map(_solve, prepared):
                v = 1.0 if ok else 0.0
                by_type[qtype].append(v)
                all_ok.append(v)
                all_f1.append(f1)

        summary.update(
            {
                "model": args.model,
                "judge": f"self_local_{args.model}",
                "qa_wall_sec": round(time.perf_counter() - t_qa, 1),
                "accuracy_pct": round((sum(all_ok) / max(1, len(all_ok))) * 100.0, 2),
                "mean_f1_pct": round((sum(all_f1) / max(1, len(all_f1))) * 100.0, 2),
                "per_type_accuracy_pct": {
                    k: round((sum(v) / len(v)) * 100.0, 2) for k, v in sorted(by_type.items())
                },
            }
        )

    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
