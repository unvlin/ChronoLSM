"""Full official LoCoMo (10 conversations, 5,882 turns, 1,986 QA pairs) benchmark for ChronoLSM.

Computes:
1. Real compressed private storage size across all 10 conversations (MB, directly comparable
   to MIGRO storage_summary.csv: MIGRO 1.12 MB, TiMem 10.85 MB, Mem0 160.67 MB).
2. Deterministic turn-level Evidence Recall@K (using gold `evidence` dia_ids).
3. End-to-end LLM QA score (concurrent OpenAI/vLLM calls with Qwen3 thinking disabled):
   - Categories 1-4 standard token-F1
   - Category 5 adversarial abstention accuracy
   - MIGRO-compatible composite score (`composite_from_components`)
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
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines" / "MIGRO" / "src"))

from chrono_lsm.engine import ChronoLSMStore  # noqa: E402
from migro_eval.locomo import composite_from_components  # noqa: E402

ABSTENTION_MARKERS = (
    "no information",
    "not mentioned",
    "not specified",
    "not stated",
    "cannot be determined",
    "unknown",
    "does not mention",
    "doesn't mention",
    "no record",
    "unanswerable",
)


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


def is_abstention(pred: str) -> bool:
    low = pred.lower()
    return any(m in low for m in ABSTENTION_MARKERS)


def call_vllm(
    api_base: str,
    model: str,
    messages: List[dict],
    max_tokens: int = 48,
    timeout: int = 60,
) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = str(data["choices"][0]["message"]["content"]).strip()
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def extract_sessions(conv: dict) -> List[Tuple[int, str, List[dict]]]:
    sessions = []
    for k, v in conv.items():
        m = re.fullmatch(r"session_(\d+)", k)
        if m and isinstance(v, list):
            s_num = int(m.group(1))
            dt = str(conv.get(f"session_{s_num}_date_time", ""))
            sessions.append((s_num, dt, v))
    sessions.sort(key=lambda x: x[0])
    return sessions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "locomo10.json")
    ap.add_argument("--api_base", type=str, default="http://127.0.0.1:18407/v1")
    ap.add_argument("--model", type=str, default="Qwen3-4B")
    ap.add_argument("--top_k", type=int, default=12)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--retrieval_only", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "bench" / "locomo_full_results.json")
    args = ap.parse_args()

    data = json.loads(args.data.read_text(encoding="utf-8"))

    # Ingest all 10 conversations verbatim into ChronoLSM (disk-persisted compressed pages).
    all_jobs: List[Tuple[str, dict, str]] = []
    with tempfile.TemporaryDirectory() as td:
        store = ChronoLSMStore(
            memtable_limit=512,
            l0_compact_threshold=16,
            cold_page_size=64,
            data_dir=Path(td) / "locomo10_db",
            background_compaction=True,
        )
        t_ing = time.perf_counter()
        total_turns = 0
        for ci, entry in enumerate(data):
            tenant = f"conv_{ci}"
            sessions = extract_sessions(entry["conversation"])
            for s_num, dt, turns in sessions:
                for ti, turn in enumerate(turns):
                    dia_id = str(turn.get("dia_id", f"D{s_num}:{ti+1}"))
                    speaker = str(turn.get("speaker", ""))
                    text = str(turn.get("text", ""))
                    blip = turn.get("blip_caption")
                    full = f"[{dt}] {speaker}: {text}" + (f" [Image: {blip}]" if blip else "")
                    ts = float(s_num * 1000 + ti)
                    store.write(
                        tenant=tenant,
                        entity_key=f"dia.{dia_id}",
                        raw_content=full,
                        tags=(dia_id, speaker, f"s{s_num}"),
                        valid_from=ts,
                        tx_time=ts,
                        auto_supersede_active=False,
                    )
                    total_turns += 1
            for qa in entry["qa"]:
                all_jobs.append((tenant, qa, f"conv_{ci}"))
        store.checkpoint()
        store.wait_compaction()
        ingest_ms = (time.perf_counter() - t_ing) * 1000.0
        st = store.stats()
        disk_bytes = sum(p.stat().st_size for p in (Path(td) / "locomo10_db").rglob("*") if p.is_file())

        if args.limit > 0:
            all_jobs = all_jobs[: args.limit]

        # Deterministic retrieval pass + Evidence Recall@K
        ev_hits = 0
        ev_total = 0
        prepared: List[Tuple[dict, List[str], str]] = []
        r_lats = []
        for tenant, qa, _ in all_jobs:
            q = str(qa["question"])
            t0 = time.perf_counter()
            hits = store.recall(tenant, q, top_k=args.top_k)
            r_lats.append((time.perf_counter() - t0) * 1000.0)
            hit_dia = {r.entity_key.replace("dia.", "") for r, _ in hits}
            gold_ev = [str(e) for e in qa.get("evidence", []) if e]
            if gold_ev:
                ev_total += 1
                if any(e in hit_dia for e in gold_ev):
                    ev_hits += 1
            # Sort retrieved evidence chronologically to preserve temporal order!
            ordered = sorted(hits, key=lambda pair: pair[0].valid_from)
            ctx = "\n".join(f"- {rec.raw_content}" for rec, _ in ordered)
            prepared.append((qa, list(hit_dia), ctx))

        store.close()

    r_lats.sort()
    summary: Dict[str, object] = {
        "n_convs": len(data),
        "total_turns": total_turns,
        "n_questions": len(all_jobs),
        "top_k": args.top_k,
        "ingest_total_ms": round(ingest_ms, 2),
        "cold_raw_mb": round(st["cold_raw_bytes"] / (1024 * 1024), 3),
        "cold_comp_mb_10_states": round(st["cold_compressed_bytes"] / (1024 * 1024), 3),
        "disk_mb_10_states": round(disk_bytes / (1024 * 1024), 3),
        "compression_ratio": st["compression_ratio"],
        "evidence_recall_at_k": round(ev_hits / max(1, ev_total), 4),
        "recall_p50_ms": round(r_lats[len(r_lats) // 2], 3),
        "recall_p99_ms": round(r_lats[min(len(r_lats) - 1, int(0.99 * len(r_lats)))], 3),
    }

    if not args.retrieval_only:
        t_qa = time.perf_counter()

        def _solve(item: Tuple[dict, List[str], str]) -> Tuple[int, float, str]:
            qa, _, ctx = item
            cat = int(qa["category"])
            q = str(qa["question"])
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You answer questions using ONLY the retrieved conversation snippets. "
                        "Give a short, direct answer (a few words or a date). "
                        "If the snippets do not contain enough information, reply exactly: No information mentioned."
                    ),
                },
                {"role": "user", "content": f"Conversation snippets:\n{ctx}\n\nQuestion: {q}\nShort answer:"},
            ]
            pred = call_vllm(args.api_base, args.model, messages, max_tokens=48)
            if cat == 5:
                return cat, 1.0 if is_abstention(pred) else 0.0, pred
            return cat, token_f1(pred, str(qa.get("answer", ""))), pred

        cat_scores: Dict[int, List[float]] = {1: [], 2: [], 3: [], 4: [], 5: []}
        samples: List[dict] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            for (qa, _, _), (cat, sc, pred) in zip(prepared, ex.map(_solve, prepared)):
                cat_scores[cat].append(sc)
                if len(samples) < 5:
                    samples.append(
                        {"cat": cat, "q": qa["question"], "gold": qa.get("answer", "<ADV>"), "pred": pred, "score": round(sc, 3)}
                    )

        qa_wall_s = time.perf_counter() - t_qa
        main_scores = cat_scores[1] + cat_scores[2] + cat_scores[3] + cat_scores[4]
        main_f1 = (sum(main_scores) / max(1, len(main_scores))) * 100.0
        cat5_acc = (sum(cat_scores[5]) / max(1, len(cat_scores[5]))) * 100.0
        comp = composite_from_components(main_f1, cat5_acc)
        summary.update(
            {
                "model": args.model,
                "qa_wall_sec": round(qa_wall_s, 1),
                "main_f1_cat1_4": round(main_f1, 2),
                "cat5_abstention_acc": round(cat5_acc, 2),
                "migro_composite_score": round(comp, 2),
                "per_category_mean": {
                    str(c): round((sum(v) / max(1, len(v))) * 100.0, 2) for c, v in cat_scores.items()
                },
                "samples": samples,
            }
        )

    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
