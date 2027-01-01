"""Official LoCoMo (10 convs, 5,882 turns, 1,986 QA) Hybrid BM25 + Dense RRF benchmark.

Stage 1: Encodes all 5,882 raw turns + 1,986 queries using local Qwen3-Embedding-0.6B
         and immediately releases GPU VRAM.
Stage 2: Inserts raw text + embeddings into ChronoLSMStore (zero write-time LLM calls!),
         measures Evidence Recall@K jump over pure BM25 (0.6478), and calls local vLLM
         (Qwen2.5-3B-Instruct or Qwen2.5-7B-Instruct) with ChronoLSM recall_hybrid (RRF).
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
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if (ROOT.parent / "chrono_lsm").exists():
    sys.path.insert(0, str(ROOT.parent))
if (ROOT.parent / "baselines" / "MIGRO" / "src").exists():
    sys.path.insert(0, str(ROOT.parent / "baselines" / "MIGRO" / "src"))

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


def encode_texts(model_path: str, texts: List[str], batch_size: int = 128, max_len: int = 512) -> List[List[float]]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).cuda().eval()

    out: List[List[float]] = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tok(
                batch,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to("cuda")
            hidden = model(**enc).last_hidden_state
            # With padding_side="left", the final non-pad token is always at index -1.
            pooled = hidden[:, -1]
            normed = F.normalize(pooled.float(), p=2, dim=-1)
            out.extend(normed.cpu().tolist())

    del model, tok
    torch.cuda.empty_cache()
    return out


def call_vllm(api_base: str, model: str, messages: List[dict], max_tokens: int = 48, timeout: int = 60) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"]).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["encode", "eval"], required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--emb_cache", type=Path, required=True)
    ap.add_argument("--emb_model", type=str, default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--api_base", type=str, default="http://127.0.0.1:18410/v1")
    ap.add_argument("--model", type=str, default="Qwen2.5-3B-Instruct")
    ap.add_argument("--top_k", type=int, default=16)
    ap.add_argument("--window", type=int, default=1, help="Expand each retrieved turn by +/- N adjacent turns.")
    ap.add_argument("--gate_thr", type=float, default=None, help="Label-free top1 dense cosine threshold to gate +/- window expansion.")
    ap.add_argument("--dense_weight", type=float, default=1.2)
    ap.add_argument("--lexical_weight", type=float, default=1.0)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--out", type=Path, default=Path("locomo_hybrid_results.json"))
    args = ap.parse_args()

    data = json.loads(args.data.read_text(encoding="utf-8"))
    turn_texts: List[str] = []
    turn_meta: List[Tuple[str, str, str, float, int]] = []
    qa_list: List[Tuple[str, dict]] = []
    query_texts: List[str] = []

    for ci, entry in enumerate(data):
        tenant = f"conv_{ci}"
        for s_num, dt, turns in extract_sessions(entry["conversation"]):
            for ti, turn in enumerate(turns):
                dia_id = str(turn.get("dia_id", f"D{s_num}:{ti+1}"))
                speaker = str(turn.get("speaker", ""))
                text = str(turn.get("text", ""))
                blip = turn.get("blip_caption")
                full = f"[{dt}] {speaker}: {text}" + (f" [Image: {blip}]" if blip else "")
                turn_texts.append(full)
                turn_meta.append((tenant, dia_id, speaker, float(s_num * 1000 + ti), s_num))
        for qa in entry["qa"]:
            qa_list.append((tenant, qa))
            query_texts.append(
                "Instruct: Given a question about a past conversation, retrieve the relevant dialogue turn.\n"
                f"Query: {qa['question']}"
            )

    if args.mode == "encode":
        import torch

        t0 = time.perf_counter()
        print(f"Encoding {len(turn_texts)} turns + {len(query_texts)} queries...", flush=True)
        t_embs = encode_texts(args.emb_model, turn_texts, batch_size=128)
        q_embs = encode_texts(args.emb_model, query_texts, batch_size=128)
        torch.save(
            {
                "turn_embs": torch.tensor(t_embs, dtype=torch.bfloat16),
                "query_embs": torch.tensor(q_embs, dtype=torch.bfloat16),
            },
            str(args.emb_cache),
        )
        mb = args.emb_cache.stat().st_size / (1024 * 1024)
        print(f"Saved {args.emb_cache} ({mb:.2f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)
        return

    import torch

    cache = torch.load(str(args.emb_cache), map_location="cpu")
    turn_embs = cache["turn_embs"].float().tolist()
    query_embs = cache["query_embs"].float().tolist()
    dim = len(turn_embs[0])

    with tempfile.TemporaryDirectory() as td:
        store = ChronoLSMStore(
            memtable_limit=512,
            l0_compact_threshold=16,
            cold_page_size=64,
            data_dir=Path(td) / "db",
            background_compaction=True,
        )
        t_ing = time.perf_counter()
        # Keep (tenant, session_idx) ordered list of (dia_id, ts, raw_content) for O(1) +/- window expansion.
        session_turns: Dict[Tuple[str, int], List[Tuple[str, float, str]]] = {}
        turn_loc: Dict[Tuple[str, str], Tuple[int, int]] = {}
        for (tenant, dia_id, speaker, ts, s_num), full, emb in zip(turn_meta, turn_texts, turn_embs):
            store.write(
                tenant=tenant,
                entity_key=f"dia.{dia_id}",
                raw_content=full,
                tags=(dia_id, speaker, f"s{s_num}"),
                valid_from=ts,
                tx_time=ts,
                auto_supersede_active=False,
                embedding=emb,
            )
            lst = session_turns.setdefault((tenant, s_num), [])
            turn_loc[(tenant, dia_id)] = (s_num, len(lst))
            lst.append((dia_id, ts, full))
        store.checkpoint()
        store.wait_compaction()
        ingest_ms = (time.perf_counter() - t_ing) * 1000.0
        st = store.stats()

        ev_hits = 0
        ev_total = 0
        r_lats = []
        prepared = []
        expanded_count = 0
        for (tenant, qa), q_emb in zip(qa_list, query_embs):
            q = str(qa["question"])
            t0 = time.perf_counter()
            hits = store.recall_hybrid(
                tenant,
                q,
                query_embedding=q_emb,
                top_k=args.top_k,
                lexical_weight=args.lexical_weight,
                dense_weight=args.dense_weight,
            )
            # Optional label-free adaptive window gate (Memory-Tax aware).
            use_window = args.window
            if args.window > 0 and args.gate_thr is not None:
                top_dense = store.recall_dense(tenant, q_emb, top_k=1)
                top1_sim = top_dense[0][1] if top_dense else 0.0
                if top1_sim < args.gate_thr:
                    use_window = 0
                else:
                    expanded_count += 1
            elif args.window > 0:
                expanded_count += 1

            expanded: Dict[str, Tuple[float, str]] = {}
            for rec, _ in hits:
                dia_id = rec.entity_key.replace("dia.", "")
                if use_window <= 0 or (tenant, dia_id) not in turn_loc:
                    expanded[dia_id] = (rec.valid_from, rec.raw_content)
                    continue
                s_num, pos = turn_loc[(tenant, dia_id)]
                lst = session_turns[(tenant, s_num)]
                lo = max(0, pos - use_window)
                hi = min(len(lst), pos + use_window + 1)
                for d_id, ts, txt in lst[lo:hi]:
                    expanded[d_id] = (ts, txt)
            r_lats.append((time.perf_counter() - t0) * 1000.0)
            hit_dia = set(expanded.keys())
            gold_ev = [str(e) for e in qa.get("evidence", []) if e]
            if gold_ev:
                ev_total += 1
                if any(e in hit_dia for e in gold_ev):
                    ev_hits += 1
            ordered = sorted(expanded.values(), key=lambda pair: pair[0])
            ctx = "\n".join(f"- {txt}" for _, txt in ordered)
            prepared.append((qa, ctx))
        store.close()

    r_lats.sort()
    t_qa = time.perf_counter()

    def _solve(item: Tuple[dict, str]) -> Tuple[int, float]:
        qa, ctx = item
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
            return cat, 1.0 if is_abstention(pred) else 0.0
        return cat, token_f1(pred, str(qa.get("answer", "")))

    cat_scores: Dict[int, List[float]] = {1: [], 2: [], 3: [], 4: [], 5: []}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for cat, sc in ex.map(_solve, prepared):
            cat_scores[cat].append(sc)
    qa_wall_s = time.perf_counter() - t_qa

    main_scores = cat_scores[1] + cat_scores[2] + cat_scores[3] + cat_scores[4]
    main_f1 = (sum(main_scores) / max(1, len(main_scores))) * 100.0
    cat5_acc = (sum(cat_scores[5]) / max(1, len(cat_scores[5]))) * 100.0
    comp = composite_from_components(main_f1, cat5_acc)
    int8_vec_mb = (len(turn_embs) * dim) / (1024 * 1024)
    text_mb = st["cold_compressed_bytes"] / (1024 * 1024)

    summary = {
        "mode": "hybrid_bm25_dense_rrf",
        "emb_model": "Qwen3-Embedding-0.6B",
        "qa_model": args.model,
        "n_questions": len(qa_list),
        "top_k": args.top_k,
        "window": args.window,
        "gate_thr": args.gate_thr,
        "window_expand_rate": round(expanded_count / max(1, len(qa_list)), 4),
        "lexical_weight": args.lexical_weight,
        "dense_weight": args.dense_weight,
        "ingest_total_ms": round(ingest_ms, 2),
        "text_cold_mb_10_states": round(text_mb, 3),
        "vec_int8_mb_10_states": round(int8_vec_mb, 3),
        "total_hybrid_mb_10_states": round(text_mb + int8_vec_mb, 3),
        "evidence_recall_at_k": round(ev_hits / max(1, ev_total), 4),
        "recall_p50_ms": round(r_lats[len(r_lats) // 2], 3),
        "recall_p99_ms": round(r_lats[min(len(r_lats) - 1, int(0.99 * len(r_lats)))], 3),
        "qa_wall_sec": round(qa_wall_s, 1),
        "main_f1_cat1_4": round(main_f1, 2),
        "cat5_abstention_acc": round(cat5_acc, 2),
        "migro_composite_score": round(comp, 2),
        "per_category_mean": {
            str(c): round((sum(v) / max(1, len(v))) * 100.0, 2) for c, v in cat_scores.items()
        },
    }
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
