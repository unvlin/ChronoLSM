#!/usr/bin/env python3
"""R22 Targeted Durable Reopen Dual-Policy Sentinel & Non-Empty Oracle Verification.

Closes the R21 audit defect where odd-step `retain_agg` erasures were not sampled by
`step % 100 == 0`. Preserves R20 and R21 archives completely untouched.

Protocol:
  - 1,000-cycle durable churn (`n_live=100`, alternating `purge_all` on even steps and
    `retain_agg` on odd steps) with `checkpoint()` and fresh reopen on
    `NativePostingCompactStore`, mirrored in `ExhaustiveBitemporalReference`.
  - Disk-byte + recall sentinel checks:
      * 20 `purge_all` sentinels sampled on even steps (`step % 50 == 0`)
      * 20 `retain_agg` sentinels sampled on odd steps (`step % 50 == 1`)
    Each sentinel token is scanned across raw disk bytes (WAL, manifest, cold pages,
    decompressed `.zlib` blobs) AND queried via both current and historical `recall()`.
  - 75 strictly unique `(query_terms, valid_time, tx_time)` non-empty oracle queries:
      * 15 unique implicit live/current head queries (`as_of_valid=None, as_of_tx=None`)
      * 10 unique explicit final-snapshot queries (`v_q=1.0, t_q=tx_final+10.0`)
      * 50 unique historical near-update queries (`t_q` spanning active live & erased window)
    Every query archives raw terms, coordinates, ordered IDs, full IEEE-754 float64 `repr()`
    scores, binary64 exactness, and `max_abs_diff_float64` vs `ExhaustiveBitemporalReference`.
"""
from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import platform
import shutil
import struct
import sys
import tempfile
import time
import zlib
from collections import Counter, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from bench.r16_20261231_posting_gc_x86.native_posting_compact_store import NativePostingCompactStore
from chrono_lsm.snapshot_engine import INF
from tests.test_snapshot_reference import ExhaustiveBitemporalReference


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _bit_equal(a: float, b: float) -> bool:
    return struct.pack(">d", a) == struct.pack(">d", b)


def main() -> None:
    t0 = time.perf_counter()
    run_id = f"r22_durable_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    tmp = Path(tempfile.mkdtemp(prefix="clsm_r22_durable_"))
    ref = ExhaustiveBitemporalReference()
    live_q: Deque[Tuple[int, str, float]] = deque()
    erased_purge: List[Tuple[int, int, str]] = []
    erased_retain: List[Tuple[int, int, str]] = []
    n_live = 100
    n_churn = 1000
    raw_path = OUT_DIR / "r22_durable_sentinels_and_oracle.jsonl.gz"
    raw_rows: List[Dict[str, Any]] = []

    try:
        store = NativePostingCompactStore(
            data_dir=str(tmp), sync_wal=False,
            telemetry_mode="sliding_window", window_size=20,
            df_promote_threshold=10**9, adaptive_budget_events=200,
        )
        tx = 1.0
        try:
            for i in range(n_live):
                tok = f"r22init{i:05d}"
                txt = f"alpha beta shared{i % 10} topic{i % 5} bucket{i % 3} {tok}"
                ev = store.write("t1", f"e{i % n_live}", txt, valid_from=0.0, valid_to=INF, tx_time=tx)
                ref.record_write(ev.eid, "t1", f"e{i % n_live}", txt, 0.0, INF, tx)
                live_q.append((ev.eid, tok, tx))
                tx += 1.0
            store.checkpoint()

            for step in range(1, n_churn + 1):
                old_eid, old_tok, _ = live_q.popleft()
                mode = "purge_all" if step % 2 == 0 else "retain_agg"
                store.erase("t1", old_eid, mode=mode)
                ref.record_erase(old_eid, "t1", mode)
                if mode == "purge_all" and step % 50 == 0:
                    erased_purge.append((step, old_eid, old_tok))
                elif mode == "retain_agg" and step % 50 == 1:
                    erased_retain.append((step, old_eid, old_tok))

                tok = f"r22churn{step:05d}"
                txt = f"alpha beta shared{step % 10} topic{step % 5} bucket{step % 3} {tok}"
                ev = store.write("t1", f"e{(n_live + step) % n_live}", txt, valid_from=0.0, valid_to=INF, tx_time=tx)
                ref.record_write(ev.eid, "t1", f"e{(n_live + step) % n_live}", txt, 0.0, INF, tx)
                live_q.append((ev.eid, tok, tx))
                tx += 1.0
            store.checkpoint()
            tx_final = tx
        finally:
            store.shutdown_async(drain=True)
            store.close()

        assert len(erased_purge) == 20, f"Expected 20 purge_all sentinels, got {len(erased_purge)}"
        assert len(erased_retain) == 20, f"Expected 20 retain_agg sentinels, got {len(erased_retain)}"

        reopened = NativePostingCompactStore(
            data_dir=str(tmp), sync_wal=False,
            telemetry_mode="sliding_window", window_size=20,
            df_promote_threshold=10**9, adaptive_budget_events=200,
        )
        try:
            all_blobs: List[bytes] = []
            for p in tmp.rglob("*"):
                if p.is_file():
                    raw_b = p.read_bytes()
                    all_blobs.append(raw_b)
                    if p.suffix == ".zlib":
                        try:
                            all_blobs.append(zlib.decompress(raw_b))
                        except Exception:
                            pass

            leaks_by_policy: Counter = Counter()
            counts_by_policy: Counter = Counter()
            combined_sentinels = [("purge_all", s) for s in erased_purge] + [("retain_agg", s) for s in erased_retain]
            for idx, (policy, (st, eid, tok)) in enumerate(combined_sentinels):
                tb = tok.encode("utf-8")
                found_disk = any(tb in b for b in all_blobs)
                rec_cur = [e.eid for e, _ in reopened.recall("t1", tok, top_k=5)]
                rec_hist = [e.eid for e, _ in reopened.recall("t1", tok, top_k=5, as_of_valid=1.0, as_of_tx=tx_final + 10.0)]
                leak = found_disk or bool(rec_cur) or bool(rec_hist)
                counts_by_policy[policy] += 1
                if leak:
                    leaks_by_policy[policy] += 1
                raw_rows.append({
                    "run_id": run_id,
                    "check_type": "durable_reopen_disk_sentinel",
                    "check_id": idx,
                    "policy": policy,
                    "erased_step": st,
                    "erased_eid": eid,
                    "token": tok,
                    "found_in_disk_bytes": found_disk,
                    "recall_current_ids": rec_cur,
                    "recall_hist_ids": rec_hist,
                    "leak_detected": leak,
                })

            # 75 strictly unique (query_terms, store_valid, store_tx) non-empty calls
            query_specs: List[Tuple[str, str, Any, Any, float, float]] = []
            for i in range(15):
                q = f"alpha shared{i % 10} topic{i % 5} bucket{i % 3}"
                query_specs.append(("live_current_implicit", q, None, None, 1.0, tx_final + 10.0))
            for i in range(10):
                q = f"beta shared{i % 10} topic{i % 5} bucket{i % 3}"
                query_specs.append(("final_snapshot_explicit", q, 1.0, tx_final + 10.0, 1.0, tx_final + 10.0))
            for i in range(50):
                tq = float(int(tx_final) - 98 + i * 2)  # 50 strictly distinct tq values
                q = f"alpha shared{i % 10} topic{i % 5} bucket{i % 3}"
                query_specs.append(("historical_near_updates", q, 1.0, tq, 1.0, tq))

            unique_keys = {(q, sv, st) for _, q, sv, st, _, _ in query_specs}
            assert len(unique_keys) == 75, f"Expected 75 unique (query, coord), got {len(unique_keys)}"

            nonempty_by_cat: Counter = Counter()
            total_by_cat: Counter = Counter()
            mismatches = 0
            bit_mismatches = 0
            max_diff = 0.0

            for qi, (cat, q, s_vq, s_tq, r_vq, r_tq) in enumerate(query_specs):
                if s_vq is None:
                    r_s = [(e.eid, s) for e, s in reopened.recall("t1", q, top_k=10)]
                else:
                    r_s = [(e.eid, s) for e, s in reopened.recall("t1", q, top_k=10, as_of_valid=s_vq, as_of_tx=s_tq)]
                r_o = [(eid, s) for eid, s in ref.recall("t1", q, top_k=10, v_q=r_vq, t_q=r_tq)]

                ids_s = [x for x, _ in r_s]
                ids_o = [x for x, _ in r_o]
                is_nonempty = len(ids_o) > 0
                total_by_cat[cat] += 1
                if is_nonempty:
                    nonempty_by_cat[cat] += 1

                sdiff = max((abs(a - b) for (_, a), (_, b) in zip(r_s, r_o)), default=0.0) if len(r_s) == len(r_o) else float("inf")
                bit_ok = (len(r_s) == len(r_o)) and all(_bit_equal(a, b) for (_, a), (_, b) in zip(r_s, r_o))
                exact = (ids_s == ids_o) and (sdiff < 1e-12)
                if not exact:
                    mismatches += 1
                if not bit_ok:
                    bit_mismatches += 1
                max_diff = max(max_diff, sdiff)

                raw_rows.append({
                    "run_id": run_id,
                    "check_type": "durable_reopen_oracle_query",
                    "query_id": qi,
                    "category": cat,
                    "query_terms": q,
                    "store_valid_time": s_vq,
                    "store_tx_time": s_tq,
                    "ref_valid_time": r_vq,
                    "ref_tx_time": r_tq,
                    "result_len": len(ids_o),
                    "is_nonempty": is_nonempty,
                    "store_ids": ids_s,
                    "oracle_ids": ids_o,
                    "store_scores_repr": [repr(s) for _, s in r_s],
                    "oracle_scores_repr": [repr(s) for _, s in r_o],
                    "max_abs_diff_float64": sdiff,
                    "binary64_bit_exact": bit_ok,
                    "exact_match": exact,
                })
        finally:
            reopened.shutdown_async(drain=True)
            reopened.close()

        with gzip.open(raw_path, "wt", encoding="utf-8") as gz:
            for row in raw_rows:
                gz.write(json.dumps(row) + "\n")

        summary = {
            "environment": {
                "run_id": run_id,
                "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "hostname": platform.node(),
                "platform": platform.platform(),
                "machine": platform.machine(),
                "python": sys.version,
                "frozen_engine_sha256": _sha256_file(ROOT / "chrono_lsm" / "snapshot_engine.py"),
                "runner_sha256": _sha256_file(Path(__file__)),
            },
            "wall_s": round(time.perf_counter() - t0, 3),
            "n_churn": n_churn,
            "n_live": n_live,
            "sentinels": {
                "total": sum(counts_by_policy.values()),
                "purge_all": counts_by_policy["purge_all"],
                "retain_agg": counts_by_policy["retain_agg"],
                "leaks_purge_all": leaks_by_policy["purge_all"],
                "leaks_retain_agg": leaks_by_policy["retain_agg"],
                "total_leaks": sum(leaks_by_policy.values()),
            },
            "oracle_queries": {
                "total": len(query_specs),
                "unique_query_coord_pairs": len(unique_keys),
                "nonempty_total": sum(nonempty_by_cat.values()),
                "by_category": {
                    k: {"total": total_by_cat[k], "nonempty": nonempty_by_cat[k]}
                    for k in sorted(total_by_cat.keys())
                },
                "mismatches": mismatches,
                "binary64_bit_mismatches": bit_mismatches,
                "max_abs_diff_float64": max_diff,
            },
            "raw_file": raw_path.name,
        }
        out_json = OUT_DIR / "r22_durable_summary.json"
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(
            f"[R22-DURABLE] DONE in {summary['wall_s']}s: sentinels purge_all={counts_by_policy['purge_all']} "
            f"(leaks={leaks_by_policy['purge_all']}), retain_agg={counts_by_policy['retain_agg']} "
            f"(leaks={leaks_by_policy['retain_agg']}) | queries={len(query_specs)} unique={len(unique_keys)} "
            f"nonempty={sum(nonempty_by_cat.values())}/{len(query_specs)} "
            f"mismatches={mismatches} bit_mismatches={bit_mismatches} max_diff={max_diff}",
            flush=True,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
