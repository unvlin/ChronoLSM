#!/usr/bin/env python3
"""Round 16 Long Churn Memory Scaling Study (10^3 / 10^4 / 10^5 erases, R14 vs R15 vs R16).

Each (mode, n_churn, engine) cell executes in an ISOLATED fresh subprocess so process RSS
and `tracemalloc` Python heap measurements have zero cross-cell allocator-history confounding.
Uses strictly single-token alphanumeric sentinels (`assert tokenize(u_tok) == [u_tok]`),
asserts `len(store._evidence) == n_live` and `sentinel_leaks == 0`, verifies forged late
C ABI batch rejection after GC watermark, and separates reclaimable engine metadata
(`_postings`, `rects_refs`, `_stat_N`/`_stat_DL`, C++ mirror, `_id_to_term`, `_last_erase_meta`)
from irreducible durable/contract metadata (`_purged_eids`, `retain_agg` historical stats).
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import tracemalloc
import zlib
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from bench.r10_20261231_mp_async_rebalance.mp_async_rebalance_store import _rss_mib_self
from bench.r14_20261231_deletion_safety.native_safe_store import (
    NativeSafeAsyncRebalanceStore,
    build_and_load_native_v3_lib,
)
from bench.r15_20261231_tombstone_gc.native_compact_store import (
    NativeCompactAsyncRebalanceStore,
    build_and_load_native_v4_lib,
)
from bench.r16_20261231_posting_gc_x86.native_posting_compact_store import NativePostingCompactStore
from chrono_lsm.engine import tokenize
from chrono_lsm.snapshot_engine import INF
from tests.test_snapshot_reference import ExhaustiveBitemporalReference


def run_churn_cell(engine_name: str, mode: str, n_churn: int, n_live: int = 500) -> Dict[str, Any]:
    gc.collect()
    tracemalloc.start()
    rss_start = _rss_mib_self()
    is_r16 = engine_name == "r16_posting"
    is_r15 = engine_name == "r15_compact"
    is_gc = is_r15 or is_r16

    if is_r16:
        build_and_load_native_v4_lib().clsm4_reset_peak_bytes()
        store: Any = NativePostingCompactStore(
            telemetry_mode="sliding_window", window_size=20,
            df_promote_threshold=10**9, adaptive_budget_events=400, auto_gc_interval=4,
        )
    elif is_r15:
        build_and_load_native_v4_lib().clsm4_reset_peak_bytes()
        store = NativeCompactAsyncRebalanceStore(
            telemetry_mode="sliding_window", window_size=20,
            df_promote_threshold=10**9, adaptive_budget_events=400, auto_gc_interval=4,
        )
    else:
        build_and_load_native_v3_lib().clsm3_reset_peak_bytes()
        store = NativeSafeAsyncRebalanceStore(
            telemetry_mode="sliding_window", window_size=20,
            df_promote_threshold=10**9, adaptive_budget_events=400,
        )

    t0 = time.perf_counter()
    live_q: Deque[Tuple[int, str]] = deque()
    tx = 1.0
    t_name = "tchurn"
    last_erased_eid = -1

    try:
        for i in range(n_live):
            u_tok = f"uinit{i:06d}"
            if i == 0:
                assert tokenize(u_tok) == [u_tok]
            txt = f"shared{i % 20} commona {u_tok}"
            ev = store.write(t_name, f"ent{i % n_live}", txt, valid_from=0.0, valid_to=INF, tx_time=tx)
            live_q.append((ev.eid, u_tok))
            tx += 1.0
        store.flush_mirror([t_name])
        for k in range(5):
            store.recall(t_name, f"shared{k} commona", top_k=5, as_of_valid=1.0, as_of_tx=tx)
        store.schedule_async_rebalance([t_name], budget_events=400)
        store.drain_async_rebalances(timeout_s=10.0)
        gc.collect()
        rss_after_warmup = _rss_mib_self()
        py_cur_warm, _ = tracemalloc.get_traced_memory()

        flush_every = 250
        reb_every = max(1000, n_churn // 10)
        sample_erased: List[Tuple[int, str]] = []

        for step in range(1, n_churn + 1):
            old_eid, old_tok = live_q.popleft()
            store.erase(t_name, old_eid, mode=mode)
            last_erased_eid = old_eid
            if step <= 5 or step > n_churn - 5:
                sample_erased.append((old_eid, old_tok))

            u_tok = f"uchurn{step:07d}"
            if step == 1:
                assert tokenize(u_tok) == [u_tok]
            txt = f"shared{step % 20} commona {u_tok}"
            ev = store.write(t_name, f"ent{(n_live + step) % n_live}", txt, valid_from=0.0, valid_to=INF, tx_time=tx)
            live_q.append((ev.eid, u_tok))
            tx += 1.0

            if step % flush_every == 0:
                store.flush_mirror([t_name])
                if is_gc:
                    store.gc_tombstones([t_name])
            if step % reb_every == 0:
                store.recall(t_name, f"shared{step % 20} commona", top_k=5, as_of_valid=1.0, as_of_tx=tx)
                store.schedule_async_rebalance([t_name], budget_events=400)
                store.drain_async_rebalances(timeout_s=10.0)

        store.drain_async_rebalances(timeout_s=15.0)
        ret_last = store.retire_erasure(t_name, last_erased_eid, timeout_s=5.0)
        if is_gc:
            store.gc_tombstones([t_name])
        wall_s = time.perf_counter() - t0

        live_ev_len = len(store._evidence)
        assert live_ev_len == n_live, f"Expected live_evidence_count={n_live}, got {live_ev_len}"
        sentinel_leaks = 0
        for erased_eid, tok in sample_erased:
            assert erased_eid not in store._evidence
            if store.recall(t_name, tok, top_k=5) or store.recall(t_name, tok, top_k=5, as_of_valid=1.0, as_of_tx=tx + 10.0):
                sentinel_leaks += 1
        assert sentinel_leaks == 0

        late_rejected = 0
        late_resurrected = 0
        if is_gc:
            t_id = store._tenant_to_id[t_name]
            d_eids = (ctypes.c_int64 * 1)(last_erased_eid)
            d_offs = (ctypes.c_int32 * 2)(0, 1)
            d_rects = (ctypes.c_double * 4)(0.0, INF, 1.0, INF)
            n_eids = (ctypes.c_int64 * 1)(last_erased_eid)
            n_toffs = (ctypes.c_int32 * 2)(0, 1)
            n_tids = (ctypes.c_int32 * 1)(0)
            store._lib.clsm4_mirror_sync_only(
                store._native_eng, t_id, 1,
                d_eids, d_offs, d_rects, 1,
                n_eids, n_toffs, n_tids, 1,
                None, None, None, 0,
            )
            ms = store.mirror_stats(t_name)
            late_rejected = ms["late_batches_rejected"]
            late_resurrected = int(store._lib.clsm4_mirror_contains_eid(store._native_eng, t_id, last_erased_eid) != 0)
            assert late_rejected >= 1 and late_resurrected == 0
        else:
            ms = {
                "eid_rects": n_live, "term_keys": len(store._term_to_id),
                "posting_elems": -1, "tombstones": n_churn, "eid_seqs": n_live + n_churn,
                "gc_watermark_seq": 0, "late_batches_rejected": 0,
            }

        gc.collect()
        nm = store.native_memory_stats()
        t_post = store._postings[t_name]
        shared0_pl = t_post.get("shared0")
        post_keys = len(t_post)
        shared0_slots = len(shared0_pl.eids) if shared0_pl else 0
        shared0_live = shared0_pl.live_count if shared0_pl else 0
        stat_n_events = store._stat_N[t_name].event_count()
        stat_n_live = store._stat_N[t_name].live_event_count()
        py_cur_end, py_peak_end = tracemalloc.get_traced_memory()
        rss_end = _rss_mib_self()

        return {
            "engine": engine_name,
            "mode": mode,
            "n_churn": n_churn,
            "n_live": n_live,
            "live_evidence_count": live_ev_len,
            "wall_s": round(wall_s, 3),
            "retired_last": bool(ret_last.get("retired")),
            "sentinel_checks": len(sample_erased) * 2,
            "sentinel_leaks": sentinel_leaks,
            "late_batches_rejected": late_rejected,
            "late_resurrected": late_resurrected,
            "mirror_live_kib": round(nm["mirror_live_bytes"] / 1024.0, 2),
            "cpp_tombstones": ms["tombstones"],
            "cpp_eid_seqs": ms["eid_seqs"],
            "py_postings_keys": post_keys,
            "shared0_slots": shared0_slots,
            "shared0_live": shared0_live,
            "stat_n_events": stat_n_events,
            "stat_n_live": stat_n_live,
            "py_id_to_term": len(store._id_to_term),
            "py_id_to_term_none": sum(1 for x in store._id_to_term if x is None),
            "py_last_erase_meta": len(store._last_erase_meta),
            "posting_compactions": int(store.async_stats.get("posting_compactions", 0)),
            "empty_postings_dropped": int(store.async_stats.get("empty_postings_dropped", 0)),
            "stat_ndl_compactions": int(store.async_stats.get("stat_ndl_compactions", 0)),
            "term_slots_reused": int(store.async_stats.get("term_slots_reused", 0)),
            "irreducible_purged_eids": len(store._purged_eids),
            "irreducible_retained_terms": sum(1 for v in store._term_retained_refcount.values() if v > 0),
            "py_heap_warmup_kib": round(py_cur_warm / 1024.0, 1),
            "py_heap_end_kib": round(py_cur_end / 1024.0, 1),
            "py_heap_delta_kib": round((py_cur_end - py_cur_warm) / 1024.0, 1),
            "py_heap_peak_kib": round(py_peak_end / 1024.0, 1),
            "rss_start_mib": rss_start,
            "rss_warmup_mib": rss_after_warmup,
            "rss_end_mib": rss_end,
            "rss_delta_from_warmup_mib": round(rss_end - rss_after_warmup, 2),
        }
    finally:
        store.shutdown_async(drain=True)
        store._stat_DF.clear()
        del store
        gc.collect()
        tracemalloc.stop()


def run_durable_reopen_oracle_check(n_churn: int = 1000, n_live: int = 100) -> Dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix="clsm_r16_churn_disk_"))
    ref = ExhaustiveBitemporalReference()
    live_q: Deque[Tuple[int, str]] = deque()
    erased_sentinels: List[str] = []
    try:
        store = NativePostingCompactStore(
            data_dir=str(tmp), sync_wal=False,
            telemetry_mode="sliding_window", window_size=20,
            df_promote_threshold=10**9, adaptive_budget_events=200,
        )
        tx = 1.0
        try:
            for i in range(n_live):
                tok = f"dinit{i:05d}"
                txt = f"alpha beta shared{i % 10} {tok}"
                ev = store.write("t1", f"e{i % n_live}", txt, valid_from=0.0, valid_to=INF, tx_time=tx)
                ref.record_write(ev.eid, "t1", f"e{i % n_live}", txt, 0.0, INF, tx)
                live_q.append((ev.eid, tok))
                tx += 1.0
            store.checkpoint()
            for step in range(1, n_churn + 1):
                old_eid, old_tok = live_q.popleft()
                mode = "purge_all" if step % 2 == 0 else "retain_agg"
                store.erase("t1", old_eid, mode=mode)
                ref.record_erase(old_eid, "t1", mode)
                if mode == "purge_all" and step % 100 == 0:
                    erased_sentinels.append(old_tok)
                tok = f"dchurn{step:05d}"
                txt = f"alpha beta shared{step % 10} {tok}"
                ev = store.write("t1", f"e{(n_live + step) % n_live}", txt, valid_from=0.0, valid_to=INF, tx_time=tx)
                ref.record_write(ev.eid, "t1", f"e{(n_live + step) % n_live}", txt, 0.0, INF, tx)
                live_q.append((ev.eid, tok))
                tx += 1.0
                if step % 250 == 0:
                    store.flush_mirror(["t1"])
                    store.gc_tombstones(["t1"])
            assert len(store._evidence) == n_live
            store.checkpoint()
            store.flush_mirror(["t1"])
            store.gc_tombstones(["t1"])
        finally:
            store.shutdown_async(drain=True)
            store.close()

        disk_bytes = sum(fp.stat().st_size for fp in tmp.rglob("*") if fp.is_file())
        disk_sentinel_leaks = 0
        for fp in tmp.rglob("*"):
            if not fp.is_file():
                continue
            raw = fp.read_bytes()
            dec = zlib.decompress(raw) if fp.suffix == ".zlib" else raw
            for tok in erased_sentinels:
                if tok.encode("ascii") in dec:
                    disk_sentinel_leaks += 1

        store2 = NativePostingCompactStore(
            data_dir=str(tmp), sync_wal=False,
            telemetry_mode="sliding_window", window_size=20,
            df_promote_threshold=10**9, adaptive_budget_events=200,
        )
        oracle_checks = oracle_mismatches = 0
        max_diff = 0.0
        try:
            assert len(store2._evidence) == n_live
            for k in range(10):
                q = f"alpha shared{k}"
                got = [(e.eid, sc) for e, sc in store2.recall("t1", q, top_k=10, as_of_valid=1.0, as_of_tx=tx + 1.0)]
                exp = ref.recall("t1", q, 10, 1.0, tx + 1.0)
                oracle_checks += 1
                if [x[0] for x in got] != [x[0] for x in exp]:
                    oracle_mismatches += 1
                else:
                    for (_, gs), (_, es) in zip(got, exp):
                        diff = abs(gs - es)
                        max_diff = max(max_diff, diff)
                        if diff > 1e-9:
                            oracle_mismatches += 1
        finally:
            store2.shutdown_async(drain=True)
            store2.close()

        return {
            "n_churn": n_churn, "n_live": n_live,
            "disk_kib": round(disk_bytes / 1024.0, 2),
            "checked_purge_sentinels": len(erased_sentinels),
            "disk_sentinel_leaks": disk_sentinel_leaks,
            "reopen_oracle_checks": oracle_checks,
            "reopen_oracle_mismatches": oracle_mismatches,
            "reopen_max_score_diff": max_diff,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", type=str, default="1000,10000,100000")
    parser.add_argument("--n-live", type=int, default=500)
    parser.add_argument("--single-cell", nargs=3, metavar=("ENGINE", "MODE", "N_CHURN"), default=None)
    args = parser.parse_args()

    if args.single_cell is not None:
        eng, mode, n_c_s = args.single_cell
        row = run_churn_cell(eng, mode, int(n_c_s), n_live=args.n_live)
        print("CELL_JSON:" + json.dumps(row), flush=True)
        return

    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    build_and_load_native_v3_lib(force_rebuild=True)
    build_and_load_native_v4_lib(force_rebuild=True)

    rows: List[Dict[str, Any]] = []
    for mode in ("purge_all", "retain_agg"):
        for n_c in levels:
            for eng in ("r14_safe", "r15_compact", "r16_posting"):
                cmd = [
                    sys.executable, str(Path(__file__).resolve()),
                    "--n-live", str(args.n_live),
                    "--single-cell", eng, mode, str(n_c),
                ]
                proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
                cell_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("CELL_JSON:")]
                assert cell_line, f"Missing CELL_JSON: {proc.stdout}\n{proc.stderr}"
                row = json.loads(cell_line[-1][len("CELL_JSON:"):])
                rows.append(row)
                print(
                    f"[{mode:10s}] N={n_c:6d} {eng:11s} | "
                    f"postKeys={row['py_postings_keys']:6d} sh0={row['shared0_slots']:4d}/{row['shared0_live']:2d} "
                    f"statN={row['stat_n_events']:6d} mirror={row['mirror_live_kib']:6.1f}K "
                    f"pyHeapD={row['py_heap_delta_kib']:8.1f}K rssD={row['rss_delta_from_warmup_mib']:6.1f}M "
                    f"late={row['late_batches_rejected']}/{row['late_resurrected']} wall={row['wall_s']:5.2f}s",
                    flush=True,
                )

    durable = run_durable_reopen_oracle_check(n_churn=1000, n_live=100)
    print("DURABLE REOPEN CHECK:", json.dumps(durable), flush=True)

    payload = {
        "meta": {
            "platform": platform.platform(), "machine": platform.machine(),
            "python": sys.version.split()[0], "levels": levels, "n_live": args.n_live,
            "isolated_subprocess_per_cell": True,
        },
        "rows": rows,
        "durable_reopen_check": durable,
    }
    out_path = OUT_DIR / "r16_churn_scaling_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"SAVED -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
