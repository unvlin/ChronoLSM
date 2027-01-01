#!/usr/bin/env python3
"""Round 15 Long-Duration (>= 185s/policy) High-Concurrency Stress Test (R14 vs R15 + Static + Sync).

Includes:
  - 6 readers + 2 writers/erasers against serial-commit lock + C++17 worker on CPU 2
  - Periodic sampled oracle checks every 15s PLUS forced write+erase+retire_erasure+oracle checks
  - Periodic watermark-fenced `gc_tombstones()` on R15 tracking `tombstones_compacted`,
    `term_slots_reused`, and steady-state `cpp_tombstones` / `py_id_to_term`
  - Raw per-op latencies archived in `r15_stress_<arch>_per_op.csv.gz`
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import os
import platform
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from bench.r7_20261231_hw_and_decay.run_r7_longmemeval_decay_study import WINDOW_SIZE_PER_TENANT
from bench.r8_20261231_fair_budget_live_ol.run_r8_fair_budget_live_ol import (
    _promote_static_fixed_budget,
    _total_df_events,
    load_or_extract_tenants,
)
from bench.r9_20261231_async_rebalance.async_rebalance_store import AsyncRebalanceSnapshotStore
from bench.run_v2_paper_suite import percentile
from chrono_lsm.snapshot_engine import INF
from tests.test_snapshot_reference import ExhaustiveBitemporalReference


def run_stress_policy_r15(
    tenants: List[str],
    tenant_turns: Dict[str, List[str]],
    tenant_vocab: Dict[str, Tuple[List[str], List[str], List[str]]],
    policy: str,
    duration_s: float,
    interval_s: float,
    n_readers: int,
    n_writers: int,
    worker_cpus: Optional[List[int]],
    gz_fp,
    seed: int = 9915,
) -> Dict[str, Any]:
    is_sync = policy == "sync_win"
    is_r14 = policy == "r14_safe_win"
    is_r15 = policy == "r15_compact_win"
    is_native = is_r14 or is_r15

    if is_r15:
        build_and_load_native_v4_lib().clsm4_reset_peak_bytes()
        store: Any = NativeCompactAsyncRebalanceStore(
            worker_cpus=worker_cpus, telemetry_mode="sliding_window",
            window_size=WINDOW_SIZE_PER_TENANT, df_promote_threshold=10**9, adaptive_budget_events=0,
        )
    elif is_r14:
        build_and_load_native_v3_lib().clsm3_reset_peak_bytes()
        store = NativeSafeAsyncRebalanceStore(
            worker_cpus=worker_cpus, telemetry_mode="sliding_window",
            window_size=WINDOW_SIZE_PER_TENANT, df_promote_threshold=10**9, adaptive_budget_events=0,
        )
    elif is_sync:
        store = AsyncRebalanceSnapshotStore(
            telemetry_mode="sliding_window", window_size=WINDOW_SIZE_PER_TENANT,
            df_promote_threshold=10**9, adaptive_budget_events=0,
        )
    else:
        store = AsyncRebalanceSnapshotStore(
            telemetry_mode="cumulative", df_promote_threshold=10**9, adaptive_budget_events=0,
        )

    tenants = list(tenants)[:10]
    oracle_tenant = tenants[0]
    ref = ExhaustiveBitemporalReference()
    ref_lock = threading.Lock()

    live_eids: Dict[str, List[int]] = {t: [] for t in tenants}
    term_pools: Dict[str, List[str]] = {}
    max_pre_tx = 1.0
    for tid in tenants:
        turns = tenant_turns[tid][:280]
        vocab: List[str] = []
        t_tx = 1.0
        for idx_t, turn in enumerate(turns):
            txt = turn["text"] if isinstance(turn, dict) else str(turn)
            ek = f"ent_{idx_t % 40}"
            vf = float(idx_t % 50)
            vt = INF if (idx_t % 4) else vf + 20.0
            ev = store.write(tid, ek, txt, valid_from=vf, valid_to=vt, tx_time=t_tx)
            if tid == oracle_tenant:
                ref.record_write(ev.eid, tid, ek, txt, vf, vt, t_tx)
            live_eids[tid].append(ev.eid)
            t_tx += 1.0
            for w in ev.term_counts.keys():
                if len(w) >= 4:
                    vocab.append(w)
        if t_tx > max_pre_tx:
            max_pre_tx = t_tx
        ha, hb, hc = tenant_vocab[tid]
        combined = list(ha) + list(hb) + list(hc) + vocab
        seen_v, seen_s = [], set()
        for w in combined:
            if w not in seen_s:
                seen_s.add(w)
                seen_v.append(w)
            if len(seen_v) >= 60:
                break
        term_pools[tid] = seen_v if len(seen_v) >= 6 else ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]

    _, _, tot_pre_ev, _ = _total_df_events(store, tenants)
    budget_per_tenant = max(1, int((tot_pre_ev / max(1, len(tenants))) * 0.15))
    store.adaptive_budget_events = budget_per_tenant
    budget_violations = 0
    if policy == "static_budget_15":
        budget_violations += _promote_static_fixed_budget(store, tenants, budget_per_tenant)

    for tid in tenants:
        store.reset_telemetry(tid)
    if is_native:
        store.flush_mirror(tenants)

    stop_ev = threading.Event()
    state_lock = threading.Lock()
    tx_counter = [max_pre_tx + 10.0]
    sentinel_counter = [0]
    erased_sentinels: List[Tuple[str, str]] = []
    errors: List[str] = []

    n_intervals = max(1, int((duration_s + interval_s - 1e-9) // interval_s))
    int_lats: List[List[float]] = [[] for _ in range(n_intervals)]
    int_ops: List[int] = [0] * n_intervals
    int_backlog_max: List[int] = [0] * n_intervals
    in_flight_clients = [0]

    oracle_sampled = [0]
    oracle_forced = [0]
    oracle_mismatches = [0]
    max_oracle_diff = [0.0]
    retire_checks = [0]
    retire_failures = [0]
    sync_rebalances_completed = [0]
    interval_snapshots: List[Dict[str, Any]] = []
    raw_lat_chunks: List[Tuple[int, str, float]] = []

    gc.collect()
    t0 = time.perf_counter()

    def cur_interval(now_t: float) -> int:
        return min(n_intervals - 1, max(0, int((now_t - t0) // interval_s)))

    def reader_worker(wid: int) -> None:
        r = random.Random(seed + 100 + wid)
        while not stop_ev.is_set():
            now_t = time.perf_counter()
            if now_t - t0 >= duration_s:
                break
            iv = cur_interval(now_t)
            tid = tenants[r.randrange(len(tenants))]
            pool = term_pools[tid]
            seg_len = max(2, len(pool) // 3)
            lo = ((iv % 3) * seg_len) % len(pool)
            q_terms = [pool[(lo + r.randrange(seg_len)) % len(pool)] for _ in range(2)]
            q_str = " ".join(q_terms)

            with state_lock:
                in_flight_clients[0] += 1
                if in_flight_clients[0] > int_backlog_max[iv]:
                    int_backlog_max[iv] = in_flight_clients[0]

            op_t0 = time.perf_counter()
            try:
                mode_r = r.random()
                if mode_r < 0.35:
                    store.recall(tid, q_str, top_k=10)
                elif mode_r < 0.85:
                    v_q = float(r.randint(5, 45))
                    t_q = float(r.uniform(50.0, tx_counter[0]))
                    store.recall(tid, q_str, top_k=10, as_of_valid=v_q, as_of_tx=t_q)
                else:
                    v_q = float(r.randint(5, 45))
                    t_q = float(r.uniform(50.0, tx_counter[0]))
                    store.snapshot_stats(tid, q_terms, v_q, t_q)
            except Exception as exc:
                with state_lock:
                    errors.append(f"reader-{wid}: {exc!r}")
            finally:
                dt_ms = (time.perf_counter() - op_t0) * 1000.0
                with state_lock:
                    in_flight_clients[0] -= 1
                    int_lats[iv].append(dt_ms)
                    int_ops[iv] += 1
                    raw_lat_chunks.append((iv + 1, "R", round(dt_ms, 4)))
            time.sleep(0.0015)

    def writer_worker(wid: int) -> None:
        r = random.Random(seed + 500 + wid)
        while not stop_ev.is_set():
            now_t = time.perf_counter()
            if now_t - t0 >= duration_s:
                break
            iv = cur_interval(now_t)
            tid = tenants[r.randrange(len(tenants))]
            pool = term_pools[tid]

            with state_lock:
                in_flight_clients[0] += 1
                if in_flight_clients[0] > int_backlog_max[iv]:
                    int_backlog_max[iv] = in_flight_clients[0]

            op_t0 = time.perf_counter()
            did_erase = False
            try:
                if r.random() < 0.20:
                    with state_lock:
                        eid_list = live_eids[tid]
                        target_eid = eid_list.pop(r.randrange(len(eid_list))) if len(eid_list) > 50 else None
                    if target_eid is not None:
                        did_erase = True
                        emode = "purge_all" if r.random() < 0.5 else "retain_agg"
                        if tid == oracle_tenant:
                            with ref_lock:
                                store.erase(tid, target_eid, mode=emode)
                                ref.record_erase(target_eid, tid, emode)
                        else:
                            store.erase(tid, target_eid, mode=emode)
                if not did_erase:
                    with state_lock:
                        tx_counter[0] += 1.0
                        my_tx = tx_counter[0]
                        sentinel_counter[0] += 1
                        s_id = sentinel_counter[0]
                    ek = f"ent_{r.randrange(40)}"
                    vf = float(r.randint(0, 35))
                    vt = INF if r.random() < 0.5 else vf + float(r.randint(5, 20))
                    toks = [pool[r.randrange(len(pool))] for _ in range(3)]
                    txt = " ".join(toks) + f" r15sent{s_id:07d}"
                    if tid == oracle_tenant:
                        with ref_lock:
                            ev = store.write(tid, ek, txt, valid_from=vf, valid_to=vt, tx_time=my_tx)
                            ref.record_write(ev.eid, tid, ek, txt, vf, vt, my_tx)
                    else:
                        ev = store.write(tid, ek, txt, valid_from=vf, valid_to=vt, tx_time=my_tx)
                    with state_lock:
                        live_eids[tid].append(ev.eid)
            except Exception as exc:
                with state_lock:
                    errors.append(f"writer-{wid}: {exc!r}")
            finally:
                dt_ms = (time.perf_counter() - op_t0) * 1000.0
                with state_lock:
                    in_flight_clients[0] -= 1
                    int_lats[iv].append(dt_ms)
                    int_ops[iv] += 1
                    raw_lat_chunks.append((iv + 1, "E" if did_erase else "W", round(dt_ms, 4)))
            time.sleep(0.004)

    def coordinator_worker() -> None:
        nonlocal budget_violations
        r = random.Random(seed + 900)
        next_reb = t0 + 10.0
        next_oracle = t0 + 15.0
        next_snap = t0 + interval_s
        snap_idx = 0
        while not stop_ev.is_set():
            now_t = time.perf_counter()
            if now_t - t0 >= duration_s:
                stop_ev.set()
                break

            if now_t >= next_reb:
                next_reb += 10.0
                if is_native:
                    store.schedule_async_rebalance(tenants, budget_events=budget_per_tenant)
                    if is_r15:
                        store.gc_tombstones(tenants)
                elif is_sync:
                    with store._lock:
                        for tid in tenants:
                            res = store.rebalance_adaptive_index(tid, budget_events=budget_per_tenant)
                            sync_rebalances_completed[0] += 1
                            if int(res.get("events_used", 0)) > budget_per_tenant:
                                budget_violations += 1

            if now_t >= next_oracle:
                next_oracle += 15.0
                pool = term_pools[oracle_tenant]
                q_str = " ".join(r.sample(pool, k=min(2, len(pool))))
                v_q = float(r.randint(5, 40))
                with ref_lock:
                    t_q = float(tx_counter[0])
                    got = [(e.eid, sc) for e, sc in store.recall(oracle_tenant, q_str, top_k=10, as_of_valid=v_q, as_of_tx=t_q)]
                    exp = ref.recall(oracle_tenant, q_str, 10, v_q, t_q)
                oracle_sampled[0] += 1
                if [x[0] for x in got] != [x[0] for x in exp]:
                    oracle_mismatches[0] += 1
                else:
                    for (_, gs), (_, es) in zip(got, exp):
                        diff = abs(gs - es)
                        max_oracle_diff[0] = max(max_oracle_diff[0], diff)
                        if diff > 1e-9:
                            oracle_mismatches[0] += 1

                with state_lock:
                    tx_counter[0] += 1.0
                    my_tx = tx_counter[0]
                    sentinel_counter[0] += 1
                    s_tok = f"r15forcedsent{sentinel_counter[0]:06d}"
                emode = "purge_all" if (sentinel_counter[0] % 2 == 0) else "retain_agg"
                with ref_lock:
                    ev_s = store.write(
                        oracle_tenant, f"sent_ent_{sentinel_counter[0]}", f"{pool[0]} {s_tok}",
                        valid_from=0.0, valid_to=INF, tx_time=my_tx,
                    )
                    ref.record_write(
                        ev_s.eid, oracle_tenant, f"sent_ent_{sentinel_counter[0]}",
                        f"{pool[0]} {s_tok}", 0.0, INF, my_tx,
                    )
                    store.erase(oracle_tenant, ev_s.eid, mode=emode)
                    ref.record_erase(ev_s.eid, oracle_tenant, emode)
                if is_native:
                    ret = store.retire_erasure(oracle_tenant, ev_s.eid, timeout_s=3.0)
                    retire_checks[0] += 1
                    if not ret.get("retired"):
                        retire_failures[0] += 1
                with ref_lock:
                    t_q2 = float(tx_counter[0])
                    got2 = [(e.eid, sc) for e, sc in store.recall(oracle_tenant, pool[0], top_k=10, as_of_valid=10.0, as_of_tx=t_q2)]
                    exp2 = ref.recall(oracle_tenant, pool[0], 10, 10.0, t_q2)
                oracle_forced[0] += 1
                if [x[0] for x in got2] != [x[0] for x in exp2]:
                    oracle_mismatches[0] += 1
                erased_sentinels.append((oracle_tenant, s_tok))

            if now_t >= next_snap and snap_idx < n_intervals:
                next_snap += interval_s
                with store._lock:
                    for t_k in tenants:
                        if sum(idx.live_event_count() for idx in store._stat_DF[t_k].values()) > budget_per_tenant:
                            budget_violations += 1
                    comp_so_far = sync_rebalances_completed[0] if is_sync else int(store.async_stats["completed"])
                nm = store.native_memory_stats() if is_native else {"stats_live_bytes": 0, "mirror_live_bytes": 0}
                tomb_sum = sum(store.mirror_stats(t_k)["tombstones"] for t_k in tenants) if is_r15 else 0
                interval_snapshots.append({
                    "interval_idx": snap_idx,
                    "completed_cum": comp_so_far,
                    "rss_mib": _rss_mib_self(),
                    "stats_live_kib": round(nm["stats_live_bytes"] / 1024.0, 2),
                    "mirror_live_kib": round(nm["mirror_live_bytes"] / 1024.0, 2),
                    "cpp_tombstones": tomb_sum,
                })
                snap_idx += 1

            time.sleep(0.05)

    threads = [threading.Thread(target=reader_worker, args=(i,), daemon=True) for i in range(n_readers)]
    threads += [threading.Thread(target=writer_worker, args=(i,), daemon=True) for i in range(n_writers)]
    threads.append(threading.Thread(target=coordinator_worker, daemon=True))
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=duration_s + 30.0)

    wall_s = time.perf_counter() - t0
    drain_ms = store.drain_async_rebalances(timeout_s=30.0) if is_native else 0.0
    if is_native:
        store.flush_mirror(tenants)
    if is_r15:
        store.gc_tombstones(tenants)

    for iv_num, op_c, dt_ms in raw_lat_chunks:
        gz_fp.write(f"{policy},{iv_num},{op_c},{dt_ms}\n")

    sentinel_leaks = 0
    for tid_s, s_tok in erased_sentinels:
        if store.recall(tid_s, s_tok, top_k=5):
            sentinel_leaks += 1
        if store.recall(tid_s, s_tok, top_k=5, as_of_valid=1e9, as_of_tx=1e9):
            sentinel_leaks += 1

    with store._lock:
        for t_k in tenants:
            if sum(idx.live_event_count() for idx in store._stat_DF[t_k].values()) > budget_per_tenant:
                budget_violations += 1

    ast = dict(store.async_stats)
    nm = store.native_memory_stats() if is_native else {
        "stats_peak_bytes": 0, "mirror_peak_bytes": 0, "snap_peak_bytes": 0, "peak_native_bytes": 0
    }
    final_tombstones = sum(store.mirror_stats(t_k)["tombstones"] for t_k in tenants) if is_r15 else 0
    final_id_to_term = len(store._id_to_term) if is_native else 0
    final_last_erase_meta = len(store._last_erase_meta) if is_native else 0
    rss_end = _rss_mib_self()
    store.shutdown_async(drain=True)
    store._stat_DF.clear()

    intervals_out: List[Dict[str, Any]] = []
    all_lats: List[float] = []
    for iv in range(n_intervals):
        lats = int_lats[iv]
        all_lats.extend(lats)
        iv_dur = interval_s if iv < n_intervals - 1 else max(1.0, wall_s - iv * interval_s)
        snap = interval_snapshots[iv] if iv < len(interval_snapshots) else {}
        intervals_out.append({
            "interval": iv + 1,
            "window_s": f"{int(iv * interval_s)}-{int(min(wall_s, (iv + 1) * interval_s))}",
            "ops": int_ops[iv],
            "throughput_ops_s": round(int_ops[iv] / max(1e-6, iv_dur), 1),
            "p50_ms": round(percentile(lats, 50.0), 4) if lats else 0.0,
            "p99_ms": round(percentile(lats, 99.0), 4) if lats else 0.0,
            "max_backlog": int_backlog_max[iv],
            "completed_cum": snap.get("completed_cum", sync_rebalances_completed[0] if is_sync else int(ast.get("completed", 0))),
            "rss_mib": snap.get("rss_mib", rss_end),
            "stats_live_kib": snap.get("stats_live_kib", 0.0),
            "mirror_live_kib": snap.get("mirror_live_kib", 0.0),
            "cpp_tombstones": snap.get("cpp_tombstones", 0),
        })

    total_ops = sum(int_ops)
    return {
        "policy": policy,
        "wall_s": round(wall_s, 2),
        "total_ops": total_ops,
        "overall_throughput_ops_s": round(total_ops / max(1e-6, wall_s), 1),
        "overall_p50_ms": round(percentile(all_lats, 50.0), 4) if all_lats else 0.0,
        "overall_p99_ms": round(percentile(all_lats, 99.0), 4) if all_lats else 0.0,
        "max_backlog": max(int_backlog_max) if int_backlog_max else 0,
        "sync_rebalances_completed": sync_rebalances_completed[0],
        "bg_scheduled": int(ast.get("scheduled", 0)),
        "bg_completed": int(ast.get("completed", 0)),
        "bg_stale_rejected": int(ast.get("stale_rejected", 0)),
        "bg_retried": int(ast.get("retried", 0)),
        "orphan_terms_scrubbed": int(ast.get("orphan_terms_scrubbed", 0)),
        "mirror_postings_scrubbed": int(ast.get("mirror_postings_scrubbed", 0)),
        "tombstones_compacted": int(ast.get("tombstones_compacted", 0)),
        "term_slots_reused": int(ast.get("term_slots_reused", 0)),
        "final_mirror_tombstones": final_tombstones,
        "final_id_to_term": final_id_to_term,
        "final_last_erase_meta": final_last_erase_meta,
        "retire_checks": retire_checks[0],
        "retire_failures": retire_failures[0],
        "drain_ms": round(drain_ms, 3),
        "budget_violations": budget_violations,
        "oracle_sampled_checks": oracle_sampled[0],
        "oracle_forced_checks": oracle_forced[0],
        "oracle_mismatches": oracle_mismatches[0],
        "max_oracle_score_diff": max_oracle_diff[0],
        "sentinel_checks": len(erased_sentinels) * 2,
        "sentinel_leaks": sentinel_leaks,
        "runtime_errors": len(errors),
        "rss_end_mib": rss_end,
        "stats_peak_kib": round(nm["stats_peak_bytes"] / 1024.0, 2),
        "mirror_peak_kib": round(nm["mirror_peak_bytes"] / 1024.0, 2),
        "snap_peak_kib": round(nm["snap_peak_bytes"] / 1024.0, 2),
        "intervals": intervals_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration-s", type=float, default=185.0)
    parser.add_argument("--interval-s", type=float, default=30.0)
    parser.add_argument("--readers", type=int, default=6)
    parser.add_argument("--writers", type=int, default=2)
    parser.add_argument("--fg-cpus", type=str, default="0,1")
    parser.add_argument("--worker-cpus", type=str, default="2")
    parser.add_argument("--subset-json", type=str, default="")
    args = parser.parse_args()

    fg_cpus = [int(x.strip()) for x in args.fg_cpus.split(",") if x.strip()]
    worker_cpus = [int(x.strip()) for x in args.worker_cpus.split(",") if x.strip()]
    if hasattr(os, "sched_setaffinity") and fg_cpus:
        try:
            os.sched_setaffinity(0, set(fg_cpus))
        except Exception as exc:
            print(f"WARN: sched_setaffinity failed: {exc}")

    build_and_load_native_v3_lib(force_rebuild=True)
    build_and_load_native_v4_lib(force_rebuild=True)
    arch = platform.machine()
    subset_path = Path(args.subset_json) if args.subset_json else None
    tenants, tenant_turns, tenant_vocab = load_or_extract_tenants(subset_json=subset_path)

    policies = ("static_budget_15", "sync_win", "r14_safe_win", "r15_compact_win")
    results: Dict[str, Any] = {}
    raw_csv_gz = OUT_DIR / f"r15_stress_{arch}_per_op.csv.gz"
    with gzip.open(raw_csv_gz, "wt", encoding="utf-8") as gz_fp:
        gz_fp.write("policy,interval,op,lat_ms\n")
        for pol in policies:
            print(f"\n=== R15 [{arch}] Long Stress ({args.duration_s:.0f}s): policy={pol} ({args.readers}R+{args.writers}W) ===", flush=True)
            res = run_stress_policy_r15(
                tenants=tenants, tenant_turns=tenant_turns, tenant_vocab=tenant_vocab,
                policy=pol, duration_s=args.duration_s, interval_s=args.interval_s,
                n_readers=args.readers, n_writers=args.writers, worker_cpus=worker_cpus,
                gz_fp=gz_fp,
            )
            results[pol] = res
            reb_s = f"sync={res['sync_rebalances_completed']}" if pol == "sync_win" else f"bg={res['bg_completed']}/{res['bg_scheduled']}"
            print(
                f"  DONE {pol}: wall={res['wall_s']}s ops={res['total_ops']} "
                f"tput={res['overall_throughput_ops_s']} ops/s "
                f"P50={res['overall_p50_ms']:.3f}ms P99={res['overall_p99_ms']:.3f}ms "
                f"{reb_s} ora(samp/forc/mis)={res['oracle_sampled_checks']}/{res['oracle_forced_checks']}/{res['oracle_mismatches']} "
                f"retire={res['retire_checks']}/{res['retire_failures']}fail "
                f"gc_tomb={res['tombstones_compacted']} final_tomb={res['final_mirror_tombstones']} "
                f"reused={res['term_slots_reused']} err={res['runtime_errors']}",
                flush=True,
            )

    out_path = OUT_DIR / f"r15_stress_{arch}_results.json"
    payload = {
        "meta": {
            "platform": platform.platform(),
            "machine": arch,
            "python": sys.version.split()[0],
            "workload_provenance": "Real LongMemEval-S conversational text + synthetic bitemporal timestamps/ops",
            "duration_s": args.duration_s,
            "interval_s": args.interval_s,
            "n_readers": args.readers,
            "n_writers": args.writers,
            "fg_cpus": fg_cpus,
            "worker_cpus": worker_cpus,
            "loadavg_end": os.getloadavg() if hasattr(os, "getloadavg") else None,
            "raw_per_op_file": raw_csv_gz.name,
        },
        "policies": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSAVED R15 [{arch}] long stress -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
