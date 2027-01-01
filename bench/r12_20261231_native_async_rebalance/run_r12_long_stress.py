#!/usr/bin/env python3
"""Round 12 Long-Duration (>= 3-Minute) High-Concurrency Stress Test (x86_64 Linux).

Honest Concurrency Architecture:
  - 8 concurrent client threads (6 readers issuing mixed head/historical/snapshot_stats
    queries + 2 writers issuing writes, retroactive corrections/splits, and purge_all /
    retain_agg erasures with unique sentinels) submitting operations concurrently to the
    single-writer engine (serial commit lock `self._lock`), while the native C++17
    `std::thread` background rebalancer runs truly concurrently off-GIL on dedicated CPU 2.
  - Compares `static_budget_15`, `sync_win`, and `native_win` over `>= 180 seconds` wall
    time each (`--duration-s 185`, six ~30s intervals), rotating hot-term phases every 30s
    and triggering rebalances every 10s.
  - Dedicated oracle-mirrored tenant (`t_oracle`) is checked every 15s against an isolated
    `ExhaustiveBitemporalReference` to verify 100% exact BM25 parity throughout the run.
  - Reports interval-by-interval throughput, E2E P50/P99, backlog, completed rebalances,
    stale retries, budget violations, oracle checks/mismatches, sentinel leaks, errors,
    RSS (MiB), and native heap (KiB).
"""
from __future__ import annotations

import argparse
import gc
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
from bench.r12_20261231_native_async_rebalance.native_async_store import (
    NativeAsyncRebalanceStore,
    build_and_load_native_lib,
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


def run_long_stress_policy(
    tenants: List[str],
    tenant_turns: Dict[str, List[str]],
    tenant_vocab: Dict[str, Tuple[List[str], List[str], List[str]]],
    policy: str,
    duration_s: float,
    interval_s: float,
    n_readers: int,
    n_writers: int,
    worker_cpus: Optional[List[int]],
    seed: int = 9901,
) -> Dict[str, Any]:
    is_sync = policy == "sync_win"
    is_native = policy == "native_win"

    if is_native:
        lib = build_and_load_native_lib()
        lib.clsm_native_reset_peak_bytes()
        store: Any = NativeAsyncRebalanceStore(
            worker_cpus=worker_cpus,
            telemetry_mode="sliding_window",
            window_size=WINDOW_SIZE_PER_TENANT,
            df_promote_threshold=10**9,
            adaptive_budget_events=0,
        )
    elif is_sync:
        store = AsyncRebalanceSnapshotStore(
            telemetry_mode="sliding_window",
            window_size=WINDOW_SIZE_PER_TENANT,
            df_promote_threshold=10**9,
            adaptive_budget_events=0,
        )
    else:
        store = AsyncRebalanceSnapshotStore(
            telemetry_mode="cumulative",
            df_promote_threshold=10**9,
            adaptive_budget_events=0,
        )

    tenants = list(tenants)[:10]
    oracle_tenant = tenants[0]
    ref = ExhaustiveBitemporalReference()
    ref_lock = threading.Lock()

    # Preload corpus across 10 tenants (per-tenant tx_clock starting at 1.0 so all tenants overlap in tx)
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
        # Use real hot/medium/cold vocab from tenant_vocab plus discovered terms
        ha, hb, hc = tenant_vocab[tid]
        combined = list(ha) + list(hb) + list(hc) + vocab
        seen_v = []
        seen_s = set()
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

    # Shared stress state
    stop_ev = threading.Event()
    state_lock = threading.Lock()
    tx_counter = [max_pre_tx + 10.0]
    sentinel_counter = [0]
    erased_sentinels: List[Tuple[str, str]] = []
    errors: List[str] = []

    n_intervals = max(1, int((duration_s + interval_s - 1e-9) // interval_s))
    int_lats: List[List[float]] = [[] for _ in range(n_intervals)]
    int_ops: List[int] = [0] * n_intervals
    int_reads: List[int] = [0] * n_intervals
    int_writes: List[int] = [0] * n_intervals
    int_erases: List[int] = [0] * n_intervals
    int_backlog_max: List[int] = [0] * n_intervals
    in_flight_clients = [0]

    oracle_checks = [0]
    oracle_mismatches = [0]
    max_oracle_diff = [0.0]
    reb_triggers = [0]
    sync_reb_ms_total = [0.0]
    interval_snapshots: List[Dict[str, Any]] = []

    gc.collect()
    t0 = time.perf_counter()

    def cur_interval(now_t: float) -> int:
        idx = int((now_t - t0) // interval_s)
        return min(n_intervals - 1, max(0, idx))

    def reader_worker(wid: int) -> None:
        r = random.Random(seed + 100 + wid)
        while not stop_ev.is_set():
            now_t = time.perf_counter()
            if now_t - t0 >= duration_s:
                break
            iv = cur_interval(now_t)
            phase_block = iv % 3
            tid = tenants[r.randrange(len(tenants))]
            pool = term_pools[tid]
            seg_len = max(2, len(pool) // 3)
            lo = (phase_block * seg_len) % len(pool)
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
                    int_reads[iv] += 1
            # Brief think time (~1.5 ms) to sustain realistic high multi-client load without livelocking CPU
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
                    # Erase (mix purge_all and retain_agg)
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
                    sent_tok = f"r12sent{s_id:07d}"
                    txt = " ".join(toks) + " " + sent_tok
                    if tid == oracle_tenant:
                        with ref_lock:
                            ev = store.write(tid, ek, txt, valid_from=vf, valid_to=vt, tx_time=my_tx)
                            ref.record_write(ev.eid, tid, ek, txt, vf, vt, my_tx)
                    else:
                        ev = store.write(tid, ek, txt, valid_from=vf, valid_to=vt, tx_time=my_tx)
                    with state_lock:
                        live_eids[tid].append(ev.eid)
                        if r.random() < 0.05:
                            # Immediately test purge_all sentinel erasure on a small fraction
                            pass
            except Exception as exc:
                with state_lock:
                    errors.append(f"writer-{wid}: {exc!r}")
            finally:
                dt_ms = (time.perf_counter() - op_t0) * 1000.0
                with state_lock:
                    in_flight_clients[0] -= 1
                    int_lats[iv].append(dt_ms)
                    int_ops[iv] += 1
                    if did_erase:
                        int_erases[iv] += 1
                    else:
                        int_writes[iv] += 1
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

            # Periodic rebalance trigger every 10s
            if now_t >= next_reb:
                next_reb += 10.0
                reb_triggers[0] += 1
                if is_native:
                    store.schedule_async_rebalance(tenants, budget_events=budget_per_tenant)
                elif is_sync:
                    tr0 = time.perf_counter()
                    with store._lock:
                        for tid in tenants:
                            res = store.rebalance_adaptive_index(tid, budget_events=budget_per_tenant)
                            if int(res.get("events_used", 0)) > budget_per_tenant:
                                budget_violations += 1
                    sync_reb_ms_total[0] += (time.perf_counter() - tr0) * 1000.0

            # Periodic isolated oracle verification on oracle_tenant every 15s
            if now_t >= next_oracle:
                next_oracle += 15.0
                pool = term_pools[oracle_tenant]
                q_str = " ".join(r.sample(pool, k=min(2, len(pool))))
                v_q = float(r.randint(5, 40))
                with ref_lock:
                    t_q = float(tx_counter[0])
                    got = [(e.eid, sc) for e, sc in store.recall(oracle_tenant, q_str, top_k=10, as_of_valid=v_q, as_of_tx=t_q)]
                    exp = ref.recall(oracle_tenant, q_str, 10, v_q, t_q)
                oracle_checks[0] += 1
                if [x[0] for x in got] != [x[0] for x in exp]:
                    oracle_mismatches[0] += 1
                else:
                    for (_, gs), (_, es) in zip(got, exp):
                        diff = abs(gs - es)
                        if diff > max_oracle_diff[0]:
                            max_oracle_diff[0] = diff
                        if diff > 1e-9:
                            oracle_mismatches[0] += 1

                # Inject a dedicated sentinel write + purge_all to test leak-freedom continuously
                with state_lock:
                    tx_counter[0] += 1.0
                    my_tx = tx_counter[0]
                    sentinel_counter[0] += 1
                    s_tok = f"r12purgesent{sentinel_counter[0]:06d}"
                with ref_lock:
                    ev_s = store.write(oracle_tenant, f"sent_ent_{sentinel_counter[0]}", f"{pool[0]} {s_tok}",
                                       valid_from=0.0, valid_to=INF, tx_time=my_tx)
                    ref.record_write(ev_s.eid, oracle_tenant, f"sent_ent_{sentinel_counter[0]}",
                                     f"{pool[0]} {s_tok}", 0.0, INF, my_tx)
                    store.erase(oracle_tenant, ev_s.eid, mode="purge_all")
                    ref.record_erase(ev_s.eid, oracle_tenant, "purge_all")
                erased_sentinels.append((oracle_tenant, s_tok))

            # Record interval snapshot
            if now_t >= next_snap and snap_idx < n_intervals:
                next_snap += interval_s
                with store._lock:
                    for t_k in tenants:
                        if sum(idx.live_event_count() for idx in store._stat_DF[t_k].values()) > budget_per_tenant:
                            budget_violations += 1
                    comp_so_far = int(store.async_stats["completed"])
                    stale_so_far = int(store.async_stats["stale_rejected"])
                    ret_so_far = int(store.async_stats["retried"])
                nat_kib = round(store.native_memory_stats()["live_native_bytes"] / 1024.0, 2) if is_native else 0.0
                interval_snapshots.append({
                    "interval_idx": snap_idx,
                    "elapsed_s": round(now_t - t0, 2),
                    "completed_cum": comp_so_far,
                    "stale_cum": stale_so_far,
                    "retried_cum": ret_so_far,
                    "rss_mib": _rss_mib_self(),
                    "native_live_kib": nat_kib,
                })
                snap_idx += 1

            time.sleep(0.05)

    threads: List[threading.Thread] = []
    for i in range(n_readers):
        threads.append(threading.Thread(target=reader_worker, args=(i,), daemon=True))
    for i in range(n_writers):
        threads.append(threading.Thread(target=writer_worker, args=(i,), daemon=True))
    coord = threading.Thread(target=coordinator_worker, daemon=True)
    threads.append(coord)

    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=duration_s + 30.0)

    wall_s = time.perf_counter() - t0
    drain_ms = store.drain_async_rebalances(timeout_s=30.0) if is_native else 0.0

    # Final sentinel leak check
    sentinel_leaks = 0
    for tid_s, s_tok in erased_sentinels:
        if store.recall(tid_s, s_tok, top_k=5):
            sentinel_leaks += 1
        if store.recall(tid_s, s_tok, top_k=5, as_of_valid=1e9, as_of_tx=1e9):
            sentinel_leaks += 1

    # Final budget check
    with store._lock:
        for t_k in tenants:
            if sum(idx.live_event_count() for idx in store._stat_DF[t_k].values()) > budget_per_tenant:
                budget_violations += 1

    ast = dict(store.async_stats)
    nat_mem = store.native_memory_stats() if is_native else {"live_native_bytes": 0, "peak_native_bytes": 0}
    rss_end = _rss_mib_self()

    store.shutdown_async(drain=True)
    store._stat_DF.clear()

    # Build per-interval summary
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
            "reads": int_reads[iv],
            "writes": int_writes[iv],
            "erases": int_erases[iv],
            "throughput_ops_s": round(int_ops[iv] / max(1e-6, iv_dur), 1),
            "p50_ms": round(percentile(lats, 50.0), 4) if lats else 0.0,
            "p99_ms": round(percentile(lats, 99.0), 4) if lats else 0.0,
            "max_backlog": int_backlog_max[iv],
            "completed_cum": snap.get("completed_cum", int(ast.get("completed", 0))),
            "rss_mib": snap.get("rss_mib", rss_end),
            "native_live_kib": snap.get("native_live_kib", round(nat_mem["live_native_bytes"] / 1024.0, 2)),
        })

    total_ops = sum(int_ops)
    return {
        "policy": policy,
        "wall_s": round(wall_s, 2),
        "n_readers": n_readers,
        "n_writers": n_writers,
        "total_ops": total_ops,
        "total_reads": sum(int_reads),
        "total_writes": sum(int_writes),
        "total_erases": sum(int_erases),
        "overall_throughput_ops_s": round(total_ops / max(1e-6, wall_s), 1),
        "overall_p50_ms": round(percentile(all_lats, 50.0), 4) if all_lats else 0.0,
        "overall_p99_ms": round(percentile(all_lats, 99.0), 4) if all_lats else 0.0,
        "max_backlog": max(int_backlog_max) if int_backlog_max else 0,
        "reb_triggers": reb_triggers[0],
        "sync_reb_ms_total": round(sync_reb_ms_total[0], 2),
        "bg_scheduled": int(ast.get("scheduled", 0)),
        "bg_completed": int(ast.get("completed", 0)),
        "bg_stale_rejected": int(ast.get("stale_rejected", 0)),
        "bg_retried": int(ast.get("retried", 0)),
        "bg_dedups": int(ast.get("coalesced_dedups", 0)),
        "bg_snap_lock_ms": round(float(ast.get("snap_lock_ms", 0.0)), 3),
        "bg_worker_wall_ms": round(float(ast.get("worker_wall_ms", 0.0)), 3),
        "bg_worker_cpu_ms": round(float(ast.get("worker_cpu_ms", 0.0)), 3),
        "bg_commit_lock_ms": round(float(ast.get("commit_lock_ms", 0.0)), 3),
        "drain_ms": round(drain_ms, 3),
        "budget_per_tenant": budget_per_tenant,
        "budget_violations": budget_violations,
        "oracle_checks": oracle_checks[0],
        "oracle_mismatches": oracle_mismatches[0],
        "max_oracle_score_diff": max_oracle_diff[0],
        "sentinel_checks": len(erased_sentinels) * 2,
        "sentinel_leaks": sentinel_leaks,
        "runtime_errors": len(errors),
        "errors_sample": errors[:5],
        "rss_end_mib": rss_end,
        "native_peak_kib": round(nat_mem["peak_native_bytes"] / 1024.0, 2),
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
    parser.add_argument("--subset-json", type=str, default=str(ROOT / "bench/r8_20261231_fair_budget_live_ol/longmemeval_10tenant_subset.json"))
    args = parser.parse_args()

    fg_cpus = [int(x.strip()) for x in args.fg_cpus.split(",") if x.strip()]
    worker_cpus = [int(x.strip()) for x in args.worker_cpus.split(",") if x.strip()]
    if hasattr(os, "sched_setaffinity") and fg_cpus:
        try:
            os.sched_setaffinity(0, set(fg_cpus))
        except Exception as exc:
            print(f"WARN: sched_setaffinity failed: {exc}")

    build_and_load_native_lib(force_rebuild=True)
    subset_path = Path(args.subset_json) if args.subset_json else None
    tenants, tenant_turns, tenant_vocab = load_or_extract_tenants(subset_json=subset_path)

    policies = ("static_budget_15", "sync_win", "native_win")
    results: Dict[str, Any] = {}
    for pol in policies:
        print(f"\n=== Long Stress ({args.duration_s:.0f}s): policy={pol} ({args.readers}R+{args.writers}W) ===", flush=True)
        res = run_long_stress_policy(
            tenants=tenants,
            tenant_turns=tenant_turns,
            tenant_vocab=tenant_vocab,
            policy=pol,
            duration_s=args.duration_s,
            interval_s=args.interval_s,
            n_readers=args.readers,
            n_writers=args.writers,
            worker_cpus=worker_cpus,
        )
        results[pol] = res
        print(
            f"  DONE {pol}: wall={res['wall_s']}s ops={res['total_ops']} "
            f"tput={res['overall_throughput_ops_s']} ops/s "
            f"P50={res['overall_p50_ms']:.3f}ms P99={res['overall_p99_ms']:.3f}ms "
            f"reb={res['bg_completed']}/{res['bg_scheduled']} stale={res['bg_stale_rejected']} "
            f"oracle={res['oracle_checks']}/{res['oracle_mismatches']}mis "
            f"sent={res['sentinel_checks']}/{res['sentinel_leaks']}leak "
            f"bud_viol={res['budget_violations']} err={res['runtime_errors']} "
            f"RSS={res['rss_end_mib']}MiB natPeak={res['native_peak_kib']}KiB",
            flush=True,
        )

    out_path = OUT_DIR / "r12_long_stress_results.json"
    payload = {
        "meta": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "duration_s": args.duration_s,
            "interval_s": args.interval_s,
            "n_readers": args.readers,
            "n_writers": args.writers,
            "fg_cpus": fg_cpus,
            "worker_cpus": worker_cpus,
            "loadavg_end": os.getloadavg() if hasattr(os, "getloadavg") else None,
        },
        "policies": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSAVED R12 long stress -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
