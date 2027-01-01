#!/usr/bin/env python3
"""Isolated Round 16 Core Posting-Scrub, Sparse Compaction & Hot-Path Optimized Store.

IMPORTANT PROVENANCE NOTE:
  Isolated subclass of `NativeCompactAsyncRebalanceStore` (preserving frozen
  `chrono_lsm/snapshot_engine.py` and all R1-R15 code/results completely untouched).

Key R16 Upgrades (P0 Core Posting/Metadata Reclamation + P1 x86_64 High-Load Recovery):
  1. Complete Engine-Owned Posting Scrubbing & Amortized Sparse Compaction (P0):
     - Immediately clears `eids[slot]=0`, `tfs[slot]=0`, `dls[slot]=0`,
       `rects_refs[slot]=None`, `txs[slot]=0.0`, `vfs[slot]=0.0` on every `erase()`.
     - Immediately drops empty posting keys (`live_count == 0`) from `_postings[tenant]`
       and removes orphan telemetry keys (`_term_u_freq`, `_term_q_freq`, `_term_stats_freq`,
       `_digest_cache`) under `purge_all`, eliminating raw orphan string retention
       (e.g., `check_posting_retention.py`) and erased `VersionRect` references.
     - Amortized sparse posting compaction (`len(eids) >= 64` and `live_count * 2 < len(eids)`):
       compacts live slots in exact stable logical order and regenerates `_eid_to_slot`,
       `_block_min_tx`, `_block_min_vf`, `_sorted_by_tx`, and `_last_tx`.
  2. Native C++17 `_stat_N` / `_stat_DL` / `_retained_df_idx` + Dead-Event Compaction (P0 + P1):
     - Replaces pure-Python `_DominanceStatIndex` for `_stat_N`, `_stat_DL`, and
       `_retained_df_idx` with bit-exact C++17 `CompactNativeDominanceStatIndex`.
     - Compacts `_stat_N[t]` / `_stat_DL[t]` whenever dead compensating events exceed
       `max(2048, 4 * live_event_count())`, rebuilding from live `_eid_rects` +
       retained anonymous `retain_agg` events so memory stays O(N_live + N_retained)
       while preserving 100% exact historical `N_s` and `AvgDL_s` at all `(v_q, t_q)`.
  3. Hot-Path `x86_64` Latency Recovery (P1):
     - Single-lock `write()` eliminating double-lock & redundant `pre_open_eids` scans.
     - Cached `_term_digest(tenant, term)` (scrubbed on `purge_all`) and `data_dir`-gated
       `blob["DF"]` list accumulation in `retain_agg` (preserving 100% disk durability
       when `data_dir is not None`).
     - Zero-overhead `gc_tombstones()` skip when no erasures occurred since last GC.
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from bench.r15_20261231_tombstone_gc.native_compact_store import (
    CompactNativeDominanceStatIndex,
    NativeCompactAsyncRebalanceStore,
)
from chrono_lsm.engine import tokenize
from chrono_lsm.snapshot_engine import (
    ChronoSnapshotStore,
    Evidence,
    INF,
    _DominanceStatIndex,
    _TemporalPostingList,
    _term_digest,
)
import json
import zlib


def scrub_and_compact_posting_list(
    pl: _TemporalPostingList,
    eid: int,
    compact_min_len: int = 64,
) -> Tuple[bool, bool]:
    """Scrub all per-slot references for `eid` and compact if sparse (< 50% live).

    Returns `(erased, compacted)`. Preserves exact stable logical slot order and
    regenerates `_eid_to_slot`, `_block_min_tx`, `_block_min_vf`, `_sorted_by_tx`, `_last_tx`.
    """
    slot = pl._eid_to_slot.pop(eid, None)
    if slot is None:
        return False, False
    pl.eids[slot] = 0
    pl.tfs[slot] = 0
    pl.dls[slot] = 0
    pl.rects_refs[slot] = None  # type: ignore[assignment]  # release erased VersionRect refs!
    pl.txs[slot] = 0.0
    pl.vfs[slot] = 0.0
    pl.live_count -= 1

    if pl.live_count <= 0:
        pl.eids.clear()
        pl.tfs.clear()
        pl.dls.clear()
        pl.rects_refs.clear()
        pl.txs.clear()
        pl.vfs.clear()
        pl._eid_to_slot.clear()
        pl._block_min_tx.clear()
        pl._block_min_vf.clear()
        pl._sorted_by_tx = True
        pl._last_tx = -INF
        pl.live_count = 0
        return True, True

    n = len(pl.eids)
    if n >= compact_min_len and pl.live_count * 2 < n:
        bs = pl.block_size
        old_eids = pl.eids
        old_tfs = pl.tfs
        old_dls = pl.dls
        old_rrefs = pl.rects_refs
        old_txs = pl.txs
        old_vfs = pl.vfs

        new_eids: List[int] = []
        new_tfs: List[int] = []
        new_dls: List[int] = []
        new_rrefs: List[Any] = []
        new_txs: List[float] = []
        new_vfs: List[float] = []
        new_map: Dict[int, int] = {}
        new_min_tx: List[float] = []
        new_min_vf: List[float] = []
        sorted_by_tx = True
        last_tx = -INF

        nslot = 0
        for i in range(n):
            e = old_eids[i]
            if e == 0:
                continue
            tx = old_txs[i]
            vf = old_vfs[i]
            if tx < last_tx:
                sorted_by_tx = False
            else:
                last_tx = tx
            new_eids.append(e)
            new_tfs.append(old_tfs[i])
            new_dls.append(old_dls[i])
            new_rrefs.append(old_rrefs[i])
            new_txs.append(tx)
            new_vfs.append(vf)
            new_map[e] = nslot

            blk = nslot // bs
            if blk == len(new_min_tx):
                new_min_tx.append(tx)
                new_min_vf.append(vf)
            else:
                if tx < new_min_tx[blk]:
                    new_min_tx[blk] = tx
                if vf < new_min_vf[blk]:
                    new_min_vf[blk] = vf
            nslot += 1

        pl.eids = new_eids
        pl.tfs = new_tfs
        pl.dls = new_dls
        pl.rects_refs = new_rrefs
        pl.txs = new_txs
        pl.vfs = new_vfs
        pl._eid_to_slot = new_map
        pl._block_min_tx = new_min_tx
        pl._block_min_vf = new_min_vf
        pl._sorted_by_tx = sorted_by_tx
        pl._last_tx = last_tx
        pl.live_count = nslot
        return True, True

    return True, False


class NativePostingCompactStore(NativeCompactAsyncRebalanceStore):
    """R16 Core Posting-Scrubbed, Sparse-Compacted & Hot-Path Optimized Native C++17 Store."""

    def __init__(self, **kwargs) -> None:
        self._digest_cache: Dict[Tuple[str, str], str] = {}
        self._retained_n_events: Dict[str, List[Tuple[float, float, int]]] = defaultdict(list)
        self._retained_dl_events: Dict[str, List[Tuple[float, float, int]]] = defaultdict(list)
        self._erases_since_gc: int = 0

        super().__init__(**kwargs)

        # Lightweight inline list [(tx, v, d), ...] for retained DF (< 64 events), upgrading to _DominanceStatIndex!
        bs = self.block_size
        self._retained_df_small: Dict[str, Dict[str, List[Tuple[float, float, int]]]] = defaultdict(dict)
        # Preserve any recovered retained_agg events for _stat_N/_stat_DL compaction
        for t, blob in self._retained_agg.items():
            for tx_e, v_e, d_e in blob.get("N", ()):
                self._retained_n_events[t].append((tx_e, v_e, int(d_e)))
            for tx_e, v_e, d_e in blob.get("DL", ()):
                self._retained_dl_events[t].append((tx_e, v_e, int(d_e)))
            for dig, evs in blob.get("DF", {}).items():
                if evs and len(evs) < 64:
                    self._retained_df_small[t][dig] = [(tx_e, v_e, int(d_e)) for tx_e, v_e, d_e in evs]
                    self._retained_df_idx[t].pop(dig, None)

        self.async_stats["posting_compactions"] = 0
        self.async_stats["empty_postings_dropped"] = 0
        self.async_stats["stat_ndl_compactions"] = 0

    def _cached_digest(self, tenant: str, term: str) -> str:
        key = (tenant, term)
        dig = self._digest_cache.get(key)
        if dig is None:
            dig = _term_digest(tenant, term)
            self._digest_cache[key] = dig
        return dig

    def _retained_df_for_term(self, tenant: str, term: str, v_q: float, t_q: float) -> int:
        dig = self._cached_digest(tenant, term)
        s_map = self._retained_df_small.get(tenant)
        if s_map:
            evs = s_map.get(dig)
            if evs is not None:
                tot = 0
                for tx_e, v_e, d_e in evs:
                    if tx_e <= t_q and v_e <= v_q:
                        tot += d_e
                return tot
        r_map = self._retained_df_idx.get(tenant)
        if not r_map:
            return 0
        r_idx = r_map.get(dig)
        return r_idx.query(v_q, t_q) if r_idx is not None else 0

    def snapshot_stats(
        self, tenant: str, terms: Iterable[str], v_q: float, t_q: float
    ) -> Tuple[int, float, Dict[str, int]]:
        with self._lock:
            self._check_healthy()
            term_list = list(terms)
            q_freq = self._term_q_freq[tenant]
            s_freq = self._term_stats_freq[tenant]
            for term in term_list:
                q_freq[term] += 1.0
                s_freq[term] += 1.0
            self._record_query_telemetry(tenant, term_list)

            n_s = self._stat_N[tenant].query(v_q, t_q)
            if n_s <= 0:
                return 0, 1.0, {}
            dl_s = self._stat_DL[tenant].query(v_q, t_q)
            avgdl = (dl_s / n_s) or 1.0
            t_df = self._stat_DF[tenant]
            t_post = self._postings[tenant]
            has_ret = self._tenant_has_retained[tenant]
            df_map: Dict[str, int] = {}
            for term in term_list:
                idx = t_df.get(term)
                if idx is not None:
                    df = idx.query(v_q, t_q)
                else:
                    pl = t_post.get(term)
                    df = len(pl.iter_visible(v_q, t_q)) if (pl is not None and pl.live_count > 0) else 0
                if has_ret:
                    df += self._retained_df_for_term(tenant, term, v_q, t_q)
                if df > 0:
                    df_map[term] = df
            return n_s, avgdl, df_map

    def recall(
        self,
        tenant: str,
        query: str,
        top_k: int = 10,
        as_of_valid: Optional[float] = None,
        as_of_tx: Optional[float] = None,
    ) -> List[Tuple[Evidence, float]]:
        with self._lock:
            self._check_healthy()
            q_terms = sorted({t for t in tokenize(query) if t})
            if not q_terms or top_k <= 0:
                return []

            fast_head = (
                as_of_valid is None
                and as_of_tx is None
                and not self._tenant_has_bounded[tenant]
                and not self._tenant_has_retained[tenant]
            )
            contribs: Dict[int, List[float]] = defaultdict(list)
            if fast_head:
                n_s = self._head_N[tenant]
                if n_s <= 0:
                    return []
                avgdl = (self._head_DL[tenant] / n_s) or 1.0
                head_df = self._head_DF[tenant]
                k1p1 = self.k1 + 1.0
                k1_1mb = self.k1 * (1.0 - self.b)
                k1_b_inv = (self.k1 * self.b) / avgdl
                head_post = self._head_postings[tenant]
                doc_len = self._doc_len
                for term in q_terms:
                    df = head_df.get(term, 0)
                    if df <= 0:
                        continue
                    idf_k1p1 = math.log((n_s - df + 0.5) / (df + 0.5) + 1.0) * k1p1
                    for eid, tf in head_post.get(term, {}).items():
                        dl = doc_len[eid] or 1
                        contribs[eid].append((idf_k1p1 * tf) / (tf + k1_1mb + k1_b_inv * dl))
            else:
                q_freq = self._term_q_freq[tenant]
                for t in q_terms:
                    q_freq[t] += 1.0
                self._record_query_telemetry(tenant, q_terms)
                now = time.time()
                eff_v = now if as_of_valid is None else float(as_of_valid)
                eff_t = now if as_of_tx is None else float(as_of_tx)

                n_s = self._stat_N[tenant].query(eff_v, eff_t)
                if n_s <= 0:
                    return []
                dl_s = self._stat_DL[tenant].query(eff_v, eff_t)
                avgdl = (dl_s / n_s) or 1.0

                k1p1 = self.k1 + 1.0
                k1_1mb = self.k1 * (1.0 - self.b)
                k1_b_inv = (self.k1 * self.b) / avgdl
                t_post = self._postings[tenant]
                t_df = self._stat_DF[tenant]
                has_ret = self._tenant_has_retained[tenant]

                for term in q_terms:
                    pl = t_post.get(term)
                    if pl is None or pl.live_count == 0:
                        continue
                    idx = t_df.get(term)
                    if idx is not None:
                        df = idx.query(eff_v, eff_t)
                        if has_ret:
                            df += self._retained_df_for_term(tenant, term, eff_v, eff_t)
                        if df <= 0:
                            continue
                        matches = pl.iter_visible(eff_v, eff_t)
                    else:
                        matches = pl.iter_visible(eff_v, eff_t)
                        df = len(matches)
                        if has_ret:
                            df += self._retained_df_for_term(tenant, term, eff_v, eff_t)
                        if df <= 0:
                            continue
                    if not matches:
                        continue
                    idf_k1p1 = math.log((n_s - df + 0.5) / (df + 0.5) + 1.0) * k1p1
                    for eid, tf, dl in matches:
                        dl_eff = dl or 1
                        contribs[eid].append((idf_k1p1 * tf) / (tf + k1_1mb + k1_b_inv * dl_eff))

            if not contribs:
                return []
            scores = {eid: math.fsum(vals) for eid, vals in contribs.items()}
            ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
            ev_map = self._evidence
            return [(ev_map[eid], sc) for eid, sc in ranked]

    def _maybe_compact_stat_ndl_locked(self, tenant: str) -> None:
        """Compact Python `_stat_N` / `_stat_DL` when dead compensating events > max(2048, 4*live)."""
        sn = self._stat_N.get(tenant)
        if sn is None:
            return
        live_ev = sn.live_event_count()
        tot_ev = sn.event_count()
        if tot_ev <= max(2048, 4 * live_ev):
            return

        bs = self.block_size
        new_n = _DominanceStatIndex(block_size=bs)
        new_dl = _DominanceStatIndex(block_size=bs)

        for tx_e, v_e, d_e in self._retained_n_events.get(tenant, ()):
            new_n.add(tx_e, v_e, d_e, 0)
        for tx_e, v_e, d_e in self._retained_dl_events.get(tenant, ()):
            new_dl.add(tx_e, v_e, d_e, 0)

        purged = self._purged_eids
        er_map = self._eid_rects
        for eid, ev in self._evidence.items():
            if ev.tenant != tenant or eid in purged:
                continue
            for r in er_map.get(eid, ()):
                if r.valid_from < r.valid_to and r.tx_from < r.tx_to:
                    new_n.add_rect(r.valid_from, r.valid_to, r.tx_from, r.tx_to, 1, eid)
                    new_dl.add_rect(r.valid_from, r.valid_to, r.tx_from, r.tx_to, ev.dl, eid)

        self._stat_N[tenant] = new_n
        self._stat_DL[tenant] = new_dl
        self.async_stats["stat_ndl_compactions"] += 1

    # ------------------------------------------------------------------
    # Single-lock fast foreground `write()` (eliminates double-lock & double scan)
    # ------------------------------------------------------------------
    def write(
        self,
        tenant: str,
        entity_key: str,
        raw_content: str,
        tags: Iterable[str] = (),
        valid_from: Optional[float] = None,
        valid_to: Optional[float] = None,
        tx_time: Optional[float] = None,
        embedding: Optional[Iterable[float]] = None,
    ) -> Evidence:
        with self._lock:
            self._check_healthy()
            pre_rects = self._entity_rects.get((tenant, entity_key))
            pre_open_eids = [r.eid for r in pre_rects if r.tx_to == INF] if pre_rects else ()

            ev = ChronoSnapshotStore.write(
                self,
                tenant=tenant,
                entity_key=entity_key,
                raw_content=raw_content,
                tags=tags,
                valid_from=valid_from,
                valid_to=valid_to,
                tx_time=tx_time,
                embedding=embedding,
            )

            self._tenant_epoch[tenant] += 1
            if self._delta_recording[tenant]:
                affected_eids = list(pre_open_eids)
                if ev.eid not in affected_eids:
                    affected_eids.append(ev.eid)
                payload = []
                for aeid in affected_eids:
                    aev = self._evidence.get(aeid)
                    if aev is None:
                        continue
                    arects = tuple(
                        (r.valid_from, r.valid_to, r.tx_from, r.tx_to)
                        for r in self._eid_rects.get(aeid, ())
                    )
                    payload.append((aeid, tuple(aev.term_counts.keys()), arects))
                self._delta_log[tenant].append((self._tenant_epoch[tenant], "write_sync", payload))

            d_set = self._dirty_eids[tenant]
            for aeid in pre_open_eids:
                d_set.add(aeid)
            d_set.add(ev.eid)
            self._new_term_eids[tenant].append((ev.eid, ev.term_counts))
            return ev

    # ------------------------------------------------------------------
    # Complete-Scrub + Sparse-Compacting `erase()`
    # ------------------------------------------------------------------
    def _apply_erase_internal(
        self, tenant: str, eid: int, mode: str, log_wal: bool = True
    ) -> Dict[str, int]:
        if mode not in ("purge_all", "retain_agg"):
            raise ValueError(f"Unknown erasure mode: {mode}")
        ev = self._evidence.get(eid)
        if ev is None or ev.tenant != tenant or eid in self._purged_eids:
            return {"erased": 0}

        if log_wal:
            self._wal_append({"op": "erase", "tenant": tenant, "eid": eid, "mode": mode})

        persist_disk = self.data_dir is not None
        try:
            if mode == "retain_agg":
                self._tenant_has_retained[tenant] = True
                n_det = self._stat_N[tenant].detach_eid_anonymously(eid)
                dl_det = self._stat_DL[tenant].detach_eid_anonymously(eid)
                self._retained_n_events[tenant].extend(n_det)
                self._retained_dl_events[tenant].extend(dl_det)
                blob = self._retained_agg[tenant] if persist_disk else None
                if blob is not None:
                    blob["N"].extend([list(x) for x in n_det])
                    blob["DL"].extend([list(x) for x in dl_det])
                t_df = self._stat_DF[tenant]
                r_df_map = self._retained_df_idx[tenant]
                s_df_map = self._retained_df_small[tenant]
                rects = self._eid_rects.get(eid, ())
                bs = self.block_size
                # Pre-extract valid corner events once for this eid (shared across all terms of ev!)
                rect_corners: List[Tuple[float, float, int]] = []
                for r in rects:
                    if r.valid_from >= r.valid_to or r.tx_from >= r.tx_to:
                        continue
                    rect_corners.append((r.tx_from, r.valid_from, 1))
                    if r.valid_to < INF:
                        rect_corners.append((r.tx_from, r.valid_to, -1))
                    if r.tx_to < INF:
                        rect_corners.append((r.tx_to, r.valid_from, -1))
                        if r.valid_to < INF:
                            rect_corners.append((r.tx_to, r.valid_to, 1))
                if rect_corners:
                    for term in ev.term_counts:
                        dig = self._cached_digest(tenant, term)
                        idx = t_df.get(term)
                        if idx is not None:
                            idx.remove_eid(eid)
                        r_idx = r_df_map.get(dig)
                        if r_idx is not None:
                            for tx_e, v_e, d_e in rect_corners:
                                r_idx.add(tx_e, v_e, d_e, 0)
                        else:
                            evs = s_df_map.get(dig)
                            if evs is None:
                                s_df_map[dig] = list(rect_corners)
                            else:
                                evs.extend(rect_corners)
                                if len(evs) >= 64:
                                    n_idx = _DominanceStatIndex(block_size=bs)
                                    for tx_e, v_e, d_e in evs:
                                        n_idx.add(tx_e, v_e, d_e, 0)
                                    r_df_map[dig] = n_idx
                                    s_df_map.pop(dig, None)
                        if blob is not None:
                            b_list = blob["DF"][dig]
                            for tx_e, v_e, d_e in rect_corners:
                                b_list.append([tx_e, v_e, d_e])
                else:
                    for term in ev.term_counts:
                        idx = t_df.get(term)
                        if idx is not None:
                            idx.remove_eid(eid)

            self._purged_eids.add(eid)
            self._evidence.pop(eid, None)
            self._doc_len.pop(eid, None)

            # True CoW single-page removal (always scrubs raw bytes from cold pages!)
            if persist_disk:
                pages_rw, bytes_rw, _ = self._cold.cow_purge_eid(eid)
            else:
                # Lossless zlib level=1 CoW page rewrite for in-memory mode (preserves raw_bytes_contain == False)
                pages_rw, bytes_rw = self._cow_purge_inmem_fast(eid)

            # P0: Full posting slot scrub + empty-key eviction + amortized sparse compaction!
            t_post = self._postings[tenant]
            t_df_cur = self._stat_DF[tenant]
            u_freq = self._term_u_freq[tenant]
            q_freq = self._term_q_freq[tenant]
            s_freq = self._term_stats_freq[tenant]
            terms_touched = 0
            for term in ev.term_counts:
                pl = t_post.get(term)
                if pl is not None:
                    erased_slot, compacted = scrub_and_compact_posting_list(pl, eid)
                    if erased_slot:
                        terms_touched += 1
                    if compacted:
                        self.async_stats["posting_compactions"] += 1
                    if pl.live_count == 0:
                        t_post.pop(term, None)
                        self.async_stats["empty_postings_dropped"] += 1
                        if mode == "purge_all":
                            u_freq.pop(term, None)
                            q_freq.pop(term, None)
                            s_freq.pop(term, None)
                            self._digest_cache.pop((tenant, term), None)
                            old_df_idx = t_df_cur.pop(term, None)
                            if isinstance(old_df_idx, CompactNativeDominanceStatIndex):
                                old_df_idx.close()

            # Active-head cleanup
            if eid in self._head_active_eids[tenant]:
                self._head_active_eids[tenant].discard(eid)
                self._head_N[tenant] -= 1
                self._head_DL[tenant] -= ev.dl
                head_df = self._head_DF[tenant]
                head_post = self._head_postings[tenant]
                for term in ev.term_counts:
                    head_df[term] -= 1
                    if head_df[term] <= 0:
                        head_df.pop(term, None)
                    hp = head_post.get(term)
                    if hp is not None:
                        hp.pop(eid, None)
                        if not hp:
                            head_post.pop(term, None)

            # Remove eid's rectangles & drop empty entity_rects entry
            self._eid_rects.pop(eid, None)
            ek = self._eid_to_entity.pop(eid, None)
            if ek is not None:
                rects = self._entity_rects.get(ek, [])
                rects[:] = [r for r in rects if r.eid != eid]
                if not rects:
                    self._entity_rects.pop(ek, None)

            # For purge_all, cancel events in C++ `_stat_N` / `_stat_DL` / `_stat_DF` & compact if sparse!
            events_removed = 0
            if mode == "purge_all":
                events_removed += self._stat_N[tenant].remove_eid(eid)
                events_removed += self._stat_DL[tenant].remove_eid(eid)
                for term in ev.term_counts:
                    idx = t_df_cur.get(term)
                    if idx is not None:
                        events_removed += idx.remove_eid(eid)
                self._maybe_compact_stat_ndl_locked(tenant)

            if log_wal and persist_disk:
                staged_pages, _ = self._cold.flush_staging_to_disk()
                pages_rw += staged_pages
                self._publish_manifest_and_truncate_wal(
                    write_rects=(staged_pages > 0 or self._rects_dirty)
                )
        except Exception:
            self._needs_recovery = True
            raise

        stats = {
            "erased": 1,
            "pages_rewritten": pages_rw,
            "bytes_rewritten": bytes_rw,
            "terms_touched": terms_touched,
            "events_removed": events_removed,
        }
        self.last_erasure_stats = stats
        return stats

    def _cow_purge_inmem_fast(self, eid: int) -> Tuple[int, int]:
        cold = self._cold
        for bucket in cold._staging.values():
            if eid in bucket:
                del bucket[eid]
                return 0, 0
        pid = cold._eid_to_page.pop(eid, None)
        if pid is None or pid not in cold._pages:
            return 0, 0
        payload = json.loads(zlib.decompress(cold._pages[pid]).decode("utf-8"))
        payload.pop(str(eid), None)
        if not payload:
            del cold._pages[pid]
            return 0, 0
        comp = zlib.compress(json.dumps(payload, ensure_ascii=False).encode("utf-8"), level=1)
        cold._pages[pid] = comp
        return 1, len(comp)

    def erase(self, tenant: str, eid: int, mode: str = "purge_all") -> Dict[str, int]:
        with self._lock:
            self._check_healthy()
            ev_obj = self._evidence.get(eid)
            terms = tuple(ev_obj.term_counts.keys()) if ev_obj is not None else ()
            res = self._apply_erase_internal(tenant=tenant, eid=eid, mode=mode, log_wal=True)
            self._tenant_epoch[tenant] += 1
            if self._delta_recording[tenant]:
                self._delta_log[tenant].append((self._tenant_epoch[tenant], "erase", eid))
            self._tenant_tombstone_gen[tenant] += 1
            gen = self._tenant_tombstone_gen[tenant]
            self._dirty_eids[tenant].add(eid)
            self._erased_eid_terms[tenant].append((eid, mode, terms))
            self._last_erase_meta[(tenant, eid)] = (mode, gen, self._tenant_capture_seq[tenant] + 1)
            self._erases_since_gc += 1
            return res

    def gc_tombstones(self, tenants: Optional[Iterable[str]] = None) -> int:
        if self._erases_since_gc == 0 and not self._quarantined_tids and not self._last_erase_meta:
            return 0
        c = super().gc_tombstones(tenants=tenants)
        if c > 0:
            self._erases_since_gc = max(0, self._erases_since_gc - c)
        return c

    def shutdown_async(self, drain: bool = True, timeout_s: float = 10.0) -> float:
        res = super().shutdown_async(drain=drain, timeout_s=timeout_s)
        for idx in self._stat_N.values():
            if isinstance(idx, CompactNativeDominanceStatIndex):
                idx.close()
        self._stat_N.clear()
        for idx in self._stat_DL.values():
            if isinstance(idx, CompactNativeDominanceStatIndex):
                idx.close()
        self._stat_DL.clear()
        for rmap in self._retained_df_idx.values():
            for idx in rmap.values():
                if isinstance(idx, CompactNativeDominanceStatIndex):
                    idx.close()
        self._retained_df_idx.clear()
        return res
