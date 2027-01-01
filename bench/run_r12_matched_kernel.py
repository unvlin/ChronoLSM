"""R12 Same-Kernel 2x2 Ablation, Cumulative Break-Even Replay & 5x RSS Replication Study.

Produces:
  1. bench/r12_matched_kernel_results.json   (full metrics + metadata.snapshot_engine_sha256)
  2. paper/generated_r12_tables.tex          (\\TableRTwelveKernelAndBreakEven, zero hardcoded metrics)
  3. paper/generated_r12_numbers.tex         (\\NumRTwelve... macros)

Supports:
  - `--regen-only`: deterministically regenerate `.tex` files from existing JSON.
  - `--rss-worker <design> <regime>`: isolated subprocess worker for Study 3 RSS measurement.

Studies:
  - Study 1 (Top-1 P1): True Same-Kernel 2x2 Factorial Ablation (K1, K2, K3, K4) inside ONE
    unified columnar query-execution class `_UnifiedKernelIndex` with identical arrays, BM25
    scoring, candidate sorting, and shared (N, DL) dominance stats across 4 revision regimes x
    3 seeds x 150 rotated queries at 30K docs, 1,500 entities.
  - Study 2 (Top-2 P1): Actual Cumulative Physical-Design Break-Even Replay on Medium & High
    Retroactive (30K docs, 1,500 entities, seed 83101) up to Q = 10,000 queries for Designs A, B, C.
  - Study 3 (P1-1): 5x Randomized-Order Isolated-Process Post-Build RSS Replication (90 fresh
    subprocesses across 3 designs x 6 regimes) + clean on-disk decomposition (cold pages, rects,
    manifest, total).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chrono_lsm.engine import BM25_B, BM25_K1, tokenize
from chrono_lsm.snapshot_engine import (
    ChronoSnapshotStore,
    INF,
    VersionRect,
    _DominanceStatIndex,
)
from bench.run_v2_paper_suite import (
    build_zipf_vocab,
    collect_env_metadata,
    percentile,
    sample_zipf_doc,
)
from bench.run_r11_physical_study import (
    PerRectIndexDesign,
    REVISION_REGIMES,
    STUDY_B_REGIMES,
    _check_exact_pair,
    _deep_sizeof,
    _generate_correlation_stream,
    _generate_seed_queries,
    _generate_shared_base_ops,
    _materialize_revision_stream,
    _measure_rss_mib,
)


# ---------------------------------------------------------------------------
# Study 1: Unified Same-Kernel 5-Configuration Ablation (K1-K5)
# ---------------------------------------------------------------------------


KERNEL_SPECS = (
    ("K1", False, False, False),  # Flat columnar, tx-early-stop only
    ("K2", True, False, False),   # Shared columnar, tx-early-stop only
    ("K3", False, True, False),   # Flat columnar + 2-bound lower pruning (matched to K4)
    ("K4", True, True, False),    # Shared columnar + 2-bound lower pruning
    ("K5", False, True, True),    # Flat columnar + 4-bound upper+lower pruning
)
KERNEL_SPEC_MAP = {k: (ps, lp, up) for k, ps, lp, up in KERNEL_SPECS}


def latency_overhead_pct(shared_ms: float, flat_ms: float) -> float:
    """Exact percentage latency overhead of shared vs flat postings: 100 * (shared / flat - 1)."""
    if flat_ms <= 0.0:
        raise ValueError("Flat latency must be positive")
    return 100.0 * (shared_ms / flat_ms - 1.0)


class _UnifiedKernelPostingList:
    """Columnar temporal posting list parameterized by (posting_sharing, lower_prune, upper_prune)."""

    __slots__ = (
        "posting_sharing",
        "lower_prune",
        "upper_prune",
        "block_size",
        "eids",
        "tfs",
        "dls",
        "rrefs",
        "tx_froms",
        "vf_froms",
        "block_min_tx",
        "block_max_tt",
        "block_min_vf",
        "block_max_vt",
    )

    def __init__(
        self,
        posting_sharing: bool,
        lower_prune: bool,
        upper_prune: bool,
        block_size: int = 128,
    ) -> None:
        if posting_sharing and upper_prune:
            raise ValueError("upper_prune is only valid for flat per-rectangle postings")
        self.posting_sharing = posting_sharing
        self.lower_prune = lower_prune
        self.upper_prune = upper_prune
        self.block_size = block_size
        self.eids: List[int] = []
        self.tfs: List[int] = []
        self.dls: List[int] = []
        # Per-rect (posting_sharing=False): VersionRect; Evidence-sharing (True): List[VersionRect]
        self.rrefs: List[object] = []
        self.tx_froms: List[float] = []
        self.vf_froms: List[float] = []
        self.block_min_tx: List[float] = []
        self.block_max_tt: List[float] = []
        self.block_min_vf: List[float] = []
        self.block_max_vt: List[float] = []

    def append_rect(self, eid: int, tf: int, dl: int, rect: VersionRect) -> None:
        slot = len(self.eids)
        tx = rect.tx_from
        vf = rect.valid_from
        self.eids.append(eid)
        self.tfs.append(tf)
        self.dls.append(dl)
        self.rrefs.append(rect)
        self.tx_froms.append(tx)
        self.vf_froms.append(vf)
        if self.lower_prune or self.upper_prune:
            blk = slot // self.block_size
            if self.lower_prune:
                if blk == len(self.block_min_tx):
                    self.block_min_tx.append(tx)
                    self.block_min_vf.append(vf)
                else:
                    if tx < self.block_min_tx[blk]:
                        self.block_min_tx[blk] = tx
                    if vf < self.block_min_vf[blk]:
                        self.block_min_vf[blk] = vf
            if self.upper_prune:
                tt = rect.tx_to
                vt = rect.valid_to
                if blk == len(self.block_max_tt):
                    self.block_max_tt.append(tt)
                    self.block_max_vt.append(vt)
                else:
                    if tt > self.block_max_tt[blk]:
                        self.block_max_tt[blk] = tt
                    if vt > self.block_max_vt[blk]:
                        self.block_max_vt[blk] = vt

    def append_shared(
        self, eid: int, tf: int, dl: int, rects: List[VersionRect], tx0: float, vf0: float
    ) -> None:
        slot = len(self.eids)
        self.eids.append(eid)
        self.tfs.append(tf)
        self.dls.append(dl)
        self.rrefs.append(rects)
        self.tx_froms.append(tx0)
        self.vf_froms.append(vf0)
        if self.lower_prune:
            blk = slot // self.block_size
            if blk == len(self.block_min_tx):
                self.block_min_tx.append(tx0)
                self.block_min_vf.append(vf0)
            else:
                if tx0 < self.block_min_tx[blk]:
                    self.block_min_tx[blk] = tx0
                if vf0 < self.block_min_vf[blk]:
                    self.block_min_vf[blk] = vf0

    def iter_visible(self, v_q: float, t_q: float) -> List[Tuple[int, int, int]]:
        n = len(self.eids)
        if n == 0:
            return []
        eids = self.eids
        tfs = self.tfs
        dls = self.dls
        rrefs = self.rrefs
        txs = self.tx_froms
        vfs = self.vf_froms
        out: List[Tuple[int, int, int]] = []

        if not self.posting_sharing:
            # Per-rectangle postings: K1 (no block prune), K3 (2-bound lower), K5 (4-bound lower+upper)
            if not self.lower_prune and not self.upper_prune:
                for i in range(n):
                    if txs[i] > t_q:
                        break
                    if vfs[i] > v_q:
                        continue
                    r = rrefs[i]
                    if t_q < r.tx_to and v_q < r.valid_to:  # type: ignore[attr-defined]
                        out.append((eids[i], tfs[i], dls[i]))
                return out
            bs = self.block_size
            min_txs = self.block_min_tx
            min_vfs = self.block_min_vf
            if not self.upper_prune:
                # K3: 2-bound lower pruning (identical rule to K4)
                for b in range(len(min_txs)):
                    if min_txs[b] > t_q:
                        break
                    if min_vfs[b] > v_q:
                        continue
                    s = b * bs
                    e = s + bs
                    if e > n:
                        e = n
                    for i in range(s, e):
                        if txs[i] > t_q:
                            return out
                        if vfs[i] > v_q:
                            continue
                        r = rrefs[i]
                        if t_q < r.tx_to and v_q < r.valid_to:  # type: ignore[attr-defined]
                            out.append((eids[i], tfs[i], dls[i]))
                return out
            # K5: 4-bound lower + upper pruning
            max_tts = self.block_max_tt
            max_vts = self.block_max_vt
            for b in range(len(min_txs)):
                if min_txs[b] > t_q:
                    break
                if max_tts[b] <= t_q:
                    continue
                if min_vfs[b] > v_q:
                    continue
                if max_vts[b] <= v_q:
                    continue
                s = b * bs
                e = s + bs
                if e > n:
                    e = n
                for i in range(s, e):
                    if txs[i] > t_q:
                        return out
                    if vfs[i] > v_q:
                        continue
                    r = rrefs[i]
                    if t_q < r.tx_to and v_q < r.valid_to:  # type: ignore[attr-defined]
                        out.append((eids[i], tfs[i], dls[i]))
            return out

        # Evidence-sharing postings: K2 (no block prune), K4 (2-bound lower pruning)
        if not self.lower_prune:
            for i in range(n):
                if txs[i] > t_q:
                    break
                if vfs[i] > v_q:
                    continue
                rects = rrefs[i]
                n_r = len(rects)  # type: ignore[arg-type]
                if n_r == 1:
                    r0 = rects[0]  # type: ignore[index]
                    if r0.tx_from <= t_q < r0.tx_to and r0.valid_from <= v_q < r0.valid_to:
                        out.append((eids[i], tfs[i], dls[i]))
                elif n_r > 1:
                    for r in rects:  # type: ignore[attr-defined]
                        if r.tx_from <= t_q < r.tx_to and r.valid_from <= v_q < r.valid_to:
                            out.append((eids[i], tfs[i], dls[i]))
                            break
            return out

        bs = self.block_size
        min_txs = self.block_min_tx
        min_vfs = self.block_min_vf
        for b in range(len(min_txs)):
            if min_txs[b] > t_q:
                break
            if min_vfs[b] > v_q:
                continue
            s = b * bs
            e = s + bs
            if e > n:
                e = n
            for i in range(s, e):
                if txs[i] > t_q:
                    return out
                if vfs[i] > v_q:
                    continue
                rects = rrefs[i]
                n_r = len(rects)  # type: ignore[arg-type]
                if n_r == 1:
                    r0 = rects[0]  # type: ignore[index]
                    if r0.tx_from <= t_q < r0.tx_to and r0.valid_from <= v_q < r0.valid_to:
                        out.append((eids[i], tfs[i], dls[i]))
                elif n_r > 1:
                    for r in rects:  # type: ignore[attr-defined]
                        if r.tx_from <= t_q < r.tx_to and r.valid_from <= v_q < r.valid_to:
                            out.append((eids[i], tfs[i], dls[i]))
                            break
        return out

    def count_work(self, v_q: float, t_q: float) -> Tuple[int, int, Set[int]]:
        """Exact (posting_visits, rect_probes, matched_eids) for this posting list."""
        n = len(self.eids)
        if n == 0:
            return 0, 0, set()
        eids = self.eids
        rrefs = self.rrefs
        txs = self.tx_froms
        vfs = self.vf_froms
        p_vis = 0
        r_chk = 0
        cands: Set[int] = set()

        if not self.posting_sharing:
            if not self.lower_prune and not self.upper_prune:
                for i in range(n):
                    p_vis += 1
                    if txs[i] > t_q:
                        break
                    if vfs[i] > v_q:
                        continue
                    r_chk += 1
                    r = rrefs[i]
                    if t_q < r.tx_to and v_q < r.valid_to:  # type: ignore[attr-defined]
                        cands.add(eids[i])
                return p_vis, r_chk, cands
            bs = self.block_size
            min_txs = self.block_min_tx
            min_vfs = self.block_min_vf
            if not self.upper_prune:
                for b in range(len(min_txs)):
                    if min_txs[b] > t_q:
                        break
                    if min_vfs[b] > v_q:
                        continue
                    s = b * bs
                    e = min(s + bs, n)
                    for i in range(s, e):
                        p_vis += 1
                        if txs[i] > t_q:
                            return p_vis, r_chk, cands
                        if vfs[i] > v_q:
                            continue
                        r_chk += 1
                        r = rrefs[i]
                        if t_q < r.tx_to and v_q < r.valid_to:  # type: ignore[attr-defined]
                            cands.add(eids[i])
                return p_vis, r_chk, cands
            max_tts = self.block_max_tt
            max_vts = self.block_max_vt
            for b in range(len(min_txs)):
                if min_txs[b] > t_q:
                    break
                if max_tts[b] <= t_q or min_vfs[b] > v_q or max_vts[b] <= v_q:
                    continue
                s = b * bs
                e = min(s + bs, n)
                for i in range(s, e):
                    p_vis += 1
                    if txs[i] > t_q:
                        return p_vis, r_chk, cands
                    if vfs[i] > v_q:
                        continue
                    r_chk += 1
                    r = rrefs[i]
                    if t_q < r.tx_to and v_q < r.valid_to:  # type: ignore[attr-defined]
                        cands.add(eids[i])
            return p_vis, r_chk, cands

        if not self.lower_prune:
            for i in range(n):
                p_vis += 1
                if txs[i] > t_q:
                    break
                if vfs[i] > v_q:
                    continue
                for r in rrefs[i]:  # type: ignore[attr-defined]
                    r_chk += 1
                    if r.tx_from <= t_q < r.tx_to and r.valid_from <= v_q < r.valid_to:
                        cands.add(eids[i])
                        break
            return p_vis, r_chk, cands

        bs = self.block_size
        min_txs = self.block_min_tx
        min_vfs = self.block_min_vf
        for b in range(len(min_txs)):
            if min_txs[b] > t_q:
                break
            if min_vfs[b] > v_q:
                continue
            s = b * bs
            e = min(s + bs, n)
            for i in range(s, e):
                p_vis += 1
                if txs[i] > t_q:
                    return p_vis, r_chk, cands
                if vfs[i] > v_q:
                    continue
                for r in rrefs[i]:  # type: ignore[attr-defined]
                    r_chk += 1
                    if r.tx_from <= t_q < r.tx_to and r.valid_from <= v_q < r.valid_to:
                        cands.add(eids[i])
                        break
        return p_vis, r_chk, cands


class _UnifiedKernelIndex:
    """Single unified columnar query-execution class for the 5-config ablation (K1-K5).

    All 5 configurations share 100% identical:
      - Python columnar arrays,
      - Temporal predicate checks,
      - BM25 scoring (`sorted(q_terms)` + `math.fsum`),
      - Candidate sorting `(-score, eid)[:top_k]` and return type `List[Tuple[int, float]]`,
      - Shared `(N, DL)` dominance stats from the same frozen `ChronoSnapshotStore`.
    """

    def __init__(
        self,
        es: Optional[ChronoSnapshotStore],
        tenant: str,
        posting_sharing: bool,
        lower_prune: bool,
        upper_prune: bool,
        block_size: int = 128,
        k1: float = BM25_K1,
        b: float = BM25_B,
    ) -> None:
        self.posting_sharing = posting_sharing
        self.lower_prune = lower_prune
        self.upper_prune = upper_prune
        self.block_size = block_size
        self.k1 = k1
        self.b = b
        self._postings: Dict[str, _UnifiedKernelPostingList] = {}

        if es is None:
            self._stat_N = None  # type: ignore[assignment]
            self._stat_DL = None  # type: ignore[assignment]
            return

        self._stat_N: _DominanceStatIndex = es._stat_N[tenant]
        self._stat_DL: _DominanceStatIndex = es._stat_DL[tenant]

        if not posting_sharing:
            # Per-rectangle columnar postings in strict tx-append order
            all_rects: List[VersionRect] = []
            for (t, _ek), rlist in es._entity_rects.items():
                if t == tenant:
                    all_rects.extend(rlist)
            all_rects.sort(key=lambda r: (r.tx_from, r.rect_id))
            for r in all_rects:
                ev = es._evidence[r.eid]
                dl = ev.dl
                for term, tf in ev.term_counts.items():
                    pl = self._postings.get(term)
                    if pl is None:
                        pl = _UnifiedKernelPostingList(
                            posting_sharing=False,
                            lower_prune=lower_prune,
                            upper_prune=upper_prune,
                            block_size=block_size,
                        )
                        self._postings[term] = pl
                    pl.append_rect(r.eid, tf, dl, r)
        else:
            # Evidence-sharing columnar postings: 1 entry per (eid, term) in strict write/tx order
            eids_sorted = sorted(
                eid for eid, ev in es._evidence.items() if ev.tenant == tenant
            )
            for eid in eids_sorted:
                ev = es._evidence[eid]
                rects = es._eid_rects[eid]
                tx0 = min(r.tx_from for r in rects)
                vf0 = min(r.valid_from for r in rects)
                dl = ev.dl
                for term, tf in ev.term_counts.items():
                    pl = self._postings.get(term)
                    if pl is None:
                        pl = _UnifiedKernelPostingList(
                            posting_sharing=True,
                            lower_prune=lower_prune,
                            upper_prune=upper_prune,
                            block_size=block_size,
                        )
                        self._postings[term] = pl
                    pl.append_shared(eid, tf, dl, rects, tx0, vf0)

    @classmethod
    def from_minimal(
        cls,
        all_rects: List[VersionRect],
        eid_rects: Dict[int, List[VersionRect]],
        ev_terms: Dict[int, Tuple[int, Dict[str, int]]],
        posting_sharing: bool,
        lower_prune: bool,
        upper_prune: bool,
        block_size: int = 128,
    ) -> "_UnifiedKernelIndex":
        """Build a standalone kernel directly from minimal rects + term counts (no ChronoSnapshotStore)."""
        idx = cls(
            es=None,
            tenant="t0",
            posting_sharing=posting_sharing,
            lower_prune=lower_prune,
            upper_prune=upper_prune,
            block_size=block_size,
        )
        postings = idx._postings
        if not posting_sharing:
            for r in all_rects:
                dl, tc = ev_terms[r.eid]
                for term, tf in tc.items():
                    pl = postings.get(term)
                    if pl is None:
                        pl = _UnifiedKernelPostingList(
                            posting_sharing=False,
                            lower_prune=lower_prune,
                            upper_prune=upper_prune,
                            block_size=block_size,
                        )
                        postings[term] = pl
                    pl.append_rect(r.eid, tf, dl, r)
        else:
            for eid in sorted(ev_terms.keys()):
                dl, tc = ev_terms[eid]
                rects = eid_rects[eid]
                tx0 = min(r.tx_from for r in rects)
                vf0 = min(r.valid_from for r in rects)
                for term, tf in tc.items():
                    pl = postings.get(term)
                    if pl is None:
                        pl = _UnifiedKernelPostingList(
                            posting_sharing=True,
                            lower_prune=lower_prune,
                            upper_prune=upper_prune,
                            block_size=block_size,
                        )
                        postings[term] = pl
                    pl.append_shared(eid, tf, dl, rects, tx0, vf0)
        return idx

    def recall(
        self,
        query: str,
        top_k: int = 10,
        as_of_valid: float = 0.0,
        as_of_tx: float = 0.0,
    ) -> List[Tuple[int, float]]:
        q_terms = sorted({t for t in tokenize(query) if t})
        if not q_terms or top_k <= 0:
            return []
        n_s = self._stat_N.query(as_of_valid, as_of_tx)
        if n_s <= 0:
            return []
        dl_s = self._stat_DL.query(as_of_valid, as_of_tx)
        avgdl = (dl_s / n_s) or 1.0
        k1p1 = self.k1 + 1.0
        k1_1mb = self.k1 * (1.0 - self.b)
        k1_b_inv = (self.k1 * self.b) / avgdl

        contribs: Dict[int, List[float]] = defaultdict(list)
        postings = self._postings
        for term in q_terms:
            pl = postings.get(term)
            if pl is None:
                continue
            matches = pl.iter_visible(as_of_valid, as_of_tx)
            df = len(matches)
            if df == 0:
                continue
            idf_k1p1 = math.log((n_s - df + 0.5) / (df + 0.5) + 1.0) * k1p1
            for eid, tf, dl in matches:
                contribs[eid].append((idf_k1p1 * tf) / (tf + k1_1mb + k1_b_inv * (dl or 1)))
        if not contribs:
            return []
        scored = [(eid, math.fsum(vals)) for eid, vals in contribs.items()]
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        return scored[:top_k]

    def count_work(self, query: str, as_of_valid: float, as_of_tx: float) -> Tuple[int, int, int]:
        q_terms = sorted({t for t in tokenize(query) if t})
        p_vis = 0
        r_chk = 0
        cands: Set[int] = set()
        for term in q_terms:
            pl = self._postings.get(term)
            if pl is None:
                continue
            pv, rc, cs = pl.count_work(as_of_valid, as_of_tx)
            p_vis += pv
            r_chk += rc
            cands.update(cs)
        return p_vis, r_chk, len(cands)


def run_study_1_same_kernel_2x2(words: List[str], cdf: List[float]) -> dict:
    """Study 1: Clean 5-Configuration Same-Kernel Ablation (K1, K2, K3, K4, K5)."""
    n_docs = 30000
    n_entities = 1500
    vf_mod = 3000
    n_queries = 150
    seeds = (83101, 83102, 83103)

    seed_base_ops = {
        seed: _generate_shared_base_ops(words, cdf, seed, n_docs, n_entities, vf_mod)
        for seed in seeds
    }
    seed_queries = {
        seed: _generate_seed_queries(words, seed, n_docs, vf_mod, n_queries)
        for seed in seeds
    }

    k_order_base = tuple(k for k, _, _, _ in KERNEL_SPECS)

    regimes_out: List[dict] = []
    for reg in REVISION_REGIMES:
        per_seed_rows: List[dict] = []
        total_exact_hits = 0
        total_q = len(seeds) * n_queries
        max_score_diff_reg = 0.0

        for seed in seeds:
            ops = _materialize_revision_stream(seed_base_ops[seed], reg["mode"], reg["p_fin"])
            qlist = seed_queries[seed]

            gc.collect()
            es = ChronoSnapshotStore(
                block_size=256,
                posting_block_size=128,
                cold_page_size=64,
                df_promote_threshold=32,
                adaptive_budget_events=0,
            )
            for ek, txt, vf, vt, tx in ops:
                es.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)

            kernels: Dict[str, _UnifiedKernelIndex] = {}
            for kname, ps, lp, up in KERNEL_SPECS:
                kernels[kname] = _UnifiedKernelIndex(
                    es,
                    "t0",
                    posting_sharing=ps,
                    lower_prune=lp,
                    upper_prune=up,
                    block_size=128,
                )

            lat: Dict[str, List[float]] = {k: [] for k in k_order_base}
            exact_hits = 0
            max_err = 0.0

            for qi, (q, vq, tq) in enumerate(qlist):
                rot = qi % 5
                order = k_order_base[rot:] + k_order_base[:rot]
                res_map: Dict[str, List[Tuple[int, float]]] = {}
                for kn in order:
                    t0 = time.perf_counter()
                    res_map[kn] = kernels[kn].recall(q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                    lat[kn].append((time.perf_counter() - t0) * 1000.0)

                ref = res_map["K1"]
                ok_all = True
                for kn in ("K2", "K3", "K4", "K5"):
                    ok_pair, err_pair = _check_exact_pair(ref, res_map[kn])
                    if not ok_pair:
                        ok_all = False
                    if err_pair > max_err:
                        max_err = err_pair
                if ok_all:
                    exact_hits += 1

            assert exact_hits == n_queries, f"Study1 {reg['key']} seed={seed}: exact {exact_hits}/{n_queries}"
            assert max_err < 1e-12, f"Study1 {reg['key']} seed={seed}: max_err={max_err}"
            total_exact_hits += exact_hits
            if max_err > max_score_diff_reg:
                max_score_diff_reg = max_err

            # Work counters (exact)
            pvis: Dict[str, List[int]] = {k: [] for k in k_order_base}
            rchk: Dict[str, List[int]] = {k: [] for k in k_order_base}
            for q, vq, tq in qlist:
                c_ref = None
                for kn in k_order_base:
                    pv, rc, cc = kernels[kn].count_work(q, vq, tq)
                    if c_ref is None:
                        c_ref = cc
                    else:
                        assert cc == c_ref, f"Study1 {reg['key']} seed={seed}: cand mismatch {kn}={cc} vs K1={c_ref}"
                    pvis[kn].append(pv)
                    rchk[kn].append(rc)

            per_seed_rows.append(
                {
                    "seed": seed,
                    "k1_p50_ms": percentile(lat["K1"], 50),
                    "k2_p50_ms": percentile(lat["K2"], 50),
                    "k3_p50_ms": percentile(lat["K3"], 50),
                    "k4_p50_ms": percentile(lat["K4"], 50),
                    "k5_p50_ms": percentile(lat["K5"], 50),
                    "k1_p99_ms": round(percentile(lat["K1"], 99), 3),
                    "k2_p99_ms": round(percentile(lat["K2"], 99), 3),
                    "k3_p99_ms": round(percentile(lat["K3"], 99), 3),
                    "k4_p99_ms": round(percentile(lat["K4"], 99), 3),
                    "k5_p99_ms": round(percentile(lat["K5"], 99), 3),
                    "k1_pvis": round(statistics.mean(pvis["K1"]), 1),
                    "k2_pvis": round(statistics.mean(pvis["K2"]), 1),
                    "k3_pvis": round(statistics.mean(pvis["K3"]), 1),
                    "k4_pvis": round(statistics.mean(pvis["K4"]), 1),
                    "k5_pvis": round(statistics.mean(pvis["K5"]), 1),
                    "k4_rchk": round(statistics.mean(rchk["K4"]), 1),
                    "exact_agreement": round(exact_hits / n_queries, 4),
                    "max_score_diff": max_err,
                }
            )

            del kernels, es, ops
            gc.collect()

        k1_p50 = statistics.mean(x["k1_p50_ms"] for x in per_seed_rows)
        k2_p50 = statistics.mean(x["k2_p50_ms"] for x in per_seed_rows)
        k3_p50 = statistics.mean(x["k3_p50_ms"] for x in per_seed_rows)
        k4_p50 = statistics.mean(x["k4_p50_ms"] for x in per_seed_rows)
        k5_p50 = statistics.mean(x["k5_p50_ms"] for x in per_seed_rows)

        k2_ovh_vs_k1 = latency_overhead_pct(k2_p50, k1_p50)
        k4_ovh_vs_k3 = latency_overhead_pct(k4_p50, k3_p50)

        row = {
            "key": reg["key"],
            "label": reg["label"],
            "p_fin": reg["p_fin"],
            "k1_p50_ms": k1_p50,
            "k2_p50_ms": k2_p50,
            "k3_p50_ms": k3_p50,
            "k4_p50_ms": k4_p50,
            "k5_p50_ms": k5_p50,
            "k2_overhead_vs_k1_pct": k2_ovh_vs_k1,
            "k4_overhead_vs_k3_pct": k4_ovh_vs_k3,
            "gain_sharing": round(k1_p50 / max(1e-9, k2_p50), 2),
            "gain_pruning": round(k1_p50 / max(1e-9, k3_p50), 2),
            "gain_4bound": round(k1_p50 / max(1e-9, k5_p50), 2),
            "gain_upper_prune": round(k3_p50 / max(1e-9, k5_p50), 2),
            "gain_combined": round(k1_p50 / max(1e-9, k4_p50), 2),
            "gain_sharing_with_pruning": round(k3_p50 / max(1e-9, k4_p50), 2),
            "k1_pvis": round(statistics.mean(x["k1_pvis"] for x in per_seed_rows), 1),
            "k2_pvis": round(statistics.mean(x["k2_pvis"] for x in per_seed_rows), 1),
            "k3_pvis": round(statistics.mean(x["k3_pvis"] for x in per_seed_rows), 1),
            "k4_pvis": round(statistics.mean(x["k4_pvis"] for x in per_seed_rows), 1),
            "k5_pvis": round(statistics.mean(x["k5_pvis"] for x in per_seed_rows), 1),
            "k4_rchk": round(statistics.mean(x["k4_rchk"] for x in per_seed_rows), 1),
            "exact_agreement": round(total_exact_hits / total_q, 4),
            "max_score_diff": max_score_diff_reg,
            "per_seed": per_seed_rows,
        }
        regimes_out.append(row)
        print(
            f"[Study1-5Cfg] {reg['key']:14s}: "
            f"P50 K1={k1_p50:.3f} K2={k2_p50:.3f} K3={k3_p50:.3f} K4={k4_p50:.3f} K5={k5_p50:.3f} ms | "
            f"K2Ovh={k2_ovh_vs_k1:+.1f}% K4Ovh={k4_ovh_vs_k3:+.1f}% "
            f"K1/K2={row['gain_sharing']:.2f}x K3/K4={row['gain_sharing_with_pruning']:.2f}x "
            f"K1/K5={row['gain_4bound']:.2f}x | "
            f"Pvis K1={row['k1_pvis']:.0f} K2={row['k2_pvis']:.0f} K4={row['k4_pvis']:.0f} K5={row['k5_pvis']:.0f}",
            flush=True,
        )

    return {
        "n_docs": n_docs,
        "n_entities": n_entities,
        "n_queries_per_seed": n_queries,
        "seeds": list(seeds),
        "regimes": regimes_out,
    }


# ---------------------------------------------------------------------------
# Study 1B: Standalone Same-Kernel Space-Latency Pareto Frontier (K1-K5)
# ---------------------------------------------------------------------------


STUDY_1B_REGIMES = [
    {"key": "full_replace", "label": "Full Replacement", "n_docs": 30000, "n_entities": 1500, "seeds": (83101, 83102, 83103)},
    {"key": "suffix_replace", "label": "Suffix Replacement", "n_docs": 30000, "n_entities": 1500, "seeds": (83101, 83102, 83103)},
    {"key": "mid_retro", "label": "Medium Retroactive", "n_docs": 30000, "n_entities": 1500, "seeds": (83101, 83102, 83103)},
    {"key": "high_retro", "label": "High Retroactive", "n_docs": 30000, "n_entities": 1500, "seeds": (83101, 83102, 83103)},
    {"key": "pos_corr", "label": "Positive Correlation", "n_docs": 20000, "n_entities": 1000, "seeds": (13001, 13002, 13003)},
]


def _generate_correlation_stream_seeded(
    words: List[str], cdf: List[float], corr_mode: str, seed: int
) -> List[Tuple[str, str, float, float, float]]:
    """Seeded 20K-doc Positive/Negative Correlation stream matching R8 Exp 1 geometry."""
    assert corr_mode in ("pos_corr", "neg_corr")
    n_docs = 20000
    n_entities = 1000
    vf_mod = 2000
    p_fin = 0.5

    geom = random.Random(seed)
    seen_ent: Set[str] = set()
    geom_ops: List[Tuple[str, float, float, float]] = []
    for i in range(n_docs):
        ek = f"ent_{i % n_entities}"
        tx = float(1000 + i)
        if ek not in seen_ent:
            seen_ent.add(ek)
            vf, vt = 1.0, INF
        else:
            vf = float(1 + geom.randint(0, vf_mod))
            width = geom.randint(20, 200)
            vt = vf + float(width) if geom.random() < p_fin else INF
        geom_ops.append((ek, vf, vt, tx))

    sim_entity_rects: Dict[str, List[list]] = defaultdict(list)
    eid_rect_counts: List[int] = [0] * n_docs
    for i, (ek, vf, vt, tx) in enumerate(geom_ops):
        rects = sim_entity_rects[ek]
        new_rects: List[list] = []
        for r in rects:
            if r[3] < INF:
                continue
            ov_l = max(r[1], vf)
            ov_r = min(r[2], vt)
            if ov_l >= ov_r:
                continue
            r[3] = tx
            if r[1] < vf:
                new_rects.append([r[0], r[1], vf, INF])
                eid_rect_counts[r[0]] += 1
            if vt < r[2]:
                new_rects.append([r[0], vt, r[2], INF])
                eid_rect_counts[r[0]] += 1
        new_rects.append([i, vf, vt, INF])
        eid_rect_counts[i] += 1
        rects.extend(new_rects)

    doc_rng = random.Random(seed + 1)
    doc_pool: List[Tuple[int, str]] = []
    for _ in range(n_docs):
        if doc_rng.random() < 0.5:
            txt = sample_zipf_doc(doc_rng, words, cdf, 4, 8)
        else:
            txt = sample_zipf_doc(doc_rng, words, cdf, 22, 42)
        u_i = len(set(tokenize(txt)))
        doc_pool.append((u_i, txt))

    docs_by_u = sorted(doc_pool, key=lambda x: x[0])
    slots_by_r = sorted(range(n_docs), key=lambda idx: (eid_rect_counts[idx], idx))
    assigned_txt: List[str] = [""] * n_docs
    for rank, slot in enumerate(slots_by_r):
        if corr_mode == "pos_corr":
            assigned_txt[slot] = docs_by_u[rank][1]
        else:
            assigned_txt[slot] = docs_by_u[n_docs - 1 - rank][1]

    return [
        (ek, assigned_txt[i], vf, vt, tx)
        for i, (ek, vf, vt, tx) in enumerate(geom_ops)
    ]


def _build_stream_for_regime_with_seed(
    regime_key: str, seed: int
) -> List[Tuple[str, str, float, float, float]]:
    words, cdf = build_zipf_vocab(10000, alpha=1.1)
    if regime_key in ("pos_corr", "neg_corr"):
        return _generate_correlation_stream_seeded(words, cdf, regime_key, seed)
    reg_cfg = {r["key"]: r for r in REVISION_REGIMES}[regime_key]
    base_ops = _generate_shared_base_ops(
        words, cdf, seed=seed, n_docs=30000, n_entities=1500, vf_mod=3000
    )
    return _materialize_revision_stream(base_ops, reg_cfg["mode"], reg_cfg["p_fin"])


def _build_minimal_rects_and_terms(
    ops: List[Tuple[str, str, float, float, float]]
) -> Tuple[List[VersionRect], Dict[int, List[VersionRect]], Dict[int, Tuple[int, Dict[str, int]]]]:
    """Minimal rectangle-only splitter matching ChronoSnapshotStore.write without allocating postings/pages."""
    entity_rects: Dict[str, List[VersionRect]] = defaultdict(list)
    eid_rects: Dict[int, List[VersionRect]] = defaultdict(list)
    all_rects: List[VersionRect] = []
    ev_terms: Dict[int, Tuple[int, Dict[str, int]]] = {}
    next_eid = 1
    next_rect_id = 1

    for ek, txt, vf, vt, tx in ops:
        eid = next_eid
        next_eid += 1
        counts = dict(Counter(tokenize(txt)))
        dl = sum(counts.values())
        ev_terms[eid] = (dl, counts)

        rects = entity_rects[ek]
        new_rects: List[VersionRect] = []
        for r in rects:
            if r.tx_to < INF:
                continue
            ov_l = r.valid_from if r.valid_from >= vf else vf
            ov_r = r.valid_to if r.valid_to <= vt else vt
            if ov_l >= ov_r:
                continue
            r.tx_to = tx
            if r.valid_from < vf:
                rem = VersionRect(
                    rect_id=next_rect_id,
                    eid=r.eid,
                    tenant="t0",
                    entity_key=ek,
                    valid_from=r.valid_from,
                    valid_to=vf,
                    tx_from=tx,
                    tx_to=INF,
                )
                next_rect_id += 1
                new_rects.append(rem)
            if vt < r.valid_to:
                rem = VersionRect(
                    rect_id=next_rect_id,
                    eid=r.eid,
                    tenant="t0",
                    entity_key=ek,
                    valid_from=vt,
                    valid_to=r.valid_to,
                    tx_from=tx,
                    tx_to=INF,
                )
                next_rect_id += 1
                new_rects.append(rem)

        r_new = VersionRect(
            rect_id=next_rect_id,
            eid=eid,
            tenant="t0",
            entity_key=ek,
            valid_from=vf,
            valid_to=vt,
            tx_from=tx,
            tx_to=INF,
        )
        next_rect_id += 1
        new_rects.append(r_new)

        for nr in new_rects:
            rects.append(nr)
            eid_rects[nr.eid].append(nr)
            all_rects.append(nr)

    all_rects.sort(key=lambda r: (r.tx_from, r.rect_id))
    return all_rects, dict(eid_rects), ev_terms


def _run_kernel_rss_worker(kernel_name: str, regime_key: str, seed: int) -> dict:
    """Isolated-process worker measuring standalone RSS & deep bytes of one _UnifiedKernelIndex."""
    assert kernel_name in KERNEL_SPEC_MAP, f"Unknown kernel {kernel_name}"
    ps, lp, up = KERNEL_SPEC_MAP[kernel_name]

    ops = _build_stream_for_regime_with_seed(regime_key, seed)
    all_rects, eid_rects, ev_terms = _build_minimal_rects_and_terms(ops)
    rect_count = len(all_rects)
    del ops
    gc.collect()

    base_rss_mib, _ = _measure_rss_mib()

    kernel = _UnifiedKernelIndex.from_minimal(
        all_rects=all_rects,
        eid_rects=eid_rects,
        ev_terms=ev_terms,
        posting_sharing=ps,
        lower_prune=lp,
        upper_prune=up,
        block_size=128,
    )
    gc.collect()

    total_rss_mib, peak_rss_mib = _measure_rss_mib()
    incr_rss_mib = max(0.0, total_rss_mib - base_rss_mib)

    seen_rects: Set[int] = set()
    rect_bytes = _deep_sizeof(all_rects, seen_rects)
    posting_bytes = _deep_sizeof(kernel._postings, seen_rects)
    mib = 1024.0 * 1024.0

    del kernel, all_rects, eid_rects, ev_terms
    return {
        "kernel": kernel_name,
        "regime": regime_key,
        "seed": seed,
        "rect_count": rect_count,
        "base_rss_mib": round(base_rss_mib, 2),
        "total_rss_mib": round(total_rss_mib, 2),
        "peak_rss_mib": round(peak_rss_mib, 2),
        "incr_rss_mib": round(incr_rss_mib, 2),
        "posting_mib": round(posting_bytes / mib, 2),
        "rect_mib": round(rect_bytes / mib, 2),
    }


def run_study_1b_kernel_pareto_rss(study_1: dict) -> dict:
    """Study 1B: 3x Replicated Standalone Same-Kernel Space-Latency Pareto Frontier across K1-K5."""
    script_path = Path(__file__).resolve()
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"

    k_names = tuple(k for k, _, _, _ in KERNEL_SPECS)
    jobs: List[Tuple[str, str, int]] = [
        (kn, reg["key"], seed)
        for reg in STUDY_1B_REGIMES
        for seed in reg["seeds"]
        for kn in k_names
    ]
    rng = random.Random(13001)
    rng.shuffle(jobs)

    raw: Dict[str, Dict[str, Dict[int, dict]]] = {
        reg["key"]: {kn: {} for kn in k_names} for reg in STUDY_1B_REGIMES
    }
    t0 = time.perf_counter()
    for idx, (kn, rkey, seed) in enumerate(jobs, 1):
        out = subprocess.check_output(
            [sys.executable, "-B", str(script_path), "--kernel-rss-worker", kn, rkey, str(seed)],
            cwd=str(ROOT),
            env=env,
            text=True,
        ).strip()
        rec = json.loads(out.splitlines()[-1])
        raw[rkey][kn][seed] = rec
        if idx % 15 == 0 or idx == len(jobs):
            print(
                f"[Study1B-ParetoRSS-3x] completed {idx}/{len(jobs)} isolated kernel subprocesses "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    s1_by_key = {r["key"]: r for r in study_1["regimes"]}
    regimes_out: List[dict] = []
    for reg in STUDY_1B_REGIMES:
        rkey = reg["key"]
        reg_seeds = list(reg["seeds"])
        # Verify identical rect_count across K1-K5 for every seed
        for seed in reg_seeds:
            rcs = {raw[rkey][kn][seed]["rect_count"] for kn in k_names}
            assert len(rcs) == 1, f"Study1B {rkey} seed={seed}: inconsistent rect_count {rcs}"

        kmap_agg: Dict[str, dict] = {}
        for kn in k_names:
            runs = [raw[rkey][kn][s] for s in reg_seeds]
            incr_runs = [r["incr_rss_mib"] for r in runs]
            tot_runs = [r["total_rss_mib"] for r in runs]
            post_runs = [r["posting_mib"] for r in runs]
            rect_mib_runs = [r["rect_mib"] for r in runs]
            kmap_agg[kn] = {
                "seeds": reg_seeds,
                "incr_rss_runs_mib": incr_runs,
                "incr_rss_median_mib": round(statistics.median(incr_runs), 2),
                "incr_rss_min_mib": round(min(incr_runs), 2),
                "incr_rss_max_mib": round(max(incr_runs), 2),
                "total_rss_runs_mib": tot_runs,
                "total_rss_median_mib": round(statistics.median(tot_runs), 2),
                "posting_mib_median": round(statistics.median(post_runs), 2),
                "rect_mib_median": round(statistics.median(rect_mib_runs), 2),
            }

        k1_incr = kmap_agg["K1"]["incr_rss_median_mib"]
        k2_incr = kmap_agg["K2"]["incr_rss_median_mib"]
        k3_incr = kmap_agg["K3"]["incr_rss_median_mib"]
        k4_incr = kmap_agg["K4"]["incr_rss_median_mib"]
        k5_incr = kmap_agg["K5"]["incr_rss_median_mib"]

        k1_tot = kmap_agg["K1"]["total_rss_median_mib"]
        k2_tot = kmap_agg["K2"]["total_rss_median_mib"]
        k1_post = kmap_agg["K1"]["posting_mib_median"]
        k2_post = kmap_agg["K2"]["posting_mib_median"]

        k2_vs_k1_incr_red = (k1_incr - k2_incr) / max(1e-9, k1_incr) * 100.0
        k4_vs_k1_incr_red = (k1_incr - k4_incr) / max(1e-9, k1_incr) * 100.0
        k2_vs_k1_tot_red = (k1_tot - k2_tot) / max(1e-9, k1_tot) * 100.0
        k2_vs_k1_post_red = (k1_post - k2_post) / max(1e-9, k1_post) * 100.0
        k4_vs_k3_incr_red = (k3_incr - k4_incr) / max(1e-9, k3_incr) * 100.0

        rect_counts_by_seed = [raw[rkey]["K1"][s]["rect_count"] for s in reg_seeds]
        s1_row = s1_by_key.get(rkey)
        row = {
            "key": rkey,
            "label": reg["label"],
            "n_docs": reg["n_docs"],
            "n_entities": reg["n_entities"],
            "seeds": reg_seeds,
            "rect_count_runs": rect_counts_by_seed,
            "rect_count": int(round(statistics.median(rect_counts_by_seed))),
            "k2_vs_k1_incr_red_pct": round(k2_vs_k1_incr_red, 1),
            "k4_vs_k1_incr_red_pct": round(k4_vs_k1_incr_red, 1),
            "k2_vs_k1_total_red_pct": round(k2_vs_k1_tot_red, 1),
            "k2_vs_k1_posting_mib_red_pct": round(k2_vs_k1_post_red, 1),
            "k4_vs_k3_incr_red_pct": round(k4_vs_k3_incr_red, 1),
            "k2_overhead_vs_k1_pct": s1_row["k2_overhead_vs_k1_pct"] if s1_row else None,
            "k4_overhead_vs_k3_pct": s1_row["k4_overhead_vs_k3_pct"] if s1_row else None,
            "k1_k2_p50_ratio": s1_row["gain_sharing"] if s1_row else None,
            "k3_k4_p50_ratio": s1_row["gain_sharing_with_pruning"] if s1_row else None,
            "kernels": kmap_agg,
        }
        regimes_out.append(row)
        print(
            f"[Study1B-Summary3x] {rkey:14s}: "
            f"MedIncrRSS K1={k1_incr:.1f} K2={k2_incr:.1f} K3={k3_incr:.1f} K4={k4_incr:.1f} K5={k5_incr:.1f} MiB | "
            f"K2vsK1 IncrRed={k2_vs_k1_incr_red:+.1f}% K4vsK1={k4_vs_k1_incr_red:+.1f}% "
            f"TotRed={k2_vs_k1_tot_red:+.1f}% PostMiB({k1_post:.1f}->{k2_post:.1f}, {k2_vs_k1_post_red:+.1f}%)",
            flush=True,
        )

    return {
        "n_replications": 3,
        "total_subprocesses": len(jobs),
        "regimes": regimes_out,
    }


# ---------------------------------------------------------------------------
# Study 2: Actual Cumulative Physical-Design Break-Even Replay (Q = 10,000)
# ---------------------------------------------------------------------------


def _generate_stationary_replay_queries(
    words: List[str], seed: int, n_docs: int = 30000, vf_mod: int = 3000, n_queries: int = 10000
) -> List[Tuple[str, float, float]]:
    """Stationary 1/3 head, 1/3 mid, 1/3 tail Zipf query stream so every Q-checkpoint has identical mix."""
    q_rng = random.Random(seed + 7000)
    out: List[Tuple[str, float, float]] = []
    for qi in range(n_queries):
        bucket = qi % 3
        pool = words[0:15] if bucket == 0 else (words[40:151] if bucket == 1 else words[500:2001])
        q = " ".join(q_rng.sample(pool, k=2))
        vq = float(q_rng.randint(10, vf_mod - 10))
        tq = float(1000 + q_rng.randint(int(n_docs * 0.2), int(n_docs * 0.85)))
        out.append((q, vq, tq))
    return out


def _compute_breakeven_from_diff(
    diff_ms: Sequence[float],
) -> Tuple[Optional[int], Optional[int]]:
    """Return (first_q, sustained_q) where diff_ms[q] <= 0.0 for 1-indexed query counts."""
    n = len(diff_ms) - 1  # index 0 is Q=0 (build only)
    first_q: Optional[int] = None
    for q in range(1, n + 1):
        if diff_ms[q] <= 0.0:
            first_q = q
            break

    # Sustained: smallest q in 1..n such that diff_ms[k] <= 0.0 for all k in q..n
    if diff_ms[n] > 0.0:
        sustained_q: Optional[int] = None
    else:
        sustained_q = n
        for q in range(n, 0, -1):
            if diff_ms[q] <= 0.0:
                sustained_q = q
            else:
                break
    return first_q, sustained_q


def _compute_breakeven(
    cum_c: List[float], cum_other: List[float]
) -> Tuple[Optional[int], Optional[int]]:
    """Return (first_q, sustained_q) where cum_c[q] <= cum_other[q] for 1-indexed query counts."""
    diff = [cum_c[q] - cum_other[q] for q in range(len(cum_c))]
    return _compute_breakeven_from_diff(diff)


def _median_be(vals: List[Optional[int]]) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """Compute (median, min, max) over per-seed break-even query counts (None if any seed > q_total)."""
    if any(v is None for v in vals):
        return None, None, None
    ints = sorted(int(v) for v in vals if v is not None)
    return int(round(statistics.median(ints))), ints[0], ints[-1]


def run_study_2_breakeven_replay(words: List[str], cdf: List[float]) -> dict:
    """Study 2: Decoupled 3-seed cumulative physical-design break-even replay (Q = 5,000, 100% exactness)."""
    n_docs = 30000
    n_entities = 1500
    vf_mod = 3000
    seeds = (83101, 83102, 83103)
    q_total = 5000
    checkpoints = (0, 500, 1000, 2000, 3000, 5000)
    sample_stride = 1  # 100% full exactness verification on all Q queries per seed

    seed_base_ops = {
        seed: _generate_shared_base_ops(words, cdf, seed, n_docs, n_entities, vf_mod)
        for seed in seeds
    }
    seed_queries = {
        seed: _generate_stationary_replay_queries(words, seed, n_docs, vf_mod, q_total)
        for seed in seeds
    }

    build_orders = {
        83101: ("A", "B", "C"),
        83102: ("B", "C", "A"),
        83103: ("C", "A", "B"),
    }

    target_regs = [r for r in REVISION_REGIMES if r["key"] in ("mid_retro", "high_retro")]
    regimes_out: List[dict] = []

    for reg in target_regs:
        per_seed_rows: List[dict] = []
        total_checked = 0
        total_hits = 0
        max_err_reg = 0.0

        for seed in seeds:
            ops = _materialize_revision_stream(seed_base_ops[seed], reg["mode"], reg["p_fin"])
            qlist = seed_queries[seed]
            build_order = build_orders[seed]

            des_a: Optional[PerRectIndexDesign] = None
            des_b: Optional[PerRectIndexDesign] = None
            des_c: Optional[ChronoSnapshotStore] = None
            build_a_ms = 0.0
            build_b_ms = 0.0
            build_c_ms = 0.0

            for dk in build_order:
                gc.collect()
                if dk == "A":
                    des_a = PerRectIndexDesign(share_payload=False, block_size=256)
                    t0 = time.perf_counter()
                    for ek, txt, vf, vt, tx in ops:
                        des_a.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
                    build_a_ms = (time.perf_counter() - t0) * 1000.0
                elif dk == "B":
                    des_b = PerRectIndexDesign(share_payload=True, block_size=256)
                    t0 = time.perf_counter()
                    for ek, txt, vf, vt, tx in ops:
                        des_b.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
                    build_b_ms = (time.perf_counter() - t0) * 1000.0
                else:
                    des_c = ChronoSnapshotStore(
                        block_size=256,
                        posting_block_size=128,
                        cold_page_size=64,
                        df_promote_threshold=32,
                        adaptive_budget_events=0,
                    )
                    t0 = time.perf_counter()
                    for ek, txt, vf, vt, tx in ops:
                        des_c.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
                    build_c_ms = (time.perf_counter() - t0) * 1000.0

            assert des_a is not None and des_b is not None and des_c is not None
            del ops
            gc.collect()

            cum_a = [build_a_ms]
            cum_b = [build_b_ms]
            cum_c = [build_c_ms]
            cur_a = build_a_ms
            cur_b = build_b_ms
            cur_c = build_c_ms

            checked = 0
            hits = 0
            max_err = 0.0

            for qi, (q, vq, tq) in enumerate(qlist):
                check_now = (qi % sample_stride == 0)
                # Decoupled rotation: every bucket (qi % 3) sees all 3 execution orders equally
                rot = (qi + qi // 3) % 3
                order = ("A", "B", "C") if rot == 0 else (("B", "C", "A") if rot == 1 else ("C", "A", "B"))
                ra: List[Tuple[int, float]] = []
                rb: List[Tuple[int, float]] = []
                rc_raw: list = []
                for dk in order:
                    if dk == "A":
                        t0 = time.perf_counter()
                        ra = des_a.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                        cur_a += (time.perf_counter() - t0) * 1000.0
                    elif dk == "B":
                        t0 = time.perf_counter()
                        rb = des_b.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                        cur_b += (time.perf_counter() - t0) * 1000.0
                    else:
                        t0 = time.perf_counter()
                        rc_raw = des_c.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                        cur_c += (time.perf_counter() - t0) * 1000.0

                cum_a.append(cur_a)
                cum_b.append(cur_b)
                cum_c.append(cur_c)

                # Uncontaminated post-timing exactness verification on ALL queries (sample_stride=1)
                if check_now:
                    rc = [(ev.eid, sc) for ev, sc in rc_raw]
                    checked += 1
                    ok_ac, err_ac = _check_exact_pair(ra, rc)
                    ok_bc, err_bc = _check_exact_pair(rb, rc)
                    if ok_ac and ok_bc:
                        hits += 1
                    if err_ac > max_err:
                        max_err = err_ac
                    if err_bc > max_err:
                        max_err = err_bc

            assert hits == checked == q_total, (
                f"Study2 {reg['key']} seed={seed}: exact {hits}/{checked} (expected {q_total})"
            )
            assert max_err < 1e-12, f"Study2 {reg['key']} seed={seed}: max_err={max_err}"

            total_checked += checked
            total_hits += hits
            if max_err > max_err_reg:
                max_err_reg = max_err

            c_minus_a_ms = [round(cum_c[q] - cum_a[q], 3) for q in range(q_total + 1)]
            c_minus_b_ms = [round(cum_c[q] - cum_b[q], 3) for q in range(q_total + 1)]

            first_a, sust_a = _compute_breakeven_from_diff(c_minus_a_ms)
            first_b, sust_b = _compute_breakeven_from_diff(c_minus_b_ms)

            ckpt_map = {
                str(q_cp): {
                    "A_ms": round(cum_a[q_cp], 1),
                    "B_ms": round(cum_b[q_cp], 1),
                    "C_ms": round(cum_c[q_cp], 1),
                }
                for q_cp in checkpoints
            }
            per_seed_rows.append(
                {
                    "seed": seed,
                    "build_order": list(build_order),
                    "build_a_ms": round(build_a_ms, 1),
                    "build_b_ms": round(build_b_ms, 1),
                    "build_c_ms": round(build_c_ms, 1),
                    "checkpoints": ckpt_map,
                    "first_breakeven_c_vs_a": first_a,
                    "sustained_breakeven_c_vs_a": sust_a,
                    "first_breakeven_c_vs_b": first_b,
                    "sustained_breakeven_c_vs_b": sust_b,
                    "checked_queries": checked,
                    "exact_agreement": round(hits / max(1, checked), 4),
                    "max_score_diff": max_err,
                    "trajectory": {
                        "c_minus_a_ms": c_minus_a_ms,
                        "c_minus_b_ms": c_minus_b_ms,
                    },
                }
            )
            del des_a, des_b, des_c
            gc.collect()

        fa_med, fa_min, fa_max = _median_be([x["first_breakeven_c_vs_a"] for x in per_seed_rows])
        sa_med, sa_min, sa_max = _median_be([x["sustained_breakeven_c_vs_a"] for x in per_seed_rows])
        fb_med, fb_min, fb_max = _median_be([x["first_breakeven_c_vs_b"] for x in per_seed_rows])
        sb_med, sb_min, sb_max = _median_be([x["sustained_breakeven_c_vs_b"] for x in per_seed_rows])

        med_ckpt_map = {
            str(q_cp): {
                "A_ms": round(statistics.median(x["checkpoints"][str(q_cp)]["A_ms"] for x in per_seed_rows), 1),
                "B_ms": round(statistics.median(x["checkpoints"][str(q_cp)]["B_ms"] for x in per_seed_rows), 1),
                "C_ms": round(statistics.median(x["checkpoints"][str(q_cp)]["C_ms"] for x in per_seed_rows), 1),
            }
            for q_cp in checkpoints
        }

        build_a_med = round(statistics.median(x["build_a_ms"] for x in per_seed_rows), 1)
        build_b_med = round(statistics.median(x["build_b_ms"] for x in per_seed_rows), 1)
        build_c_med = round(statistics.median(x["build_c_ms"] for x in per_seed_rows), 1)

        row = {
            "key": reg["key"],
            "label": reg["label"],
            "build_a_ms": build_a_med,
            "build_b_ms": build_b_med,
            "build_c_ms": build_c_med,
            "checkpoints": med_ckpt_map,
            "first_breakeven_c_vs_a": fa_med,
            "first_breakeven_c_vs_a_min": fa_min,
            "first_breakeven_c_vs_a_max": fa_max,
            "sustained_breakeven_c_vs_a": sa_med,
            "sustained_breakeven_c_vs_a_min": sa_min,
            "sustained_breakeven_c_vs_a_max": sa_max,
            "first_breakeven_c_vs_b": fb_med,
            "first_breakeven_c_vs_b_min": fb_min,
            "first_breakeven_c_vs_b_max": fb_max,
            "sustained_breakeven_c_vs_b": sb_med,
            "sustained_breakeven_c_vs_b_min": sb_min,
            "sustained_breakeven_c_vs_b_max": sb_max,
            "total_checked_queries": total_checked,
            "exact_agreement": round(total_hits / max(1, total_checked), 4),
            "max_score_diff": max_err_reg,
            "per_seed": per_seed_rows,
        }
        regimes_out.append(row)
        ck_end = med_ckpt_map[str(q_total)]
        print(
            f"[Study2-BreakEven3x] {reg['key']:12s}: "
            f"Build(A/B/C)={build_a_med:.0f}/{build_b_med:.0f}/{build_c_med:.0f}ms | "
            f"Cum@{q_total}(A/B/C)={ck_end['A_ms']/1000:.2f}/{ck_end['B_ms']/1000:.2f}/{ck_end['C_ms']/1000:.2f}s | "
            f"Sust C<=A={sa_med} [{sa_min},{sa_max}] | Sust C<=B={sb_med} [{sb_min},{sb_max}] | "
            f"Checked={total_checked} ({row['exact_agreement']*100:.1f}%)",
            flush=True,
        )

    return {
        "n_docs": n_docs,
        "n_entities": n_entities,
        "seeds": list(seeds),
        "q_total": q_total,
        "sample_stride": sample_stride,
        "checkpoints": list(checkpoints),
        "regimes": regimes_out,
    }


# ---------------------------------------------------------------------------
# Study 3: 5x Randomized-Order Isolated-Process RSS & Disk Decomposition
# ---------------------------------------------------------------------------


def _build_stream_for_regime(regime_key: str) -> List[Tuple[str, str, float, float, float]]:
    words, cdf = build_zipf_vocab(10000, alpha=1.1)
    if regime_key in ("pos_corr", "neg_corr"):
        ops = _generate_correlation_stream(words, cdf, regime_key)
    else:
        reg_cfg = {r["key"]: r for r in REVISION_REGIMES}[regime_key]
        base_ops = _generate_shared_base_ops(
            words, cdf, seed=83101, n_docs=30000, n_entities=1500, vf_mod=3000
        )
        ops = _materialize_revision_stream(base_ops, reg_cfg["mode"], reg_cfg["p_fin"])
    return ops


def _run_rss_worker_fast(design: str, regime_key: str) -> dict:
    """Fast isolated-process worker measuring post-build steady & peak RSS (no disk I/O)."""
    assert design in ("A", "B", "C")
    ops = _build_stream_for_regime(regime_key)
    gc.collect()

    if design in ("A", "B"):
        store = PerRectIndexDesign(share_payload=(design == "B"), block_size=256, cold_page_size=64)
        for ek, txt, vf, vt, tx in ops:
            store.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
        del ops
        gc.collect()
        steady_rss_mib, peak_rss_mib = _measure_rss_mib()
        rect_count = store.rect_count()
        del store
    else:
        es = ChronoSnapshotStore(
            block_size=256,
            posting_block_size=128,
            cold_page_size=64,
            df_promote_threshold=32,
            adaptive_budget_events=0,
        )
        for ek, txt, vf, vt, tx in ops:
            es.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
        rect_count = es.storage_breakdown()["rect_count"]
        del ops
        gc.collect()
        steady_rss_mib, peak_rss_mib = _measure_rss_mib()
        del es

    return {
        "design": design,
        "regime": regime_key,
        "rect_count": rect_count,
        "steady_rss_mib": round(steady_rss_mib, 2),
        "peak_rss_mib": round(peak_rss_mib, 2),
    }


def _decompose_disk_dir(out_dir: Path) -> Dict[str, float]:
    """Decompose checkpoint directory bytes into cold_mib, rects_mib, manifest_mib, other_mib, total_disk_mib."""
    cold_b = 0
    rects_b = 0
    manifest_b = 0
    other_b = 0
    pages_dir = out_dir / "pages"
    for p in out_dir.rglob("*"):
        if not p.is_file():
            continue
        sz = p.stat().st_size
        if p.parent == pages_dir and p.suffix == ".zlib":
            cold_b += sz
        elif p.name.startswith("rects_") and p.suffix == ".zlib":
            rects_b += sz
        elif p.name == "manifest.json":
            manifest_b += sz
        else:
            other_b += sz
    tot_b = cold_b + rects_b + manifest_b + other_b
    mib = 1024.0 * 1024.0
    return {
        "cold_mib": round(cold_b / mib, 3),
        "rects_mib": round(rects_b / mib, 3),
        "manifest_mib": round(manifest_b / mib, 4),
        "other_mib": round(other_b / mib, 4),
        "total_disk_mib": round(tot_b / mib, 3),
    }


def _measure_clean_disk_decomposition(regime_key: str) -> Dict[str, Dict[str, float]]:
    """Measure deterministic post-checkpoint disk decomposition for Designs A, B, C on one regime."""
    ops = _build_stream_for_regime(regime_key)
    out: Dict[str, Dict[str, float]] = {}

    for dk in ("A", "B"):
        store = PerRectIndexDesign(share_payload=(dk == "B"), block_size=256, cold_page_size=64)
        for ek, txt, vf, vt, tx in ops:
            store.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
        with tempfile.TemporaryDirectory(prefix=f"r12_disk_{dk}_{regime_key}_") as td:
            store.checkpoint_to_dir(Path(td), tenant="t0")
            out[dk] = _decompose_disk_dir(Path(td))
        del store

    with tempfile.TemporaryDirectory(prefix=f"r12_disk_C_{regime_key}_") as td:
        es_disk = ChronoSnapshotStore(
            block_size=256,
            posting_block_size=128,
            cold_page_size=64,
            df_promote_threshold=32,
            adaptive_budget_events=0,
            data_dir=td,
            sync_wal=False,
        )
        for ek, txt, vf, vt, tx in ops:
            es_disk.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
        es_disk.checkpoint()
        es_disk.close()
        out["C"] = _decompose_disk_dir(Path(td))
        del es_disk

    del ops
    gc.collect()
    return out


def run_study_3_rss_5x() -> dict:
    """Study 3: 5x randomized-order isolated-process RSS replication + disk decomposition."""
    n_reps = 5
    shuffle_seed = 12001
    script_path = Path(__file__).resolve()
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"

    jobs: List[Tuple[int, str, str]] = []
    for rep in range(n_reps):
        for reg in STUDY_B_REGIMES:
            for dk in ("A", "B", "C"):
                jobs.append((rep, dk, reg["key"]))

    rng = random.Random(shuffle_seed)
    rng.shuffle(jobs)

    # Collect 5 isolated RSS runs per (regime, design) in randomized order
    rss_runs: Dict[str, Dict[str, List[float]]] = {
        reg["key"]: {"A": [], "B": [], "C": []} for reg in STUDY_B_REGIMES
    }
    peak_runs: Dict[str, Dict[str, List[float]]] = {
        reg["key"]: {"A": [], "B": [], "C": []} for reg in STUDY_B_REGIMES
    }
    rect_counts: Dict[str, Dict[str, int]] = {
        reg["key"]: {} for reg in STUDY_B_REGIMES
    }

    t0 = time.perf_counter()
    for idx, (_rep, dk, rkey) in enumerate(jobs, 1):
        out = subprocess.check_output(
            [sys.executable, "-B", str(script_path), "--rss-worker", dk, rkey],
            cwd=str(ROOT),
            env=env,
            text=True,
        ).strip()
        rec = json.loads(out.splitlines()[-1])
        rss_runs[rkey][dk].append(rec["steady_rss_mib"])
        peak_runs[rkey][dk].append(rec["peak_rss_mib"])
        rect_counts[rkey][dk] = rec["rect_count"]
        if idx % 30 == 0 or idx == len(jobs):
            print(
                f"[Study3-RSS5x] completed {idx}/{len(jobs)} isolated subprocesses "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    regimes_out: List[dict] = []
    for reg in STUDY_B_REGIMES:
        rkey = reg["key"]
        rc_a, rc_b, rc_c = rect_counts[rkey]["A"], rect_counts[rkey]["B"], rect_counts[rkey]["C"]
        assert rc_a == rc_b == rc_c, f"Study3 {rkey}: rect_count mismatch A={rc_a} B={rc_b} C={rc_c}"

        disk_map = _measure_clean_disk_decomposition(rkey)
        designs_out: Dict[str, dict] = {}
        for dk in ("A", "B", "C"):
            vals = rss_runs[rkey][dk]
            pvals = peak_runs[rkey][dk]
            designs_out[dk] = {
                "steady_rss_median_mib": round(statistics.median(vals), 2),
                "steady_rss_min_mib": round(min(vals), 2),
                "steady_rss_max_mib": round(max(vals), 2),
                "steady_rss_runs_mib": vals,
                "peak_rss_median_mib": round(statistics.median(pvals), 2),
                "disk": disk_map[dk],
            }

        med_a = designs_out["A"]["steady_rss_median_mib"]
        med_b = designs_out["B"]["steady_rss_median_mib"]
        med_c = designs_out["C"]["steady_rss_median_mib"]
        rss_red_a = (med_a - med_c) / max(1e-9, med_a) * 100.0
        rss_red_b = (med_b - med_c) / max(1e-9, med_b) * 100.0

        cold_a = disk_map["A"]["cold_mib"]
        cold_c = disk_map["C"]["cold_mib"]
        tot_a = disk_map["A"]["total_disk_mib"]
        tot_b = disk_map["B"]["total_disk_mib"]
        tot_c = disk_map["C"]["total_disk_mib"]
        cold_sav_a = (cold_a - cold_c) / max(1e-9, cold_a) * 100.0
        tot_sav_a = (tot_a - tot_c) / max(1e-9, tot_a) * 100.0
        tot_ovh_b = (tot_c - tot_b) / max(1e-9, tot_b) * 100.0

        row = {
            "key": rkey,
            "label": reg["label"],
            "n_docs": reg["n_docs"],
            "n_entities": reg["n_entities"],
            "rect_count": rc_c,
            "rss_reduction_c_vs_a_pct": round(rss_red_a, 1),
            "rss_reduction_c_vs_b_pct": round(rss_red_b, 1),
            "cold_savings_c_vs_a_pct": round(cold_sav_a, 1),
            "total_disk_savings_c_vs_a_pct": round(tot_sav_a, 1),
            "total_disk_overhead_c_vs_b_pct": round(tot_ovh_b, 1),
            "designs": designs_out,
        }
        regimes_out.append(row)
        print(
            f"[Study3-Summary] {rkey:14s}: "
            f"MedRSS(A/B/C)={med_a:.1f}/{med_b:.1f}/{med_c:.1f} MiB "
            f"(C vs A={rss_red_a:+.1f}%, vs B={rss_red_b:+.1f}%) | "
            f"Disk(A/B/C)={tot_a:.2f}/{tot_b:.2f}/{tot_c:.2f} MiB "
            f"(ColdSav={cold_sav_a:.1f}%, TotSav={tot_sav_a:.1f}%, OvhVsB={tot_ovh_b:+.1f}%)",
            flush=True,
        )

    return {
        "n_replications": n_reps,
        "shuffle_seed": shuffle_seed,
        "total_subprocesses": len(jobs),
        "regimes": regimes_out,
    }


# ---------------------------------------------------------------------------
# Dynamic Validation & Deterministic LaTeX Generators
# ---------------------------------------------------------------------------


def _validate_r12_correctness(results: dict) -> Tuple[float, float]:
    """Validate all R12/R13 exact_agreement == 1.0 and max_score_diff < 1e-12; return (min_agree_pct, max_err)."""
    s1 = results["study_1_same_kernel_2x2"]
    s2 = results["study_2_breakeven_replay"]

    agrees: List[float] = []
    errs: List[float] = []
    for r in s1["regimes"]:
        agrees.append(float(r["exact_agreement"]))
        errs.append(float(r["max_score_diff"]))
        for ps in r.get("per_seed", []):
            agrees.append(float(ps["exact_agreement"]))
            errs.append(float(ps["max_score_diff"]))
    for r in s2["regimes"]:
        agrees.append(float(r["exact_agreement"]))
        errs.append(float(r["max_score_diff"]))
        for ps in r.get("per_seed", []):
            agrees.append(float(ps["exact_agreement"]))
            errs.append(float(ps["max_score_diff"]))

    if not agrees or not errs:
        raise ValueError("R12 results missing exact_agreement or max_score_diff fields")

    min_agree = min(agrees)
    max_err = max(errs)
    if (not math.isfinite(min_agree)) or min_agree < 1.0:
        raise ValueError(f"R12 exact_agreement validation failed: min_agree={min_agree}")
    if (not math.isfinite(max_err)) or max_err >= 1e-12:
        raise ValueError(f"R12 max_score_diff validation failed: max_score_diff={max_err}")
    return min_agree * 100.0, max_err


def _fmt_q_be(val: Optional[int], q_total: int) -> str:
    if val is None:
        return f"$>{q_total:,}$".replace(",", "{,}")
    return f"{val:,}".replace(",", "{,}")


def _fmt_q_be_range(
    med: Optional[int], lo: Optional[int], hi: Optional[int], q_total: int
) -> str:
    if med is None or lo is None or hi is None:
        return f"$>{q_total:,}$".replace(",", "{,}")
    return f"{_fmt_q_be(med, q_total)} [{_fmt_q_be(lo, q_total)}, {_fmt_q_be(hi, q_total)}]"


def _fmt_best_min_triple(
    va: float, vb: float, vc: float, fmt: str = "{:.2f}"
) -> str:
    """Format 'A / B / C' bolding ONLY the true minimum value(s)."""
    mn = min(va, vb, vc)
    parts = []
    for v in (va, vb, vc):
        s = fmt.format(v)
        parts.append(f"\\textbf{{{s}}}" if v == mn else s)
    return " / ".join(parts)


def generate_r12_tables(results: dict, out_path: Path) -> None:
    min_agree_pct, max_err = _validate_r12_correctness(results)
    meta = results["metadata"]
    s1 = results["study_1_same_kernel_2x2"]
    s1b = results["study_1b_kernel_pareto_rss"]
    s2 = results["study_2_breakeven_replay"]
    s3 = results["study_3_rss_5x"]

    n_seeds_1 = len(s1["seeds"])
    n_q_1 = s1["n_queries_per_seed"]
    n_seeds_2 = len(s2["seeds"])
    q_total = s2["q_total"]
    q_k_tag = f"{q_total // 1000}\\text{{K}}" if q_total % 1000 == 0 else f"{q_total:,}".replace(",", "{,}")
    n_reps = s3["n_replications"]
    n_procs = s3["total_subprocesses"]

    s1b_by_key = {r["key"]: r for r in s1b["regimes"]}
    s1_by_key = {r["key"]: r for r in s1["regimes"]}

    lines: List[str] = [
        "% AUTO-GENERATED by bench/run_r12_matched_kernel.py from bench/r12_matched_kernel_results.json",
        f"% Timestamp (UTC): {meta['timestamp_utc']}",
        f"% snapshot_engine.py SHA256: {meta['snapshot_engine_sha256']}",
        "% DO NOT EDIT MANUALLY -- regenerate via: PYTHONHASHSEED=0 python3 -B bench/run_r12_matched_kernel.py --regen-only",
        "",
        "\\newcommand{\\TableRTwelveKernelAndBreakEven}{%",
        "\\begin{table*}[t]",
        "\\centering",
        (
            "\\caption{Same-kernel 5-configuration space--latency Pareto study (K1--K5), decoupled 3-seed "
            f"cumulative break-even replay, and ${n_reps}\\times$ isolated-process RSS replication "
            f"({min_agree_pct:.1f}\\% exact top-$10$ agreement across all verified queries, max score diff {max_err:.1e}). "
            "\\textbf{Part~A}: K1--K5 run inside one unified columnar kernel (K1=flat, K2=shared, K3=flat+2-bound lower, "
            "K4=shared+2-bound lower, K5=flat+4-bound lower/upper; $30\\text{K}$ docs, "
            f"{n_seeds_1} seeds $\\times$ {n_q_1} rotated queries), paired with $3\\times$-replicated standalone "
            "incremental RSS medians on the same seeds from isolated subprocesses (plus $20\\text{K}$-doc \\texttt{Positive Correlation}). "
            f"\\textbf{{Part~B}}: rotated build order and decoupled query order across {n_seeds_2} seeds up to $Q={q_total:,}$ "
            "with 100\\% full exactness checking (median [min, max] sustained break-even; full per-query trajectories in JSON). "
            f"\\textbf{{Part~C}}: median post-build RSS across {n_procs} fresh randomized-order subprocesses "
            "(per-design [min, max] ranges and manifest MiB rounded to four decimals in artifact JSON) and checkpoint disk decomposition "
            "(bold marks the best value per row).}"
        ).replace(f"{q_total:,}", f"{q_total:,}".replace(",", "{,}")),
        "\\label{tab:r12_matched_kernel}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{4.0pt}",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrrrrrrr@{}}",
        "\\toprule",
        (
            f"\\multicolumn{{11}}{{@{{}}l}}{{\\textbf{{Part A: Same-Kernel Space--Latency Pareto "
            f"(K1--K5 P50 ms, {n_seeds_1}$\\times${n_q_1} Queries; $3\\times$ Standalone Incr.\\ RSS MiB)}}}} \\\\"
        ),
        "\\midrule",
        "Regime & K1 & K2 & K3 & K4 & K5 & K2 Ovh. & K3/K4 & $P_{\\text{vis}}$ & K1 / K2 / K4 RSS & K2 RSS \\\\",
        " & (ms) & (ms) & (ms) & (ms) & (ms) & (vs K1) & (2-Bnd) & (K1$\\to$K4) & Incr.\\ (MiB) & Red. \\\\",
        "\\midrule",
    ]

    for reg_b in s1b["regimes"]:
        rk = reg_b["key"]
        k1_r = reg_b["kernels"]["K1"]["incr_rss_median_mib"]
        k2_r = reg_b["kernels"]["K2"]["incr_rss_median_mib"]
        k4_r = reg_b["kernels"]["K4"]["incr_rss_median_mib"]
        red_r = reg_b["k2_vs_k1_incr_red_pct"]
        if rk in s1_by_key:
            r = s1_by_key[rk]
            p50s = (r["k1_p50_ms"], r["k2_p50_ms"], r["k3_p50_ms"], r["k4_p50_ms"], r["k5_p50_ms"])
            mn = min(p50s)
            cells = [f"\\textbf{{{v:.3f}}}" if v == mn else f"{v:.3f}" for v in p50s]
            ovh_k2 = r["k2_overhead_vs_k1_pct"]
            lines.append(
                f"{r['label']} & {cells[0]} & {cells[1]} & {cells[2]} & {cells[3]} & {cells[4]} & "
                f"{ovh_k2:+.1f}\\% & {r['gain_sharing_with_pruning']:.2f}$\\times$ & "
                f"{r['k1_pvis']:.0f}$\\to${r['k4_pvis']:.0f} & "
                f"{k1_r:.1f} / {k2_r:.1f} / {k4_r:.1f} & {red_r:+.1f}\\% \\\\"
            )
        else:
            n_tag = f"{reg_b['n_docs'] // 1000}\\text{{K}}"
            lines.append(
                f"{reg_b['label']} (${n_tag}$) & -- & -- & -- & -- & -- & -- & -- & -- & "
                f"{k1_r:.1f} / {k2_r:.1f} / {k4_r:.1f} & {red_r:+.1f}\\% \\\\"
            )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular*}",
        "\\vspace{3pt}",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrr@{}}",
        "\\toprule",
        (
            f"\\multicolumn{{6}}{{@{{}}l}}{{\\textbf{{Part B: Decoupled {n_seeds_2}-Seed Cumulative Break-Even Replay "
            f"($30\\text{{K}}$ Docs, $Q={q_k_tag}$ Queries/Seed, 100\\% Full Verification)}}}} \\\\"
        ),
        "\\midrule",
        f"Regime & $T_{{\\text{{build}}}}$ A / B / C (s) & Cum.\\ @ $Q={q_k_tag}$ A / B / C (s) & Sust.\\ BE C vs.\\ A [Min, Max] & Sust.\\ BE C vs.\\ B [Min, Max] & Checked (Agree) \\\\",
        "\\midrule",
    ])

    for r in s2["regimes"]:
        ba, bb, bc = r["build_a_ms"] / 1000.0, r["build_b_ms"] / 1000.0, r["build_c_ms"] / 1000.0
        ck = r["checkpoints"][str(q_total)]
        ca, cb, cc = ck["A_ms"] / 1000.0, ck["B_ms"] / 1000.0, ck["C_ms"] / 1000.0
        sa_str = _fmt_q_be_range(
            r["sustained_breakeven_c_vs_a"],
            r["sustained_breakeven_c_vs_a_min"],
            r["sustained_breakeven_c_vs_a_max"],
            q_total,
        )
        sb_str = _fmt_q_be_range(
            r["sustained_breakeven_c_vs_b"],
            r["sustained_breakeven_c_vs_b_min"],
            r["sustained_breakeven_c_vs_b_max"],
            q_total,
        )
        ag_pct = r["exact_agreement"] * 100.0
        chk_str = f"{r['total_checked_queries']:,}".replace(",", "{,}")
        lines.append(
            f"{r['label']} & {_fmt_best_min_triple(ba, bb, bc, '{:.2f}')} & "
            f"{_fmt_best_min_triple(ca, cb, cc, '{:.2f}')} & "
            f"{sa_str} & {sb_str} & {chk_str} ({ag_pct:.1f}\\%) \\\\"
        )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular*}",
        "\\vspace{3pt}",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrrr@{}}",
        "\\toprule",
        (
            f"\\multicolumn{{7}}{{@{{}}l}}{{\\textbf{{Part C: ${n_reps}\\times$ Randomized-Order Isolated-Process "
            "Post-Build RSS Medians (MiB) \\& Disk Decomposition (MiB)}} \\\\"
        ),
        "\\midrule",
        "Regime ($N$) & RSS A / B / C (MiB) & RSS Red.\\ (A / B) & Disk A / B / C (MiB) & Cold Sav.\\ (A) & Tot.\\ Sav.\\ (A) & Ovh.\\ (B) \\\\",
        "\\midrule",
    ])

    for r in s3["regimes"]:
        da, db, dc = r["designs"]["A"], r["designs"]["B"], r["designs"]["C"]
        n_tag = f"{r['n_docs'] // 1000}\\text{{K}}"
        rss_triple = _fmt_best_min_triple(
            da["steady_rss_median_mib"],
            db["steady_rss_median_mib"],
            dc["steady_rss_median_mib"],
            "{:.1f}",
        )
        disk_triple = _fmt_best_min_triple(
            da["disk"]["total_disk_mib"],
            db["disk"]["total_disk_mib"],
            dc["disk"]["total_disk_mib"],
            "{:.2f}",
        )
        lines.append(
            f"{r['label']} (${n_tag}$) & {rss_triple} & "
            f"{r['rss_reduction_c_vs_a_pct']:+.1f}\\% / {r['rss_reduction_c_vs_b_pct']:+.1f}\\% & "
            f"{disk_triple} & {r['cold_savings_c_vs_a_pct']:+.1f}\\% & "
            f"{r['total_disk_savings_c_vs_a_pct']:+.1f}\\% & {r['total_disk_overhead_c_vs_b_pct']:+.1f}\\% \\\\"
        )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular*}",
        "\\end{table*}",
        "}",
        "",
    ])

    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_r12_numbers(results: dict, out_path: Path) -> None:
    min_agree_pct, max_err = _validate_r12_correctness(results)
    meta = results["metadata"]
    s1 = results["study_1_same_kernel_2x2"]
    s1b = results["study_1b_kernel_pareto_rss"]
    s2 = results["study_2_breakeven_replay"]
    s3 = results["study_3_rss_5x"]

    lines: List[str] = [
        "% AUTO-GENERATED by bench/run_r12_matched_kernel.py from bench/r12_matched_kernel_results.json",
        f"% Timestamp (UTC): {meta['timestamp_utc']}",
        f"% snapshot_engine.py SHA256: {meta['snapshot_engine_sha256']}",
        "% DO NOT EDIT MANUALLY -- regenerate via: PYTHONHASHSEED=0 python3 -B bench/run_r12_matched_kernel.py --regen-only",
        "",
        f"\\newcommand{{\\NumRTwelveMinExactAgreementPct}}{{{min_agree_pct:.1f}\\%}}",
        f"\\newcommand{{\\NumRTwelveMaxScoreDiff}}{{{max_err:.1e}}}",
        "",
        "% --- Study 1: Same-Kernel 5-Configuration Ablation (K1-K5) ---",
    ]

    tag_map = {
        "full_replace": "Replace",
        "suffix_replace": "Suffix",
        "mid_retro": "MidRetro",
        "high_retro": "HighRetro",
        "pos_corr": "PosCorr",
        "neg_corr": "NegCorr",
    }

    for r in s1["regimes"]:
        t = tag_map[r["key"]]
        pvis_k1 = f"{round(r['k1_pvis']):,}".replace(",", "{,}")
        pvis_k2 = f"{round(r['k2_pvis']):,}".replace(",", "{,}")
        pvis_k3 = f"{round(r['k3_pvis']):,}".replace(",", "{,}")
        pvis_k4 = f"{round(r['k4_pvis']):,}".replace(",", "{,}")
        pvis_k5 = f"{round(r['k5_pvis']):,}".replace(",", "{,}")
        lines.extend([
            f"\\newcommand{{\\NumRTwelveKernel{t}KOneMs}}{{{r['k1_p50_ms']:.3f}}}",
            f"\\newcommand{{\\NumRTwelveKernel{t}KTwoMs}}{{{r['k2_p50_ms']:.3f}}}",
            f"\\newcommand{{\\NumRTwelveKernel{t}KThreeMs}}{{{r['k3_p50_ms']:.3f}}}",
            f"\\newcommand{{\\NumRTwelveKernel{t}KFourMs}}{{{r['k4_p50_ms']:.3f}}}",
            f"\\newcommand{{\\NumRTwelveKernel{t}KFiveMs}}{{{r['k5_p50_ms']:.3f}}}",
            f"\\newcommand{{\\NumRTwelveKernel{t}OverheadPct}}{{{r['k2_overhead_vs_k1_pct']:.1f}\\%}}",
            f"\\newcommand{{\\NumRTwelveKernel{t}KFourOverheadPct}}{{{r['k4_overhead_vs_k3_pct']:.1f}\\%}}",
            f"\\newcommand{{\\NumRTwelveKernel{t}KOnePvis}}{{{pvis_k1}}}",
            f"\\newcommand{{\\NumRTwelveKernel{t}KTwoPvis}}{{{pvis_k2}}}",
            f"\\newcommand{{\\NumRTwelveKernel{t}KThreePvis}}{{{pvis_k3}}}",
            f"\\newcommand{{\\NumRTwelveKernel{t}KFourPvis}}{{{pvis_k4}}}",
            f"\\newcommand{{\\NumRTwelveKernel{t}KFivePvis}}{{{pvis_k5}}}",
            f"\\newcommand{{\\NumRTwelveKernel{t}GainShare}}{{{r['gain_sharing']:.2f}$\\times$}}",
            f"\\newcommand{{\\NumRTwelveKernel{t}GainPrune}}{{{r['gain_pruning']:.2f}$\\times$}}",
            f"\\newcommand{{\\NumRTwelveKernel{t}GainFourBound}}{{{r['gain_4bound']:.2f}$\\times$}}",
            f"\\newcommand{{\\NumRTwelveKernel{t}GainUpperPrune}}{{{r['gain_upper_prune']:.2f}$\\times$}}",
            f"\\newcommand{{\\NumRTwelveKernel{t}GainCombined}}{{{r['gain_combined']:.2f}$\\times$}}",
            f"\\newcommand{{\\NumRTwelveKernel{t}GainShareWithPrune}}{{{r['gain_sharing_with_pruning']:.2f}$\\times$}}",
        ])

    lines.extend(["", "% --- Study 1B: 3x Replicated Standalone Same-Kernel Space-Latency Pareto RSS ---"])
    for r in s1b["regimes"]:
        t = tag_map[r["key"]]
        k1 = r["kernels"]["K1"]
        k2 = r["kernels"]["K2"]
        k3 = r["kernels"]["K3"]
        k4 = r["kernels"]["K4"]
        k5 = r["kernels"]["K5"]
        lines.extend([
            f"\\newcommand{{\\NumRTwelvePareto{t}KOneIncrMib}}{{{k1['incr_rss_median_mib']:.1f}}}",
            f"\\newcommand{{\\NumRTwelvePareto{t}KTwoIncrMib}}{{{k2['incr_rss_median_mib']:.1f}}}",
            f"\\newcommand{{\\NumRTwelvePareto{t}KThreeIncrMib}}{{{k3['incr_rss_median_mib']:.1f}}}",
            f"\\newcommand{{\\NumRTwelvePareto{t}KFourIncrMib}}{{{k4['incr_rss_median_mib']:.1f}}}",
            f"\\newcommand{{\\NumRTwelvePareto{t}KFiveIncrMib}}{{{k5['incr_rss_median_mib']:.1f}}}",
            f"\\newcommand{{\\NumRTwelvePareto{t}IncrRedPct}}{{{r['k2_vs_k1_incr_red_pct']:+.1f}\\%}}",
            f"\\newcommand{{\\NumRTwelvePareto{t}KFourIncrRedPct}}{{{r['k4_vs_k1_incr_red_pct']:+.1f}\\%}}",
            f"\\newcommand{{\\NumRTwelvePareto{t}TotRedPct}}{{{r['k2_vs_k1_total_red_pct']:+.1f}\\%}}",
            f"\\newcommand{{\\NumRTwelvePareto{t}PostRedPct}}{{{r['k2_vs_k1_posting_mib_red_pct']:+.1f}\\%}}",
            f"\\newcommand{{\\NumRTwelvePareto{t}KOnePostMib}}{{{k1['posting_mib_median']:.1f}}}",
            f"\\newcommand{{\\NumRTwelvePareto{t}KTwoPostMib}}{{{k2['posting_mib_median']:.1f}}}",
        ])

    lines.extend(["", "% --- Study 2: Decoupled 3-Seed Cumulative Break-Even Replay ---"])
    q_total = s2["q_total"]
    for r in s2["regimes"]:
        t = tag_map[r["key"]]
        ck = r["checkpoints"][str(q_total)]
        chk_str = f"{r['total_checked_queries']:,}".replace(",", "{,}")
        lines.extend([
            f"\\newcommand{{\\NumRTwelveBE{t}BuildASec}}{{{r['build_a_ms']/1000.0:.2f}}}",
            f"\\newcommand{{\\NumRTwelveBE{t}BuildBSec}}{{{r['build_b_ms']/1000.0:.2f}}}",
            f"\\newcommand{{\\NumRTwelveBE{t}BuildCSec}}{{{r['build_c_ms']/1000.0:.2f}}}",
            f"\\newcommand{{\\NumRTwelveBE{t}CumEndASec}}{{{ck['A_ms']/1000.0:.2f}}}",
            f"\\newcommand{{\\NumRTwelveBE{t}CumEndBSec}}{{{ck['B_ms']/1000.0:.2f}}}",
            f"\\newcommand{{\\NumRTwelveBE{t}CumEndCSec}}{{{ck['C_ms']/1000.0:.2f}}}",
            f"\\newcommand{{\\NumRTwelveBE{t}CumTenKASec}}{{{ck['A_ms']/1000.0:.2f}}}",
            f"\\newcommand{{\\NumRTwelveBE{t}CumTenKBSec}}{{{ck['B_ms']/1000.0:.2f}}}",
            f"\\newcommand{{\\NumRTwelveBE{t}CumTenKCSec}}{{{ck['C_ms']/1000.0:.2f}}}",
            f"\\newcommand{{\\NumRTwelveBE{t}FirstCvsA}}{{{_fmt_q_be(r['first_breakeven_c_vs_a'], q_total)}}}",
            f"\\newcommand{{\\NumRTwelveBE{t}SustCvsA}}{{{_fmt_q_be(r['sustained_breakeven_c_vs_a'], q_total)}}}",
            f"\\newcommand{{\\NumRTwelveBE{t}SustCvsAMin}}{{{_fmt_q_be(r['sustained_breakeven_c_vs_a_min'], q_total)}}}",
            f"\\newcommand{{\\NumRTwelveBE{t}SustCvsAMax}}{{{_fmt_q_be(r['sustained_breakeven_c_vs_a_max'], q_total)}}}",
            f"\\newcommand{{\\NumRTwelveBE{t}FirstCvsB}}{{{_fmt_q_be(r['first_breakeven_c_vs_b'], q_total)}}}",
            f"\\newcommand{{\\NumRTwelveBE{t}SustCvsB}}{{{_fmt_q_be(r['sustained_breakeven_c_vs_b'], q_total)}}}",
            f"\\newcommand{{\\NumRTwelveBE{t}SustCvsBMin}}{{{_fmt_q_be(r['sustained_breakeven_c_vs_b_min'], q_total)}}}",
            f"\\newcommand{{\\NumRTwelveBE{t}SustCvsBMax}}{{{_fmt_q_be(r['sustained_breakeven_c_vs_b_max'], q_total)}}}",
            f"\\newcommand{{\\NumRTwelveBE{t}CheckedQueries}}{{{chk_str}}}",
        ])

    lines.extend(["", "% --- Study 3: 5x Isolated-Process RSS & Disk Decomposition ---"])
    for r in s3["regimes"]:
        t = tag_map[r["key"]]
        da, db, dc = r["designs"]["A"], r["designs"]["B"], r["designs"]["C"]
        lines.extend([
            f"\\newcommand{{\\NumRTwelveRss{t}AMedMib}}{{{da['steady_rss_median_mib']:.1f}}}",
            f"\\newcommand{{\\NumRTwelveRss{t}BMedMib}}{{{db['steady_rss_median_mib']:.1f}}}",
            f"\\newcommand{{\\NumRTwelveRss{t}CMedMib}}{{{dc['steady_rss_median_mib']:.1f}}}",
            f"\\newcommand{{\\NumRTwelveRss{t}RedCvsAPct}}{{{r['rss_reduction_c_vs_a_pct']:+.1f}\\%}}",
            f"\\newcommand{{\\NumRTwelveRss{t}RedCvsBPct}}{{{r['rss_reduction_c_vs_b_pct']:+.1f}\\%}}",
            f"\\newcommand{{\\NumRTwelveDisk{t}ColdSavCvsAPct}}{{{r['cold_savings_c_vs_a_pct']:+.1f}\\%}}",
            f"\\newcommand{{\\NumRTwelveDisk{t}TotSavCvsAPct}}{{{r['total_disk_savings_c_vs_a_pct']:+.1f}\\%}}",
            f"\\newcommand{{\\NumRTwelveDisk{t}OvhCvsBPct}}{{{r['total_disk_overhead_c_vs_b_pct']:+.1f}\\%}}",
        ])

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="R13 Same-Kernel 5-Config Space-Latency Pareto, 3-Seed Break-Even & 5x RSS Replication"
    )
    parser.add_argument(
        "--regen-only",
        action="store_true",
        help="Regenerate paper/generated_r12_tables.tex and paper/generated_r12_numbers.tex from existing JSON",
    )
    parser.add_argument(
        "--rss-worker",
        nargs=2,
        metavar=("DESIGN", "REGIME"),
        help="Internal worker mode: measure isolated-process post-build RSS for a single (DESIGN, REGIME)",
    )
    parser.add_argument(
        "--kernel-rss-worker",
        nargs=3,
        metavar=("KERNEL", "REGIME", "SEED"),
        help="Internal worker mode: measure isolated-process standalone RSS for a single (K1-K5, REGIME, SEED)",
    )
    args = parser.parse_args()

    if args.rss_worker:
        rec = _run_rss_worker_fast(args.rss_worker[0], args.rss_worker[1])
        print(json.dumps(rec))
        return

    if args.kernel_rss_worker:
        rec = _run_kernel_rss_worker(
            args.kernel_rss_worker[0], args.kernel_rss_worker[1], int(args.kernel_rss_worker[2])
        )
        print(json.dumps(rec))
        return

    json_path = ROOT / "bench" / "r12_matched_kernel_results.json"
    tables_path = ROOT / "paper" / "generated_r12_tables.tex"
    numbers_path = ROOT / "paper" / "generated_r12_numbers.tex"

    if args.regen_only:
        results = json.loads(json_path.read_text(encoding="utf-8"))
        generate_r12_tables(results, tables_path)
        generate_r12_numbers(results, numbers_path)
        print(f"Regenerated {tables_path} and {numbers_path} from {json_path}", flush=True)
        return

    t_start = time.perf_counter()
    meta = collect_env_metadata()
    print(f"Starting R13 Matched-Kernel Pareto Study (snapshot_engine SHA256={meta['snapshot_engine_sha256']})", flush=True)

    words, cdf = build_zipf_vocab(10000, alpha=1.1)
    study_1 = run_study_1_same_kernel_2x2(words, cdf)
    study_1b = run_study_1b_kernel_pareto_rss(study_1)
    study_2 = run_study_2_breakeven_replay(words, cdf)
    del words, cdf
    gc.collect()

    study_3 = run_study_3_rss_5x()

    total_s = time.perf_counter() - t_start
    meta["total_runtime_s"] = round(total_s, 2)

    results = {
        "metadata": meta,
        "study_1_same_kernel_2x2": study_1,
        "study_1b_kernel_pareto_rss": study_1b,
        "study_2_breakeven_replay": study_2,
        "study_3_rss_5x": study_3,
    }
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    generate_r12_tables(results, tables_path)
    generate_r12_numbers(results, numbers_path)
    print(f"R13 Matched-Kernel Pareto Study complete in {total_s:.1f}s -> {json_path}", flush=True)


if __name__ == "__main__":
    main()
