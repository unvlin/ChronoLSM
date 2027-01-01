"""R11 Physical Isolation & End-to-End Space/RSS Decomposition Study for ChronoLSM v2.

Produces:
  1. bench/r11_physical_results.json   (full metrics + metadata.snapshot_engine_sha256)
  2. paper/generated_r11_tables.tex    (\\TableRElevenPhysicalStudy, zero hardcoded numbers)
  3. paper/generated_r11_numbers.tex   (LaTeX \\newcommand macros for all R11 metrics)

Supports:
  - `--regen-only`: deterministically regenerate `.tex` files from existing JSON.
  - `--rss-worker <design> <regime>`: isolated subprocess worker for Study B RSS/memory/disk.

Studies:
  - Study A (Top-1 P1 — Strict 3-Way Evidence Sharing Isolation Ablation):
      Design A (Per-Rectangle Index: duplicates payload + postings per rectangle)
      Design B (Shared Payload: shares immutable Evidence, duplicates postings per rectangle)
      Design C (Evidence Sharing: ES-Zero ChronoSnapshotStore, shares payload + postings)
      4 version-revision regimes x 3 seeds x 150 queries at 30K docs, 1,500 entities.
  - Study B (Top-2 P1 — End-to-End Physical Space & Isolated-Process RSS Decomposition):
      Fresh isolated subprocesses for Designs A, B, C across 4 revision regimes (30K docs)
      + Positive & Negative Correlation (20K docs, matching R8 Exp 1 geometry).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chrono_lsm.engine import BM25_B, BM25_K1, tokenize
from chrono_lsm.snapshot_engine import (
    ChronoSnapshotStore,
    Evidence,
    INF,
    _DominanceStatIndex,
)
from bench.run_v2_paper_suite import (
    build_zipf_vocab,
    collect_env_metadata,
    percentile,
    sample_zipf_doc,
)


# ---------------------------------------------------------------------------
# Deep Memory Accounting (non-overlapping, cycle-safe, Python 3.9 compatible)
# ---------------------------------------------------------------------------


def _deep_sizeof(obj: Any, seen: Set[int]) -> int:
    """Recursively estimate heap bytes owned by `obj`, skipping already-visited IDs."""
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    size = sys.getsizeof(obj)

    if isinstance(obj, (str, bytes, bytearray, int, float, bool, type(None))):
        return size
    if isinstance(obj, dict):
        for k, v in obj.items():
            size += _deep_sizeof(k, seen)
            size += _deep_sizeof(v, seen)
        return size
    if isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            size += _deep_sizeof(item, seen)
        return size

    # Dataclasses / custom objects (__dict__ and/or __slots__)
    if hasattr(obj, "__dict__"):
        size += _deep_sizeof(obj.__dict__, seen)
    for cls in type(obj).__mro__:
        slots = getattr(cls, "__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for slot in slots:
            if slot in ("__dict__", "__weakref__"):
                continue
            if hasattr(obj, slot):
                size += _deep_sizeof(getattr(obj, slot), seen)
    return size


def _measure_rss_mib() -> Tuple[float, float]:
    """Return (current_rss_mib, peak_rss_mib) for the current OS process."""
    gc.collect()
    # Current RSS via `ps -o rss=` (KiB on macOS and Linux)
    out = subprocess.check_output(
        ["ps", "-o", "rss=", "-p", str(os.getpid())],
        text=True,
    ).strip()
    steady_mib = int(out) / 1024.0

    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        peak_mib = ru / (1024.0 * 1024.0)
    else:
        peak_mib = ru / 1024.0
    return steady_mib, peak_mib


def _dir_bytes(path: Path) -> Tuple[int, int]:
    """Return (total_bytes, cold_pages_bytes) under `path`."""
    total = 0
    pages = 0
    pages_dir = path / "pages"
    for p in path.rglob("*"):
        if p.is_file():
            sz = p.stat().st_size
            total += sz
            if p.parent == pages_dir and p.suffix == ".zlib":
                pages += sz
    return total, pages


# ---------------------------------------------------------------------------
# Strict 3-Way Physical Index Designs (A, B; Design C = ChronoSnapshotStore)
# ---------------------------------------------------------------------------


class PerRectIndexDesign:
    """Design A (Per-Rectangle Index) and Design B (Shared Payload) with matched stats & tx-early-stop.

    - `share_payload=False` (Design A): each rectangle (initial + split remnants) owns a freshly
      copied `raw_content` string and `term_counts` dict, plus per-rectangle postings.
    - `share_payload=True` (Design B): immutable `Evidence` is stored ONCE per write and shared
      across split rectangles, while postings are still duplicated per rectangle (exact TInv-Early).
    """

    def __init__(
        self,
        share_payload: bool,
        k1: float = BM25_K1,
        b: float = BM25_B,
        block_size: int = 256,
        cold_page_size: int = 64,
    ) -> None:
        self.share_payload = share_payload
        self.k1 = k1
        self.b = b
        self.block_size = block_size
        self.cold_page_size = cold_page_size
        self._next_eid = 1
        self._next_rect_id = 1

        # Shared Evidence store (used when share_payload=True)
        self._evidence: Dict[int, Evidence] = {}
        # Rectangles per entity & per tenant
        # Rect layout: [rect_id, eid, dl, payload_or_None, counts_ref, valid_from, valid_to, tx_from, tx_to]
        self._entity_rects: Dict[Tuple[str, str], List[list]] = defaultdict(list)
        self._tenant_rects: Dict[str, List[list]] = defaultdict(list)
        # Per-rectangle postings: [eid, tf, dl, rect_ref] (tx-sorted by rect_ref[7])
        self._postings: Dict[str, Dict[str, List[list]]] = defaultdict(lambda: defaultdict(list))
        # Exact same 2D dominance stat indexes as ChronoSnapshotStore
        self._stat_N: Dict[str, _DominanceStatIndex] = defaultdict(
            lambda: _DominanceStatIndex(block_size=self.block_size)
        )
        self._stat_DL: Dict[str, _DominanceStatIndex] = defaultdict(
            lambda: _DominanceStatIndex(block_size=self.block_size)
        )

    def _emit_stat_interval(
        self, tenant: str, eid: int, dl: int, v_l: float, v_r: float, tx: float, sign: int
    ) -> None:
        if v_l >= v_r:
            return
        self._stat_N[tenant].add(tx, v_l, sign, eid)
        self._stat_DL[tenant].add(tx, v_l, sign * dl, eid)
        if v_r < INF:
            self._stat_N[tenant].add(tx, v_r, -sign, eid)
            self._stat_DL[tenant].add(tx, v_r, -sign * dl, eid)

    def write(
        self,
        tenant: str,
        entity_key: str,
        raw_content: str,
        valid_from: float,
        valid_to: float = INF,
        tx_time: float = 0.0,
    ) -> int:
        eid = self._next_eid
        self._next_eid += 1
        counts = dict(Counter(tokenize(raw_content)))
        dl = sum(counts.values())

        if self.share_payload:
            ev = Evidence(
                eid=eid,
                tenant=tenant,
                entity_key=entity_key,
                raw_content=raw_content,
                tags=(),
                dl=dl,
                term_counts=counts,
                embedding=None,
            )
            self._evidence[eid] = ev
            init_payload: Optional[str] = None
            init_counts = counts
        else:
            # Force distinct physical string copy & dict copy per rectangle
            init_payload = raw_content.encode("utf-8").decode("utf-8")
            init_counts = dict(counts)

        ek = (tenant, entity_key)
        rects = self._entity_rects[ek]
        t_post = self._postings[tenant]
        t_rects = self._tenant_rects[tenant]

        new_rects: List[list] = []
        for r in rects:
            if r[8] < INF:
                continue
            ov_l = max(r[5], valid_from)
            ov_r = min(r[6], valid_to)
            if ov_l >= ov_r:
                continue
            r[8] = tx_time
            # Compact 2-corner split delta (identical to ChronoSnapshotStore)
            self._emit_stat_interval(tenant, r[1], r[2], ov_l, ov_r, tx_time, -1)

            if r[5] < valid_from:
                rid = self._next_rect_id
                self._next_rect_id += 1
                if self.share_payload:
                    rem_payload = None
                    rem_counts = r[4]
                else:
                    rem_payload = r[3].encode("utf-8").decode("utf-8")
                    rem_counts = dict(r[4])
                new_rects.append([rid, r[1], r[2], rem_payload, rem_counts, r[5], valid_from, tx_time, INF])

            if valid_to < r[6]:
                rid = self._next_rect_id
                self._next_rect_id += 1
                if self.share_payload:
                    rem_payload = None
                    rem_counts = r[4]
                else:
                    rem_payload = r[3].encode("utf-8").decode("utf-8")
                    rem_counts = dict(r[4])
                new_rects.append([rid, r[1], r[2], rem_payload, rem_counts, valid_to, r[6], tx_time, INF])

        rid_new = self._next_rect_id
        self._next_rect_id += 1
        nr_new = [rid_new, eid, dl, init_payload, init_counts, valid_from, valid_to, tx_time, INF]
        new_rects.append(nr_new)
        self._emit_stat_interval(tenant, eid, dl, valid_from, valid_to, tx_time, +1)

        for nr in new_rects:
            rects.append(nr)
            t_rects.append(nr)
            nr_eid = nr[1]
            nr_dl = nr[2]
            for term, tf in nr[4].items():
                t_post[term].append([nr_eid, tf, nr_dl, nr])
        return eid

    def verify_tx_sorted(self, tenant: str) -> bool:
        t_post = self._postings.get(tenant, {})
        for term, plist in t_post.items():
            prev_tx = -INF
            for p in plist:
                tx_from = p[3][7]
                if tx_from < prev_tx:
                    raise AssertionError(
                        f"Posting list for term={term!r} not tx-sorted: {tx_from} < {prev_tx}"
                    )
                prev_tx = tx_from
        return True

    def recall(
        self,
        tenant: str,
        query: str,
        top_k: int = 10,
        as_of_valid: float = 0.0,
        as_of_tx: float = 0.0,
    ) -> List[Tuple[int, float]]:
        q_terms = sorted({t for t in tokenize(query) if t})
        if not q_terms or top_k <= 0:
            return []
        n_s = self._stat_N[tenant].query(as_of_valid, as_of_tx)
        if n_s <= 0:
            return []
        dl_s = self._stat_DL[tenant].query(as_of_valid, as_of_tx)
        avgdl = (dl_s / n_s) or 1.0
        k1p1 = self.k1 + 1.0
        k1_1mb = self.k1 * (1.0 - self.b)
        k1_b_inv = (self.k1 * self.b) / avgdl

        t_post = self._postings.get(tenant, {})
        contribs: Dict[int, List[float]] = defaultdict(list)
        for term in q_terms:
            plist = t_post.get(term)
            if not plist:
                continue
            matches = []
            for p in plist:
                ref_r = p[3]
                if ref_r[7] > as_of_tx:
                    break
                if as_of_tx < ref_r[8] and ref_r[5] <= as_of_valid < ref_r[6]:
                    matches.append((p[0], p[1], p[2]))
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

    def count_work(
        self, tenant: str, query: str, as_of_valid: float, as_of_tx: float
    ) -> Tuple[int, int, int]:
        """Return (posting_visits, rect_probes, distinct_candidate_count)."""
        q_terms = sorted({t for t in tokenize(query) if t})
        t_post = self._postings.get(tenant, {})
        p_vis = 0
        r_chk = 0
        cands: Set[int] = set()
        for term in q_terms:
            plist = t_post.get(term)
            if not plist:
                continue
            for p in plist:
                p_vis += 1
                ref_r = p[3]
                if ref_r[7] > as_of_tx:
                    break
                r_chk += 1
                if as_of_tx < ref_r[8] and ref_r[5] <= as_of_valid < ref_r[6]:
                    cands.add(p[0])
        return p_vis, r_chk, len(cands)

    def logical_postings(self) -> int:
        return sum(len(pl) for t_map in self._postings.values() for pl in t_map.values())

    def rect_count(self) -> int:
        return sum(len(v) for v in self._tenant_rects.values())

    def memory_breakdown_mb(self) -> Dict[str, float]:
        """Non-overlapping deep memory breakdown in MiB."""
        seen: Set[int] = set()
        # 1. Stats (N + DL dominance indexes)
        stats_b = _deep_sizeof(self._stat_N, seen) + _deep_sizeof(self._stat_DL, seen)
        # 2. Shared Evidence (for Design B) or per-rect payloads (embedded in rects for Design A)
        if self.share_payload:
            payload_b = _deep_sizeof(self._evidence, seen)
            rect_b = _deep_sizeof(self._entity_rects, seen) + _deep_sizeof(self._tenant_rects, seen)
        else:
            # Measure per-rect payload strings & term_counts dicts first, then rect containers
            payload_b = 0
            for t_rects in self._tenant_rects.values():
                for r in t_rects:
                    payload_b += _deep_sizeof(r[3], seen) + _deep_sizeof(r[4], seen)
            rect_b = _deep_sizeof(self._entity_rects, seen) + _deep_sizeof(self._tenant_rects, seen)
        # 3. Postings (rect_ref targets already in `seen`, so only posting lists & entries counted)
        posting_b = _deep_sizeof(self._postings, seen)
        mib = 1024.0 * 1024.0
        return {
            "posting_mb": round(posting_b / mib, 3),
            "rect_mb": round(rect_b / mib, 3),
            "payload_mb": round(payload_b / mib, 3),
            "stats_mb": round(stats_b / mib, 3),
        }

    def checkpoint_to_dir(self, out_dir: Path, tenant: str = "t0") -> Tuple[float, float]:
        """Persist cold pages (per-rect for A, shared-evidence for B) + rects + manifest; return (total_mb, cold_pages_mb)."""
        pages_dir = out_dir / "pages"
        pages_dir.mkdir(parents=True, exist_ok=True)
        page_files: Dict[str, str] = {}
        pid = 0

        if self.share_payload:
            items = sorted(self._evidence.items(), key=lambda kv: kv[0])
            for s in range(0, len(items), self.cold_page_size):
                pid += 1
                chunk = {
                    str(eid): {
                        "eid": ev.eid,
                        "tenant": ev.tenant,
                        "entity_key": ev.entity_key,
                        "raw_content": ev.raw_content,
                        "tags": [],
                    }
                    for eid, ev in items[s : s + self.cold_page_size]
                }
                fname = f"p_{pid}_v1.zlib"
                raw = json.dumps(chunk, ensure_ascii=False).encode("utf-8")
                (pages_dir / fname).write_bytes(zlib.compress(raw, level=6))
                page_files[str(pid)] = fname
        else:
            # Per-rectangle cold pages: every rectangle stores its own payload copy
            t_rects = self._tenant_rects.get(tenant, [])
            for s in range(0, len(t_rects), self.cold_page_size):
                pid += 1
                chunk = {
                    str(r[0]): {
                        "rect_id": r[0],
                        "eid": r[1],
                        "tenant": tenant,
                        "raw_content": r[3],
                        "tags": [],
                    }
                    for r in t_rects[s : s + self.cold_page_size]
                }
                fname = f"p_{pid}_v1.zlib"
                raw = json.dumps(chunk, ensure_ascii=False).encode("utf-8")
                (pages_dir / fname).write_bytes(zlib.compress(raw, level=6))
                page_files[str(pid)] = fname

        # Rects file (exact same 6-tuple schema as ChronoSnapshotStore)
        rect_rows = [
            [
                r[0],
                r[1],
                r[5],
                None if r[6] == INF else r[6],
                r[7],
                None if r[8] == INF else r[8],
            ]
            for r in self._tenant_rects.get(tenant, [])
        ]
        rects_comp = zlib.compress(json.dumps(rect_rows, ensure_ascii=False).encode("utf-8"), level=6)
        (out_dir / "rects_v1.zlib").write_bytes(rects_comp)

        manifest = {
            "generation": 1,
            "next_eid": self._next_eid,
            "next_rect_id": self._next_rect_id,
            "page_files": page_files,
            "rects_file": "rects_v1.zlib",
            "purged_eids": [],
            "retained_agg": {},
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

        tot_b, pages_b = _dir_bytes(out_dir)
        mib = 1024.0 * 1024.0
        return round(tot_b / mib, 3), round(pages_b / mib, 3)


def _count_work_design_c(
    es: ChronoSnapshotStore, tenant: str, query: str, vq: float, tq: float
) -> Tuple[int, int, int]:
    """Return (posting_visits, rect_probes, distinct_candidate_count) for Design C (ES-Zero)."""
    q_terms = sorted({t for t in tokenize(query) if t})
    t_post = es._postings.get(tenant, {})
    p_vis = 0
    r_chk = 0
    cands: Set[int] = set()
    for term in q_terms:
        pl = t_post.get(term)
        if pl is None or pl.live_count == 0:
            continue
        n = len(pl.eids)
        bs = pl.block_size
        eids = pl.eids
        rrefs = pl.rects_refs
        txs = pl.txs
        vfs = pl.vfs
        min_txs = pl._block_min_tx
        min_vfs = pl._block_min_vf
        sorted_tx = pl._sorted_by_tx

        done = False
        for b in range(len(min_txs)):
            if min_txs[b] > tq:
                if sorted_tx:
                    break
                continue
            if min_vfs[b] > vq:
                continue
            s = b * bs
            e = min(s + bs, n)
            for i in range(s, e):
                p_vis += 1
                eid = eids[i]
                if eid == 0:
                    continue
                if txs[i] > tq:
                    if sorted_tx:
                        done = True
                        break
                    continue
                if vfs[i] > vq:
                    continue
                for r in rrefs[i]:
                    r_chk += 1
                    if r.tx_from <= tq < r.tx_to and r.valid_from <= vq < r.valid_to:
                        cands.add(eid)
                        break
            if done:
                break
    return p_vis, r_chk, len(cands)


def _memory_breakdown_design_c_mb(es: ChronoSnapshotStore) -> Dict[str, float]:
    """Non-overlapping deep memory breakdown in MiB for ChronoSnapshotStore (Design C)."""
    seen: Set[int] = set()
    # 1. Stats (N + DL + DF)
    stats_b = (
        _deep_sizeof(es._stat_N, seen)
        + _deep_sizeof(es._stat_DL, seen)
        + _deep_sizeof(es._stat_DF, seen)
    )
    # 2. Shared Payload (Evidence + in-memory compressed cold store)
    payload_b = (
        _deep_sizeof(es._evidence, seen)
        + _deep_sizeof(es._doc_len, seen)
        + _deep_sizeof(es._cold, seen)
    )
    # 3. Rectangles & entity/eid rect maps
    rect_b = (
        _deep_sizeof(es._entity_rects, seen)
        + _deep_sizeof(es._eid_rects, seen)
        + _deep_sizeof(es._eid_to_entity, seen)
        + _deep_sizeof(es._entity_last_tx, seen)
        + _deep_sizeof(es._entity_watermarks, seen)
    )
    # 4. Postings (_TemporalPostingList; rects_refs target lists already in `seen`)
    posting_b = _deep_sizeof(es._postings, seen)
    # 5. Active-head auxiliary index (maintained by ChronoSnapshotStore)
    head_b = (
        _deep_sizeof(es._head_active_eids, seen)
        + _deep_sizeof(es._head_postings, seen)
        + _deep_sizeof(es._head_DF, seen)
    )
    mib = 1024.0 * 1024.0
    return {
        "posting_mb": round(posting_b / mib, 3),
        "rect_mb": round(rect_b / mib, 3),
        "payload_mb": round(payload_b / mib, 3),
        "stats_mb": round(stats_b / mib, 3),
        "head_aux_mb": round(head_b / mib, 3),
    }


def _check_exact_pair(
    r1: List[Tuple[int, float]], r2: List[Tuple[int, float]]
) -> Tuple[bool, float]:
    ids1 = [eid for eid, _ in r1]
    ids2 = [eid for eid, _ in r2]
    if ids1 != ids2:
        return False, float("inf")
    max_d = 0.0
    for (_, s1), (_, s2) in zip(r1, r2):
        d = abs(s1 - s2)
        if d > max_d:
            max_d = d
    return True, max_d


# ---------------------------------------------------------------------------
# Workload Stream Generators (100% matching R8 Exp 3B & Exp 1)
# ---------------------------------------------------------------------------

REVISION_REGIMES = [
    {"key": "full_replace", "label": "Full Replacement", "mode": "full_replace", "p_fin": 0.0},
    {"key": "suffix_replace", "label": "Suffix Replacement", "mode": "suffix", "p_fin": 0.0},
    {"key": "mid_retro", "label": "Medium Retroactive", "mode": "retro", "p_fin": 0.45},
    {"key": "high_retro", "label": "High Retroactive", "mode": "retro", "p_fin": 0.90},
]

STUDY_B_REGIMES = [
    {"key": "full_replace", "label": "Full Replacement", "n_docs": 30000, "n_entities": 1500},
    {"key": "suffix_replace", "label": "Suffix Replacement", "n_docs": 30000, "n_entities": 1500},
    {"key": "mid_retro", "label": "Medium Retroactive", "n_docs": 30000, "n_entities": 1500},
    {"key": "high_retro", "label": "High Retroactive", "n_docs": 30000, "n_entities": 1500},
    {"key": "pos_corr", "label": "Positive Correlation", "n_docs": 20000, "n_entities": 1000},
    {"key": "neg_corr", "label": "Negative Correlation", "n_docs": 20000, "n_entities": 1000},
]


def _generate_shared_base_ops(
    words: List[str], cdf: List[float], seed: int, n_docs: int = 30000, n_entities: int = 1500, vf_mod: int = 3000
) -> List[Tuple[int, int, str, float, float, float, float]]:
    """Exact shared per-seed base operation sequence (matches R8 Exp 3B)."""
    rng = random.Random(seed)
    geom = random.Random(seed + 999)
    base_ops: List[Tuple[int, int, str, float, float, float, float]] = []
    for i in range(n_docs):
        txt = sample_zipf_doc(rng, words, cdf, 10, 18)
        tx = float(1000 + i)
        valid_start = float(1 + geom.randint(0, vf_mod))
        width = float(geom.randint(20, 200))
        rand_p = geom.random()
        base_ops.append((i, i % n_entities, txt, tx, valid_start, width, rand_p))
    return base_ops


def _materialize_revision_stream(
    base_ops: List[Tuple[int, int, str, float, float, float, float]], mode: str, p_fin: float
) -> List[Tuple[str, str, float, float, float]]:
    seen_ent: Set[str] = set()
    ops: List[Tuple[str, str, float, float, float]] = []
    for _doc_id, entity_idx, txt, tx, valid_start, width, rand_p in base_ops:
        ek = f"ent_{entity_idx}"
        if mode == "full_replace":
            vf, vt = 1.0, INF
        else:
            if ek not in seen_ent:
                seen_ent.add(ek)
                vf, vt = 1.0, INF
            elif mode == "suffix":
                vf, vt = valid_start, INF
            else:
                vf = valid_start
                vt = (valid_start + width) if (rand_p < p_fin) else INF
        ops.append((ek, txt, vf, vt, tx))
    return ops


def _generate_correlation_stream(
    words: List[str], cdf: List[float], corr_mode: str
) -> List[Tuple[str, str, float, float, float]]:
    """Exact R8 Exp 1 geometry (20K docs, 1,000 entities, p_fin=0.5) for Positive / Negative Correlation."""
    assert corr_mode in ("pos_corr", "neg_corr")
    n_docs = 20000
    n_entities = 1000
    vf_mod = 2000
    p_fin = 0.5

    geom = random.Random(81001)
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

    # Simulate exact final rectangle count r_i per write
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

    doc_rng = random.Random(81002)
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


def _generate_seed_queries(
    words: List[str], seed: int, n_docs: int = 30000, vf_mod: int = 3000, n_queries: int = 150
) -> List[Tuple[str, float, float]]:
    q_rng = random.Random(seed + 5000)
    return [
        (
            " ".join(
                q_rng.sample(
                    words[0:15] if qi < 50 else (words[40:151] if qi < 100 else words[500:2001]),
                    k=2,
                )
            ),
            float(q_rng.randint(10, vf_mod - 10)),
            float(1000 + q_rng.randint(int(n_docs * 0.2), int(n_docs * 0.85))),
        )
        for qi in range(n_queries)
    ]


# ---------------------------------------------------------------------------
# Study A: Strict 3-Way Evidence Sharing Isolation Ablation
# ---------------------------------------------------------------------------


def run_study_a_isolation(words: List[str], cdf: List[float]) -> dict:
    """3-way physical isolation ablation: 4 regimes x 3 seeds x 150 queries at 30K docs."""
    n_docs = 30000
    n_entities = 1500
    vf_mod = 3000
    n_queries = 150
    seeds = (83101, 83102, 83103)

    # Pre-generate shared base stream & query set per seed BEFORE running any regime
    seed_base_ops = {
        seed: _generate_shared_base_ops(words, cdf, seed, n_docs, n_entities, vf_mod)
        for seed in seeds
    }
    seed_queries = {
        seed: _generate_seed_queries(words, seed, n_docs, vf_mod, n_queries)
        for seed in seeds
    }

    regimes_out: List[dict] = []
    for reg in REVISION_REGIMES:
        per_design_seeds: Dict[str, List[dict]] = {"A": [], "B": [], "C": []}
        total_exact_hits = 0
        total_q = len(seeds) * n_queries
        max_score_diff_reg = 0.0

        for seed in seeds:
            ops = _materialize_revision_stream(seed_base_ops[seed], reg["mode"], reg["p_fin"])
            qlist = seed_queries[seed]

            # Build & time ingest for each design independently (clean GC before each)
            gc.collect()
            des_a = PerRectIndexDesign(share_payload=False, block_size=256)
            t0 = time.perf_counter()
            for ek, txt, vf, vt, tx in ops:
                des_a.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
            upd_a_ms = (time.perf_counter() - t0) * 1000.0
            des_a.verify_tx_sorted("t0")

            gc.collect()
            des_b = PerRectIndexDesign(share_payload=True, block_size=256)
            t0 = time.perf_counter()
            for ek, txt, vf, vt, tx in ops:
                des_b.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
            upd_b_ms = (time.perf_counter() - t0) * 1000.0
            des_b.verify_tx_sorted("t0")

            gc.collect()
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
            upd_c_ms = (time.perf_counter() - t0) * 1000.0

            # Sanity checks on structural invariants
            sb_c = des_c.storage_breakdown()
            assert des_a.rect_count() == sb_c["rect_count"], "Rect count mismatch A vs C"
            assert des_b.rect_count() == sb_c["rect_count"], "Rect count mismatch B vs C"
            assert des_a.logical_postings() == des_b.logical_postings(), "Posting count mismatch A vs B"

            # Rotated 3-way query timing
            lat: Dict[str, List[float]] = {"A": [], "B": [], "C": []}
            exact_hits = 0
            max_err = 0.0
            for qi, (q, vq, tq) in enumerate(qlist):
                order = ("A", "B", "C") if (qi % 3 == 0) else (("B", "C", "A") if (qi % 3 == 1) else ("C", "A", "B"))
                res_map: Dict[str, List[Tuple[int, float]]] = {}
                for dk in order:
                    if dk == "A":
                        t0 = time.perf_counter()
                        res_map["A"] = des_a.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                        lat["A"].append((time.perf_counter() - t0) * 1000.0)
                    elif dk == "B":
                        t0 = time.perf_counter()
                        res_map["B"] = des_b.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                        lat["B"].append((time.perf_counter() - t0) * 1000.0)
                    else:
                        t0 = time.perf_counter()
                        rc_raw = des_c.recall("t0", q, top_k=10, as_of_valid=vq, as_of_tx=tq)
                        lat["C"].append((time.perf_counter() - t0) * 1000.0)
                        res_map["C"] = [(ev.eid, sc) for ev, sc in rc_raw]

                ok_ac, err_ac = _check_exact_pair(res_map["A"], res_map["C"])
                ok_bc, err_bc = _check_exact_pair(res_map["B"], res_map["C"])
                if ok_ac and ok_bc:
                    exact_hits += 1
                err_q = max(err_ac, err_bc)
                if err_q > max_err:
                    max_err = err_q

            assert exact_hits == n_queries, f"StudyA {reg['key']} seed={seed}: exact {exact_hits}/{n_queries}"
            assert max_err < 1e-12, f"StudyA {reg['key']} seed={seed}: max_err={max_err}"
            total_exact_hits += exact_hits
            if max_err > max_score_diff_reg:
                max_score_diff_reg = max_err

            # Post-timing exact work counters
            pvis_a, rchk_a, cand_a = [], [], []
            pvis_b, rchk_b, cand_b = [], [], []
            pvis_c, rchk_c, cand_c = [], [], []
            for q, vq, tq in qlist:
                pa, ra, ca = des_a.count_work("t0", q, vq, tq)
                pb, rb, cb = des_b.count_work("t0", q, vq, tq)
                pc, rc, cc = _count_work_design_c(des_c, "t0", q, vq, tq)
                assert ca == cb == cc, f"Candidate count mismatch: A={ca}, B={cb}, C={cc}"
                pvis_a.append(pa); rchk_a.append(ra); cand_a.append(ca)
                pvis_b.append(pb); rchk_b.append(rb); cand_b.append(cb)
                pvis_c.append(pc); rchk_c.append(rc); cand_c.append(cc)

            for dk, upd_ms, pv, rc, cd in (
                ("A", upd_a_ms, pvis_a, rchk_a, cand_a),
                ("B", upd_b_ms, pvis_b, rchk_b, cand_b),
                ("C", upd_c_ms, pvis_c, rchk_c, cand_c),
            ):
                per_design_seeds[dk].append(
                    {
                        "seed": seed,
                        "posting_visits": round(statistics.mean(pv), 1),
                        "rect_probes": round(statistics.mean(rc), 1),
                        "candidate_count": round(statistics.mean(cd), 1),
                        "query_p50_ms": round(percentile(lat[dk], 50), 3),
                        "query_p99_ms": round(percentile(lat[dk], 99), 3),
                        "update_wall_ms": round(upd_ms, 1),
                        "exact_agreement": round(exact_hits / n_queries, 4),
                        "max_score_diff": max_err,
                    }
                )

            del des_a, des_b, des_c, ops
            gc.collect()

        design_labels = {
            "A": "Design A (Per-Rect Index)",
            "B": "Design B (Shared Payload)",
            "C": "Design C (Evidence Sharing)",
        }
        designs_summary: Dict[str, dict] = {}
        for dk in ("A", "B", "C"):
            ss = per_design_seeds[dk]
            designs_summary[dk] = {
                "design_key": dk,
                "label": design_labels[dk],
                "posting_visits": round(statistics.mean(x["posting_visits"] for x in ss), 1),
                "rect_probes": round(statistics.mean(x["rect_probes"] for x in ss), 1),
                "candidate_count": round(statistics.mean(x["candidate_count"] for x in ss), 1),
                "query_p50_ms": round(statistics.mean(x["query_p50_ms"] for x in ss), 3),
                "query_p99_ms": round(statistics.mean(x["query_p99_ms"] for x in ss), 3),
                "update_wall_ms": round(statistics.mean(x["update_wall_ms"] for x in ss), 1),
                "exact_agreement": round(total_exact_hits / total_q, 4),
                "max_score_diff": max_score_diff_reg,
                "per_seed": ss,
            }

        c_p50 = max(1e-9, designs_summary["C"]["query_p50_ms"])
        designs_summary["A"]["speedup_c_over_self"] = round(designs_summary["A"]["query_p50_ms"] / c_p50, 2)
        designs_summary["B"]["speedup_c_over_self"] = round(designs_summary["B"]["query_p50_ms"] / c_p50, 2)
        designs_summary["C"]["speedup_c_over_self"] = 1.0

        reg_row = {
            "key": reg["key"],
            "label": reg["label"],
            "p_fin": reg["p_fin"],
            "exact_agreement": round(total_exact_hits / total_q, 4),
            "max_score_diff": max_score_diff_reg,
            "designs": designs_summary,
        }
        regimes_out.append(reg_row)
        print(
            f"[StudyA] {reg['key']:14s}: "
            f"A(P50={designs_summary['A']['query_p50_ms']:.3f}ms, Upd={designs_summary['A']['update_wall_ms']:.0f}ms) | "
            f"B(P50={designs_summary['B']['query_p50_ms']:.3f}ms, Upd={designs_summary['B']['update_wall_ms']:.0f}ms) | "
            f"C(P50={designs_summary['C']['query_p50_ms']:.3f}ms, Upd={designs_summary['C']['update_wall_ms']:.0f}ms) | "
            f"C/A={designs_summary['A']['speedup_c_over_self']:.2f}x C/B={designs_summary['B']['speedup_c_over_self']:.2f}x "
            f"Pvis(B/C)={designs_summary['B']['posting_visits']:.0f}/{designs_summary['C']['posting_visits']:.0f} "
            f"Cand={designs_summary['C']['candidate_count']:.1f}",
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
# Study B: Isolated-Process Physical Space & RSS Decomposition
# ---------------------------------------------------------------------------


def _run_rss_worker(design: str, regime_key: str) -> dict:
    """Execute a single (design, regime) in a clean fresh Python process and return exact metrics."""
    assert design in ("A", "B", "C")
    words, cdf = build_zipf_vocab(10000, alpha=1.1)

    if regime_key in ("pos_corr", "neg_corr"):
        ops = _generate_correlation_stream(words, cdf, regime_key)
    else:
        reg_cfg = {r["key"]: r for r in REVISION_REGIMES}[regime_key]
        base_ops = _generate_shared_base_ops(words, cdf, seed=83101, n_docs=30000, n_entities=1500, vf_mod=3000)
        ops = _materialize_revision_stream(base_ops, reg_cfg["mode"], reg_cfg["p_fin"])
        del base_ops

    del words, cdf
    gc.collect()

    if design in ("A", "B"):
        store = PerRectIndexDesign(share_payload=(design == "B"), block_size=256, cold_page_size=64)
        for ek, txt, vf, vt, tx in ops:
            store.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
        del ops
        gc.collect()

        steady_rss_mib, peak_rss_mib = _measure_rss_mib()
        mem = store.memory_breakdown_mb()
        logical_postings = store.logical_postings()
        rect_count = store.rect_count()

        with tempfile.TemporaryDirectory(prefix=f"r11_disk_{design}_{regime_key}_") as td:
            disk_mb, cold_pages_disk_mb = store.checkpoint_to_dir(Path(td), tenant="t0")

        return {
            "design": design,
            "regime": regime_key,
            "rect_count": rect_count,
            "logical_postings": logical_postings,
            "posting_mb": mem["posting_mb"],
            "rect_mb": mem["rect_mb"],
            "payload_mb": mem["payload_mb"],
            "stats_mb": mem["stats_mb"],
            "head_aux_mb": 0.0,
            "steady_rss_mib": round(steady_rss_mib, 2),
            "peak_rss_mib": round(peak_rss_mib, 2),
            "disk_mb": disk_mb,
            "cold_pages_disk_mb": cold_pages_disk_mb,
        }
    else:
        # Design C: in-memory RSS measurement first (no disk I/O contamination)
        es = ChronoSnapshotStore(
            block_size=256,
            posting_block_size=128,
            cold_page_size=64,
            df_promote_threshold=32,
            adaptive_budget_events=0,
        )
        for ek, txt, vf, vt, tx in ops:
            es.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)

        # Keep ops only if needed for checkpoint; better: measure RSS right after dropping ops!
        sb = es.storage_breakdown()
        # Capture ops? No, to measure real checkpoint() disk bytes without keeping ops in RAM during RSS:
        # We can flush es's own in-memory evidence/rects? Even cleaner: write a disk-backed store AFTER measuring RSS!
        # Wait: we need `ops` to populate disk-backed ChronoSnapshotStore unless we extract from `es`,
        # OR we measure RSS with `ops` deleted and then re-instantiate disk-backed store from `es._evidence` / `es._cold`?
        # Even simpler and 100% exact: `es` has `_cold` already populated; to call real `ChronoSnapshotStore.checkpoint()`,
        # let's set `es.data_dir = Path(td)`? No, don't poke internals — just re-run checkpoint in a temp dir by
        # reading `ops`? Actually we can attach `pages_dir`? Better: measure RSS right after `del ops; gc.collect()`,
        # then regenerate `ops` (takes <0.2s) to run a real disk-backed `ChronoSnapshotStore(data_dir=td)` + `checkpoint()`!
        del ops
        gc.collect()

        steady_rss_mib, peak_rss_mib = _measure_rss_mib()
        mem = _memory_breakdown_design_c_mb(es)
        logical_postings = sb["posting_pairs"]
        rect_count = sb["rect_count"]
        del es
        gc.collect()

        # Real on-disk bytes after ChronoSnapshotStore.checkpoint()
        words2, cdf2 = build_zipf_vocab(10000, alpha=1.1)
        if regime_key in ("pos_corr", "neg_corr"):
            ops2 = _generate_correlation_stream(words2, cdf2, regime_key)
        else:
            reg_cfg = {r["key"]: r for r in REVISION_REGIMES}[regime_key]
            base_ops2 = _generate_shared_base_ops(words2, cdf2, seed=83101, n_docs=30000, n_entities=1500, vf_mod=3000)
            ops2 = _materialize_revision_stream(base_ops2, reg_cfg["mode"], reg_cfg["p_fin"])
        with tempfile.TemporaryDirectory(prefix=f"r11_disk_C_{regime_key}_") as td:
            es_disk = ChronoSnapshotStore(
                block_size=256,
                posting_block_size=128,
                cold_page_size=64,
                df_promote_threshold=32,
                adaptive_budget_events=0,
                data_dir=td,
                sync_wal=False,
            )
            for ek, txt, vf, vt, tx in ops2:
                es_disk.write("t0", ek, txt, valid_from=vf, valid_to=vt, tx_time=tx)
            es_disk.checkpoint()
            es_disk.close()
            tot_b, pages_b = _dir_bytes(Path(td))
            mib = 1024.0 * 1024.0
            disk_mb = round(tot_b / mib, 3)
            cold_pages_disk_mb = round(pages_b / mib, 3)

        return {
            "design": design,
            "regime": regime_key,
            "rect_count": rect_count,
            "logical_postings": logical_postings,
            "posting_mb": mem["posting_mb"],
            "rect_mb": mem["rect_mb"],
            "payload_mb": mem["payload_mb"],
            "stats_mb": mem["stats_mb"],
            "head_aux_mb": mem["head_aux_mb"],
            "steady_rss_mib": round(steady_rss_mib, 2),
            "peak_rss_mib": round(peak_rss_mib, 2),
            "disk_mb": disk_mb,
            "cold_pages_disk_mb": cold_pages_disk_mb,
        }


def run_study_b_space_and_rss() -> dict:
    """Spawn fresh isolated subprocesses for every (regime, design) pair."""
    script_path = Path(__file__).resolve()
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"

    regimes_out: List[dict] = []
    for reg in STUDY_B_REGIMES:
        rkey = reg["key"]
        des_res: Dict[str, dict] = {}
        for dk in ("A", "B", "C"):
            out = subprocess.check_output(
                [sys.executable, "-B", str(script_path), "--rss-worker", dk, rkey],
                cwd=str(ROOT),
                env=env,
                text=True,
            ).strip()
            # Parse last JSON line
            rec = json.loads(out.splitlines()[-1])
            des_res[dk] = rec

        a, b, c = des_res["A"], des_res["B"], des_res["C"]
        assert a["rect_count"] == b["rect_count"] == c["rect_count"], (
            f"StudyB {rkey}: rect_count mismatch A={a['rect_count']} B={b['rect_count']} C={c['rect_count']}"
        )
        assert a["logical_postings"] == b["logical_postings"], (
            f"StudyB {rkey}: logical_postings mismatch A={a['logical_postings']} B={b['logical_postings']}"
        )

        post_red_pct = (a["logical_postings"] - c["logical_postings"]) / max(1, a["logical_postings"]) * 100.0
        post_mb_red_vs_b = (b["posting_mb"] - c["posting_mb"]) / max(1e-9, b["posting_mb"]) * 100.0
        rss_red_vs_a = (a["steady_rss_mib"] - c["steady_rss_mib"]) / max(1e-9, a["steady_rss_mib"]) * 100.0
        rss_red_vs_b = (b["steady_rss_mib"] - c["steady_rss_mib"]) / max(1e-9, b["steady_rss_mib"]) * 100.0
        peak_red_vs_a = (a["peak_rss_mib"] - c["peak_rss_mib"]) / max(1e-9, a["peak_rss_mib"]) * 100.0
        peak_red_vs_b = (b["peak_rss_mib"] - c["peak_rss_mib"]) / max(1e-9, b["peak_rss_mib"]) * 100.0
        disk_red_vs_a = (a["disk_mb"] - c["disk_mb"]) / max(1e-9, a["disk_mb"]) * 100.0
        cold_red_vs_a = (a["cold_pages_disk_mb"] - c["cold_pages_disk_mb"]) / max(1e-9, a["cold_pages_disk_mb"]) * 100.0

        row = {
            "key": rkey,
            "label": reg["label"],
            "n_docs": reg["n_docs"],
            "n_entities": reg["n_entities"],
            "rect_count": c["rect_count"],
            "logical_posting_reduction_pct": round(post_red_pct, 1),
            "posting_mb_reduction_c_vs_b_pct": round(post_mb_red_vs_b, 1),
            "steady_rss_reduction_c_vs_a_pct": round(rss_red_vs_a, 1),
            "steady_rss_reduction_c_vs_b_pct": round(rss_red_vs_b, 1),
            "peak_rss_reduction_c_vs_a_pct": round(peak_red_vs_a, 1),
            "peak_rss_reduction_c_vs_b_pct": round(peak_red_vs_b, 1),
            "disk_reduction_c_vs_a_pct": round(disk_red_vs_a, 1),
            "cold_pages_disk_reduction_c_vs_a_pct": round(cold_red_vs_a, 1),
            "designs": des_res,
        }
        regimes_out.append(row)
        print(
            f"[StudyB] {rkey:14s}: LogPostRed={post_red_pct:5.1f}% | "
            f"PostMB(B->C)={b['posting_mb']:.1f}->{c['posting_mb']:.1f} ({post_mb_red_vs_b:+.1f}%) | "
            f"RSS(A/B/C)={a['steady_rss_mib']:.1f}/{b['steady_rss_mib']:.1f}/{c['steady_rss_mib']:.1f} MiB "
            f"(C vs A={rss_red_vs_a:+.1f}%, vs B={rss_red_vs_b:+.1f}%) | "
            f"Disk(A/C)={a['disk_mb']:.2f}/{c['disk_mb']:.2f} MB (Cold={a['cold_pages_disk_mb']:.2f}/{c['cold_pages_disk_mb']:.2f})",
            flush=True,
        )

    return {"regimes": regimes_out}


# ---------------------------------------------------------------------------
# Deterministic LaTeX Generators (paper/generated_r11_tables.tex & numbers.tex)
# ---------------------------------------------------------------------------


def _fmt_int(v: int) -> str:
    return f"{int(v):,}".replace(",", "{,}")


def _fmt_signed_pct(v: float) -> str:
    # Positive means reduction (saving); negative means overhead
    return f"{v:+.1f}\\%"


def _validate_r11_max_score_diff(sa: dict) -> float:
    """Validate all R11 max_score_diff fields are finite and < 1e-12; return max_err."""
    errs: List[float] = []
    for r in sa["regimes"]:
        errs.append(float(r["max_score_diff"]))
        for d in r["designs"].values():
            errs.append(float(d["max_score_diff"]))
            for ps in d.get("per_seed", []):
                errs.append(float(ps["max_score_diff"]))
    if not errs:
        raise ValueError("R11 results missing max_score_diff fields")
    max_err = max(errs)
    if (not math.isfinite(max_err)) or max_err >= 1e-12:
        raise ValueError(f"R11 max_score_diff validation failed: max_score_diff={max_err}")
    return max_err


def _fmt_min_triple_r11(va: float, vb: float, vc: float, fmt: str = "{:.1f}") -> str:
    mn = min(va, vb, vc)
    parts = []
    for v in (va, vb, vc):
        s = fmt.format(v)
        parts.append(f"\\textbf{{{s}}}" if v == mn else s)
    return " / ".join(parts)


def generate_r11_tables(results: dict, out_path: Path) -> None:
    meta = results["metadata"]
    sa = results["study_a_isolation"]
    sb = results["study_b_space_and_rss"]

    min_agree_pct = min(r["exact_agreement"] for r in sa["regimes"]) * 100.0
    max_err = _validate_r11_max_score_diff(sa)
    n_seeds = len(sa["seeds"])
    n_q = sa["n_queries_per_seed"]

    lines: List[str] = [
        "% AUTO-GENERATED by bench/run_r11_physical_study.py from bench/r11_physical_results.json",
        f"% Timestamp (UTC): {meta['timestamp_utc']}",
        f"% snapshot_engine.py SHA256: {meta['snapshot_engine_sha256']}",
        "% DO NOT EDIT MANUALLY -- regenerate via: PYTHONHASHSEED=0 python3 -B bench/run_r11_physical_study.py --regen-only",
        "",
        "\\newcommand{\\TableRElevenPhysicalStudy}{%",
        "\\begin{table*}[t]",
        "\\centering",
        (
            "\\caption{Matched three-design comparison and end-to-end space/RSS decomposition across three physical index designs "
            "under identical tokenizer, BM25 parameters, snapshot $(N, \\text{DL})$ dominance indexes, and candidate sorting "
            "(the comparison includes differences in posting layout and temporal block pruning, which Table~\\ref{tab:r12_matched_kernel} "
            "separates in a same-kernel $2\\times 2$ ablation): \\textbf{Design~A} (Per-Rectangle Index: duplicates payload and postings per rectangle), "
            "\\textbf{Design~B} (Shared Payload: shares immutable \\texttt{Evidence}, duplicates postings per rectangle), "
            "and \\textbf{Design~C} (Evidence Sharing \\texttt{ES-Zero}: shares both payload and postings). "
            f"Top (Part~A): matched three-design comparison at $30\\text{{K}}$ docs ($1{{,}}500$ entities, {n_seeds} seeds $\\times$ {n_q} "
            f"rotated queries, {min_agree_pct:.1f}\\% exact top-$10$ agreement, max score diff {max_err:.1e}). "
            "Bottom (Part~B): isolated-process physical memory decomposition (deep container MiB), real OS steady/peak RSS (MiB), "
            "and post-checkpoint on-disk size (MiB, cold pages + rects + manifest; bold marks the fastest or lowest-memory/disk design per row).}"
        ),
        "\\label{tab:r11_physical_study}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llrrrrrrrr@{}}",
        "\\toprule",
        f"\\multicolumn{{10}}{{@{{}}l}}{{\\textbf{{Part A: Matched Three-Design Comparison ($30\\text{{K}}$ Docs, $1{{,}}500$ Entities, {n_seeds} Seeds $\\times$ {n_q} Queries)}}}} \\\\",
        "\\midrule",
        "Regime & Design & $P_{\\text{vis}}$ & $R_{\\text{chk}}$ & Cand. & Query P50 & Query P99 & Update Wall & P50 Speedup & Agreement \\\\",
        " &  & (Mean) & (Mean) & (Docs) & (ms) & (ms) & (ms) & (Design / C) & (Top-10) \\\\",
        "\\midrule",
    ]

    for idx_r, r in enumerate(sa["regimes"]):
        if idx_r > 0:
            lines.append("\\cmidrule(lr){1-10}")
        min_p50 = min(r["designs"][k]["query_p50_ms"] for k in ("A", "B", "C"))
        min_p99 = min(r["designs"][k]["query_p99_ms"] for k in ("A", "B", "C"))
        min_upd = min(r["designs"][k]["update_wall_ms"] for k in ("A", "B", "C"))
        for idx_d, dk in enumerate(("A", "B", "C")):
            d = r["designs"][dk]
            reg_cell = r["label"] if idx_d == 0 else ""
            if dk == "C":
                spd_cell = "---"
            else:
                spd_val = d["speedup_c_over_self"]
                spd_txt = f"{spd_val:.2f}$\\times$"
                spd_cell = f"\\textbf{{{spd_txt}}}" if spd_val > 1.0 else spd_txt
            agree_pct = d["exact_agreement"] * 100.0
            des_lbl = {
                "A": "A: Per-Rect Index",
                "B": "B: Shared Payload",
                "C": "C: Evidence Sharing",
            }[dk]
            p50_s = f"\\textbf{{{d['query_p50_ms']:.3f}}}" if d["query_p50_ms"] == min_p50 else f"{d['query_p50_ms']:.3f}"
            p99_s = f"\\textbf{{{d['query_p99_ms']:.3f}}}" if d["query_p99_ms"] == min_p99 else f"{d['query_p99_ms']:.3f}"
            upd_s = f"\\textbf{{{d['update_wall_ms']:.0f}}}" if d["update_wall_ms"] == min_upd else f"{d['update_wall_ms']:.0f}"
            lines.append(
                f"{reg_cell} & {des_lbl} & {d['posting_visits']:.0f} & {d['rect_probes']:.0f} & "
                f"{d['candidate_count']:.1f} & {p50_s} & {p99_s} & {upd_s} & {spd_cell} & {agree_pct:.1f}\\% \\\\"
            )

    lines.extend([
        "\\midrule",
        "\\multicolumn{10}{@{}l}{\\textbf{Part B: End-to-End Physical Space \\& Isolated-Process RSS Decomposition (Fresh Subprocess per Design $\\times$ Regime)}} \\\\",
        "\\midrule",
        "Regime ($N$) & Log.\\ Post.\\ Red. & Post.\\ MB & Rect+Pay.\\ MB & Stats MB & Steady RSS (MiB) & Peak RSS (MiB) & RSS Red.\\ (C vs.) & Disk MB & Cold-Page Red. \\\\",
        " & (A=B $\\to$ C) & (B $\\to$ C) & (A / B / C) & (A / C) & (A / B / C) & (A / B / C) & (A / B) & (A / B / C) & (C vs.\\ A) \\\\",
        "\\midrule",
    ])

    for r in sb["regimes"]:
        a = r["designs"]["A"]
        b = r["designs"]["B"]
        c = r["designs"]["C"]
        n_tag = f"{r['n_docs'] // 1000}\\text{{K}}"
        rp_a = a["rect_mb"] + a["payload_mb"]
        rp_b = b["rect_mb"] + b["payload_mb"]
        rp_c = c["rect_mb"] + c["payload_mb"]
        steady_s = _fmt_min_triple_r11(a["steady_rss_mib"], b["steady_rss_mib"], c["steady_rss_mib"], "{:.1f}")
        peak_s = _fmt_min_triple_r11(a["peak_rss_mib"], b["peak_rss_mib"], c["peak_rss_mib"], "{:.1f}")
        disk_s = _fmt_min_triple_r11(a["disk_mb"], b["disk_mb"], c["disk_mb"], "{:.2f}")
        red_a_v = r["steady_rss_reduction_c_vs_a_pct"]
        red_b_v = r["steady_rss_reduction_c_vs_b_pct"]
        red_a_s = f"\\textbf{{{_fmt_signed_pct(red_a_v)}}}" if red_a_v > 0.0 else _fmt_signed_pct(red_a_v)
        red_b_s = f"\\textbf{{{_fmt_signed_pct(red_b_v)}}}" if red_b_v > 0.0 else _fmt_signed_pct(red_b_v)
        cold_v = r["cold_pages_disk_reduction_c_vs_a_pct"]
        cold_s = f"\\textbf{{{cold_v:.1f}\\%}}" if cold_v > 0.0 else f"{cold_v:.1f}\\%"
        lines.append(
            f"{r['label']} (${n_tag}$) & {r['logical_posting_reduction_pct']:.1f}\\% & "
            f"{b['posting_mb']:.1f} $\\to$ {c['posting_mb']:.1f} & "
            f"{rp_a:.1f} / {rp_b:.1f} / {rp_c:.1f} & "
            f"{a['stats_mb']:.1f} / {c['stats_mb']:.1f} & "
            f"{steady_s} & {peak_s} & "
            f"{red_a_s} / {red_b_s} & "
            f"{disk_s} & {cold_s} \\\\"
        )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "}",
        "",
    ])

    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_r11_numbers(results: dict, out_path: Path) -> None:
    meta = results["metadata"]
    sa = results["study_a_isolation"]
    sb = results["study_b_space_and_rss"]

    min_agree_pct = min(r["exact_agreement"] for r in sa["regimes"]) * 100.0
    max_err = _validate_r11_max_score_diff(sa)
    lines: List[str] = [
        "% AUTO-GENERATED by bench/run_r11_physical_study.py from bench/r11_physical_results.json",
        f"% Timestamp (UTC): {meta['timestamp_utc']}",
        f"% snapshot_engine.py SHA256: {meta['snapshot_engine_sha256']}",
        "% DO NOT EDIT MANUALLY -- regenerate via: PYTHONHASHSEED=0 python3 -B bench/run_r11_physical_study.py --regen-only",
        "",
        f"\\newcommand{{\\NumRElevenMinExactAgreementPct}}{{{min_agree_pct:.1f}\\%}}",
        f"\\newcommand{{\\NumRElevenMaxScoreDiff}}{{{max_err:.1e}}}",
        "",
        "% --- Study A: Matched Three-Design Comparison ---",
    ]

    tag_map_a = {
        "full_replace": "Replace",
        "suffix_replace": "Suffix",
        "mid_retro": "MidRetro",
        "high_retro": "HighRetro",
    }
    for r in sa["regimes"]:
        t = tag_map_a[r["key"]]
        da, db, dc = r["designs"]["A"], r["designs"]["B"], r["designs"]["C"]
        lines.extend([
            f"\\newcommand{{\\NumRElevenIso{t}APFiftyMs}}{{{da['query_p50_ms']:.3f}}}",
            f"\\newcommand{{\\NumRElevenIso{t}BPFiftyMs}}{{{db['query_p50_ms']:.3f}}}",
            f"\\newcommand{{\\NumRElevenIso{t}CPFiftyMs}}{{{dc['query_p50_ms']:.3f}}}",
            f"\\newcommand{{\\NumRElevenIso{t}AUpdateMs}}{{{da['update_wall_ms']:.0f}}}",
            f"\\newcommand{{\\NumRElevenIso{t}BUpdateMs}}{{{db['update_wall_ms']:.0f}}}",
            f"\\newcommand{{\\NumRElevenIso{t}CUpdateMs}}{{{dc['update_wall_ms']:.0f}}}",
            f"\\newcommand{{\\NumRElevenIso{t}SpdCvsA}}{{{da['speedup_c_over_self']:.2f}$\\times$}}",
            f"\\newcommand{{\\NumRElevenIso{t}SpdCvsB}}{{{db['speedup_c_over_self']:.2f}$\\times$}}",
        ])

    lines.extend(["", "% --- Study B: Physical Space & Isolated-Process RSS ---"])
    tag_map_b = {
        "full_replace": "Replace",
        "suffix_replace": "Suffix",
        "mid_retro": "MidRetro",
        "high_retro": "HighRetro",
        "pos_corr": "PosCorr",
        "neg_corr": "NegCorr",
    }
    for r in sb["regimes"]:
        t = tag_map_b[r["key"]]
        da, db, dc = r["designs"]["A"], r["designs"]["B"], r["designs"]["C"]
        lines.extend([
            f"\\newcommand{{\\NumRElevenSpace{t}LogPostRedPct}}{{{r['logical_posting_reduction_pct']:.1f}\\%}}",
            f"\\newcommand{{\\NumRElevenSpace{t}PostMbB}}{{{db['posting_mb']:.1f}}}",
            f"\\newcommand{{\\NumRElevenSpace{t}PostMbC}}{{{dc['posting_mb']:.1f}}}",
            f"\\newcommand{{\\NumRElevenSpace{t}PostMbRedCvsBPct}}{{{r['posting_mb_reduction_c_vs_b_pct']:.1f}\\%}}",
            f"\\newcommand{{\\NumRElevenSpace{t}RssAMib}}{{{da['steady_rss_mib']:.1f}}}",
            f"\\newcommand{{\\NumRElevenSpace{t}RssBMib}}{{{db['steady_rss_mib']:.1f}}}",
            f"\\newcommand{{\\NumRElevenSpace{t}RssCMib}}{{{dc['steady_rss_mib']:.1f}}}",
            f"\\newcommand{{\\NumRElevenSpace{t}RssRedCvsAPct}}{{{r['steady_rss_reduction_c_vs_a_pct']:.1f}\\%}}",
            f"\\newcommand{{\\NumRElevenSpace{t}RssRedCvsBPct}}{{{r['steady_rss_reduction_c_vs_b_pct']:.1f}\\%}}",
            f"\\newcommand{{\\NumRElevenSpace{t}DiskAMb}}{{{da['disk_mb']:.2f}}}",
            f"\\newcommand{{\\NumRElevenSpace{t}DiskCMb}}{{{dc['disk_mb']:.2f}}}",
            f"\\newcommand{{\\NumRElevenSpace{t}ColdRedCvsAPct}}{{{r['cold_pages_disk_reduction_c_vs_a_pct']:.1f}\\%}}",
        ])

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="R11 Physical Isolation & Space/RSS Decomposition Study")
    parser.add_argument(
        "--regen-only",
        action="store_true",
        help="Regenerate paper/generated_r11_tables.tex and paper/generated_r11_numbers.tex from existing JSON",
    )
    parser.add_argument(
        "--rss-worker",
        nargs=2,
        metavar=("DESIGN", "REGIME"),
        help="Internal worker mode: measure isolated-process RSS/space for a single (DESIGN, REGIME)",
    )
    args = parser.parse_args()

    if args.rss_worker:
        rec = _run_rss_worker(args.rss_worker[0], args.rss_worker[1])
        print(json.dumps(rec))
        return

    json_path = ROOT / "bench" / "r11_physical_results.json"
    tables_path = ROOT / "paper" / "generated_r11_tables.tex"
    numbers_path = ROOT / "paper" / "generated_r11_numbers.tex"

    if args.regen_only:
        results = json.loads(json_path.read_text(encoding="utf-8"))
        generate_r11_tables(results, tables_path)
        generate_r11_numbers(results, numbers_path)
        print(f"Regenerated {tables_path} and {numbers_path} from {json_path}", flush=True)
        return

    t_start = time.perf_counter()
    meta = collect_env_metadata()
    print(f"Starting R11 Physical Study (snapshot_engine SHA256={meta['snapshot_engine_sha256']})", flush=True)

    words, cdf = build_zipf_vocab(10000, alpha=1.1)
    study_a = run_study_a_isolation(words, cdf)
    del words, cdf
    gc.collect()

    study_b = run_study_b_space_and_rss()

    total_s = time.perf_counter() - t_start
    meta["total_runtime_s"] = round(total_s, 2)

    results = {
        "metadata": meta,
        "study_a_isolation": study_a,
        "study_b_space_and_rss": study_b,
    }
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    generate_r11_tables(results, tables_path)
    generate_r11_numbers(results, numbers_path)
    print(f"R11 Physical Study complete in {total_s:.1f}s -> {json_path}", flush=True)


if __name__ == "__main__":
    main()
