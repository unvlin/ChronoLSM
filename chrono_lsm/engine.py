"""ChronoLSM: Bi-Temporal MVCC + Segmented Incremental LSM-BM25 Engine.

Hardened against Codex PVLDB Round-3 counterexamples (probes.py):
1. Consistent bi-temporal visibility: default queries respect valid_from / valid_to
   relative to current time whenever bounded/future validity records exist.
2. Proper separation of logical tombstones (_tombstones: doc_id -> del_tx) and
   physical erasures (_purged_ids: Set[int]): pre-deletion time-travel works across
   lexical, dense, compaction, and restart; logical deletes can be upgraded to purge.
3. Checkpoint & recovery fidelity: persists live record closure metadata (tx_to,
   valid_to, superseded_by_id, conflicts_with) AND dense embeddings to disk so no
   superseded version can resurrect after checkpoint/reopen.
4. WAL-replayed physical erasure: forget(physical_purge=True) logs physical_purge
   in WAL; recovery replays physical cold-page purge + embedding drop before clearing.
5. Epoch-guarded off-lock compaction + exact BM25 stat reconciliation: prevents stale
   df > N, negative IDF, and double counting under interleaved delete / compact().
6. Compact overflow-safe postings: array('Q') doc_ids + array('I') term freqs.
7. Single-snapshot recall_hybrid(): holds one _ReadGuard across lexical + dense scans.
"""
from __future__ import annotations

import heapq
import json
import math
import os
import re
import threading
import time
import zlib
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple, Union

BM25_K1 = 1.5
BM25_B = 0.75
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]+")


def tokenize(text: str) -> List[str]:
    """Bilingual tokenizer matching memhub.retrieval.bm25.tokenize."""
    if not text:
        return []
    return [tok.lower() if tok.isascii() else tok for tok in _TOKEN_RE.findall(text)]


class _RWLock:
    """Lightweight reader-writer lock (concurrent readers, exclusive writer)."""

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._readers = 0
        self._writer = False

    def acquire_read(self) -> None:
        with self._cond:
            while self._writer:
                self._cond.wait()
            self._readers += 1

    def release_read(self) -> None:
        with self._cond:
            self._readers -= 1
            if self._readers == 0:
                self._cond.notify_all()

    def acquire_write(self) -> None:
        with self._cond:
            while self._writer or self._readers > 0:
                self._cond.wait()
            self._writer = True

    def release_write(self) -> None:
        with self._cond:
            self._writer = False
            self._cond.notify_all()


class _ReadGuard:
    __slots__ = ("_rw",)

    def __init__(self, rw: _RWLock) -> None:
        self._rw = rw

    def __enter__(self) -> None:
        self._rw.acquire_read()

    def __exit__(self, *_: object) -> None:
        self._rw.release_read()


class _WriteGuard:
    __slots__ = ("_rw",)

    def __init__(self, rw: _RWLock) -> None:
        self._rw = rw

    def __enter__(self) -> None:
        self._rw.acquire_write()

    def __exit__(self, *_: object) -> None:
        self._rw.release_write()


@dataclass
class MemoryVersion:
    """Immutable raw L0 evidence with bi-temporal MVCC validity intervals."""

    doc_id: int
    tenant: str
    entity_key: str
    raw_content: str
    tags: Tuple[str, ...]
    valid_from: float
    valid_to: Optional[float]
    tx_from: float
    tx_to: Optional[float] = None
    supersedes_id: Optional[int] = None
    superseded_by_id: Optional[int] = None
    superseded_valid_from: Optional[float] = None
    conflicts_with: Tuple[int, ...] = ()

    def is_visible(
        self,
        as_of_valid: Optional[float] = None,
        as_of_tx: Optional[float] = None,
        include_superseded: bool = False,
    ) -> bool:
        # 2D bi-temporal rectangle splitting:
        # When superseded at (tx_to, superseded_valid_from):
        #   - For t_q < tx_to: original interval [valid_from, valid_to)
        #   - For t_q >= tx_to (explicit time-travel): retained prefix [valid_from, min(valid_to, superseded_valid_from))
        eff_valid_to = self.valid_to
        if as_of_tx is not None:
            if self.tx_from > as_of_tx:
                return False
            if self.tx_to is not None and self.tx_to <= as_of_tx:
                if self.superseded_valid_from is not None and as_of_valid is not None:
                    eff_valid_to = (
                        self.superseded_valid_from
                        if eff_valid_to is None
                        else min(eff_valid_to, self.superseded_valid_from)
                    )
                else:
                    return False
        elif not include_superseded and self.tx_to is not None:
            return False

        if as_of_valid is not None:
            if self.valid_from > as_of_valid:
                return False
            if eff_valid_to is not None and eff_valid_to <= as_of_valid:
                return False
        elif not include_superseded and self.valid_to is not None:
            return False

        return True

    def to_canonical_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "tenant": self.tenant,
            "entity_key": self.entity_key,
            "raw_content": self.raw_content,
            "tags": list(self.tags),
            "valid_from": self.valid_from,
            "valid_to": self.valid_to,
            "tx_from": self.tx_from,
            "tx_to": self.tx_to,
            "supersedes_id": self.supersedes_id,
            "superseded_by_id": self.superseded_by_id,
            "superseded_valid_from": self.superseded_valid_from,
            "conflicts_with": list(self.conflicts_with),
        }

    @classmethod
    def from_canonical_dict(cls, d: dict) -> "MemoryVersion":
        svf = d.get("superseded_valid_from")
        return cls(
            doc_id=int(d["doc_id"]),
            tenant=str(d["tenant"]),
            entity_key=str(d["entity_key"]),
            raw_content=str(d["raw_content"]),
            tags=tuple(d.get("tags", ())),
            valid_from=float(d["valid_from"]),
            valid_to=None if d.get("valid_to") is None else float(d["valid_to"]),
            tx_from=float(d["tx_from"]),
            tx_to=None if d.get("tx_to") is None else float(d["tx_to"]),
            supersedes_id=d.get("supersedes_id"),
            superseded_by_id=d.get("superseded_by_id"),
            superseded_valid_from=None if svf is None else float(svf),
            conflicts_with=tuple(d.get("conflicts_with", ())),
        )


class _InvertedSegment:
    """Single LSM segment (hot mutable MemTable or sealed compact segment)."""

    __slots__ = (
        "level",
        "doc_lens",
        "postings",
        "doc_ids",
        "total_dl",
        "df_map",
        "sealed",
    )

    def __init__(self, level: int = 0) -> None:
        self.level = level
        self.doc_lens: Dict[int, int] = {}
        self.postings: Dict[str, object] = defaultdict(list)
        self.doc_ids: Set[int] = set()
        self.total_dl: int = 0
        self.df_map: Dict[str, int] = defaultdict(int)
        self.sealed: bool = False

    def seal(self, k1: float = BM25_K1, b: float = BM25_B, avgdl: Optional[float] = None) -> None:
        if self.sealed:
            return
        seg_avgdl = avgdl or ((self.total_dl / len(self.doc_ids)) if self.doc_ids else 1.0)
        k1p1 = k1 + 1.0
        k1_1mb = k1 * (1.0 - b)
        k1_b_inv = k1 * b / seg_avgdl
        doc_lens = self.doc_lens
        for term, plist in self.postings.items():
            assert isinstance(plist, list)
            if len(plist) > 1:
                plist.sort(
                    key=lambda p: (p[1] * k1p1) / (p[1] + k1_1mb + k1_b_inv * (doc_lens[p[0]] or 1)),
                    reverse=True,
                )
            # Overflow-safe compact arrays: 64-bit doc_id + 32-bit tf (12 bytes/entry).
            d_arr = array("Q", (p[0] for p in plist))
            t_arr = array("I", (p[1] for p in plist))
            self.postings[term] = (d_arr, t_arr)
        self.sealed = True

    def __len__(self) -> int:
        return len(self.doc_ids)


class _ColdPageStore:
    """Tenant-bucketed compressed cold pages with atomic page replacement."""

    def __init__(self, page_size: int = 64, pages_dir: Optional[Path] = None) -> None:
        self.page_size = page_size
        self.pages_dir = pages_dir
        if self.pages_dir is not None:
            self.pages_dir.mkdir(parents=True, exist_ok=True)
        self._page_seq = 0
        self._pages: Dict[int, bytes] = {}
        self._page_raw_bytes: Dict[int, int] = {}
        self._doc_to_page: Dict[int, int] = {}
        self._staging: Dict[str, Dict[int, dict]] = defaultdict(dict)

    def _write_page_disk(self, pid: int, data: bytes, gen: Optional[int] = None) -> None:
        if self.pages_dir is None:
            return
        prefix = f"gen_{gen}_" if gen is not None else ""
        tmp = self.pages_dir / f"{prefix}page_{pid}.zlib.tmp"
        dst = self.pages_dir / f"{prefix}page_{pid}.zlib"
        tmp.write_bytes(data)
        os.replace(tmp, dst)

    def _delete_page_disk(self, pid: int) -> None:
        if self.pages_dir is None:
            return
        dst = self.pages_dir / f"page_{pid}.zlib"
        if dst.exists():
            dst.unlink()

    def cleanup_old_generations(self, keep_gen: int) -> None:
        """Delete page files from older generations AFTER manifest publish."""
        if self.pages_dir is None:
            return
        keep_prefix = f"gen_{keep_gen}_page_"
        for p in list(self.pages_dir.glob("*.zlib")):
            if not p.name.startswith(keep_prefix):
                p.unlink()
        for p in list(self.pages_dir.glob("*.zlib.tmp")):
            p.unlink()

    def put(self, rec: MemoryVersion) -> None:
        bucket = self._staging[rec.tenant]
        bucket[rec.doc_id] = rec.to_canonical_dict()
        if len(bucket) >= self.page_size:
            self.flush_tenant(rec.tenant)

    def stage_generation(self, records: Iterable[MemoryVersion], generation: int) -> Tuple[int, Dict[int, bytes], Dict[int, int], Dict[int, int]]:
        """Write a complete NEW generation without touching or deleting the old generation."""
        new_pages: Dict[int, bytes] = {}
        new_raw: Dict[int, int] = {}
        new_doc_to_page: Dict[int, int] = {}
        buckets: Dict[str, Dict[int, dict]] = defaultdict(dict)
        pid = 0
        for rec in sorted(records, key=lambda r: r.doc_id):
            b = buckets[rec.tenant]
            b[rec.doc_id] = rec.to_canonical_dict()
            if len(b) >= self.page_size:
                pid += 1
                raw = json.dumps({str(k): v for k, v in b.items()}, ensure_ascii=False).encode("utf-8")
                comp = zlib.compress(raw, level=6)
                new_pages[pid] = comp
                new_raw[pid] = len(raw)
                self._write_page_disk(pid, comp, generation)
                for did in b:
                    new_doc_to_page[did] = pid
                buckets[rec.tenant] = {}
        for tenant, b in list(buckets.items()):
            if not b:
                continue
            pid += 1
            raw = json.dumps({str(k): v for k, v in b.items()}, ensure_ascii=False).encode("utf-8")
            comp = zlib.compress(raw, level=6)
            new_pages[pid] = comp
            new_raw[pid] = len(raw)
            self._write_page_disk(pid, comp, generation)
            for did in b:
                new_doc_to_page[did] = pid
        return pid, new_pages, new_raw, new_doc_to_page

    def commit_generation(self, pid: int, new_pages: Dict[int, bytes], new_raw: Dict[int, int], new_doc_to_page: Dict[int, int]) -> None:
        self._page_seq = pid
        self._pages = new_pages
        self._page_raw_bytes = new_raw
        self._doc_to_page = new_doc_to_page
        self._staging.clear()

    def rebuild_from_records(self, records: Iterable[MemoryVersion]) -> None:
        pid, np, nr, nd = self.stage_generation(records, generation=0)
        self.commit_generation(pid, np, nr, nd)
        self.cleanup_old_generations(keep_gen=0)

    def flush_tenant(self, tenant: str) -> None:
        bucket = self._staging.pop(tenant, None)
        if not bucket:
            return
        self._page_seq += 1
        pid = self._page_seq
        raw = json.dumps({str(k): v for k, v in bucket.items()}, ensure_ascii=False).encode("utf-8")
        comp = zlib.compress(raw, level=6)
        self._pages[pid] = comp
        self._page_raw_bytes[pid] = len(raw)
        self._write_page_disk(pid, comp)
        for doc_id in bucket:
            self._doc_to_page[doc_id] = pid

    def flush_all(self) -> None:
        for tenant in list(self._staging.keys()):
            self.flush_tenant(tenant)

    def purge_docs(self, doc_ids: Iterable[int]) -> int:
        affected_pages: Dict[int, Set[int]] = defaultdict(set)
        purged = 0
        id_set = {int(x) for x in doc_ids}

        for bucket in self._staging.values():
            for did in list(id_set):
                if did in bucket:
                    del bucket[did]
                    purged += 1

        for did in id_set:
            pid = self._doc_to_page.pop(did, None)
            if pid is not None and pid in self._pages:
                affected_pages[pid].add(did)

        for pid, drop_ids in affected_pages.items():
            payload = json.loads(zlib.decompress(self._pages[pid]).decode("utf-8"))
            for did in drop_ids:
                if payload.pop(str(did), None) is not None:
                    purged += 1
            if not payload:
                del self._pages[pid]
                del self._page_raw_bytes[pid]
                self._delete_page_disk(pid)
            else:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                comp = zlib.compress(raw, level=6)
                self._pages[pid] = comp
                self._page_raw_bytes[pid] = len(raw)
                self._write_page_disk(pid, comp)

        return purged

    def load_from_disk(self, generation: Optional[int] = None) -> List[MemoryVersion]:
        records: List[MemoryVersion] = []
        if self.pages_dir is None or not self.pages_dir.exists():
            return records
        self._pages.clear()
        self._page_raw_bytes.clear()
        self._doc_to_page.clear()
        self._staging.clear()
        max_pid = 0
        if generation is not None and generation > 0:
            files = sorted(self.pages_dir.glob(f"gen_{generation}_page_*.zlib"))
        else:
            files = sorted(self.pages_dir.glob("gen_0_page_*.zlib")) or sorted(self.pages_dir.glob("page_*.zlib"))
        for p in files:
            try:
                pid = int(p.stem.rsplit("_", 1)[1])
            except (IndexError, ValueError):
                continue
            comp = p.read_bytes()
            raw = zlib.decompress(comp)
            payload = json.loads(raw.decode("utf-8"))
            self._pages[pid] = comp
            self._page_raw_bytes[pid] = len(raw)
            max_pid = max(max_pid, pid)
            for k, v in payload.items():
                doc_id = int(k)
                self._doc_to_page[doc_id] = pid
                records.append(MemoryVersion.from_canonical_dict(v))
        self._page_seq = max_pid
        return records

    def byte_stats(self) -> Tuple[int, int]:
        raw_total = sum(self._page_raw_bytes.values())
        comp_total = sum(len(b) for b in self._pages.values())
        for bucket in self._staging.values():
            if bucket:
                raw = json.dumps({str(k): v for k, v in bucket.items()}, ensure_ascii=False).encode("utf-8")
                raw_total += len(raw)
                comp_total += len(raw)
        return raw_total, comp_total

    def raw_bytes_contain(self, needle: bytes) -> bool:
        for b in self._pages.values():
            if needle in zlib.decompress(b):
                return True
        for bucket in self._staging.values():
            if needle in json.dumps(bucket, ensure_ascii=False).encode("utf-8"):
                return True
        return False


class ChronoLSMStore:
    """Bi-temporal MVCC + segmented incremental LSM-BM25 memory engine."""

    def __init__(
        self,
        memtable_limit: int = 512,
        l0_compact_threshold: int = 8,
        cold_page_size: int = 64,
        k1: float = BM25_K1,
        b: float = BM25_B,
        data_dir: Optional[Union[str, Path]] = None,
        sync_wal: bool = False,
        background_compaction: bool = False,
    ) -> None:
        self.memtable_limit = memtable_limit
        self.l0_compact_threshold = l0_compact_threshold
        self.k1 = k1
        self.b = b
        self.sync_wal = sync_wal
        self.background_compaction = background_compaction
        self.data_dir: Optional[Path] = Path(data_dir) if data_dir is not None else None
        self._wal_path: Optional[Path] = None
        self._emb_path: Optional[Path] = None
        self._wal_file = None
        self._rw = _RWLock()
        self._compact_event = threading.Event()
        self._compact_stop = threading.Event()
        self._compact_busy = threading.Event()
        self._compact_thread: Optional[threading.Thread] = None

        pages_dir: Optional[Path] = None
        if self.data_dir is not None:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            pages_dir = self.data_dir / "pages"
            self._wal_path = self.data_dir / "wal.jsonl"
            self._emb_path = self.data_dir / "embeddings.json"

        self._next_doc_id = 1
        self._generation = 0
        self._next_stage_gen = 1
        self._index_epoch = 0
        self._has_bounded_valid = False
        self._records: Dict[int, MemoryVersion] = {}
        self._embeddings: Dict[int, List[float]] = {}
        self._entity_chains: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        self._active_heads: Dict[str, Set[int]] = defaultdict(set)
        # Logical deletion timestamps (doc_id -> del_tx); kept for pre-delete time-travel.
        self._tombstones: Dict[int, float] = {}
        # Physically purged doc IDs (hard-removed from records, cold pages, embeddings).
        self._purged_ids: Set[int] = set()

        self._global_df: Dict[str, int] = defaultdict(int)
        self._total_dl: int = 0
        self._total_docs: int = 0

        self._memtable = _InvertedSegment(level=0)
        self._segments: List[_InvertedSegment] = []
        self._cold_store = _ColdPageStore(page_size=cold_page_size, pages_dir=pages_dir)
        self._compactions = 0

        if self.data_dir is not None:
            self._recover()
            if self._wal_file is None:
                self._wal_file = open(self._wal_path, "a", encoding="utf-8")

        if self.background_compaction:
            self._compact_thread = threading.Thread(
                target=self._compaction_worker, name="chronolsm-compactor", daemon=True
            )
            self._compact_thread.start()

    def _compaction_worker(self) -> None:
        while not self._compact_stop.is_set():
            if not self._compact_event.wait(timeout=0.05):
                continue
            self._compact_event.clear()
            if self._compact_stop.is_set():
                break
            self._compact_busy.set()
            try:
                self._compact_offlock()
            finally:
                self._compact_busy.clear()

    def _recompute_stats_unlocked(self) -> None:
        """Exact global BM25 statistics matching live (non-purged) indexed records."""
        all_df: Dict[str, int] = defaultdict(int)
        all_dl = 0
        all_docs = 0
        purged = self._purged_ids
        for seg in [self._memtable] + self._segments:
            for did, dl in seg.doc_lens.items():
                if did in purged:
                    continue
                all_dl += dl
                all_docs += 1
            for term, plist in seg.postings.items():
                if seg.sealed:
                    d_arr = plist[0]  # type: ignore[index]
                    cnt = sum(1 for d in d_arr if d not in purged)
                else:
                    cnt = sum(1 for d, _ in plist if d not in purged)  # type: ignore[misc]
                if cnt > 0:
                    all_df[term] += cnt
        self._global_df = all_df
        self._total_dl = all_dl
        self._total_docs = all_docs

    def _compact_offlock(self) -> None:
        """Build L1 segment outside write lock; epoch check prevents double-counting/stale df."""
        with _ReadGuard(self._rw):
            snap_epoch = self._index_epoch
            snap_segments = list(self._segments)
            if not snap_segments:
                return
            snap_ids: Set[int] = set()
            for s in snap_segments:
                snap_ids.update(s.doc_ids)
            purged_snap = set(self._purged_ids)
            live_records = [
                rec
                for did in snap_ids
                if did not in purged_snap
                and (rec := self._records.get(did)) is not None
            ]

        merged = _InvertedSegment(level=1)
        total_dl = 0
        for rec in live_records:
            text = self._index_text(rec.raw_content, rec.tags)
            counts = Counter(tokenize(text))
            dl = sum(counts.values())
            merged.doc_ids.add(rec.doc_id)
            merged.doc_lens[rec.doc_id] = dl
            total_dl += dl
            for term, tf in counts.items():
                merged.postings[term].append((rec.doc_id, tf))  # type: ignore[union-attr]
                merged.df_map[term] += 1
        merged.total_dl = total_dl
        avgdl = (total_dl / len(live_records)) if live_records else 1.0
        merged.seal(k1=self.k1, b=self.b, avgdl=avgdl)

        with _WriteGuard(self._rw):
            if self._index_epoch != snap_epoch:
                # A concurrent compact() or physical forget() superseded this snapshot.
                return
            snap_set = {id(s) for s in snap_segments}
            remaining = [s for s in self._segments if id(s) not in snap_set]
            self._segments = ([merged] if len(merged) else []) + remaining
            self._index_epoch += 1
            self._recompute_stats_unlocked()
            self._compactions += 1

    def wait_compaction(self) -> None:
        while self._compact_event.is_set() or self._compact_busy.is_set():
            time.sleep(0.005)

    def close(self) -> None:
        self._compact_stop.set()
        self._compact_event.set()
        if self._compact_thread is not None:
            self._compact_thread.join(timeout=2.0)
            self._compact_thread = None
        with _WriteGuard(self._rw):
            if self._wal_file is not None:
                self._wal_file.flush()
                self._wal_file.close()
                self._wal_file = None

    def __enter__(self) -> "ChronoLSMStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _wal_append(self, entry: dict) -> None:
        if self._wal_file is None:
            return
        self._wal_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self._wal_file.flush()
        if self.sync_wal:
            os.fsync(self._wal_file.fileno())

    def _index_text(self, content: str, tags: Tuple[str, ...]) -> str:
        return f"{content} {' '.join(tags)}".strip() if tags else content

    def _insert_record_into_index(self, rec: MemoryVersion) -> None:
        text = self._index_text(rec.raw_content, rec.tags)
        counts = Counter(tokenize(text))
        dl = sum(counts.values())
        self._memtable.doc_ids.add(rec.doc_id)
        self._memtable.doc_lens[rec.doc_id] = dl
        self._memtable.total_dl += dl
        self._total_dl += dl
        self._total_docs += 1
        for term, tf in counts.items():
            self._memtable.postings[term].append((rec.doc_id, tf))  # type: ignore[union-attr]
            self._memtable.df_map[term] += 1
            self._global_df[term] += 1

    def _persist_embeddings_unlocked(self) -> None:
        if self._emb_path is None:
            return
        tmp = self._emb_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({str(k): v for k, v in self._embeddings.items()}), encoding="utf-8")
        os.replace(tmp, self._emb_path)

    def _persist_manifest_unlocked(self, generation: Optional[int] = None) -> None:
        if self.data_dir is None:
            return
        gen = self._generation if generation is None else generation
        manifest = {
            "generation": gen,
            "next_doc_id": self._next_doc_id,
            "tombstones": {str(k): v for k, v in sorted(self._tombstones.items())},
            "purged_ids": sorted(self._purged_ids),
            "live_docs": len(self._records),
            "compactions": self._compactions,
        }
        tmp = self.data_dir / "manifest.json.tmp"
        dst = self.data_dir / "manifest.json"
        tmp.write_text(json.dumps(manifest), encoding="utf-8")
        os.replace(tmp, dst)

    def _truncate_wal_unlocked(self) -> None:
        if self._wal_file is not None:
            self._wal_file.flush()
            self._wal_file.close()
            self._wal_file = None
        if self._wal_path is not None:
            self._wal_path.write_text("", encoding="utf-8")
            self._wal_file = open(self._wal_path, "a", encoding="utf-8")

    def _recover(self) -> None:
        """Crash recovery: restore active generation + embeddings + manifest + clean WAL replay."""
        assert self.data_dir is not None
        manifest_path = self.data_dir / "manifest.json"
        if manifest_path.exists():
            meta = json.loads(manifest_path.read_text(encoding="utf-8"))
            self._generation = int(meta.get("generation", 0))
            self._next_stage_gen = max(self._next_stage_gen, self._generation + 1)
            raw_tb = meta.get("tombstones", {})
            if isinstance(raw_tb, dict):
                self._tombstones = {int(k): float(v) for k, v in raw_tb.items()}
            else:
                self._tombstones = {int(k): 0.0 for k in raw_tb}
            self._purged_ids = {int(x) for x in meta.get("purged_ids", ())}
            self._next_doc_id = max(1, int(meta.get("next_doc_id", 1)))

        if self._emb_path is not None and self._emb_path.exists():
            raw_emb = json.loads(self._emb_path.read_text(encoding="utf-8"))
            for k, v in raw_emb.items():
                did = int(k)
                if did not in self._purged_ids:
                    self._embeddings[did] = [float(x) for x in v]

        disk_records = self._cold_store.load_from_disk(generation=self._generation)
        for rec in sorted(disk_records, key=lambda r: r.doc_id):
            if rec.doc_id in self._purged_ids:
                continue
            self._records[rec.doc_id] = rec
            self._entity_chains[(rec.tenant, rec.entity_key)].append(rec.doc_id)
            if rec.valid_to is not None or rec.valid_from > time.time():
                self._has_bounded_valid = True
            if rec.doc_id >= self._next_doc_id:
                self._next_doc_id = rec.doc_id + 1

        pending_purge: Set[int] = set()
        saw_wal_purged_entry = False
        had_torn_tail = False
        valid_wal_lines: List[str] = []
        if self._wal_path is not None and self._wal_path.exists():
            raw_bytes = self._wal_path.read_bytes()
            if raw_bytes and not raw_bytes.endswith(b"\n"):
                had_torn_tail = True
            for b_line in raw_bytes.split(b"\n"):
                s_bytes = b_line.strip()
                if not s_bytes:
                    continue
                try:
                    s_line = s_bytes.decode("utf-8")
                    entry = json.loads(s_line)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    had_torn_tail = True
                    continue
                valid_wal_lines.append(s_line)
                op = entry.get("op")
                if op == "put":
                    rec = MemoryVersion.from_canonical_dict(entry["rec"])
                    if rec.doc_id in self._purged_ids:
                        saw_wal_purged_entry = True
                        continue
                    emb = entry.get("emb")
                    if emb is not None:
                        self._embeddings[rec.doc_id] = [float(x) for x in emb]
                    prev_id = rec.supersedes_id
                    if prev_id is not None and prev_id in self._records:
                        prev = self._records[prev_id]
                        if prev.tx_to is None:
                            prev.tx_to = max(rec.tx_from, prev.tx_from)
                        if prev.superseded_valid_from is None and rec.valid_from > prev.valid_from:
                            prev.superseded_valid_from = rec.valid_from
                        prev.superseded_by_id = rec.doc_id
                    if rec.doc_id not in self._records:
                        self._records[rec.doc_id] = rec
                        self._entity_chains[(rec.tenant, rec.entity_key)].append(rec.doc_id)
                        self._cold_store.put(rec)
                    now_ts = time.time()
                    if rec.valid_to is not None or rec.valid_from > now_ts or rec.tx_from > now_ts:
                        self._has_bounded_valid = True
                    if rec.doc_id >= self._next_doc_id:
                        self._next_doc_id = rec.doc_id + 1
                elif op == "forget":
                    tenant = entry["tenant"]
                    del_tx = float(entry.get("tx_time", 0.0))
                    is_purge = bool(entry.get("physical_purge", True))
                    dids = [int(x) for x in entry.get("doc_ids", ())]
                    for did in dids:
                        self._tombstones[did] = del_tx
                        if is_purge:
                            self._purged_ids.add(did)
                            self._records.pop(did, None)
                            self._embeddings.pop(did, None)
                            pending_purge.add(did)
                            saw_wal_purged_entry = True
                    ek = entry.get("entity_key")
                    if ek is not None and is_purge:
                        self._entity_chains.pop((tenant, ek), None)

        # Clean up any leftover temp/old generation files after verifying current generation.
        if pending_purge or saw_wal_purged_entry:
            self._commit_generation_unlocked()
        elif had_torn_tail and self._wal_path is not None:
            tmp = self._wal_path.with_suffix(".jsonl.tmp")
            payload = ("\n".join(valid_wal_lines) + "\n") if valid_wal_lines else ""
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, self._wal_path)
        else:
            self._cold_store.cleanup_old_generations(self._generation)

        self._active_heads.clear()
        for rec in self._records.values():
            if rec.doc_id not in self._tombstones and rec.doc_id not in self._purged_ids:
                if rec.tx_to is None and rec.valid_to is None:
                    self._active_heads[rec.tenant].add(rec.doc_id)

        if self._records:
            self._compact_unlocked()

    def _commit_generation_unlocked(self) -> None:
        """Generational atomic checkpoint:
        1. Write complete gen_(G+1) pages without touching gen_G.
        2. Write embeddings.json atomically.
        3. Atomically publish manifest.json with generation=G+1.
        4. Only THEN truncate WAL and delete old generation files.
        """
        if self.data_dir is None:
            self._cold_store.flush_all()
            return
        # Unique monotonic staging generation prevents reusing files from failed attempts.
        next_gen = max(self._generation + 1, self._next_stage_gen)
        self._next_stage_gen = next_gen + 1
        pid, np, nr, nd = self._cold_store.stage_generation(self._records.values(), generation=next_gen)
        self._persist_embeddings_unlocked()
        self._persist_manifest_unlocked(generation=next_gen)
        self._generation = next_gen
        self._cold_store.commit_generation(pid, np, nr, nd)
        self._truncate_wal_unlocked()
        self._cold_store.cleanup_old_generations(keep_gen=next_gen)

    def checkpoint(self) -> None:
        """Crash-safe generational checkpoint preserving old generation until manifest publish."""
        with _WriteGuard(self._rw):
            self._commit_generation_unlocked()

    @staticmethod
    def _normalize_vec(vec: Iterable[float]) -> List[float]:
        vals = [float(x) for x in vec]
        norm = math.sqrt(sum(x * x for x in vals))
        if norm == 0.0:
            return vals
        inv = 1.0 / norm
        return [x * inv for x in vals]

    def write(
        self,
        tenant: str,
        entity_key: str,
        raw_content: str,
        tags: Iterable[str] = (),
        valid_from: Optional[float] = None,
        valid_to: Optional[float] = None,
        supersedes_id: Optional[int] = None,
        tx_time: Optional[float] = None,
        auto_supersede_active: bool = True,
        embedding: Optional[Iterable[float]] = None,
    ) -> MemoryVersion:
        with _WriteGuard(self._rw):
            now_wall = time.time()
            now = now_wall if tx_time is None else float(tx_time)
            vf = now if valid_from is None else float(valid_from)
            vt = None if valid_to is None else float(valid_to)
            if vt is not None or vf > now_wall or now > now_wall:
                self._has_bounded_valid = True
            tags_t = tuple(tags)

            chain_key = (tenant, entity_key)
            chain = self._entity_chains[chain_key]
            conflicts: List[int] = []
            active_set = self._active_heads[tenant]

            if supersedes_id is not None:
                prev = self._records.get(supersedes_id)
                if (
                    prev is None
                    or supersedes_id in self._purged_ids
                    or prev.tenant != tenant
                    or prev.entity_key != entity_key
                ):
                    raise ValueError(
                        f"Invalid supersedes_id={supersedes_id} for tenant={tenant!r}, entity_key={entity_key!r}"
                    )
                doc_id = self._next_doc_id
                self._next_doc_id += 1
                if prev.tx_to is None:
                    prev.tx_to = max(now, prev.tx_from)
                if prev.superseded_valid_from is None and vf > prev.valid_from:
                    prev.superseded_valid_from = vf
                prev.superseded_by_id = doc_id
                active_set.discard(supersedes_id)
            else:
                doc_id = self._next_doc_id
                self._next_doc_id += 1
                if auto_supersede_active and chain:
                    for prev_id in reversed(chain):
                        prev = self._records.get(prev_id)
                        if prev is None or prev_id in self._tombstones or prev_id in self._purged_ids:
                            continue
                        if prev.tx_to is None:
                            prev.tx_to = max(now, prev.tx_from)
                            if prev.superseded_valid_from is None and vf > prev.valid_from:
                                prev.superseded_valid_from = vf
                            prev.superseded_by_id = doc_id
                            active_set.discard(prev_id)
                            supersedes_id = prev_id
                            break
                        if prev.valid_to is None or prev.valid_to > vf:
                            conflicts.append(prev_id)

            rec = MemoryVersion(
                doc_id=doc_id,
                tenant=tenant,
                entity_key=entity_key,
                raw_content=raw_content,
                tags=tags_t,
                valid_from=vf,
                valid_to=vt,
                tx_from=now,
                supersedes_id=supersedes_id,
                conflicts_with=tuple(conflicts),
            )
            self._records[doc_id] = rec
            norm_emb: Optional[List[float]] = None
            if embedding is not None:
                norm_emb = self._normalize_vec(embedding)
                self._embeddings[doc_id] = norm_emb
            chain.append(doc_id)
            if rec.tx_to is None and rec.valid_to is None:
                active_set.add(doc_id)
            self._cold_store.put(rec)
            wal_entry: dict = {"op": "put", "rec": rec.to_canonical_dict()}
            if norm_emb is not None:
                wal_entry["emb"] = norm_emb
            self._wal_append(wal_entry)

            self._insert_record_into_index(rec)
            if len(self._memtable) >= self.memtable_limit:
                self._flush_unlocked()
            return rec

    def _flush_unlocked(self) -> None:
        if len(self._memtable) == 0:
            return
        avgdl = (self._total_dl / self._total_docs) if self._total_docs else 1.0
        self._memtable.seal(k1=self.k1, b=self.b, avgdl=avgdl)
        self._segments.append(self._memtable)
        self._memtable = _InvertedSegment(level=0)
        l0_count = sum(1 for s in self._segments if s.level == 0)
        if l0_count >= self.l0_compact_threshold:
            if self.background_compaction:
                self._compact_event.set()
            else:
                self._compact_unlocked()

    def flush(self) -> None:
        with _WriteGuard(self._rw):
            self._flush_unlocked()

    def _compact_unlocked(self) -> None:
        # Keep logically tombstoned records for pre-delete time-travel; drop only purged IDs.
        live_records = [
            rec for did, rec in self._records.items() if did not in self._purged_ids
        ]
        merged = _InvertedSegment(level=1)
        total_dl = 0
        for rec in live_records:
            text = self._index_text(rec.raw_content, rec.tags)
            counts = Counter(tokenize(text))
            dl = sum(counts.values())
            merged.doc_ids.add(rec.doc_id)
            merged.doc_lens[rec.doc_id] = dl
            total_dl += dl
            for term, tf in counts.items():
                merged.postings[term].append((rec.doc_id, tf))  # type: ignore[union-attr]
                merged.df_map[term] += 1

        merged.total_dl = total_dl
        avgdl = (total_dl / len(live_records)) if live_records else 1.0
        merged.seal(k1=self.k1, b=self.b, avgdl=avgdl)
        self._segments = [merged] if len(merged) else []
        self._memtable = _InvertedSegment(level=0)
        self._index_epoch += 1
        self._recompute_stats_unlocked()
        self._compactions += 1

    def compact(self) -> None:
        with _WriteGuard(self._rw):
            self._compact_unlocked()

    def _recall_unlocked(
        self,
        tenant: str,
        query: str,
        top_k: int = 10,
        as_of_valid: Optional[float] = None,
        as_of_tx: Optional[float] = None,
        include_superseded: bool = False,
        prune_ratio: Optional[float] = None,
    ) -> List[Tuple[MemoryVersion, float]]:
        q_terms = {t for t in tokenize(query) if t}
        if not q_terms or self._total_docs == 0:
            return []

        n = self._total_docs
        avgdl = (self._total_dl / n) or 1.0
        k1p1 = self.k1 + 1.0
        k1_1mb = self.k1 * (1.0 - self.b)
        k1_b_inv = (self.k1 * self.b) / avgdl
        global_df = self._global_df
        scores: Dict[int, float] = {}
        scores_get = scores.get
        records = self._records
        tombstones = self._tombstones
        purged = self._purged_ids

        term_idfs: List[Tuple[float, str]] = []
        for term in q_terms:
            df = global_df.get(term, 0)
            if df > 0:
                term_idfs.append((math.log((n - df + 0.5) / (df + 0.5) + 1.0), term))
        if not term_idfs:
            return []
        term_idfs.sort(reverse=True)

        active_segments: List[_InvertedSegment] = [self._memtable] + self._segments
        # Fast path is strictly equivalent to explicit (now, now) only when no record
        # carries finite valid_to or future valid_from.
        fast_head = (
            as_of_valid is None
            and as_of_tx is None
            and not include_superseded
            and not self._has_bounded_valid
        )
        eff_valid = as_of_valid
        eff_tx = as_of_tx
        if not include_superseded and eff_valid is None and eff_tx is None and self._has_bounded_valid:
            now = time.time()
            eff_valid = now
            eff_tx = now

        if fast_head:
            active_heads = self._active_heads.get(tenant)
            if not active_heads:
                return []
            all_active = (len(active_heads) == n) and not tombstones and not purged
            for idf, term in term_idfs:
                idf_k1p1 = idf * k1p1
                for seg in active_segments:
                    posting = seg.postings.get(term)
                    if not posting:
                        continue
                    doc_lens = seg.doc_lens
                    if seg.sealed:
                        d_arr, t_arr = posting  # type: ignore[misc]
                        if prune_ratio is not None and len(d_arr) > top_k:
                            cap = max(top_k, int(len(d_arr) * prune_ratio))
                            iter_pairs = zip(d_arr[:cap], t_arr[:cap])
                        else:
                            iter_pairs = zip(d_arr, t_arr)
                    else:
                        iter_pairs = posting  # type: ignore[assignment]
                    if all_active:
                        for doc_id, tf in iter_pairs:
                            dl = doc_lens[doc_id] or 1
                            scores[doc_id] = scores_get(doc_id, 0.0) + (idf_k1p1 * tf) / (
                                tf + k1_1mb + k1_b_inv * dl
                            )
                    else:
                        for doc_id, tf in iter_pairs:
                            if doc_id not in active_heads:
                                continue
                            dl = doc_lens[doc_id] or 1
                            scores[doc_id] = scores_get(doc_id, 0.0) + (idf_k1p1 * tf) / (
                                tf + k1_1mb + k1_b_inv * dl
                            )
        else:
            for idf, term in term_idfs:
                idf_k1p1 = idf * k1p1
                for seg in active_segments:
                    posting = seg.postings.get(term)
                    if not posting:
                        continue
                    doc_lens = seg.doc_lens
                    iter_pairs = zip(posting[0], posting[1]) if seg.sealed else posting  # type: ignore[index]
                    for doc_id, tf in iter_pairs:
                        if doc_id in purged:
                            continue
                        del_tx = tombstones.get(doc_id)
                        if del_tx is not None and (eff_tx is None or del_tx <= eff_tx):
                            continue
                        rec = records.get(doc_id)
                        if rec is None or rec.tenant != tenant:
                            continue
                        if not rec.is_visible(
                            as_of_valid=eff_valid,
                            as_of_tx=eff_tx,
                            include_superseded=include_superseded,
                        ):
                            continue
                        dl = doc_lens[doc_id] or 1
                        scores[doc_id] = scores_get(doc_id, 0.0) + (idf_k1p1 * tf) / (
                            tf + k1_1mb + k1_b_inv * dl
                        )

        if not scores:
            return []
        if len(scores) <= top_k:
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        else:
            ranked = heapq.nlargest(top_k, scores.items(), key=lambda kv: kv[1])
        return [(records[did], sc) for did, sc in ranked]

    def recall(
        self,
        tenant: str,
        query: str,
        top_k: int = 10,
        as_of_valid: Optional[float] = None,
        as_of_tx: Optional[float] = None,
        include_superseded: bool = False,
        prune_ratio: Optional[float] = None,
    ) -> List[Tuple[MemoryVersion, float]]:
        with _ReadGuard(self._rw):
            return self._recall_unlocked(
                tenant, query, top_k, as_of_valid, as_of_tx, include_superseded, prune_ratio
            )

    def _recall_dense_unlocked(
        self,
        tenant: str,
        query_embedding: Iterable[float],
        top_k: int = 10,
        as_of_valid: Optional[float] = None,
        as_of_tx: Optional[float] = None,
        include_superseded: bool = False,
    ) -> List[Tuple[MemoryVersion, float]]:
        q_vec = self._normalize_vec(query_embedding)
        if not q_vec or not self._embeddings:
            return []
        fast_head = (
            as_of_valid is None
            and as_of_tx is None
            and not include_superseded
            and not self._has_bounded_valid
        )
        eff_valid = as_of_valid
        eff_tx = as_of_tx
        if not include_superseded and eff_valid is None and eff_tx is None and self._has_bounded_valid:
            now = time.time()
            eff_valid = now
            eff_tx = now

        active_heads = self._active_heads.get(tenant) if fast_head else None
        if fast_head and not active_heads:
            return []
        purged = self._purged_ids
        tombstones = self._tombstones
        records = self._records
        scored: List[Tuple[float, int]] = []
        for did, vec in self._embeddings.items():
            if did in purged:
                continue
            if fast_head:
                if did not in active_heads:  # type: ignore[operator]
                    continue
            else:
                del_tx = tombstones.get(did)
                if del_tx is not None and (eff_tx is None or del_tx <= eff_tx):
                    continue
                rec = records.get(did)
                if rec is None or rec.tenant != tenant:
                    continue
                if not rec.is_visible(
                    as_of_valid=eff_valid,
                    as_of_tx=eff_tx,
                    include_superseded=include_superseded,
                ):
                    continue
            if len(vec) != len(q_vec):
                continue
            scored.append((sum(a * b for a, b in zip(q_vec, vec)), did))
        if not scored:
            return []
        top = heapq.nlargest(top_k, scored, key=lambda pair: pair[0])
        return [(records[did], sc) for sc, did in top]

    def recall_dense(
        self,
        tenant: str,
        query_embedding: Iterable[float],
        top_k: int = 10,
        as_of_valid: Optional[float] = None,
        as_of_tx: Optional[float] = None,
        include_superseded: bool = False,
    ) -> List[Tuple[MemoryVersion, float]]:
        with _ReadGuard(self._rw):
            return self._recall_dense_unlocked(
                tenant, query_embedding, top_k, as_of_valid, as_of_tx, include_superseded
            )

    def recall_hybrid(
        self,
        tenant: str,
        query: str,
        query_embedding: Optional[Iterable[float]] = None,
        top_k: int = 10,
        rrf_k: int = 60,
        lexical_weight: float = 1.0,
        dense_weight: float = 1.0,
        as_of_valid: Optional[float] = None,
        as_of_tx: Optional[float] = None,
        include_superseded: bool = False,
        prune_ratio: Optional[float] = None,
    ) -> List[Tuple[MemoryVersion, float]]:
        """Single-snapshot Hybrid LSM-BM25 + Dense Cosine fused via RRF."""
        cand_k = max(top_k * 3, 20)
        with _ReadGuard(self._rw):
            # Freeze one query coordinate for BOTH lexical and dense scans.
            eff_valid = as_of_valid
            eff_tx = as_of_tx
            if not include_superseded and eff_valid is None and eff_tx is None and self._has_bounded_valid:
                now = time.time()
                eff_valid = now
                eff_tx = now
            lex_hits = self._recall_unlocked(
                tenant,
                query,
                top_k=cand_k,
                as_of_valid=eff_valid,
                as_of_tx=eff_tx,
                include_superseded=include_superseded,
                prune_ratio=prune_ratio,
            )
            if query_embedding is None:
                return lex_hits[:top_k]
            dense_hits = self._recall_dense_unlocked(
                tenant,
                query_embedding,
                top_k=cand_k,
                as_of_valid=eff_valid,
                as_of_tx=eff_tx,
                include_superseded=include_superseded,
            )
            rrf_scores: Dict[int, float] = {}
            recs: Dict[int, MemoryVersion] = {}
            for rank, (rec, _) in enumerate(lex_hits, start=1):
                rrf_scores[rec.doc_id] = rrf_scores.get(rec.doc_id, 0.0) + lexical_weight / (rrf_k + rank)
                recs[rec.doc_id] = rec
            for rank, (rec, _) in enumerate(dense_hits, start=1):
                rrf_scores[rec.doc_id] = rrf_scores.get(rec.doc_id, 0.0) + dense_weight / (rrf_k + rank)
                recs[rec.doc_id] = rec
            ranked = heapq.nlargest(top_k, rrf_scores.items(), key=lambda kv: kv[1])
            return [(recs[did], sc) for did, sc in ranked]

    def trace_lineage(self, tenant: str, entity_key: str) -> List[MemoryVersion]:
        with _ReadGuard(self._rw):
            chain = self._entity_chains.get((tenant, entity_key), [])
            return [
                self._records[did]
                for did in chain
                if did in self._records and did not in self._tombstones and did not in self._purged_ids
            ]

    def forget(
        self,
        tenant: str,
        doc_id: Optional[int] = None,
        entity_key: Optional[str] = None,
        physical_purge: bool = True,
        tx_time: Optional[float] = None,
    ) -> int:
        """Bi-temporal delete; logical tombstones can be upgraded to physical purge."""
        with _WriteGuard(self._rw):
            del_tx = time.time() if tx_time is None else float(tx_time)
            targets: List[int] = []
            if doc_id is not None:
                rec = self._records.get(doc_id)
                if rec is not None and rec.tenant == tenant and doc_id not in self._purged_ids:
                    if physical_purge or doc_id not in self._tombstones:
                        targets.append(doc_id)
            elif entity_key is not None:
                for did in self._entity_chains.get((tenant, entity_key), []):
                    if did not in self._purged_ids and (physical_purge or did not in self._tombstones):
                        targets.append(did)
            else:
                raise ValueError("Specify doc_id or entity_key")

            if not targets:
                return 0

            active_set = self._active_heads.get(tenant)
            for did in targets:
                self._tombstones.setdefault(did, del_tx)
                if active_set is not None:
                    active_set.discard(did)
                if physical_purge:
                    self._purged_ids.add(did)
                    self._records.pop(did, None)
                    self._embeddings.pop(did, None)

            if entity_key is not None and physical_purge:
                self._entity_chains.pop((tenant, entity_key), None)

            self._wal_append(
                {
                    "op": "forget",
                    "tenant": tenant,
                    "doc_ids": targets,
                    "entity_key": entity_key,
                    "tx_time": del_tx,
                    "physical_purge": physical_purge,
                }
            )

            if physical_purge:
                self._cold_store.purge_docs(targets)
                drop_set = set(targets)
                for term in list(self._memtable.postings.keys()):
                    orig = self._memtable.postings[term]
                    assert isinstance(orig, list)
                    filtered = [p for p in orig if p[0] not in drop_set]
                    if filtered:
                        self._memtable.postings[term] = filtered
                    else:
                        del self._memtable.postings[term]
                self._index_epoch += 1
                self._recompute_stats_unlocked()
                if self.data_dir is not None:
                    self._commit_generation_unlocked()

            return len(targets)

    def raw_bytes_contain(self, secret_text: str) -> bool:
        with _ReadGuard(self._rw):
            return self._cold_store.raw_bytes_contain(secret_text.encode("utf-8"))

    def disk_bytes_contain(self, secret_text: str) -> bool:
        if self.data_dir is None:
            return self.raw_bytes_contain(secret_text)
        needle = secret_text.encode("utf-8")
        with _ReadGuard(self._rw):
            for p in self.data_dir.rglob("*"):
                if not p.is_file():
                    continue
                data = p.read_bytes()
                if p.suffix == ".zlib":
                    if needle in zlib.decompress(data):
                        return True
                elif needle in data:
                    return True
            return False

    def stats(self) -> dict:
        with _ReadGuard(self._rw):
            raw_bytes, comp_bytes = self._cold_store.byte_stats()
            wal_bytes = (
                self._wal_path.stat().st_size
                if self._wal_path is not None and self._wal_path.exists()
                else 0
            )
            return {
                "live_docs": len(self._records),
                "active_heads": sum(len(s) for s in self._active_heads.values()),
                "tombstones": len(self._tombstones),
                "purged_ids": len(self._purged_ids),
                "memtable_docs": len(self._memtable),
                "segments": len(self._segments),
                "compactions": self._compactions,
                "cold_raw_bytes": raw_bytes,
                "cold_compressed_bytes": comp_bytes,
                "wal_bytes": wal_bytes,
                "compression_ratio": round(raw_bytes / comp_bytes, 2) if comp_bytes else 1.0,
            }
