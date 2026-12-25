"""Online row-group-shuffled Parquet streaming backend with exact token mixing and O(1) resume.

Designed for 100B+ single-pass pretraining directly over raw Parquet shards without
creating giant intermediate JSONL or offline uint32 .bin copies:
  - Scans Parquet footers in seconds to produce an immutable ``manifest.json`` plus a
    tiny frozen ``validation_docs.jsonl`` sampled strictly from heldout tail shard(s).
  - Deterministically shuffles row-groups globally per source (PCG64) and partitions
    disjointly across DDP ranks (``perm[rank::world_size]``).
  - Uses deficit-driven token-weighted scheduling across sources (e.g. 85:15) so actual
    emitted token ratios stay within <0.1% regardless of per-source document length.
  - Batch-tokenizes texts via Rust fast tokenizers in a background prefetch thread and
    packs continuously via ``OverlapStreamPacker``.
  - Attaches exact O(1) resumable cursor + packer snapshots to every microbatch.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import queue
import threading
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from pipeline.backends import OverlapStreamPacker, PackedPretrainRecord, collate_pretrain_batch
from pipeline.contracts import (
    DataContractViolationError,
    DocumentBackend,
    PIPELINE_VERSION,
    derive_seed_uint64,
    sha256_file,
    write_json_atomic,
)


PARQUET_STREAM_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ParquetSourceSpec:
    """One named Parquet directory or file list to include in an online stream."""

    path: str
    source_name: str
    domain: str = ""
    text_column: str = "text"
    val_holdout_files: int = 1

    def resolved_domain(self) -> str:
        return self.domain if self.domain else self.source_name


def _expand_parquet_files(path_str: str) -> list[Path]:
    p = Path(path_str)
    if p.is_file():
        return [p]
    if p.is_dir():
        files = sorted(f for f in p.glob("*.parquet") if f.is_file())
        if not files:
            raise FileNotFoundError(f"no .parquet files found in directory: {p}")
        return files
    raise FileNotFoundError(f"parquet source path not found: {p}")


def _deterministic_sample_id(source_name: str, rel_file: str, row_idx: int) -> int:
    h = hashlib.blake2b(f"{source_name}:{rel_file}:{row_idx}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little", signed=False) & ((1 << 63) - 1)


def prepare_parquet_stream_manifest(
    sources: Sequence[ParquetSourceSpec],
    out_dir: os.PathLike[str] | str,
    *,
    val_docs_per_source: int = 512,
    split_seed: int = 1337,
) -> dict[str, Any]:
    """Scan Parquet footers, hold out tail shard(s) for frozen validation, and write manifest.json."""
    import pyarrow.parquet as pq

    if not sources:
        raise ValueError("at least one ParquetSourceSpec is required")
    if val_docs_per_source < 0:
        raise ValueError("val_docs_per_source must be >= 0")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    source_names: list[str] = []
    domain_names: list[str] = []
    source_entries: list[dict[str, Any]] = []
    val_docs: list[dict[str, Any]] = []

    for src_id, spec in enumerate(sources):
        if spec.source_name in source_names:
            raise ValueError(f"duplicate source_name: {spec.source_name!r}")
        dom_name = spec.resolved_domain()
        if dom_name not in domain_names:
            domain_names.append(dom_name)
        dom_id = domain_names.index(dom_name)
        source_names.append(spec.source_name)

        all_files = _expand_parquet_files(spec.path)
        holdout_n = int(spec.val_holdout_files)
        if holdout_n < 0 or holdout_n >= len(all_files):
            raise ValueError(
                f"source {spec.source_name!r} has {len(all_files)} files; "
                f"val_holdout_files={holdout_n} must be in [0, {len(all_files) - 1}]"
            )
        train_files = all_files[: len(all_files) - holdout_n] if holdout_n > 0 else all_files
        val_files = all_files[len(all_files) - holdout_n :] if holdout_n > 0 else []

        train_file_entries: list[dict[str, Any]] = []
        total_train_rgs = 0
        total_train_rows = 0
        for fid, fpath in enumerate(train_files):
            md = pq.read_metadata(fpath)
            if spec.text_column not in md.schema.names:
                raise ValueError(
                    f"column {spec.text_column!r} not in {fpath} (columns={md.schema.names})"
                )
            n_rgs = int(md.num_row_groups)
            n_rows = int(md.num_rows)
            train_file_entries.append(
                {
                    "file_id": fid,
                    "path": str(fpath),
                    "resolved_path": str(fpath.resolve()),
                    "name": fpath.name,
                    "size_bytes": int(fpath.stat().st_size),
                    "num_row_groups": n_rgs,
                    "num_rows": n_rows,
                }
            )
            total_train_rgs += n_rgs
            total_train_rows += n_rows

        val_file_entries: list[dict[str, Any]] = []
        val_sampled = 0
        if val_files and val_docs_per_source > 0:
            # Collect candidate (file, rg_idx) from holdout files and sample evenly across row groups.
            rg_pool: list[tuple[Path, int]] = []
            for vf in val_files:
                md = pq.read_metadata(vf)
                val_file_entries.append(
                    {
                        "path": str(vf),
                        "resolved_path": str(vf.resolve()),
                        "name": vf.name,
                        "size_bytes": int(vf.stat().st_size),
                        "num_row_groups": int(md.num_row_groups),
                        "num_rows": int(md.num_rows),
                    }
                )
                for rg_i in range(int(md.num_row_groups)):
                    rg_pool.append((vf, rg_i))
            rng = np.random.Generator(
                np.random.PCG64(
                    derive_seed_uint64("parquet_val_sample_v1", split_seed, src_id, len(rg_pool))
                )
            )
            rg_order = rng.permutation(len(rg_pool))
            for idx_in_pool in rg_order:
                if val_sampled >= val_docs_per_source:
                    break
                vf, rg_i = rg_pool[int(idx_in_pool)]
                pf = pq.ParquetFile(vf)
                col = pf.read_row_group(rg_i, columns=[spec.text_column]).column(0).to_pylist()
                row_perm = rng.permutation(len(col))
                for r_i in row_perm:
                    if val_sampled >= val_docs_per_source:
                        break
                    text = col[int(r_i)]
                    if isinstance(text, str) and text.strip():
                        val_docs.append(
                            {
                                "text": text,
                                "source_id": src_id,
                                "domain_id": dom_id,
                                "source_name": spec.source_name,
                                "domain_name": dom_name,
                                "sample_id": _deterministic_sample_id(
                                    spec.source_name, f"{vf.name}:rg{rg_i}", int(r_i)
                                ),
                            }
                        )
                        val_sampled += 1

        source_entries.append(
            {
                "source_id": src_id,
                "source_name": spec.source_name,
                "domain_id": dom_id,
                "domain_name": dom_name,
                "text_column": spec.text_column,
                "train_file_count": len(train_file_entries),
                "train_row_groups": total_train_rgs,
                "train_rows": total_train_rows,
                "train_files": train_file_entries,
                "val_files": val_file_entries,
                "val_sampled_docs": val_sampled,
            }
        )

    # Atomically write frozen validation docs JSONL.
    val_jsonl_path = out_path / "validation_docs.jsonl"
    tmp_val = out_path / f".validation_docs.jsonl.{os.getpid()}.tmp"
    try:
        with tmp_val.open("w", encoding="utf-8") as fh:
            for rec in val_docs:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_val, val_jsonl_path)
    finally:
        if tmp_val.exists():
            tmp_val.unlink()

    val_sha = sha256_file(val_jsonl_path)
    manifest: dict[str, Any] = {
        "backend_type": "parquet_stream",
        "task": "pretrain",
        "schema_version": PARQUET_STREAM_SCHEMA_VERSION,
        "code_version": PIPELINE_VERSION,
        "split_seed": int(split_seed),
        "source_names": source_names,
        "domain_names": domain_names,
        "sources": source_entries,
        "validation": {
            "path": "validation_docs.jsonl",
            "num_docs": len(val_docs),
            "sha256": val_sha,
        },
        "counts": {
            "sources": len(source_entries),
            "train_files": sum(s["train_file_count"] for s in source_entries),
            "train_row_groups": sum(s["train_row_groups"] for s in source_entries),
            "train_rows": sum(s["train_rows"] for s in source_entries),
            "validation_selected": len(val_docs),
        },
    }
    write_json_atomic(out_path / "manifest.json", manifest)
    return manifest


class ParquetStreamBackend(DocumentBackend):
    """Read-only online Parquet streaming backend with frozen heldout validation docs."""

    def __init__(self, index_dir: os.PathLike[str] | str, verify_source_size: bool = True):
        self.index_dir = Path(index_dir)
        manifest_path = self.index_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("backend_type") != "parquet_stream":
            raise DataContractViolationError(
                f"expected backend_type='parquet_stream', got {self.manifest.get('backend_type')!r}"
            )
        self.manifest_sha256 = sha256_file(manifest_path)
        self.task: str = self.manifest["task"]
        self.source_names: list[str] = list(self.manifest["source_names"])
        self.domain_names: list[str] = list(self.manifest["domain_names"])
        self.sources: list[dict[str, Any]] = list(self.manifest["sources"])

        # Resolve and validate all training Parquet files.
        self._resolved_files: list[list[Path]] = []
        self._rg_tables: list[list[tuple[int, int]]] = []
        for src in self.sources:
            resolved_list: list[Path] = []
            rg_table: list[tuple[int, int]] = []
            for f_idx, fentry in enumerate(src["train_files"]):
                p = Path(fentry["path"])
                if not p.is_file():
                    p = Path(fentry["resolved_path"])
                if not p.is_file():
                    raise FileNotFoundError(f"missing parquet shard: {fentry['path']}")
                if verify_source_size and p.stat().st_size != int(fentry["size_bytes"]):
                    raise DataContractViolationError(
                        f"parquet shard size changed for {p}: "
                        f"expected {fentry['size_bytes']}, got {p.stat().st_size}"
                    )
                resolved_list.append(p)
                for rg_i in range(int(fentry["num_row_groups"])):
                    rg_table.append((f_idx, rg_i))
            if not rg_table:
                raise DataContractViolationError(f"source {src['source_name']!r} has 0 train row groups")
            self._resolved_files.append(resolved_list)
            self._rg_tables.append(rg_table)

        # Load and verify frozen validation documents.
        val_meta = self.manifest["validation"]
        val_path = self.index_dir / val_meta["path"]
        if not val_path.is_file():
            raise FileNotFoundError(val_path)
        actual_val_sha = sha256_file(val_path)
        if actual_val_sha != val_meta["sha256"]:
            raise DataContractViolationError(
                f"validation_docs.jsonl sha256 mismatch: expected {val_meta['sha256']}, got {actual_val_sha}"
            )
        self._val_docs: list[dict[str, Any]] = []
        with val_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    self._val_docs.append(json.loads(line))
        if len(self._val_docs) != int(val_meta["num_docs"]):
            raise DataContractViolationError(
                f"validation doc count mismatch: expected {val_meta['num_docs']}, got {len(self._val_docs)}"
            )

        self._val_ids = np.arange(len(self._val_docs), dtype=np.uint64)
        self._empty_ids = np.zeros(0, dtype=np.uint64)
        self.source_id = np.array([int(d["source_id"]) for d in self._val_docs], dtype=np.uint16)
        self.domain_id = np.array([int(d["domain_id"]) for d in self._val_docs], dtype=np.uint16)
        self.sample_id = np.array([int(d["sample_id"]) for d in self._val_docs], dtype=np.uint64)

    @property
    def backend_type(self) -> str:
        return "parquet_stream"

    @property
    def num_records(self) -> int:
        return int(self.manifest["counts"]["train_rows"])

    @property
    def contract(self) -> dict[str, Any]:
        return {
            "backend_type": self.backend_type,
            "task": self.task,
            "schema_version": self.manifest["schema_version"],
            "index_manifest_sha256": self.manifest_sha256,
            "validation_sha256": self.manifest["validation"]["sha256"],
            "source_names": self.source_names,
            "domain_names": self.domain_names,
            "counts": self.manifest["counts"],
        }

    def get_split_ids(self, split_name: str) -> np.ndarray:
        if split_name == "validation":
            return self._val_ids
        if split_name in ("train", "test"):
            return self._empty_ids
        raise ValueError(f"unknown split {split_name!r}")

    def read_document(self, index_pos: int) -> dict[str, Any]:
        pos = int(index_pos)
        if not 0 <= pos < len(self._val_docs):
            raise IndexError(f"validation doc index out of range: {pos}")
        return self._val_docs[pos]

    def get_record_meta(self, index_pos: int) -> dict[str, Any]:
        doc = self.read_document(index_pos)
        return {
            "index_pos": int(index_pos),
            "sample_id": int(doc["sample_id"]),
            "source_id": int(doc["source_id"]),
            "domain_id": int(doc["domain_id"]),
            "split": "validation",
        }

    def source_rg_table(self, source_id: int) -> list[tuple[int, int]]:
        return self._rg_tables[source_id]

    def source_file_path(self, source_id: int, file_id: int) -> Path:
        return self._resolved_files[source_id][file_id]

    def close(self) -> None:
        return


class _SourceRowGroupCursor:
    """Rank-local deterministic cursor over one source's shuffled Parquet row groups."""

    def __init__(
        self,
        backend: ParquetStreamBackend,
        source_id: int,
        seed: int,
        epoch: int,
        rank: int,
        world_size: int,
    ):
        self.backend = backend
        self.source_id = int(source_id)
        self.src_meta = backend.sources[self.source_id]
        self.domain_id = int(self.src_meta["domain_id"])
        self.text_column = str(self.src_meta["text_column"])
        self.source_name = str(self.src_meta["source_name"])
        self.rg_table = backend.source_rg_table(self.source_id)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.rank = int(rank)
        self.world_size = int(world_size)

        self.wrap_count = 0
        self.rg_pos = 0
        self.row_pos = 0
        self.emitted_tokens = 0
        self._rank_rgs: np.ndarray = np.zeros(0, dtype=np.int64)
        self._cur_rows: Optional[list[tuple[str, int]]] = None
        self._cur_file_id: Optional[int] = None
        self._cur_pf: Optional[Any] = None
        self._build_wrap_permutation(0)

    def _build_wrap_permutation(self, wrap_count: int) -> None:
        n_total = len(self.rg_table)
        derived = derive_seed_uint64(
            "parquet_rg_perm_v1",
            self.seed,
            self.epoch,
            self.source_id,
            wrap_count,
            n_total,
        )
        rng = np.random.Generator(np.random.PCG64(derived))
        perm = rng.permutation(n_total)
        shard = perm[self.rank :: self.world_size]
        if len(shard) == 0:
            # Tiny test fixture fallback when world_size > n_total
            shard = perm[self.rank % n_total : (self.rank % n_total) + 1]
        self._rank_rgs = shard
        self.wrap_count = wrap_count

    def _load_current_rg(self) -> list[tuple[str, int]]:
        import pyarrow.parquet as pq

        if self._cur_rows is not None:
            return self._cur_rows
        if self.rg_pos >= len(self._rank_rgs):
            self._build_wrap_permutation(self.wrap_count + 1)
            self.rg_pos = 0
            self.row_pos = 0

        global_rg_idx = int(self._rank_rgs[self.rg_pos])
        file_id, rg_idx = self.rg_table[global_rg_idx]
        if self._cur_file_id != file_id or self._cur_pf is None:
            fpath = self.backend.source_file_path(self.source_id, file_id)
            self._cur_pf = pq.ParquetFile(fpath)
            self._cur_file_id = file_id
        table = self._cur_pf.read_row_group(rg_idx, columns=[self.text_column])
        raw_texts = table.column(0).to_pylist()
        # Deterministic intra-row-group shuffle breaks local page/site clustering.
        row_seed = derive_seed_uint64(
            "parquet_rg_rows_v1",
            self.seed,
            self.epoch,
            self.source_id,
            self.wrap_count,
            global_rg_idx,
            len(raw_texts),
        )
        order = np.random.Generator(np.random.PCG64(row_seed)).permutation(len(raw_texts))
        rows: list[tuple[str, int]] = []
        for idx in order:
            r_i = int(idx)
            txt = raw_texts[r_i]
            if isinstance(txt, str) and txt:
                sid = ((self.source_id & 0xFF) << 55) | ((global_rg_idx & 0xFFFFFFFF) << 23) | (r_i & 0x7FFFFF)
                rows.append((txt, sid))
        self._cur_rows = rows
        return rows

    def take_docs(self, count: int) -> list[tuple[str, int, int]]:
        """Read up to ``count`` non-empty texts, advancing across row-groups seamlessly."""
        out: list[tuple[str, int, int]] = []
        while len(out) < count:
            rows = self._load_current_rg()
            if self.row_pos >= len(rows):
                self._cur_rows = None
                self.rg_pos += 1
                self.row_pos = 0
                continue
            end = min(self.row_pos + (count - len(out)), len(rows))
            for txt, sid in rows[self.row_pos : end]:
                out.append((txt, sid, self.domain_id))
            self.row_pos = end
            if self.row_pos >= len(rows):
                self._cur_rows = None
                self.rg_pos += 1
                self.row_pos = 0
        return out

    def state_dict(self) -> dict[str, int]:
        return {
            "source_id": self.source_id,
            "wrap_count": int(self.wrap_count),
            "rg_pos": int(self.rg_pos),
            "row_pos": int(self.row_pos),
            "emitted_tokens": int(self.emitted_tokens),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._cur_rows = None
        self._cur_file_id = None
        self._cur_pf = None
        self._build_wrap_permutation(int(state["wrap_count"]))
        self.rg_pos = int(state["rg_pos"])
        self.row_pos = int(state["row_pos"])
        self.emitted_tokens = int(state["emitted_tokens"])


def _serialize_records(records: Sequence[PackedPretrainRecord]) -> list[dict[str, Any]]:
    return [
        {
            "input_ids": r.input_ids,
            "targets": r.targets,
            "loss_mask": r.loss_mask,
            "valid_targets": r.valid_targets,
            "is_tail_padded": r.is_tail_padded,
            "provenance": [list(p) for p in r.provenance],
        }
        for r in records
    ]


def _deserialize_records(items: Sequence[Mapping[str, Any]]) -> deque[PackedPretrainRecord]:
    return deque(
        PackedPretrainRecord(
            input_ids=list(r["input_ids"]),
            targets=list(r["targets"]),
            loss_mask=list(r["loss_mask"]),
            valid_targets=int(r["valid_targets"]),
            is_tail_padded=bool(r["is_tail_padded"]),
            provenance=[(int(a), int(b), int(c)) for a, b, c in r["provenance"]],
        )
        for r in items
    )


class ParquetPretrainRankStream:
    """Async-prefetched, token-weighted multi-source online Parquet pretrain stream."""

    def __init__(
        self,
        backend: ParquetStreamBackend,
        tokenizer: Any,
        seq_len: int,
        batch_size: int,
        boundary_token_id: int,
        pad_token_id: int,
        *,
        seed: int,
        epoch: int,
        rank: int,
        world_size: int,
        source_weights: Optional[Mapping[int, float]] = None,
        doc_batch_size: int = 64,
        prefetch_batches: int = 8,
    ):
        self.backend = backend
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.boundary_token_id = int(boundary_token_id)
        self.pad_token_id = int(pad_token_id)
        self.doc_batch_size = max(1, int(doc_batch_size))
        self.prefetch_batches = max(0, int(prefetch_batches))

        n_sources = len(backend.sources)
        if source_weights:
            raw_w = {int(k): float(v) for k, v in source_weights.items()}
            for sid in raw_w:
                if not 0 <= sid < n_sources:
                    raise ValueError(f"source_weights key {sid} out of range [0, {n_sources})")
                if raw_w[sid] <= 0:
                    raise ValueError(f"source_weights[{sid}] must be positive")
            active_ids = sorted(raw_w.keys())
            total_w = sum(raw_w[sid] for sid in active_ids)
            self.weights = {sid: raw_w[sid] / total_w for sid in active_ids}
        else:
            active_ids = list(range(n_sources))
            self.weights = {sid: 1.0 / n_sources for sid in active_ids}

        self.active_source_ids = active_ids
        self.cursors: dict[int, _SourceRowGroupCursor] = {
            sid: _SourceRowGroupCursor(backend, sid, seed=seed, epoch=epoch, rank=rank, world_size=world_size)
            for sid in active_ids
        }
        self.packer = OverlapStreamPacker(
            seq_len=self.seq_len,
            vocab_size=len(tokenizer),
            boundary_token_id=self.boundary_token_id,
            pad_token_id=self.pad_token_id,
        )
        self.pending_records: deque[PackedPretrainRecord] = deque()
        self._last_state: dict[str, Any] = self._capture_producer_state()

        # Background prefetch thread state (only started when prefetch_batches > 0).
        self._queue: Optional[queue.Queue[Any]] = None
        self._stop_event: Optional[threading.Event] = None
        self._worker: Optional[threading.Thread] = None
        self._sentinel = object()

    def _capture_producer_state(self) -> dict[str, Any]:
        return {
            "kind": "parquet_stream_pretrain",
            "cursors": {str(sid): self.cursors[sid].state_dict() for sid in self.active_source_ids},
            "packer": self.packer.state_dict(),
            "pending_records": _serialize_records(self.pending_records),
        }

    def _select_next_source(self) -> int:
        """Pick the source with the largest (target_tokens - emitted_tokens) deficit."""
        total_tok = sum(self.cursors[sid].emitted_tokens for sid in self.active_source_ids)
        basis = float(total_tok) if total_tok > 0 else 1.0
        best_sid = self.active_source_ids[0]
        best_deficit = -float("inf")
        for sid in self.active_source_ids:
            deficit = self.weights[sid] * basis - float(self.cursors[sid].emitted_tokens)
            if deficit > best_deficit:
                best_deficit = deficit
                best_sid = sid
        return best_sid

    def _produce_one_batch(self) -> tuple[dict[str, Any], dict[str, Any]]:
        while len(self.pending_records) < self.batch_size:
            sid = self._select_next_source()
            cursor = self.cursors[sid]
            docs = cursor.take_docs(self.doc_batch_size)
            texts = [d[0] for d in docs]
            encoded = self.tokenizer(texts, add_special_tokens=False)["input_ids"]
            added_tokens = 0
            for ids, (_txt, sample_id, dom_id) in zip(encoded, docs):
                if not ids:
                    continue
                self.packer.append_document(ids, sample_id=sample_id, domain_id=dom_id)
                added_tokens += len(ids) + (0 if ids[-1] == self.boundary_token_id else 1)
            cursor.emitted_tokens += added_tokens
            for rec in self.packer.take_records():
                self.pending_records.append(rec)

        chosen = [self.pending_records.popleft() for _ in range(self.batch_size)]
        batch = collate_pretrain_batch(chosen)
        snapshot = self._capture_producer_state()
        return batch, snapshot

    def _start_worker(self) -> None:
        if self.prefetch_batches <= 0 or self._worker is not None:
            return
        self._queue = queue.Queue(maxsize=self.prefetch_batches)
        self._stop_event = threading.Event()

        def _loop() -> None:
            assert self._queue is not None and self._stop_event is not None
            try:
                while not self._stop_event.is_set():
                    item = self._produce_one_batch()
                    while not self._stop_event.is_set():
                        try:
                            self._queue.put(("ok", item), timeout=0.1)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:
                while not self._stop_event.is_set():
                    try:
                        self._queue.put(("err", exc), timeout=0.1)
                        break
                    except queue.Full:
                        continue

        self._worker = threading.Thread(target=_loop, name="parquet-stream-prefetch", daemon=True)
        self._worker.start()

    def _stop_worker(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._queue is not None:
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
        if self._worker is not None:
            self._worker.join(timeout=10.0)
            self._worker = None
        self._queue = None
        self._stop_event = None

    def has_next(self) -> bool:
        return True

    def next_microbatch(self) -> Optional[dict[str, Any]]:
        if self.prefetch_batches <= 0:
            batch, snapshot = self._produce_one_batch()
            self._last_state = snapshot
            return batch
        self._start_worker()
        assert self._queue is not None
        tag, payload = self._queue.get()
        if tag == "err":
            self._stop_worker()
            raise payload
        batch, snapshot = payload
        self._last_state = snapshot
        return batch

    def state_dict(self) -> dict[str, Any]:
        return self._last_state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._stop_worker()
        if state.get("kind") != "parquet_stream_pretrain":
            raise ValueError(f"unexpected stream state kind: {state.get('kind')!r}")
        raw_cursors = state["cursors"]
        for sid in self.active_source_ids:
            cstate = raw_cursors.get(str(sid))
            if cstate is None:
                cstate = raw_cursors.get(sid)
            if cstate is None:
                raise ValueError(f"missing cursor state for source_id={sid}")
            self.cursors[sid].load_state_dict(cstate)
        self.packer.load_state_dict(state["packer"])
        self.pending_records = _deserialize_records(state["pending_records"])
        self._last_state = self._capture_producer_state()

    def close(self) -> None:
        self._stop_worker()
