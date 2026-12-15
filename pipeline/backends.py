"""Indexed JSONL backend, ordered concurrent prefetch, pretrain packer, and SFT renderer."""

from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

import numpy as np
import torch

from data_process.pretrain_stream import resolve_boundary_token
from data_process.sft_stream import (
    RENDERER_VERSION,
    encode_sft_record,
    prepare_messages,
    supervision_chat_template,
)
from pipeline.contracts import (
    DataContractViolationError,
    DocumentBackend,
    SPLIT_NAMES,
    sha256_file,
    sha256_json,
    validate_contract,
)
from pipeline.prep import (
    parse_and_validate_pretrain_row,
    parse_and_validate_sft_row,
)


class JsonlIndexedBackend(DocumentBackend):
    """Read-only mmap byte-offset reader over immutable multi-shard JSONL corpora."""

    def __init__(
        self,
        index_dir: os.PathLike[str] | str,
        eligibility_dir: Optional[os.PathLike[str] | str] = None,
        verify_source_size: bool = True,
    ):
        self.index_dir = Path(index_dir)
        manifest_path = self.index_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.manifest_sha256 = sha256_file(manifest_path)
        self.task: str = self.manifest["task"]
        self.source_names: list[str] = list(self.manifest["source_names"])
        self.domain_names: list[str] = list(self.manifest["domain_names"])

        # Mmap compact binary index columns read-only.
        self.file_id = np.load(self.index_dir / "index" / "file_id.npy", mmap_mode="r")
        self.byte_offset = np.load(self.index_dir / "index" / "byte_offset.npy", mmap_mode="r")
        self.byte_length = np.load(self.index_dir / "index" / "byte_length.npy", mmap_mode="r")
        self.line_number = np.load(self.index_dir / "index" / "line_number.npy", mmap_mode="r")
        self.source_id = np.load(self.index_dir / "index" / "source_id.npy", mmap_mode="r")
        self.domain_id = np.load(self.index_dir / "index" / "domain_id.npy", mmap_mode="r")
        self.group_id = np.load(self.index_dir / "index" / "group_id.npy", mmap_mode="r")
        self.sample_id = np.load(self.index_dir / "index" / "sample_id.npy", mmap_mode="r")
        self.split = np.load(self.index_dir / "index" / "split.npy", mmap_mode="r")

        self._split_arrays: dict[str, np.ndarray] = {
            "train": np.load(self.index_dir / "splits" / "train_ids.npy", mmap_mode="r"),
            "validation": np.load(self.index_dir / "splits" / "validation_ids.npy", mmap_mode="r"),
            "validation_pool": np.load(self.index_dir / "splits" / "validation_pool_ids.npy", mmap_mode="r"),
            "test": np.load(self.index_dir / "splits" / "test_ids.npy", mmap_mode="r"),
        }

        self.eligibility_manifest: Optional[dict[str, Any]] = None
        self.eligibility_manifest_sha256: Optional[str] = None
        if eligibility_dir is not None:
            elig_base = Path(eligibility_dir)
            elig_path = elig_base / "eligibility_manifest.json"
            self.eligibility_manifest = json.loads(elig_path.read_text(encoding="utf-8"))
            self.eligibility_manifest_sha256 = sha256_file(elig_path)
            if self.eligibility_manifest["index_manifest_sha256"] != self.manifest_sha256:
                raise DataContractViolationError(
                    "eligibility manifest does not match index manifest sha256"
                )
            for split_name in ("train", "validation", "test"):
                self._split_arrays[split_name] = np.load(
                    elig_base / f"eligible_{split_name}_ids.npy", mmap_mode="r"
                )

        # Open read-only file descriptors for lock-free thread-safe pread().
        self._fds: dict[int, int] = {}
        self._source_meta_by_file: dict[int, dict[str, Any]] = {}
        for entry in self.manifest["sources"]:
            fid = int(entry["file_id"])
            path = Path(entry["path"])
            if not path.is_file():
                resolved = Path(entry["resolved_path"])
                if resolved.is_file():
                    path = resolved
                else:
                    raise FileNotFoundError(f"raw source shard missing: {entry['path']}")
            if verify_source_size and path.stat().st_size != int(entry["size_bytes"]):
                raise DataContractViolationError(
                    f"source shard size changed for {path}: expected {entry['size_bytes']}, got {path.stat().st_size}"
                )
            self._fds[fid] = os.open(str(path), os.O_RDONLY)
            self._source_meta_by_file[fid] = entry

    @property
    def backend_type(self) -> str:
        return "jsonl_indexed"

    @property
    def num_records(self) -> int:
        return int(self.sample_id.shape[0])

    @property
    def contract(self) -> dict[str, Any]:
        payload = {
            "backend_type": self.backend_type,
            "task": self.task,
            "index_manifest_sha256": self.manifest_sha256,
            "index_schema_version": self.manifest["index_schema_version"],
            "normalizer_version": self.manifest["normalizer_version"],
            "dedup_version": self.manifest["dedup_version"],
            "split_version": self.manifest["split_version"],
            "artifacts": self.manifest["artifacts"],
        }
        if self.eligibility_manifest_sha256 is not None:
            payload["eligibility_manifest_sha256"] = self.eligibility_manifest_sha256
        return payload

    def get_split_ids(self, split_name: str) -> np.ndarray:
        if split_name not in self._split_arrays:
            raise ValueError(f"unknown split {split_name!r}")
        return self._split_arrays[split_name]

    def get_record_meta(self, index_pos: int) -> dict[str, Any]:
        pos = int(index_pos)
        return {
            "index_pos": pos,
            "sample_id": int(self.sample_id[pos]),
            "group_id": int(self.group_id[pos]),
            "source_id": int(self.source_id[pos]),
            "domain_id": int(self.domain_id[pos]),
            "split": SPLIT_NAMES[int(self.split[pos])],
            "file_id": int(self.file_id[pos]),
            "line_number": int(self.line_number[pos]),
            "byte_offset": int(self.byte_offset[pos]),
            "byte_length": int(self.byte_length[pos]),
        }

    def read_raw_bytes(self, index_pos: int) -> bytes:
        pos = int(index_pos)
        fid = int(self.file_id[pos])
        offset = int(self.byte_offset[pos])
        length = int(self.byte_length[pos])
        raw = os.pread(self._fds[fid], length, offset)
        if len(raw) != length:
            raise DataContractViolationError(
                f"short pread at index_pos={pos} file_id={fid} offset={offset}: expected {length}, got {len(raw)}"
            )
        return raw

    def read_document(self, index_pos: int) -> dict[str, Any]:
        pos = int(index_pos)
        fid = int(self.file_id[pos])
        src_entry = self._source_meta_by_file[fid]
        raw = self.read_raw_bytes(pos)
        if self.task == "pretrain":
            parsed, reject = parse_and_validate_pretrain_row(
                raw, src_entry["source_name"], src_entry["default_domain"]
            )
        else:
            parsed, reject = parse_and_validate_sft_row(
                raw, src_entry["source_name"], src_entry["default_domain"]
            )
        if reject is not None or parsed is None:
            raise DataContractViolationError(
                f"record at index_pos={pos} (file_id={fid}, line={int(self.line_number[pos])}) "
                f"violated prep contract at read time: {reject}"
            )
        parsed["index_pos"] = pos
        parsed["sample_id"] = int(self.sample_id[pos])
        parsed["group_id"] = int(self.group_id[pos])
        parsed["source_id"] = int(self.source_id[pos])
        parsed["domain_id"] = int(self.domain_id[pos])
        return parsed

    def close(self) -> None:
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()


class OrderedPrefetchIterator:
    """Deterministic concurrent transform with strict logical-order delivery.

    With ``num_workers == 0``, executes synchronously as the golden reference.
    With ``num_workers > 0``, prefetches up to ``max_inflight`` items via a
    bounded thread pool (ideal for pread + Rust tokenizers that release the
    GIL) and yields results strictly in the exact input logical order.
    """

    def __init__(
        self,
        logical_ids: Sequence[int] | np.ndarray,
        transform_fn: Callable[[int], Any],
        start_pos: int = 0,
        num_workers: int = 0,
        max_inflight: int = 16,
    ):
        if start_pos < 0:
            raise ValueError("start_pos must be non-negative")
        if num_workers < 0:
            raise ValueError("num_workers must be non-negative")
        if max_inflight < 1:
            raise ValueError("max_inflight must be positive")
        self.logical_ids = logical_ids
        self.transform_fn = transform_fn
        self.start_pos = int(start_pos)
        self.num_workers = int(num_workers)
        self.max_inflight = int(max_inflight)

    def __iter__(self) -> Iterator[tuple[int, int, Any]]:
        """Yield ``(logical_pos, index_pos, transformed_item)`` in exact order."""
        total = len(self.logical_ids)
        if self.start_pos >= total:
            return
        if self.num_workers == 0:
            for logical_pos in range(self.start_pos, total):
                idx = int(self.logical_ids[logical_pos])
                yield logical_pos, idx, self.transform_fn(idx)
            return

        pool = ThreadPoolExecutor(max_workers=self.num_workers)
        inflight: deque[tuple[int, int, Any]] = deque()
        next_submit = self.start_pos
        try:
            while next_submit < total and len(inflight) < self.max_inflight:
                idx = int(self.logical_ids[next_submit])
                inflight.append((next_submit, idx, pool.submit(self.transform_fn, idx)))
                next_submit += 1

            while inflight:
                logical_pos, idx, future = inflight.popleft()
                result = future.result()
                while next_submit < total and len(inflight) < self.max_inflight:
                    nxt = int(self.logical_ids[next_submit])
                    inflight.append((next_submit, nxt, pool.submit(self.transform_fn, nxt)))
                    next_submit += 1
                yield logical_pos, idx, result
        finally:
            for _lp, _idx, future in inflight:
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)


@dataclass
class PackedPretrainRecord:
    """One fixed-width packed pretrain sequence with token-level provenance."""

    input_ids: list[int]  # length == seq_len
    targets: list[int]  # length == seq_len
    loss_mask: list[int]  # length == seq_len (1 for valid target, 0 for tail pad)
    valid_targets: int
    is_tail_padded: bool
    provenance: list[tuple[int, int, int]]  # (sample_id, doc_token_offset, domain_id) per target


class OverlapStreamPacker:
    """Document-boundary-preserving packer with 1-token overlap between consecutive records.

    For ``seq_len`` (e.g. 2048), each full record spans ``seq_len + 1`` tokens:
      - ``input_ids = window[:-1]``
      - ``targets = window[1:]``
    Consumes ``seq_len`` tokens and retains ``window[-1]`` as the first input
    token of the next record so no cross-boundary next-token pair is dropped.
    """

    def __init__(self, seq_len: int, vocab_size: int, boundary_token_id: int, pad_token_id: Optional[int] = None):
        if type(seq_len) is not int or seq_len < 1:
            raise ValueError("seq_len must be a positive integer")
        if type(vocab_size) is not int or not 0 < vocab_size <= 2**32:
            raise ValueError("vocab_size must be a valid positive int")
        if type(boundary_token_id) is not int or not 0 <= boundary_token_id < vocab_size:
            raise ValueError("boundary_token_id must lie inside [0, vocab_size)")
        self.seq_len = seq_len
        self.width = seq_len + 1
        self.vocab_size = vocab_size
        self.boundary_token_id = boundary_token_id
        self.pad_token_id = boundary_token_id if pad_token_id is None else int(pad_token_id)
        self.buffer: deque[int] = deque()
        self.prov_buffer: deque[tuple[int, int, int]] = deque()
        self.emitted_records = 0
        self.stats: Counter[str] = Counter()

    def append_document(self, token_ids: Sequence[int], sample_id: int, domain_id: int = 0) -> None:
        if not token_ids:
            self.stats["empty_documents"] += 1
            return
        ids = list(token_ids)
        if any(type(t) is not int or not 0 <= t < self.vocab_size for t in ids):
            raise ValueError("token id outside vocabulary")
        self.stats["documents"] += 1
        self.stats["source_tokens"] += len(ids)
        for offset, tok in enumerate(ids):
            self.buffer.append(tok)
            self.prov_buffer.append((int(sample_id), offset, int(domain_id)))
        if ids[-1] != self.boundary_token_id:
            self.buffer.append(self.boundary_token_id)
            self.prov_buffer.append((int(sample_id), len(ids), int(domain_id)))
            self.stats["boundary_appended"] += 1

    def _pop_one_full(self) -> PackedPretrainRecord:
        inputs: list[int] = []
        target_provs: list[tuple[int, int, int]] = []
        # Pop token 0 (input only).
        inputs.append(self.buffer.popleft())
        self.prov_buffer.popleft()
        # Pop tokens 1 .. seq_len-1 (both inputs[1:] and targets[:-1]).
        for _ in range(self.seq_len - 1):
            inputs.append(self.buffer.popleft())
            target_provs.append(self.prov_buffer.popleft())
        # Peek token seq_len (targets[-1]) and keep it in buffer as next record's inputs[0].
        overlap_tok = self.buffer[0]
        overlap_prov = self.prov_buffer[0]
        targets = inputs[1:] + [overlap_tok]
        target_provs.append(overlap_prov)
        self.emitted_records += 1
        self.stats["full_records"] += 1
        self.stats["supervised_tokens"] += self.seq_len
        return PackedPretrainRecord(
            input_ids=inputs,
            targets=targets,
            loss_mask=[1] * self.seq_len,
            valid_targets=self.seq_len,
            is_tail_padded=False,
            provenance=target_provs,
        )

    def take_records(self) -> Iterator[PackedPretrainRecord]:
        while len(self.buffer) >= self.width:
            yield self._pop_one_full()

    def flush_tail(self) -> Optional[PackedPretrainRecord]:
        """Emit one padded short tail record if >= 2 tokens remain, else discard and count."""
        rem = len(self.buffer)
        if rem < 2:
            self.stats["discarded_tail_tokens"] += rem
            self.buffer.clear()
            self.prov_buffer.clear()
            return None
        tokens = list(self.buffer)
        provs = list(self.prov_buffer)
        self.buffer.clear()
        self.prov_buffer.clear()
        valid_pairs = rem - 1
        pad_len = self.seq_len - valid_pairs
        inputs = tokens[:-1] + [self.pad_token_id] * pad_len
        targets = tokens[1:] + [self.pad_token_id] * pad_len
        loss_mask = [1] * valid_pairs + [0] * pad_len
        target_provs = provs[1:] + [(-1, -1, -1)] * pad_len
        self.emitted_records += 1
        self.stats["tail_padded_records"] += 1
        self.stats["tail_pad_tokens"] += pad_len
        self.stats["supervised_tokens"] += valid_pairs
        return PackedPretrainRecord(
            input_ids=inputs,
            targets=targets,
            loss_mask=loss_mask,
            valid_targets=valid_pairs,
            is_tail_padded=True,
            provenance=target_provs,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "seq_len": self.seq_len,
            "vocab_size": self.vocab_size,
            "boundary_token_id": self.boundary_token_id,
            "pad_token_id": self.pad_token_id,
            "buffer": list(self.buffer),
            "prov_buffer": [list(item) for item in self.prov_buffer],
            "emitted_records": self.emitted_records,
            "stats": dict(self.stats),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if (
            state["seq_len"] != self.seq_len
            or state["vocab_size"] != self.vocab_size
            or state["boundary_token_id"] != self.boundary_token_id
        ):
            raise ValueError("packer state_dict configuration mismatch")
        self.pad_token_id = int(state["pad_token_id"])
        self.buffer = deque(int(t) for t in state["buffer"])
        self.prov_buffer = deque((int(a), int(b), int(c)) for a, b, c in state["prov_buffer"])
        self.emitted_records = int(state["emitted_records"])
        self.stats = Counter({str(k): int(v) for k, v in state["stats"].items()})


# Alias clean method name (drop unreachable stub).
OverlapStreamPacker.pop_ready_records = OverlapStreamPacker.take_records  # type: ignore[method-assign]


@dataclass
class EncodedSFTSample:
    """Single full-conversation SFT record with target-aligned supervision mask."""

    input_ids: list[int]
    targets: list[int]
    loss_mask: list[int]
    supervised_tokens: int
    sample_id: int
    domain_id: int


class SFTSampleRenderer:
    """Role-boundary-audited SFT renderer using frozen generation-annotated templates."""

    def __init__(self, tokenizer: Any, max_seq_len: int):
        if max_seq_len < 1:
            raise ValueError("max_seq_len must be positive")
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        template = getattr(tokenizer, "chat_template", None)
        if not isinstance(template, str) or not template:
            raise ValueError("SFT tokenizer must provide a chat_template")
        # Fail closed immediately on unknown unannotated templates.
        self.annotated_template = supervision_chat_template(template)
        self.template_sha256 = sha256_json(self.annotated_template)
        self.pad_token_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )
        if self.pad_token_id is None:
            raise ValueError("SFT tokenizer must define pad_token_id or eos_token_id")

    @property
    def contract(self) -> dict[str, Any]:
        return {
            "renderer_version": RENDERER_VERSION,
            "annotated_template_sha256": self.template_sha256,
            "max_seq_len": self.max_seq_len,
            "pad_token_id": int(self.pad_token_id),
            "reasoning_policy": "final_answer_and_tool_calls_only",
        }

    def render_document(self, doc: Mapping[str, Any]) -> EncodedSFTSample:
        ids, spans = encode_sft_record(self.tokenizer, doc["messages"], doc.get("tools"))
        if len(ids) > self.max_seq_len:
            raise DataContractViolationError(
                f"SFT sample_id={doc.get('sample_id')} exceeds max_seq_len={self.max_seq_len} "
                f"(len={len(ids)}); freeze eligibility table before training"
            )
        if len(ids) < 2:
            raise DataContractViolationError("SFT sequence shorter than 2 tokens")
        input_ids = list(ids[:-1])
        targets = list(ids[1:])
        loss_mask = [0] * len(targets)
        for start, length in spans:
            for pos in range(start, start + length):
                loss_mask[pos] = 1
        sup = sum(loss_mask)
        if sup <= 0:
            raise DataContractViolationError(
                f"SFT sample_id={doc.get('sample_id')} has zero supervised tokens"
            )
        return EncodedSFTSample(
            input_ids=input_ids,
            targets=targets,
            loss_mask=loss_mask,
            supervised_tokens=sup,
            sample_id=int(doc.get("sample_id", -1)),
            domain_id=int(doc.get("domain_id", 0)),
        )


def inspect_token_supervision(
    tokenizer: Any,
    messages: Any,
    tools: Any = None,
) -> list[dict[str, Any]]:
    """Audit helper returning per-target-token supervision rows for template fixtures."""
    norm_messages, norm_tools = prepare_messages(messages, tools)
    ids, spans = encode_sft_record(tokenizer, norm_messages, norm_tools)
    mask = [0] * (len(ids) - 1)
    for start, length in spans:
        for pos in range(start, start + length):
            mask[pos] = 1
    rows = []
    for pos in range(len(ids) - 1):
        target_id = int(ids[pos + 1])
        token_text = tokenizer.decode([target_id], skip_special_tokens=False)
        rows.append({
            "target_pos": pos,
            "input_id": int(ids[pos]),
            "target_id": target_id,
            "target_text": token_text,
            "supervised": int(mask[pos]),
        })
    return rows


def collate_pretrain_batch(records: Sequence[PackedPretrainRecord]) -> dict[str, Any]:
    """Collate packed pretrain records into model tensors plus audit metadata."""
    inputs = torch.tensor([r.input_ids for r in records], dtype=torch.long)
    targets = torch.tensor([r.targets for r in records], dtype=torch.long)
    loss_mask = torch.tensor([r.loss_mask for r in records], dtype=torch.float32)
    domain_counts: Counter[int] = Counter()
    for record in records:
        for mask_bit, prov in zip(record.loss_mask, record.provenance):
            if mask_bit and prov[2] >= 0:
                domain_counts[prov[2]] += 1
    return {
        "input_ids": inputs,
        "targets": targets,
        "loss_mask": loss_mask,
        "supervised_tokens": int(sum(r.valid_targets for r in records)),
        "is_dummy": False,
        "tail_padded_records": int(sum(1 for r in records if r.is_tail_padded)),
        "domain_token_counts": dict(domain_counts),
        "sample_ids": [r.provenance[0][0] for r in records if r.provenance],
    }


def collate_sft_batch(
    samples: Sequence[EncodedSFTSample],
    pad_token_id: int,
    pad_to_len: Optional[int] = None,
) -> dict[str, Any]:
    """Collate independent full-conversation SFT samples with right-padding and mask=0."""
    if not samples:
        raise ValueError("cannot collate empty SFT batch")
    max_len = max(len(s.input_ids) for s in samples)
    if pad_to_len is not None:
        max_len = max(max_len, pad_to_len)
    inputs = torch.full((len(samples), max_len), int(pad_token_id), dtype=torch.long)
    targets = torch.full((len(samples), max_len), int(pad_token_id), dtype=torch.long)
    loss_mask = torch.zeros((len(samples), max_len), dtype=torch.float32)
    domain_counts: Counter[int] = Counter()
    for row_idx, sample in enumerate(samples):
        length = len(sample.input_ids)
        inputs[row_idx, :length] = torch.tensor(sample.input_ids, dtype=torch.long)
        targets[row_idx, :length] = torch.tensor(sample.targets, dtype=torch.long)
        loss_mask[row_idx, :length] = torch.tensor(sample.loss_mask, dtype=torch.float32)
        domain_counts[sample.domain_id] += sample.supervised_tokens
    return {
        "input_ids": inputs,
        "targets": targets,
        "loss_mask": loss_mask,
        "supervised_tokens": int(sum(s.supervised_tokens for s in samples)),
        "is_dummy": False,
        "domain_token_counts": dict(domain_counts),
        "sample_ids": [s.sample_id for s in samples],
    }


def make_zero_supervision_dummy_batch(
    batch_size: int,
    seq_len: int,
    pad_token_id: int,
) -> dict[str, Any]:
    """Construct a graph-connected zero-supervision batch for synchronized DDP EOF."""
    return {
        "input_ids": torch.full((batch_size, seq_len), int(pad_token_id), dtype=torch.long),
        "targets": torch.full((batch_size, seq_len), int(pad_token_id), dtype=torch.long),
        "loss_mask": torch.zeros((batch_size, seq_len), dtype=torch.float32),
        "supervised_tokens": 0,
        "is_dummy": True,
        "domain_token_counts": {},
        "sample_ids": [],
    }
