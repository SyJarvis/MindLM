"""Shared versioned contracts, checksums, tokenizer fingerprints, and backend protocol."""

from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


PIPELINE_VERSION = "1.0.0"
INDEX_SCHEMA_VERSION = 1
NORMALIZER_VERSION = 1
DEDUP_VERSION = 1
SPLIT_VERSION = 1
ELIGIBILITY_VERSION = 1
PERMUTATION_ALGORITHM = "numpy-pcg64-sha256-seed-v1"
CHECKPOINT_FORMAT_VERSION = 1

SPLIT_TRAIN = 0
SPLIT_VALIDATION = 1
SPLIT_TEST = 2
SPLIT_NAMES = {
    SPLIT_TRAIN: "train",
    SPLIT_VALIDATION: "validation",
    SPLIT_TEST: "test",
}


class ContractMismatchError(ValueError):
    """Raised when strict resume or data verification detects a contract mismatch."""


class DataContractViolationError(ValueError):
    """Raised when runtime reading detects a record violating its frozen prep contract."""


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize JSON deterministically for hashing and contract comparison."""
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(payload: Any) -> str:
    return sha256_bytes(canonical_json_bytes(payload))


def sha256_file(path: os.PathLike[str] | str, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            block = stream.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha256_uint64_tag(data: bytes) -> int:
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big", signed=False)


def derive_seed_uint64(*parts: Any) -> int:
    """Derive a deterministic 64-bit unsigned seed from typed components."""
    payload = canonical_json_bytes(list(parts))
    return sha256_uint64_tag(payload)


def write_json_atomic(path: os.PathLike[str] | str, payload: Any) -> Path:
    """Write formatted JSON atomically with fsync."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.tmp"
    encoded = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    try:
        with tmp.open("wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()
    return target


def fsync_directory(directory: os.PathLike[str] | str) -> None:
    """Flush directory metadata to disk where supported by the OS."""
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    fd = os.open(str(directory), flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fingerprint_tokenizer(tokenizer: Any, tokenizer_path: Optional[os.PathLike[str] | str] = None) -> dict[str, Any]:
    """Capture a reproducible identity for any HuggingFace or fixture tokenizer."""
    vocab = tokenizer.get_vocab()
    vocab_hash = sha256_json(sorted(vocab.items(), key=lambda kv: (kv[1], kv[0])))
    chat_template = getattr(tokenizer, "chat_template", None)
    template_sha256 = sha256_bytes(chat_template.encode("utf-8")) if isinstance(chat_template, str) else None
    files: dict[str, str] = {}
    if tokenizer_path is not None:
        base = Path(tokenizer_path)
        if base.is_dir():
            for name in sorted(os.listdir(base)):
                candidate = base / name
                if candidate.is_file() and name.endswith((".json", ".txt", ".model", ".tiktoken")):
                    files[name] = sha256_file(candidate)
    special_tokens = {
        "bos_token": getattr(tokenizer, "bos_token", None),
        "eos_token": getattr(tokenizer, "eos_token", None),
        "pad_token": getattr(tokenizer, "pad_token", None),
        "unk_token": getattr(tokenizer, "unk_token", None),
        "all_special_tokens": list(getattr(tokenizer, "all_special_tokens", [])),
    }
    return {
        "class_name": type(tokenizer).__name__,
        "vocab_size": len(tokenizer),
        "vocab_sha256": vocab_hash,
        "chat_template_sha256": template_sha256,
        "special_tokens": special_tokens,
        "files": files,
    }


def diff_contracts(expected: Mapping[str, Any], actual: Mapping[str, Any], prefix: str = "") -> list[str]:
    """Return human-readable mismatch paths between two contract mappings."""
    mismatches: list[str] = []
    expected_keys = set(expected.keys())
    actual_keys = set(actual.keys())
    for key in sorted(expected_keys - actual_keys):
        mismatches.append(f"missing key {prefix}{key}")
    for key in sorted(actual_keys - expected_keys):
        mismatches.append(f"unexpected key {prefix}{key}")
    for key in sorted(expected_keys & actual_keys):
        left = expected[key]
        right = actual[key]
        path = f"{prefix}{key}"
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            mismatches.extend(diff_contracts(left, right, prefix=f"{path}."))
        elif left != right:
            mismatches.append(f"{path}: expected={left!r}, actual={right!r}")
    return mismatches


def validate_contract(expected: Mapping[str, Any], actual: Mapping[str, Any], label: str = "training") -> None:
    """Raise ContractMismatchError when two contract dicts differ."""
    mismatches = diff_contracts(expected, actual)
    if mismatches:
        detail = "; ".join(mismatches[:10])
        if len(mismatches) > 10:
            detail += f"; ... ({len(mismatches)} total mismatches)"
        raise ContractMismatchError(f"{label} contract mismatch: {detail}")


class DocumentBackend(ABC):
    """Pluggable storage backend for document-level indexed training corpora.

    Phase 1 implements ``JsonlIndexedBackend`` (immutable multi-shard JSONL +
    mmap byte-offset index). Phase 2 will add ``TokenIndexedBackend`` (document-
    level uint32 token store built directly from Parquet or JSONL) using this
    exact interface so upper sampler/packer/trainer layers remain unchanged.
    """

    @property
    @abstractmethod
    def backend_type(self) -> str:
        """Identifier such as 'jsonl_indexed' or 'token_indexed'."""

    @property
    @abstractmethod
    def num_records(self) -> int:
        """Total indexed unique records across all splits."""

    @property
    @abstractmethod
    def contract(self) -> dict[str, Any]:
        """Frozen manifest/index hashes identifying this backend's data."""

    @abstractmethod
    def get_record_meta(self, index_pos: int) -> dict[str, Any]:
        """Return immutable metadata (sample_id, group_id, source_id, domain_id, split)."""

    @abstractmethod
    def read_document(self, index_pos: int) -> dict[str, Any]:
        """Read and validate one normalized document/conversation record."""

    @property
    def provides_tokens(self) -> bool:
        """Return True if this backend already stores pre-tokenized document sequences."""
        return False

    def read_tokens(self, index_pos: int) -> tuple[list[int], int, int]:
        """Optional fast path returning ``(token_ids, sample_id, domain_id)``."""
        raise NotImplementedError(f"{type(self).__name__} does not store pre-tokenized documents")

    @abstractmethod
    def get_split_ids(self, split_name: str) -> Sequence[int]:
        """Return frozen logical index positions for train/validation/test."""

    def close(self) -> None:
        """Release open file descriptors or mmap handles."""

    def __enter__(self) -> "DocumentBackend":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
