"""Immutable multi-shard JSONL PREP: validation, normalization, bucketed dedup,
grouped stratified splitting, compact mmap indexing, and tokenizer eligibility.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
from typing import Any, Mapping, Optional, Sequence
import unicodedata

import numpy as np

from data_process.sft_stream import (
    EmptyAssistantAnswerError,
    RENDERER_VERSION,
    ToolsParseError,
    UnknownToolCallError,
    encode_sft_record,
    prepare_messages,
)
from pipeline.contracts import (
    DEDUP_VERSION,
    ELIGIBILITY_VERSION,
    INDEX_SCHEMA_VERSION,
    NORMALIZER_VERSION,
    PIPELINE_VERSION,
    SPLIT_NAMES,
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VALIDATION,
    SPLIT_VERSION,
    canonical_json_bytes,
    fingerprint_tokenizer,
    sha256_file,
    sha256_json,
    write_json_atomic,
)


# Compact fixed-size bucket record for out-of-core exact deduplication:
# content_hi(Q), content_lo(Q), source_order(I), file_id(I), line_number(Q),
# byte_offset(Q), byte_length(I), source_id(H), domain_id(H), group_id(Q), sample_id(Q)
_BUCKET_STRUCT = struct.Struct("<QQIIQQIHHQQ")

# Control characters removed during normalization (keeps \t=0x09 and \n=0x0a).
_STRIP_CTRL_TABLE = {
    code: None
    for code in list(range(0x00, 0x20)) + [0x7F]
    if code not in (0x09, 0x0A, 0x0D)
}

ELIGIBLE_OK = 0
REJECT_OVERLONG = 1
REJECT_ZERO_SUPERVISION = 2
REJECT_RENDER_ERROR = 3
REJECT_REASON_NAMES = {
    ELIGIBLE_OK: "ok",
    REJECT_OVERLONG: "overlong",
    REJECT_ZERO_SUPERVISION: "zero_supervision",
    REJECT_RENDER_ERROR: "render_error",
}


@dataclass(frozen=True)
class SourceSpec:
    """Metadata for one immutable raw JSONL input shard."""

    path: str
    source_name: str
    domain: str = "default"
    license_name: str = "unspecified"
    collection_version: str = "unspecified"


@dataclass(frozen=True)
class PrepConfig:
    """Frozen parameters governing PREP normalization, dedup, and splitting."""

    task: str = "pretrain"  # "pretrain" or "sft"
    split_seed: int = 1337
    val_ppm: int = 5000
    test_ppm: int = 5000
    validation_max_records: Optional[int] = None
    min_validation_per_domain: int = 0
    group_prefix_chars: Optional[int] = None  # None -> exact normalized content/conversation group
    num_buckets: int = 32
    num_workers: int = 1
    preserve_provenance: bool = True
    code_version: str = PIPELINE_VERSION

    def validate(self) -> None:
        if self.task not in ("pretrain", "sft"):
            raise ValueError(f"unsupported task: {self.task!r}")
        if not isinstance(self.split_seed, int) or isinstance(self.split_seed, bool):
            raise ValueError("split_seed must be an integer")
        if not (0 <= self.val_ppm < 1_000_000 and 0 <= self.test_ppm < 1_000_000):
            raise ValueError("val_ppm and test_ppm must be in [0, 1_000_000)")
        if self.val_ppm + self.test_ppm >= 1_000_000:
            raise ValueError("val_ppm + test_ppm must leave room for train split")
        if self.validation_max_records is not None and self.validation_max_records < 1:
            raise ValueError("validation_max_records must be positive or None")
        if self.min_validation_per_domain < 0:
            raise ValueError("min_validation_per_domain must be non-negative")
        if self.group_prefix_chars is not None and self.group_prefix_chars < 1:
            raise ValueError("group_prefix_chars must be positive or None")
        if self.num_buckets < 1 or self.num_buckets > 4096:
            raise ValueError("num_buckets must be in [1, 4096]")
        if self.num_workers < 1:
            raise ValueError("num_workers must be >= 1")


def normalize_text(text: str) -> str:
    """Normalize line endings, strip illegal control chars, preserve indentation, apply NFC."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    unified = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = unified.translate(_STRIP_CTRL_TABLE)
    return unicodedata.normalize("NFC", cleaned)


def parse_and_validate_pretrain_row(
    raw_bytes: bytes,
    default_source: str,
    default_domain: str,
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Parse and normalize a raw pretrain JSONL line. Returns (record, reject_reason)."""
    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return None, "invalid_utf8"
    if not decoded.strip():
        return None, "blank_line"
    try:
        obj = json.loads(decoded)
    except json.JSONDecodeError:
        return None, "invalid_json"
    if not isinstance(obj, dict):
        return None, "not_json_object"
    text = obj.get("text")
    if not isinstance(text, str):
        return None, "missing_or_non_string_text"
    normalized = normalize_text(text)
    if not normalized.strip():
        return None, "empty_text"
    source = obj.get("source")
    if not isinstance(source, str) or not source.strip():
        source = default_source
    domain = obj.get("domain")
    if not isinstance(domain, str) or not domain.strip():
        domain = default_domain
    explicit_group = obj.get("group_id")
    return {
        "text": normalized,
        "source": source.strip(),
        "domain": domain.strip(),
        "explicit_group": str(explicit_group) if explicit_group is not None else None,
    }, None


def parse_and_validate_sft_row(
    raw_bytes: bytes,
    default_source: str,
    default_domain: str,
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Parse and normalize a raw SFT JSONL line. Returns (record, reject_reason)."""
    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return None, "invalid_utf8"
    if not decoded.strip():
        return None, "blank_line"
    try:
        obj = json.loads(decoded)
    except json.JSONDecodeError:
        return None, "invalid_json"
    if not isinstance(obj, dict):
        return None, "not_json_object"
    raw_messages = obj.get("messages") if "messages" in obj else obj.get("conversations")
    if raw_messages is None:
        return None, "missing_messages"
    try:
        messages, tools = prepare_messages(raw_messages, obj.get("tools"))
    except ToolsParseError:
        return None, "invalid_tools_schema"
    except UnknownToolCallError:
        return None, "unknown_tool_call"
    except (ValueError, TypeError, json.JSONDecodeError):
        return None, "invalid_messages_schema"

    normalized_messages = []
    has_assistant_target = False
    for message in messages:
        updated = dict(message)
        updated["content"] = normalize_text(updated["content"])
        if updated["role"] == "assistant" and (updated["content"].strip() or updated.get("tool_calls")):
            has_assistant_target = True
        normalized_messages.append(updated)
    if not has_assistant_target:
        return None, "empty_assistant_answer"

    source = obj.get("source")
    if not isinstance(source, str) or not source.strip():
        source = default_source
    domain = obj.get("domain")
    if not isinstance(domain, str) or not domain.strip():
        domain = default_domain
    explicit_group = obj.get("group_id")
    return {
        "messages": normalized_messages,
        "tools": tools,
        "source": source.strip(),
        "domain": domain.strip(),
        "explicit_group": str(explicit_group) if explicit_group is not None else None,
    }, None


def compute_sample_id(file_sha256: str, line_number: int) -> int:
    """Stable 64-bit sample identity derived from raw file digest + 1-based line number."""
    payload = f"sample/v{INDEX_SCHEMA_VERSION}/{file_sha256}/{line_number}".encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


def compute_pretrain_hashes(record: Mapping[str, Any], group_prefix_chars: Optional[int]) -> tuple[bytes, int]:
    """Return (16-byte content hash, uint64 group_id)."""
    text = record["text"]
    content_digest = hashlib.sha256(text.encode("utf-8")).digest()
    if record.get("explicit_group") is not None:
        group_src = f"explicit/{record['explicit_group']}".encode("utf-8")
    elif group_prefix_chars is not None:
        prefix = " ".join(text.split())[:group_prefix_chars]
        group_src = f"prefix/{group_prefix_chars}/{prefix}".encode("utf-8")
    else:
        group_src = content_digest
    group_id = int.from_bytes(hashlib.sha256(group_src).digest()[:8], "big", signed=False)
    return content_digest[:16], group_id


def compute_sft_hashes(record: Mapping[str, Any]) -> tuple[bytes, int]:
    """Return (16-byte normalized conversation hash, uint64 group_id)."""
    canonical = canonical_json_bytes([record["messages"], record["tools"]])
    content_digest = hashlib.sha256(canonical).digest()
    if record.get("explicit_group") is not None:
        group_src = f"explicit/{record['explicit_group']}".encode("utf-8")
    else:
        group_src = content_digest
    group_id = int.from_bytes(hashlib.sha256(group_src).digest()[:8], "big", signed=False)
    return content_digest[:16], group_id


def assign_group_split(group_id: int, split_seed: int, val_ppm: int, test_ppm: int) -> int:
    """Deterministic split assignment strictly from (group_id, split_seed).

    Independent of world_size, rank, worker count, epoch, and input file order.
    """
    payload = f"split/v{SPLIT_VERSION}/{split_seed}/{group_id}".encode("ascii")
    bucket = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False) % 1_000_000
    if bucket < test_ppm:
        return SPLIT_TEST
    if bucket < test_ppm + val_ppm:
        return SPLIT_VALIDATION
    return SPLIT_TRAIN


def _scan_one_shard(args: tuple[Any, ...]) -> dict[str, Any]:
    """Worker routine scanning one immutable JSONL shard into bucket temp files."""
    (
        file_id,
        source_order,
        source_spec,
        task,
        group_prefix_chars,
        num_buckets,
        bucket_dir,
        initial_source_id,
    ) = args
    path = Path(source_spec.path)
    file_size = path.stat().st_size
    file_digest = hashlib.sha256()

    reject_counts: Counter[str] = Counter()
    domain_names: list[str] = []
    domain_to_local: dict[str, int] = {}

    def get_local_domain(name: str) -> int:
        idx = domain_to_local.get(name)
        if idx is None:
            idx = len(domain_names)
            domain_names.append(name)
            domain_to_local[name] = idx
        return idx

    # First pass computes sha256 simultaneously while scanning offsets.
    # Because sample_id needs file_sha256, we store raw tuples in memory only
    # per-line until hashing finishes? For huge files (>100GB) we compute sha256
    # in streaming chunks first, then scan offsets cleanly in one pass without
    # buffering lines in RAM.
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(4 * 1024 * 1024)
            if not chunk:
                break
            file_digest.update(chunk)
    file_sha = file_digest.hexdigest()

    bucket_paths = [Path(bucket_dir) / f"shard_{file_id:05d}_b_{b:04d}.bin" for b in range(num_buckets)]
    handles = [bp.open("wb", buffering=256 * 1024) for bp in bucket_paths]
    raw_rows = 0
    valid_rows = 0
    byte_offset = 0
    try:
        with path.open("rb", buffering=4 * 1024 * 1024) as stream:
            for line_number, raw in enumerate(stream, 1):
                raw_len = len(raw)
                raw_rows += 1
                if task == "pretrain":
                    parsed, reject = parse_and_validate_pretrain_row(
                        raw, source_spec.source_name, source_spec.domain
                    )
                else:
                    parsed, reject = parse_and_validate_sft_row(
                        raw, source_spec.source_name, source_spec.domain
                    )
                if reject is not None or parsed is None:
                    reject_counts[reject or "unknown"] += 1
                    byte_offset += raw_len
                    continue

                if task == "pretrain":
                    content16, group_id = compute_pretrain_hashes(parsed, group_prefix_chars)
                else:
                    content16, group_id = compute_sft_hashes(parsed)
                sample_id = compute_sample_id(file_sha, line_number)
                content_hi = int.from_bytes(content16[:8], "big", signed=False)
                content_lo = int.from_bytes(content16[8:16], "big", signed=False)
                local_domain_id = get_local_domain(parsed["domain"])
                if raw_len >= 2**32:
                    raise ValueError(f"{path}: line {line_number} exceeds uint32 byte_length")

                bucket_idx = content_hi % num_buckets
                handles[bucket_idx].write(
                    _BUCKET_STRUCT.pack(
                        content_hi,
                        content_lo,
                        source_order,
                        file_id,
                        line_number,
                        byte_offset,
                        raw_len,
                        initial_source_id,
                        local_domain_id,
                        group_id,
                        sample_id,
                    )
                )
                valid_rows += 1
                byte_offset += raw_len
    finally:
        for handle in handles:
            handle.close()

    return {
        "file_id": file_id,
        "source_order": source_order,
        "path": str(path),
        "resolved_path": str(path.resolve()),
        "source_name": source_spec.source_name,
        "default_domain": source_spec.domain,
        "license": source_spec.license_name,
        "collection_version": source_spec.collection_version,
        "sha256": file_sha,
        "size_bytes": file_size,
        "raw_rows": raw_rows,
        "valid_rows": valid_rows,
        "reject_counts": dict(reject_counts),
        "local_domains": domain_names,
    }


def _select_stratified_validation_ids(
    val_positions: np.ndarray,
    domain_ids: np.ndarray,
    group_ids: np.ndarray,
    sample_ids: np.ndarray,
    domain_names: list[str],
    split_seed: int,
    max_records: Optional[int],
    min_per_domain: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministically select bounded stratified validation IDs without duplicating small domains."""
    by_domain: dict[int, list[int]] = defaultdict(list)
    for pos in val_positions.tolist():
        by_domain[int(domain_ids[pos])].append(pos)

    # Order candidates inside each domain by seeded hash of (group_id, sample_id).
    ordered_by_domain: dict[int, list[int]] = {}
    for dom_id, positions in by_domain.items():
        def sort_key(pos: int) -> tuple[int, int]:
            payload = f"valsel/v{SPLIT_VERSION}/{split_seed}/{int(group_ids[pos])}/{int(sample_ids[pos])}".encode("ascii")
            return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False), int(sample_ids[pos])
        ordered_by_domain[dom_id] = sorted(positions, key=sort_key)

    total_available = len(val_positions)
    if max_records is None or total_available <= max_records:
        selected = np.sort(val_positions).astype(np.uint64)
        per_domain_report = {}
        for dom_id, name in enumerate(domain_names):
            avail = len(by_domain.get(dom_id, []))
            per_domain_report[name] = {
                "available": avail,
                "selected": avail,
                "shortfall": max(0, min_per_domain - avail),
            }
        return selected, {
            "bounded": max_records is not None,
            "capacity": max_records,
            "min_per_domain": min_per_domain,
            "total_available": total_available,
            "total_selected": int(len(selected)),
            "per_domain": per_domain_report,
        }

    # Allocate minimum coverage first (capped at each domain's real availability; never duplicate).
    active_domains = sorted(ordered_by_domain.keys())
    quotas: dict[int, int] = {dom_id: 0 for dom_id in active_domains}
    remaining = max_records
    if min_per_domain > 0:
        for dom_id in active_domains:
            take = min(len(ordered_by_domain[dom_id]), min_per_domain, remaining)
            quotas[dom_id] = take
            remaining -= take
            if remaining == 0:
                break

    # Distribute remaining budget proportionally to leftover capacity with deterministic remainder tie-break.
    while remaining > 0:
        leftover = {dom_id: len(ordered_by_domain[dom_id]) - quotas[dom_id] for dom_id in active_domains}
        total_leftover = sum(leftover.values())
        if total_leftover == 0:
            break
        added = 0
        remainders = []
        for dom_id in active_domains:
            cap = leftover[dom_id]
            if cap == 0:
                continue
            exact = remaining * cap / total_leftover
            whole = min(cap, int(exact))
            quotas[dom_id] += whole
            added += whole
            remainders.append((exact - whole, -dom_id, dom_id))
        remaining -= added
        if remaining > 0:
            remainders.sort(reverse=True)
            for _frac, _neg_id, dom_id in remainders:
                if remaining == 0:
                    break
                if quotas[dom_id] < len(ordered_by_domain[dom_id]):
                    quotas[dom_id] += 1
                    remaining -= 1

    chosen: list[int] = []
    per_domain_report = {}
    for dom_id, name in enumerate(domain_names):
        avail = len(ordered_by_domain.get(dom_id, []))
        sel_count = quotas.get(dom_id, 0)
        if sel_count > 0:
            chosen.extend(ordered_by_domain[dom_id][:sel_count])
        per_domain_report[name] = {
            "available": avail,
            "selected": sel_count,
            "shortfall": max(0, min_per_domain - sel_count),
        }
    selected = np.sort(np.asarray(chosen, dtype=np.uint64))
    return selected, {
        "bounded": True,
        "capacity": max_records,
        "min_per_domain": min_per_domain,
        "total_available": total_available,
        "total_selected": int(len(selected)),
        "per_domain": per_domain_report,
    }


def _save_npy_atomic(path: Path, array: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        with tmp.open("wb") as stream:
            np.save(stream, array, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return sha256_file(path)


def prepare_jsonl_index(
    sources: Sequence[SourceSpec],
    out_dir: os.PathLike[str] | str,
    config: Optional[PrepConfig] = None,
    group_overrides: Optional[Mapping[int, int]] = None,
) -> dict[str, Any]:
    """Run PREP over immutable JSONL shards and emit mmap index + manifests."""
    cfg = config or PrepConfig()
    cfg.validate()
    if not sources:
        raise ValueError("at least one SourceSpec is required")

    for spec in sources:
        if not Path(spec.path).is_file():
            raise FileNotFoundError(spec.path)

    output = Path(out_dir)
    index_dir = output / "index"
    splits_dir = output / "splits"
    index_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    # Assign deterministic source IDs in declaration order.
    source_names: list[str] = []
    source_name_to_id: dict[str, int] = {}
    for spec in sources:
        if spec.source_name not in source_name_to_id:
            source_name_to_id[spec.source_name] = len(source_names)
            source_names.append(spec.source_name)

    with tempfile.TemporaryDirectory(prefix="mindlm-prep-buckets-", dir=output) as bucket_dir:
        tasks = [
            (
                file_id,
                file_id,  # deterministic source_order matches input declaration order
                spec,
                cfg.task,
                cfg.group_prefix_chars,
                cfg.num_buckets,
                bucket_dir,
                source_name_to_id[spec.source_name],
            )
            for file_id, spec in enumerate(sources)
        ]

        if cfg.num_workers > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=min(cfg.num_workers, len(tasks))) as pool:
                shard_results = list(pool.map(_scan_one_shard, tasks))
        else:
            shard_results = [_scan_one_shard(item) for item in tasks]

        # Build canonical global domain table deterministically across shards.
        domain_set = set()
        for shard in shard_results:
            domain_set.update(shard["local_domains"])
        domain_names = sorted(domain_set)
        global_domain_to_id = {name: idx for idx, name in enumerate(domain_names)}
        shard_domain_remap: dict[int, list[int]] = {
            shard["file_id"]: [global_domain_to_id[name] for name in shard["local_domains"]]
            for shard in shard_results
        }

        # Out-of-core exact dedup bucket by bucket.
        kept_rows: list[tuple[int, int, int, int, int, int, int, int, int]] = []
        dedup_dropped = 0
        provenance_path = output / "dedup_provenance.jsonl"
        prov_stream = provenance_path.open("w", encoding="utf-8") if cfg.preserve_provenance else None
        try:
            for bucket_idx in range(cfg.num_buckets):
                entries = []
                for shard in shard_results:
                    file_id = shard["file_id"]
                    bpath = Path(bucket_dir) / f"shard_{file_id:05d}_b_{bucket_idx:04d}.bin"
                    raw_bin = bpath.read_bytes()
                    if not raw_bin:
                        continue
                    remap = shard_domain_remap[file_id]
                    for unpacked in _BUCKET_STRUCT.iter_unpack(raw_bin):
                        (
                            c_hi, c_lo, src_order, fid, line_no,
                            offset, length, src_id, local_dom, group_id, sample_id,
                        ) = unpacked
                        global_dom = remap[local_dom]
                        entries.append((
                            c_hi, c_lo, src_order, fid, line_no,
                            offset, length, src_id, global_dom, group_id, sample_id,
                        ))
                if not entries:
                    continue
                # Sort by content hash then deterministic declaration precedence.
                entries.sort(key=lambda row: (row[0], row[1], row[2], row[3], row[4]))
                last_key: Optional[tuple[int, int]] = None
                rep_sample_id = 0
                dup_group: list[dict[str, int]] = []

                def flush_prov() -> None:
                    if prov_stream is not None and dup_group:
                        prov_stream.write(json.dumps({
                            "representative_sample_id": rep_sample_id,
                            "duplicates": dup_group,
                        }, sort_keys=True) + "\n")

                for row in entries:
                    (
                        c_hi, c_lo, src_order, fid, line_no,
                        offset, length, src_id, dom_id, group_id, sample_id,
                    ) = row
                    key = (c_hi, c_lo)
                    if key == last_key:
                        dedup_dropped += 1
                        if prov_stream is not None:
                            dup_group.append({
                                "sample_id": sample_id,
                                "file_id": fid,
                                "line_number": line_no,
                                "source_id": src_id,
                                "domain_id": dom_id,
                            })
                        continue
                    flush_prov()
                    last_key = key
                    rep_sample_id = sample_id
                    dup_group = []
                    if group_overrides is not None and sample_id in group_overrides:
                        group_id = int(group_overrides[sample_id])
                    kept_rows.append((
                        src_order, fid, line_no, offset, length, src_id, dom_id, group_id, sample_id,
                    ))
                flush_prov()
        finally:
            if prov_stream is not None:
                prov_stream.flush()
                os.fsync(prov_stream.fileno())
                prov_stream.close()

    # Canonical index order: deterministic by (source_order, file_id, line_number).
    kept_rows.sort(key=lambda r: (r[0], r[1], r[2]))
    n_unique = len(kept_rows)

    file_id_arr = np.empty(n_unique, dtype=np.uint32)
    byte_offset_arr = np.empty(n_unique, dtype=np.uint64)
    byte_length_arr = np.empty(n_unique, dtype=np.uint32)
    line_number_arr = np.empty(n_unique, dtype=np.uint64)
    source_id_arr = np.empty(n_unique, dtype=np.uint16)
    domain_id_arr = np.empty(n_unique, dtype=np.uint16)
    group_id_arr = np.empty(n_unique, dtype=np.uint64)
    sample_id_arr = np.empty(n_unique, dtype=np.uint64)
    split_arr = np.empty(n_unique, dtype=np.uint8)

    for idx, row in enumerate(kept_rows):
        _src_order, fid, line_no, offset, length, src_id, dom_id, group_id, sample_id = row
        file_id_arr[idx] = fid
        line_number_arr[idx] = line_no
        byte_offset_arr[idx] = offset
        byte_length_arr[idx] = length
        source_id_arr[idx] = src_id
        domain_id_arr[idx] = dom_id
        group_id_arr[idx] = group_id
        sample_id_arr[idx] = sample_id
        split_arr[idx] = assign_group_split(group_id, cfg.split_seed, cfg.val_ppm, cfg.test_ppm)

    train_ids = np.flatnonzero(split_arr == SPLIT_TRAIN).astype(np.uint64)
    val_pool_ids = np.flatnonzero(split_arr == SPLIT_VALIDATION).astype(np.uint64)
    test_ids = np.flatnonzero(split_arr == SPLIT_TEST).astype(np.uint64)

    # Verify strict group isolation across splits.
    train_groups = set(group_id_arr[train_ids].tolist())
    val_groups = set(group_id_arr[val_pool_ids].tolist())
    test_groups = set(group_id_arr[test_ids].tolist())
    if (train_groups & val_groups) or (train_groups & test_groups) or (val_groups & test_groups):
        raise RuntimeError("split group isolation violated")

    selected_val_ids, val_selection_report = _select_stratified_validation_ids(
        val_positions=val_pool_ids,
        domain_ids=domain_id_arr,
        group_ids=group_id_arr,
        sample_ids=sample_id_arr,
        domain_names=domain_names,
        split_seed=cfg.split_seed,
        max_records=cfg.validation_max_records,
        min_per_domain=cfg.min_validation_per_domain,
    )

    # Persist compact binary mmap arrays.
    artifact_hashes: dict[str, str] = {}
    arrays_to_save = {
        "index/file_id.npy": file_id_arr,
        "index/byte_offset.npy": byte_offset_arr,
        "index/byte_length.npy": byte_length_arr,
        "index/line_number.npy": line_number_arr,
        "index/source_id.npy": source_id_arr,
        "index/domain_id.npy": domain_id_arr,
        "index/group_id.npy": group_id_arr,
        "index/sample_id.npy": sample_id_arr,
        "index/split.npy": split_arr,
        "splits/train_ids.npy": train_ids,
        "splits/validation_pool_ids.npy": val_pool_ids,
        "splits/validation_ids.npy": selected_val_ids,
        "splits/test_ids.npy": test_ids,
    }
    for rel_path, array in arrays_to_save.items():
        artifact_hashes[rel_path] = _save_npy_atomic(output / rel_path, array)
    if cfg.preserve_provenance and provenance_path.exists():
        artifact_hashes["dedup_provenance.jsonl"] = sha256_file(provenance_path)

    # Aggregate accounting & verify conservation.
    total_raw = sum(s["raw_rows"] for s in shard_results)
    total_valid = sum(s["valid_rows"] for s in shard_results)
    reject_totals: Counter[str] = Counter()
    for shard in shard_results:
        reject_totals.update(shard["reject_counts"])
    total_rejected = sum(reject_totals.values())
    if total_raw != total_rejected + total_valid:
        raise RuntimeError(f"row conservation failed: raw={total_raw} != rejected={total_rejected} + valid={total_valid}")
    if total_valid != dedup_dropped + n_unique:
        raise RuntimeError(f"dedup conservation failed: valid={total_valid} != dropped={dedup_dropped} + unique={n_unique}")
    if n_unique != len(train_ids) + len(val_pool_ids) + len(test_ids):
        raise RuntimeError("split conservation failed")

    # Domain distribution summary per split.
    domain_summary: dict[str, dict[str, Any]] = {}
    for dom_id, name in enumerate(domain_names):
        mask = domain_id_arr == dom_id
        dom_lengths = byte_length_arr[mask]
        domain_summary[name] = {
            "total": int(mask.sum()),
            "train": int((mask & (split_arr == SPLIT_TRAIN)).sum()),
            "validation_pool": int((mask & (split_arr == SPLIT_VALIDATION)).sum()),
            "test": int((mask & (split_arr == SPLIT_TEST)).sum()),
            "mean_bytes": float(dom_lengths.mean()) if dom_lengths.size else 0.0,
            "p95_bytes": float(np.percentile(dom_lengths, 95)) if dom_lengths.size else 0.0,
        }

    split_report = {
        "split_version": SPLIT_VERSION,
        "split_seed": cfg.split_seed,
        "val_ppm": cfg.val_ppm,
        "test_ppm": cfg.test_ppm,
        "group_counts": {
            "train": len(train_groups),
            "validation_pool": len(val_groups),
            "test": len(test_groups),
            "cross_split_overlap": 0,
        },
        "validation_selection": val_selection_report,
        "domain_summary": domain_summary,
    }
    write_json_atomic(output / "split_report.json", split_report)
    artifact_hashes["split_report.json"] = sha256_file(output / "split_report.json")

    manifest = {
        "pipeline_version": PIPELINE_VERSION,
        "code_version": cfg.code_version,
        "index_schema_version": INDEX_SCHEMA_VERSION,
        "normalizer_version": NORMALIZER_VERSION,
        "dedup_version": DEDUP_VERSION,
        "split_version": SPLIT_VERSION,
        "task": cfg.task,
        "backend_type": "jsonl_indexed",
        "config": {
            "split_seed": cfg.split_seed,
            "val_ppm": cfg.val_ppm,
            "test_ppm": cfg.test_ppm,
            "validation_max_records": cfg.validation_max_records,
            "min_validation_per_domain": cfg.min_validation_per_domain,
            "group_prefix_chars": cfg.group_prefix_chars,
            "num_buckets": cfg.num_buckets,
            "preserve_provenance": cfg.preserve_provenance,
        },
        "sources": [
            {
                "file_id": s["file_id"],
                "source_order": s["source_order"],
                "source_id": source_name_to_id[s["source_name"]],
                "source_name": s["source_name"],
                "default_domain": s["default_domain"],
                "license": s["license"],
                "collection_version": s["collection_version"],
                "path": s["path"],
                "resolved_path": s["resolved_path"],
                "sha256": s["sha256"],
                "size_bytes": s["size_bytes"],
                "raw_rows": s["raw_rows"],
                "valid_rows": s["valid_rows"],
                "reject_counts": s["reject_counts"],
            }
            for s in shard_results
        ],
        "source_names": source_names,
        "domain_names": domain_names,
        "counts": {
            "raw_rows": total_raw,
            "rejected_rows": total_rejected,
            "reject_reasons": dict(reject_totals),
            "valid_rows": total_valid,
            "dedup_dropped": dedup_dropped,
            "unique_records": n_unique,
            "train": int(len(train_ids)),
            "validation_pool": int(len(val_pool_ids)),
            "validation_selected": int(len(selected_val_ids)),
            "test": int(len(test_ids)),
        },
        "artifacts": artifact_hashes,
    }
    write_json_atomic(output / "manifest.json", manifest)
    return manifest


def build_eligibility_table(
    index_dir: os.PathLike[str] | str,
    tokenizer: Any,
    max_seq_len: int,
    tokenizer_path: Optional[os.PathLike[str] | str] = None,
    out_dir: Optional[os.PathLike[str] | str] = None,
    boundary_token: Optional[str] = None,
) -> dict[str, Any]:
    """Scan an indexed dataset against a frozen tokenizer and emit eligibility tables.

    For SFT, drops overlong conversations whole and freezes exact eligible IDs
    and supervised token counts per split/domain. For pretrain, records exact
    tokenized document lengths without truncating documents.
    """
    if max_seq_len < 1:
        raise ValueError("max_seq_len must be positive")
    base = Path(index_dir)
    manifest_path = base / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = sha256_file(manifest_path)
    task = manifest["task"]

    from data_process.pretrain_stream import resolve_boundary_token
    from pipeline.backends import JsonlIndexedBackend

    boundary_tok_str, boundary_tok_id = resolve_boundary_token(tokenizer, boundary_token)
    tok_fp = fingerprint_tokenizer(tokenizer, tokenizer_path)

    elig_dir = Path(out_dir) if out_dir is not None else base / "eligibility"
    elig_dir.mkdir(parents=True, exist_ok=True)

    with JsonlIndexedBackend(base) as backend:
        n = backend.num_records
        eligible = np.zeros(n, dtype=np.uint8)
        token_length = np.zeros(n, dtype=np.uint32)
        supervised_tokens = np.zeros(n, dtype=np.uint32)
        reject_reason = np.zeros(n, dtype=np.uint8)
        reason_counts: Counter[str] = Counter()

        for pos in range(n):
            doc = backend.read_document(pos)
            if task == "sft":
                try:
                    ids, spans = encode_sft_record(tokenizer, doc["messages"], doc["tools"])
                except EmptyAssistantAnswerError:
                    reject_reason[pos] = REJECT_ZERO_SUPERVISION
                    reason_counts["zero_supervision"] += 1
                    continue
                except Exception:
                    reject_reason[pos] = REJECT_RENDER_ERROR
                    reason_counts["render_error"] += 1
                    continue
                tok_len = len(ids)
                sup_len = sum(span[1] for span in spans)
                token_length[pos] = tok_len
                supervised_tokens[pos] = sup_len
                if tok_len > max_seq_len:
                    reject_reason[pos] = REJECT_OVERLONG
                    reason_counts["overlong"] += 1
                elif sup_len == 0:
                    reject_reason[pos] = REJECT_ZERO_SUPERVISION
                    reason_counts["zero_supervision"] += 1
                else:
                    eligible[pos] = 1
                    reject_reason[pos] = ELIGIBLE_OK
                    reason_counts["ok"] += 1
            else:
                ids = tokenizer(doc["text"], add_special_tokens=False)["input_ids"]
                if not ids:
                    reject_reason[pos] = REJECT_ZERO_SUPERVISION
                    reason_counts["zero_supervision"] += 1
                    continue
                tok_len = len(ids) + (0 if ids[-1] == boundary_tok_id else 1)
                token_length[pos] = tok_len
                supervised_tokens[pos] = tok_len
                eligible[pos] = 1
                reject_reason[pos] = ELIGIBLE_OK
                reason_counts["ok"] += 1

        domain_ids = backend.domain_id
        domain_names = manifest["domain_names"]
        split_outputs = {}
        split_stats = {}
        for split_name in ("train", "validation", "test"):
            raw_ids = np.asarray(backend.get_split_ids(split_name), dtype=np.uint64)
            keep_mask = eligible[raw_ids] == 1 if raw_ids.size else np.zeros(0, dtype=bool)
            kept = raw_ids[keep_mask]
            split_outputs[f"eligible_{split_name}_ids.npy"] = kept
            per_domain = {}
            for dom_id, dom_name in enumerate(domain_names):
                dom_kept = kept[domain_ids[kept] == dom_id] if kept.size else np.zeros(0, dtype=np.uint64)
                per_domain[dom_name] = {
                    "records": int(dom_kept.size),
                    "input_tokens": int(token_length[dom_kept].sum()) if dom_kept.size else 0,
                    "supervised_tokens": int(supervised_tokens[dom_kept].sum()) if dom_kept.size else 0,
                }
            split_stats[split_name] = {
                "raw_records": int(raw_ids.size),
                "eligible_records": int(kept.size),
                "filtered_records": int(raw_ids.size - kept.size),
                "input_tokens": int(token_length[kept].sum()) if kept.size else 0,
                "supervised_tokens": int(supervised_tokens[kept].sum()) if kept.size else 0,
                "per_domain": per_domain,
            }

    artifacts: dict[str, str] = {}
    for name, arr in {
        "eligible.npy": eligible,
        "token_length.npy": token_length,
        "supervised_tokens.npy": supervised_tokens,
        "reject_reason.npy": reject_reason,
        **split_outputs,
    }.items():
        artifacts[name] = _save_npy_atomic(elig_dir / name, arr)

    elig_manifest = {
        "eligibility_version": ELIGIBILITY_VERSION,
        "task": task,
        "renderer_version": RENDERER_VERSION if task == "sft" else 0,
        "index_manifest_sha256": manifest_sha,
        "max_seq_len": max_seq_len,
        "boundary_token": boundary_tok_str,
        "boundary_token_id": boundary_tok_id,
        "tokenizer": tok_fp,
        "reason_counts": dict(reason_counts),
        "splits": split_stats,
        "artifacts": artifacts,
    }
    elig_manifest["eligibility_contract_sha256"] = sha256_json(elig_manifest)
    write_json_atomic(elig_dir / "eligibility_manifest.json", elig_manifest)
    return elig_manifest
