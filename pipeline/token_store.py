"""Document-level uint32 offline token store built directly from Parquet or JSONL shards.

Stores complete, continuous, unpacked document token sequences in sharded
little-endian uint32 binary files plus compact mmap metadata columns. Supports:
  - Direct streaming Parquet ingestion (skipping giant intermediate JSONL copies)
  - Mixed Parquet + JSONL multi-source corpora in one unified index
  - Multi-process parallel scanning, bucketed exact dedup (skipping duplicate tokenization),
    and parallel batched tokenization
  - Exact per-document token counts for token-weighted multi-source mixing
  - Strict tokenizer fingerprint verification on load
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
from typing import Any, Iterator, Mapping, Optional, Sequence

import numpy as np

from pipeline.contracts import (
    DEDUP_VERSION,
    DataContractViolationError,
    DocumentBackend,
    INDEX_SCHEMA_VERSION,
    NORMALIZER_VERSION,
    PIPELINE_VERSION,
    SPLIT_NAMES,
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VALIDATION,
    SPLIT_VERSION,
    fingerprint_tokenizer,
    sha256_file,
    validate_contract,
    write_json_atomic,
)
from pipeline.prep import (
    _save_npy_atomic,
    _select_stratified_validation_ids,
    assign_group_split,
    compute_pretrain_hashes,
    compute_sample_id,
    normalize_text,
    parse_and_validate_pretrain_row,
)


TOKEN_STORE_SCHEMA_VERSION = 1

# Dedup bucket struct for Parquet/JSONL pre-scan:
# content_hi(Q), content_lo(Q), source_order(I), file_id(I), row_number(Q),
# source_id(H), domain_id(H), group_id(Q), sample_id(Q)
_TOKEN_DEDUP_STRUCT = struct.Struct("<QQIIQHHQQ")


@dataclass(frozen=True)
class CorpusInputSpec:
    """One immutable raw Parquet or JSONL shard (or directory expanded to shards)."""

    path: str
    source_name: str
    domain: str = "default"
    file_format: str = "auto"  # "auto", "parquet", "jsonl"
    text_column: str = "text"
    domain_column: Optional[str] = "domain"
    source_column: Optional[str] = "source"
    group_column: Optional[str] = "group_id"
    license_name: str = "unspecified"
    collection_version: str = "unspecified"


@dataclass(frozen=True)
class TokenPrepConfig:
    """Frozen parameters for building a document-level uint32 token store."""

    split_seed: int = 1337
    val_ppm: int = 5000
    test_ppm: int = 5000
    validation_max_records: Optional[int] = None
    min_validation_per_domain: int = 0
    group_prefix_chars: Optional[int] = None
    dedup: bool = True
    num_buckets: int = 32
    num_workers: int = 1
    tokenize_batch_size: int = 256
    parquet_batch_size: int = 4096
    preserve_provenance: bool = True
    code_version: str = PIPELINE_VERSION

    def validate(self) -> None:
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
        if self.tokenize_batch_size < 1 or self.parquet_batch_size < 1:
            raise ValueError("batch sizes must be positive")


def expand_corpus_inputs(specs: Sequence[CorpusInputSpec]) -> list[CorpusInputSpec]:
    """Expand any directory inputs into sorted deterministic shard specs."""
    expanded: list[CorpusInputSpec] = []
    for spec in specs:
        p = Path(spec.path)
        if p.is_dir():
            candidates = sorted(
                child for child in p.rglob("*")
                if child.is_file() and child.suffix.lower() in (".parquet", ".jsonl")
            )
            if not candidates:
                raise FileNotFoundError(f"no .parquet or .jsonl files found under {p}")
            for child in candidates:
                fmt = _resolve_file_format(child, spec.file_format)
                expanded.append(
                    CorpusInputSpec(
                        path=str(child),
                        source_name=spec.source_name,
                        domain=spec.domain,
                        file_format=fmt,
                        text_column=spec.text_column,
                        domain_column=spec.domain_column,
                        source_column=spec.source_column,
                        group_column=spec.group_column,
                        license_name=spec.license_name,
                        collection_version=spec.collection_version,
                    )
                )
        elif p.is_file():
            fmt = _resolve_file_format(p, spec.file_format)
            expanded.append(
                CorpusInputSpec(
                    path=str(p),
                    source_name=spec.source_name,
                    domain=spec.domain,
                    file_format=fmt,
                    text_column=spec.text_column,
                    domain_column=spec.domain_column,
                    source_column=spec.source_column,
                    group_column=spec.group_column,
                    license_name=spec.license_name,
                    collection_version=spec.collection_version,
                )
            )
        else:
            raise FileNotFoundError(spec.path)
    return expanded


def _resolve_file_format(path: Path, declared: str) -> str:
    if declared in ("parquet", "jsonl"):
        return declared
    if declared != "auto":
        raise ValueError(f"unsupported file_format: {declared!r}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return "parquet"
    if suffix == ".jsonl":
        return "jsonl"
    raise ValueError(f"cannot infer format for {path}; specify file_format explicitly")


def _iter_shard_rows(
    spec: CorpusInputSpec,
    parquet_batch_size: int = 4096,
) -> Iterator[tuple[int, Optional[dict[str, Any]], Optional[str]]]:
    """Stream normalized rows as ``(1_based_row_number, parsed_dict, reject_reason)``."""
    path = Path(spec.path)
    if spec.file_format == "jsonl":
        with path.open("rb", buffering=4 * 1024 * 1024) as stream:
            for line_number, raw in enumerate(stream, 1):
                parsed, reject = parse_and_validate_pretrain_row(raw, spec.source_name, spec.domain)
                yield line_number, parsed, reject
        return

    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    available_cols = set(pf.schema_arrow.names)
    if spec.text_column not in available_cols:
        raise ValueError(f"{path}: missing required text column {spec.text_column!r}")
    read_cols = [spec.text_column]
    has_domain = bool(spec.domain_column and spec.domain_column in available_cols)
    has_source = bool(spec.source_column and spec.source_column in available_cols)
    has_group = bool(spec.group_column and spec.group_column in available_cols)
    if has_domain and spec.domain_column not in read_cols:
        read_cols.append(spec.domain_column)  # type: ignore[arg-type]
    if has_source and spec.source_column not in read_cols:
        read_cols.append(spec.source_column)  # type: ignore[arg-type]
    if has_group and spec.group_column not in read_cols:
        read_cols.append(spec.group_column)  # type: ignore[arg-type]

    row_number = 0
    for batch in pf.iter_batches(batch_size=parquet_batch_size, columns=read_cols):
        text_list = batch.column(spec.text_column).to_pylist()
        dom_list = batch.column(spec.domain_column).to_pylist() if has_domain else None
        src_list = batch.column(spec.source_column).to_pylist() if has_source else None
        grp_list = batch.column(spec.group_column).to_pylist() if has_group else None
        for idx, raw_text in enumerate(text_list):
            row_number += 1
            if not isinstance(raw_text, str):
                yield row_number, None, "missing_or_non_string_text"
                continue
            normalized = normalize_text(raw_text)
            if not normalized.strip():
                yield row_number, None, "empty_text"
                continue
            dom_val = dom_list[idx] if dom_list is not None else None
            domain = dom_val.strip() if isinstance(dom_val, str) and dom_val.strip() else spec.domain
            src_val = src_list[idx] if src_list is not None else None
            source = src_val.strip() if isinstance(src_val, str) and src_val.strip() else spec.source_name
            grp_val = grp_list[idx] if grp_list is not None else None
            yield row_number, {
                "text": normalized,
                "source": source,
                "domain": domain,
                "explicit_group": str(grp_val) if grp_val is not None else None,
            }, None


def _prescan_shard_for_dedup(args: tuple[Any, ...]) -> dict[str, Any]:
    """Pass 1 worker: hash file + validate + write dedup bucket tuples (no tokenization yet)."""
    (
        file_id,
        source_order,
        spec,
        group_prefix_chars,
        num_buckets,
        bucket_dir,
        source_id,
        parquet_batch_size,
    ) = args
    path = Path(spec.path)
    file_size = path.stat().st_size
    file_sha = sha256_file(path)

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

    bucket_paths = [Path(bucket_dir) / f"tok_shard_{file_id:05d}_b_{b:04d}.bin" for b in range(num_buckets)]
    handles = [bp.open("wb", buffering=256 * 1024) for bp in bucket_paths]
    raw_rows = 0
    valid_rows = 0
    try:
        for row_number, parsed, reject in _iter_shard_rows(spec, parquet_batch_size=parquet_batch_size):
            raw_rows += 1
            if reject is not None or parsed is None:
                reject_counts[reject or "unknown"] += 1
                continue
            content16, group_id = compute_pretrain_hashes(parsed, group_prefix_chars)
            sample_id = compute_sample_id(file_sha, row_number)
            c_hi = int.from_bytes(content16[:8], "big", signed=False)
            c_lo = int.from_bytes(content16[8:16], "big", signed=False)
            local_dom = get_local_domain(parsed["domain"])
            handles[c_hi % num_buckets].write(
                _TOKEN_DEDUP_STRUCT.pack(
                    c_hi, c_lo, source_order, file_id, row_number, source_id, local_dom, group_id, sample_id
                )
            )
            valid_rows += 1
    finally:
        for h in handles:
            h.close()

    return {
        "file_id": file_id,
        "source_order": source_order,
        "source_id": source_id,
        "spec": spec,
        "sha256": file_sha,
        "size_bytes": file_size,
        "raw_rows": raw_rows,
        "valid_rows": valid_rows,
        "reject_counts": dict(reject_counts),
        "local_domains": domain_names,
    }


def _tokenize_batch(tokenizer: Any, texts: list[str], vocab_size: int) -> list[list[int]]:
    """Batch-tokenize texts cleanly, falling back to per-item calls for custom fixtures."""
    try:
        encoded = tokenizer(texts, add_special_tokens=False)
        batch_ids = encoded["input_ids"]
        if isinstance(batch_ids, list) and len(batch_ids) == len(texts) and (
            not texts or isinstance(batch_ids[0], list)
        ):
            out = batch_ids
        else:
            out = [tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]
    except TypeError:
        out = [tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]

    for ids in out:
        for tok in ids:
            if not isinstance(tok, (int, np.integer)) or not (0 <= int(tok) < vocab_size):
                raise ValueError(f"token id {tok!r} outside vocabulary [0, {vocab_size})")
    return out


def _tokenize_one_shard_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    """Pass 2 (or single-pass when dedup=False) worker: stream-tokenize kept rows to uint32 shard."""
    (
        file_id,
        source_order,
        source_id,
        spec,
        file_sha,
        keep_rows_meta,  # Optional[dict[int, tuple[int, int, int]]] -> row_num -> (domain_id, group_id, sample_id)
        tokenizer_or_path,
        out_bin_path,
        tokenize_batch_size,
        parquet_batch_size,
        group_prefix_chars,
    ) = args

    if isinstance(tokenizer_or_path, (str, Path)):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_or_path), local_files_only=True)
    else:
        tokenizer = tokenizer_or_path
    vocab_size = len(tokenizer)

    out_path = Path(out_bin_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = out_path.parent / f".{out_path.name}.{os.getpid()}.tmp"

    single_pass = keep_rows_meta is None
    raw_rows = 0
    valid_rows = 0
    reject_counts: Counter[str] = Counter()
    empty_tokenized = 0
    local_domains: list[str] = []
    local_dom_map: dict[str, int] = {}

    def get_local_dom(name: str) -> int:
        idx = local_dom_map.get(name)
        if idx is None:
            idx = len(local_domains)
            local_domains.append(name)
            local_dom_map[name] = idx
        return idx

    # Per-kept-document compact output metadata
    rec_row_numbers: list[int] = []
    rec_token_offsets: list[int] = []
    rec_token_lengths: list[int] = []
    rec_domain_ids: list[int] = []
    rec_group_ids: list[int] = []
    rec_sample_ids: list[int] = []

    token_cursor = 0
    pending_texts: list[str] = []
    pending_meta: list[tuple[int, int, int, int]] = []  # (row_num, dom_id, group_id, sample_id)

    def flush_batch(stream) -> None:
        nonlocal token_cursor, empty_tokenized
        if not pending_texts:
            return
        batch_token_lists = _tokenize_batch(tokenizer, pending_texts, vocab_size)
        flat_chunks: list[np.ndarray] = []
        for ids, (row_num, dom_id, grp_id, smp_id) in zip(batch_token_lists, pending_meta):
            n_tok = len(ids)
            if n_tok == 0:
                empty_tokenized += 1
                continue
            arr = np.asarray(ids, dtype="<u4")
            flat_chunks.append(arr)
            rec_row_numbers.append(row_num)
            rec_token_offsets.append(token_cursor)
            rec_token_lengths.append(n_tok)
            rec_domain_ids.append(dom_id)
            rec_group_ids.append(grp_id)
            rec_sample_ids.append(smp_id)
            token_cursor += n_tok
        if flat_chunks:
            combined = np.concatenate(flat_chunks) if len(flat_chunks) > 1 else flat_chunks[0]
            stream.write(combined.tobytes())
        pending_texts.clear()
        pending_meta.clear()

    if single_pass:
        file_sha = sha256_file(spec.path)

    try:
        with tmp_bin.open("wb", buffering=4 * 1024 * 1024) as bin_stream:
            for row_number, parsed, reject in _iter_shard_rows(spec, parquet_batch_size=parquet_batch_size):
                raw_rows += 1
                if single_pass:
                    if reject is not None or parsed is None:
                        reject_counts[reject or "unknown"] += 1
                        continue
                    valid_rows += 1
                    _c16, group_id = compute_pretrain_hashes(parsed, group_prefix_chars)
                    sample_id = compute_sample_id(file_sha, row_number)
                    dom_id = get_local_dom(parsed["domain"])
                    pending_texts.append(parsed["text"])
                    pending_meta.append((row_number, dom_id, group_id, sample_id))
                else:
                    assert keep_rows_meta is not None
                    meta = keep_rows_meta.get(row_number)
                    if meta is None:
                        continue
                    if reject is not None or parsed is None:
                        raise DataContractViolationError(
                            f"{spec.path} row {row_number} failed on tokenization pass after passing prescan: {reject}"
                        )
                    dom_id, group_id, sample_id = meta
                    pending_texts.append(parsed["text"])
                    pending_meta.append((row_number, dom_id, group_id, sample_id))

                if len(pending_texts) >= tokenize_batch_size:
                    flush_batch(bin_stream)
            flush_batch(bin_stream)
            bin_stream.flush()
            os.fsync(bin_stream.fileno())
        os.replace(tmp_bin, out_path)
    finally:
        if tmp_bin.exists():
            tmp_bin.unlink()

    bin_sha = sha256_file(out_path)
    bin_bytes = out_path.stat().st_size
    if bin_bytes != token_cursor * 4:
        raise RuntimeError(f"token shard byte mismatch: {bin_bytes} != {token_cursor * 4}")

    return {
        "file_id": file_id,
        "source_order": source_order,
        "source_id": source_id,
        "spec": spec,
        "sha256": file_sha,
        "size_bytes": Path(spec.path).stat().st_size,
        "raw_rows": raw_rows,
        "valid_rows": valid_rows,
        "reject_counts": dict(reject_counts),
        "empty_tokenized": empty_tokenized,
        "local_domains": local_domains,
        "token_shard_name": out_path.name,
        "token_shard_sha256": bin_sha,
        "token_shard_bytes": bin_bytes,
        "total_tokens": token_cursor,
        "row_numbers": rec_row_numbers,
        "token_offsets": rec_token_offsets,
        "token_lengths": rec_token_lengths,
        "domain_ids": rec_domain_ids,
        "group_ids": rec_group_ids,
        "sample_ids": rec_sample_ids,
    }


def prepare_token_index(
    inputs: Sequence[CorpusInputSpec],
    out_dir: os.PathLike[str] | str,
    tokenizer: Any,
    tokenizer_path: Optional[os.PathLike[str] | str] = None,
    config: Optional[TokenPrepConfig] = None,
    group_overrides: Optional[Mapping[int, int]] = None,
) -> dict[str, Any]:
    """Build a sharded document-level uint32 token store directly from Parquet/JSONL inputs."""
    cfg = config or TokenPrepConfig()
    cfg.validate()
    if not inputs:
        raise ValueError("at least one CorpusInputSpec is required")

    specs = expand_corpus_inputs(inputs)
    output = Path(out_dir)
    index_dir = output / "index"
    splits_dir = output / "splits"
    shards_dir = output / "shards"
    index_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)
    shards_dir.mkdir(parents=True, exist_ok=True)

    tok_fp = fingerprint_tokenizer(tokenizer, tokenizer_path)
    # Multi-process tokenization requires a reloadable tokenizer_path (custom in-memory
    # fixture tokenizers run in-process seamlessly).
    use_mp_tokenize = cfg.num_workers > 1 and len(specs) > 1 and tokenizer_path is not None
    tok_arg: Any = str(tokenizer_path) if use_mp_tokenize else tokenizer

    source_names: list[str] = []
    source_name_to_id: dict[str, int] = {}
    for spec in specs:
        if spec.source_name not in source_name_to_id:
            source_name_to_id[spec.source_name] = len(source_names)
            source_names.append(spec.source_name)

    dedup_dropped = 0
    provenance_path = output / "dedup_provenance.jsonl"

    if cfg.dedup:
        # Pass 1: parallel prescan + out-of-core bucketed exact dedup (no duplicate tokenization).
        with tempfile.TemporaryDirectory(prefix="mindlm-tok-buckets-", dir=output) as bucket_dir:
            prescan_tasks = [
                (
                    file_id,
                    file_id,
                    spec,
                    cfg.group_prefix_chars,
                    cfg.num_buckets,
                    bucket_dir,
                    source_name_to_id[spec.source_name],
                    cfg.parquet_batch_size,
                )
                for file_id, spec in enumerate(specs)
            ]
            if cfg.num_workers > 1 and len(prescan_tasks) > 1:
                with ProcessPoolExecutor(max_workers=min(cfg.num_workers, len(prescan_tasks))) as pool:
                    prescan_results = list(pool.map(_prescan_shard_for_dedup, prescan_tasks))
            else:
                prescan_results = [_prescan_shard_for_dedup(item) for item in prescan_tasks]

            domain_set = set()
            for res in prescan_results:
                domain_set.update(res["local_domains"])
            domain_names = sorted(domain_set)
            global_dom_to_id = {name: idx for idx, name in enumerate(domain_names)}
            shard_dom_remap = {
                res["file_id"]: [global_dom_to_id[name] for name in res["local_domains"]]
                for res in prescan_results
            }

            keep_by_file: dict[int, dict[int, tuple[int, int, int]]] = defaultdict(dict)
            prov_stream = provenance_path.open("w", encoding="utf-8") if cfg.preserve_provenance else None
            try:
                for b_idx in range(cfg.num_buckets):
                    entries = []
                    for res in prescan_results:
                        fid = res["file_id"]
                        bpath = Path(bucket_dir) / f"tok_shard_{fid:05d}_b_{b_idx:04d}.bin"
                        raw_bin = bpath.read_bytes()
                        if not raw_bin:
                            continue
                        remap = shard_dom_remap[fid]
                        for unpacked in _TOKEN_DEDUP_STRUCT.iter_unpack(raw_bin):
                            c_hi, c_lo, s_ord, f_id, r_no, s_id, l_dom, g_id, smp_id = unpacked
                            entries.append((c_hi, c_lo, s_ord, f_id, r_no, s_id, remap[l_dom], g_id, smp_id))
                    if not entries:
                        continue
                    entries.sort(key=lambda row: (row[0], row[1], row[2], row[3], row[4]))
                    last_key: Optional[tuple[int, int]] = None
                    rep_sample_id = 0
                    dup_group: list[dict[str, int]] = []

                    def flush_prov() -> None:
                        if prov_stream is not None and dup_group:
                            prov_stream.write(
                                json.dumps(
                                    {"representative_sample_id": rep_sample_id, "duplicates": dup_group},
                                    sort_keys=True,
                                )
                                + "\n"
                            )

                    for c_hi, c_lo, _s_ord, f_id, r_no, s_id, dom_id, g_id, smp_id in entries:
                        key = (c_hi, c_lo)
                        if key == last_key:
                            dedup_dropped += 1
                            if prov_stream is not None:
                                dup_group.append({
                                    "sample_id": smp_id,
                                    "file_id": f_id,
                                    "row_number": r_no,
                                    "source_id": s_id,
                                    "domain_id": dom_id,
                                })
                            continue
                        flush_prov()
                        last_key = key
                        rep_sample_id = smp_id
                        dup_group = []
                        if group_overrides is not None and smp_id in group_overrides:
                            g_id = int(group_overrides[smp_id])
                        keep_by_file[f_id][r_no] = (dom_id, g_id, smp_id)
                    flush_prov()
            finally:
                if prov_stream is not None:
                    prov_stream.flush()
                    os.fsync(prov_stream.fileno())
                    prov_stream.close()

        # Pass 2: parallel streaming tokenization of kept rows into per-shard uint32 .bin files.
        tok_tasks = [
            (
                res["file_id"],
                res["source_order"],
                res["source_id"],
                res["spec"],
                res["sha256"],
                keep_by_file.get(res["file_id"], {}),
                tok_arg,
                shards_dir / f"tokens_{res['file_id']:05d}.bin",
                cfg.tokenize_batch_size,
                cfg.parquet_batch_size,
                cfg.group_prefix_chars,
            )
            for res in prescan_results
        ]
        if use_mp_tokenize:
            with ProcessPoolExecutor(max_workers=min(cfg.num_workers, len(tok_tasks))) as pool:
                tok_results = list(pool.map(_tokenize_one_shard_worker, tok_tasks))
        else:
            tok_results = [_tokenize_one_shard_worker(item) for item in tok_tasks]

        source_records = prescan_results
    else:
        # Single-pass streaming tokenization when dedup is explicitly disabled.
        tok_tasks = [
            (
                file_id,
                file_id,
                source_name_to_id[spec.source_name],
                spec,
                "",
                None,
                tok_arg,
                shards_dir / f"tokens_{file_id:05d}.bin",
                cfg.tokenize_batch_size,
                cfg.parquet_batch_size,
                cfg.group_prefix_chars,
            )
            for file_id, spec in enumerate(specs)
        ]
        if use_mp_tokenize:
            with ProcessPoolExecutor(max_workers=min(cfg.num_workers, len(tok_tasks))) as pool:
                tok_results = list(pool.map(_tokenize_one_shard_worker, tok_tasks))
        else:
            tok_results = [_tokenize_one_shard_worker(item) for item in tok_tasks]

        domain_set = set()
        for res in tok_results:
            domain_set.update(res["local_domains"])
        domain_names = sorted(domain_set)
        global_dom_to_id = {name: idx for idx, name in enumerate(domain_names)}
        for res in tok_results:
            remap = [global_dom_to_id[name] for name in res["local_domains"]]
            res["domain_ids"] = [remap[d] for d in res["domain_ids"]]
            if group_overrides is not None:
                res["group_ids"] = [
                    int(group_overrides.get(smp, g))
                    for smp, g in zip(res["sample_ids"], res["group_ids"])
                ]
        source_records = tok_results

    # Assemble canonical deterministic index arrays in (source_order, file_id, row_number) order.
    tok_results.sort(key=lambda r: (r["source_order"], r["file_id"]))
    n_unique = sum(len(r["row_numbers"]) for r in tok_results)

    token_shard_id_arr = np.empty(n_unique, dtype=np.uint32)
    token_offset_arr = np.empty(n_unique, dtype=np.uint64)
    token_length_arr = np.empty(n_unique, dtype=np.uint32)
    file_id_arr = np.empty(n_unique, dtype=np.uint32)
    row_number_arr = np.empty(n_unique, dtype=np.uint64)
    source_id_arr = np.empty(n_unique, dtype=np.uint16)
    domain_id_arr = np.empty(n_unique, dtype=np.uint16)
    group_id_arr = np.empty(n_unique, dtype=np.uint64)
    sample_id_arr = np.empty(n_unique, dtype=np.uint64)
    split_arr = np.empty(n_unique, dtype=np.uint8)

    cursor = 0
    token_shards_meta: list[dict[str, Any]] = []
    for shard_idx, res in enumerate(tok_results):
        token_shards_meta.append({
            "token_shard_id": shard_idx,
            "file_id": res["file_id"],
            "filename": f"shards/{res['token_shard_name']}",
            "sha256": res["token_shard_sha256"],
            "size_bytes": res["token_shard_bytes"],
            "total_tokens": res["total_tokens"],
            "num_documents": len(res["row_numbers"]),
        })
        count = len(res["row_numbers"])
        if count == 0:
            continue
        end = cursor + count
        token_shard_id_arr[cursor:end] = shard_idx
        token_offset_arr[cursor:end] = np.asarray(res["token_offsets"], dtype=np.uint64)
        token_length_arr[cursor:end] = np.asarray(res["token_lengths"], dtype=np.uint32)
        file_id_arr[cursor:end] = res["file_id"]
        row_number_arr[cursor:end] = np.asarray(res["row_numbers"], dtype=np.uint64)
        source_id_arr[cursor:end] = res["source_id"]
        domain_id_arr[cursor:end] = np.asarray(res["domain_ids"], dtype=np.uint16)
        group_id_arr[cursor:end] = np.asarray(res["group_ids"], dtype=np.uint64)
        sample_id_arr[cursor:end] = np.asarray(res["sample_ids"], dtype=np.uint64)
        for offset_i, g_id in enumerate(res["group_ids"]):
            split_arr[cursor + offset_i] = assign_group_split(
                int(g_id), cfg.split_seed, cfg.val_ppm, cfg.test_ppm
            )
        cursor = end

    train_ids = np.flatnonzero(split_arr == SPLIT_TRAIN).astype(np.uint64)
    val_pool_ids = np.flatnonzero(split_arr == SPLIT_VALIDATION).astype(np.uint64)
    test_ids = np.flatnonzero(split_arr == SPLIT_TEST).astype(np.uint64)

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

    artifact_hashes: dict[str, str] = {}
    for rel_path, arr in {
        "index/token_shard_id.npy": token_shard_id_arr,
        "index/token_offset.npy": token_offset_arr,
        "index/token_length.npy": token_length_arr,
        "index/file_id.npy": file_id_arr,
        "index/row_number.npy": row_number_arr,
        "index/source_id.npy": source_id_arr,
        "index/domain_id.npy": domain_id_arr,
        "index/group_id.npy": group_id_arr,
        "index/sample_id.npy": sample_id_arr,
        "index/split.npy": split_arr,
        "splits/train_ids.npy": train_ids,
        "splits/validation_pool_ids.npy": val_pool_ids,
        "splits/validation_ids.npy": selected_val_ids,
        "splits/test_ids.npy": test_ids,
    }.items():
        artifact_hashes[rel_path] = _save_npy_atomic(output / rel_path, arr)
    for shard_meta in token_shards_meta:
        artifact_hashes[shard_meta["filename"]] = shard_meta["sha256"]
    if cfg.dedup and cfg.preserve_provenance and provenance_path.exists():
        artifact_hashes["dedup_provenance.jsonl"] = sha256_file(provenance_path)

    # Row & token accounting conservation.
    total_raw = sum(s["raw_rows"] for s in source_records)
    total_valid = sum(s["valid_rows"] for s in source_records)
    reject_totals: Counter[str] = Counter()
    for s in source_records:
        reject_totals.update(s["reject_counts"])
    total_rejected = sum(reject_totals.values())
    empty_tokenized = sum(r["empty_tokenized"] for r in tok_results)

    if total_raw != total_rejected + total_valid:
        raise RuntimeError(f"row conservation failed: {total_raw} != {total_rejected} + {total_valid}")
    if total_valid != dedup_dropped + empty_tokenized + n_unique:
        raise RuntimeError(
            f"dedup/tokenize conservation failed: {total_valid} != {dedup_dropped} + {empty_tokenized} + {n_unique}"
        )
    if n_unique != len(train_ids) + len(val_pool_ids) + len(test_ids):
        raise RuntimeError("split conservation failed")

    domain_summary: dict[str, dict[str, Any]] = {}
    for dom_id, name in enumerate(domain_names):
        mask = domain_id_arr == dom_id
        dom_lens = token_length_arr[mask]
        domain_summary[name] = {
            "total": int(mask.sum()),
            "total_tokens": int(dom_lens.sum()) if dom_lens.size else 0,
            "train": int((mask & (split_arr == SPLIT_TRAIN)).sum()),
            "train_tokens": int(token_length_arr[mask & (split_arr == SPLIT_TRAIN)].sum()),
            "validation_pool": int((mask & (split_arr == SPLIT_VALIDATION)).sum()),
            "test": int((mask & (split_arr == SPLIT_TEST)).sum()),
            "mean_tokens": float(dom_lens.mean()) if dom_lens.size else 0.0,
            "p95_tokens": float(np.percentile(dom_lens, 95)) if dom_lens.size else 0.0,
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

    total_tokens = int(token_length_arr.sum()) if n_unique else 0
    manifest = {
        "pipeline_version": PIPELINE_VERSION,
        "code_version": cfg.code_version,
        "index_schema_version": INDEX_SCHEMA_VERSION,
        "token_store_schema_version": TOKEN_STORE_SCHEMA_VERSION,
        "normalizer_version": NORMALIZER_VERSION,
        "dedup_version": DEDUP_VERSION if cfg.dedup else 0,
        "dedup_enabled": bool(cfg.dedup),
        "split_version": SPLIT_VERSION,
        "task": "pretrain",
        "backend_type": "token_indexed",
        "token_dtype": "uint32_le",
        "tokenizer": tok_fp,
        "config": {
            "split_seed": cfg.split_seed,
            "val_ppm": cfg.val_ppm,
            "test_ppm": cfg.test_ppm,
            "validation_max_records": cfg.validation_max_records,
            "min_validation_per_domain": cfg.min_validation_per_domain,
            "group_prefix_chars": cfg.group_prefix_chars,
            "dedup": cfg.dedup,
            "num_buckets": cfg.num_buckets,
            "preserve_provenance": cfg.preserve_provenance,
        },
        "sources": [
            {
                "file_id": s["file_id"],
                "source_order": s["source_order"],
                "source_id": s["source_id"],
                "source_name": s["spec"].source_name,
                "default_domain": s["spec"].domain,
                "file_format": s["spec"].file_format,
                "text_column": s["spec"].text_column,
                "license": s["spec"].license_name,
                "collection_version": s["spec"].collection_version,
                "path": s["spec"].path,
                "resolved_path": str(Path(s["spec"].path).resolve()),
                "sha256": s["sha256"],
                "size_bytes": s["size_bytes"],
                "raw_rows": s["raw_rows"],
                "valid_rows": s["valid_rows"],
                "reject_counts": s["reject_counts"],
            }
            for s in source_records
        ],
        "token_shards": token_shards_meta,
        "source_names": source_names,
        "domain_names": domain_names,
        "counts": {
            "raw_rows": total_raw,
            "rejected_rows": total_rejected,
            "reject_reasons": dict(reject_totals),
            "valid_rows": total_valid,
            "dedup_dropped": dedup_dropped,
            "empty_tokenized": empty_tokenized,
            "unique_records": n_unique,
            "train": int(len(train_ids)),
            "validation_pool": int(len(val_pool_ids)),
            "validation_selected": int(len(selected_val_ids)),
            "test": int(len(test_ids)),
            "total_tokens": total_tokens,
            "train_tokens": int(token_length_arr[train_ids].sum()) if train_ids.size else 0,
            "validation_selected_tokens": int(token_length_arr[selected_val_ids].sum()) if selected_val_ids.size else 0,
            "test_tokens": int(token_length_arr[test_ids].sum()) if test_ids.size else 0,
        },
        "artifacts": artifact_hashes,
    }
    write_json_atomic(output / "manifest.json", manifest)
    return manifest


class TokenIndexedBackend(DocumentBackend):
    """Read-only mmap/pread reader for sharded document-level uint32 token stores.

    Preserves complete document continuity, supports dynamic packing at any
    ``max_seq_len``, and verifies tokenizer fingerprint + shard sizes on load.
    """

    def __init__(
        self,
        index_dir: os.PathLike[str] | str,
        tokenizer: Any = None,
        tokenizer_path: Optional[os.PathLike[str] | str] = None,
        verify_shard_sizes: bool = True,
    ):
        self.index_dir = Path(index_dir)
        manifest_path = self.index_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("backend_type") != "token_indexed":
            raise DataContractViolationError(
                f"expected backend_type='token_indexed', got {self.manifest.get('backend_type')!r}"
            )
        self.manifest_sha256 = sha256_file(manifest_path)
        self.task: str = self.manifest["task"]
        self.source_names: list[str] = list(self.manifest["source_names"])
        self.domain_names: list[str] = list(self.manifest["domain_names"])
        self.tokenizer_fingerprint: dict[str, Any] = dict(self.manifest["tokenizer"])

        if tokenizer is not None:
            actual_fp = fingerprint_tokenizer(tokenizer, tokenizer_path)
            # Compare vocab identity and special tokens strictly; file map may be empty for fixture objects.
            expected_core = {
                "vocab_size": self.tokenizer_fingerprint["vocab_size"],
                "vocab_sha256": self.tokenizer_fingerprint["vocab_sha256"],
                "special_tokens": self.tokenizer_fingerprint["special_tokens"],
            }
            actual_core = {
                "vocab_size": actual_fp["vocab_size"],
                "vocab_sha256": actual_fp["vocab_sha256"],
                "special_tokens": actual_fp["special_tokens"],
            }
            validate_contract(expected_core, actual_core, label="token_indexed tokenizer")

        self.token_shard_id = np.load(self.index_dir / "index" / "token_shard_id.npy", mmap_mode="r")
        self.token_offset = np.load(self.index_dir / "index" / "token_offset.npy", mmap_mode="r")
        self.token_length = np.load(self.index_dir / "index" / "token_length.npy", mmap_mode="r")
        self.file_id = np.load(self.index_dir / "index" / "file_id.npy", mmap_mode="r")
        self.row_number = np.load(self.index_dir / "index" / "row_number.npy", mmap_mode="r")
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

        self._fds: dict[int, int] = {}
        for shard in self.manifest["token_shards"]:
            sid = int(shard["token_shard_id"])
            shard_path = self.index_dir / shard["filename"]
            if not shard_path.is_file():
                raise FileNotFoundError(f"missing token shard: {shard_path}")
            if verify_shard_sizes and shard_path.stat().st_size != int(shard["size_bytes"]):
                raise DataContractViolationError(
                    f"token shard size mismatch for {shard_path}: "
                    f"expected {shard['size_bytes']}, got {shard_path.stat().st_size}"
                )
            self._fds[sid] = os.open(str(shard_path), os.O_RDONLY)

    @property
    def backend_type(self) -> str:
        return "token_indexed"

    @property
    def provides_tokens(self) -> bool:
        return True

    @property
    def num_records(self) -> int:
        return int(self.sample_id.shape[0])

    @property
    def contract(self) -> dict[str, Any]:
        return {
            "backend_type": self.backend_type,
            "task": self.task,
            "index_manifest_sha256": self.manifest_sha256,
            "index_schema_version": self.manifest["index_schema_version"],
            "token_store_schema_version": self.manifest["token_store_schema_version"],
            "normalizer_version": self.manifest["normalizer_version"],
            "dedup_version": self.manifest["dedup_version"],
            "dedup_enabled": self.manifest["dedup_enabled"],
            "split_version": self.manifest["split_version"],
            "token_dtype": self.manifest["token_dtype"],
            "artifacts": self.manifest["artifacts"],
        }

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
            "token_shard_id": int(self.token_shard_id[pos]),
            "token_offset": int(self.token_offset[pos]),
            "token_length": int(self.token_length[pos]),
            "file_id": int(self.file_id[pos]),
            "row_number": int(self.row_number[pos]),
        }

    def read_tokens(self, index_pos: int) -> tuple[list[int], int, int]:
        """Thread-safe lock-free pread of one complete document's uint32 token sequence."""
        pos = int(index_pos)
        sid = int(self.token_shard_id[pos])
        tok_off = int(self.token_offset[pos])
        tok_len = int(self.token_length[pos])
        byte_len = tok_len * 4
        raw = os.pread(self._fds[sid], byte_len, tok_off * 4)
        if len(raw) != byte_len:
            raise DataContractViolationError(
                f"short token pread at index_pos={pos} shard={sid} offset={tok_off}: "
                f"expected {byte_len} bytes, got {len(raw)}"
            )
        ids = np.frombuffer(raw, dtype="<u4").tolist()
        return ids, int(self.sample_id[pos]), int(self.domain_id[pos])

    def read_document(self, index_pos: int) -> dict[str, Any]:
        ids, sample_id, domain_id = self.read_tokens(index_pos)
        pos = int(index_pos)
        return {
            "index_pos": pos,
            "token_ids": ids,
            "sample_id": sample_id,
            "group_id": int(self.group_id[pos]),
            "source_id": int(self.source_id[pos]),
            "domain_id": domain_id,
        }

    def close(self) -> None:
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()


_MMIDIDX_MAGIC = b"MMIDIDX\x00\x00"
_MMIDIDX_VERSION = 1
_MMIDIDX_INT32_CODE = 4
_MMIDIDX_HEADER_BYTES = len(_MMIDIDX_MAGIC) + 8 + 1 + 8 + 8  # 34 bytes
MEGATRON_INDEXED_FORMAT = "mindlm_indexed_pretrain_v1"


def _resolve_megatron_meta_path(path: os.PathLike[str] | str) -> Optional[Path]:
    """Resolve a directory, prefix, or ``*_meta.json`` path for ``mindlm_indexed_pretrain_v1``."""
    p = Path(path)
    if p.is_file() and p.name.endswith("_meta.json"):
        return p
    prefix_meta = Path(f"{p}_meta.json")
    if prefix_meta.is_file():
        return prefix_meta
    if p.is_dir():
        candidates = sorted(p.glob("*_meta.json"))
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            raise ValueError(
                f"multiple *_meta.json files found in {p}: {[c.name for c in candidates]}; "
                "pass the explicit *_meta.json path or prefix"
            )
    return None


def _open_mmididx_split(stem: Path, expected_docs: int, expected_bin_bytes: int, verify_size: bool) -> dict[str, Any]:
    bin_path = Path(f"{stem}.bin")
    idx_path = Path(f"{stem}.idx")
    if not bin_path.is_file():
        raise FileNotFoundError(f"missing indexed token bin: {bin_path}")
    if not idx_path.is_file():
        raise FileNotFoundError(f"missing indexed token idx: {idx_path}")
    actual_bin_bytes = bin_path.stat().st_size
    if verify_size and actual_bin_bytes != expected_bin_bytes:
        raise DataContractViolationError(
            f"bin size mismatch for {bin_path}: expected {expected_bin_bytes}, got {actual_bin_bytes}"
        )
    with idx_path.open("rb") as f:
        header = f.read(_MMIDIDX_HEADER_BYTES)
    if len(header) != _MMIDIDX_HEADER_BYTES:
        raise DataContractViolationError(f"truncated MMIDIDX header in {idx_path}")
    magic = header[: len(_MMIDIDX_MAGIC)]
    version, dtype_code, num_seq, num_doc_indices = struct.unpack(
        "<QBQQ", header[len(_MMIDIDX_MAGIC) :]
    )
    if magic != _MMIDIDX_MAGIC or version != _MMIDIDX_VERSION or dtype_code != _MMIDIDX_INT32_CODE:
        raise DataContractViolationError(
            f"unsupported MMIDIDX header in {idx_path}: magic={magic!r} version={version} dtype_code={dtype_code}"
        )
    if int(num_seq) != int(expected_docs):
        raise DataContractViolationError(
            f"document count mismatch in {idx_path}: meta={expected_docs}, idx={num_seq}"
        )
    lengths = np.memmap(idx_path, dtype="<i4", mode="r", offset=_MMIDIDX_HEADER_BYTES, shape=(int(num_seq),))
    pointers = np.memmap(
        idx_path,
        dtype="<i8",
        mode="r",
        offset=_MMIDIDX_HEADER_BYTES + int(num_seq) * 4,
        shape=(int(num_seq),),
    )
    fd = os.open(str(bin_path), os.O_RDONLY)
    return {
        "bin_path": bin_path,
        "idx_path": idx_path,
        "fd": fd,
        "documents": int(num_seq),
        "lengths": lengths,
        "pointers": pointers,
    }


class MegatronIndexedBackend(DocumentBackend):
    """Read-only mmap/pread reader for ``mindlm_indexed_pretrain_v1`` (e.g. FineWeb-Edu 100BT).

    Reads pre-tokenized little-endian ``int32`` ``.bin`` + Megatron ``MMIDIDX`` v1 ``.idx`` splits
    (``<prefix>_train`` and ``<prefix>_heldout``) with global document-level permutation support.
    Strips the single trailing stored boundary token per document so ``OverlapStreamPacker``
    appends the trainer's configured boundary token exactly once.
    """

    def __init__(
        self,
        index_path: os.PathLike[str] | str,
        tokenizer: Any = None,
        tokenizer_path: Optional[os.PathLike[str] | str] = None,
        verify_sizes: bool = True,
        validation_max_records: int = 1024,
    ):
        meta_path = _resolve_megatron_meta_path(index_path)
        if meta_path is None:
            raise FileNotFoundError(f"could not resolve *_meta.json from {index_path}")
        self.meta_path = meta_path
        self.meta_sha256 = sha256_file(meta_path)
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if self.meta.get("format") != MEGATRON_INDEXED_FORMAT:
            raise DataContractViolationError(
                f"expected format={MEGATRON_INDEXED_FORMAT!r}, got {self.meta.get('format')!r}"
            )
        if self.meta.get("dtype") != "int32":
            raise DataContractViolationError(f"unsupported dtype in {meta_path}: {self.meta.get('dtype')!r}")

        stem_name = meta_path.name[: -len("_meta.json")]
        self.prefix = meta_path.parent / stem_name
        self.task = "pretrain"
        self.source_names = [stem_name]
        self.domain_names = [stem_name]
        self.stored_boundary_token_id = int(self.meta["boundary_token_id"])
        self.tokenizer_vocab_size = int(self.meta["tokenizer_vocab_size"])
        self.tokenizer_fingerprint = None  # Validated below against tokenizer_vocab_size

        if tokenizer is not None and len(tokenizer) != self.tokenizer_vocab_size:
            raise DataContractViolationError(
                f"mindlm_indexed_pretrain_v1 tokenizer vocab_size mismatch: "
                f"corpus={self.tokenizer_vocab_size}, tokenizer={len(tokenizer)}"
            )

        splits_meta = self.meta["splits"]
        self._train = _open_mmididx_split(
            Path(f"{self.prefix}_train"),
            expected_docs=int(splits_meta["train"]["documents"]),
            expected_bin_bytes=int(splits_meta["train"]["bin_bytes"]),
            verify_size=verify_sizes,
        )
        self._heldout = _open_mmididx_split(
            Path(f"{self.prefix}_heldout"),
            expected_docs=int(splits_meta["heldout"]["documents"]),
            expected_bin_bytes=int(splits_meta["heldout"]["bin_bytes"]),
            verify_size=verify_sizes,
        )
        self._n_train = self._train["documents"]
        self._n_heldout = self._heldout["documents"]
        self._n_total = self._n_train + self._n_heldout

        val_cap = min(max(int(validation_max_records), 0), self._n_heldout)
        self._validation_max_records = val_cap
        self.source_id = np.zeros(self._n_total, dtype=np.uint8)
        self.domain_id = self.source_id
        self.manifest = {
            "backend_type": self.backend_type,
            "task": self.task,
            "format": MEGATRON_INDEXED_FORMAT,
            "prefix": str(self.prefix),
            "meta_sha256": self.meta_sha256,
        }

    @property
    def backend_type(self) -> str:
        return MEGATRON_INDEXED_FORMAT

    @property
    def provides_tokens(self) -> bool:
        return True

    @property
    def num_records(self) -> int:
        return self._n_total

    @property
    def sample_id(self) -> np.ndarray:
        return np.arange(self._n_total, dtype=np.uint64)

    @property
    def contract(self) -> dict[str, Any]:
        return {
            "backend_type": self.backend_type,
            "task": self.task,
            "format": MEGATRON_INDEXED_FORMAT,
            "meta_sha256": self.meta_sha256,
            "tokenizer_vocab_size": self.tokenizer_vocab_size,
            "tokenizer_sha256": self.meta.get("tokenizer_sha256"),
            "stored_boundary_token_id": self.stored_boundary_token_id,
            "validation_max_records": self._validation_max_records,
            "splits": self.meta["splits"],
        }

    def get_split_ids(self, split_name: str) -> np.ndarray:
        if split_name == "train":
            return np.arange(0, self._n_train, dtype=np.uint64)
        if split_name == "validation":
            return np.arange(self._n_train, self._n_train + self._validation_max_records, dtype=np.uint64)
        if split_name == "validation_pool":
            return np.arange(self._n_train, self._n_total, dtype=np.uint64)
        if split_name == "test":
            return np.empty(0, dtype=np.uint64)
        raise ValueError(f"unknown split {split_name!r}")

    def get_record_meta(self, index_pos: int) -> dict[str, Any]:
        pos = int(index_pos)
        if pos < 0 or pos >= self._n_total:
            raise IndexError(pos)
        if pos < self._n_train:
            split_name = "train"
            local_idx = pos
            tok_len = int(self._train["lengths"][local_idx])
        else:
            split_name = "validation"
            local_idx = pos - self._n_train
            tok_len = int(self._heldout["lengths"][local_idx])
        return {
            "index_pos": pos,
            "sample_id": pos,
            "group_id": pos,
            "source_id": 0,
            "domain_id": 0,
            "split": split_name,
            "token_length": tok_len,
        }

    def read_tokens(self, index_pos: int) -> tuple[list[int], int, int]:
        """Thread-safe lock-free pread of one document's int32 token ids (excluding trailing boundary)."""
        pos = int(index_pos)
        if pos < 0 or pos >= self._n_total:
            raise IndexError(pos)
        if pos < self._n_train:
            sp = self._train
            local_idx = pos
        else:
            sp = self._heldout
            local_idx = pos - self._n_train
        tok_len = int(sp["lengths"][local_idx])
        byte_off = int(sp["pointers"][local_idx])
        byte_len = tok_len * 4
        raw = os.pread(sp["fd"], byte_len, byte_off)
        if len(raw) != byte_len:
            raise DataContractViolationError(
                f"short pread at index_pos={pos} offset={byte_off}: expected {byte_len} bytes, got {len(raw)}"
            )
        ids = np.frombuffer(raw, dtype="<i4").tolist()
        if ids and ids[-1] == self.stored_boundary_token_id:
            ids.pop()
        return ids, pos, 0

    def read_document(self, index_pos: int) -> dict[str, Any]:
        ids, sample_id, domain_id = self.read_tokens(index_pos)
        return {
            "index_pos": sample_id,
            "token_ids": ids,
            "sample_id": sample_id,
            "group_id": sample_id,
            "source_id": 0,
            "domain_id": domain_id,
        }

    def close(self) -> None:
        for sp in (self._train, self._heldout):
            fd = sp.get("fd")
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                sp["fd"] = None


def open_indexed_backend(
    index_dir: os.PathLike[str] | str,
    eligibility_dir: Optional[os.PathLike[str] | str] = None,
    tokenizer: Any = None,
    tokenizer_path: Optional[os.PathLike[str] | str] = None,
) -> DocumentBackend:
    """Auto-detect and open ``jsonl_indexed``, ``token_indexed``, ``parquet_stream``, or ``mindlm_indexed_pretrain_v1``."""
    from pipeline.backends import JsonlIndexedBackend
    from pipeline.parquet_stream import ParquetStreamBackend

    manifest_path = Path(index_dir) / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        btype = manifest.get("backend_type")
        if btype == "token_indexed":
            return TokenIndexedBackend(index_dir, tokenizer=tokenizer, tokenizer_path=tokenizer_path)
        if btype == "jsonl_indexed":
            return JsonlIndexedBackend(index_dir, eligibility_dir=eligibility_dir)
        if btype == "parquet_stream":
            return ParquetStreamBackend(index_dir)
        raise ValueError(f"unsupported backend_type in {manifest_path}: {btype!r}")

    megatron_meta = _resolve_megatron_meta_path(index_dir)
    if megatron_meta is not None:
        return MegatronIndexedBackend(
            megatron_meta,
            tokenizer=tokenizer,
            tokenizer_path=tokenizer_path,
        )

    raise FileNotFoundError(manifest_path)
