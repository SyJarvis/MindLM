"""Immutable full-document training cache with the historical 1024-token holdout."""

import argparse
from contextlib import ExitStack, closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import Dataset

from . import config
from .pretrain_data import (BLOCK_CAUSAL_CONTEXT as EVAL_SEQ_LEN, BLOCK_CAUSAL_SIZE as BLOCK_SIZE,
                            CACHE_FILES, INDEX, INDEX_DTYPE, TOTAL_ROWS, TRAIN_ROWS, file_sha, tokenizer_sha)


VERSION = 4
RECIPE = "packed_2048_v4"
RECIPE_V5 = "packed_2048_v5"
MINDLM_INDEXED_FORMAT = "mindlm_indexed_pretrain_v1"
MASK_SAMPLING_MODES = ("full_partial_50pct", "uniform_1_to_b")
SEQ_LEN = 2048
_PROTOCOL = dict(version=VERSION, pretrain_recipe=RECIPE, max_seq_len=SEQ_LEN,
                 eval_max_seq_len=EVAL_SEQ_LEN, block_size=BLOCK_SIZE, token_dtype="<u2")
_REJECTED = ("invalid", "short", "embedded_special", "train_late_special", "train_duplicates",
             "holdout_train_duplicates", "holdout_duplicates")


def _sha256(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def validate_protocol(m):
    """Check the format and split without opening the training files."""
    if not isinstance(m, dict):
        raise ValueError("expected a packed_2048_v4 cache")
    indexed = m.get("source_format") == MINDLM_INDEXED_FORMAT
    v5_indexed = indexed and m.get("pretrain_recipe") == RECIPE_V5
    if v5_indexed:
        block_size = m.get("block_size")
        if (type(block_size) is not int or block_size < 1
                or SEQ_LEN % block_size or EVAL_SEQ_LEN % block_size):
            raise ValueError("invalid V5 block_size")
        protocol = dict(_PROTOCOL, pretrain_recipe=RECIPE_V5, block_size=block_size, token_dtype="<i4")
    else:
        protocol = dict(_PROTOCOL, token_dtype="<i4") if indexed else _PROTOCOL
    if any(m.get(k) != v for k, v in protocol.items()):
        raise ValueError("expected a packed_2048_v4 cache")
    fields = ("total_rows", "train_rows", "eval_rows", "vocab_size", "mask_id", "eos_id")
    if (any(type(m.get(k)) is not int for k in fields)
            or not 0 < m["train_rows"] < m["total_rows"]
            or not 0 < m["eval_rows"] <= m["total_rows"] - m["train_rows"]
            or not 0 <= m["eos_id"] < m["vocab_size"]
            or not 0 <= m["mask_id"] < m["vocab_size"] or m["mask_id"] == m["eos_id"]):
        raise ValueError("invalid raw split, vocabulary, MASK or EOS")
    if not indexed:
        if "source_format" in m or "selection" in m or m["vocab_size"] > 65536:
            raise ValueError("expected a uint16 JSONL cache")
        return
    if (m["vocab_size"] != config.QWEN3_VOCAB_SIZE + 1 or m["mask_id"] != config.QWEN3_VOCAB_SIZE
            or m["eos_id"] != config.QWEN3_EOT_ID or m.get("tokenizer_sha256") != config.QWEN3_TOKENIZER_SHA256
            or m.get("indexed_tokenizer_sha256") != config.QWEN3_INDEXED_SHA256 or not _sha256(m.get("raw_sha256"))):
        raise ValueError("indexed Qwen3 vocabulary, MASK, EOT or fingerprint mismatch")
    sel = m.get("selection")
    fields = ("world_size", "global_batch_size", "max_updates")
    if (not isinstance(sel, dict) or type(sel.get("seed")) is not int
            or type(sel.get("epoch")) is not int or sel["epoch"] != 0
            or any(type(sel.get(k)) is not int or sel[k] <= 0 for k in fields)
            or sel["world_size"] > m["train_rows"] or sel["global_batch_size"] % sel["world_size"]
            or not _sha256(sel.get("permutation_sha256"))):
        raise ValueError("invalid indexed document selection")
    files = m.get("source_file_sha256")
    if (m.get("source_bins_verified") is not False
            or not _sha256(m.get("source_meta_sha256")) or not _sha256(m.get("holdout_sha256"))
            or not isinstance(files, dict) or set(files) != {"train.bin", "train.idx", "heldout.bin", "heldout.idx"}
            or not all(map(_sha256, files.values()))):
        raise ValueError("invalid indexed source checksums")


def _batches(stream, digest, counts):
    batch, size, offset = [], 0, 0
    for row, raw in enumerate(stream):
        digest.update(raw)
        counts["raw_rows"] += 1
        start, offset = offset, offset + len(raw)
        try:
            text = json.loads(raw)["text"]
            if not isinstance(text, str) or not text:
                raise ValueError("empty text")
            encoded = text.encode("utf-8")
        except (KeyError, ValueError, TypeError, UnicodeError):
            counts["invalid"] += 1
            continue
        batch.append((row, start, text, encoded))
        size += len(encoded)
        if len(batch) >= 1024 or size >= 4 * 1024 * 1024:
            yield batch
            batch, size = [], 0
    if batch:
        yield batch


def _encode(data, texts):
    if getattr(data.tokenizer, "is_fast", False):
        # The fast tokenizer parallelizes the batch on its native thread pool.
        rows = data.tokenizer(texts, add_special_tokens=False, truncation=False, padding=False,
                              return_attention_mask=False, return_token_type_ids=False, verbose=False)["input_ids"]
        if len(rows) != len(texts) or rows[0] != data.encode(texts[0], max_len=2**32):
            raise ValueError("batch tokenization differs from MiniDLLMData.encode")
        return rows
    return [data.encode(text, max_len=2**32) for text in texts]


def _materialize(path, stage, data, manifest):
    eos, mask = manifest["eos_id"], manifest["mask_id"]
    counts = dict(raw_rows=0, train=0, holdout=0, train_blocks=0, train_tokens=0, holdout_tokens=0,
                  **dict.fromkeys(_REJECTED, 0))
    raw_sha = hashlib.sha256()
    text_sha = {key: hashlib.sha256() for key in ("train", "holdout")}
    with ExitStack() as stack:
        source = stack.enter_context(open(path, "rb"))
        previous = stack.enter_context(open(path, "rb"))
        files = {name: stack.enter_context((stage / name).open("xb")) for name in CACHE_FILES}
        # Keep only digests and source offsets on disk. Verify collisions against the raw line.
        db = stack.enter_context(closing(sqlite3.connect(stage.parent / "seen.sqlite3")))
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute("PRAGMA cache_size=-262144")
        db.execute("CREATE TABLE seen (sha BLOB PRIMARY KEY, offset INTEGER, train INTEGER) WITHOUT ROWID")
        for batch in _batches(source, raw_sha, counts):
            if counts["raw_rows"] > manifest["total_rows"]:
                raise ValueError("too many raw rows")
            tokenized = _encode(data, [item[2] for item in batch])
            for (row, start, text, encoded), ids in zip(batch, tokenized):
                train = row < manifest["train_rows"]
                split = "train" if train else "holdout"
                body = ids[:-1] if ids and ids[-1] == eos else ids
                prefix = body[:EVAL_SEQ_LEN]
                if eos in prefix or mask in prefix:
                    counts["embedded_special"] += 1
                    continue
                if len(prefix) < 4:
                    counts["short"] += 1
                    continue
                sha = hashlib.sha256(encoded).digest()
                if not db.execute("INSERT OR IGNORE INTO seen VALUES (?,?,?)", (sha, start, train)).rowcount:
                    old, was_train = db.execute("SELECT offset, train FROM seen WHERE sha=?", (sha,)).fetchone()
                    previous.seek(old)
                    if json.loads(previous.readline())["text"] != text:
                        raise ValueError("SHA-256 collision between distinct texts")
                    key = "train_duplicates" if train else (
                        "holdout_train_duplicates" if was_train else "holdout_duplicates")
                    counts[key] += 1
                    continue
                # Record the old split membership before inspecting the newly exposed suffix.
                if train and (eos in body[EVAL_SEQ_LEN:] or mask in body[EVAL_SEQ_LEN:]):
                    counts["train_late_special"] += 1
                    continue
                content = body if train else prefix
                stored = content + [eos] if train or len(content) < EVAL_SEQ_LEN else content
                values = np.asarray(stored)
                if values.dtype.kind not in "iu" or values.min() < 0 or values.max() >= manifest["vocab_size"]:
                    raise ValueError(f"invalid token ID at raw row {row + 1}")
                counts[split] += 1
                text_sha[split].update(INDEX.pack(row, len(encoded)))
                text_sha[split].update(encoded)
                if not train and counts[split] > manifest["eval_rows"]:
                    continue
                files[split + ".index"].write(INDEX.pack(counts[split + "_tokens"], len(stored)))
                files[split + ".tokens"].write(values.astype("<u2").tobytes())
                counts[split + "_tokens"] += len(stored)
                if train:
                    counts["train_blocks"] += (len(stored) + BLOCK_SIZE - 1) // BLOCK_SIZE
            if counts["raw_rows"] % 100000 < len(batch):
                print(f"[v4] rows={counts['raw_rows']} train_tokens={counts['train_tokens']}", flush=True)
        if counts["raw_rows"] != manifest["total_rows"] or counts["holdout"] < manifest["eval_rows"] or not counts["train"]:
            raise ValueError(f"unexpected raw rows or too few usable documents: {counts}")
        for f in files.values():
            f.flush()
            os.fsync(f.fileno())
    manifest.update(stats=counts, raw_sha256=raw_sha.hexdigest(),
                    text_sha256={key: sha.hexdigest() for key, sha in text_sha.items()})


def prepare_v4(path, cache, data, *, total_rows=TOTAL_ROWS, train_rows=TRAIN_ROWS, eval_rows=256,
               expected_data_sha256=None, expected_tokenizer_sha256=None):
    """Publish a new V4 directory only after verifying the source, tokens and index."""
    cache = Path(cache)
    if os.path.lexists(cache):
        raise FileExistsError(cache)
    tokenizer = Path(data.config.tokenizer_path)
    if not tokenizer.is_dir():
        raise ValueError("tokenizer directory not found")
    fingerprint = tokenizer_sha(tokenizer)
    if expected_tokenizer_sha256 is not None and expected_tokenizer_sha256 != fingerprint:
        raise ValueError("tokenizer SHA-256 mismatch")
    manifest = dict(**_PROTOCOL, train_rows=train_rows, total_rows=total_rows, eval_rows=eval_rows,
                    vocab_size=data.config.vocab_size, mask_id=data.config.mask_token_id,
                    eos_id=data.tokenizer.eos_token_id, tokenizer_sha256=fingerprint)
    validate_protocol(manifest)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache.parent, prefix=f".{cache.name}.") as temporary:
        stage = Path(temporary) / "cache"
        stage.mkdir()
        _materialize(path, stage, data, manifest)
        if expected_data_sha256 is not None and manifest["raw_sha256"] != expected_data_sha256:
            raise ValueError("raw SHA-256 mismatch")
        if tokenizer_sha(tokenizer) != fingerprint:
            raise ValueError("tokenizer changed during preparation")
        manifest["file_sha256"] = {name: file_sha(stage / name) for name in CACHE_FILES}
        with (stage / "manifest.json").open("x") as f:
            json.dump(manifest, f, sort_keys=True, indent=2)
            f.flush()
            os.fsync(f.fileno())
        validate_cache(stage)
        if os.path.lexists(cache):
            raise FileExistsError(cache)
        stage.rename(cache)
    return manifest


def validate_cache(cache):
    """Check both file identity and semantics before training on rank zero."""
    cache = Path(cache)
    m = json.loads((cache / "manifest.json").read_text())
    validate_protocol(m)
    if "source_format" in m:
        raise ValueError("indexed data must be read directly from index_dir")
    stats = m.get("stats")
    text = m.get("text_sha256")
    if (not isinstance(text, dict) or set(text) != {"train", "holdout"}
            or any(not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h)
                   for h in (m.get("raw_sha256"), m.get("tokenizer_sha256"), *text.values()))):
        raise ValueError("missing or invalid source SHA-256")
    counters = ("raw_rows", "train", "holdout", "train_tokens", "train_blocks", "holdout_tokens", *_REJECTED)
    if (not isinstance(stats, dict) or any(type(stats.get(k)) is not int or stats[k] < 0 for k in counters)
            or stats["raw_rows"] != m["total_rows"] or not 0 < stats["train"] <= m["train_rows"]
            or not m["eval_rows"] <= stats["holdout"] <= m["total_rows"] - m["train_rows"]
            or stats["train"] + stats["holdout"] + sum(stats[k] for k in _REJECTED) != m["total_rows"]
            or not isinstance(m.get("file_sha256"), dict) or set(m["file_sha256"]) != set(CACHE_FILES)):
        raise ValueError("cache metadata or split counts differ")
    for name in CACHE_FILES:
        if file_sha(cache / name) != m["file_sha256"][name]:
            raise ValueError(f"cache SHA-256 mismatch: {name}")
    for split, n in (("train", stats["train"]), ("holdout", m["eval_rows"])):
        index = np.memmap(cache / (split + ".index"), mode="r", dtype=INDEX_DTYPE)
        tokens = np.memmap(cache / (split + ".tokens"), mode="r", dtype="<u2")
        lengths = index["length"].astype(np.int64)
        ends = lengths.cumsum()
        if (len(index) != n or lengths.min() < 5 or len(tokens) != stats[split + "_tokens"]
                or ends[-1] != len(tokens) or not np.array_equal(index["offset"], ends - lengths)):
            raise ValueError(f"invalid {split} index or token counts")
        terminal = tokens[ends - 1] == m["eos_id"]
        if split == "train":
            if not terminal.all() or ((lengths + BLOCK_SIZE - 1) // BLOCK_SIZE).sum() != stats["train_blocks"]:
                raise ValueError("invalid terminal EOS or training block count")
        elif lengths.max() > EVAL_SEQ_LEN or not (terminal | (lengths == EVAL_SEQ_LEN)).all():
            raise ValueError("invalid holdout length or terminal EOS")
        eos_count = 0
        for start in range(0, len(tokens), 4_000_000):
            chunk = tokens[start:start + 4_000_000]
            if chunk.max() >= m["vocab_size"] or (chunk == m["mask_id"]).any():
                raise ValueError(f"invalid {split} token or embedded MASK")
            eos_count += int((chunk == m["eos_id"]).sum())
        if eos_count != terminal.sum():
            raise ValueError(f"embedded EOS in {split}")
    return m


def _seed(*parts):
    # MindLM pipeline.contracts.derive_seed_uint64 uses canonical JSON and the first 8 bytes.
    payload = json.dumps(parts, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _mask_row(targets, mask_id, seed, epoch, row, *, block_size=BLOCK_SIZE,
              mask_sampling="full_partial_50pct"):
    # A row's masks depend only on its global coordinates, never on worker or rank.
    if type(block_size) is not int or block_size < 1 or len(targets) % block_size:
        raise ValueError("block_size must be a positive divisor of target length")
    if mask_sampling not in MASK_SAMPLING_MODES:
        raise ValueError(f"unknown mask_sampling: {mask_sampling!r}")
    rng = np.random.Generator(np.random.PCG64(_seed(RECIPE, "mask", seed, epoch, int(row))))
    real = targets.reshape(-1, block_size) != mask_id
    sizes = real.sum(axis=1)
    if mask_sampling == "uniform_1_to_b":
        # Draw k_b ~ Uniform{1, ..., L_b} for each non-empty block; empty blocks get 0.
        counts = np.where(sizes > 0, rng.integers(1, np.maximum(sizes, 1) + 1), 0)
    else:
        full = (sizes <= 1) | (rng.random(len(sizes)) < 0.5)
        counts = np.where(full, sizes, rng.integers(1, np.maximum(sizes, 2)))
    priority = rng.random(real.shape)
    priority[~real] = np.inf
    pred = np.zeros_like(real)
    np.put_along_axis(pred, priority.argsort(axis=1), np.arange(block_size) < counts[:, None], axis=1)
    return torch.from_numpy(pred.ravel())


class PackedDataset(Dataset):
    """Global document permutation, packed before sharding. Validate once on rank zero."""

    def __init__(self, cache, seed=1337, epoch=0, *, seq_len=SEQ_LEN):
        if type(seed) is not int or type(epoch) is not int or epoch < 0:
            raise ValueError("expected integer seed and nonnegative integer epoch")
        if type(seq_len) is not int or not 0 < seq_len <= SEQ_LEN or seq_len % BLOCK_SIZE:
            raise ValueError("seq_len must contain whole 16-token blocks up to 2048")
        cache = Path(cache)
        self.manifest = json.loads((cache / "manifest.json").read_text())
        validate_protocol(self.manifest)
        if "source_format" in self.manifest:
            raise ValueError("use IndexedDataset for indexed data")
        self.index = np.memmap(cache / "train.index", mode="r", dtype=INDEX_DTYPE)
        self.tokens = np.memmap(cache / "train.tokens", mode="r", dtype="<u2")
        self.seed, self.epoch, self.seq_len = seed, epoch, seq_len
        self.mask_id = self.manifest["mask_id"]
        self.blocks_per_row = seq_len // BLOCK_SIZE

        # Match MindLM's natural global epoch plan, including raw uint64 array hashes.
        n = len(self.index)
        base_hash = hashlib.sha256(np.arange(n, dtype="<u8")).hexdigest()
        key = _seed("numpy-pcg64-sha256-seed-v1", "global", seed, epoch, n, base_hash)
        rng = np.random.Generator(np.random.PCG64(key))
        self.permutation = rng.permutation(n).astype("<u8", copy=False)
        self.permutation_sha256 = hashlib.sha256(self.permutation).hexdigest()
        lengths = self.index["length"][self.permutation].astype(np.int64)
        self._ends = ((lengths + BLOCK_SIZE - 1) // BLOCK_SIZE).cumsum()
        stats = self.manifest["stats"]
        if (n != stats["train"] or len(self.tokens) != stats["train_tokens"]
                or self._ends[-1] != stats["train_blocks"]):
            raise ValueError("training cache sizes differ from manifest")

    def __len__(self):
        return (int(self._ends[-1]) + self.blocks_per_row - 1) // self.blocks_per_row

    def __getitem__(self, row):
        if not 0 <= row < len(self):
            raise IndexError(row)
        start = row * self.blocks_per_row
        pos = int(self._ends.searchsorted(start, side="right"))
        skip = start - (int(self._ends[pos - 1]) if pos else 0)
        targets = np.full(self.seq_len, self.mask_id, dtype=np.int64)
        doc_ids = np.full(self.blocks_per_row, -1, dtype=np.int64)
        cursor = 0
        while cursor < self.blocks_per_row and pos < len(self.permutation):
            doc = int(self.permutation[pos])
            offset, length = self.index[doc]
            begin = int(offset) + skip * BLOCK_SIZE
            size = min(int(length) - skip * BLOCK_SIZE, self.seq_len - cursor * BLOCK_SIZE)
            blocks = (size + BLOCK_SIZE - 1) // BLOCK_SIZE
            targets[cursor * BLOCK_SIZE:cursor * BLOCK_SIZE + size] = self.tokens[begin:begin + size]
            doc_ids[cursor:cursor + blocks] = doc
            cursor += blocks
            pos += 1
            skip = 0

        pred = _mask_row(targets, self.mask_id, self.seed, self.epoch, row)
        return torch.from_numpy(targets), torch.from_numpy(doc_ids), pred


def main(argv=None):
    from .config import config_800m
    from .tokenizer import MiniDLLMData

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data_path", "tokenizer_path", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--expected_data_sha256", required=True)
    parser.add_argument("--expected_tokenizer_sha256", required=True)
    parser.add_argument("--total_rows", type=int, default=TOTAL_ROWS)
    parser.add_argument("--train_rows", type=int, default=TRAIN_ROWS)
    parser.add_argument("--eval_rows", type=int, default=256)
    args = vars(parser.parse_args(argv))
    cfg = config_800m("cpu")
    cfg.max_seq_len = SEQ_LEN
    tokenizer = args.pop("tokenizer_path")
    if not tokenizer.is_dir() or tokenizer_sha(tokenizer) != args["expected_tokenizer_sha256"]:
        parser.error("tokenizer directory or SHA-256 mismatch")
    cfg.tokenizer_path = str(tokenizer)
    data = MiniDLLMData(cfg)
    result = prepare_v4(args.pop("data_path"), data=data, **args)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
