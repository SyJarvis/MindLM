"""Single-process, immutable token cache for the v3 800M raw-line split."""

import hashlib
import json
import math
import os
from pathlib import Path
import random
import sqlite3
import struct
import sys

import numpy as np
import torch
from torch.utils.data import Dataset

from .blocks import build_block_sample


VERSION = 1
BLOCK_CAUSAL_RECIPE = "block_causal_1024"
BLOCK_CAUSAL_CONTEXT = 1024
BLOCK_CAUSAL_SIZE = 16
BLOCK_SAMPLING_MODES = ("random_two", "all_blocks")
MASK_SAMPLING_MODES = ("full_partial_50pct", "uniform_context", "uniform_1_to_b")
TOTAL_ROWS = 8468827
TRAIN_ROWS = 7621944
INDEX = struct.Struct("<QI")
INDEX_DTYPE = [("offset", "<u8"), ("length", "<u4")]
CACHE_FILES = ("train.tokens", "train.index", "holdout.tokens", "holdout.index")
PARQUET_CACHE_VERSION = 3


def file_sha(path):
    with open(path, "rb") as file:
        return stream_sha(file)


def stream_sha(file):
    digest = hashlib.sha256()
    for chunk in iter(lambda: file.read(4 * 1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def tokenizer_sha(path):
    digest = hashlib.sha256()
    for item in sorted(entry for entry in path.rglob("*") if entry.is_file()):
        digest.update(str(item.relative_to(path)).encode())
        with item.open("rb") as file:
            for chunk in iter(lambda: file.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def prepare(path, cache, data, total_rows=TOTAL_ROWS, train_rows=TRAIN_ROWS, eval_rows=256, recipe="legacy"):
    """Create once; verify and reuse complete identical caches, reject collisions."""
    if not 0 < train_rows < total_rows or eval_rows < 1:
        raise ValueError("invalid split or evaluation size")
    if sys.byteorder != "little":
        raise RuntimeError("token cache requires a little-endian host")
    if recipe not in ("legacy", BLOCK_CAUSAL_RECIPE):
        raise ValueError("unknown pretraining recipe")
    block_causal = recipe == BLOCK_CAUSAL_RECIPE
    protocol = {"version": VERSION}
    if block_causal:
        eos = data.tokenizer.eos_token_id
        if (data.config.max_seq_len != BLOCK_CAUSAL_CONTEXT or type(eos) is not int
                or not 0 <= eos < data.config.vocab_size or eos == data.config.mask_token_id):
            raise ValueError("block-causal cache requires 1024 context and a valid tokenizer EOS")
        protocol = {"version": 2, "pretrain_recipe": recipe, "eos_id": eos}
    if os.path.exists(cache):
        manifest_path = os.path.join(cache, "manifest.json")
        if not os.path.isfile(manifest_path):
            raise FileExistsError(f"incomplete or occupied cache directory: {cache}")
        with open(manifest_path, encoding="utf-8") as file:
            existing = json.load(file)
        token_path = Path(data.config.tokenizer_path)
        if (any(existing.get(k) != v for k, v in protocol.items()) or existing.get("total_rows") != total_rows or
                existing.get("train_rows") != train_rows or existing.get("eval_rows") != eval_rows or
                existing.get("vocab_size") != data.config.vocab_size or
                existing.get("max_seq_len") != data.config.max_seq_len or
                existing.get("tokenizer_sha256") != tokenizer_sha(token_path) or
                existing.get("raw_sha256") != file_sha(path) or
                set(existing.get("file_sha256", {})) !=
                {"train.tokens", "train.index", "holdout.tokens", "holdout.index"} or
                any(file_sha(os.path.join(cache, name)) != sha
                    for name, sha in existing["file_sha256"].items())):
            raise FileExistsError(f"cache collision or corruption: {cache}")
        return existing
    os.mkdir(cache)
    db = sqlite3.connect(os.path.join(cache, "seen.sqlite3"))
    db.execute("PRAGMA synchronous=OFF")  # disposable scratch DB; manifest is published only after success
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY, text BLOB NOT NULL, split INTEGER NOT NULL)")
    counts = dict(raw_rows=0, train=0, holdout=0, invalid=0, short=0,
                  train_duplicates=0, holdout_train_duplicates=0, holdout_duplicates=0)
    if block_causal:
        counts.update(embedded_special=0, documents_with_eos=0, documents_without_eos_at_cap=0)
    raw_sha = hashlib.sha256()
    text_sha = {name: hashlib.sha256() for name in ("train", "holdout")}
    try:
        with open(path, "rb") as source, \
             open(os.path.join(cache, "train.tokens"), "wb") as train_tokens, \
             open(os.path.join(cache, "train.index"), "wb") as train_index, \
             open(os.path.join(cache, "holdout.tokens"), "wb") as eval_tokens, \
             open(os.path.join(cache, "holdout.index"), "wb") as eval_index:
            files = ((train_tokens, train_index), (eval_tokens, eval_index))
            for row, raw in enumerate(source):
                raw_sha.update(raw)
                counts["raw_rows"] += 1
                if row >= total_rows:
                    continue  # still hash and count the complete source
                name = "train" if row < train_rows else "holdout"
                try:
                    text = json.loads(raw)["text"]
                    if not isinstance(text, str) or not text:
                        raise ValueError("missing text")
                except (ValueError, KeyError, TypeError, UnicodeDecodeError):
                    counts["invalid"] += 1
                    continue
                try:
                    encoded = text.encode("utf-8")
                except UnicodeEncodeError:
                    counts["invalid"] += 1
                    continue
                digest = hashlib.sha256(encoded).digest()
                previous = db.execute("SELECT text, split FROM seen WHERE digest=?", (digest,)).fetchone()
                if previous is not None:
                    if previous[0] != encoded:
                        raise ValueError("SHA-256 collision between distinct original texts")
                    key = ("train_duplicates" if name == "train" else
                           "holdout_train_duplicates" if previous[1] == 0 else "holdout_duplicates")
                    counts[key] += 1
                    continue
                if block_causal:
                    # One lookahead distinguishes a genuine terminal EOS from an embedded delimiter.
                    limit = data.config.max_seq_len
                    ids = data.encode(text, max_len=limit + 1)
                    complete_eos = 0 < len(ids) <= limit and ids[-1] == eos
                    content = ids[:-1] if complete_eos else ids[:limit]
                    if eos in content or data.config.mask_token_id in content:
                        counts["embedded_special"] += 1
                        continue
                    if len(content) < 4:
                        counts["short"] += 1
                        continue
                    ids = content + [eos] if len(content) < limit else content
                    counts["documents_with_eos" if ids[-1] == eos else "documents_without_eos_at_cap"] += 1
                else:
                    ids = data.encode(text, max_len=data.config.max_seq_len)
                if len(ids) < 4:
                    counts["short"] += 1
                    continue
                db.execute("INSERT INTO seen VALUES (?, ?, ?)", (digest, encoded, 0 if name == "train" else 1))
                if row % 10000 == 0:
                    db.commit()
                if any(not isinstance(token, int) or token < 0 or token >= data.config.vocab_size for token in ids):
                    raise ValueError(f"invalid token ID at raw row {row + 1}")
                counts[name] += 1
                text_sha[name].update(INDEX.pack(row, len(encoded)))
                text_sha[name].update(encoded)
                if name == "holdout" and counts[name] > eval_rows:
                    continue
                tokens, index = files[name == "holdout"]
                index.write(INDEX.pack(tokens.tell() // 2, len(ids)))
                tokens.write(np.asarray(ids, dtype="<u2").tobytes())
            if counts["raw_rows"] != total_rows or counts["holdout"] < eval_rows or not counts["train"]:
                raise ValueError(f"expected {total_rows} raw rows, >= {eval_rows} valid holdout; got {counts}")
        db.close()
        os.unlink(os.path.join(cache, "seen.sqlite3"))
        tokenizer_dir = Path(data.config.tokenizer_path)
        manifest = {**protocol, "raw_sha256": raw_sha.hexdigest(),
                    "text_sha256": {name: digest.hexdigest() for name, digest in text_sha.items()},
                    "stats": counts, "train_rows": train_rows, "total_rows": total_rows,
                    "eval_rows": eval_rows, "tokenizer_path": str(tokenizer_dir.resolve()),
                    "tokenizer_sha256": tokenizer_sha(tokenizer_dir),
                    "vocab_size": data.config.vocab_size, "max_seq_len": data.config.max_seq_len}
        manifest["file_sha256"] = {}
        for name in ("train.tokens", "train.index", "holdout.tokens", "holdout.index"):
            manifest["file_sha256"][name] = file_sha(os.path.join(cache, name))
        with open(os.path.join(cache, "manifest.json"), "x", encoding="utf-8") as file:
            json.dump(manifest, file, sort_keys=True, indent=2)
            file.flush()
            os.fsync(file.fileno())
        directory = os.open(cache, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return manifest
    finally:
        db.close()


class CachedBlocks(Dataset):
    def __init__(self, cache, split, block_size, mask_id, seed=0, recipe="legacy", *,
                 block_sampling="random_two", mask_sampling="full_partial_50pct", holdout=None):
        if block_sampling not in BLOCK_SAMPLING_MODES:
            raise ValueError("unknown block sampling mode")
        if block_sampling != "random_two" and recipe != BLOCK_CAUSAL_RECIPE:
            raise ValueError("all_blocks sampling requires block_causal_1024")
        if mask_sampling not in MASK_SAMPLING_MODES:
            raise ValueError("unknown mask sampling mode")
        if mask_sampling != "full_partial_50pct" and recipe != BLOCK_CAUSAL_RECIPE:
            raise ValueError("uniform_context sampling requires block_causal_1024")
        if holdout is not None:
            if cache is not None or split != "holdout":
                raise ValueError("in-memory holdout requires split=holdout and no cache")
            self.index, self.tokens = holdout
        else:
            manifest_path = Path(cache) / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
            dtype = "<u2"
            if manifest.get("version") == PARQUET_CACHE_VERSION:
                if (manifest.get("token_dtype") != "<u4" or manifest.get("mask_id") != mask_id
                        or manifest.get("pretrain_recipe") != recipe):
                    raise ValueError("Parquet cache token type, mask or recipe mismatch")
                dtype = "<u4"
            self.index = np.memmap(os.path.join(cache, split + ".index"), dtype=INDEX_DTYPE, mode="r")
            self.tokens = np.memmap(os.path.join(cache, split + ".tokens"), dtype=dtype, mode="r")
        self.block_size, self.mask_id, self.seed, self.epoch = block_size, mask_id, seed, 0
        if (recipe not in ("legacy", BLOCK_CAUSAL_RECIPE)
                or (recipe == BLOCK_CAUSAL_RECIPE
                    and (type(block_size) is not int or block_size < 1 or BLOCK_CAUSAL_CONTEXT % block_size))):
            raise ValueError("invalid pretraining recipe or block size")
        self.recipe = recipe
        self.block_sampling = block_sampling
        self.mask_sampling = (mask_sampling if (split == "train" or mask_sampling == "uniform_1_to_b")
                              else "full_partial_50pct")
        self._block_ends = None
        if block_sampling == "all_blocks":
            lengths = self.index["length"].astype(np.int64)
            self._block_ends = np.cumsum((lengths + block_size - 1) // block_size)

    def __len__(self):
        if self._block_ends is not None:
            return int(self._block_ends[-1])
        return len(self.index) * 2

    def __getitem__(self, index):
        if self._block_ends is None:
            document = index // 2
        else:
            if not 0 <= index < len(self):
                raise IndexError(index)
            document = int(self._block_ends.searchsorted(index, side="right"))
        offset, length = self.index[document]
        ids = torch.from_numpy(np.array(self.tokens[int(offset):int(offset) + int(length)], dtype=np.int64))
        rng = random.Random((self.seed * 1000003 + self.epoch * 1000000007 + index) & ((1 << 64) - 1))
        n = len(ids)
        if self.recipe == BLOCK_CAUSAL_RECIPE:
            width = self.block_size
            if self._block_ends is None:
                # Preserve the historical two-window random trajectory exactly.
                prefix = rng.randrange((n + width - 1) // width) * width
            else:
                previous_end = int(self._block_ends[document - 1]) if document else 0
                prefix = (index - previous_end) * width
            size = min(width, n - prefix)
            if self.mask_sampling == "uniform_context":
                # A first block has no history. Keep one real token visible there.
                maximum = size if prefix else size - 1
                if maximum < 1:
                    raise ValueError("uniform_context needs at least two tokens in the first block")
                masked_count = rng.randint(1, maximum)
            elif self.mask_sampling == "uniform_1_to_b":
                masked_count = rng.randint(1, size)
            else:
                # Avoid binding full masks to even block positions in all_blocks.
                # Preserve the historical random_two draws exactly.
                full = ((self.epoch % 2 == index % 2 if self._block_ends is None
                         else rng.random() < 0.5) or size == 1)
                masked_count = size if full else rng.randint(1, size - 1)
            positions = range(size) if masked_count == size else rng.sample(range(size), masked_count)
            if size < width:
                ids = torch.cat((ids, ids.new_full((width - size,), self.mask_id)))
            sample = build_block_sample(ids, prefix, width, positions, self.mask_id, allow_empty_prefix=True)
            inputs, targets, pred, time, valid_length = sample
            time.fill_(masked_count / size)
            return inputs, targets, pred, time, valid_length, torch.arange(valid_length) // width
        full = self.epoch % 2 == index % 2 or self.block_size == 1
        upper = min(16, n - 1) if index % 2 == 0 else n - 1
        if not full:
            upper = min(upper, n - 2)
        prefix = rng.randint(1, upper)
        length = min(self.block_size, n - prefix)
        positions = range(length) if full else rng.sample(range(length), rng.randint(1, length - 1))
        return build_block_sample(ids, prefix, self.block_size, positions, self.mask_id)


def epoch_indices(n, seed, epoch):
    """A reproducible bijection of [0,n); no permutation array or sampler padding."""
    rng = random.Random(seed + epoch)
    a = rng.randrange(1, n)
    while math.gcd(a, n) != 1:
        a = rng.randrange(1, n)
    return a, rng.randrange(n)
