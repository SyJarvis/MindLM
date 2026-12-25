#!/usr/bin/env python3
"""Deterministic, bounded-window JSONL tokenization and fixed-width packing.

Train/heldout assignment uses a normalized text-prefix hash. Each split sorts
fixed-size windows by a seeded text hash, then tokenizes the original documents
without truncation. Records contain seq_len + 1 real tokens; the final short
remainder is discarded. Offline preparation and online training share this path.
"""
import hashlib
import json
import unicodedata
from collections import Counter, deque
from pathlib import Path

WINDOW_ROWS = 50_000


def normalize_text(text):
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def document_keys(text, seed, prefix_chars, heldout_ppm):
    normalized = normalize_text(text)
    full_hash = hashlib.sha256(normalized.encode("utf-8")).digest()
    prefix = " ".join(normalized.split())[:prefix_chars]
    group_hash = hashlib.sha256(prefix.encode("utf-8")).digest()
    seed_bytes = str(seed).encode("ascii")
    split_hash = hashlib.sha256(seed_bytes + b"/heldout/" + group_hash).digest()
    heldout = int.from_bytes(split_hash[:8], "big") < (heldout_ppm * 2**64 // 1_000_000)
    order_hash = hashlib.sha256(seed_bytes + b"/mix/" + full_hash).digest()
    return full_hash, group_hash, heldout, order_hash


def resolve_boundary_token(tokenizer, requested=None):
    if requested is None:
        # Qwen separates raw-document termination from chat-message EOS.
        special_tokens = getattr(tokenizer, "all_special_tokens", [])
        token = "<|endoftext|>" if "<|endoftext|>" in special_tokens else tokenizer.eos_token
    else:
        token = requested
    if not isinstance(token, str) or not token or token not in tokenizer.get_vocab():
        raise ValueError(f"tokenizer does not contain boundary token {token!r}")
    token_id = tokenizer.convert_tokens_to_ids(token)
    if type(token_id) is not int or not 0 <= token_id < len(tokenizer):
        raise ValueError(f"invalid boundary token id: {token_id!r}")
    return token, token_id


class StreamPacker:
    """Pack complete documents without padding or document-length truncation."""

    def __init__(self, seq_len, vocab_size, boundary_token_id):
        if type(seq_len) is not int or seq_len < 1:
            raise ValueError("seq_len must be a positive integer")
        if type(vocab_size) is not int or not 0 < vocab_size <= 2**32:
            raise ValueError("vocab_size must fit uint32 token ids")
        if type(boundary_token_id) is not int or not 0 <= boundary_token_id < vocab_size:
            raise ValueError("boundary_token_id must be inside the vocabulary")
        self.seq_len = seq_len
        self.width = seq_len + 1
        self.vocab_size = vocab_size
        self.boundary_token_id = boundary_token_id
        self.buffer = deque()
        self.records = 0
        self.stats = Counter()

    def append(self, token_ids):
        if not token_ids:
            self.stats["empty_documents"] += 1
            return
        if any(type(token) is not int or not 0 <= token < self.vocab_size for token in token_ids):
            raise ValueError("token id outside vocabulary")
        self.stats["source_tokens"] += len(token_ids)
        self.buffer.extend(token_ids)
        if token_ids[-1] != self.boundary_token_id:
            self.buffer.append(self.boundary_token_id)
            self.stats["boundary_appended"] += 1
        self.stats["documents"] += 1

    def take_records(self):
        """Yield complete records, retaining only the unconsumed tokens."""
        while len(self.buffer) >= self.width:
            record = [self.buffer.popleft() for _ in range(self.width)]
            self.records += 1
            yield record

    @property
    def tail_tokens(self):
        return len(self.buffer)


class StreamingPretrainLoader:
    """Read one split in a repeatable order without caching the whole corpus.

    Construction performs no tokenization. ``stats`` describes the most recent
    stream; discarded_tail_tokens is populated only after a complete scan.
    """

    def __init__(self, corpus_path, tokenizer, seq_len=4096, seed=1337,
                 prefix_chars=30, heldout_ppm=5000, boundary_token_id=None,
                 window_rows=WINDOW_ROWS, sources=None, rank=0, world_size=1):
        for name, value in (("prefix_chars", prefix_chars), ("window_rows", window_rows)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        if type(heldout_ppm) is not int or not 0 < heldout_ppm < 1_000_000:
            raise ValueError("heldout_ppm must be between 1 and 999999")
        if type(world_size) is not int or world_size < 1 or type(rank) is not int or not 0 <= rank < world_size:
            raise ValueError("rank must be within a positive world_size")
        self.rank = rank
        self.world_size = world_size
        self.corpus_path = Path(corpus_path)
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.seed = seed
        self.prefix_chars = prefix_chars
        self.heldout_ppm = heldout_ppm
        self.vocab_size = len(tokenizer)
        if boundary_token_id is None:
            _, boundary_token_id = resolve_boundary_token(tokenizer)
        StreamPacker(seq_len, self.vocab_size, boundary_token_id)
        self.boundary_token_id = boundary_token_id
        self.window_rows = window_rows
        self.sources = tuple(sources) if sources is not None else None
        self.stats = Counter()

    def _scan_row(self, row_bytes, line_number):
        try:
            obj = json.loads(row_bytes)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"{self.corpus_path}: line {line_number}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict) or not isinstance(obj.get("text"), str):
            raise ValueError(f"{self.corpus_path}: line {line_number}: expected an object with string text")
        # The mainline corpus contains only text. Extra fields are optional.
        if self.sources is not None and obj.get("source") not in self.sources:
            return None
        return obj["text"]

    def stream(self, split="train", max_records=None):
        """Yield token lists of width seq_len + 1, limited from the split start."""
        if split not in ("train", "heldout"):
            raise ValueError("split must be train or heldout")
        if max_records is not None and (type(max_records) is not int or max_records < 1):
            raise ValueError("max_records must be a positive integer or None")
        packer = StreamPacker(self.seq_len, self.vocab_size, self.boundary_token_id)
        self.stats.clear()
        window = []
        emitted = 0
        exhausted = False

        def encode_window():
            for _order, _full, text, line_number in sorted(window, key=lambda row: (row[0], row[1])):
                try:
                    ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
                    packer.append(ids)
                except (TypeError, ValueError, KeyError) as exc:
                    raise ValueError(f"{self.corpus_path}: line {line_number}: tokenization failed: {exc}") from exc
                yield from packer.take_records()

        try:
            with self.corpus_path.open("rb", buffering=1024 * 1024) as stream:
                for line_number, raw in enumerate(stream, 1):
                    # Partition source documents before JSON parsing and tokenization.
                    if (line_number - 1) % self.world_size != self.rank:
                        continue
                    self.stats["rows_read"] += 1
                    text = self._scan_row(raw, line_number)
                    if text is None:
                        self.stats["source_filtered_rows"] += 1
                        continue
                    if not text:
                        self.stats["empty_text_rows"] += 1
                        continue
                    full_hash, _group_hash, heldout, order_hash = document_keys(
                        text, self.seed, self.prefix_chars, self.heldout_ppm)
                    if (split == "heldout") != bool(heldout):
                        continue
                    window.append((order_hash, full_hash, text, line_number))
                    if len(window) >= self.window_rows:
                        for record in encode_window():
                            emitted += 1
                            yield record
                            if max_records is not None and emitted >= max_records:
                                return
                        window.clear()
            for record in encode_window():
                emitted += 1
                yield record
                if max_records is not None and emitted >= max_records:
                    return
            exhausted = True
        finally:
            self.stats.update(packer.stats)
            self.stats["num_sequences"] = emitted
            self.stats["packed_tokens"] = emitted * (self.seq_len + 1)
            self.stats["stream_tokens"] = packer.stats["source_tokens"] + packer.stats["boundary_appended"]
            self.stats["discarded_tail_tokens"] = packer.tail_tokens if exhausted else 0
            self.stats["exhausted"] = exhausted
