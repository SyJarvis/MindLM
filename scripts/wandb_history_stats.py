#!/usr/bin/env python3
"""Report what a wandb `.wandb` datastore actually contains.

Read-only: it walks the leveldb log framing and decodes each Record protobuf,
so it is safe to run against a file a trainer is still appending to. Useful for
answering "did every update log one history row, or two?" without uploading.

Usage:
    wandb_history_stats.py <path-to-run.wandb>
"""

from __future__ import annotations

import collections
import struct
import sys
import zlib

HEADER_LEN = 7
BLOCK_LEN = 32768
FULL, FIRST, MIDDLE, LAST = 1, 2, 3, 4


class Incomplete(Exception):
    pass


class Corrupt(Exception):
    pass


class Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.crc = {
            t: zlib.crc32(bytes(chr(t), "iso8859-1")) & 0xFFFFFFFF
            for t in (FULL, FIRST, MIDDLE, LAST)
        }

    def _skip_padding(self) -> None:
        offset = self.pos % BLOCK_LEN
        space = BLOCK_LEN - offset
        if space < HEADER_LEN:
            pad = self.data[self.pos:self.pos + space]
            if len(pad) != space:
                raise Incomplete
            if pad.strip(b"\x00"):
                raise Corrupt("non-zero padding")
            self.pos += space

    def _record(self) -> tuple[int, bytes]:
        header = self.data[self.pos:self.pos + HEADER_LEN]
        if len(header) != HEADER_LEN:
            raise Incomplete
        checksum, length, dtype = struct.unpack("<IHB", header)
        if dtype not in self.crc:
            raise Corrupt(f"bad type {dtype}")
        start = self.pos + HEADER_LEN
        payload = self.data[start:start + length]
        if len(payload) != length:
            raise Incomplete
        if zlib.crc32(payload, self.crc[dtype]) & 0xFFFFFFFF != checksum:
            raise Corrupt("checksum mismatch")
        self.pos = start + length
        return dtype, payload

    def records(self):
        if self.data[:4] != b":W&B":
            raise Corrupt("not a wandb datastore")
        self.pos = HEADER_LEN
        while True:
            try:
                self._skip_padding()
                dtype, payload = self._record()
                if dtype == FIRST:
                    while True:
                        self._skip_padding()
                        inner, chunk = self._record()
                        payload += chunk
                        if inner == LAST:
                            break
                        if inner != MIDDLE:
                            raise Corrupt(f"type {inner} in fragment")
                elif dtype != FULL:
                    raise Corrupt(f"record starts with {dtype}")
            except (Incomplete, Corrupt):
                return
            yield payload


def main() -> int:
    from wandb.proto import wandb_internal_pb2 as pb

    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    path = sys.argv[1]

    with open(path, "rb") as handle:
        data = handle.read()

    kinds = collections.Counter()
    keys: dict[str, int] = collections.Counter()
    steps: list[int] = []

    for payload in Reader(data).records():
        record = pb.Record()
        try:
            record.ParseFromString(payload)
        except Exception:
            kinds["undecodable"] += 1
            continue
        which = record.WhichOneof("record_type") or "unknown"
        kinds[which] += 1
        if which == "history":
            items = {item.key: item for item in record.history.item}
            for name in items:
                keys[name] += 1
            step = items.get("_step") or items.get("global_update") or items.get("update")
            if step is not None:
                steps.append(step.value_json if hasattr(step, "value_json") else 0)

    print(f"file={path}")
    print(f"bytes={len(data)} total_records={sum(kinds.values())}")
    print(f"record_types={dict(kinds)}")
    print(f"history_rows_with_step_field={len(steps)}")
    if steps:
        nums = [int(s) for s in steps if s not in ("", None, "null")]
        if nums:
            print(f"step_field: min={min(nums)} max={max(nums)} distinct={len(set(nums))}")
            dupes = len(nums) - len(set(nums))
            print(f"duplicate_step_values={dupes}")
    print(f"history_item_keys={dict(keys)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
