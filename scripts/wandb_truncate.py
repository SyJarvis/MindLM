#!/usr/bin/env python3
"""Scan a wandb `.wandb` datastore file (leveldb log format) and report, or
optionally truncate, the trailing incomplete record left behind by a killed
process.

Usage:
    wandb_truncate.py <path-to-run.wandb> [--apply]

Without --apply it only reports; with --apply it truncates in place after
writing a `<file>.pre-truncate` backup.
"""

from __future__ import annotations

import shutil
import struct
import sys
import zlib

HEADER_LEN = 7
BLOCK_LEN = 32768
FULL, FIRST, MIDDLE, LAST = 1, 2, 3, 4


class Incomplete(Exception):
    """The file ends before the current logical record is complete."""


class Corrupt(Exception):
    """Bytes do not form a valid record; we cannot resynchronise."""


class Scanner:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.crc = {
            dtype: zlib.crc32(bytes(chr(dtype), "iso8859-1")) & 0xFFFFFFFF
            for dtype in (FULL, FIRST, MIDDLE, LAST)
        }

    def _skip_padding(self) -> None:
        offset = self.pos % BLOCK_LEN
        space_left = BLOCK_LEN - offset
        if space_left < HEADER_LEN:
            pad = self.data[self.pos:self.pos + space_left]
            if len(pad) != space_left:
                raise Incomplete("truncated block padding")
            if pad.strip(b"\x00"):
                raise Corrupt("non-zero block padding")
            self.pos += space_left

    def _read_record(self) -> tuple[int, bytes]:
        header = self.data[self.pos:self.pos + HEADER_LEN]
        if len(header) != HEADER_LEN:
            raise Incomplete("truncated record header")
        checksum, dlength, dtype = struct.unpack("<IHB", header)
        if dtype not in self.crc:
            raise Corrupt(f"unknown record type {dtype}")
        start = self.pos + HEADER_LEN
        payload = self.data[start:start + dlength]
        if len(payload) != dlength:
            raise Incomplete("truncated record payload")
        if zlib.crc32(payload, self.crc[dtype]) & 0xFFFFFFFF != checksum:
            raise Corrupt("record checksum mismatch")
        self.pos = start + dlength
        return dtype, payload

    def scan(self) -> tuple[int, int, str]:
        """Return (complete_records, offset_after_last_complete, note).

        Everything before `offset_after_last_complete` has been CRC-verified.
        Anything after it is unusable: a killed writer stops mid-record, so the
        bytes past the last good record are either a partial record or garbage.
        Both are truncatable; the note records which was seen.
        """
        if self.data[:4] != b":W&B":
            raise Corrupt("not a wandb datastore file")

        self.pos = HEADER_LEN
        complete = 0
        good = HEADER_LEN
        while True:
            try:
                self._skip_padding()
                dtype, _ = self._read_record()
                if dtype == FULL:
                    pass
                elif dtype == FIRST:
                    while True:
                        self._skip_padding()
                        inner, _ = self._read_record()
                        if inner == LAST:
                            break
                        if inner != MIDDLE:
                            raise Corrupt(
                                f"record type {inner} inside fragmented record"
                            )
                else:
                    raise Corrupt(f"record starts with type {dtype}")
            except Incomplete as err:
                if good >= len(self.data):
                    return complete, good, "clean eof"
                return complete, good, f"truncated tail ({err})"
            except Corrupt as err:
                if good >= len(self.data):
                    return complete, good, "clean eof"
                return complete, good, f"unparsable tail ({err})"
            complete += 1
            good = self.pos
            if good >= len(self.data):
                return complete, good, "clean eof"


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    path = sys.argv[1]
    apply = "--apply" in sys.argv[2:]

    with open(path, "rb") as handle:
        data = handle.read()

    count, good, note = Scanner(data).scan()
    print(f"file={path}")
    print(f"size={len(data)} complete_records={count} last_complete_offset={good}")
    print(f"dropped_bytes={len(data) - good} note={note}")

    if good == len(data):
        print("RESULT=already_clean")
        return 0

    if not apply:
        print("RESULT=would_truncate")
        return 1

    backup = path + ".pre-truncate"
    shutil.copy2(path, backup)
    with open(path, "r+b") as handle:
        handle.truncate(good)
    print(f"backup={backup}")
    print(f"RESULT=truncated tail_bytes={len(data) - good}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
