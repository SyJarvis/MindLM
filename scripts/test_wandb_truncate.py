#!/usr/bin/env python3
"""Tests for the wandb datastore tail scanner/truncator.

Run: python3 -m unittest discover -s MindLM/scripts -p 'test_wandb_truncate.py'
"""

import importlib.util
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

SCRIPT = Path(__file__).with_name("wandb_truncate.py")
spec = importlib.util.spec_from_file_location("wandb_truncate", SCRIPT)
wandb_truncate = importlib.util.module_from_spec(spec)
sys.modules["wandb_truncate"] = wandb_truncate
spec.loader.exec_module(wandb_truncate)

HEADER_LEN = wandb_truncate.HEADER_LEN
BLOCK_LEN = wandb_truncate.BLOCK_LEN
FULL = wandb_truncate.FULL
FIRST = wandb_truncate.FIRST
LAST = wandb_truncate.LAST


def _record(payload: bytes, dtype: int) -> bytes:
    crc = zlib.crc32(bytes(chr(dtype), "iso8859-1")) & 0xFFFFFFFF
    checksum = zlib.crc32(payload, crc) & 0xFFFFFFFF
    return struct.pack("<IHB", checksum, len(payload), dtype) + payload


def _header() -> bytes:
    return struct.pack("<4sHB", b":W&B", 0xBEE1, 0)


class ScannerTest(unittest.TestCase):
    def test_clean_file_of_full_records(self):
        data = _header() + b"".join(_record(b"x" * 10, FULL) for _ in range(5))
        count, good, note = wandb_truncate.Scanner(data).scan()
        self.assertEqual((count, good, note), (5, len(data), "clean eof"))

    def test_truncated_payload_is_reported_not_counted(self):
        body = b"".join(_record(b"y" * 20, FULL) for _ in range(3))
        real_end = HEADER_LEN + len(body)
        for junk in (b"z" * 7, b"z" * 3):
            data = _header() + body + junk
            count, good, note = wandb_truncate.Scanner(data).scan()
            self.assertEqual(count, 3)
            self.assertEqual(good, real_end)
            self.assertTrue(
                note.startswith(("truncated tail", "unparsable tail")),
                f"{junk!r} -> {note}",
            )
            self.assertLess(good, len(data))

    def test_fragmented_record_missing_last_segment(self):
        payload = b"a" * 100
        data = (
            _header()
            + _record(b"first" * 4, FULL)
            + _record(payload[:40], FIRST)
            + _record(payload[40:], LAST)
        )
        count, good, _ = wandb_truncate.Scanner(data).scan()
        self.assertEqual((count, good), (2, len(data)))

        cut = len(data) - 15
        count, good, note = wandb_truncate.Scanner(data[:cut]).scan()
        self.assertEqual(count, 1, "the fragmented record must not count")
        self.assertTrue(note.startswith("truncated tail"), note)

    def test_corrupt_checksum_past_last_good_record_is_truncatable(self):
        body = _record(b"good" * 3, FULL) + _record(b"bad" * 3, FULL)
        broken = bytearray(_header() + body)
        broken[-1] ^= 0xFF
        count, good, note = wandb_truncate.Scanner(bytes(broken)).scan()
        self.assertEqual(count, 1)
        self.assertTrue(note.startswith("unparsable tail"), note)
        self.assertLess(good, len(broken))

    def test_corruption_followed_by_good_records_still_truncates_at_last_good(self):
        body = (
            _record(b"one" * 3, FULL)
            + _record(b"two" * 3, FULL)
            + _record(b"three", FULL)
        )
        broken = bytearray(_header() + body)
        # Damage the second record; the third still follows it.
        broken[HEADER_LEN + 17] ^= 0xFF
        count, good, note = wandb_truncate.Scanner(bytes(broken)).scan()
        self.assertEqual(count, 1)
        self.assertTrue(note.startswith("unparsable tail"), note)
        self.assertEqual(good, HEADER_LEN + len(_record(b"one" * 3, FULL)))

    def test_block_padding_is_skipped(self):
        # Fill one block exactly, then pad with zeros as leveldb does.
        body = b""
        while (HEADER_LEN + len(body)) % BLOCK_LEN < BLOCK_LEN - (8 + 7):
            body += _record(b"p" * 8, FULL)
        pad = BLOCK_LEN - (HEADER_LEN + len(body)) % BLOCK_LEN
        data = _header() + body + b"\x00" * pad + _record(b"after", FULL)
        count, good, note = wandb_truncate.Scanner(data).scan()
        self.assertEqual(note, "clean eof")
        self.assertEqual(good, len(data))
        self.assertGreaterEqual(count, 3)


class CliTest(unittest.TestCase):
    def test_cli_round_trip(self):
        body = b"".join(_record(b"m" * 9, FULL) for _ in range(3))
        real_end = HEADER_LEN + len(body)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run-def.wandb"
            path.write_bytes(_header() + body + b"\x01\x02\x03")

            argv = sys.argv
            try:
                sys.argv = ["wandb_truncate.py", str(path)]
                self.assertEqual(wandb_truncate.main(), 1)
                self.assertEqual(path.stat().st_size, real_end + 3)

                sys.argv = ["wandb_truncate.py", str(path), "--apply"]
                self.assertEqual(wandb_truncate.main(), 0)
                self.assertEqual(path.stat().st_size, real_end)
                self.assertTrue(Path(str(path) + ".pre-truncate").exists())

                sys.argv = ["wandb_truncate.py", str(path)]
                self.assertEqual(wandb_truncate.main(), 0)
            finally:
                sys.argv = argv


if __name__ == "__main__":
    unittest.main()
