#!/usr/bin/env python3
"""Strictly compare cache-on to cache-off as separate model processes."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from run_generation_baseline import compare_measurements


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("off_dir", type=Path)
    parser.add_argument("on_dir", type=Path)
    args = parser.parse_args()
    verdict = compare_measurements(args.on_dir / "measurements.jsonl",
                                   args.off_dir / "measurements.jsonl",
                                   args.on_dir / "metadata.json")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
