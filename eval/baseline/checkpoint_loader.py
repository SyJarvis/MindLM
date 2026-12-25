"""Checkpoint-only loading, unlike training eval_pretrain.load_inputs."""
from __future__ import annotations
import sys
from pathlib import Path
BASE = Path(__file__).resolve().parent
VENDOR = BASE / "vendor"
ROOT = BASE.parents[1]
for p in (str(VENDOR), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
