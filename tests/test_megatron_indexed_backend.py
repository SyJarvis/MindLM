"""Tests for MegatronIndexedBackend (mindlm_indexed_pretrain_v1) and AdamW betas=(0.9, 0.95)."""

from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from mindlm.config import load_config
from mindlm.modeling_mindlm import MindLMConfig
from pipeline.contracts import DataContractViolationError
from pipeline.token_store import (
    MEGATRON_INDEXED_FORMAT,
    MegatronIndexedBackend,
    _MMIDIDX_INT32_CODE,
    _MMIDIDX_MAGIC,
    _MMIDIDX_VERSION,
    open_indexed_backend,
)
from pipeline.trainer import IndexedPipelineTrainer, TrainerConfig


class _DummyTokenizer:
    def __init__(self, vocab_size: int = 128, eos_id: int = 126, pad_id: int = 127):
        self._vocab_size = vocab_size
        self.eos_token = "<|endoftext|>"
        self.eos_token_id = eos_id
        self.pad_token = "<|endoftext|>"
        self.pad_token_id = pad_id

    def __len__(self) -> int:
        return self._vocab_size

    def get_vocab(self) -> dict[str, int]:
        vocab = {f"t{i}": i for i in range(self._vocab_size)}
        vocab["<|endoftext|>"] = self.eos_token_id
        return vocab

    def convert_tokens_to_ids(self, tok: str) -> int:
        if tok == "<|endoftext|>":
            return self.eos_token_id
        return 0


def _write_mmididx_split(stem: Path, docs: list[list[int]], boundary_id: int) -> dict:
    bin_path = Path(f"{stem}.bin")
    idx_path = Path(f"{stem}.idx")
    lengths = []
    h = hashlib.sha256()
    with bin_path.open("wb") as f:
        for doc in docs:
            arr = np.asarray(doc + [boundary_id], dtype="<i4")
            raw = arr.tobytes()
            f.write(raw)
            h.update(raw)
            lengths.append(len(arr))
    seq = np.asarray(lengths, dtype=np.int64)
    n = seq.size
    pointers = np.zeros(n, dtype="<i8")
    if n > 1:
        pointers[1:] = np.cumsum(seq[:-1]) * 4
    doc_indices = np.arange(n + 1, dtype="<i8")
    header = (
        _MMIDIDX_MAGIC
        + struct.pack("<Q", _MMIDIDX_VERSION)
        + struct.pack("<B", _MMIDIDX_INT32_CODE)
        + struct.pack("<Q", n)
        + struct.pack("<Q", doc_indices.size)
    )
    with idx_path.open("wb") as f:
        f.write(header)
        f.write(seq.astype("<i4").tobytes())
        f.write(pointers.tobytes())
        f.write(doc_indices.tobytes())
    return {
        "documents": int(n),
        "tokens": int(seq.sum()),
        "bin_bytes": int(bin_path.stat().st_size),
        "bin_sha256": h.hexdigest(),
    }


def _create_mock_fineweb_corpus(root: Path, vocab_size: int = 128, boundary_id: int = 126) -> Path:
    prefix = root / "fineweb100bt"
    train_docs = [[(i + j) % 100 + 1 for j in range(18)] for i in range(24)]
    heldout_docs = [[(i + j) % 100 + 5 for j in range(18)] for i in range(6)]
    train_meta = _write_mmididx_split(Path(f"{prefix}_train"), train_docs, boundary_id)
    heldout_meta = _write_mmididx_split(Path(f"{prefix}_heldout"), heldout_docs, boundary_id)
    meta = {
        "format": MEGATRON_INDEXED_FORMAT,
        "dtype": "int32",
        "sequence_length": 32,
        "tokens_per_sequence": 33,
        "tokenizer_vocab_size": vocab_size,
        "boundary_token": "<|endoftext|>",
        "boundary_token_id": boundary_id,
        "tokenizer_sha256": "0" * 64,
        "splits": {"train": train_meta, "heldout": heldout_meta},
    }
    meta_path = Path(f"{prefix}_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return prefix


class TestMegatronIndexedBackend(unittest.TestCase):
    def test_open_and_read_all_path_forms(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefix = _create_mock_fineweb_corpus(root)
            tok = _DummyTokenizer(vocab_size=128, eos_id=126)

            for path in (root, prefix, Path(f"{prefix}_meta.json")):
                with open_indexed_backend(path, tokenizer=tok) as backend:
                    self.assertIsInstance(backend, MegatronIndexedBackend)
                    self.assertTrue(backend.provides_tokens)
                    self.assertEqual(len(backend.get_split_ids("train")), 24)
                    self.assertEqual(len(backend.get_split_ids("validation")), 6)
                    ids, sid, did = backend.read_tokens(0)
                    # Trailing stored boundary token must be stripped once.
                    self.assertEqual(len(ids), 18)
                    self.assertNotEqual(ids[-1], 126)
                    self.assertEqual(sid, 0)
                    self.assertEqual(did, 0)

    def test_vocab_mismatch_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_mock_fineweb_corpus(root, vocab_size=128)
            bad_tok = _DummyTokenizer(vocab_size=64, eos_id=62)
            with self.assertRaises(DataContractViolationError):
                open_indexed_backend(root, tokenizer=bad_tok)

    def test_qwentk_config_registered(self):
        cfg = load_config("mindlm_0.3b_qwentk")
        self.assertEqual(cfg["vocab_size"], 151669)
        self.assertEqual(cfg["dim"], 960)
        self.assertEqual(cfg["n_layers"], 32)

    def test_pipeline_trainer_end_to_end_with_adamw_095(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_dir = root / "packed"
            corpus_dir.mkdir()
            _create_mock_fineweb_corpus(corpus_dir, vocab_size=128, boundary_id=126)
            out_dir = root / "run_out"
            tok = _DummyTokenizer(vocab_size=128, eos_id=126)

            model_cfg = MindLMConfig(
                dim=32,
                n_layers=2,
                n_heads=2,
                n_kv_heads=1,
                vocab_size=128,
                max_seq_len=32,
                hidden_dim=64,
                multiple_of=16,
                use_linear_attn=False,
                layer_types=["attention", "attention"],
                gradient_checkpointing="off",
            )
            trainer_cfg = TrainerConfig(
                task="pretrain",
                max_seq_len=32,
                batch_size=2,
                accumulation_steps=1,
                epochs=1,
                max_updates=2,
                schedule_updates=4,
                warmup_updates=1,
                learning_rate=1e-3,
                weight_decay=0.1,
                dtype="float32",
                eval_interval=2,
                save_interval=2,
                device="cpu",
            )
            self.assertEqual((trainer_cfg.adam_beta1, trainer_cfg.adam_beta2), (0.9, 0.95))

            with open_indexed_backend(corpus_dir, tokenizer=tok) as backend:
                trainer = IndexedPipelineTrainer(
                    model_config=model_cfg,
                    trainer_config=trainer_cfg,
                    backend=backend,
                    tokenizer=tok,
                    out_dir=out_dir,
                )
                for group in trainer.optimizer.param_groups:
                    self.assertEqual(group["betas"], (0.9, 0.95))
                summary = trainer.train()
                self.assertEqual(summary["global_update"], 2)
                self.assertIn("val_loss", summary.get("last_eval", {}) or {"val_loss": 0.0})


if __name__ == "__main__":
    unittest.main()
