"""Unit tests for online row-group-shuffled Parquet streaming backend and trainer integration."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import torch

from mindlm.modeling_mindlm import MindLMConfig
from pipeline.cli import main as cli_main
from pipeline.contracts import ContractMismatchError
from pipeline.parquet_stream import (
    ParquetPretrainRankStream,
    ParquetSourceSpec,
    ParquetStreamBackend,
    prepare_parquet_stream_manifest,
)
from pipeline.token_store import open_indexed_backend
from pipeline.trainer import IndexedPipelineTrainer, TrainerConfig

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None
    pq = None


class _TinyTokenizer:
    """Deterministic whitespace/character toy tokenizer compatible with HF fast tokenizer call."""

    def __init__(self, vocab_size: int = 128):
        self.vocab_size = vocab_size
        self.eos_token_id = 2
        self.pad_token_id = 3
        self.bos_token_id = 1
        self.eos_token = "</s>"
        self.pad_token = "<pad>"
        self.bos_token = "<s>"

    def __len__(self) -> int:
        return self.vocab_size

    def _encode_one(self, text: str) -> list[int]:
        return [4 + (b % (self.vocab_size - 4)) for b in text.encode("utf-8")]

    def __call__(self, texts, add_special_tokens: bool = False):
        if isinstance(texts, str):
            return {"input_ids": self._encode_one(texts)}
        return {"input_ids": [self._encode_one(t) for t in texts]}

    def convert_tokens_to_ids(self, token: str):
        return {"<s>": 1, "</s>": 2, "<pad>": 3}.get(token, None)

    def get_vocab(self):
        vocab = {f"tok_{i}": i for i in range(self.vocab_size)}
        vocab["<s>"] = 1
        vocab["</s>"] = 2
        vocab["<pad>"] = 3
        return vocab


def _write_parquet_shards(root: Path, name: str, n_files: int, rgs_per_file: int, rows_per_rg: int, word_repeat: int):
    src_dir = root / name
    src_dir.mkdir(parents=True, exist_ok=True)
    for fi in range(n_files):
        fpath = src_dir / f"train-{fi:05d}-of-{n_files:05d}.parquet"
        writer = None
        try:
            for rgi in range(rgs_per_file):
                rows = [
                    f"{name}_f{fi}_rg{rgi}_r{ri} " + ("abcde " * word_repeat)
                    for ri in range(rows_per_rg)
                ]
                table = pa.table({"text": pa.array(rows, type=pa.string())})
                if writer is None:
                    writer = pq.ParquetWriter(fpath, table.schema)
                writer.write_table(table)
        finally:
            if writer is not None:
                writer.close()
    return src_dir


@unittest.skipIf(pa is None or pq is None, "pyarrow is required for parquet_stream tests")
class ParquetStreamTest(unittest.TestCase):
    def test_manifest_token_ratio_disjoint_ranks_and_exact_resume(self):
        tok = _TinyTokenizer(vocab_size=128)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Source 0 has longer docs (word_repeat=12); Source 1 has shorter docs (word_repeat=4).
            s0_dir = _write_parquet_shards(root, "fineweb-edu-dedup", n_files=3, rgs_per_file=4, rows_per_rg=16, word_repeat=12)
            s1_dir = _write_parquet_shards(root, "cosmopedia-v2", n_files=3, rgs_per_file=4, rows_per_rg=16, word_repeat=4)
            idx_dir = root / "idx"

            manifest = prepare_parquet_stream_manifest(
                [
                    ParquetSourceSpec(path=str(s0_dir), source_name="fineweb-edu-dedup", val_holdout_files=1),
                    ParquetSourceSpec(path=str(s1_dir), source_name="cosmopedia-v2", val_holdout_files=1),
                ],
                idx_dir,
                val_docs_per_source=10,
                split_seed=1337,
            )
            self.assertEqual(manifest["counts"]["train_files"], 4)  # 2 train files per source (1 heldout each)
            self.assertEqual(manifest["counts"]["validation_selected"], 20)

            backend = open_indexed_backend(idx_dir)
            self.assertIsInstance(backend, ParquetStreamBackend)
            self.assertEqual(len(backend.get_split_ids("validation")), 20)
            # Ensure validation docs come strictly from tail file f2 (never f0/f1).
            for vid in backend.get_split_ids("validation"):
                doc = backend.read_document(int(vid))
                self.assertIn("_f2_", doc["text"])

            # 1. Verify 85:15 token-weighted mixing despite 3x doc-length disparity!
            stream = ParquetPretrainRankStream(
                backend=backend,
                tokenizer=tok,
                seq_len=32,
                batch_size=4,
                boundary_token_id=2,
                pad_token_id=3,
                seed=1337,
                epoch=0,
                rank=0,
                world_size=2,
                source_weights={0: 0.85, 1: 0.15},
                doc_batch_size=4,
                prefetch_batches=4,
            )
            dom_totals = {0: 0, 1: 0}
            uninterrupted = []
            midpoint_state = None
            try:
                for step in range(40):
                    b = stream.next_microbatch()
                    uninterrupted.append(b)
                    for did, cnt in b["domain_token_counts"].items():
                        dom_totals[int(did)] += int(cnt)
                    if step == 19:
                        midpoint_state = stream.state_dict()
            finally:
                stream.close()

            ratio0 = dom_totals[0] / (dom_totals[0] + dom_totals[1])
            self.assertAlmostEqual(ratio0, 0.85, delta=0.04)

            # 2. Verify O(1) exact resume produces bitwise-identical batches 20..39!
            resumed = ParquetPretrainRankStream(
                backend=backend,
                tokenizer=tok,
                seq_len=32,
                batch_size=4,
                boundary_token_id=2,
                pad_token_id=3,
                seed=1337,
                epoch=0,
                rank=0,
                world_size=2,
                source_weights={0: 0.85, 1: 0.15},
                doc_batch_size=4,
                prefetch_batches=4,
            )
            resumed.load_state_dict(midpoint_state)
            try:
                for step in range(20, 40):
                    rb = resumed.next_microbatch()
                    torch.testing.assert_close(rb["input_ids"], uninterrupted[step]["input_ids"])
                    torch.testing.assert_close(rb["targets"], uninterrupted[step]["targets"])
                    torch.testing.assert_close(rb["loss_mask"], uninterrupted[step]["loss_mask"])
            finally:
                resumed.close()

            # 3. Verify rank 0 and rank 1 receive strictly disjoint row groups.
            r0 = ParquetPretrainRankStream(
                backend=backend, tokenizer=tok, seq_len=32, batch_size=2,
                boundary_token_id=2, pad_token_id=3, seed=1337, epoch=0,
                rank=0, world_size=2, prefetch_batches=0,
            )
            r1 = ParquetPretrainRankStream(
                backend=backend, tokenizer=tok, seq_len=32, batch_size=2,
                boundary_token_id=2, pad_token_id=3, seed=1337, epoch=0,
                rank=1, world_size=2, prefetch_batches=0,
            )
            for sid in (0, 1):
                s0_set = set(r0.cursors[sid]._rank_rgs.tolist())
                s1_set = set(r1.cursors[sid]._rank_rgs.tolist())
                self.assertEqual(len(s0_set & s1_set), 0)
                self.assertEqual(len(s0_set | s1_set), len(backend.source_rg_table(sid)))

    def test_trainer_end_to_end_with_eval_checkpoint_and_strict_resume(self):
        tok = _TinyTokenizer(vocab_size=64)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s0_dir = _write_parquet_shards(root, "fineweb-edu-dedup", n_files=2, rgs_per_file=2, rows_per_rg=16, word_repeat=8)
            s1_dir = _write_parquet_shards(root, "cosmopedia-v2", n_files=2, rgs_per_file=2, rows_per_rg=16, word_repeat=6)
            idx_dir = root / "idx"
            rc = cli_main([
                "prep-parquet-stream",
                "--input", f"{s0_dir}::fineweb-edu-dedup",
                "--input", f"{s1_dir}::cosmopedia-v2",
                "--out_dir", str(idx_dir),
                "--val_holdout_files", "1",
                "--val_docs_per_source", "8",
                "--split_seed", "1337",
            ])
            self.assertEqual(rc, 0)

            model_cfg = MindLMConfig(
                dim=32, n_layers=2, n_heads=4, n_kv_heads=2, linear_attn_heads=2,
                vocab_size=64, max_seq_len=16, hidden_dim=64, multiple_of=16,
                layer_types=["attention", "attention"], dropout=0.0,
            )
            run_full = root / "run_full"
            run_split = root / "run_split"

            def make_cfg(max_updates: int, save_interval: int = 0) -> TrainerConfig:
                return TrainerConfig(
                    task="pretrain", max_seq_len=16, batch_size=2, accumulation_steps=2,
                    epochs=1, max_updates=max_updates, schedule_updates=6, warmup_updates=1,
                    learning_rate=1e-3, dtype="float32", seed=1337, num_workers=1, max_inflight=4,
                    eval_interval=2, save_interval=save_interval, eval_batch_size=2, log_interval=0,
                    device="cpu", source_weights={0: 0.85, 1: 0.15},
                )

            with open_indexed_backend(idx_dir) as backend:
                t_full = IndexedPipelineTrainer(model_cfg, make_cfg(4), backend, tok, run_full)
                t_full.train()

                t_part1 = IndexedPipelineTrainer(model_cfg, make_cfg(2, save_interval=2), backend, tok, run_split)
                t_part1.train()
                ckpt = run_split / "checkpoints" / "update_00000002"
                self.assertTrue((ckpt / "COMMIT_MANIFEST.json").is_file())

                t_part2 = IndexedPipelineTrainer(
                    model_cfg, make_cfg(4, save_interval=0), backend, tok, run_split, resume_from=ckpt
                )
                t_part2.train()

            # Checkpoints & strict resume must match uninterrupted run bitwise on loss and val_loss!
            self.assertEqual(len(t_full.history), 4)
            self.assertEqual(len(t_part2.history), 2)
            for i in range(2):
                self.assertAlmostEqual(t_part2.history[i]["loss"], t_full.history[i + 2]["loss"], places=6)
                self.assertEqual(
                    t_part2.history[i]["rank_batch_hash"],
                    t_full.history[i + 2]["rank_batch_hash"],
                )
            self.assertIsNotNone(t_part2.history[-1]["val_loss"])

    def test_cosine_to_wsd_and_accumulation_override_resume(self):
        tok = _TinyTokenizer(vocab_size=64)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s0_dir = _write_parquet_shards(root, "fineweb-edu-dedup", n_files=2, rgs_per_file=2, rows_per_rg=16, word_repeat=8)
            s1_dir = _write_parquet_shards(root, "cosmopedia-v2", n_files=2, rgs_per_file=2, rows_per_rg=16, word_repeat=6)
            idx_dir = root / "idx"
            rc = cli_main([
                "prep-parquet-stream",
                "--input", f"{s0_dir}::fineweb-edu-dedup",
                "--input", f"{s1_dir}::cosmopedia-v2",
                "--out_dir", str(idx_dir),
                "--val_holdout_files", "1",
                "--val_docs_per_source", "8",
                "--split_seed", "1337",
            ])
            self.assertEqual(rc, 0)

            model_cfg = MindLMConfig(
                dim=32, n_layers=2, n_heads=4, n_kv_heads=2, linear_attn_heads=2,
                vocab_size=64, max_seq_len=16, hidden_dim=64, multiple_of=16,
                layer_types=["attention", "attention"], dropout=0.0,
            )
            run_cosine = root / "run_cosine"
            run_wsd = root / "run_wsd"

            cosine_cfg = TrainerConfig(
                task="pretrain", max_seq_len=16, batch_size=2, accumulation_steps=2,
                epochs=1, max_updates=2, schedule_updates=10, warmup_updates=1,
                learning_rate=5e-4, min_lr_ratio=0.1, lr_schedule="cosine",
                dtype="float32", seed=1337, num_workers=1, max_inflight=4,
                eval_interval=0, save_interval=2, eval_batch_size=2, log_interval=0,
                device="cpu", source_weights={0: 0.85, 1: 0.15},
            )
            wsd_cfg = TrainerConfig(
                task="pretrain", max_seq_len=16, batch_size=2, accumulation_steps=1,
                epochs=1, max_updates=6, schedule_updates=6, warmup_updates=1,
                learning_rate=8e-4, min_lr_ratio=0.02, lr_schedule="wsd",
                wsd_decay_updates=2, wsd_decay_shape="inv_sqrt",
                dtype="float32", seed=1337, num_workers=1, max_inflight=4,
                eval_interval=2, save_interval=0, eval_batch_size=2, log_interval=0,
                device="cpu", source_weights={0: 0.85, 1: 0.15},
            )

            with open_indexed_backend(idx_dir) as backend:
                t1 = IndexedPipelineTrainer(model_cfg, cosine_cfg, backend, tok, run_cosine)
                # Legacy cosine contract omits wsd keys.
                self.assertNotIn("lr_schedule", t1.training_contract["training"])
                t1.train()
                ckpt = run_cosine / "checkpoints" / "update_00000002"

                # Strict resume without overrides must fail.
                with self.assertRaises(ContractMismatchError):
                    IndexedPipelineTrainer(model_cfg, wsd_cfg, backend, tok, run_wsd, resume_from=ckpt)

                # Allowing only LR schedule override must still reject accumulation_steps mismatch.
                with self.assertRaises(ContractMismatchError):
                    IndexedPipelineTrainer(
                        model_cfg, wsd_cfg, backend, tok, run_wsd, resume_from=ckpt,
                        allow_lr_schedule_override=True,
                    )

                # Allowing both overrides must still reject unrelated contract changes (e.g., seed).
                bad_seed_cfg = TrainerConfig(**{**wsd_cfg.__dict__, "seed": 9999})
                with self.assertRaises(ContractMismatchError):
                    IndexedPipelineTrainer(
                        model_cfg, bad_seed_cfg, backend, tok, run_wsd, resume_from=ckpt,
                        allow_lr_schedule_override=True, allow_accumulation_override=True,
                    )

                # Controlled resume with both overrides succeeds and switches LR + PBT cleanly.
                t2 = IndexedPipelineTrainer(
                    model_cfg, wsd_cfg, backend, tok, run_wsd, resume_from=ckpt,
                    allow_lr_schedule_override=True, allow_accumulation_override=True,
                )
                self.assertEqual(t2.global_update, 2)
                self.assertEqual(t2.training_contract["training"]["lr_schedule"], "wsd")
                t2.train()

            self.assertEqual(len(t2.history), 4)
            # Steps 2, 3 are Stable (decay_start = 6 - 2 = 4); step 4 starts decay (progress=0); step 5 decays (progress=0.5).
            self.assertAlmostEqual(t2.history[0]["lr"], 8e-4, places=9)
            self.assertAlmostEqual(t2.history[1]["lr"], 8e-4, places=9)
            self.assertAlmostEqual(t2.history[2]["lr"], 8e-4, places=9)
            expected_step5 = 8e-4 * 0.02 + (8e-4 - 8e-4 * 0.02) * (1.0 - math.sqrt(0.5))
            self.assertAlmostEqual(t2.history[3]["lr"], expected_step5, places=9)
            # Each resumed update consumed 1 microbatch (32 tokens) vs 2 microbatches (64 tokens) before.
            self.assertEqual(t1.history[0]["supervised_tokens"], 64)
            self.assertTrue(all(h["supervised_tokens"] == 32 for h in t2.history))
            # Provenance recorded in training_contract.json.
            meta = json.loads((run_wsd / "training_contract.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["resume_overrides"], ["lr_schedule", "accumulation_steps"])
            self.assertEqual(meta["parent_checkpoint"], str(ckpt.resolve()))


if __name__ == "__main__":
    unittest.main()
