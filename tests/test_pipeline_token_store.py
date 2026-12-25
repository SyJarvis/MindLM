"""Tests for document-level uint32 offline token store (Parquet/JSONL -> token_indexed).

Verifies:
  - Direct Parquet & mixed Parquet+JSONL ingestion with directory expansion
  - Multi-process determinism, bucketed exact dedup, group split isolation, conservation
  - Real Qwen3 uint32 (>65535) lossless round-trip and single-pass dedup=False mode
  - Bit-exact training equivalence between jsonl_indexed (online) and token_indexed (offline)
  - Dynamic max_seq_len switching without re-tokenization
  - Token-weighted multi-source mixing (weight_unit='tokens') vs row-weighted mixing
  - Strict tokenizer mismatch rejection, shard corruption detection, and CLI prep-tokens/bench-io
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from mindlm.modeling_mindlm import MindLMConfig
from pipeline import cli as pipeline_cli
from pipeline.backends import JsonlIndexedBackend
from pipeline.contracts import ContractMismatchError, DataContractViolationError
from pipeline.prep import PrepConfig, SourceSpec, prepare_jsonl_index
from pipeline.sampling import build_epoch_source_schedule
from pipeline.token_store import (
    CorpusInputSpec,
    TokenIndexedBackend,
    TokenPrepConfig,
    open_indexed_backend,
    prepare_token_index,
)
from pipeline.trainer import IndexedPipelineTrainer, TrainerConfig, resolve_latest_checkpoint


REPO_ROOT = Path(__file__).resolve().parent.parent
QWEN_TOKENIZER_DIR = REPO_ROOT / "tokenizers" / "qwen3_tokenizer"


class SmallTokenizer:
    eos_token = "<|endoftext|>"
    eos_token_id = 1
    pad_token = "<|pad|>"
    pad_token_id = 0
    all_special_tokens = ["<|pad|>", "<|endoftext|>"]
    special_tokens_map = {"eos_token": "<|endoftext|>", "pad_token": "<|pad|>"}

    def __init__(self, vocab_size: int = 32):
        self.vocab_size = vocab_size
        self._vocab = {
            "<|pad|>": 0,
            "<|endoftext|>": 1,
            **{f"w{i}": i for i in range(2, vocab_size)},
        }

    def __len__(self) -> int:
        return self.vocab_size

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def convert_tokens_to_ids(self, token: str):
        return self._vocab.get(token)

    def __call__(self, text, add_special_tokens: bool = False):
        if isinstance(text, list):
            return {"input_ids": [self(t, add_special_tokens=add_special_tokens)["input_ids"] for t in text]}
        ids = [
            self._vocab.get(tok, 2 + (sum(tok.encode("utf-8")) % (self.vocab_size - 2)))
            for tok in text.split()
        ]
        return {"input_ids": ids}


def _make_small_config(vocab_size: int = 32, max_seq_len: int = 8) -> MindLMConfig:
    return MindLMConfig(
        dim=16,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        linear_attn_heads=2,
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        hidden_dim=32,
        multiple_of=8,
        layer_types=["attention", "linear_attention"],
        dropout=0.0,
        linear_attn_backend="fla",
        attention_backend="flash_attn_4",
        gradient_checkpointing="off",
    )


class TokenStoreBuildAndParityTest(unittest.TestCase):
    def test_parquet_and_jsonl_mixed_ingestion_dedup_group_isolation_and_conservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pq_dir = root / "fineweb_pq"
            pq_dir.mkdir()

            # Shard 1 Parquet (includes null text, empty text, explicit shared group_id).
            table1 = pa.table({
                "text": [
                    "w2 w3 w4 w5 alpha doc zero",
                    "w6 w7 w8 w9 alpha doc one",
                    None,
                    "   \t\n ",
                    "w10 w11 w12 shared group part a",
                    "w13 w14 w15 shared group part b",
                ],
                "domain": ["web", "web", "web", "web", "edu", "edu"],
                "group_id": [None, None, None, None, "grp-99", "grp-99"],
            })
            pq.write_table(table1, pq_dir / "part_0000.parquet")

            # Shard 2 Parquet (includes exact duplicate of shard 1 doc 0).
            table2 = pa.table({
                "text": [
                    "w2 w3 w4 w5 alpha doc zero",  # exact duplicate -> dedup dropped
                    "w16 w17 w18 w19 w20 shard two unique doc",
                ],
                "domain": ["web", "math"],
                "group_id": [None, None],
            })
            pq.write_table(table2, pq_dir / "part_0001.parquet")

            # Shard 3 JSONL mixed directly into the same token store.
            jsonl_path = root / "extra.jsonl"
            with jsonl_path.open("w", encoding="utf-8") as stream:
                stream.write(json.dumps({"text": "w21 w22 w23 jsonl doc one", "domain": "zh"}) + "\n")
                stream.write(json.dumps({"text": "w6 w7 w8 w9 alpha doc one", "domain": "web"}) + "\n")  # cross-format dup!
                stream.write("{broken json\n")

            tok = SmallTokenizer(vocab_size=32)
            inputs = [
                CorpusInputSpec(str(pq_dir), source_name="fineweb", domain="web"),
                CorpusInputSpec(str(jsonl_path), source_name="local_jsonl", domain="zh"),
            ]
            cfg_single = TokenPrepConfig(split_seed=2026, val_ppm=200_000, test_ppm=0, num_buckets=8, num_workers=1)
            cfg_multi = TokenPrepConfig(split_seed=2026, val_ppm=200_000, test_ppm=0, num_buckets=8, num_workers=2)

            m1 = prepare_token_index(inputs, root / "tok_idx_1", tokenizer=tok, config=cfg_single)
            m2 = prepare_token_index(inputs, root / "tok_idx_2", tokenizer=tok, config=cfg_multi)
            self.assertEqual(m1["counts"], m2["counts"])
            self.assertEqual(m1["artifacts"], m2["artifacts"])

            counts = m1["counts"]
            self.assertEqual(counts["raw_rows"], 6 + 2 + 3)
            self.assertEqual(counts["rejected_rows"], 3)  # None + blank + broken JSON
            self.assertEqual(counts["dedup_dropped"], 2)  # 1 parquet-parquet + 1 parquet-jsonl
            self.assertEqual(counts["unique_records"], 6)
            self.assertGreater(counts["total_tokens"], 0)
            self.assertEqual(counts["train"] + counts["validation_pool"] + counts["test"], counts["unique_records"])

            # Verify shared group members landed in identical split & backend auto-opens cleanly.
            with open_indexed_backend(root / "tok_idx_1", tokenizer=tok) as backend:
                self.assertEqual(backend.backend_type, "token_indexed")
                self.assertTrue(backend.provides_tokens)
                self.assertEqual(backend.num_records, 6)
                # Verify group members share split.
                grp_splits = {}
                for pos in range(backend.num_records):
                    meta = backend.get_record_meta(pos)
                    grp_splits.setdefault(meta["group_id"], set()).add(meta["split"])
                for s in grp_splits.values():
                    self.assertEqual(len(s), 1)

    @unittest.skipUnless(QWEN_TOKENIZER_DIR.is_dir(), "Qwen3 tokenizer assets not present")
    def test_real_qwen3_uint32_high_ids_lossless_and_cli_prep_tokens_and_bench_io(self):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(QWEN_TOKENIZER_DIR), local_files_only=True)
        texts = [
            "深度学习与混合专家模型（MoE）在超长上下文训练中需要注意数值稳定性和负载均衡。",
            "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
            "FineWeb-Edu contains high-quality educational web documents across STEM topics.",
            "中文古诗词与生僻字测试：饕餮、觳觫、龘靐齉爩，检验超过65535的uint32词表ID无损读写。",
        ]
        # Confirm at least one real token ID exceeds uint16 max (65535).
        expected_ids = [tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]
        self.assertTrue(any(tok_id > 65535 for seq in expected_ids for tok_id in seq))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pq_path = root / "qwen_sample.parquet"
            pq.write_table(
                pa.table({"content": texts, "domain": ["zh", "code", "en", "zh"]}),
                pq_path,
            )

            # Test CLI prep-tokens (with custom --text_column content) and multi-process workers.
            rc = pipeline_cli.main([
                "prep-tokens",
                "--input", f"{pq_path}::qwen_src::general",
                "--out_dir", str(root / "tok_store"),
                "--tokenizer_path", str(QWEN_TOKENIZER_DIR),
                "--text_column", "content",
                "--val_ppm", "0",
                "--test_ppm", "0",
                "--num_workers", "2",
            ])
            self.assertEqual(rc, 0)

            with TokenIndexedBackend(
                root / "tok_store",
                tokenizer=tokenizer,
                tokenizer_path=QWEN_TOKENIZER_DIR,
            ) as backend:
                self.assertEqual(backend.num_records, len(texts))
                for pos, exp in enumerate(expected_ids):
                    got_ids, _sid, _did = backend.read_tokens(pos)
                    self.assertEqual(got_ids, exp)

            # Test single-pass --no_dedup mode records dedup_enabled=False honestly.
            rc_nodedup = pipeline_cli.main([
                "prep-tokens",
                "--input", f"{pq_path}::qwen_src::general",
                "--out_dir", str(root / "tok_store_nodedup"),
                "--tokenizer_path", str(QWEN_TOKENIZER_DIR),
                "--text_column", "content",
                "--val_ppm", "0",
                "--test_ppm", "0",
                "--no_dedup",
            ])
            self.assertEqual(rc_nodedup, 0)
            manifest_nd = json.loads((root / "tok_store_nodedup" / "manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(manifest_nd["dedup_enabled"])
            self.assertEqual(manifest_nd["counts"]["unique_records"], len(texts))

            # Test CLI bench-io auto-detecting token_indexed.
            rc_bench = pipeline_cli.main([
                "bench-io",
                "--index_dir", str(root / "tok_store"),
                "--max_samples", "4",
                "--num_workers", "2",
            ])
            self.assertEqual(rc_bench, 0)

    def test_online_jsonl_and_offline_token_store_produce_bit_identical_training_and_dynamic_seq_len(self):
        """Same corpus via jsonl_indexed vs token_indexed yields identical batches, losses, weights."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jsonl_path = root / "corpus.jsonl"
            docs = []
            with jsonl_path.open("w", encoding="utf-8") as stream:
                for i in range(28):
                    dom = "zh" if i % 2 == 0 else "en"
                    words = [f"w{2 + ((i * 5 + j) % 28)}" for j in range(6 + (i % 5) * 2)]
                    row = {"text": " ".join(words), "domain": dom}
                    docs.append(row)
                    stream.write(json.dumps(row) + "\n")

            tok = SmallTokenizer(vocab_size=32)
            prepare_jsonl_index(
                [SourceSpec(str(jsonl_path), "src0", "zh")],
                root / "idx_jsonl",
                PrepConfig(task="pretrain", split_seed=314, val_ppm=200_000, test_ppm=0, num_buckets=4),
            )
            prepare_token_index(
                [CorpusInputSpec(str(jsonl_path), "src0", "zh")],
                root / "idx_tokens",
                tokenizer=tok,
                config=TokenPrepConfig(split_seed=314, val_ppm=200_000, test_ppm=0, num_buckets=4),
            )

            common_cfg = dict(
                task="pretrain",
                max_seq_len=6,
                batch_size=2,
                accumulation_steps=2,
                epochs=2,
                max_updates=4,
                schedule_updates=20,
                warmup_updates=1,
                learning_rate=1e-3,
                dtype="float32",
                seed=909,
                num_workers=2,
                eval_interval=2,
                save_interval=2,
                device="cpu",
            )
            model_cfg = _make_small_config(vocab_size=32, max_seq_len=6)

            with JsonlIndexedBackend(root / "idx_jsonl") as b_jsonl, \
                    TokenIndexedBackend(root / "idx_tokens", tokenizer=tok) as b_tok:
                t_jsonl = IndexedPipelineTrainer(
                    model_cfg, TrainerConfig(**common_cfg), b_jsonl, tok, root / "out_jsonl"
                )
                t_tok = IndexedPipelineTrainer(
                    model_cfg, TrainerConfig(**common_cfg), b_tok, tok, root / "out_tok"
                )
                t_jsonl.train()
                t_tok.train()

                self.assertEqual(len(t_jsonl.history), 4)
                self.assertEqual(len(t_tok.history), 4)
                for r_j, r_t in zip(t_jsonl.history, t_tok.history):
                    self.assertEqual(r_j["rank_batch_hash"], r_t["rank_batch_hash"])
                    self.assertEqual(r_j["supervised_tokens"], r_t["supervised_tokens"])
                    self.assertAlmostEqual(r_j["loss"], r_t["loss"], places=6)
                    if "val_loss" in r_j:
                        self.assertAlmostEqual(r_j["val_loss"], r_t["val_loss"], places=6)

                for name, p_j in t_jsonl.model.state_dict().items():
                    torch.testing.assert_close(t_tok.model.state_dict()[name], p_j, atol=1e-6, rtol=1e-5)

                # Verify dynamic max_seq_len change (6 -> 8) on the SAME token_indexed store without re-tokenizing!
                model_cfg_8 = _make_small_config(vocab_size=32, max_seq_len=8)
                t_tok_8 = IndexedPipelineTrainer(
                    model_cfg_8,
                    TrainerConfig(**{**common_cfg, "max_seq_len": 8, "max_updates": 2, "save_interval": 0}),
                    b_tok,
                    tok,
                    root / "out_tok_seq8",
                )
                res_8 = t_tok_8.train()
                self.assertEqual(res_8["global_update"], 2)

    def test_token_weighted_multi_source_mixing_balances_tokens_across_length_skew(self):
        """With 10x doc length skew, weight_unit='tokens' achieves ~50/50 token ratio (vs ~9/91 for rows)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Source 0: 100 short docs (~4 tokens each = 400 tokens total).
            # Source 1: 100 long docs (~40 tokens each = 4000 tokens total).
            short_pq = root / "short.parquet"
            long_pq = root / "long.parquet"
            pq.write_table(
                pa.table({"text": [f"w2 w3 w4 w{5 + (i % 20)}" for i in range(100)]}),
                short_pq,
            )
            pq.write_table(
                pa.table({
                    "text": [
                        " ".join(f"w{2 + ((i + j) % 28)}" for j in range(40))
                        for i in range(100)
                    ]
                }),
                long_pq,
            )

            tok = SmallTokenizer(vocab_size=32)
            prepare_token_index(
                [
                    CorpusInputSpec(str(short_pq), source_name="zh_short", domain="zh"),
                    CorpusInputSpec(str(long_pq), source_name="en_long", domain="en"),
                ],
                root / "tok_skew",
                tokenizer=tok,
                config=TokenPrepConfig(split_seed=11, val_ppm=0, test_ppm=0, dedup=False),
            )

            with TokenIndexedBackend(root / "tok_skew", tokenizer=tok) as backend:
                train_ids = backend.get_split_ids("train")
                plan_rows = build_epoch_source_schedule(
                    train_ids,
                    backend.source_id,
                    seed=7,
                    epoch=0,
                    mode="quota_without_replacement",
                    source_weights={0: 0.5, 1: 0.5},
                    total_draws=60,
                    weight_unit="rows",
                    token_length_column=backend.token_length,
                )
                row_t0 = plan_rows.source_stats["per_source_tokens"]["0"]
                row_t1 = plan_rows.source_stats["per_source_tokens"]["1"]
                # Row 50/50 gives ~120 vs ~1200 tokens (10x skew).
                self.assertLess(row_t0 / (row_t0 + row_t1), 0.15)

                plan_tokens = build_epoch_source_schedule(
                    train_ids,
                    backend.source_id,
                    seed=7,
                    epoch=0,
                    mode="quota_without_replacement",
                    source_weights={0: 0.5, 1: 0.5},
                    total_draws=88,
                    weight_unit="tokens",
                    token_length_column=backend.token_length,
                )
                tok_t0 = plan_tokens.source_stats["per_source_tokens"]["0"]
                tok_t1 = plan_tokens.source_stats["per_source_tokens"]["1"]
                ratio0 = tok_t0 / (tok_t0 + tok_t1)
                self.assertGreater(ratio0, 0.44)
                self.assertLess(ratio0, 0.56)

                # Verify token_indexed + weight_unit='tokens' works through strict checkpoint resume!
                model_cfg = _make_small_config(vocab_size=32, max_seq_len=8)
                t_cfg = dict(
                    task="pretrain",
                    max_seq_len=8,
                    batch_size=1,
                    accumulation_steps=1,
                    epochs=1,
                    schedule_updates=20,
                    warmup_updates=1,
                    learning_rate=1e-3,
                    dtype="float32",
                    seed=7,
                    mixing_mode="quota_without_replacement",
                    source_weights={0: 0.5, 1: 0.5},
                    weight_unit="tokens",
                    total_draws_per_epoch=88,
                    device="cpu",
                )
                t1 = IndexedPipelineTrainer(
                    model_cfg, TrainerConfig(**t_cfg, max_updates=2, save_interval=2), backend, tok, root / "tr"
                )
                t1.train()
                ckpt = resolve_latest_checkpoint(root / "tr" / "checkpoints")
                assert ckpt is not None
                t2 = IndexedPipelineTrainer(
                    model_cfg,
                    TrainerConfig(**t_cfg, max_updates=4, save_interval=0),
                    backend,
                    tok,
                    root / "tr",
                    resume_from=ckpt,
                )
                res = t2.train()
                self.assertEqual(res["global_update"], 4)

    def test_tokenizer_mismatch_and_truncated_shard_rejected_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pq_path = root / "tiny.parquet"
            pq.write_table(pa.table({"text": ["w2 w3 w4 w5", "w6 w7 w8 w9"]}), pq_path)
            tok32 = SmallTokenizer(vocab_size=32)
            tok40 = SmallTokenizer(vocab_size=40)

            prepare_token_index(
                [CorpusInputSpec(str(pq_path), "s", "d")],
                root / "idx",
                tokenizer=tok32,
                config=TokenPrepConfig(val_ppm=0, test_ppm=0),
            )
            # Wrong tokenizer rejected immediately.
            with self.assertRaises(ContractMismatchError):
                TokenIndexedBackend(root / "idx", tokenizer=tok40)

            # Truncated shard rejected immediately on open.
            shard_bin = root / "idx" / "shards" / "tokens_00000.bin"
            shard_bin.write_bytes(shard_bin.read_bytes()[:4])
            with self.assertRaises(DataContractViolationError):
                TokenIndexedBackend(root / "idx", tokenizer=tok32)


if __name__ == "__main__":
    unittest.main()
