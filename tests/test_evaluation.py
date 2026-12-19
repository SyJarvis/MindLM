"""Behavioral checks for the four MindLM evaluation entry points."""

import importlib
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from dataset import PackedPretrainDataset
from eval import eval_common
from mindlm.modeling_mindlm import MindLM, MindLMConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class EvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="mindlm-eval-tests-")
        cls.root = Path(cls.temporary.name)
        cls.tokenizer = AutoTokenizer.from_pretrained(
            str(PROJECT_ROOT / "tokenizers" / "mindlm_tokenizer"), local_files_only=True)
        cls.config = MindLMConfig(
            dim=16, n_layers=1, n_heads=2, n_kv_heads=1,
            vocab_size=len(cls.tokenizer), max_seq_len=32, hidden_dim=32,
            multiple_of=8, layer_types=["attention"], gradient_checkpointing="off",
            bos_token_id=cls.tokenizer.bos_token_id, eos_token_id=cls.tokenizer.eos_token_id,
            pad_token_id=cls.tokenizer.pad_token_id,
        )
        with torch.random.fork_rng():
            torch.manual_seed(818)
            cls.model = MindLM(cls.config).eval()
        cls.checkpoint = cls.root / "tiny.pt"
        cls.payload = {"model": cls.model.state_dict(), "config": cls.config.to_dict(),
                       "step": 17, "epoch": 1, "training_stage": "pretrain"}
        torch.save(cls.payload, cls.checkpoint)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def args(self, **overrides):
        values = dict(checkpoint=str(self.checkpoint), config="mindlm_0.2b_gdn",
                      tokenizer_path=None, device="cpu", json_out=None,
                      max_new_tokens=8, temperature=0.7, top_k=8, greedy=True, seed=1337)
        values.update(overrides)
        return SimpleNamespace(**values)

    def packed_data(self, name="heldout"):
        prefix = self.root / name
        width = self.config.max_seq_len + 1
        records = np.array([[10 + (row * 13 + token) % 97 for token in range(width)]
                            for row in range(3)], dtype=np.uint32)
        records.tofile(prefix.with_suffix(".bin"))
        metadata = {
            "format": PackedPretrainDataset.FORMAT, "dtype": "uint32",
            "loss_mask_dtype": "uint8", "sequence_length": self.config.max_seq_len,
            "tokens_per_record": width, "num_sequences": len(records),
            "tokenizer_vocab_size": len(self.tokenizer), "boundary_token": "</s>",
            "boundary_token_id": self.tokenizer.eos_token_id,
        }
        prefix.with_suffix(".json").write_text(json.dumps(metadata))
        return prefix, records, metadata

    def test_four_entry_points_share_checkpoint_and_tokenizer_arguments(self):
        for name in ("eval_pretrain", "eval_ppl", "eval_sft", "eval_sft_multi"):
            with self.subTest(entry=name):
                module = importlib.import_module(f"eval.{name}")
                self.assertTrue(callable(module.main))
                argv = ["--checkpoint", str(self.checkpoint), "--device", "cpu"]
                if name == "eval_ppl":
                    argv += ["--packed_prefix", str(self.root / "heldout")]
                args = module.parse_args(argv)
                self.assertEqual(args.checkpoint, str(self.checkpoint))
                self.assertEqual(Path(args.tokenizer_path), PROJECT_ROOT / "tokenizers" / "mindlm_tokenizer")

    def test_checkpoint_architecture_and_weights_are_restored(self):
        model, tokenizer, metadata = eval_common.load_model(self.args())
        self.assertEqual((model.config.dim, model.config.n_layers), (16, 1))
        self.assertEqual(model.config.vocab_size, len(tokenizer))
        self.assertEqual(metadata["config_source"], "checkpoint")
        self.assertEqual(metadata["step"], 17)
        self.assertFalse(model.training)
        self.assertIs(model.output.weight, model.tok_embeddings.weight)
        self.assertFalse(any(buffer.is_complex() for buffer in model.buffers()))
        self.assertTrue(model.pos_cis.is_complex())
        self.assertEqual(set(model.state_dict()), set(self.model.state_dict()))
        for name, expected in self.model.state_dict().items():
            torch.testing.assert_close(model.state_dict()[name], expected, rtol=0, atol=0)
        with torch.inference_mode():
            tokens = torch.tensor([[10, 11, 12, 13]])
            torch.testing.assert_close(model(input_ids=tokens).logits,
                                       self.model(input_ids=tokens).logits, rtol=0, atol=0)

    def test_checkpoint_vocabulary_mismatch_is_rejected(self):
        for broken in ("config", "weights"):
            with self.subTest(broken=broken):
                payload = dict(self.payload)
                if broken == "config":
                    payload["config"] = dict(payload["config"], vocab_size=len(self.tokenizer) - 1)
                else:
                    payload["model"] = dict(payload["model"])
                    payload["model"]["tok_embeddings.weight"] = payload["model"]["tok_embeddings.weight"][:-1]
                checkpoint = self.root / f"wrong-{broken}.pt"
                torch.save(payload, checkpoint)
                with self.assertRaisesRegex(ValueError, "vocabulary mismatch"):
                    eval_common.load_model(self.args(checkpoint=str(checkpoint)))

    def test_generation_returns_continuation_without_duplicate_special_tokens(self):
        prompt = "<s>hello</s>"
        continuation = self.tokenizer("world", add_special_tokens=False)["input_ids"] + [self.tokenizer.eos_token_id]
        received = {}

        class TokenizerSpy:
            def __getattr__(_self, name):
                return getattr(self.tokenizer, name)

            def __call__(_self, text, **kwargs):
                received["tokenizer_kwargs"] = kwargs
                return self.tokenizer(text, **kwargs)

        def generate(**kwargs):
            received["input_ids"] = kwargs["input_ids"].clone()
            suffix = torch.tensor([continuation], device=kwargs["input_ids"].device)
            return torch.cat((kwargs["input_ids"], suffix), dim=1)

        with mock.patch.object(self.model, "generate", side_effect=generate):
            result = eval_common.generate_text(self.model, TokenizerSpy(), prompt, self.args(), skip_special_tokens=False)
        self.assertIs(received["tokenizer_kwargs"]["add_special_tokens"], False)
        self.assertEqual(received["input_ids"].tolist()[0], self.tokenizer(prompt, add_special_tokens=False)["input_ids"])
        self.assertEqual(result["text"], self.tokenizer.decode(continuation[:-1], skip_special_tokens=False))
        self.assertEqual(result["token_ids"], continuation)
        self.assertEqual(result["new_tokens"], len(continuation))
        self.assertTrue(result["hit_eos"])
        self.assertNotIn("hello", result["text"])

    def test_short_generation_without_eos_is_not_an_eos_hit(self):
        def generate(**kwargs):
            return torch.cat((kwargs["input_ids"], torch.tensor([[10]])), dim=1)
        with mock.patch.object(self.model, "generate", side_effect=generate):
            result = eval_common.generate_text(self.model, self.tokenizer, "hello", self.args())
        self.assertEqual(result["new_tokens"], 1)
        self.assertLess(result["new_tokens"], self.args().max_new_tokens)
        self.assertFalse(result["hit_eos"])

    def test_full_context_does_not_generate_or_claim_eos(self):
        prompt = "hello"
        prompt_length = len(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])
        model = SimpleNamespace(config=SimpleNamespace(max_seq_len=prompt_length), generate=mock.Mock())
        result = eval_common.generate_text(model, self.tokenizer, prompt, self.args())
        model.generate.assert_not_called()
        self.assertEqual(result["new_tokens"], 0)
        self.assertTrue(result["context_limited"])
        self.assertFalse(result["hit_eos"])

    def test_multiturn_uses_the_actual_first_reply(self):
        module = importlib.import_module("eval.eval_sft_multi")
        prompts = []
        replies = iter(("ACTUAL_FIRST_REPLY", "ACTUAL_SECOND_REPLY"))

        def generate(_model, _tokenizer, prompt, _args, **kwargs):
            prompts.append(prompt)
            return {"text": next(replies), "new_tokens": 1, "hit_eos": True,
                    "token_ids": [2], "prompt_tokens": 1, "max_new_tokens": 8, "context_limited": False}

        with mock.patch.object(module, "generate_text", side_effect=generate):
            result = module.run_conversation(self.model, self.tokenizer, ["first question", "second question"], self.args())
        self.assertEqual(len(prompts), 2)
        self.assertNotIn("ACTUAL_FIRST_REPLY", prompts[0])
        self.assertIn("ACTUAL_FIRST_REPLY", prompts[1])
        self.assertEqual(result["messages"], [
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "ACTUAL_FIRST_REPLY"},
            {"role": "user", "content": "second question"},
            {"role": "assistant", "content": "ACTUAL_SECOND_REPLY"},
        ])

    def test_ppl_is_weighted_by_tokens_including_the_partial_batch(self):
        module = importlib.import_module("eval.eval_ppl")
        prefix, records, _ = self.packed_data()
        x, y = torch.from_numpy(records[:, :-1].astype(np.int64)), torch.from_numpy(records[:, 1:].astype(np.int64))
        with torch.inference_mode():
            logits = self.model(input_ids=x).logits
            expected = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="mean").item()
        args = self.args(packed_prefix=str(prefix), num_records=0, batch_size=2, loss_chunk_tokens=7, boundary_token=None)
        summary = module.evaluate_ppl(self.model, self.tokenizer, args)
        self.assertEqual(summary["records"], 3)
        self.assertEqual(summary["tokens"], 3 * self.config.max_seq_len)
        self.assertAlmostEqual(summary["mean_nll"], expected, places=5)
        self.assertAlmostEqual(summary["ppl"], math.exp(expected), delta=math.exp(expected) * 2e-6)

    def test_ppl_rejects_invalid_packed_metadata(self):
        module = importlib.import_module("eval.eval_ppl")
        prefix, _, metadata = self.packed_data("invalid")
        args = self.args(packed_prefix=str(prefix), num_records=0, batch_size=2, loss_chunk_tokens=7, boundary_token=None)
        for field, value in (("tokens_per_record", 99), ("num_sequences", 7), ("boundary_token_id", 999)):
            with self.subTest(field=field):
                prefix.with_suffix(".json").write_text(json.dumps(dict(metadata, **{field: value})))
                with self.assertRaises(ValueError):
                    module.evaluate_ppl(self.model, self.tokenizer, args)

    def test_ppl_counts_only_the_supervised_mask(self):
        module = importlib.import_module("eval.eval_ppl")
        prefix, records, _ = self.packed_data("masked")
        base = PackedPretrainDataset(prefix, self.config.max_seq_len, len(self.tokenizer), boundary_token="</s>")
        masks = torch.zeros((3, self.config.max_seq_len), dtype=torch.uint8)
        masks[0, :1] = 1
        masks[1, :8] = 1
        masks[2] = 1

        class MaskedDataset:
            metadata = base.metadata

            def __len__(_self):
                return len(base)

            def __getitem__(_self, index):
                x, y, _ = base[index]
                return x, y, masks[index]

        x, y = torch.from_numpy(records[:, :-1].astype(np.int64)), torch.from_numpy(records[:, 1:].astype(np.int64))
        with torch.inference_mode():
            logits = self.model(input_ids=x).logits
            token_losses = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none")
            expected = (token_losses * masks.reshape(-1)).sum().item() / masks.sum().item()
        args = self.args(packed_prefix=str(prefix), num_records=0, batch_size=2, loss_chunk_tokens=7, boundary_token=None)
        with mock.patch.object(module, "PackedPretrainDataset", return_value=MaskedDataset()):
            summary = module.evaluate_ppl(self.model, self.tokenizer, args)
        self.assertEqual(summary["tokens"], 41)
        self.assertAlmostEqual(summary["mean_nll"], expected, places=5)


if __name__ == "__main__":
    unittest.main()
