"""HF export flow for MindLM checkpoints (pure state dict and standard)."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from mindlm.modeling_mindlm import MindLM, MindLMConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_PATH = PROJECT_ROOT / "tokenizers" / "mindlm_tokenizer"


def _load_export_module():
    path = PROJECT_ROOT / "scripts" / "export_model.py"
    spec = importlib.util.spec_from_file_location("mindlm_export_model_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ExportModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.export = _load_export_module()
        cls.temporary = tempfile.TemporaryDirectory(prefix="mindlm-export-tests-")
        cls.root = Path(cls.temporary.name)
        cls.tokenizer = AutoTokenizer.from_pretrained(
            str(TOKENIZER_PATH), local_files_only=True)
        cls.config = MindLMConfig(
            dim=16, n_layers=2, n_heads=2, n_kv_heads=1, linear_attn_heads=1,
            vocab_size=len(cls.tokenizer), max_seq_len=16, hidden_dim=32,
            multiple_of=8, layer_types=["attention", "linear_attention"],
            gradient_checkpointing="off",
            bos_token_id=cls.tokenizer.bos_token_id,
            eos_token_id=cls.tokenizer.eos_token_id,
            pad_token_id=cls.tokenizer.pad_token_id,
        )
        torch.manual_seed(911)
        cls.model = MindLM(cls.config).eval()
        cls.tokens = torch.tensor([[10, 11, 12, 13, 14]])

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def _assert_reloaded(self, output_dir, dtype, reference_logits):
        config = AutoConfig.from_pretrained(output_dir, trust_remote_code=True)
        self.assertEqual(config.architectures, ["MindLM"])
        self.assertEqual(config.auto_map, {
            "AutoConfig": "modeling_mindlm.MindLMConfig",
            "AutoModelForCausalLM": "modeling_mindlm.MindLM",
        })
        model = AutoModelForCausalLM.from_pretrained(
            output_dir, trust_remote_code=True, local_files_only=True, torch_dtype=dtype,
        )
        self.assertEqual(model.config.vocab_size, len(self.tokenizer))
        self.assertEqual(
            sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in self.model.parameters()),
        )
        self.assertIs(model.output.weight, model.tok_embeddings.weight)
        self.assertEqual(model.output.weight.dtype, dtype)
        self.assertFalse([b for b in model.buffers() if b.is_complex()])
        self.assertFalse([n for n, _ in model.named_buffers() if "mask" in n or "pos_cis" in n])
        self.assertTrue(model.pos_cis.is_complex())
        with torch.inference_mode():
            logits = model(input_ids=self.tokens).logits
        self.assertTrue(torch.isfinite(logits).all())
        if dtype == torch.float32:
            torch.testing.assert_close(logits, reference_logits, rtol=0, atol=0)
        else:
            self.assertTrue(torch.isfinite(logits).all())
            self.assertEqual(logits.dtype, dtype)

        from safetensors import safe_open
        with safe_open(str(Path(output_dir) / "model.safetensors"), framework="pt") as handle:
            keys = set(handle.keys())
        self.assertNotIn("output.weight", keys)
        self.assertIn("tok_embeddings.weight", keys)
        self.assertEqual(keys, set(self.model.state_dict().keys()) - {"output.weight"})
        self.assertTrue((Path(output_dir) / "__init__.py").is_file())
        self.assertTrue((Path(output_dir) / "modeling_mindlm.py").is_file())
        self.assertTrue((Path(output_dir) / "tokenizer_config.json").is_file())
        return model

    def test_pure_state_dict_with_contract_outer_layout(self):
        run_dir = self.root / "runs" / "runA"
        checkpoint_dir = run_dir / "checkpoints" / "update_00000001"
        checkpoint_dir.mkdir(parents=True)
        torch.save(self.model.state_dict(), checkpoint_dir / "weights.pt")
        (run_dir / "training_contract.json").write_text(json.dumps({
            "contract": {"task": "pretrain", "model_config": self.config.to_dict()},
        }), encoding="utf-8")
        output_dir = self.root / "export_pure_contract"
        with torch.inference_mode():
            expected = self.model(input_ids=self.tokens).logits
        self.export.export_model(
            "mindlm_0.2b_gdn", str(checkpoint_dir), str(output_dir),
            dtype="float32", tokenizer_path=str(TOKENIZER_PATH),
        )
        self._assert_reloaded(output_dir, torch.float32, expected)

    def test_pure_state_dict_compat_contract_layout_and_dtype(self):
        run_dir = self.root / "compat" / "runB"
        checkpoint_dir = run_dir / "checkpoints" / "update_00000002"
        checkpoint_dir.mkdir(parents=True)
        torch.save(self.model.state_dict(), checkpoint_dir / "weights.pt")
        (run_dir / "training_contract.json").write_text(json.dumps({
            "model_config": self.config.to_dict(),
        }), encoding="utf-8")
        output_dir = self.root / "export_compat_bfloat16"
        with torch.inference_mode():
            expected = self.model(input_ids=self.tokens).logits
        self.export.export_model(
            "mindlm_0.2b_gdn", str(checkpoint_dir), str(output_dir),
            dtype="bfloat16", tokenizer_path=str(TOKENIZER_PATH),
        )
        self._assert_reloaded(output_dir, torch.bfloat16, expected)

    def test_standard_checkpoint_with_embedded_config(self):
        checkpoint = self.root / "standard.pt"
        torch.save({
            "model": self.model.state_dict(),
            "config": self.config.to_dict(),
            "step": 12, "epoch": 1, "training_stage": "pretrain",
        }, checkpoint)
        output_dir = self.root / "export_standard_fp32"
        with torch.inference_mode():
            expected = self.model(input_ids=self.tokens).logits
        self.export.export_model(
            "mindlm_0.2b_gdn", str(checkpoint), str(output_dir),
            dtype="float32", tokenizer_path=str(TOKENIZER_PATH),
        )
        self._assert_reloaded(output_dir, torch.float32, expected)

    def test_vocab_mismatch_is_rejected(self):
        checkpoint = self.root / "bad_vocab.pt"
        state = dict(self.model.state_dict())
        state["tok_embeddings.weight"] = state["tok_embeddings.weight"][:-1]
        torch.save(state, checkpoint)
        contract = self.root / "badrun" / "training_contract.json"
        contract.parent.mkdir(parents=True)
        contract.write_text(json.dumps({"model_config": self.config.to_dict()}), encoding="utf-8")
        checkpoint = contract.parent / "weights.pt"
        torch.save(state, checkpoint)
        with self.assertRaisesRegex(ValueError, "vocabulary mismatch"):
            self.export.export_model(
                "mindlm_0.2b_gdn", str(checkpoint), str(self.root / "bad_out"),
                dtype="float32", tokenizer_path=str(TOKENIZER_PATH),
            )

    def test_untied_differing_weights_are_rejected(self):
        state = dict(self.model.state_dict())
        state["output.weight"] = state["output.weight"] + 1
        checkpoint = self.root / "untied.pt"
        torch.save(state, checkpoint)
        contract = self.root / "untiedrun" / "training_contract.json"
        contract.parent.mkdir(parents=True)
        contract.write_text(json.dumps({"model_config": self.config.to_dict()}), encoding="utf-8")
        checkpoint = contract.parent / "weights.pt"
        torch.save(state, checkpoint)
        with self.assertRaisesRegex(ValueError, "tied"):
            self.export.export_model(
                "mindlm_0.2b_gdn", str(checkpoint), str(self.root / "untied_out"),
                dtype="float32", tokenizer_path=str(TOKENIZER_PATH),
            )


class LazyBufferTest(unittest.TestCase):
    def test_state_dict_has_only_parameter_keys_and_lazy_pos_cis(self):
        config = MindLMConfig(
            dim=16, n_layers=2, n_heads=2, n_kv_heads=1, linear_attn_heads=1,
            vocab_size=32, max_seq_len=12, hidden_dim=32, multiple_of=8,
            layer_types=["attention", "linear_attention"],
        )
        model = MindLM(config).eval()
        expected_keys = set(model.state_dict().keys())
        self.assertEqual(expected_keys, {name for name, _ in model.named_parameters()} | {"output.weight"})
        self.assertNotIn("mask", dict(model.named_buffers()))
        self.assertNotIn("pos_cis", dict(model.named_buffers()))
        self.assertTrue(model.pos_cis.is_complex())
        self.assertEqual(tuple(model.pos_cis.shape), (12, 4))
        attention = model.layers[0].attention
        self.assertEqual(tuple(attention.mask.shape), (1, 1, 12, 12))
        self.assertTrue(attention.mask[0, 0, 0, 1])
        self.assertFalse(attention.mask[0, 0, 1, 0])
        # A pure linear model has no RoPE table and no attention mask.
        linear = MindLM(MindLMConfig(
            dim=16, n_layers=2, n_heads=2, n_kv_heads=1, linear_attn_heads=1,
            vocab_size=32, max_seq_len=12, hidden_dim=32, multiple_of=8,
            layer_types=["linear_attention", "linear_attention"],
        ))
        self.assertIsNone(linear.pos_cis)


if __name__ == "__main__":
    unittest.main()
