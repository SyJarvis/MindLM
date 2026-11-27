"""SFT gradient accumulation, checkpoint safety and exact training resume."""

import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

import full_sft as trainer
import training_utils
from mindlm.modeling_mindlm import MindLM, MindLMConfig


class SFTTrainingTest(unittest.TestCase):
    def make_config(self, dropout=0):
        return MindLMConfig(
            dim=16, n_layers=2, n_heads=4, n_kv_heads=2, linear_attn_heads=2,
            vocab_size=32, max_seq_len=16, hidden_dim=32, multiple_of=8,
            use_moe=False, layer_types=["attention", "linear_attention"], dropout=dropout,
        )

    def make_inputs(self, directory, config):
        rows = [(4, 1), (5, 3), (7, 2), (8, 4), (6, 1)]
        tokens, records = [], []
        for index, (length, answer) in enumerate(rows):
            records.append({"off": len(tokens), "n": length, "sup": [[length - 1 - answer, answer]]})
            tokens.extend([index + 1] + [((index + position) % 20) + 6 for position in range(length - 1)])
        bin_path, meta_path = Path(directory) / "tokens.bin", Path(directory) / "rows.jsonl"
        np.array(tokens, dtype=np.uint32).tofile(bin_path)
        meta_path.write_text("".join(json.dumps(record) + "\n" for record in records))
        torch.manual_seed(93)
        initial_path = Path(directory) / "initial.pt"
        torch.save({"model": MindLM(config).state_dict(), "config": config.to_dict(), "training_stage": "pretrain"}, initial_path)
        return bin_path, meta_path, initial_path

    def run_training(self, directory, config, inputs, resume=None, limit=0, epochs=2, accumulation=3,
                     weights_only=False, extra_args=()):
        bin_path, meta_path, initial_path = inputs
        output_dir = Path(directory)
        output_dir.mkdir()
        argv = [
            "full_sft.py", "--bin", str(bin_path), "--meta", str(meta_path),
            "--resume_from", str(resume or initial_path), "--out_dir", str(output_dir),
            "--device", "cpu", "--num_workers", "0", "--epochs", str(epochs),
            "--max_batch_count", "1", "--token_budget", "100", "--mega_batch", "3",
            "--accumulation_steps", str(accumulation), "--warmup_iters", "0",
            "--learning_rate", "0.003", "--weight_decay", "0.1", "--grad_clip", "1000000",
            "--save_interval", "1", "--log_interval", "1", "--limit_steps", str(limit),
        ]
        if resume is None or weights_only:
            argv.append("--resume_weights_only")
        argv.extend(extra_args)
        seen, updates, models = [], [], []
        original_step = torch.optim.AdamW.step

        def make_model(model_config):
            model = MindLM(model_config)
            model.tok_embeddings.register_forward_pre_hook(
                lambda _model, args: seen.append(args[0].detach().clone()),
            )
            models.append(model)
            return model

        def step(optimizer, *args, **kwargs):
            model = models[-1]
            updates.append({
                "model": copy.deepcopy(model.state_dict()),
                "grads": {name: parameter.grad.detach().clone() for name, parameter in model.named_parameters()
                          if parameter.grad is not None},
                "micro_count": len(seen),
                "lr": optimizer.param_groups[0]["lr"],
            })
            return original_step(optimizer, *args, **kwargs)

        output = io.StringIO()
        with mock.patch.object(sys, "argv", argv), \
                mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=object()), \
                mock.patch.object(trainer, "build_model_config", side_effect=lambda *_: copy.deepcopy(config)), \
                mock.patch.object(trainer, "MindLM", side_effect=make_model), \
                mock.patch.object(torch.optim.AdamW, "step", new=step), \
                mock.patch.object(torch, "autocast", side_effect=lambda **_: contextlib.nullcontext()), \
                contextlib.redirect_stdout(output):
            trainer.main()
        checkpoint_path = output_dir / "mindlm_sft_grouped_latest.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        return checkpoint_path, checkpoint, seen, updates, output.getvalue()

    def assert_nested_equal(self, actual, expected):
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        elif isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                self.assert_nested_equal(actual[key], expected[key])
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(len(actual), len(expected))
            for value, reference in zip(actual, expected):
                self.assert_nested_equal(value, reference)
        else:
            self.assertEqual(actual, expected)

    def test_full_and_tail_accumulations_match_all_supervised_tokens(self):
        config = self.make_config()
        with tempfile.TemporaryDirectory() as directory:
            inputs = self.make_inputs(directory, config)
            _, checkpoint, seen, updates, _ = self.run_training(
                Path(directory) / "train", config, inputs, epochs=1,
            )
            dataset = trainer.GroupedSFTDataset(*inputs[:2])
            self.assertEqual([update["micro_count"] for update in updates], [3, 5])
            first_micro = 0
            for update in updates:
                reference = MindLM(copy.deepcopy(config)).train()
                reference.load_state_dict(update["model"])
                supervised_logits, supervised_targets = [], []
                for input_ids in seen[first_micro:update["micro_count"]]:
                    index = int(input_ids[0, 0]) - 1
                    _, targets, mask = dataset[index]
                    logits = reference(input_ids=input_ids).logits[0]
                    supervised_logits.append(logits[mask.bool()])
                    supervised_targets.append(targets[mask.bool()])
                F.cross_entropy(torch.cat(supervised_logits), torch.cat(supervised_targets)).backward()
                for name, parameter in reference.named_parameters():
                    torch.testing.assert_close(update["grads"][name], parameter.grad, rtol=2e-5, atol=2e-6)
                first_micro = update["micro_count"]
            self.assertTrue(checkpoint["epoch_complete"])
            self.assertEqual(checkpoint["step"], 2)

    def test_resume_matches_uninterrupted_training_including_dropout_and_sampling(self):
        config = self.make_config(dropout=0.2)
        with tempfile.TemporaryDirectory() as directory:
            inputs = self.make_inputs(directory, config)
            torch.manual_seed(712)
            _, complete, all_seen, all_updates, _ = self.run_training(Path(directory) / "complete", config, inputs)
            for stop, epoch_complete in [(1, False), (2, True)]:
                with self.subTest(stop=stop):
                    torch.manual_seed(712)
                    path, partial, first_seen, first_updates, _ = self.run_training(
                        Path(directory) / f"partial{stop}", config, inputs, limit=stop,
                    )
                    self.assertEqual(partial["epoch_complete"], epoch_complete)
                    self.assertEqual(partial["step"], stop)
                    torch.manual_seed(9999)
                    _, resumed, rest_seen, rest_updates, _ = self.run_training(
                        Path(directory) / f"resumed{stop}", config, inputs, resume=path,
                    )
                    self.assert_nested_equal(first_seen + rest_seen, all_seen)
                    self.assertEqual([u["lr"] for u in first_updates + rest_updates], [u["lr"] for u in all_updates])
                    for key in ("model", "optimizer", "scaler", "epoch", "step", "epoch_complete"):
                        self.assert_nested_equal(resumed[key], complete[key])

    def test_full_resume_rejects_changes_to_batching_seed_and_learning_rate(self):
        config = self.make_config()
        with tempfile.TemporaryDirectory() as directory:
            inputs = self.make_inputs(directory, config)
            path, _, _, _, _ = self.run_training(Path(directory) / "partial", config, inputs, limit=1)
            for name, value in [("token_budget", "101"), ("seed", "1338"), ("learning_rate", "0.004")]:
                with self.subTest(argument=name), self.assertRaisesRegex(ValueError, "configuration mismatch"):
                    self.run_training(Path(directory) / name, config, inputs, resume=path,
                                      extra_args=[f"--{name}", value])

    def test_weights_only_start_resets_optimizer_schedule_and_run_identity(self):
        config = self.make_config()
        with tempfile.TemporaryDirectory() as directory:
            inputs = self.make_inputs(directory, config)
            path, partial, _, _, _ = self.run_training(Path(directory) / "partial", config, inputs, limit=1)
            partial["wandb_run_id"] = "previous-run"
            torch.save(partial, path)
            _, restarted, _, updates, _ = self.run_training(
                Path(directory) / "restart", config, inputs, resume=path, weights_only=True,
                limit=1, epochs=1, extra_args=["--token_budget", "101"],
            )
            self.assertEqual(restarted["step"], 1)
            self.assertEqual(len(updates), 1)
            self.assertEqual(updates[0]["lr"], 0.003)
            self.assert_nested_equal(updates[0]["model"], partial["model"])
            self.assertTrue(all(state["step"].item() == 1 for state in restarted["optimizer"]["state"].values()))
            self.assertIsNone(restarted["wandb_run_id"])

    def test_failed_atomic_save_preserves_previous_checkpoint(self):
        config = self.make_config()
        model = MindLM(config)
        optimizer = torch.optim.AdamW(model.parameters())
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            path.write_bytes(b"previous checkpoint")
            with mock.patch.object(torch, "save", side_effect=OSError("simulated write failure")):
                with self.assertRaisesRegex(OSError, "simulated write failure"):
                    training_utils.save_training_checkpoint(
                        path, model, optimizer, scaler, config, 0, 1, False, training_stage="sft",
                    )
            self.assertEqual(path.read_bytes(), b"previous checkpoint")
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_wandb_public_init_supports_new_runs_and_full_resume_without_util(self):
        config = self.make_config()
        run = SimpleNamespace(id="public-run-id", log=mock.Mock(), finish=mock.Mock())
        wandb_module = SimpleNamespace(init=mock.Mock(return_value=run))
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"wandb": wandb_module}):
            inputs = self.make_inputs(directory, config)
            path, partial, _, _, _ = self.run_training(
                Path(directory) / "partial", config, inputs, limit=1, extra_args=["--use_wandb"],
            )
            first_init = wandb_module.init.call_args.kwargs
            self.assertIsNone(first_init["id"])
            self.assertEqual(first_init["resume"], "never")
            self.assertEqual(partial["wandb_run_id"], run.id)
            _, resumed, _, _, _ = self.run_training(
                Path(directory) / "resume", config, inputs, resume=path, extra_args=["--use_wandb"],
            )
            second_init = wandb_module.init.call_args.kwargs
            self.assertEqual(second_init["id"], run.id)
            self.assertEqual(second_init["resume"], "must")
            self.assertEqual(resumed["wandb_run_id"], run.id)
            self.assertEqual(wandb_module.init.call_count, 2)


if __name__ == "__main__":
    unittest.main()
