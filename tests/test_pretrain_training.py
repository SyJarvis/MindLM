"""Packed and streaming pretraining: gradients, schedules, checkpoints and resume."""

import contextlib
from collections import Counter
import copy
from datetime import timedelta
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.utils.data import DataLoader

import pretrain
from data_process.pretrain_stream import document_keys
from dataset import PackedPretrainDataset
from mindlm.modeling_mindlm import MindLM, MindLMConfig


torch.set_num_threads(1)


def small_config(dropout=0, **overrides):
    values = dict(
        dim=16, n_layers=2, n_heads=4, n_kv_heads=2, linear_attn_heads=2,
        vocab_size=32, max_seq_len=6, hidden_dim=32, multiple_of=8,
        layer_types=["attention", "linear_attention"], dropout=dropout,
        linear_attn_backend="fla", attention_backend="flash_attn_4",
        gradient_checkpointing="off",
    )
    values.update(overrides)
    return MindLMConfig(**values)


def small_moe_config(**overrides):
    values = dict(use_moe=True, n_routed_experts=8, num_experts_per_tok=2,
                  n_shared_experts=1, moe_intermediate_size=12,
                  shared_expert_intermediate_size=20, aux_loss_alpha=0.1,
                  gradient_checkpointing="all")
    values.update(overrides)
    return small_config(**values)


class MoEPretrainLossTest(unittest.TestCase):
    def test_summed_loss_includes_auxiliary_gradients_and_empty_batches_contribute_zero(self):
        torch.manual_seed(231)
        model = MindLM(small_moe_config()).train()
        inputs = torch.randint(32, (2, 5))
        targets = torch.randint(32, inputs.shape)
        mask = torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 1, 1]])
        output = model(input_ids=inputs)
        ce = F.cross_entropy(output.logits[mask.bool()], targets[mask.bool()], reduction="sum")
        expected = ce + mask.sum() * output.aux_loss
        expected.backward()
        gradients = {name: parameter.grad.clone() if parameter.grad is not None else None
                     for name, parameter in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        actual = pretrain.forward_loss(model, inputs, targets, mask, 2)
        torch.testing.assert_close(actual, expected)
        self.assertGreater(float((actual - ce).detach()), 0)
        actual.backward()
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter.grad, gradients[name], atol=2e-6, rtol=3e-5)
        model.zero_grad(set_to_none=True)
        empty = pretrain.forward_loss(model, inputs[:, :1], targets[:, :1], torch.zeros(2, 1), 2)
        self.assertEqual(empty.item(), 0)
        empty.backward()
        self.assertTrue(all(p.grad is None or not p.grad.count_nonzero() for p in model.parameters()))

    def test_evaluation_remains_cross_entropy_only(self):
        model = MindLM(small_moe_config()).eval()
        inputs = torch.randint(32, (1, 4))
        targets = torch.randint(32, inputs.shape)
        output = model(input_ids=inputs)
        self.assertIsNone(output.aux_loss)
        expected = F.cross_entropy(output.logits.flatten(0, 1), targets.flatten(), reduction="sum")
        torch.testing.assert_close(pretrain.forward_loss(model, inputs, targets, torch.ones_like(targets), 2), expected)


def assert_nested_equal(testcase, actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    elif isinstance(expected, dict):
        testcase.assertEqual(actual.keys(), expected.keys())
        for key in expected:
            assert_nested_equal(testcase, actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        testcase.assertEqual(len(actual), len(expected))
        for left, right in zip(actual, expected):
            assert_nested_equal(testcase, left, right)
    else:
        testcase.assertEqual(actual, expected)


class PackedTokenizer:
    eos_token = "</s>"
    eos_token_id = 1
    special_tokens_map = {"eos_token": "</s>"}
    def __len__(self):
        return 32
    def get_vocab(self):
        return {**{str(i): i for i in range(32) if i != self.eos_token_id}, self.eos_token: self.eos_token_id}
    def convert_tokens_to_ids(self, token):
        return self.get_vocab().get(token)
    all_special_tokens = ["</s>"]


class PackedPretrainTrainingTest(unittest.TestCase):
    def inputs(self, directory):
        for name, count, offset in [("train", 5, 0), ("val", 3, 10)]:
            prefix = Path(directory) / name
            np.array([[i + offset + 1] + [(i + j + offset) % 20 + 6 for j in range(6)] for i in range(count)],
                     dtype=np.uint32).tofile(prefix.with_suffix(".bin"))
            prefix.with_suffix(".json").write_text(json.dumps({"format": "mindlm_packed_pretrain_v1", "dtype": "uint32",
                "loss_mask_dtype": "uint8", "sequence_length": 6, "tokens_per_record": 7, "num_sequences": count,
                "tokenizer_vocab_size": 32, "boundary_token": "</s>", "boundary_token_id": 1}))
        return Path(directory) / "train", Path(directory) / "val"

    def run_main(self, directory, inputs, config, resume=None, limit=0, accumulation=2, epochs=2, extra=()):
        argv = ["pretrain.py", "--model_config", "mindlm_0.2b_gdn", "--train_data_prefix", str(inputs[0]),
            "--validation_data_prefix", str(inputs[1]), "--tokenizer_path", str(inputs[0].parent / "tokenizer"),
            "--output_dir", str(directory), "--batch_size", "2", "--gradient_accumulation_steps", str(accumulation),
            "--epochs", str(epochs), "--warmup_updates", "0", "--learning_rate", "0.003", "--grad_clip", "1000000",
            "--device", "cpu", "--dtype", "float32", "--num_workers", "0", "--loss_chunk_tokens", "3",
            "--save_interval", "1", "--eval_interval", "1", "--log_interval", "1", "--limit_updates", str(limit)]
        if resume:
            argv += ["--resume_from", str(resume)]
        argv += list(extra)
        seen, updates, models, projections = [], [], [], []
        original_step = torch.optim.AdamW.step
        def make_model(cfg):
            model = MindLM(cfg)
            model.tok_embeddings.register_forward_pre_hook(lambda _, args: seen.append(args[0].detach().clone()) if model.training else None)
            model.output.register_forward_pre_hook(lambda _, args: projections.append(tuple(args[0].shape)))
            models.append(model)
            return model
        def step(optimizer, *args, **kwargs):
            model = models[-1]
            updates.append({"model": copy.deepcopy(model.state_dict()), "micro_count": len(seen),
                "grads": {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None},
                "lr": optimizer.param_groups[0]["lr"]})
            return original_step(optimizer, *args, **kwargs)
        output = io.StringIO()
        with mock.patch.object(sys, "argv", argv), mock.patch.object(pretrain.AutoTokenizer, "from_pretrained", return_value=PackedTokenizer()), \
             mock.patch.object(pretrain, "build_model_config", side_effect=lambda *_: copy.deepcopy(config)), \
             mock.patch.object(pretrain, "MindLM", side_effect=make_model), mock.patch.object(torch.optim.AdamW, "step", new=step), \
             contextlib.redirect_stdout(output):
            pretrain.main()
        path = Path(directory) / "mindlm_pretrain_mindlm_0.2b_gdn_latest.pt"
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        self.assertTrue(projections)
        self.assertTrue(all(len(shape) == 2 and shape[0] <= 3 for shape in projections), projections)
        return path, checkpoint, seen, updates, output.getvalue()


    def test_main_token_weighting_for_full_tail_windows_and_small_last_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs = self.inputs(directory)
            dataset = PackedPretrainDataset(inputs[0], 6, 32)
            for accumulation in (2, 3):
                _, checkpoint, seen, updates, output = self.run_main(Path(directory) / str(accumulation), inputs, small_config(), accumulation=accumulation, epochs=1)
                first = 0
                for update in updates:
                    reference = MindLM(small_config()).train()
                    reference.load_state_dict(update["model"])
                    logits, targets = [], []
                    for ids in seen[first:update["micro_count"]]:
                        logits.append(reference(input_ids=ids).logits.reshape(-1, 32))
                        targets.append(torch.cat([dataset[int(row[0]) - 1][1] for row in ids]))
                    F.cross_entropy(torch.cat(logits), torch.cat(targets)).backward()
                    for n, p in reference.named_parameters():
                        torch.testing.assert_close(update["grads"][n], p.grad, atol=2e-6, rtol=3e-5)
                    first = update["micro_count"]
                self.assertEqual(first, 3)
                self.assertTrue(checkpoint["epoch_complete"])
                self.assertIn('"val_supervised_tokens": 18', output)

    def test_main_stop_resume_preserves_parameters_optimizer_rng_order_and_schedule(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs = self.inputs(directory)
            config = small_config(0.2)
            _, complete, seen, updates, _ = self.run_main(Path(directory) / "full", inputs, config)
            for stop, complete_epoch in [(1, False), (2, True)]:
                path, partial, seen1, updates1, _ = self.run_main(Path(directory) / f"stop{stop}", inputs, config, limit=stop)
                self.assertEqual(partial["epoch_complete"], complete_epoch)
                self.assertEqual(partial["extra_state"]["pretrain"]["contract"]["total_updates"], 4)
                torch.manual_seed(987)
                _, resumed, seen2, updates2, _ = self.run_main(Path(directory) / f"resume{stop}", inputs, config, resume=path)
                assert_nested_equal(self, seen, seen1 + seen2)
                self.assertEqual([x["lr"] for x in updates], [x["lr"] for x in updates1 + updates2])
                for key in ("model", "optimizer", "scaler", "epoch", "step", "epoch_complete", "extra_state"):
                    assert_nested_equal(self, resumed[key], complete[key])

    def test_resume_allows_batching_tuning_and_restores_training_state(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs = self.inputs(directory)
            config = small_config(0.2)
            config.gradient_checkpointing = "all"
            path, partial, _, _, _ = self.run_main(
                Path(directory) / "first", inputs, config, limit=1
            )
            saved = partial["extra_state"]["pretrain"]
            self.assertEqual(saved["version"], 2)
            self.assertNotIn("runtime", saved["contract"])
            self.assertEqual(saved["next_record"], 4)
            self.assertEqual(saved["last_metrics"]["update"], 1)
            self.assertAlmostEqual(
                saved["optimizer_step"]["learning_rate"],
                partial["optimizer"]["param_groups"][0]["lr"],
            )

            _, resumed, _, resumed_updates, _ = self.run_main(
                Path(directory) / "resumed",
                inputs,
                config,
                resume=path,
                extra=[
                    "--batch_size", "1",
                    "--gradient_accumulation_steps", "4",
                    "--loss_chunk_tokens", "2",
                    "--gradient_checkpointing", "off",
                ],
            )
            resumed_state = resumed["extra_state"]["pretrain"]
            self.assertEqual(resumed_state["contract"]["batch_size"], 1)
            self.assertEqual(resumed_state["contract"]["gradient_accumulation_steps"], 4)
            self.assertEqual(resumed_state["contract"]["loss_chunk_tokens"], 2)
            self.assertEqual(resumed_state["contract"]["config"]["gradient_checkpointing"], "off")
            self.assertEqual(resumed_state["schedule"], saved["schedule"])
            self.assertGreaterEqual(resumed_state["global_update"], saved["global_update"])
            expected_lr = pretrain.learning_rate_at(
                saved["global_update"],
                saved["schedule"]["total_updates"],
                saved["schedule"]["warmup_updates"],
                saved["schedule"]["base_learning_rate"],
            )
            self.assertAlmostEqual(resumed_updates[0]["lr"], expected_lr)

    def test_resume_rejects_changed_model_data_tokenizer_and_incomplete_state(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs = self.inputs(directory)
            _, original, _, _, _ = self.run_main(Path(directory) / "first", inputs, small_config(), limit=1)
            for key in ("config", "train", "val", "tokenizer", "zero_stage"):
                checkpoint = copy.deepcopy(original)
                contract = checkpoint["extra_state"]["pretrain"]["contract"]
                if key == "zero_stage":
                    contract[key] = 1
                elif key == "config":
                    contract[key]["dropout"] = 0.25
                    checkpoint["config"]["dropout"] = 0.25
                else:
                    contract[key]["changed"] = True
                path = Path(directory) / f"changed_{key}.pt"
                torch.save(checkpoint, path)
                with self.assertRaisesRegex(ValueError, "resume contract mismatch"):
                    self.run_main(Path(directory) / key, inputs, small_config(), resume=path)
            for field in ("next_record", "epoch_complete"):
                with self.subTest(missing=field):
                    checkpoint = copy.deepcopy(original)
                    del checkpoint["extra_state"]["pretrain"][field]
                    path = Path(directory) / f"missing_{field}.pt"
                    torch.save(checkpoint, path)
                    with self.assertRaisesRegex(ValueError, "missing state fields"):
                        self.run_main(Path(directory) / f"missing_{field}", inputs, small_config(), resume=path)
            checkpoint = copy.deepcopy(original)
            checkpoint["extra_state"]["pretrain"]["epoch_complete"] = 0
            path = Path(directory) / "invalid_epoch_complete.pt"
            torch.save(checkpoint, path)
            with self.assertRaises(ValueError):
                self.run_main(Path(directory) / "invalid_epoch_complete", inputs, small_config(), resume=path)

    def test_legacy_dense_resume_without_moe_defaults_and_moe_routing_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs = self.inputs(directory)
            _, legacy, _, _, _ = self.run_main(Path(directory) / "dense", inputs, small_config(), limit=1)
            for config in (legacy["config"], legacy["extra_state"]["pretrain"]["contract"]["config"]):
                for key in pretrain.MOE_CONFIG_FIELDS:
                    config.pop(key, None)
            path = Path(directory) / "legacy.pt"
            torch.save(legacy, path)
            _, resumed, _, _, _ = self.run_main(Path(directory) / "resumed", inputs, small_config(), resume=path)
            self.assertTrue(resumed["epoch_complete"])
            config = small_moe_config()
            path, _, _, _, _ = self.run_main(Path(directory) / "moe", inputs, config, limit=1)
            changed = small_moe_config(num_experts_per_tok=3)
            with self.assertRaisesRegex(ValueError, "resume contract mismatch"):
                self.run_main(Path(directory) / "wrong_routing", inputs, changed, resume=path)

    def test_heldout_token_mean_preserves_rng_gradient_and_train_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs = self.inputs(directory)
            loader = DataLoader(PackedPretrainDataset(inputs[1], 6, 32), batch_size=2)
            model = MindLM(small_config(0.2)).train()
            for p in model.parameters():
                p.grad = torch.zeros_like(p)
            before = pretrain.capture_rng_state(torch.device("cpu"))
            metrics = pretrain.evaluate(model, loader, torch.device("cpu"), "float32", 3)
            assert_nested_equal(self, pretrain.capture_rng_state(torch.device("cpu")), before)
            self.assertTrue(model.training)
            self.assertTrue(all(torch.count_nonzero(p.grad).item() == 0 for p in model.parameters()))
            model.eval()
            with torch.no_grad():
                logits, labels = [], []
                for ids, targets, _ in loader:
                    logits.append(model(input_ids=ids).logits.reshape(-1, 32)); labels.append(targets.reshape(-1))
                expected = F.cross_entropy(torch.cat(logits), torch.cat(labels)).item()
            self.assertAlmostEqual(metrics["val_loss"], expected, places=6)
            self.assertEqual(metrics["val_supervised_tokens"], 18)

    def test_optimizer_decay_groups_and_fp32_parameters(self):
        model = MindLM(small_config())
        marked = model.layers[0].attention.wq.weight
        marked._no_weight_decay = True
        optimizer = pretrain.build_optimizer(model, 0.003, 0.1, False)
        groups = {id(p): g["weight_decay"] for g in optimizer.param_groups for p in g["params"]}
        for name, p in model.named_parameters():
            exempt = p.ndim < 2 or name.endswith(("bias", "A_log", "dt_bias")) or p is marked
            self.assertEqual(groups[id(p)], 0 if exempt else 0.1, name)
            self.assertEqual(p.dtype, torch.float32)

    def test_zero_stage_is_opt_in_and_requires_multiple_initialized_ranks(self):
        self.assertEqual(pretrain.parse_args([]).zero_stage, 0)
        with self.assertRaisesRegex(ValueError, "initialized distributed"):
            pretrain.build_optimizer(MindLM(small_config()), 0.003, 0.1, False, zero_stage=1)
        with tempfile.TemporaryDirectory() as directory:
            inputs = self.inputs(directory)
            _, checkpoint, _, _, _ = self.run_main(Path(directory) / "out", inputs, small_config(), limit=1)
            self.assertNotIn("zero_stage", checkpoint["extra_state"]["pretrain"]["contract"])

    def test_invalid_arguments_existing_assets_and_conflicting_cursor_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs = self.inputs(directory)
            path, checkpoint, _, _, _ = self.run_main(Path(directory) / "first", inputs, small_config(), limit=1)
            with self.assertRaisesRegex(ValueError, "without existing pretraining checkpoints"):
                self.run_main(path.parent, inputs, small_config())
            for name in ("learning_rate", "weight_decay", "grad_clip"):
                with self.assertRaisesRegex(ValueError, "invalid warmup"):
                    self.run_main(Path(directory) / name, inputs, small_config(), extra=[f"--{name}", "nan"])
            checkpoint["step"] += 1
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "metadata and resume cursor disagree"):
                self.run_main(Path(directory) / "cursor", inputs, small_config(), resume=path)

    def test_public_wandb_id_roundtrip_without_private_helpers(self):
        calls = []
        handle = SimpleNamespace(id="pretrain-public", log=lambda *a, **k: None, finish=lambda: None)
        def init(**kwargs):
            calls.append(kwargs)
            return handle
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"wandb": SimpleNamespace(init=init)}):
            inputs = self.inputs(directory)
            path, partial, _, _, _ = self.run_main(Path(directory) / "first", inputs, small_config(), limit=1, extra=["--use_wandb"])
            _, resumed, _, _, _ = self.run_main(Path(directory) / "next", inputs, small_config(), resume=path, extra=["--use_wandb"])
        self.assertIsNone(calls[0]["id"])
        self.assertEqual(calls[0]["resume"], "never")
        self.assertEqual(calls[1]["id"], handle.id)
        self.assertEqual(calls[1]["resume"], "must")
        self.assertEqual(partial["wandb_run_id"], resumed["wandb_run_id"])


class StreamingTokenizer:
    eos_token = "</s>"
    eos_token_id = 31
    special_tokens_map = {"eos_token": "</s>"}

    def __init__(self):
        self.calls = 0

    def __len__(self):
        return 32

    def get_vocab(self):
        return {**{str(i): i for i in range(31)}, "</s>": 31}

    def convert_tokens_to_ids(self, token):
        return self.get_vocab().get(token)

    def __call__(self, text, add_special_tokens=False):
        self.calls += 1
        return {"input_ids": [int(character) + 1 for character in text]}


class StreamingPretrainTrainingTest(unittest.TestCase):
    def corpus(self, directory):
        # Each six-character document plus EOS occupies exactly one record.
        rows, counts = [], {False: 0, True: 0}
        for index in range(1000):
            text = f"{index:06d}"
            heldout = document_keys(text, 1337, 30, 500000)[2]
            if counts[heldout] < (4 if heldout else 5):
                rows.append({"text": text})
                counts[heldout] += 1
            if counts == {False: 5, True: 4}:
                break
        self.assertEqual(counts, {False: 5, True: 4})
        path = Path(directory) / "pretrain_t2t.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    def args(self, corpus, output, extra=()):
        return pretrain.parse_args([
            "--data_mode", "streaming", "--data_path", str(corpus),
            "--schedule_updates", "4", "--heldout_ppm", "500000",
            "--shuffle_window", "2", "--validation_max_records", "2",
            "--output_dir", str(output), "--tokenizer_path", str(corpus.parent / "tokenizer"),
            "--batch_size", "2", "--gradient_accumulation_steps", "2", "--epochs", "2",
            "--warmup_updates", "0", "--learning_rate", "0.003", "--grad_clip", "1000000",
            "--device", "cpu", "--dtype", "float32", "--loss_chunk_tokens", "3",
            "--save_interval", "1", "--eval_interval", "1", "--log_interval", "1",
            *extra,
        ])

    def run_training(self, corpus, output, config=None, extra=()):
        args = self.args(corpus, output, extra)
        config = config or small_config()
        seen, updates, models = [], [], []
        original_step = torch.optim.AdamW.step

        def make_model(cfg):
            model = MindLM(cfg)
            model.tok_embeddings.register_forward_pre_hook(
                lambda _, values: seen.append(values[0].detach().clone()) if model.training else None
            )
            models.append(model)
            return model

        def step(optimizer, *step_args, **step_kwargs):
            model = models[-1]
            updates.append({
                "model": copy.deepcopy(model.state_dict()), "micro_count": len(seen),
                "grads": {name: parameter.grad.detach().clone()
                          for name, parameter in model.named_parameters() if parameter.grad is not None},
                "lr": optimizer.param_groups[0]["lr"],
            })
            return original_step(optimizer, *step_args, **step_kwargs)

        output_text = io.StringIO()
        with mock.patch.object(pretrain.AutoTokenizer, "from_pretrained", return_value=StreamingTokenizer()), \
                mock.patch.object(pretrain, "build_model_config", side_effect=lambda *_: copy.deepcopy(config)), \
                mock.patch.object(pretrain, "MindLM", side_effect=make_model), \
                mock.patch.object(torch.optim.AdamW, "step", new=step), \
                contextlib.redirect_stdout(output_text):
            pretrain.run_training(args)
        checkpoint_path = Path(output) / "mindlm_pretrain_mindlm_0.2b_gdn_latest.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        return checkpoint_path, checkpoint, seen, updates, output_text.getvalue()


    def test_mode_defaults_constraints_and_boundary_resolution(self):
        packed = pretrain.parse_args(["--train_data_prefix", "train", "--validation_data_prefix", "val"])
        self.assertEqual(packed.num_workers, 4)
        self.assertTrue(packed.tokenizer_path.endswith("tokenizers/qwen3_tokenizer"))
        online = pretrain.parse_args(["--data_mode", "streaming", "--schedule_updates", "10"])
        self.assertEqual(online.num_workers, 0)
        self.assertEqual(online.data_path, "data/pretrain_t2t.jsonl")
        pretrain.validate_args(packed)
        pretrain.validate_args(online)
        invalid = [
            ["--data_mode", "streaming"],
            ["--data_mode", "streaming", "--schedule_updates", "0"],
            ["--data_mode", "streaming", "--schedule_updates", "2", "--num_workers", "1"],
            ["--data_mode", "streaming", "--schedule_updates", "2", "--train_data_prefix", "train"],
            ["--train_data_prefix", "train", "--validation_data_prefix", "val", "--schedule_updates", "2"],
            ["--data_mode", "streaming", "--schedule_updates", "2", "--validation_max_records", "0"],
            ["--data_mode", "streaming", "--schedule_updates", "2", "--heldout_ppm", "0"],
        ]
        for argv in invalid:
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                pretrain.validate_args(pretrain.parse_args(argv))
        self.assertEqual(pretrain.resolve_boundary_token(StreamingTokenizer()), ("</s>", 31))

    def test_initialization_does_not_tokenize_or_count_the_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = self.corpus(directory)
            tok = StreamingTokenizer()
            with mock.patch.object(pretrain.AutoTokenizer, "from_pretrained", return_value=tok), \
                    mock.patch.object(pretrain, "build_model_config", return_value=small_config()):
                trainer = pretrain.PackedPretrainTrainer(self.args(corpus, Path(directory) / "out"))
            self.assertEqual(tok.calls, 0)
            self.assertIsNone(trainer.plan.batches_per_epoch)
            self.assertIsNone(trainer.plan.updates_per_epoch)
            self.assertEqual(trainer.contract["train"]["corpus_sha256"], pretrain.sha256_file(corpus))

    def test_natural_eof_flushes_tail_and_matches_token_mean_gradients(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = self.corpus(directory)
            for accumulation in (2, 3):
                _, checkpoint, seen, updates, output = self.run_training(
                    corpus, Path(directory) / str(accumulation),
                    extra=["--epochs", "1", "--gradient_accumulation_steps", str(accumulation)],
                )
                first = 0
                for update in updates:
                    reference = MindLM(small_config()).train()
                    reference.load_state_dict(update["model"])
                    logits, targets = [], []
                    for ids in seen[first:update["micro_count"]]:
                        logits.append(reference(input_ids=ids).logits.reshape(-1, 32))
                        eos = torch.full((ids.size(0), 1), 31, dtype=torch.long)
                        targets.append(torch.cat([ids[:, 1:], eos], dim=1).reshape(-1))
                    F.cross_entropy(torch.cat(logits), torch.cat(targets)).backward()
                    for name, parameter in reference.named_parameters():
                        torch.testing.assert_close(update["grads"][name], parameter.grad, atol=2e-6, rtol=3e-5)
                    first = update["micro_count"]
                self.assertEqual(first, 3)
                self.assertEqual([batch.size(0) for batch in seen], [2, 2, 1])
                self.assertTrue(checkpoint["epoch_complete"])
                self.assertEqual(checkpoint["extra_state"]["pretrain"]["next_record"], 5)
                self.assertIn('"val_supervised_tokens": 12', output)
                self.assertIn("Pretrain complete", output)
                self.assertIn("schedule_updates=4", output)
                self.assertLess(len(updates), 4)
                self.assertEqual(checkpoint["extra_state"]["pretrain"]["last_metrics"]["train_discarded_tail_tokens"], 0)
            short_text = next(f"{index:02d}" for index in range(100)
                              if not document_keys(f"{index:02d}", 1337, 30, 500000)[2])
            corpus.write_text(corpus.read_text() + json.dumps({"text": short_text}) + "\n")
            _, checkpoint, _, _, output = self.run_training(
                corpus, Path(directory) / "discarded_tail", extra=["--epochs", "1"],
            )
            self.assertEqual(checkpoint["extra_state"]["pretrain"]["last_metrics"]["train_discarded_tail_tokens"], 3)
            self.assertIn('"train_discarded_tail_tokens": 3', output)

    def test_schedule_is_not_an_update_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            _, checkpoint, _, updates, output = self.run_training(
                self.corpus(directory), Path(directory) / "out",
                extra=["--epochs", "1", "--schedule_updates", "1"],
            )
            self.assertEqual(checkpoint["step"], 2)
            self.assertEqual(len(updates), 2)
            self.assertAlmostEqual(updates[-1]["lr"], 0.0003)
            self.assertIn("actual_updates=2 schedule_updates=1", output)

    def test_mid_epoch_and_epoch_end_resume_preserve_training_exactly(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = self.corpus(directory)
            config = small_config(dropout=0.2)
            _, complete, seen, updates, _ = self.run_training(corpus, Path(directory) / "full", config)
            for stop, epoch_complete in ((1, False), (2, True)):
                path, partial, first_seen, first_updates, output = self.run_training(
                    corpus, Path(directory) / f"stop{stop}", config,
                    extra=["--limit_updates", str(stop)],
                )
                self.assertEqual(partial["epoch_complete"], epoch_complete)
                self.assertIn("Pretrain paused", output)
                torch.manual_seed(987)
                _, resumed, rest_seen, rest_updates, _ = self.run_training(
                    corpus, Path(directory) / f"resume{stop}", config,
                    extra=["--resume_from", str(path)],
                )
                assert_nested_equal(self, first_seen + rest_seen, seen)
                self.assertEqual([item["lr"] for item in first_updates + rest_updates],
                                 [item["lr"] for item in updates])
                for key in ("model", "optimizer", "scaler", "epoch", "step", "epoch_complete", "extra_state"):
                    assert_nested_equal(self, resumed[key], complete[key])

    def test_resume_rejects_changed_source_schedule_and_invalid_cursor(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = self.corpus(directory)
            path, partial, _, _, _ = self.run_training(
                corpus, Path(directory) / "partial", extra=["--limit_updates", "1"],
            )
            with self.assertRaisesRegex(ValueError, "resume contract mismatch"):
                self.run_training(corpus, Path(directory) / "schedule",
                                  extra=["--resume_from", str(path), "--schedule_updates", "8"])
            broken = copy.deepcopy(partial)
            broken["extra_state"]["pretrain"]["next_record"] = 100
            broken["extra_state"]["pretrain"]["next_batch"] = 50
            bad_path = Path(directory) / "bad_cursor.pt"
            torch.save(broken, bad_path)
            with self.assertRaises(ValueError):
                self.run_training(corpus, Path(directory) / "cursor", extra=["--resume_from", str(bad_path)])
            corpus.write_text(corpus.read_text() + '{"text":"123456"}\n')
            with self.assertRaisesRegex(ValueError, "resume contract mismatch"):
                self.run_training(corpus, Path(directory) / "source", extra=["--resume_from", str(path)])


def _distributed_training_worker(rank, directory, use_moe=False, zero_stage=0):
    root = Path(directory)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(root / "rendezvous").as_uri(),
                            rank=rank, world_size=2, timeout=timedelta(seconds=60))
    helper = StreamingPretrainTrainingTest()
    corpus = root / "pretrain_t2t.jsonl"
    original_step = torch.optim.AdamW.step
    try:
        runs = [("gradient", 0, None, 0, 1), ("full", 0, None, 0.2, 2)]
        for stop in (1, 2):
            runs.extend([(f"stop{stop}", stop, None, 0.2, 2),
                         (f"resume{stop}", 0, f"stop{stop}", 0.2, 2)])
        if use_moe and zero_stage == 0:
            runs = runs[:1]
        if zero_stage == 1:
            runs.insert(0, ("baseline", 0, None, 0, 1))
        for label, limit, resume, dropout, epochs in runs:
            seen, updates, models = [], [], []
            cfg = small_moe_config(dropout=dropout) if use_moe else small_config(dropout)
            cfg.gradient_checkpointing = "all"

            def make_model(config):
                model = MindLM(config)
                model.tok_embeddings.register_forward_pre_hook(
                    lambda _, values: seen.append(values[0].detach().clone()) if model.training else None
                )
                models.append(model)
                return model

            def step(optimizer, *args, **kwargs):
                model = models[-1]
                updates.append({"model": copy.deepcopy(model.state_dict()), "micro_count": len(seen),
                                "grads": {name: p.grad.detach().clone() for name, p in model.named_parameters()
                                          if p.grad is not None}})
                result = original_step(optimizer, *args, **kwargs)
                updates[-1]["owned_state"] = [name for name, parameter in model.named_parameters()
                                               if parameter in optimizer.state]
                return result

            stage = 0 if label == "baseline" else zero_stage
            extra = ["--zero_stage", str(stage)]
            extra += ["--epochs", str(epochs), "--validation_max_records", "16", "--limit_updates", str(limit)]
            if resume:
                extra += ["--resume_from", str(root / resume / "mindlm_pretrain_mindlm_0.2b_gdn_latest.pt")]
            with mock.patch.object(pretrain.AutoTokenizer, "from_pretrained", return_value=StreamingTokenizer()), \
                    mock.patch.object(pretrain, "build_model_config", side_effect=lambda *_: copy.deepcopy(cfg)), \
                    mock.patch.object(pretrain, "MindLM", side_effect=make_model), \
                    mock.patch.object(torch.optim.AdamW, "step", new=step), \
                    (root / f"{label}-rank{rank}.log").open("w") as log, contextlib.redirect_stdout(log):
                args = helper.args(corpus, root / label, extra)
                trainer = pretrain.PackedPretrainTrainer(args)
                if stage == 1:
                    assert trainer.loss_model.gradient_as_bucket_view
                    assert not trainer.optimizer._overlap_with_ddp
                trainer.train()
                dist.barrier()
                if stage == 1:
                    assert not trainer.optimizer._all_state_dicts
                    local_parameters = set(trainer.optimizer.optim.state)
                    assert local_parameters < set(trainer.model.parameters())
                    assert all(trainer.optimizer._param_to_rank[p] == rank for p in local_parameters)
                    if resume:
                        assert not trainer.optimizer.state
                    if label == "gradient":
                        baseline = torch.load(root / "baseline/mindlm_pretrain_mindlm_0.2b_gdn_latest.pt",
                                              weights_only=True)
                        actual = torch.load(root / label / "mindlm_pretrain_mindlm_0.2b_gdn_latest.pt",
                                            weights_only=True)
                        assert_nested_equal(helper, actual["model"], baseline["model"])
                        assert_nested_equal(helper, actual["optimizer"], baseline["optimizer"])
                        assert actual["extra_state"]["pretrain"]["contract"]["zero_stage"] == 1
                        bad_args = helper.args(corpus, root / "bad_stage", [
                            "--epochs", "1", "--validation_max_records", "16",
                            "--resume_from", str(root / label / "mindlm_pretrain_mindlm_0.2b_gdn_latest.pt")])
                        with helper.assertRaisesRegex(ValueError, "resume contract mismatch"):
                            pretrain.PackedPretrainTrainer(bad_args)
            torch.save({"seen": seen, "updates": updates}, root / f"{label}-rank{rank}.pt")
            dist.barrier()
    finally:
        dist.destroy_process_group()


class DistributedPretrainTrainingTest(unittest.TestCase):
    zero_stage = 0

    def test_moe_unused_experts_empty_rank_and_token_weighted_auxiliary_gradients(self):
        with tempfile.TemporaryDirectory(prefix="mindlm-moe-ddp-") as directory:
            root = Path(directory)
            train, heldout = [], []
            for index in range(1000):
                text = f"{index:06d}"
                (heldout if document_keys(text, 1337, 30, 500000)[2] else train).append(text)
                if len(train) >= 7 and len(heldout) >= 7:
                    break
            rows = [text for pair in zip(train[:7], heldout[:7]) for text in pair]
            (root / "pretrain_t2t.jsonl").write_text("".join(json.dumps({"text": x}) + "\n" for x in rows))
            context = mp.spawn(_distributed_training_worker, args=(directory, True, self.zero_stage), nprocs=2, join=False)
            deadline = time.monotonic() + 90
            try:
                while not context.join(timeout=1):
                    if time.monotonic() > deadline:
                        self.fail("distributed MoE training did not finish within 90 seconds")
            finally:
                for process in context.processes:
                    if process.is_alive():
                        process.terminate()
                    process.join(timeout=5)
            results = [torch.load(root / f"gradient-rank{rank}.pt", weights_only=True) for rank in range(2)]
            if self.zero_stage == 1:
                self.assertTrue(all(set(a["owned_state"]).isdisjoint(b["owned_state"])
                                    for a, b in zip(results[0]["updates"], results[1]["updates"])))
            self.assertTrue(all(not batch.any() for batch in results[1]["seen"]))
            self.assertEqual([len(result["updates"]) for result in results], [2, 2])
            first = 0
            for index, update in enumerate(results[0]["updates"]):
                reference = MindLM(small_moe_config()).train()
                reference.load_state_dict(update["model"])
                total, count = 0, 0
                for ids in results[0]["seen"][first:update["micro_count"]]:
                    targets = torch.cat([ids[:, 1:], torch.full((ids.size(0), 1), 31, dtype=torch.long)], dim=1)
                    output = reference(input_ids=ids)
                    total = total + F.cross_entropy(output.logits.flatten(0, 1), targets.flatten(), reduction="sum")
                    total = total + ids.numel() * output.aux_loss
                    count += ids.numel()
                first = update["micro_count"]
                (total / count).backward()
                for rank, result in enumerate(results):
                    actual = result["updates"][index]["grads"]
                    for name, parameter in reference.named_parameters():
                        gradient = parameter.grad if parameter.grad is not None else torch.zeros_like(parameter)
                        torch.testing.assert_close(actual.get(name, torch.zeros_like(parameter)), gradient,
                                                   atol=3e-6, rtol=5e-5, msg=f"rank {rank}: {name}")

            if self.zero_stage == 1:
                complete = torch.load(root / "full/mindlm_pretrain_mindlm_0.2b_gdn_latest.pt", weights_only=True)
                for stop in (1, 2):
                    partial = torch.load(root / f"stop{stop}/mindlm_pretrain_mindlm_0.2b_gdn_latest.pt", weights_only=True)
                    self.assertEqual(partial["epoch_complete"], stop == 2)
                    resumed = torch.load(root / f"resume{stop}/mindlm_pretrain_mindlm_0.2b_gdn_latest.pt", weights_only=True)
                    for key in ("model", "optimizer", "scaler", "epoch", "step", "epoch_complete", "extra_state"):
                        assert_nested_equal(self, resumed[key], complete[key])

    def test_sharded_uneven_training_global_gradients_and_exact_resume(self):
        with tempfile.TemporaryDirectory(prefix="mindlm-ddp-test-") as directory:
            root = Path(directory)
            train, heldout = [], []
            for index in range(1000):
                text = f"{index:06d}"
                (heldout if document_keys(text, 1337, 30, 500000)[2] else train).append(text)
                if len(train) >= 9 and len(heldout) >= 5:
                    break
            # Rank 0 receives seven training rows; rank 1 receives two and
            # then reaches EOF early. All heldout rows belong to rank 1.
            rows = []
            for index in range(7):
                rows.extend([train[index], train[7 + index] if index < 2 else heldout[index - 2]])
            (root / "pretrain_t2t.jsonl").write_text("".join(json.dumps({"text": x}) + "\n" for x in rows))
            context = mp.spawn(_distributed_training_worker, args=(directory, False, self.zero_stage), nprocs=2, join=False)
            deadline = time.monotonic() + 90
            try:
                while not context.join(timeout=1):
                    if time.monotonic() > deadline:
                        self.fail("distributed training did not finish within 90 seconds")
            finally:
                for process in context.processes:
                    if process.is_alive():
                        process.terminate()
                    process.join(timeout=5)

            results = [torch.load(root / f"gradient-rank{rank}.pt", weights_only=True) for rank in range(2)]
            if self.zero_stage == 1:
                self.assertTrue(all(set(a["owned_state"]).isdisjoint(b["owned_state"])
                                    for a, b in zip(results[0]["updates"], results[1]["updates"])))
            real_rows = [tuple(row.tolist()) for result in results for batch in result["seen"] for row in batch
                         if bool(row.any())]
            expected_rows = [tuple(int(ch) + 1 for ch in text) for text in train[:9]]
            self.assertEqual(Counter(real_rows), Counter(expected_rows))
            self.assertEqual([len(result["updates"]) for result in results], [2, 2])
            first = [0, 0]
            for update_index in range(2):
                reference = MindLM(small_config()).train()
                reference.load_state_dict(results[0]["updates"][update_index]["model"])
                ids = []
                for rank, result in enumerate(results):
                    last = result["updates"][update_index]["micro_count"]
                    ids.extend(batch for batch in result["seen"][first[rank]:last] if bool(batch.any()))
                    first[rank] = last
                inputs = torch.cat(ids)
                targets = torch.cat([inputs[:, 1:], torch.full((inputs.size(0), 1), 31, dtype=torch.long)], dim=1)
                F.cross_entropy(reference(input_ids=inputs).logits.flatten(0, 1), targets.flatten()).backward()
                for rank, result in enumerate(results):
                    for name, parameter in reference.named_parameters():
                        torch.testing.assert_close(result["updates"][update_index]["grads"][name], parameter.grad,
                                                   atol=3e-6, rtol=5e-5)
            complete = torch.load(root / "full/mindlm_pretrain_mindlm_0.2b_gdn_latest.pt", weights_only=True)
            self.assertEqual(complete["step"], 4)
            state = complete["extra_state"]["pretrain"]
            self.assertEqual(state["last_metrics"]["val_supervised_tokens"], 30)
            self.assertEqual([s["cursor"]["next_record"] for s in state["distributed"]["rank_states"]], [7, 2])
            for stop in (1, 2):
                resumed = torch.load(root / f"resume{stop}/mindlm_pretrain_mindlm_0.2b_gdn_latest.pt", weights_only=True)
                for key in ("model", "optimizer", "scaler", "epoch", "step", "epoch_complete", "extra_state"):
                    assert_nested_equal(self, resumed[key], complete[key])


class ZeroOnePretrainTrainingTest(DistributedPretrainTrainingTest):
    """Repeat real two-rank AdamW/empty-rank/resume coverage with sharded state."""

    zero_stage = 1


if __name__ == "__main__":
    unittest.main()
