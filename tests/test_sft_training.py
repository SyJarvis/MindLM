"""SFT gradient accumulation, checkpoint safety and exact training resume."""

import contextlib
import copy
import io
import json
import random
import sys
import tempfile
import time
import unittest
from collections import Counter
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

import full_sft as trainer
import training_utils
from mindlm.modeling_mindlm import MindLM, MindLMConfig

torch.set_num_threads(1)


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

    def test_moe_grouped_loss_reductions_gradients_and_empty_supervision(self):
        torch.manual_seed(232)
        config = self.make_config().to_dict()
        config.update(use_moe=True, n_routed_experts=8, num_experts_per_tok=2,
                      n_shared_experts=1, moe_intermediate_size=12,
                      shared_expert_intermediate_size=20, aux_loss_alpha=0.1,
                      gradient_checkpointing="all")
        model = MindLM(MindLMConfig(**config)).train()
        inputs = torch.randint(32, (2, 5))
        targets = torch.randint(32, inputs.shape)
        mask = torch.tensor([[0, 0, 1, 1, 1], [0, 0, 0, 0, 1]])
        for reduction in ("sum", "mean"):
            with self.subTest(reduction=reduction):
                model.zero_grad(set_to_none=True)
                output = model(input_ids=inputs)
                ce = F.cross_entropy(output.logits[mask.bool()], targets[mask.bool()], reduction=reduction)
                weight = mask.sum() if reduction == "sum" else 1
                expected = ce + weight * output.aux_loss
                expected.backward()
                gradients = {name: parameter.grad.clone() if parameter.grad is not None else None
                             for name, parameter in model.named_parameters()}
                model.zero_grad(set_to_none=True)
                actual = trainer.grouped_forward_loss(model, inputs, targets, mask, 2, reduction)
                torch.testing.assert_close(actual, expected)
                actual.backward()
                for name, parameter in model.named_parameters():
                    torch.testing.assert_close(parameter.grad, gradients[name], rtol=3e-5, atol=2e-6)
                model.zero_grad(set_to_none=True)
                empty = trainer.grouped_forward_loss(model, inputs, targets, torch.zeros_like(mask), 2, reduction)
                self.assertEqual(empty.item(), 0)
                empty.backward()
                self.assertTrue(all(p.grad is None or not p.grad.count_nonzero() for p in model.parameters()))

    def test_moe_resume_rejects_changed_routing_with_identical_weight_shapes(self):
        config_dict = self.make_config().to_dict()
        config_dict.update(use_moe=True, n_routed_experts=8, num_experts_per_tok=2,
                           n_shared_experts=1, moe_intermediate_size=12,
                           shared_expert_intermediate_size=20)
        config = MindLMConfig(**config_dict)
        with tempfile.TemporaryDirectory() as directory:
            inputs = self.make_inputs(directory, config)
            path, _, _, _, _ = self.run_training(Path(directory) / "partial", config, inputs, limit=1)
            changed = copy.deepcopy(config)
            changed.num_experts_per_tok = 3
            with self.assertRaisesRegex(ValueError, "checkpoint model config mismatch"):
                self.run_training(Path(directory) / "wrong_routing", changed, inputs, resume=path)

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


class FixtureTokenizer:
    special_tokens_map = {}

    def get_vocab(self):
        return {str(i): i for i in range(32)}


class FixtureStream(torch.utils.data.IterableDataset):
    """Deterministic token fixture for independently checking trainer math."""

    def __init__(self, data_path, tokenizer, max_length, rank=0, world_size=1, seed=1337,
                 window_rows=1024, split="train", heldout_ppm=5000, max_records=None):
        self.rows = [json.loads(line) for line in Path(data_path).read_text().splitlines()]
        self.rows = [row for i, row in enumerate(self.rows) if i % world_size == rank and row["split"] == split]
        self.seed, self.epoch, self.start_record, self.max_records = seed, 0, 0, max_records

    def set_epoch(self, epoch):
        self.epoch = epoch

    def set_start_record(self, count):
        self.start_record = count

    def __iter__(self):
        rows = list(self.rows)
        random.Random(self.seed + self.epoch).shuffle(rows)
        if self.max_records is not None:
            rows = rows[:self.max_records]
        if self.start_record > len(rows):
            raise ValueError("saved cursor exceeds stream")
        for row in rows[self.start_record:]:
            ids = torch.tensor(row["ids"], dtype=torch.long)
            yield ids[:-1], ids[1:], torch.tensor(row["mask"], dtype=torch.long)


def online_args(root, output, resume=None, limit=0, epochs=2, heldout=500000):
    return ["full_sft.py", "--data_mode", "streaming", "--data_path", str(root / "rows.jsonl"),
            "--resume_from", str(resume or root / "initial.pt"), "--out_dir", str(output),
            "--device", "cpu", "--num_workers", "0", "--epochs", str(epochs), "--batch_size", "2",
            "--accumulation_steps", "2", "--schedule_updates", "8", "--warmup_iters", "0",
            "--learning_rate", "0.003", "--grad_clip", "1000000", "--heldout_ppm", str(heldout),
            "--validation_max_records", "16", "--eval_batch_size", "2", "--eval_interval", "1",
            "--save_interval", "1", "--log_interval", "1", "--limit_steps", str(limit),
            *(["--resume_weights_only"] if resume is None else [])]


def make_online_fixture(root, config, other_train_rows=2):
    rows = []
    for index in range(14):
        n = 3 + index % 5
        rows.append({"ids": [index + 1] + [17 + (index + j) % 12 for j in range(n)],
                     "mask": [0] * (n - 1 - index % 2) + [1] * (1 + index % 2),
                     "split": "train" if index % 2 == 0 or index < 2 * other_train_rows else "heldout"})
    (root / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    torch.manual_seed(93)
    torch.save({"model": MindLM(config).state_dict(), "config": config.to_dict(), "training_stage": "pretrain",
                "step": 999, "optimizer": {"state": "pretrain state must not be loaded"}, "scaler": {},
                "extra_state": {"pretrain": {"distributed": {"world_size": 8, "rank_states": []}}}},
               root / "initial.pt")
    return rows


def distributed_sft_worker(rank, directory):
    root = Path(directory)
    dist.init_process_group("gloo", init_method=(root / "rendezvous").as_uri(), rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    original_step = torch.optim.AdamW.step
    try:
        runs = [("gradient", 0, None, 0.0, 1), ("full", 0, None, 0.2, 2)]
        for stop in (1, 2):
            runs.extend([(f"stop{stop}", stop, None, 0.2, 2), (f"resume{stop}", 0, f"stop{stop}", 0.2, 2)])
        for label, limit, resume, dropout, epochs in runs:
            config = SFTTrainingTest().make_config(dropout)
            config.gradient_checkpointing = "all"
            seen, updates, models = [], [], []

            def make_model(cfg):
                model = MindLM(cfg)
                model.tok_embeddings.register_forward_pre_hook(
                    lambda _, values: seen.append(values[0].detach().clone()) if model.training else None)
                models.append(model)
                return model

            def step(optimizer, *args, **kwargs):
                updates.append({"model": copy.deepcopy(models[-1].state_dict()), "micro_count": len(seen),
                                "grads": {name: p.grad.detach().clone() for name, p in models[-1].named_parameters()
                                          if p.grad is not None}})
                return original_step(optimizer, *args, **kwargs)

            argv = online_args(root, root / label,
                               root / resume / "mindlm_sft_streaming_latest.pt" if resume else None,
                               limit, epochs)
            # Each initial checkpoint has the same weights; dropout is an intentional runtime override here.
            def load(model, path, location):
                result = training_utils.load_model_checkpoint(model, path, location)
                result["config"]["dropout"] = dropout
                return result

            with mock.patch.object(sys, "argv", argv), \
                    mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=FixtureTokenizer()), \
                    mock.patch("data_process.sft_stream.StreamingSFTDataset", FixtureStream), \
                    mock.patch.object(trainer, "build_model_config", side_effect=lambda *_: copy.deepcopy(config)), \
                    mock.patch.object(trainer, "MindLM", side_effect=make_model), \
                    mock.patch.object(trainer, "load_model_checkpoint", side_effect=load), \
                    mock.patch.object(torch.optim.AdamW, "step", new=step), \
                    mock.patch.object(torch, "autocast", side_effect=lambda **_: contextlib.nullcontext()), \
                    (root / f"{label}-rank{rank}.log").open("w") as log, contextlib.redirect_stdout(log):
                trainer.main()
            torch.save({"seen": seen, "updates": updates}, root / f"{label}-rank{rank}.pt")
            dist.barrier()
    finally:
        dist.destroy_process_group()


class OnlineSFTTrainingTest(unittest.TestCase):
    def test_real_online_chat_tools_weights_only_and_resume_guards(self):
        from transformers import AutoTokenizer

        helper = SFTTrainingTest()
        tokenizer = AutoTokenizer.from_pretrained(
            str(Path(__file__).resolve().parents[1] / "tokenizers/mindlm_tokenizer"), local_files_only=True)
        config = helper.make_config(dropout=0.2)
        config.vocab_size = len(tokenizer)
        config.max_seq_len = 512
        config.layer_types = ["attention", "attention"]
        config.gradient_checkpointing = "all"
        rows = [{"messages": [{"role": "user", "content": f"Question {i}"},
                               {"role": "assistant", "content": f"Answer {i}"}]} for i in range(4)]
        rows.append({"tools": [{"type": "function", "function": {"name": "weather", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}}}}}], "messages": [
                {"role": "user", "content": "Weather in Beijing?"},
                {"role": "assistant", "content": None, "tool_calls": [{"type": "function", "function": {
                    "name": "weather", "arguments": '{"city":"Beijing"}'}}]},
                {"role": "tool", "content": '{"temperature":20}'},
                {"role": "assistant", "content": "It is 20 degrees."}]})
        rows.append({"messages": [{"role": "user", "content": "Missing assistant response"}]})
        rows.append({"messages": [{"role": "invalid", "content": "Unsupported role"}]})
        with tempfile.TemporaryDirectory(prefix="mindlm-sft-online-") as directory:
            root = Path(directory)
            (root / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            torch.manual_seed(93)
            initial = {"model": MindLM(config).state_dict(), "config": config.to_dict(), "training_stage": "pretrain",
                       "step": 999, "optimizer": {"state": "must not load pretrain optimizer"}, "scaler": {},
                       "extra_state": {"pretrain": {"distributed": {"world_size": 8, "rank_states": []}}}}
            torch.save(initial, root / "initial.pt")

            run_logs = {}

            def run(label, resume=None, limit=0):
                argv = online_args(root, root / label, resume, limit, epochs=1, heldout=0)
                captured = io.StringIO()
                with mock.patch.object(sys, "argv", argv), \
                        mock.patch.object(trainer, "build_model_config", side_effect=lambda *_: copy.deepcopy(config)), \
                        contextlib.redirect_stdout(captured):
                    trainer.main()
                run_logs[label] = captured.getvalue()
                path = root / label / "mindlm_sft_streaming_latest.pt"
                return path, torch.load(path, weights_only=True)

            _, complete = run("full")
            path, partial = run("partial", limit=1)
            self.assertEqual(partial["step"], 1)
            self.assertTrue(all(value["step"].item() == 1 for value in partial["optimizer"]["state"].values()))
            self.assertFalse(torch.equal(partial["model"]["tok_embeddings.weight"], initial["model"]["tok_embeddings.weight"]))
            _, resumed = run("resume", path)
            self.assertEqual(complete["step"], 2)
            helper.assert_nested_equal(resumed, complete)
            self.assertFalse(list(root.rglob("*.bin")))
            stats = [json.loads(line.split(" ", 1)[1]) for line in run_logs["full"].splitlines()
                     if line.startswith("SFT_DATA_STATS ")]
            self.assertEqual(stats[-1]["errors"], 1)
            self.assertEqual(stats[-1]["empty_answers"], 1)
            self.assertEqual(stats[-1]["records"], 5)

            for cursor_value, expected in ((1, "splits an unconsumed"), (100, "exceeds")):
                broken = copy.deepcopy(partial)
                broken["extra_state"]["streaming_sft"]["rank_states"][0]["cursor"]["next_record"] = cursor_value
                damaged = root / f"bad{cursor_value}.pt"
                torch.save(broken, damaged)
                with self.assertRaisesRegex(ValueError, expected):
                    run(f"bad-cursor-{cursor_value}", damaged)
            (root / "rows.jsonl").write_text((root / "rows.jsonl").read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "contract mismatch"):
                run("changed-source", path)

    def test_distributed_uneven_and_empty_ranks_gradients_and_exact_resume(self):
        helper = SFTTrainingTest()
        for other_train_rows in (2, 1, 0):
            with self.subTest(other_train_rows=other_train_rows), tempfile.TemporaryDirectory(prefix="mindlm-sft-ddp-") as directory:
                root = Path(directory)
                rows = make_online_fixture(root, helper.make_config(), other_train_rows)
                context = mp.spawn(distributed_sft_worker, args=(directory,), nprocs=2, join=False)
                deadline = time.monotonic() + 90
                try:
                    while not context.join(timeout=1):
                        if time.monotonic() > deadline:
                            self.fail("distributed SFT did not finish within 90 seconds")
                finally:
                    for process in context.processes:
                        if process.is_alive():
                            process.terminate()
                        process.join(timeout=5)
                results = [torch.load(root / f"gradient-rank{rank}.pt", weights_only=True) for rank in range(2)]
                seen = [int(row[0]) for result in results for batch in result["seen"] for row in batch if row.any()]
                self.assertEqual(Counter(seen), Counter(row["ids"][0] for row in rows if row["split"] == "train"))
                by_id = {row["ids"][0]: row for row in rows}
                first = [0, 0]
                self.assertEqual([len(result["updates"]) for result in results], [2, 2])
                for update_index in range(2):
                    reference = MindLM(helper.make_config()).train()
                    reference.load_state_dict(results[0]["updates"][update_index]["model"])
                    logits, labels = [], []
                    for rank, result in enumerate(results):
                        last = result["updates"][update_index]["micro_count"]
                        for batch in result["seen"][first[rank]:last]:
                            for ids in batch:
                                if not ids.any():
                                    continue
                                row = by_id[int(ids[0])]
                                ids = torch.tensor(row["ids"])
                                mask = torch.tensor(row["mask"]).bool()
                                logits.append(reference(input_ids=ids[:-1].unsqueeze(0)).logits[0][mask])
                                labels.append(ids[1:][mask])
                        first[rank] = last
                    F.cross_entropy(torch.cat(logits), torch.cat(labels)).backward()
                    for result in results:
                        for name, parameter in reference.named_parameters():
                            torch.testing.assert_close(result["updates"][update_index]["grads"][name], parameter.grad,
                                                       atol=3e-6, rtol=5e-5)
                complete = torch.load(root / "full/mindlm_sft_streaming_latest.pt", weights_only=True)
                self.assertEqual(complete["step"], 4)
                expected_val_tokens = sum(sum(row["mask"]) for row in rows if row["split"] == "heldout")
                metrics = [json.loads(line.split(" ", 1)[1]) for line in (root / "full-rank0.log").read_text().splitlines()
                           if line.startswith("SFT_METRICS ")]
                self.assertTrue(metrics)
                self.assertTrue(all(m["val_supervised_tokens"] == expected_val_tokens for m in metrics))
                self.assertEqual([s["cursor"]["next_record"] for s in complete["extra_state"]["streaming_sft"]["rank_states"]],
                                 [7, other_train_rows])
                for stop in (1, 2):
                    resumed = torch.load(root / f"resume{stop}/mindlm_sft_streaming_latest.pt", weights_only=True)
                    helper.assert_nested_equal(resumed, complete)


if __name__ == "__main__":
    unittest.main()
