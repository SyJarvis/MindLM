"""Distributed gradient equivalence, exact resume, strict contract, and fault-injection tests.

Covers items 4 (distributed EOF), 6, 7, 8, and 9 of
docs/training/mindlm-training-pipeline-design.md section 11.1.
"""

from __future__ import annotations

from contextlib import redirect_stdout
from datetime import timedelta
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from mindlm.modeling_mindlm import MindLM, MindLMConfig
from pipeline.backends import JsonlIndexedBackend, collate_sft_batch, make_zero_supervision_dummy_batch
from pipeline.contracts import ContractMismatchError
from pipeline.prep import PrepConfig, SourceSpec, build_eligibility_table, prepare_jsonl_index
from pipeline.trainer import (
    IndexedPipelineTrainer,
    PipelineLossModule,
    TrainerConfig,
    _align_optimizer_state_devices,
    commit_distributed_checkpoint,
    resolve_latest_checkpoint,
    verify_committed_checkpoint_dir,
)


torch.set_num_threads(1)


class SmallPretrainTokenizer:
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

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        ids = [
            self._vocab.get(tok, 2 + (sum(tok.encode("utf-8")) % (self.vocab_size - 2)))
            for tok in text.split()
        ]
        return {"input_ids": ids}


def make_small_model_config(use_moe: bool = False) -> MindLMConfig:
    base = dict(
        dim=16,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        linear_attn_heads=2,
        vocab_size=32,
        max_seq_len=8,
        hidden_dim=32,
        multiple_of=8,
        layer_types=["attention", "linear_attention"],
        dropout=0.0,
        linear_attn_backend="fla",
        attention_backend="flash_attn_4",
        gradient_checkpointing="off",
    )
    if use_moe:
        base.update(
            use_moe=True,
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_shared_experts=1,
            moe_intermediate_size=12,
            shared_expert_intermediate_size=16,
            aux_loss_alpha=0.1,
        )
    return MindLMConfig(**base)


def _write_pretrain_corpus(root: Path, n_docs: int = 24, uneven: bool = False) -> Path:
    idx_dir = root / "index"
    jsonl_path = root / "corpus.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as stream:
        for i in range(n_docs):
            dom = "alpha" if i % 2 == 0 else "beta"
            # Uneven document lengths guarantee different pack counts across ranks.
            length = (3 + (i % 5) * 4) if uneven else (5 + (i % 4) * 2)
            words = [f"w{2 + ((i * 7 + j) % 28)}" for j in range(length)]
            stream.write(json.dumps({"text": " ".join(words), "domain": dom}) + "\n")
    prepare_jsonl_index(
        [SourceSpec(str(jsonl_path), "src0", "alpha")],
        idx_dir,
        PrepConfig(task="pretrain", split_seed=77, val_ppm=200_000, test_ppm=0, num_buckets=4),
    )
    return idx_dir


def _spawn_distributed(worker_fn, nprocs: int, args: tuple) -> None:
    ctx = mp.spawn(worker_fn, args=args, nprocs=nprocs, join=False)
    deadline = time.monotonic() + 120
    try:
        while not ctx.join(timeout=0.5):
            if time.monotonic() > deadline:
                raise AssertionError(f"distributed worker timed out after 120s (nprocs={nprocs})")
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
            proc.join(timeout=5)


def _ddp_gradient_equivalence_worker(rank: int, world_size: int, directory: str, use_moe: bool):
    root = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=(root / "rendezvous").as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        config = make_small_model_config(use_moe=use_moe)
        torch.manual_seed(1234)
        model = MindLM(config).train()
        ddp_loss = torch.nn.parallel.DistributedDataParallel(
            PipelineLossModule(model, chunk_tokens=4),
            broadcast_buffers=False,
            find_unused_parameters=use_moe,
        )

        # Variable length & supervision density microbatches across 2 accum steps:
        # Rank 0 step 0: 5 supervised tokens; Rank 0 step 1: 2 supervised tokens
        # Rank 1 step 0: 0 supervised tokens (zero-supervision rank!); Rank 1 step 1: 6 supervised tokens
        all_batches = {
            0: [
                (
                    torch.tensor([[2, 3, 4, 5, 6, 7]]),
                    torch.tensor([[3, 4, 5, 6, 7, 1]]),
                    torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0, 1.0]]),
                ),
                (
                    torch.tensor([[8, 9, 10, 0]]),
                    torch.tensor([[9, 10, 1, 0]]),
                    torch.tensor([[0.0, 1.0, 1.0, 0.0]]),
                ),
            ],
            1: [
                (
                    torch.tensor([[0, 0, 0, 0]]),
                    torch.tensor([[0, 0, 0, 0]]),
                    torch.tensor([[0.0, 0.0, 0.0, 0.0]]),
                ),
                (
                    torch.tensor([[11, 12, 13, 14, 15, 16]]),
                    torch.tensor([[12, 13, 14, 15, 16, 1]]),
                    torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]]),
                ),
            ],
        }

        local_tok = 0
        for step_idx, (inp, tgt, mask) in enumerate(all_batches[rank]):
            sync_ctx = ddp_loss.no_sync() if step_idx == 0 else torch.enable_grad()
            with sync_ctx:
                total_loss, _ce, sup = ddp_loss(inp, tgt, mask)
                total_loss.backward()
            local_tok += int(round(float(sup.item())))

        t_global = torch.tensor([local_tok], dtype=torch.int64)
        dist.all_reduce(t_global, op=dist.ReduceOp.SUM)
        scale = float(world_size) / float(t_global.item())
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(scale)

        if rank == 0:
            # Compute single-process exact reference over all non-empty microbatches.
            torch.manual_seed(1234)
            ref_model = MindLM(config).train()
            ref_mod = PipelineLossModule(ref_model, chunk_tokens=4)
            ref_total_loss = torch.zeros(())
            ref_total_tok = 0
            for r in range(world_size):
                for inp, tgt, mask in all_batches[r]:
                    l_sum, _ce, sup = ref_mod(inp, tgt, mask)
                    ref_total_loss = ref_total_loss + l_sum
                    ref_total_tok += int(round(float(sup.item())))
            (ref_total_loss / float(ref_total_tok)).backward()

            for (name, p_ddp), (_rn, p_ref) in zip(model.named_parameters(), ref_model.named_parameters()):
                if p_ref.grad is None:
                    assert p_ddp.grad is None or p_ddp.grad.abs().max().item() == 0.0, name
                else:
                    torch.testing.assert_close(p_ddp.grad, p_ref.grad, atol=1e-5, rtol=1e-4, msg=name)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _ddp_zero1_wsd_override_worker(rank: int, world_size: int, directory: str):
    """2-rank ZeRO-1 MoE strict resume: Cosine (accum=2) -> WSD (accum=1) with overrides."""
    root = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=(root / "rendezvous").as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        idx_dir = root / "idx"
        run1 = root / "run1"
        run2 = root / "run2"
        tok = SmallPretrainTokenizer()
        model_cfg = make_small_model_config(use_moe=True)

        cfg1 = TrainerConfig(
            task="pretrain",
            max_seq_len=6,
            batch_size=1,
            accumulation_steps=2,
            epochs=2,
            max_updates=2,
            schedule_updates=8,
            warmup_updates=1,
            learning_rate=5e-4,
            min_lr_ratio=0.1,
            lr_schedule="cosine",
            dtype="float32",
            zero_stage=1,
            seed=1337,
            num_workers=0,
            max_inflight=4,
            eval_interval=0,
            save_interval=2,
            eval_batch_size=2,
            log_interval=0,
            device="cpu",
        )
        cfg2 = TrainerConfig(
            task="pretrain",
            max_seq_len=6,
            batch_size=1,
            accumulation_steps=1,
            epochs=2,
            max_updates=5,
            schedule_updates=5,
            warmup_updates=1,
            learning_rate=6e-4,
            min_lr_ratio=0.02,
            lr_schedule="wsd",
            wsd_decay_updates=2,
            wsd_decay_shape="linear",
            dtype="float32",
            zero_stage=1,
            seed=1337,
            num_workers=0,
            max_inflight=4,
            eval_interval=0,
            save_interval=5,
            eval_batch_size=2,
            log_interval=0,
            device="cpu",
        )
        with JsonlIndexedBackend(idx_dir) as backend:
            t1 = IndexedPipelineTrainer(model_cfg, cfg1, backend, tok, run1)
            t1.train()
            dist.barrier()
            ckpt = run1 / "checkpoints" / "update_00000002"
            t2 = IndexedPipelineTrainer(
                model_cfg,
                cfg2,
                backend,
                tok,
                run2,
                resume_from=ckpt,
                allow_lr_schedule_override=True,
                allow_accumulation_override=True,
            )
            t2.train()
            if rank == 0:
                assert len(t2.history) == 3, f"expected 3 resumed updates, got {len(t2.history)}"
                # decay_start = 5 - 2 = 3: step 2 stable (6e-4), step 3 decay start (6e-4), step 4 midpoint (linear 0.5)
                assert abs(t2.history[0]["lr"] - 6e-4) < 1e-9
                assert abs(t2.history[1]["lr"] - 6e-4) < 1e-9
                expected_mid = 6e-4 * 0.02 + (6e-4 - 6e-4 * 0.02) * 0.5
                assert abs(t2.history[2]["lr"] - expected_mid) < 1e-9
                assert all(math.isfinite(h["loss"]) for h in t2.history)
                assert (run2 / "checkpoints" / "update_00000005" / "COMMIT_MANIFEST.json").is_file()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _ddp_resume_and_eof_worker(rank: int, world_size: int, directory: str, zero_stage: int, use_moe: bool):
    root = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=(root / "rendezvous").as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        idx_dir = root / "index"
        tokenizer = SmallPretrainTokenizer()
        model_cfg = make_small_model_config(use_moe=use_moe)

        common = dict(
            task="pretrain",
            max_seq_len=6,
            batch_size=1,
            accumulation_steps=2,
            epochs=2,
            schedule_updates=20,
            warmup_updates=2,
            learning_rate=1e-3,
            dtype="float32",
            zero_stage=zero_stage,
            seed=2026,
            num_workers=2,
            max_inflight=4,
            eval_interval=3,
            device="cpu",
        )

        # Run A: continuous for 5 updates.
        with JsonlIndexedBackend(idx_dir) as backend_a:
            trainer_a = IndexedPipelineTrainer(
                model_config=model_cfg,
                trainer_config=TrainerConfig(**common, max_updates=5, save_interval=0),
                backend=backend_a,
                tokenizer=tokenizer,
                out_dir=root / "run_continuous",
            )
            res_a = trainer_a.train()
            weights_a = {k: v.detach().clone() for k, v in trainer_a.model.state_dict().items()}
            hist_a = trainer_a.history

        # Run B part 1: run 2 updates (mid-epoch, mid-packer-buffer, non-empty prefetch) & commit checkpoint.
        with JsonlIndexedBackend(idx_dir) as backend_b1:
            trainer_b1 = IndexedPipelineTrainer(
                model_config=model_cfg,
                trainer_config=TrainerConfig(**common, max_updates=2, save_interval=2),
                backend=backend_b1,
                tokenizer=tokenizer,
                out_dir=root / "run_resumed",
            )
            trainer_b1.train()

        dist.barrier()
        latest_ckpt = resolve_latest_checkpoint(root / "run_resumed" / "checkpoints")
        assert latest_ckpt is not None
        if rank == 0:
            checksums = json.loads((latest_ckpt / "checksums.json").read_text(encoding="utf-8"))
            train_state = torch.load(latest_ckpt / "train_state.pt", map_location="cpu", weights_only=False)
            if zero_stage == 1:
                for r in range(world_size):
                    shard_name = f"optim_rank{r:04d}.pt"
                    assert (latest_ckpt / shard_name).is_file(), shard_name
                    assert shard_name in checksums, shard_name
                assert train_state["optimizer"] is None
                assert train_state["optimizer_sharded"] is True
                assert train_state["optimizer_world_size"] == world_size
                assert train_state["optimizer_shards"] == {r: f"optim_rank{r:04d}.pt" for r in range(world_size)}
            else:
                assert train_state["optimizer"] is not None
                assert train_state["optimizer_sharded"] is False
        dist.barrier()

        # Run B part 2: strict resume to update 5.
        with JsonlIndexedBackend(idx_dir) as backend_b2:
            trainer_b2 = IndexedPipelineTrainer(
                model_config=model_cfg,
                trainer_config=TrainerConfig(**common, max_updates=5, save_interval=0),
                backend=backend_b2,
                tokenizer=tokenizer,
                out_dir=root / "run_resumed",
                resume_from=latest_ckpt,
            )
            res_b = trainer_b2.train()
            weights_b = {k: v.detach().clone() for k, v in trainer_b2.model.state_dict().items()}
            hist_b_tail = trainer_b2.history

        assert res_a["global_update"] == 5 and res_b["global_update"] == 5
        assert len(hist_b_tail) == 3
        for idx in range(3):
            a_rec = hist_a[2 + idx]
            b_rec = hist_b_tail[idx]
            assert a_rec["rank_batch_hash"] == b_rec["rank_batch_hash"], (idx, a_rec, b_rec)
            assert abs(a_rec["lr"] - b_rec["lr"]) < 1e-12
            assert abs(a_rec["loss"] - b_rec["loss"]) < 1e-5, (idx, a_rec["loss"], b_rec["loss"])
            assert a_rec["supervised_tokens"] == b_rec["supervised_tokens"]
            if "val_loss" in a_rec:
                assert abs(a_rec["val_loss"] - b_rec["val_loss"]) < 1e-5

        for k in weights_a:
            torch.testing.assert_close(weights_b[k], weights_a[k], atol=1e-5, rtol=1e-4, msg=k)
        dist.barrier()

        if rank == 0 and zero_stage == 1:
            shard1 = latest_ckpt / "optim_rank0001.pt"
            shard1.write_bytes(shard1.read_bytes()[:16])
            try:
                verify_committed_checkpoint_dir(latest_ckpt)
            except ValueError as err:
                assert "corrupted checkpoint file optim_rank0001.pt" in str(err), str(err)
            else:
                raise AssertionError("expected corrupted optim_rank0001.pt to be rejected")
            shard1.unlink()
            try:
                verify_committed_checkpoint_dir(latest_ckpt)
            except ValueError as err:
                assert "missing checkpoint file optim_rank0001.pt" in str(err), str(err)
            else:
                raise AssertionError("expected missing optim_rank0001.pt to be rejected")
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _ddp_uneven_eof_3rank_worker(rank: int, world_size: int, directory: str):
    """Section 11.1 items 3 & 4: 3 ranks with uneven pack counts and non-divisible N finish cleanly."""
    root = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=(root / "rendezvous").as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        idx_dir = root / "index"
        tokenizer = SmallPretrainTokenizer()
        model_cfg = make_small_model_config(use_moe=False)
        with JsonlIndexedBackend(idx_dir) as backend:
            trainer = IndexedPipelineTrainer(
                model_config=model_cfg,
                trainer_config=TrainerConfig(
                    task="pretrain",
                    max_seq_len=6,
                    batch_size=1,
                    accumulation_steps=2,
                    epochs=1,
                    schedule_updates=20,
                    warmup_updates=1,
                    learning_rate=1e-3,
                    dtype="float32",
                    seed=99,
                    save_interval=100,
                    eval_interval=0,
                    device="cpu",
                ),
                backend=backend,
                tokenizer=tokenizer,
                out_dir=root / "run_3rank",
            )
            summary = trainer.train()
            eval_report = trainer.evaluate()
            assert summary["global_update"] >= 1
            assert eval_report["val_supervised_tokens"] > 0
            assert eval_report["val_loss"] is not None
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _ddp_save_failure_worker(rank: int, world_size: int, directory: str):
    """Section 11.1 item 8: disk-full / rename failure broadcasts to all ranks & preserves prior commit."""
    root = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=(root / "rendezvous").as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        idx_dir = root / "index"
        tokenizer = SmallPretrainTokenizer()
        model_cfg = make_small_model_config(use_moe=False)
        with JsonlIndexedBackend(idx_dir) as backend:
            trainer = IndexedPipelineTrainer(
                model_config=model_cfg,
                trainer_config=TrainerConfig(
                    task="pretrain",
                    max_seq_len=6,
                    batch_size=1,
                    accumulation_steps=1,
                    epochs=1,
                    max_updates=1,
                    schedule_updates=10,
                    warmup_updates=1,
                    learning_rate=1e-3,
                    dtype="float32",
                    zero_stage=1,
                    save_interval=1,
                    device="cpu",
                ),
                backend=backend,
                tokenizer=tokenizer,
                out_dir=root / "run_fault",
            )
            trainer.train()

            # Prior valid commit exists.
            prior = resolve_latest_checkpoint(root / "run_fault" / "checkpoints")
            assert prior is not None

            # Inject rename failure during next commit on rank 0 -> both ranks must raise & prior stays intact.
            with mock.patch("pipeline.trainer.os.replace", side_effect=OSError("simulated disk full")):
                raised = False
                try:
                    commit_distributed_checkpoint(
                        checkpoints_root=root / "run_fault" / "checkpoints",
                        model=trainer.model,
                        optimizer=trainer.optimizer,
                        scaler=trainer.scaler,
                        model_config=trainer.model_config,
                        training_contract=trainer.training_contract,
                        rank_state={"rank": rank},
                        global_update=2,
                        epoch=0,
                        epoch_complete=False,
                        training_stage="pretrain",
                        zero_stage=1,
                    )
                except RuntimeError as err:
                    assert "simulated disk full" in str(err)
                    raised = True
                assert raised, f"rank {rank} did not receive broadcasted commit failure"

            # Verify ZeRO consolidated CPU cache released on all ranks.
            assert not trainer.optimizer._all_state_dicts
            # Prior commit and LATEST.json remain completely valid and no temp dir left behind.
            after = resolve_latest_checkpoint(root / "run_fault" / "checkpoints")
            assert after == prior
            leftovers = [p for p in (root / "run_fault" / "checkpoints").iterdir() if p.name.endswith(".tmp")]
            assert not leftovers
        dist.barrier()
    finally:
        dist.destroy_process_group()


class PipelineTrainingTest(unittest.TestCase):
    def test_ddp_token_normalized_gradient_matches_single_process_dense_and_moe(self):
        """Section 11.1 item 6: variable-length + zero-supervision rank matches global token CE."""
        for use_moe in (False, True):
            with self.subTest(use_moe=use_moe), tempfile.TemporaryDirectory(prefix="mindlm-grad-") as tmp:
                _spawn_distributed(_ddp_gradient_equivalence_worker, 2, (2, tmp, use_moe))

    def test_global_zero_token_window_skips_update_without_div_zero(self):
        """Section 11.1 item 6: T_global == 0 skips optimizer & scheduler cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            idx_dir = _write_pretrain_corpus(root, n_docs=8)
            tokenizer = SmallPretrainTokenizer()
            with JsonlIndexedBackend(idx_dir) as backend:
                trainer = IndexedPipelineTrainer(
                    model_config=make_small_model_config(),
                    trainer_config=TrainerConfig(
                        task="pretrain",
                        max_seq_len=6,
                        batch_size=1,
                        accumulation_steps=1,
                        epochs=1,
                        max_updates=1,
                        schedule_updates=5,
                        warmup_updates=1,
                        learning_rate=1e-3,
                        dtype="float32",
                        device="cpu",
                    ),
                    backend=backend,
                    tokenizer=tokenizer,
                    out_dir=root / "run_zero",
                )
                before_weights = {k: v.clone() for k, v in trainer.model.state_dict().items()}
                # Patch stream to emit one dummy batch then stop.
                dummy = make_zero_supervision_dummy_batch(1, 6, 0)
                with mock.patch("pipeline.trainer.PretrainRankStream.has_next", side_effect=[True, True, False, False]), \
                        mock.patch("pipeline.trainer.PretrainRankStream.next_microbatch", return_value=dummy):
                    summary = trainer.train()
                self.assertEqual(summary["global_update"], 0)
                for k, v in trainer.model.state_dict().items():
                    torch.testing.assert_close(v, before_weights[k], atol=0, rtol=0)

    def test_ddp_exact_resume_zero0_zero1_dense_and_moe(self):
        """Section 11.1 item 7: mid-epoch, mid-packer-buffer, concurrent prefetch strict resume."""
        for zero_stage, use_moe in ((0, False), (1, False), (1, True)):
            with self.subTest(zero_stage=zero_stage, use_moe=use_moe), \
                    tempfile.TemporaryDirectory(prefix="mindlm-resume-") as tmp:
                _write_pretrain_corpus(Path(tmp), n_docs=32, uneven=True)
                _spawn_distributed(_ddp_resume_and_eof_worker, 2, (2, tmp, zero_stage, use_moe))

    def test_three_rank_uneven_pack_counts_synchronized_eof(self):
        """Section 11.1 items 3 & 4: 3 ranks with non-divisible N and unequal pack counts finish."""
        with tempfile.TemporaryDirectory(prefix="mindlm-3rank-") as tmp:
            _write_pretrain_corpus(Path(tmp), n_docs=23, uneven=True)
            _spawn_distributed(_ddp_uneven_eof_3rank_worker, 3, (3, tmp))

    def test_distributed_commit_fault_injection_preserves_prior_checkpoint(self):
        """Section 11.1 item 8: rank-0 IO failure broadcasts and leaves prior commit intact."""
        with tempfile.TemporaryDirectory(prefix="mindlm-fault-") as tmp:
            _write_pretrain_corpus(Path(tmp), n_docs=16)
            _spawn_distributed(_ddp_save_failure_worker, 2, (2, tmp))

    def test_corrupted_truncated_checkpoint_rejected_and_strict_contract_guards_and_weights_only(self):
        """Section 11.1 items 8 & 9: truncated/corrupted ckpt, contract mismatch, weights-only init."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            idx_dir = _write_pretrain_corpus(root, n_docs=16)
            tokenizer = SmallPretrainTokenizer()
            model_cfg = make_small_model_config()

            with JsonlIndexedBackend(idx_dir) as backend:
                trainer = IndexedPipelineTrainer(
                    model_config=model_cfg,
                    trainer_config=TrainerConfig(
                        task="pretrain",
                        max_seq_len=6,
                        batch_size=1,
                        accumulation_steps=1,
                        epochs=1,
                        max_updates=2,
                        schedule_updates=10,
                        warmup_updates=1,
                        learning_rate=1e-3,
                        dtype="float32",
                        save_interval=2,
                        device="cpu",
                    ),
                    backend=backend,
                    tokenizer=tokenizer,
                    out_dir=root / "run_base",
                )
                trainer.train()
                eval_before = trainer.evaluate()
                # Verify evaluation does not report zero for an empty domain (none here, test below).
                self.assertIsNotNone(eval_before["val_loss"])
                ckpt_dir = resolve_latest_checkpoint(root / "run_base" / "checkpoints")
                assert ckpt_dir is not None

                # Strict resume rejects mismatched learning rate / seed / contract.
                with self.assertRaises(ContractMismatchError):
                    IndexedPipelineTrainer(
                        model_config=model_cfg,
                        trainer_config=TrainerConfig(
                            task="pretrain",
                            max_seq_len=6,
                            batch_size=1,
                            accumulation_steps=1,
                            epochs=1,
                            max_updates=4,
                            schedule_updates=10,
                            warmup_updates=1,
                            learning_rate=5e-4,  # mismatch!
                            dtype="float32",
                            device="cpu",
                        ),
                        backend=backend,
                        tokenizer=tokenizer,
                        out_dir=root / "run_mismatch",
                        resume_from=ckpt_dir,
                    )

                # Weights-only creates fresh run, resets global_update=0, records parent_checkpoint.
                wo_trainer = IndexedPipelineTrainer(
                    model_config=model_cfg,
                    trainer_config=TrainerConfig(
                        task="pretrain",
                        max_seq_len=6,
                        batch_size=1,
                        accumulation_steps=1,
                        epochs=1,
                        max_updates=1,
                        schedule_updates=10,
                        warmup_updates=1,
                        learning_rate=5e-4,
                        dtype="float32",
                        device="cpu",
                    ),
                    backend=backend,
                    tokenizer=tokenizer,
                    out_dir=root / "run_weights_only",
                    resume_from=ckpt_dir,
                    weights_only=True,
                )
                self.assertEqual(wo_trainer.global_update, 0)
                self.assertEqual(wo_trainer.parent_checkpoint, str(ckpt_dir.resolve()))
                for k, v in trainer.model.state_dict().items():
                    torch.testing.assert_close(wo_trainer.model.state_dict()[k], v, atol=0, rtol=0)

                # Truncate weights.pt -> checksum verification must fail closed.
                weights_file = ckpt_dir / "weights.pt"
                weights_file.write_bytes(weights_file.read_bytes()[:64])
                with self.assertRaisesRegex(ValueError, "corrupted checkpoint file"):
                    verify_committed_checkpoint_dir(ckpt_dir)

    def test_align_optimizer_state_devices_moves_step_to_cuda(self):
        """Verify _align_optimizer_state_devices moves CPU AdamW step tensors to CUDA for ZeRO-0 and ZeRO-1."""
        class _TrackingStepTensor(torch.Tensor):
            @staticmethod
            def __new__(cls):
                t = torch.Tensor._make_subclass(cls, torch.tensor(3.0))
                t.moved_to = None
                return t

            def to(self, *args, **kwargs):
                self.moved_to = kwargs.get("device", args[0] if args else None)
                return self

        fake_cuda = types.SimpleNamespace(type="cuda")

        # ZeRO-0: moves optimizer.state[p]["step"] to CUDA.
        step0 = _TrackingStepTensor()
        opt0 = types.SimpleNamespace(state={"p0": {"step": step0, "exp_avg": torch.zeros(2)}})
        _align_optimizer_state_devices(opt0, fake_cuda, zero_stage=0)
        self.assertIs(step0.moved_to, fake_cuda)

        # ZeRO-1: moves optimizer.optim.state[p]["step"] to CUDA.
        step1 = _TrackingStepTensor()
        opt1 = types.SimpleNamespace(
            state={},
            optim=types.SimpleNamespace(state={"p0": {"step": step1, "exp_avg": torch.zeros(2)}}),
        )
        _align_optimizer_state_devices(opt1, fake_cuda, zero_stage=1)
        self.assertIs(step1.moved_to, fake_cuda)

        # CPU device: leaves step tensor untouched.
        step_cpu = _TrackingStepTensor()
        opt_cpu = types.SimpleNamespace(state={"p0": {"step": step_cpu}})
        _align_optimizer_state_devices(opt_cpu, torch.device("cpu"), zero_stage=0)
        self.assertIsNone(step_cpu.moved_to)

    def test_evaluation_reports_none_for_zero_token_domain_and_preserves_rng(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jsonl_path = root / "doms.jsonl"
            # Domain "present" has 20 rows, domain "empty_val" has 1 row forced into train (val_ppm small enough or seed).
            with jsonl_path.open("w", encoding="utf-8") as stream:
                for i in range(40):
                    stream.write(json.dumps({"text": f"w2 w3 w4 w5 w6 w7 w8 doc {i}", "domain": "present"}) + "\n")
                stream.write(json.dumps({"text": "w9 w10 w11 w12 w13 w14 only one", "domain": "rare_train_only"}) + "\n")
            prepare_jsonl_index(
                [SourceSpec(str(jsonl_path), "s", "present")],
                root / "idx",
                PrepConfig(task="pretrain", split_seed=1337, val_ppm=250_000, test_ppm=0),
            )
            with JsonlIndexedBackend(root / "idx") as backend:
                trainer = IndexedPipelineTrainer(
                    model_config=make_small_model_config(),
                    trainer_config=TrainerConfig(
                        task="pretrain",
                        max_seq_len=6,
                        batch_size=1,
                        epochs=1,
                        schedule_updates=5,
                        warmup_updates=1,
                        learning_rate=1e-3,
                        dtype="float32",
                        device="cpu",
                    ),
                    backend=backend,
                    tokenizer=SmallPretrainTokenizer(),
                    out_dir=root / "run_eval",
                )
                rng_before = torch.get_rng_state().clone()
                report = trainer.evaluate()
                rng_after = torch.get_rng_state()
                torch.testing.assert_close(rng_before, rng_after, atol=0, rtol=0)
                if report["domains"]["rare_train_only"]["supervised_tokens"] == 0:
                    self.assertIsNone(report["domains"]["rare_train_only"]["loss"])

    def test_sft_end_to_end_eligibility_training_eval_and_exact_resume(self):
        """End-to-end SFT indexed pipeline: PREP -> eligibility -> train -> strict resume -> eval."""
        qwen_dir = Path(__file__).resolve().parent.parent / "tokenizers" / "qwen3_tokenizer"
        if not qwen_dir.is_dir():
            self.skipTest("Qwen3 tokenizer assets not present")
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(qwen_dir), local_files_only=True)
        # Lightweight SFT-compatible model with vocab_size aligned to a small fixture tokenizer
        # (avoid allocating a 151k-vocab embedding matrix on CPU during unit tests).
        class FixtureChatTokenizer:
            eos_token = "</s>"
            eos_token_id = 1
            pad_token = "<pad>"
            pad_token_id = 0
            all_special_tokens = ["<pad>", "</s>"]
            special_tokens_map = {"eos_token": "</s>", "pad_token": "<pad>"}
            chat_template = (
                "{% for m in messages %}"
                "{% if m.role == 'assistant' %}{{ m.role }}:{% generation %}{{ m.content }}</s>{% endgeneration %}"
                "{% else %}{{ m.role }}:{{ m.content }}</s>{% endif %}"
                "{% endfor %}"
            )

            def __init__(self, vocab_size: int = 48):
                self.vocab_size = vocab_size
                self._vocab = {"<pad>": 0, "</s>": 1, **{f"tok{i}": i for i in range(2, vocab_size)}}

            def __len__(self) -> int:
                return self.vocab_size

            def get_vocab(self) -> dict[str, int]:
                return dict(self._vocab)

            def convert_tokens_to_ids(self, token: str):
                return self._vocab.get(token)

            def apply_chat_template(
                self,
                messages,
                tools=None,
                tokenize=True,
                add_generation_prompt=False,
                chat_template=None,
                return_dict=True,
                return_assistant_tokens_mask=True,
            ):
                ids = []
                masks = []
                for m in messages:
                    role_id = {"system": 2, "user": 3, "assistant": 4, "tool": 5}[m["role"]]
                    ids.append(role_id)
                    masks.append(0)
                    sup = 1 if m["role"] == "assistant" else 0
                    for word in m["content"].split():
                        ids.append(6 + (sum(word.encode("utf-8")) % (self.vocab_size - 6)))
                        masks.append(sup)
                    ids.append(self.eos_token_id)
                    masks.append(sup)
                return {"input_ids": ids, "assistant_masks": masks}

        _ = tokenizer  # confirm real Qwen assets loadable
        fix_tok = FixtureChatTokenizer(vocab_size=48)
        model_cfg = MindLMConfig(
            dim=16,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            linear_attn_heads=2,
            vocab_size=48,
            max_seq_len=32,
            hidden_dim=32,
            multiple_of=8,
            layer_types=["attention", "linear_attention"],
            dropout=0.0,
            linear_attn_backend="fla",
            attention_backend="flash_attn_4",
            gradient_checkpointing="off",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sft_jsonl = root / "sft.jsonl"
            with sft_jsonl.open("w", encoding="utf-8") as stream:
                for i in range(18):
                    dom = "chat" if i % 2 == 0 else "code"
                    stream.write(
                        json.dumps({
                            "messages": [
                                {"role": "user", "content": f"question number {i} in {dom}"},
                                {"role": "assistant", "content": f"answer number {i} resolved"},
                            ],
                            "domain": dom,
                        })
                        + "\n"
                    )
                # Overlong row filtered out by eligibility table.
                stream.write(
                    json.dumps({
                        "messages": [
                            {"role": "user", "content": " ".join(f"u{j}" for j in range(40))},
                            {"role": "assistant", "content": "ok"},
                        ],
                        "domain": "chat",
                    })
                    + "\n"
                )
            prepare_jsonl_index(
                [SourceSpec(str(sft_jsonl), "sft_src", "chat")],
                root / "sft_idx",
                PrepConfig(task="sft", split_seed=55, val_ppm=200_000, test_ppm=0),
            )
            elig = build_eligibility_table(root / "sft_idx", fix_tok, max_seq_len=32)
            self.assertEqual(elig["reason_counts"]["overlong"], 1)

            common = dict(
                task="sft",
                max_seq_len=32,
                batch_size=2,
                accumulation_steps=2,
                epochs=2,
                schedule_updates=20,
                warmup_updates=1,
                learning_rate=1e-3,
                dtype="float32",
                seed=777,
                num_workers=2,
                eval_interval=2,
                device="cpu",
            )
            with JsonlIndexedBackend(root / "sft_idx", eligibility_dir=root / "sft_idx" / "eligibility") as backend:
                t_cont = IndexedPipelineTrainer(
                    model_cfg,
                    TrainerConfig(**common, max_updates=4, save_interval=0),
                    backend,
                    fix_tok,
                    root / "sft_cont",
                )
                t_cont.train()
                w_cont = {k: v.detach().clone() for k, v in t_cont.model.state_dict().items()}

                t_p1 = IndexedPipelineTrainer(
                    model_cfg,
                    TrainerConfig(**common, max_updates=2, save_interval=2),
                    backend,
                    fix_tok,
                    root / "sft_res",
                )
                t_p1.train()
                ckpt = resolve_latest_checkpoint(root / "sft_res" / "checkpoints")
                assert ckpt is not None

                t_p2 = IndexedPipelineTrainer(
                    model_cfg,
                    TrainerConfig(**common, max_updates=4, save_interval=0),
                    backend,
                    fix_tok,
                    root / "sft_res",
                    resume_from=ckpt,
                )
                t_p2.train()
                for k in w_cont:
                    torch.testing.assert_close(t_p2.model.state_dict()[k], w_cont[k], atol=1e-5, rtol=1e-4)
                self.assertEqual(
                    [r["rank_batch_hash"] for r in t_cont.history[2:]],
                    [r["rank_batch_hash"] for r in t_p2.history],
                )
                eval_rep = t_p2.evaluate()
                self.assertIsNotNone(eval_rep["val_loss"])
                self.assertGreater(eval_rep["val_supervised_tokens"], 0)

    def test_wandb_offline_wiring_and_checkpoint_run_id(self):
        """Verify offline W&B init/log/finish wiring, stdout progress, and checkpoint run_id persistence."""
        init_calls: list[dict] = []
        log_calls: list[tuple[dict, int]] = []
        finish_count = 0

        class StubWandbRun:
            id = "stub-run-42"

            def log(self, payload, step=None):
                log_calls.append((dict(payload), int(step)))

            def finish(self):
                nonlocal finish_count
                finish_count += 1

        stub_wandb = types.ModuleType("wandb")

        def _stub_init(**kwargs):
            init_calls.append(kwargs)
            return StubWandbRun()

        stub_wandb.init = _stub_init  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            idx_dir = _write_pretrain_corpus(root, n_docs=16)
            out_dir = root / "run_wandb"
            tokenizer = SmallPretrainTokenizer()
            model_cfg = make_small_model_config()

            stdout_buf = io.StringIO()
            with mock.patch.dict(sys.modules, {"wandb": stub_wandb}), redirect_stdout(stdout_buf):
                with JsonlIndexedBackend(idx_dir) as backend:
                    trainer = IndexedPipelineTrainer(
                        model_config=model_cfg,
                        trainer_config=TrainerConfig(
                            task="pretrain",
                            max_seq_len=6,
                            batch_size=1,
                            accumulation_steps=1,
                            epochs=1,
                            max_updates=2,
                            schedule_updates=10,
                            warmup_updates=1,
                            learning_rate=1e-3,
                            dtype="float32",
                            eval_interval=2,
                            save_interval=2,
                            log_interval=2,
                            device="cpu",
                            use_wandb_offline=True,
                            wandb_project="MindLM-Test",
                            wandb_run_name="smoke-run",
                        ),
                        backend=backend,
                        tokenizer=tokenizer,
                        out_dir=out_dir,
                    )
                    summary = trainer.train()

            self.assertEqual(summary["global_update"], 2)
            self.assertEqual(len(init_calls), 1)
            self.assertEqual(init_calls[0]["project"], "MindLM-Test")
            self.assertEqual(init_calls[0]["name"], "smoke-run")
            self.assertIsNone(init_calls[0]["id"])
            self.assertIsNone(init_calls[0]["resume"])
            self.assertEqual(init_calls[0]["mode"], "offline")
            self.assertEqual(init_calls[0]["dir"], str(out_dir))
            self.assertEqual(init_calls[0]["config"]["wandb_project"], "MindLM-Test")

            self.assertEqual([step for _p, step in log_calls], [1, 2])
            for payload, _step in log_calls:
                for key in (
                    "loss",
                    "rolling_loss",
                    "lr",
                    "grad_norm_pre_clip",
                    "grad_norm_post_clip",
                    "clip_coef",
                    "supervised_tokens",
                    "supervised_tokens_per_second",
                    "step_seconds",
                    "epoch",
                ):
                    self.assertIn(key, payload)
            self.assertIn("val_loss", log_calls[1][0])
            self.assertIn("val_supervised_tokens", log_calls[1][0])

            self.assertEqual(finish_count, 1)
            self.assertIsNone(trainer._wandb_run)
            self.assertEqual(trainer.wandb_run_id, "stub-run-42")

            ckpt_dir = resolve_latest_checkpoint(out_dir / "checkpoints")
            assert ckpt_dir is not None
            manifest = json.loads((ckpt_dir / "COMMIT_MANIFEST.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["wandb_run_id"], "stub-run-42")
            train_state = torch.load(ckpt_dir / "train_state.pt", map_location="cpu", weights_only=False)
            self.assertEqual(train_state["wandb_run_id"], "stub-run-42")

            out_text = stdout_buf.getvalue()
            self.assertIn("[epoch 0 | update 2]", out_text)
            self.assertIn("val_loss=", out_text)

    def test_cli_train_parse_args_and_cpu_smoke(self):
        """Verify pipeline.cli train subcommand arg parsing and minimal CPU end-to-end smoke."""
        from pipeline import cli

        parsed = cli.parse_args(
            [
                "train",
                "--index_dir",
                "/tmp/idx",
                "--out_dir",
                "/tmp/out",
                "--model_config",
                "mindlm_0.3b",
                "--tokenizer_path",
                "/tmp/tok",
            ]
        )
        self.assertEqual(parsed.command, "train")
        self.assertEqual(parsed.task, "pretrain")
        self.assertIsNone(parsed.eligibility_dir)
        self.assertIsNone(parsed.max_seq_len)
        self.assertEqual(parsed.batch_size, 2)
        self.assertIsNone(parsed.eval_batch_size)
        self.assertEqual(parsed.dtype, "bfloat16")
        self.assertEqual(parsed.zero_stage, 0)
        self.assertEqual(parsed.log_interval, 1)
        self.assertFalse(parsed.use_wandb_offline)
        self.assertEqual(parsed.wandb_project, "MindLM-Pipeline")
        self.assertIsNone(parsed.device)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            idx_dir = _write_pretrain_corpus(root, n_docs=16)
            out_dir = root / "cli_run"
            stdout_buf = io.StringIO()

            with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=SmallPretrainTokenizer()), \
                    mock.patch("training_utils.build_model_config", return_value=make_small_model_config()), \
                    redirect_stdout(stdout_buf):
                rc = cli.main(
                    [
                        "train",
                        "--index_dir",
                        str(idx_dir),
                        "--out_dir",
                        str(out_dir),
                        "--model_config",
                        "mindlm_0.3b",
                        "--tokenizer_path",
                        str(root / "fake_tok"),
                        "--max_seq_len",
                        "6",
                        "--batch_size",
                        "1",
                        "--max_updates",
                        "2",
                        "--schedule_updates",
                        "10",
                        "--warmup_updates",
                        "1",
                        "--learning_rate",
                        "1e-3",
                        "--dtype",
                        "float32",
                        "--eval_interval",
                        "2",
                        "--save_interval",
                        "2",
                        "--log_interval",
                        "1",
                        "--device",
                        "cpu",
                    ]
                )

            self.assertEqual(rc, 0)
            out_text = stdout_buf.getvalue()
            json_start = out_text.rfind("{")
            self.assertGreaterEqual(json_start, 0, out_text)
            summary = json.loads(out_text[json_start:])
            self.assertEqual(summary["global_update"], 2)
            self.assertTrue(summary["stopped_by_max_updates"])
            self.assertEqual(summary["history_len"], 2)
            self.assertTrue((out_dir / "metrics.jsonl").is_file())
            self.assertIsNotNone(resolve_latest_checkpoint(out_dir / "checkpoints"))

    def test_cli_train_sft_eligibility_dir_parse_and_smoke(self):
        """Verify --eligibility_dir parsing and SFT CLI smoke with a frozen eligibility table."""
        from pipeline import cli

        parsed = cli.parse_args(
            [
                "train",
                "--index_dir",
                "/tmp/idx",
                "--out_dir",
                "/tmp/out",
                "--model_config",
                "mindlm_0.3b",
                "--tokenizer_path",
                "/tmp/tok",
                "--task",
                "sft",
                "--eligibility_dir",
                "/tmp/elig",
            ]
        )
        self.assertEqual(parsed.command, "train")
        self.assertEqual(parsed.task, "sft")
        self.assertEqual(parsed.eligibility_dir, "/tmp/elig")
        self.assertEqual(parsed.lr_schedule, "cosine")
        self.assertFalse(parsed.allow_lr_schedule_override)
        self.assertFalse(parsed.allow_accumulation_override)

        parsed_wsd = cli.parse_args(
            [
                "train",
                "--index_dir",
                "/tmp/idx",
                "--out_dir",
                "/tmp/out",
                "--model_config",
                "mindlm_7b_a1b_qwentk",
                "--tokenizer_path",
                "/tmp/tok",
                "--lr_schedule",
                "wsd",
                "--wsd_decay_updates",
                "9537",
                "--wsd_decay_shape",
                "linear",
                "--allow_lr_schedule_override",
                "--allow_accumulation_override",
            ]
        )
        self.assertEqual(parsed_wsd.lr_schedule, "wsd")
        self.assertEqual(parsed_wsd.wsd_decay_updates, 9537)
        self.assertEqual(parsed_wsd.wsd_decay_shape, "linear")
        self.assertTrue(parsed_wsd.allow_lr_schedule_override)
        self.assertTrue(parsed_wsd.allow_accumulation_override)

        class MinimalChatTokenizer:
            eos_token = "</s>"
            eos_token_id = 1
            pad_token = "<pad>"
            pad_token_id = 0
            all_special_tokens = ["<pad>", "</s>"]
            special_tokens_map = {"eos_token": "</s>", "pad_token": "<pad>"}
            chat_template = (
                "{% for m in messages %}"
                "{% if m.role == 'assistant' %}{{ m.role }}:{% generation %}{{ m.content }}</s>{% endgeneration %}"
                "{% else %}{{ m.role }}:{{ m.content }}</s>{% endif %}"
                "{% endfor %}"
            )

            def __init__(self, vocab_size: int = 48):
                self.vocab_size = vocab_size
                self._vocab = {"<pad>": 0, "</s>": 1, **{f"tok{i}": i for i in range(2, vocab_size)}}

            def __len__(self) -> int:
                return self.vocab_size

            def get_vocab(self) -> dict[str, int]:
                return dict(self._vocab)

            def convert_tokens_to_ids(self, token: str):
                return self._vocab.get(token)

            def apply_chat_template(
                self,
                messages,
                tools=None,
                tokenize=True,
                add_generation_prompt=False,
                chat_template=None,
                return_dict=True,
                return_assistant_tokens_mask=True,
            ):
                ids = []
                masks = []
                for m in messages:
                    role_id = {"system": 2, "user": 3, "assistant": 4, "tool": 5}[m["role"]]
                    ids.append(role_id)
                    masks.append(0)
                    sup = 1 if m["role"] == "assistant" else 0
                    for word in m["content"].split():
                        ids.append(6 + (sum(word.encode("utf-8")) % (self.vocab_size - 6)))
                        masks.append(sup)
                    ids.append(self.eos_token_id)
                    masks.append(sup)
                return {"input_ids": ids, "assistant_masks": masks}

        fix_tok = MinimalChatTokenizer(vocab_size=48)
        model_cfg = MindLMConfig(
            dim=16,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            linear_attn_heads=2,
            vocab_size=48,
            max_seq_len=32,
            hidden_dim=32,
            multiple_of=8,
            layer_types=["attention", "linear_attention"],
            dropout=0.0,
            linear_attn_backend="fla",
            attention_backend="flash_attn_4",
            gradient_checkpointing="off",
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sft_jsonl = root / "sft.jsonl"
            with sft_jsonl.open("w", encoding="utf-8") as stream:
                for i in range(14):
                    dom = "chat" if i % 2 == 0 else "code"
                    stream.write(
                        json.dumps(
                            {
                                "messages": [
                                    {"role": "user", "content": f"question {i} in {dom}"},
                                    {"role": "assistant", "content": f"answer {i} ok"},
                                ],
                                "domain": dom,
                            }
                        )
                        + "\n"
                    )
                # Overlong sample must be filtered out by the frozen eligibility table.
                stream.write(
                    json.dumps(
                        {
                            "messages": [
                                {"role": "user", "content": " ".join(f"u{j}" for j in range(40))},
                                {"role": "assistant", "content": "ok"},
                            ],
                            "domain": "chat",
                        }
                    )
                    + "\n"
                )

            idx_dir = root / "sft_idx"
            elig_dir = root / "frozen_elig"
            out_dir = root / "cli_sft_run"
            prepare_jsonl_index(
                [SourceSpec(str(sft_jsonl), "sft_src", "chat")],
                idx_dir,
                PrepConfig(task="sft", split_seed=55, val_ppm=200_000, test_ppm=0),
            )
            elig = build_eligibility_table(idx_dir, fix_tok, max_seq_len=32, out_dir=elig_dir)
            self.assertEqual(elig["reason_counts"]["overlong"], 1)

            stdout_buf = io.StringIO()
            with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=fix_tok), \
                    mock.patch("training_utils.build_model_config", return_value=model_cfg), \
                    redirect_stdout(stdout_buf):
                rc = cli.main(
                    [
                        "train",
                        "--index_dir",
                        str(idx_dir),
                        "--out_dir",
                        str(out_dir),
                        "--model_config",
                        "mindlm_0.3b",
                        "--tokenizer_path",
                        str(root / "fake_tok"),
                        "--task",
                        "sft",
                        "--eligibility_dir",
                        str(elig_dir),
                        "--max_seq_len",
                        "32",
                        "--batch_size",
                        "2",
                        "--max_updates",
                        "2",
                        "--schedule_updates",
                        "10",
                        "--warmup_updates",
                        "1",
                        "--learning_rate",
                        "1e-3",
                        "--dtype",
                        "float32",
                        "--log_interval",
                        "1",
                        "--device",
                        "cpu",
                    ]
                )

            self.assertEqual(rc, 0)
            out_text = stdout_buf.getvalue()
            json_start = out_text.rfind("{")
            self.assertGreaterEqual(json_start, 0, out_text)
            summary = json.loads(out_text[json_start:])
            self.assertEqual(summary["global_update"], 2)
            self.assertTrue(summary["stopped_by_max_updates"])
            self.assertEqual(summary["history_len"], 2)
            contract = json.loads((out_dir / "training_contract.json").read_text(encoding="utf-8"))["contract"]
            self.assertIn("eligibility_manifest_sha256", contract["data"])

    def test_ddp_zero1_moe_cosine_to_wsd_and_accumulation_override_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "docs.jsonl"
            with src.open("w", encoding="utf-8") as stream:
                for i in range(48):
                    stream.write(json.dumps({"text": f"doc {i} " + ("alpha beta gamma " * 4)}) + "\n")
            prepare_jsonl_index(
                [SourceSpec(str(src), "s0", "web")],
                root / "idx",
                PrepConfig(task="pretrain", split_seed=77, val_ppm=100_000, test_ppm=0),
            )
            _spawn_distributed(_ddp_zero1_wsd_override_worker, 2, (2, tmp))


if __name__ == "__main__":
    unittest.main()
