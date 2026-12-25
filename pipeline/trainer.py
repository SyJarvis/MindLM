"""Token-normalized distributed trainer, fixed evaluation, and atomic checkpoint commit/resume."""

from __future__ import annotations

from collections import Counter, deque
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
import time
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel

from data_process.pretrain_stream import resolve_boundary_token
from mindlm.modeling_mindlm import MindLM, MindLMConfig
from pipeline.backends import (
    EncodedSFTSample,
    JsonlIndexedBackend,
    OrderedPrefetchIterator,
    OverlapStreamPacker,
    PackedPretrainRecord,
    SFTSampleRenderer,
    collate_pretrain_batch,
    collate_sft_batch,
    make_zero_supervision_dummy_batch,
)
from pipeline.contracts import (
    CHECKPOINT_FORMAT_VERSION,
    ContractMismatchError,
    DocumentBackend,
    PIPELINE_VERSION,
    fingerprint_tokenizer,
    fsync_directory,
    sha256_file,
    sha256_json,
    validate_contract,
    write_json_atomic,
)
from pipeline.sampling import (
    EpochPlan,
    RankShard,
    build_epoch_source_schedule,
    shard_epoch_sequence,
)
from training_utils import cosine_learning_rate, masked_lm_head_loss, wsd_learning_rate

_LR_SCHEDULE_OVERRIDE_KEYS = (
    "lr_schedule",
    "wsd_decay_updates",
    "wsd_decay_shape",
    "schedule_updates",
    "warmup_updates",
    "learning_rate",
    "min_lr_ratio",
)
_ACCUMULATION_OVERRIDE_KEYS = ("accumulation_steps",)


def _strip_contract_training_keys(
    contract: Mapping[str, Any],
    keys_to_ignore: Sequence[str],
) -> dict[str, Any]:
    """Return a shallow contract copy with specified ``training`` keys omitted."""
    if not keys_to_ignore:
        return dict(contract)
    out = dict(contract)
    training = out.get("training")
    if isinstance(training, Mapping):
        ignore = set(keys_to_ignore)
        out["training"] = {k: v for k, v in training.items() if k not in ignore}
    return out


@dataclass
class TrainerConfig:
    """Frozen training, optimization, scheduling, and checkpoint contract."""

    task: str = "pretrain"  # "pretrain" or "sft"
    max_seq_len: int = 2048
    batch_size: int = 2
    accumulation_steps: int = 1
    epochs: int = 1
    max_updates: Optional[int] = None  # hard stop when set
    schedule_updates: int = 100  # frozen LR schedule horizon
    warmup_updates: int = 10
    learning_rate: float = 5e-4
    min_lr_ratio: float = 0.1
    lr_schedule: str = "cosine"  # "cosine" or "wsd"
    wsd_decay_updates: int = 0  # 0 = indefinite Stable phase
    wsd_decay_shape: str = "inv_sqrt"  # "inv_sqrt", "linear", or "cosine"
    weight_decay: float = 0.1
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    grad_clip: float = 1.0
    loss_chunk_tokens: int = 256
    dtype: str = "bfloat16"  # "float32", "bfloat16", "float16"
    zero_stage: int = 0  # 0 or 1
    seed: int = 1337
    tail_policy: str = "drop"  # "drop" or "pad"
    mixing_mode: str = "natural"  # "natural", "quota_without_replacement", "weighted_with_replacement"
    source_weights: Optional[dict[int, float]] = None
    weight_unit: str = "rows"  # "rows" or "tokens" (requires backend.token_length)
    total_draws_per_epoch: Optional[int] = None
    exhaustion_policy: str = "stop"
    num_workers: int = 0
    max_inflight: int = 16
    eval_interval: int = 0
    save_interval: int = 0
    eval_batch_size: int = 2
    rolling_loss_window: int = 20
    nonfinite_policy: str = "skip"  # "skip" or "raise"
    boundary_token: Optional[str] = None
    aux_loss_mode: str = "token_weighted"  # "token_weighted" or "none"
    device: str = "cpu"
    torch_compile: bool = False
    log_interval: int = 1
    use_wandb_offline: bool = False
    wandb_project: str = "MindLM-Pipeline"
    wandb_run_name: Optional[str] = None
    wandb_run_id: Optional[str] = None

    def validate(self) -> None:
        if self.task not in ("pretrain", "sft"):
            raise ValueError(f"unsupported task: {self.task!r}")
        if self.max_seq_len < 1 or self.batch_size < 1 or self.accumulation_steps < 1:
            raise ValueError("max_seq_len, batch_size, and accumulation_steps must be positive")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.max_updates is not None and self.max_updates < 1:
            raise ValueError("max_updates must be positive or None")
        if self.schedule_updates < 1 or self.warmup_updates < 0:
            raise ValueError("schedule_updates must be positive and warmup_updates non-negative")
        if self.learning_rate <= 0 or not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError("invalid learning_rate or min_lr_ratio")
        if self.lr_schedule not in ("cosine", "wsd"):
            raise ValueError(f"unsupported lr_schedule: {self.lr_schedule!r}")
        if self.wsd_decay_updates < 0:
            raise ValueError("wsd_decay_updates must be non-negative")
        if self.wsd_decay_shape not in ("inv_sqrt", "linear", "cosine"):
            raise ValueError(f"unsupported wsd_decay_shape: {self.wsd_decay_shape!r}")
        if not (0.0 <= self.adam_beta1 < 1.0) or not (0.0 <= self.adam_beta2 < 1.0):
            raise ValueError("adam_beta1 and adam_beta2 must be in [0, 1)")
        if self.zero_stage not in (0, 1):
            raise ValueError("zero_stage must be 0 or 1")
        if self.dtype not in ("float32", "bfloat16", "float16"):
            raise ValueError(f"unsupported dtype: {self.dtype!r}")
        if self.nonfinite_policy not in ("skip", "raise"):
            raise ValueError("nonfinite_policy must be 'skip' or 'raise'")
        if self.aux_loss_mode not in ("token_weighted", "none"):
            raise ValueError("aux_loss_mode must be 'token_weighted' or 'none'")
        if self.log_interval < 0:
            raise ValueError("log_interval must be non-negative")


def capture_rng_state(device: torch.device, local_cuda_only: bool = False) -> dict[str, Any]:
    np_state = np.random.get_state()
    state: dict[str, Any] = {
        "torch": torch.get_rng_state(),
        "cuda": (
            [torch.cuda.get_rng_state(device)]
            if local_cuda_only
            else torch.cuda.get_rng_state_all()
        )
        if device.type == "cuda"
        else [],
        "python": random.getstate(),
        "numpy": (np_state[0], np_state[1].tolist(), *np_state[2:]),
        "local_cuda_only": bool(local_cuda_only),
    }
    return state


def restore_rng_state(state: Mapping[str, Any], device: torch.device) -> None:
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        if state.get("local_cuda_only"):
            torch.cuda.set_rng_state(state["cuda"][0], device)
        else:
            if len(state["cuda"]) != torch.cuda.device_count():
                raise ValueError("CUDA device count mismatch on RNG restore")
            torch.cuda.set_rng_state_all(state["cuda"])
    random.setstate(state["python"])
    np_state = state["numpy"]
    np.random.set_state((np_state[0], np.asarray(np_state[1], dtype=np.uint32), *np_state[2:]))


def seed_everything(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def build_pipeline_optimizer(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
    use_fused: bool,
    zero_stage: int = 0,
    betas: tuple[float, float] = (0.9, 0.95),
) -> optim.Optimizer:
    if zero_stage not in (0, 1):
        raise ValueError("zero_stage must be 0 or 1")
    if zero_stage == 1 and (not dist.is_initialized() or dist.get_world_size() <= 1):
        raise ValueError("zero_stage=1 requires initialized distributed training with world_size > 1")
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.dtype != torch.float32:
            raise ValueError("pipeline optimizer requires FP32 master parameters")
        exempt = (
            parameter.ndim < 2
            or name.endswith(("bias", "A_log", "dt_bias"))
            or getattr(parameter, "_no_weight_decay", False)
        )
        (no_decay if exempt else decay).append(parameter)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    if zero_stage == 1:
        from torch.distributed.optim import ZeroRedundancyOptimizer

        return ZeroRedundancyOptimizer(
            groups,
            optimizer_class=optim.AdamW,
            lr=learning_rate,
            betas=betas,
            fused=use_fused,
            overlap_with_ddp=False,
        )
    return optim.AdamW(groups, lr=learning_rate, betas=betas, fused=use_fused)


def _align_optimizer_state_devices(
    optimizer: optim.Optimizer,
    device: torch.device,
    zero_stage: int,
) -> None:
    """Move loaded AdamW scalar step tensors onto CUDA for fused=True resume compatibility."""
    if device.type != "cuda":
        return
    inner_state = optimizer.optim.state if zero_stage == 1 else optimizer.state
    for entry in inner_state.values():
        if isinstance(entry, dict):
            step = entry.get("step")
            if isinstance(step, torch.Tensor) and step.device != device:
                entry["step"] = step.to(device=device)


def compute_summed_loss(
    model: MindLM,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    chunk_tokens: int,
    aux_loss_mode: str = "token_weighted",
    all_supervised: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(total_loss_sum, ce_sum_detached, supervised_tokens_detached)``.

    Zero-supervision batches still execute forward and produce a graph-connected
    zero scalar so DDP/MoE collectives stay synchronized while contributing zero
    gradient.
    """
    output = model(input_ids=input_ids, return_logits=False)
    ce_sum = masked_lm_head_loss(
        model.output,
        output.last_hidden_state,
        targets,
        loss_mask,
        chunk_tokens=chunk_tokens,
        reduction="sum",
        all_supervised=all_supervised,
    )
    if all_supervised:
        sup_tokens = torch.tensor(float(input_ids.numel()), dtype=torch.float32, device=input_ids.device)
    else:
        sup_tokens = loss_mask.to(dtype=torch.float32).sum()
    total_loss = ce_sum
    if aux_loss_mode == "token_weighted" and output.aux_loss is not None:
        total_loss = total_loss + sup_tokens * output.aux_loss
    return total_loss, ce_sum.detach(), sup_tokens.detach()


class PipelineLossModule(nn.Module):
    """DDP-wrappable forward loss module returning summed CE + MoE aux loss."""

    def __init__(
        self,
        model: MindLM,
        chunk_tokens: int,
        aux_loss_mode: str = "token_weighted",
        compiled_model: Optional[Any] = None,
        compiled_shape: Optional[tuple[int, int]] = None,
    ):
        super().__init__()
        self.model = model
        self.chunk_tokens = chunk_tokens
        self.aux_loss_mode = aux_loss_mode
        # Store optional compiled wrapper outside nn.Module._modules so DDP/parameters()
        # never see duplicate parameter registrations.
        object.__setattr__(self, "_compiled_model", compiled_model)
        self._compiled_shape = compiled_shape

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        loss_mask: torch.Tensor,
        all_supervised: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        active_model = self.model
        if (
            self._compiled_model is not None
            and self.training
            and (self._compiled_shape is None or tuple(input_ids.shape) == self._compiled_shape)
        ):
            active_model = self._compiled_model
        return compute_summed_loss(
            active_model,
            input_ids,
            targets,
            loss_mask,
            chunk_tokens=self.chunk_tokens,
            aux_loss_mode=self.aux_loss_mode,
            all_supervised=all_supervised,
        )


class PretrainRankStream:
    """Resumable rank-local pretrain microbatch stream backed by OverlapStreamPacker."""

    def __init__(
        self,
        backend: DocumentBackend,
        rank_shard: RankShard,
        tokenizer: Any,
        seq_len: int,
        batch_size: int,
        boundary_token_id: int,
        pad_token_id: int,
        num_workers: int = 0,
        max_inflight: int = 16,
    ):
        self.backend = backend
        self.rank_shard = rank_shard
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.pad_token_id = pad_token_id
        self.num_workers = num_workers
        self.max_inflight = max_inflight
        self.packer = OverlapStreamPacker(
            seq_len=seq_len,
            vocab_size=len(tokenizer),
            boundary_token_id=boundary_token_id,
            pad_token_id=pad_token_id,
        )
        self.next_logical_pos = 0
        self.pending_records: deque[PackedPretrainRecord] = deque()
        self.flushed_tail = False
        self._iter: Optional[Any] = None

    def _transform_doc(self, index_pos: int) -> tuple[list[int], int, int]:
        if self.backend.provides_tokens:
            return self.backend.read_tokens(index_pos)
        doc = self.backend.read_document(index_pos)
        ids = self.tokenizer(doc["text"], add_special_tokens=False)["input_ids"]
        return list(ids), int(doc["sample_id"]), int(doc["domain_id"])

    def _ensure_iter(self) -> None:
        if self._iter is None:
            prefetch = OrderedPrefetchIterator(
                self.rank_shard.rank_ids,
                self._transform_doc,
                start_pos=self.next_logical_pos,
                num_workers=self.num_workers,
                max_inflight=self.max_inflight,
            )
            self._iter = iter(prefetch)

    def _fill_pending(self, target_records: int) -> None:
        while len(self.pending_records) < target_records and not self.flushed_tail:
            self._ensure_iter()
            try:
                logical_pos, _idx, (ids, sample_id, domain_id) = next(self._iter)
            except StopIteration:
                self._close_iter()
                tail = self.packer.flush_tail()
                if tail is not None:
                    self.pending_records.append(tail)
                self.flushed_tail = True
                break
            self.next_logical_pos = logical_pos + 1
            self.packer.append_document(ids, sample_id=sample_id, domain_id=domain_id)
            for rec in self.packer.take_records():
                self.pending_records.append(rec)

    def has_next(self) -> bool:
        self._fill_pending(1)
        return len(self.pending_records) > 0

    def next_microbatch(self) -> Optional[dict[str, Any]]:
        self._fill_pending(self.batch_size)
        if not self.pending_records:
            return None
        chosen: list[PackedPretrainRecord] = []
        while self.pending_records and len(chosen) < self.batch_size:
            chosen.append(self.pending_records.popleft())
        return collate_pretrain_batch(chosen)

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": "pretrain",
            "next_logical_pos": int(self.next_logical_pos),
            "flushed_tail": bool(self.flushed_tail),
            "packer": self.packer.state_dict(),
            "pending_records": [
                {
                    "input_ids": r.input_ids,
                    "targets": r.targets,
                    "loss_mask": r.loss_mask,
                    "valid_targets": r.valid_targets,
                    "is_tail_padded": r.is_tail_padded,
                    "provenance": [list(p) for p in r.provenance],
                }
                for r in self.pending_records
            ],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._close_iter()
        self.next_logical_pos = int(state["next_logical_pos"])
        self.flushed_tail = bool(state["flushed_tail"])
        self.packer.load_state_dict(state["packer"])
        self.pending_records = deque(
            PackedPretrainRecord(
                input_ids=list(r["input_ids"]),
                targets=list(r["targets"]),
                loss_mask=list(r["loss_mask"]),
                valid_targets=int(r["valid_targets"]),
                is_tail_padded=bool(r["is_tail_padded"]),
                provenance=[(int(a), int(b), int(c)) for a, b, c in r["provenance"]],
            )
            for r in state["pending_records"]
        )

    def _close_iter(self) -> None:
        if self._iter is not None:
            close_fn = getattr(self._iter, "close", None)
            if close_fn is not None:
                close_fn()
            self._iter = None

    def close(self) -> None:
        self._close_iter()


class SFTRankStream:
    """Resumable rank-local SFT microbatch stream over full conversations."""

    def __init__(
        self,
        backend: JsonlIndexedBackend,
        rank_shard: RankShard,
        renderer: SFTSampleRenderer,
        batch_size: int,
        num_workers: int = 0,
        max_inflight: int = 16,
    ):
        self.backend = backend
        self.rank_shard = rank_shard
        self.renderer = renderer
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.max_inflight = max_inflight
        self.next_logical_pos = 0
        self._iter: Optional[Any] = None

    def _transform_doc(self, index_pos: int) -> EncodedSFTSample:
        doc = self.backend.read_document(index_pos)
        return self.renderer.render_document(doc)

    def _ensure_iter(self) -> None:
        if self._iter is None:
            prefetch = OrderedPrefetchIterator(
                self.rank_shard.rank_ids,
                self._transform_doc,
                start_pos=self.next_logical_pos,
                num_workers=self.num_workers,
                max_inflight=self.max_inflight,
            )
            self._iter = iter(prefetch)

    def has_next(self) -> bool:
        return self.next_logical_pos < len(self.rank_shard.rank_ids)

    def next_microbatch(self) -> Optional[dict[str, Any]]:
        if not self.has_next():
            return None
        self._ensure_iter()
        samples: list[EncodedSFTSample] = []
        while len(samples) < self.batch_size:
            try:
                logical_pos, _idx, sample = next(self._iter)
            except StopIteration:
                self._close_iter()
                break
            self.next_logical_pos = logical_pos + 1
            samples.append(sample)
        if not samples:
            return None
        return collate_sft_batch(samples, pad_token_id=self.renderer.pad_token_id)

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": "sft",
            "next_logical_pos": int(self.next_logical_pos),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._close_iter()
        self.next_logical_pos = int(state["next_logical_pos"])

    def _close_iter(self) -> None:
        if self._iter is not None:
            close_fn = getattr(self._iter, "close", None)
            if close_fn is not None:
                close_fn()
            self._iter = None

    def close(self) -> None:
        self._close_iter()


def _write_torch_file_fsync(path: Path, payload: Any) -> str:
    with path.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256_file(path)


def verify_committed_checkpoint_dir(ckpt_dir: os.PathLike[str] | str) -> dict[str, Any]:
    """Verify commit manifest and SHA-256 of every file inside a committed checkpoint dir."""
    base = Path(ckpt_dir)
    manifest_path = base / "COMMIT_MANIFEST.json"
    checksums_path = base / "checksums.json"
    if not manifest_path.is_file() or not checksums_path.is_file():
        raise ValueError(f"incomplete checkpoint directory (missing commit manifest/checksums): {base}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("committed"):
        raise ValueError(f"checkpoint directory not marked committed: {base}")
    if sha256_file(checksums_path) != manifest.get("checksums_sha256"):
        raise ValueError(f"checksums.json hash mismatch in {base}")
    checksums = json.loads(checksums_path.read_text(encoding="utf-8"))
    for rel_name, expected_sha in checksums.items():
        target = base / rel_name
        if not target.is_file():
            raise ValueError(f"missing checkpoint file {rel_name} in {base}")
        actual_sha = sha256_file(target)
        if actual_sha != expected_sha:
            raise ValueError(
                f"corrupted checkpoint file {rel_name} in {base}: expected {expected_sha}, got {actual_sha}"
            )
    return manifest


def resolve_latest_checkpoint(checkpoints_root: os.PathLike[str] | str) -> Optional[Path]:
    """Return the verified latest checkpoint directory referenced by LATEST.json, if present."""
    root = Path(checkpoints_root)
    pointer = root / "LATEST.json"
    if not pointer.is_file():
        return None
    data = json.loads(pointer.read_text(encoding="utf-8"))
    target = root / data["commit_dir"]
    verify_committed_checkpoint_dir(target)
    return target


def commit_distributed_checkpoint(
    checkpoints_root: os.PathLike[str] | str,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scaler: torch.amp.GradScaler,
    model_config: MindLMConfig,
    training_contract: Mapping[str, Any],
    rank_state: Mapping[str, Any],
    global_update: int,
    epoch: int,
    epoch_complete: bool,
    training_stage: str,
    zero_stage: int,
    wandb_run_id: Optional[str] = None,
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Atomically commit a verified distributed checkpoint directory with fault broadcast."""
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    root = Path(checkpoints_root)
    commit_name = f"update_{global_update:08d}"
    commit_dir = root / commit_name
    failure: list[Optional[str]] = [None]

    tmp_dir: Optional[Path] = None
    rank_states: Optional[list[Any]] = None
    shard_checksums: dict[str, str] = {}
    optimizer_shards: dict[int, str] = {}

    if zero_stage == 1:
        tmp_dir_info: list[Optional[str]] = [None, None]
        if rank == 0:
            try:
                root.mkdir(parents=True, exist_ok=True)
                tmp_dir_info[0] = tempfile.mkdtemp(prefix=f".{commit_name}.", suffix=".tmp", dir=root)
            except Exception as exc:
                tmp_dir_info[1] = f"{type(exc).__name__}: {exc}"
        if world_size > 1:
            dist.broadcast_object_list(tmp_dir_info, src=0)
        if tmp_dir_info[1] is not None:
            raise RuntimeError(f"distributed checkpoint commit failed: {tmp_dir_info[1]}")
        assert tmp_dir_info[0] is not None
        tmp_dir = Path(tmp_dir_info[0])

        shard_name = f"optim_rank{rank:04d}.pt"
        shard_sha: Optional[str] = None
        local_error: Optional[str] = None
        try:
            shard_sha = _write_torch_file_fsync(tmp_dir / shard_name, optimizer.optim.state_dict())
        except Exception as exc:
            local_error = f"{type(exc).__name__}: {exc}"

        local_entry = {
            "rank": rank,
            "rank_state": dict(rank_state),
            "shard_name": shard_name,
            "shard_sha": shard_sha,
            "error": local_error,
        }
        gathered: Optional[list[Any]] = [None] * world_size if rank == 0 else None
        if world_size > 1:
            dist.gather_object(local_entry, gathered, dst=0)
        else:
            assert gathered is not None
            gathered[0] = local_entry

        if rank == 0:
            assert gathered is not None
            errors = [
                f"rank {entry['rank']}: {entry['error']}"
                for entry in gathered
                if entry["error"] is not None
            ]
            if errors:
                failure[0] = "; ".join(errors)
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir, ignore_errors=True)
            else:
                rank_states = [entry["rank_state"] for entry in gathered]
                for entry in gathered:
                    r = int(entry["rank"])
                    name = str(entry["shard_name"])
                    sha = str(entry["shard_sha"])
                    shard_checksums[name] = sha
                    optimizer_shards[r] = name
    else:
        rank_states = [None] * world_size if rank == 0 else None
        if world_size > 1:
            dist.gather_object(dict(rank_state), rank_states, dst=0)
        else:
            assert rank_states is not None
            rank_states[0] = dict(rank_state)

    if rank == 0 and failure[0] is None:
        try:
            if tmp_dir is None:
                root.mkdir(parents=True, exist_ok=True)
                tmp_dir = Path(tempfile.mkdtemp(prefix=f".{commit_name}.", suffix=".tmp", dir=root))
            unwrapped = model.module if hasattr(model, "module") else model
            unwrapped = unwrapped._orig_mod if hasattr(unwrapped, "_orig_mod") else unwrapped
            weights_sha = _write_torch_file_fsync(tmp_dir / "weights.pt", unwrapped.state_dict())
            train_state: dict[str, Any] = {
                "format_version": CHECKPOINT_FORMAT_VERSION,
                "optimizer": None if zero_stage == 1 else optimizer.state_dict(),
                "optimizer_sharded": zero_stage == 1,
                "scaler": scaler.state_dict(),
                "model_config": model_config.to_dict(),
                "contract": dict(training_contract),
                "rank_states": rank_states,
                "global_update": int(global_update),
                "epoch": int(epoch),
                "epoch_complete": bool(epoch_complete),
                "training_stage": training_stage,
                "wandb_run_id": wandb_run_id,
                "extra_metadata": dict(extra_metadata or {}),
            }
            if zero_stage == 1:
                train_state["optimizer_world_size"] = world_size
                train_state["optimizer_shards"] = optimizer_shards
            state_sha = _write_torch_file_fsync(tmp_dir / "train_state.pt", train_state)
            checksums = {
                "weights.pt": weights_sha,
                "train_state.pt": state_sha,
                **shard_checksums,
            }
            checksums_path = write_json_atomic(tmp_dir / "checksums.json", checksums)
            checksums_sha = sha256_file(checksums_path)
            manifest = {
                "format_version": CHECKPOINT_FORMAT_VERSION,
                "committed": True,
                "commit_dir": commit_name,
                "global_update": int(global_update),
                "epoch": int(epoch),
                "epoch_complete": bool(epoch_complete),
                "training_stage": training_stage,
                "contract_sha256": sha256_json(training_contract),
                "checksums_sha256": checksums_sha,
                "wandb_run_id": wandb_run_id,
            }
            write_json_atomic(tmp_dir / "COMMIT_MANIFEST.json", manifest)
            fsync_directory(tmp_dir)

            # Never overwrite an existing committed directory in place.
            if commit_dir.exists():
                # If same update is re-committed (e.g. final boundary), place alongside with unique suffix.
                suffix = 1
                while (root / f"{commit_name}_r{suffix}").exists():
                    suffix += 1
                commit_name = f"{commit_name}_r{suffix}"
                commit_dir = root / commit_name
                manifest["commit_dir"] = commit_name
                write_json_atomic(tmp_dir / "COMMIT_MANIFEST.json", manifest)
                fsync_directory(tmp_dir)

            os.replace(tmp_dir, commit_dir)
            fsync_directory(root)
            # Verify committed directory before advancing LATEST.json.
            verify_committed_checkpoint_dir(commit_dir)
            write_json_atomic(
                root / "LATEST.json",
                {
                    "commit_dir": commit_name,
                    "global_update": int(global_update),
                    "epoch": int(epoch),
                    "contract_sha256": manifest["contract_sha256"],
                },
            )
            fsync_directory(root)
        except Exception as exc:
            failure[0] = f"{type(exc).__name__}: {exc}"
            if tmp_dir is not None and tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)

    if world_size > 1:
        dist.broadcast_object_list(failure, src=0)
    if failure[0] is not None:
        raise RuntimeError(f"distributed checkpoint commit failed: {failure[0]}")

    return commit_dir


def _hash_batch_tensors(
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
) -> str:
    """Fast deterministic SHA-256 digest over batch tensor shapes, dtypes, and raw bytes."""
    digest = hashlib.sha256()
    for tensor in (input_ids, targets, loss_mask):
        arr = tensor.detach().cpu().contiguous().numpy()
        digest.update(f"{arr.shape}:{arr.dtype.str}:".encode("ascii"))
        digest.update(arr.tobytes())
    return digest.hexdigest()


def _all_reduce_scalar(value: float, device: torch.device, op: Any = dist.ReduceOp.SUM) -> float:
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return float(value)
    tensor = torch.tensor([value], dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=op)
    return float(tensor.item())


def _all_reduce_int(value: int, device: torch.device, op: Any = dist.ReduceOp.SUM) -> int:
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return int(value)
    tensor = torch.tensor([value], dtype=torch.int64, device=device)
    dist.all_reduce(tensor, op=op)
    return int(tensor.item())


class IndexedPipelineTrainer:
    """Unified pretrain/SFT trainer implementing the full indexed pipeline contract."""

    def __init__(
        self,
        model_config: MindLMConfig,
        trainer_config: TrainerConfig,
        backend: DocumentBackend,
        tokenizer: Any,
        out_dir: os.PathLike[str] | str,
        tokenizer_path: Optional[os.PathLike[str] | str] = None,
        resume_from: Optional[os.PathLike[str] | str] = None,
        weights_only: bool = False,
        allow_lr_schedule_override: bool = False,
        allow_accumulation_override: bool = False,
    ):
        trainer_config.validate()
        self.model_config = model_config
        self.cfg = trainer_config
        self.backend = backend
        self.tokenizer = tokenizer
        self.out_dir = Path(out_dir)
        self.checkpoints_dir = self.out_dir / "checkpoints"
        self.perm_cache_dir = self.out_dir / "permutations"
        self.metrics_path = self.out_dir / "metrics.jsonl"

        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        if self.cfg.zero_stage == 1 and self.world_size <= 1:
            raise ValueError("zero_stage=1 requires initialized distributed training with world_size > 1")

        self.device = torch.device(self.cfg.device)
        if self.device.type != "cuda" and self.cfg.dtype == "float16":
            raise ValueError("CPU training cannot use float16; use float32 or bfloat16")

        self.amp_dtype = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }[self.cfg.dtype]
        self.use_autocast = self.amp_dtype != torch.float32

        self.boundary_token_str, self.boundary_token_id = resolve_boundary_token(
            tokenizer, self.cfg.boundary_token
        )
        self.pad_token_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else self.boundary_token_id
        )
        self.renderer: Optional[SFTSampleRenderer] = (
            SFTSampleRenderer(tokenizer, self.cfg.max_seq_len)
            if self.cfg.task == "sft"
            else None
        )
        current_tok_fp = fingerprint_tokenizer(tokenizer, tokenizer_path)
        if self.backend.provides_tokens:
            if self.cfg.task != "pretrain":
                raise ValueError("token_indexed backend currently supports pretrain task only")
            stored_fp = getattr(self.backend, "tokenizer_fingerprint", None)
            if stored_fp is not None:
                validate_contract(
                    {
                        "vocab_size": stored_fp["vocab_size"],
                        "vocab_sha256": stored_fp["vocab_sha256"],
                        "special_tokens": stored_fp["special_tokens"],
                    },
                    {
                        "vocab_size": current_tok_fp["vocab_size"],
                        "vocab_sha256": current_tok_fp["vocab_sha256"],
                        "special_tokens": current_tok_fp["special_tokens"],
                    },
                    label="token_indexed tokenizer",
                )

        # Build frozen training contract before touching model/checkpoint.
        self.training_contract: dict[str, Any] = {
            "pipeline_version": PIPELINE_VERSION,
            "task": self.cfg.task,
            "world_size": self.world_size,
            "device_type": self.device.type,
            "data": self.backend.contract,
            "tokenizer": current_tok_fp,
            "boundary_token": self.boundary_token_str,
            "boundary_token_id": int(self.boundary_token_id),
            "pad_token_id": int(self.pad_token_id),
            "renderer": self.renderer.contract if self.renderer is not None else None,
            "model_config": self.model_config.to_dict(),
            "training": {
                "max_seq_len": self.cfg.max_seq_len,
                "batch_size": self.cfg.batch_size,
                "accumulation_steps": self.cfg.accumulation_steps,
                "epochs": self.cfg.epochs,
                "schedule_updates": self.cfg.schedule_updates,
                "warmup_updates": self.cfg.warmup_updates,
                "learning_rate": self.cfg.learning_rate,
                "min_lr_ratio": self.cfg.min_lr_ratio,
                "weight_decay": self.cfg.weight_decay,
                "adam_beta1": self.cfg.adam_beta1,
                "adam_beta2": self.cfg.adam_beta2,
                "grad_clip": self.cfg.grad_clip,
                "loss_chunk_tokens": self.cfg.loss_chunk_tokens,
                "dtype": self.cfg.dtype,
                "zero_stage": self.cfg.zero_stage,
                "seed": self.cfg.seed,
                "tail_policy": self.cfg.tail_policy,
                "mixing_mode": self.cfg.mixing_mode,
                "source_weights": (
                    {str(k): float(v) for k, v in sorted(self.cfg.source_weights.items())}
                    if self.cfg.source_weights
                    else None
                ),
                "weight_unit": self.cfg.weight_unit,
                "total_draws_per_epoch": self.cfg.total_draws_per_epoch,
                "exhaustion_policy": self.cfg.exhaustion_policy,
                "aux_loss_mode": self.cfg.aux_loss_mode,
            },
        }
        if self.cfg.lr_schedule != "cosine":
            # Omit default cosine schedule metadata so legacy checkpoints retain
            # byte-identical training_contract hashes on strict resume.
            self.training_contract["training"]["lr_schedule"] = self.cfg.lr_schedule
            self.training_contract["training"]["wsd_decay_updates"] = self.cfg.wsd_decay_updates
            self.training_contract["training"]["wsd_decay_shape"] = self.cfg.wsd_decay_shape
        self.contract_sha256 = sha256_json(self.training_contract)

        # Seed deterministically prior to model construction so all ranks start identically.
        seed_everything(self.cfg.seed, self.device)
        self.model = MindLM(self.model_config)
        self.parent_checkpoint: Optional[str] = None
        self.resume_overrides: list[str] = []
        loaded_train_state: Optional[dict[str, Any]] = None
        ckpt_dir: Optional[Path] = None

        override_keys: list[str] = []
        if allow_lr_schedule_override:
            override_keys.extend(_LR_SCHEDULE_OVERRIDE_KEYS)
            self.resume_overrides.append("lr_schedule")
        if allow_accumulation_override:
            override_keys.extend(_ACCUMULATION_OVERRIDE_KEYS)
            self.resume_overrides.append("accumulation_steps")

        if resume_from is not None:
            ckpt_dir = Path(resume_from)
            verify_committed_checkpoint_dir(ckpt_dir)
            weights = torch.load(ckpt_dir / "weights.pt", map_location="cpu", weights_only=True)
            self.model.load_state_dict(weights, strict=True)
            if weights_only:
                self.parent_checkpoint = str(ckpt_dir.resolve())
            else:
                loaded_train_state = torch.load(
                    ckpt_dir / "train_state.pt", map_location="cpu", weights_only=False
                )
                validate_contract(
                    _strip_contract_training_keys(loaded_train_state["contract"], override_keys),
                    _strip_contract_training_keys(self.training_contract, override_keys),
                    label="strict resume",
                )
                if override_keys:
                    self.parent_checkpoint = str(ckpt_dir.resolve())

        self.model.to(self.device)
        # Pre-build RoPE cos/sin table on target device before torch.compile so step 1 has 0 graph breaks.
        if hasattr(self.model, "_rope_cos_sin"):
            self.model._rope_cos_sin(self.device)
        self.optimizer = build_pipeline_optimizer(
            self.model,
            learning_rate=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay,
            use_fused=self.device.type == "cuda",
            zero_stage=self.cfg.zero_stage,
            betas=(self.cfg.adam_beta1, self.cfg.adam_beta2),
        )
        self.scaler = torch.amp.GradScaler(
            self.device.type,
            enabled=self.device.type == "cuda" and self.cfg.dtype == "float16",
        )
        expected_train_shape = (self.cfg.batch_size, self.cfg.max_seq_len)
        compiled_model: Optional[Any] = None
        if self.cfg.torch_compile:
            if self.model_config.use_moe:
                # Compile per TransformerBlock so 24-layer MoE models avoid tracing 9,000+
                # expert weights in one monolithic graph while keeping state_dict keys clean.
                for layer in self.model.layers:
                    layer._compiled_block_forward = torch.compile(layer._block_forward)
                    layer._compiled_input_shape = expected_train_shape
            else:
                compiled_model = torch.compile(self.model)

        self.loss_module: nn.Module = PipelineLossModule(
            self.model,
            chunk_tokens=self.cfg.loss_chunk_tokens,
            aux_loss_mode=self.cfg.aux_loss_mode,
            compiled_model=compiled_model,
            compiled_shape=expected_train_shape,
        )
        self._manual_grad_sync = self.world_size > 1 and self.cfg.zero_stage == 1
        if self.world_size > 1:
            if self._manual_grad_sync:
                # Under ZeRO-1, bypass DDP wrapper so gradient accumulation does 0 redundant
                # per-microbatch all-reduces and avoids allocating a 2nd 26 GiB DDP bucket buffer.
                with torch.no_grad():
                    for param in self.model.parameters():
                        dist.broadcast(param.data, src=0)
            else:
                self.loss_module = DistributedDataParallel(
                    self.loss_module,
                    device_ids=[self.device.index] if self.device.type == "cuda" else None,
                    broadcast_buffers=False,
                    find_unused_parameters=self.model_config.use_moe,
                    gradient_as_bucket_view=False,
                )
            seed_everything(self.cfg.seed + self.rank, self.device)

        self.epoch = 0
        self.global_update = 0
        self.epoch_complete = False
        self.source_cursors: dict[int, int] = {}
        self._pending_resume_stream_state: Optional[dict[str, Any]] = None
        self._rolling_window: deque[tuple[float, int]] = deque(maxlen=max(1, self.cfg.rolling_loss_window))
        self.wandb_run_id = self.cfg.wandb_run_id

        if loaded_train_state is not None:
            if self.cfg.zero_stage == 1:
                if loaded_train_state.get("optimizer_sharded") is not True:
                    raise ValueError("strict resume with zero_stage=1 requires a sharded optimizer checkpoint")
                if loaded_train_state.get("optimizer_world_size") != self.world_size:
                    raise ValueError(
                        f"sharded optimizer world_size mismatch: checkpoint has "
                        f"{loaded_train_state.get('optimizer_world_size')}, current world_size is {self.world_size}"
                    )
                shards = loaded_train_state.get("optimizer_shards")
                if not isinstance(shards, Mapping):
                    raise ValueError("sharded optimizer checkpoint missing optimizer_shards mapping")
                shard_name = shards.get(self.rank)
                if shard_name is None:
                    shard_name = shards.get(str(self.rank))
                if not shard_name:
                    raise ValueError(f"sharded optimizer checkpoint missing shard for rank {self.rank}")
                assert ckpt_dir is not None
                shard_state = torch.load(ckpt_dir / shard_name, map_location="cpu", weights_only=False)
                self.optimizer.optim.load_state_dict(shard_state)
                self.optimizer.state.clear()
            else:
                self.optimizer.load_state_dict(loaded_train_state["optimizer"])
            _align_optimizer_state_devices(self.optimizer, self.device, self.cfg.zero_stage)
            self.scaler.load_state_dict(loaded_train_state["scaler"])
            self.epoch = int(loaded_train_state["epoch"])
            self.global_update = int(loaded_train_state["global_update"])
            self.epoch_complete = bool(loaded_train_state["epoch_complete"])
            if self.resume_overrides:
                self.wandb_run_id = self.cfg.wandb_run_id
            else:
                self.wandb_run_id = loaded_train_state.get("wandb_run_id") or self.wandb_run_id
            rank_state = loaded_train_state["rank_states"][self.rank]
            self.source_cursors = {int(k): int(v) for k, v in rank_state.get("source_cursors", {}).items()}
            self._rolling_window = deque(
                [(float(a), int(b)) for a, b in rank_state.get("rolling_window", [])],
                maxlen=max(1, self.cfg.rolling_loss_window),
            )
            restore_rng_state(rank_state["rng"], self.device)
            if self.epoch_complete:
                self.epoch += 1
                self.epoch_complete = False
                self._pending_resume_stream_state = None
            else:
                self._pending_resume_stream_state = rank_state.get("stream_state")

        self.history: list[dict[str, Any]] = []
        self.eval_history: list[dict[str, Any]] = []
        self.committed_checkpoints: list[Path] = []
        self._wandb_run: Optional[Any] = None
        if self.rank == 0:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            contract_payload: dict[str, Any] = {
                "contract": self.training_contract,
                "contract_sha256": self.contract_sha256,
                "parent_checkpoint": self.parent_checkpoint,
            }
            if self.resume_overrides:
                contract_payload["resume_overrides"] = list(self.resume_overrides)
            write_json_atomic(
                self.out_dir / "training_contract.json",
                contract_payload,
            )
            if self.cfg.use_wandb_offline:
                import wandb

                run = wandb.init(
                    project=self.cfg.wandb_project,
                    name=self.cfg.wandb_run_name,
                    id=self.wandb_run_id,
                    resume="allow" if self.wandb_run_id else None,
                    mode="offline",
                    dir=str(self.out_dir),
                    config=asdict(self.cfg),
                )
                self._wandb_run = run
                self.wandb_run_id = getattr(run, "id", self.wandb_run_id)

    def _build_epoch_stream(self, epoch: int) -> tuple[EpochPlan, RankShard, Any]:
        from pipeline.parquet_stream import ParquetPretrainRankStream, ParquetStreamBackend

        if isinstance(self.backend, ParquetStreamBackend):
            if self.cfg.task != "pretrain":
                raise ValueError("parquet_stream backend only supports task='pretrain'")
            if self.cfg.max_updates is None:
                raise ValueError("parquet_stream backend requires an explicit --max_updates token budget")
            empty_arr = np.zeros(0, dtype=np.uint64)
            plan = EpochPlan(
                epoch=epoch,
                mode="parquet_stream",
                algorithm="pcg64_parquet_rg_v1",
                seed=self.cfg.seed,
                derived_seed=0,
                sequence=empty_arr,
                memmap_path=None,
                sequence_sha256="",
                source_stats={},
                next_source_cursors={},
            )
            shard = RankShard(
                rank=self.rank,
                world_size=self.world_size,
                tail_policy=self.cfg.tail_policy,
                rank_ids=empty_arr,
                global_usable_length=0,
                dropped_ids=empty_arr,
                padded_ids=empty_arr,
            )
            prefetch = max(0, int(self.cfg.max_inflight)) if self.cfg.num_workers > 0 else 0
            stream = ParquetPretrainRankStream(
                backend=self.backend,
                tokenizer=self.tokenizer,
                seq_len=self.cfg.max_seq_len,
                batch_size=self.cfg.batch_size,
                boundary_token_id=self.boundary_token_id,
                pad_token_id=self.pad_token_id,
                seed=self.cfg.seed,
                epoch=epoch,
                rank=self.rank,
                world_size=self.world_size,
                source_weights=self.cfg.source_weights,
                prefetch_batches=prefetch,
            )
            return plan, shard, stream

        train_ids = self.backend.get_split_ids("train")
        cache_dir = self.perm_cache_dir if self.rank == 0 else None
        plan = build_epoch_source_schedule(
            train_ids=train_ids,
            source_id_column=self.backend.source_id,
            seed=self.cfg.seed,
            epoch=epoch,
            mode=self.cfg.mixing_mode,
            source_weights=self.cfg.source_weights,
            total_draws=self.cfg.total_draws_per_epoch,
            source_cursors=self.source_cursors,
            exhaustion_policy=self.cfg.exhaustion_policy,
            weight_unit=self.cfg.weight_unit,
            token_length_column=getattr(self.backend, "token_length", None),
            cache_dir=cache_dir,
        )
        shard = shard_epoch_sequence(
            plan.sequence,
            rank=self.rank,
            world_size=self.world_size,
            tail_policy=self.cfg.tail_policy,
        )
        if self.cfg.task == "pretrain":
            stream = PretrainRankStream(
                backend=self.backend,
                rank_shard=shard,
                tokenizer=self.tokenizer,
                seq_len=self.cfg.max_seq_len,
                batch_size=self.cfg.batch_size,
                boundary_token_id=self.boundary_token_id,
                pad_token_id=self.pad_token_id,
                num_workers=self.cfg.num_workers,
                max_inflight=self.cfg.max_inflight,
            )
        else:
            assert self.renderer is not None
            stream = SFTRankStream(
                backend=self.backend,
                rank_shard=shard,
                renderer=self.renderer,
                batch_size=self.cfg.batch_size,
                num_workers=self.cfg.num_workers,
                max_inflight=self.cfg.max_inflight,
            )
        return plan, shard, stream

    def _set_lr(self, step: int) -> float:
        if self.cfg.lr_schedule == "wsd":
            lr = wsd_learning_rate(
                step=step,
                total_steps=self.cfg.schedule_updates,
                warmup_steps=self.cfg.warmup_updates,
                decay_steps=self.cfg.wsd_decay_updates,
                base_lr=self.cfg.learning_rate,
                min_lr_ratio=self.cfg.min_lr_ratio,
                decay_shape=self.cfg.wsd_decay_shape,
            )
        else:
            lr = cosine_learning_rate(
                step=step,
                total_steps=self.cfg.schedule_updates,
                warmup_steps=self.cfg.warmup_updates,
                base_lr=self.cfg.learning_rate,
                min_lr_ratio=self.cfg.min_lr_ratio,
            )
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return float(lr)

    def _sync_manual_gradients(self) -> None:
        """Bucketed single-pass SUM all-reduce once per update window under ZeRO-1.

        Preserves exact ``grad=None`` semantics for globally unused MoE experts while
        bounding temporary communication memory to one reusable 128 MiB buffer.
        """
        if not self._manual_grad_sync:
            return
        params = [p for p in self.model.parameters() if p.requires_grad]
        if not params:
            return

        has_grad = torch.tensor(
            [1 if p.grad is not None else 0 for p in params],
            dtype=torch.int8,
            device=self.device,
        )
        dist.all_reduce(has_grad, op=dist.ReduceOp.MAX)
        active_flags = has_grad.cpu().tolist()
        active_params = [p for p, flag in zip(params, active_flags) if flag]
        if not active_params:
            return

        bucket_elems = 32 * 1024 * 1024  # 128 MiB FP32 reusable communication buffer
        max_param_elems = max(p.numel() for p in active_params)
        buf_elems = max(bucket_elems, max_param_elems)
        bucket = torch.empty(buf_elems, dtype=torch.float32, device=self.device)

        idx = 0
        n_active = len(active_params)
        while idx < n_active:
            chunk: list[tuple[nn.Parameter, int, int]] = []
            offset = 0
            while idx < n_active:
                p = active_params[idx]
                numel = p.numel()
                if chunk and offset + numel > buf_elems:
                    break
                chunk.append((p, offset, offset + numel))
                offset += numel
                idx += 1

            for p, start, end in chunk:
                if p.grad is None:
                    bucket[start:end].zero_()
                elif p.grad.dtype == torch.float32:
                    bucket[start:end].copy_(p.grad.detach().reshape(-1))
                else:
                    bucket[start:end].copy_(p.grad.detach().reshape(-1).float())

            dist.all_reduce(bucket[:offset], op=dist.ReduceOp.SUM)

            for p, start, end in chunk:
                if p.grad is None:
                    p.grad = bucket[start:end].view_as(p).to(dtype=p.dtype).clone()
                elif p.grad.dtype == torch.float32:
                    p.grad.detach().reshape(-1).copy_(bucket[start:end])
                else:
                    p.grad.detach().reshape(-1).copy_(bucket[start:end].to(dtype=p.dtype))

    def _zero_grad(self) -> None:
        """Clear optimizer and all model parameter gradients (including non-local ZeRO-1 shards)."""
        self.optimizer.zero_grad(set_to_none=True)
        self.model.zero_grad(set_to_none=True)

    def _dummy_batch(self) -> dict[str, Any]:
        dummy_len = min(self.cfg.max_seq_len, 4) if self.cfg.task == "sft" else self.cfg.max_seq_len
        return make_zero_supervision_dummy_batch(1, dummy_len, self.pad_token_id)

    def _forward_backward_microbatch(
        self, batch: Mapping[str, Any], sync_grads: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.device.type == "cuda":
            input_ids = batch["input_ids"].pin_memory().to(self.device, non_blocking=True)
            targets = batch["targets"].pin_memory().to(self.device, non_blocking=True)
            loss_mask = batch["loss_mask"].pin_memory().to(self.device, non_blocking=True)
        else:
            input_ids = batch["input_ids"].to(self.device, non_blocking=True)
            targets = batch["targets"].to(self.device, non_blocking=True)
            loss_mask = batch["loss_mask"].to(self.device, non_blocking=True)
        use_no_sync = self.world_size > 1 and not sync_grads and not self._manual_grad_sync
        sync_ctx = self.loss_module.no_sync() if use_no_sync else nullcontext()
        amp_ctx = (
            torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype)
            if self.use_autocast
            else nullcontext()
        )
        all_supervised = (
            self.cfg.task == "pretrain"
            and not batch.get("is_dummy", False)
            and batch.get("tail_padded_records", 1) == 0
            and int(batch.get("supervised_tokens", -1)) == int(batch["input_ids"].numel())
        )
        with sync_ctx:
            with amp_ctx:
                total_loss, ce_sum, sup_tokens = self.loss_module(
                    input_ids, targets, loss_mask, all_supervised=all_supervised
                )
            if self.scaler.is_enabled():
                self.scaler.scale(total_loss).backward()
            else:
                total_loss.backward()
        return ce_sum.to(dtype=torch.float64), sup_tokens.to(dtype=torch.float64)

    def evaluate(self) -> dict[str, Any]:
        """Run fixed-ID distributed validation without disturbing training state or RNG."""
        saved_rng = capture_rng_state(self.device, local_cuda_only=self.world_size > 1)
        was_training = self.model.training
        self.model.eval()
        try:
            val_ids = np.asarray(self.backend.get_split_ids("validation"), dtype=np.uint64)
            rank_val_ids = val_ids[self.rank :: self.world_size]
            eval_shard = RankShard(
                rank=self.rank,
                world_size=self.world_size,
                tail_policy="drop",
                rank_ids=rank_val_ids,
                global_usable_length=int(len(val_ids)),
                dropped_ids=np.zeros(0, dtype=np.uint64),
                padded_ids=np.zeros(0, dtype=np.uint64),
            )
            if self.cfg.task == "pretrain":
                eval_stream: Any = PretrainRankStream(
                    backend=self.backend,
                    rank_shard=eval_shard,
                    tokenizer=self.tokenizer,
                    seq_len=self.cfg.max_seq_len,
                    batch_size=self.cfg.eval_batch_size,
                    boundary_token_id=self.boundary_token_id,
                    pad_token_id=self.pad_token_id,
                    num_workers=0,
                )
            else:
                assert self.renderer is not None
                eval_stream = SFTRankStream(
                    backend=self.backend,
                    rank_shard=eval_shard,
                    renderer=self.renderer,
                    batch_size=self.cfg.eval_batch_size,
                    num_workers=0,
                )

            num_domains = len(self.backend.domain_names)
            dom_ce = np.zeros(num_domains, dtype=np.float64)
            dom_tok = np.zeros(num_domains, dtype=np.int64)
            total_ce = 0.0
            total_tok = 0
            eval_batches = 0
            dummy_batches = 0

            with torch.no_grad():
                while True:
                    local_has = 1 if eval_stream.has_next() else 0
                    global_has = _all_reduce_int(local_has, self.device, op=dist.ReduceOp.MAX)
                    if global_has == 0:
                        break
                    batch = eval_stream.next_microbatch() if local_has else self._dummy_batch()
                    if batch is None:
                        batch = self._dummy_batch()
                    if batch["is_dummy"]:
                        dummy_batches += 1
                    else:
                        eval_batches += 1
                    input_ids = batch["input_ids"].to(self.device)
                    targets = batch["targets"].to(self.device)
                    loss_mask = batch["loss_mask"].to(self.device)
                    amp_ctx = (
                        torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype)
                        if self.use_autocast
                        else nullcontext()
                    )
                    with amp_ctx:
                        output = self.model(input_ids=input_ids, return_logits=False)
                        ce_sum = masked_lm_head_loss(
                            self.model.output,
                            output.last_hidden_state,
                            targets,
                            loss_mask,
                            chunk_tokens=self.cfg.loss_chunk_tokens,
                            reduction="sum",
                        )
                    sup = int(round(float(loss_mask.float().sum().item())))
                    ce_val = float(ce_sum.item())
                    total_ce += ce_val
                    total_tok += sup

                    # Compute exact per-domain CE for SFT/single-domain batches, or per-row for multi-domain.
                    if sup > 0 and num_domains > 0:
                        dom_counts = batch["domain_token_counts"]
                        if len(dom_counts) == 1:
                            only_dom = next(iter(dom_counts.keys()))
                            dom_ce[only_dom] += ce_val
                            dom_tok[only_dom] += sup
                        elif len(dom_counts) > 1 and self.cfg.task == "sft":
                            # Re-score per row cleanly without grad to maintain exact per-domain CE.
                            for row_i in range(input_ids.size(0)):
                                r_mask = loss_mask[row_i : row_i + 1]
                                r_sup = int(round(float(r_mask.float().sum().item())))
                                if r_sup <= 0:
                                    continue
                                r_ce = masked_lm_head_loss(
                                    self.model.output,
                                    output.last_hidden_state[row_i : row_i + 1],
                                    targets[row_i : row_i + 1],
                                    r_mask,
                                    chunk_tokens=self.cfg.loss_chunk_tokens,
                                    reduction="sum",
                                )
                                sid = batch["sample_ids"][row_i]
                                # Look up domain via backend sample_id match if available.
                                # For SFT we also have rank_val_ids; map directly by matching sample_id.
                                matched = np.flatnonzero(self.backend.sample_id == sid)
                                if matched.size > 0:
                                    d_id = int(self.backend.domain_id[int(matched[0])])
                                    dom_ce[d_id] += float(r_ce.item())
                                    dom_tok[d_id] += r_sup
                        else:
                            # Pretrain mixed packed record: attribute proportional tokens when exact per-token split unavailable.
                            for d_id, tok_c in dom_counts.items():
                                dom_ce[d_id] += ce_val * (tok_c / sup)
                                dom_tok[d_id] += tok_c

            eval_stream.close()

            global_ce = _all_reduce_scalar(total_ce, self.device, op=dist.ReduceOp.SUM)
            global_tok = _all_reduce_int(total_tok, self.device, op=dist.ReduceOp.SUM)
            if dist.is_initialized() and self.world_size > 1:
                dom_ce_t = torch.tensor(dom_ce, dtype=torch.float64, device=self.device)
                dom_tok_t = torch.tensor(dom_tok, dtype=torch.int64, device=self.device)
                dist.all_reduce(dom_ce_t, op=dist.ReduceOp.SUM)
                dist.all_reduce(dom_tok_t, op=dist.ReduceOp.SUM)
                dom_ce = dom_ce_t.cpu().numpy()
                dom_tok = dom_tok_t.cpu().numpy()

            val_loss = (global_ce / global_tok) if global_tok > 0 else None
            ppl = math.exp(min(val_loss, 50.0)) if val_loss is not None else None
            domain_metrics: dict[str, dict[str, Any]] = {}
            for dom_id, name in enumerate(self.backend.domain_names):
                tok_n = int(dom_tok[dom_id])
                domain_metrics[name] = {
                    "supervised_tokens": tok_n,
                    "ce_sum": float(dom_ce[dom_id]),
                    "loss": (float(dom_ce[dom_id] / tok_n) if tok_n > 0 else None),
                }

            report = {
                "global_update": self.global_update,
                "epoch": self.epoch,
                "val_ce_sum": global_ce,
                "val_supervised_tokens": global_tok,
                "val_loss": val_loss,
                "perplexity": ppl,
                "eval_records": int(len(val_ids)),
                "rank_eval_batches": eval_batches,
                "rank_dummy_batches": dummy_batches,
                "domains": domain_metrics,
            }
            self.eval_history.append(report)
            return report
        finally:
            if was_training:
                self.model.train()
            restore_rng_state(saved_rng, self.device)

    def _save_checkpoint(self, stream: Any, epoch_complete: bool) -> Path:
        rank_state = {
            "rank": self.rank,
            "epoch": self.epoch,
            "global_update": self.global_update,
            "epoch_complete": epoch_complete,
            "source_cursors": {str(k): int(v) for k, v in self.source_cursors.items()},
            "rolling_window": [[float(a), int(b)] for a, b in self._rolling_window],
            "stream_state": stream.state_dict() if not epoch_complete else None,
            "rng": capture_rng_state(self.device, local_cuda_only=self.world_size > 1),
        }
        commit_dir = commit_distributed_checkpoint(
            checkpoints_root=self.checkpoints_dir,
            model=self.model,
            optimizer=self.optimizer,
            scaler=self.scaler,
            model_config=self.model_config,
            training_contract=self.training_contract,
            rank_state=rank_state,
            global_update=self.global_update,
            epoch=self.epoch,
            epoch_complete=epoch_complete,
            training_stage=self.cfg.task,
            zero_stage=self.cfg.zero_stage,
            wandb_run_id=self.wandb_run_id,
            extra_metadata={"parent_checkpoint": self.parent_checkpoint},
        )
        self.committed_checkpoints.append(commit_dir)
        return commit_dir

    _WANDB_SCALAR_KEYS = (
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
        "val_loss",
        "val_supervised_tokens",
    )

    def _append_metric(self, record: Mapping[str, Any]) -> None:
        self.history.append(dict(record))
        if self.rank == 0:
            with self.metrics_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
                stream.flush()
            if self._wandb_run is not None and "global_update" in record:
                payload = {
                    key: record[key]
                    for key in self._WANDB_SCALAR_KEYS
                    if key in record
                    and isinstance(record[key], (int, float))
                    and not isinstance(record[key], bool)
                }
                if payload:
                    self._wandb_run.log(payload, step=int(record["global_update"]))
            if record.get("event") == "train_update" and (
                (self.cfg.log_interval > 0 and int(record["global_update"]) % self.cfg.log_interval == 0)
                or record.get("val_loss") is not None
            ):
                line = (
                    f"[epoch {record['epoch']} | update {record['global_update']}] "
                    f"loss={record['loss']:.4f} rolling_loss={record['rolling_loss']:.4f} "
                    f"lr={record['lr']:.3e} gnorm={record['grad_norm_pre_clip']:.3f} "
                    f"tok={record['supervised_tokens']} tok/s={record['supervised_tokens_per_second']:.1f} "
                    f"dt={record['step_seconds']:.3f}s"
                )
                if record.get("val_loss") is not None:
                    line += f" val_loss={record['val_loss']:.4f}"
                print(line, flush=True)

    def train(self) -> dict[str, Any]:
        """Run training until ``epochs`` complete or ``max_updates`` hard stop is reached."""
        self.model.train()
        stopped_by_max_updates = False
        last_saved_update = -1

        try:
            for epoch in range(self.epoch, self.cfg.epochs):
                self.epoch = epoch
                plan, _shard, stream = self._build_epoch_stream(epoch)
                if self._pending_resume_stream_state is not None:
                    stream.load_state_dict(self._pending_resume_stream_state)
                    self._pending_resume_stream_state = None

                try:
                    while True:
                        if self.cfg.max_updates is not None and self.global_update >= self.cfg.max_updates:
                            stopped_by_max_updates = True
                            break

                        # Check synchronized EOF across all ranks before starting an accumulation window.
                        local_has = 1 if stream.has_next() else 0
                        global_has = _all_reduce_int(local_has, self.device, op=dist.ReduceOp.MAX)
                        if global_has == 0:
                            self.source_cursors = dict(plan.next_source_cursors)
                            self.epoch_complete = True
                            break

                        t0 = time.monotonic()
                        self._zero_grad()
                        window_ce_local = torch.zeros((), dtype=torch.float64, device=self.device)
                        window_tok_local = torch.zeros((), dtype=torch.float64, device=self.device)
                        window_dummy_local = 0
                        window_domain_tok: Counter[int] = Counter()
                        window_batch_hashes: list[str] = []

                        cur_has = local_has
                        for micro in range(self.cfg.accumulation_steps):
                            batch = stream.next_microbatch() if cur_has else self._dummy_batch()
                            if batch is None:
                                batch = self._dummy_batch()
                            if batch["is_dummy"]:
                                window_dummy_local += 1
                            else:
                                for d_id, cnt in batch["domain_token_counts"].items():
                                    window_domain_tok[int(d_id)] += int(cnt)
                                window_batch_hashes.append(
                                    _hash_batch_tensors(
                                        batch["input_ids"],
                                        batch["targets"],
                                        batch["loss_mask"],
                                    )
                                )

                            # Determine whether this microbatch is the final step of the window
                            # (either last accumulation step or global EOF immediately after).
                            is_last_micro = micro == self.cfg.accumulation_steps - 1
                            if not is_last_micro:
                                nxt_local = 1 if stream.has_next() else 0
                                nxt_global = _all_reduce_int(nxt_local, self.device, op=dist.ReduceOp.MAX)
                                is_last_micro = nxt_global == 0
                                cur_has = nxt_local

                            ce_val, sup_val = self._forward_backward_microbatch(batch, sync_grads=is_last_micro)
                            window_ce_local.add_(ce_val)
                            window_tok_local.add_(sup_val)
                            if is_last_micro:
                                break

                        # Global supervised-token aggregation & exact gradient normalization (single sync).
                        window_stats = torch.stack(
                            [
                                window_ce_local,
                                window_tok_local,
                                torch.tensor(float(window_dummy_local), dtype=torch.float64, device=self.device),
                            ]
                        )
                        if dist.is_initialized() and self.world_size > 1:
                            dist.all_reduce(window_stats, op=dist.ReduceOp.SUM)
                        stats_cpu = window_stats.cpu().tolist()
                        global_ce = float(stats_cpu[0])
                        global_tok = int(round(stats_cpu[1]))
                        global_dummy = int(round(stats_cpu[2]))

                        if global_tok == 0:
                            self._zero_grad()
                            continue

                        if self._manual_grad_sync:
                            self._sync_manual_gradients()

                        if self.scaler.is_enabled():
                            self.scaler.unscale_(self.optimizer)

                        # DDP averaged gradients by 1/world_size (need * world_size / T_global);
                        # manual ZeRO-1 sync already summed gradients across ranks (need * 1 / T_global).
                        grad_scale = (1.0 if self._manual_grad_sync else float(self.world_size)) / float(global_tok)
                        grads = [param.grad for param in self.model.parameters() if param.grad is not None]
                        local_nonfinite = 0
                        if grads:
                            torch._foreach_mul_(grads, grad_scale)
                            grad_inf_norms = torch._foreach_norm(grads, ord=float("inf"))
                            if not bool(torch.isfinite(torch.stack(grad_inf_norms)).all().item()):
                                local_nonfinite = 1
                            del grad_inf_norms
                        del grads

                        global_nonfinite = _all_reduce_int(local_nonfinite, self.device, op=dist.ReduceOp.MAX)
                        if global_nonfinite > 0:
                            self._zero_grad()
                            if self.scaler.is_enabled():
                                self.scaler.update()
                            if self.cfg.nonfinite_policy == "raise":
                                raise FloatingPointError(
                                    f"non-finite gradient detected at update {self.global_update + 1}"
                                )
                            self._append_metric({
                                "event": "nonfinite_skipped",
                                "epoch": self.epoch,
                                "global_update": self.global_update,
                                "ce_sum": global_ce,
                                "supervised_tokens": global_tok,
                            })
                            continue

                        # Pre-clip norm, clip, and post-clip norm.
                        lr = self._set_lr(self.global_update)
                        pre_clip_norm = float(
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(),
                                max_norm=self.cfg.grad_clip if self.cfg.grad_clip > 0 else float("inf"),
                            ).item()
                        )
                        if self.cfg.grad_clip > 0 and pre_clip_norm > self.cfg.grad_clip:
                            clip_coef = self.cfg.grad_clip / (pre_clip_norm + 1e-12)
                            post_clip_norm = float(self.cfg.grad_clip)
                        else:
                            clip_coef = 1.0
                            post_clip_norm = pre_clip_norm

                        if self.scaler.is_enabled():
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                        else:
                            self.optimizer.step()
                        self._zero_grad()

                        self.global_update += 1
                        dt = max(time.monotonic() - t0, 1e-9)
                        update_loss = global_ce / float(global_tok)
                        self._rolling_window.append((global_ce, global_tok))
                        roll_ce = sum(c for c, _ in self._rolling_window)
                        roll_tok = sum(t for _, t in self._rolling_window)
                        rolling_loss = roll_ce / float(roll_tok)

                        metric: dict[str, Any] = {
                            "event": "train_update",
                            "epoch": self.epoch,
                            "global_update": self.global_update,
                            "ce_sum": global_ce,
                            "supervised_tokens": global_tok,
                            "loss": update_loss,
                            "rolling_loss": rolling_loss,
                            "rolling_window_len": len(self._rolling_window),
                            "lr": lr,
                            "grad_norm_pre_clip": pre_clip_norm,
                            "grad_norm_post_clip": post_clip_norm,
                            "clip_coef": clip_coef,
                            "supervised_tokens_per_second": global_tok / dt,
                            "step_seconds": dt,
                            "dummy_microbatches": global_dummy,
                            "rank_batch_hash": sha256_json(window_batch_hashes),
                        }
                        if self.cfg.eval_interval > 0 and self.global_update % self.cfg.eval_interval == 0:
                            eval_report = self.evaluate()
                            metric["val_loss"] = eval_report["val_loss"]
                            metric["val_supervised_tokens"] = eval_report["val_supervised_tokens"]

                        self._append_metric(metric)

                        if self.cfg.save_interval > 0 and self.global_update % self.cfg.save_interval == 0:
                            self._save_checkpoint(stream, epoch_complete=False)
                            last_saved_update = self.global_update

                    if stopped_by_max_updates:
                        if self.cfg.save_interval > 0 and last_saved_update != self.global_update:
                            self._save_checkpoint(stream, epoch_complete=False)
                        break

                    # End of epoch checkpoint if enabled.
                    if self.cfg.save_interval > 0:
                        self._save_checkpoint(stream, epoch_complete=True)
                    self.epoch_complete = False
                finally:
                    stream.close()

                if stopped_by_max_updates:
                    break
        finally:
            if self._wandb_run is not None:
                try:
                    self._wandb_run.finish()
                finally:
                    self._wandb_run = None

        return {
            "global_update": self.global_update,
            "epoch": self.epoch,
            "stopped_by_max_updates": stopped_by_max_updates,
            "history_len": len(self.history),
            "committed_checkpoints": [str(p) for p in self.committed_checkpoints],
        }
