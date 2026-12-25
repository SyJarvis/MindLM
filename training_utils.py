"""Shared configuration, loss, and checkpoint helpers for MindLM scripts."""

import math
import os
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Sampler
from torch.utils.checkpoint import checkpoint


MOE_CONFIG_FIELDS = (
    "use_moe", "first_k_dense_replace", "moe_layer_freq", "n_routed_experts",
    "num_experts_per_tok", "n_shared_experts", "moe_intermediate_size",
    "shared_expert_intermediate_size", "scoring_func", "norm_topk_prob",
    "routed_scaling_factor", "router_bias", "router_dtype", "aux_loss_alpha",
    "seq_aux", "drop_tokens",
)


def cosine_learning_rate(step, total_steps, warmup_steps, base_lr, min_lr_ratio=0.1):
    """Warmup followed by cosine decay, shared by all training entry points."""
    if warmup_steps < 0 or total_steps < 1 or base_lr <= 0:
        raise ValueError("total_steps must be positive, warmup_steps non-negative, and base_lr positive")
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * step / warmup_steps
    decay_steps = max(total_steps - warmup_steps, 1)
    progress = min(max((step - warmup_steps) / decay_steps, 0.0), 1.0)
    min_lr = base_lr * min_lr_ratio
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (base_lr - min_lr)


def wsd_learning_rate(
    step,
    total_steps,
    warmup_steps,
    decay_steps,
    base_lr,
    min_lr_ratio=0.02,
    decay_shape="inv_sqrt",
):
    """Warmup-Stable-Decay schedule; decay_steps=0 keeps LR constant after warmup."""
    if warmup_steps < 0 or total_steps < 1 or decay_steps < 0 or base_lr <= 0:
        raise ValueError(
            "total_steps must be positive, warmup_steps and decay_steps non-negative, and base_lr positive"
        )
    if not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError("min_lr_ratio must be in [0.0, 1.0]")
    if decay_shape not in ("inv_sqrt", "linear", "cosine"):
        raise ValueError(f"unsupported wsd decay_shape: {decay_shape!r}")
    if warmup_steps > 0 and step < warmup_steps:
        return float(base_lr * step / warmup_steps)
    if decay_steps == 0:
        return float(base_lr)
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if step < decay_start:
        return float(base_lr)
    progress = min(max((step - decay_start) / max(decay_steps, 1), 0.0), 1.0)
    min_lr = base_lr * min_lr_ratio
    if decay_shape == "inv_sqrt":
        factor = 1.0 - math.sqrt(progress)
    elif decay_shape == "linear":
        factor = 1.0 - progress
    else:
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr + (base_lr - min_lr) * factor)

try:
    from .mindlm.config import load_config
    from .mindlm.modeling_mindlm import MindLMConfig
except ImportError:
    from mindlm.config import load_config
    from mindlm.modeling_mindlm import MindLMConfig


def build_model_config(name: str, tokenizer=None) -> MindLMConfig:
    """Build a config directly from JSON and align token ids with a tokenizer."""
    config = MindLMConfig(**load_config(name))
    if tokenizer is not None:
        config.vocab_size = len(tokenizer)
        if tokenizer.pad_token_id is not None:
            config.pad_token_id = tokenizer.pad_token_id
        if tokenizer.bos_token_id is not None:
            config.bos_token_id = tokenizer.bos_token_id
        elif "<|endoftext|>" in getattr(tokenizer, "all_special_tokens", []):
            # Qwen3's tokenizer config leaves bos_token unset; its model config
            # uses end-of-text as the beginning token when one is needed.
            config.bos_token_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        if tokenizer.eos_token_id is not None:
            config.eos_token_id = tokenizer.eos_token_id
    return config


class EpochRandomSampler(Sampler):
    """Deterministically shuffle a dataset once per epoch for resumable training."""

    def __init__(self, data_source, seed=1337):
        self.data_source = data_source
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        yield from torch.randperm(len(self.data_source), generator=generator).tolist()

    def __len__(self):
        return len(self.data_source)


def chunked_masked_ce_loss(logits: torch.Tensor, targets: torch.Tensor, loss_mask: torch.Tensor, chunk_tokens: int = 4096):
    """Return weighted mean CE and fp32 mask count, recomputing CE in backward."""
    if chunk_tokens < 1:
        raise ValueError("chunk_tokens must be positive")
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_targets = targets.reshape(-1)
    flat_mask = loss_mask.reshape(-1).float()
    denom = flat_mask.sum()
    if denom.item() == 0:
        return flat_logits[:0].sum().float(), denom

    def chunk_loss(values, labels, weights, selection):
        per = F.cross_entropy(values[selection].float(), labels[selection], reduction="none")
        return (per * weights[selection]).sum()

    loss_sum = logits.new_zeros((), dtype=torch.float32)
    idx = torch.nonzero(flat_mask > 0, as_tuple=False).flatten()
    for start in range(0, idx.numel(), chunk_tokens):
        sel = idx[start:start + chunk_tokens]
        loss_sum = loss_sum + checkpoint(
            chunk_loss, flat_logits, flat_targets, flat_mask, sel, use_reentrant=False,
        )
    return loss_sum / denom, denom


def masked_language_model_loss(logits, targets, loss_mask, chunk_tokens=4096):
    """Return mean token loss over ``loss_mask``."""
    token_loss, _ = chunked_masked_ce_loss(logits, targets, loss_mask, chunk_tokens)
    return token_loss


def load_model_checkpoint(model, checkpoint_path, map_location, allow_partial_load=False):
    """Load a model and return checkpoint metadata when it is available."""
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    state_dict = extract_model_state(checkpoint)
    incompatible = model.load_state_dict(state_dict, strict=not allow_partial_load)
    if allow_partial_load and (incompatible.missing_keys or incompatible.unexpected_keys):
        print(
            "Warning: partially loaded checkpoint; "
            f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
        )
    return checkpoint


def extract_model_state(checkpoint):
    """Extract model weights from a standardized MindLM checkpoint."""
    if not isinstance(checkpoint, dict):
        raise TypeError("MindLM checkpoint must be a dictionary.")
    state_dict = checkpoint.get("model")
    if not isinstance(state_dict, dict):
        raise ValueError("MindLM checkpoint must contain a 'model' state dictionary.")

    if not isinstance(state_dict, dict):
        raise TypeError("Checkpoint model state is not a state dictionary.")

    normalized = {}
    for key, value in state_dict.items():
        normalized[key] = value
    return normalized


def save_training_checkpoint(path, model, optimizer, scaler, config, epoch, step, epoch_complete, training_stage, wandb_run_id=None, extra_state=None):
    """Atomically save standard training state plus optional trainer-specific state."""
    unwrapped_model = model.module if hasattr(model, "module") else model
    unwrapped_model = unwrapped_model._orig_mod if hasattr(unwrapped_model, "_orig_mod") else unwrapped_model
    checkpoint = {
        "model": unwrapped_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "config": config.to_dict(),
        "epoch": epoch,
        "step": step,
        "epoch_complete": epoch_complete,
        "training_stage": training_stage,
        "wandb_run_id": wandb_run_id,
    }
    if extra_state is not None:
        checkpoint["extra_state"] = extra_state
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(checkpoint, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class _FusedChunkedLinearCE(torch.autograd.Function):
    """Chunked linear + FP32 cross-entropy without activation-checkpoint recompute.

    Computes logits, loss, dh, and dw in a single pass over chunks so vocab-sized
    logits are never retained across chunks and lm_head GEMMs are not recomputed
    during backward. Saves only dh ([N, D]) and dw ([V, D]) for scaling by the
    upstream scalar gradient.
    """

    @staticmethod
    def forward(ctx, flat_h, weight, flat_targets, chunk_tokens: int):
        total_tokens = flat_h.size(0)
        device = flat_h.device
        compute_dtype = (
            torch.get_autocast_dtype(device.type)
            if torch.is_autocast_enabled(device.type)
            else flat_h.dtype
        )
        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_grad = need_dh or need_dw

        with torch.no_grad():
            w_mat = weight.to(compute_dtype)
            dh = torch.empty_like(flat_h) if need_dh else None
            dw = torch.zeros(weight.shape, device=device, dtype=torch.float32) if need_dw else None
            loss_sum = flat_h.new_zeros((), dtype=torch.float32)

            for start in range(0, total_tokens, chunk_tokens):
                end = min(start + chunk_tokens, total_tokens)
                h_c = flat_h[start:end].to(compute_dtype)
                t_c = flat_targets[start:end]

                logits_f = F.linear(h_c, w_mat).float()
                valid = t_c != -100
                safe_t = torch.where(valid, t_c, torch.zeros_like(t_c))
                log_probs = F.log_softmax(logits_f, dim=-1)
                del logits_f

                nll = -log_probs.gather(1, safe_t.unsqueeze(1)).squeeze(1)
                valid_f = valid.to(dtype=torch.float32)
                loss_sum = loss_sum + (nll * valid_f).sum()

                if need_grad:
                    probs = log_probs.exp_()
                    probs.mul_(valid_f.unsqueeze(1))
                    probs.scatter_add_(1, safe_t.unsqueeze(1), (-valid_f).unsqueeze(1))
                    g_c = probs.to(compute_dtype)
                    del probs
                    if need_dh:
                        dh[start:end] = torch.matmul(g_c, w_mat).to(flat_h.dtype)
                    if need_dw:
                        dw.add_(torch.matmul(g_c.transpose(0, 1), h_c).float())
                    del g_c
                else:
                    del log_probs

        ctx.weight_dtype = weight.dtype
        ctx.save_for_backward(dh, dw)
        return loss_sum

    @staticmethod
    def backward(ctx, grad_output):
        dh, dw = ctx.saved_tensors
        g = grad_output.to(dtype=torch.float32)
        dh_out = (dh * g.to(dh.dtype)) if dh is not None else None
        dw_out = (dw * g).to(ctx.weight_dtype) if dw is not None else None
        return dh_out, dw_out, None, None


def masked_lm_head_loss(
    lm_head,
    hidden_states,
    targets,
    loss_mask,
    chunk_tokens: int = 256,
    reduction="mean",
    all_supervised: bool = False,
):
    """Masked CE computed by applying ``lm_head`` per chunk of hidden states.

    Select supervised hidden states before the head, and checkpoint the head
    and fp32 CE together so vocabulary-sized intermediates are not retained.
    When ``all_supervised=True`` (known on CPU for full packed pretrain batches),
    skips ``mask_sum.item()`` and ``torch.nonzero()`` GPU->CPU syncs and runs
    single-pass fused chunked linear CE without recomputing logits in backward.
    """
    if chunk_tokens < 1:
        raise ValueError("chunk_tokens must be positive")
    if reduction not in ("mean", "sum"):
        raise ValueError("reduction must be 'mean' or 'sum'")
    flat_h = hidden_states.reshape(-1, hidden_states.size(-1))
    flat_targets = targets.reshape(-1)
    if all_supervised:
        total_tokens = flat_h.size(0)
        if total_tokens == 0:
            zero = flat_h[:0].sum().float()
            for parameter in lm_head.parameters():
                zero = zero + parameter.reshape(-1)[:0].sum().float()
            return zero

        if getattr(lm_head, "bias", None) is None and hasattr(lm_head, "weight"):
            loss_sum = _FusedChunkedLinearCE.apply(flat_h, lm_head.weight, flat_targets, int(chunk_tokens))
            return loss_sum if reduction == "sum" else loss_sum / float(total_tokens)

        def full_chunk_loss(hidden_chunk, label_chunk):
            return F.cross_entropy(lm_head(hidden_chunk).float(), label_chunk, reduction="sum")

        loss_sum = flat_h.new_zeros((), dtype=torch.float32)
        for start in range(0, total_tokens, chunk_tokens):
            end = min(start + chunk_tokens, total_tokens)
            loss_sum = loss_sum + checkpoint(
                full_chunk_loss,
                flat_h[start:end],
                flat_targets[start:end],
                use_reentrant=False,
            )
        return loss_sum if reduction == "sum" else loss_sum / float(total_tokens)

    flat_mask = loss_mask.reshape(-1).to(dtype=torch.float32)
    mask_sum = flat_mask.sum()
    if mask_sum.item() == 0:
        zero = flat_h[:0].sum().float()
        for parameter in lm_head.parameters():
            zero = zero + parameter.reshape(-1)[:0].sum().float()
        return zero

    def chunk_loss(hidden, labels, weights, selection):
        per = F.cross_entropy(lm_head(hidden[selection]).float(), labels[selection], reduction="none")
        return (per * weights[selection]).sum()

    idx = torch.nonzero(flat_mask > 0, as_tuple=False).flatten()
    loss_sum = flat_h.new_zeros((), dtype=torch.float32)
    for start in range(0, idx.numel(), chunk_tokens):
        sel = idx[start:start + chunk_tokens]
        loss_sum = loss_sum + checkpoint(
            chunk_loss, flat_h, flat_targets, flat_mask, sel, use_reentrant=False,
        )
    return loss_sum if reduction == "sum" else loss_sum / mask_sum
