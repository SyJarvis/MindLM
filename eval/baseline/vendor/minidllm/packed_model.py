"""Train every packed block against clean history in one dual-stream pass."""

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as cp

from .model import MiniDLLM, _can_use_flex_attention


BLOCK_SIZE = 16
LOSS_WEIGHTING_MODES = ("token_sum", "block_mean")


def _block_layout(length, block_size=BLOCK_SIZE, *, device=None):
    """Return a batch-shared dual-stream block mask (1, 1, 2L, 2L) and positions (2L,)."""
    if (type(length) is not int or length < 1
            or type(block_size) is not int or block_size < 1 or length % block_size):
        raise ValueError("length must be a positive multiple of block_size")
    count = length // block_size
    past = torch.ones((count, count), dtype=torch.bool, device=device).tril(-1)
    own = torch.eye(count, dtype=torch.bool, device=device)
    # Columns are [clean, noisy].
    clean = torch.cat((past | own, torch.zeros_like(past)), dim=1)
    noisy = torch.cat((past, own), dim=1)
    allowed = torch.cat((clean, noisy), dim=0)
    width = 2 * length
    mask = allowed[:, None, :, None].expand(-1, block_size, -1, block_size).reshape(1, 1, width, width)
    positions = torch.arange(length, device=device).repeat(2)
    return mask, positions


def _layout(doc_ids, block_size=BLOCK_SIZE):
    """Return a block-level SDPA mask and document-relative positions for legacy packed caches."""
    batch, count = doc_ids.shape
    same = (doc_ids[:, :, None] == doc_ids[:, None, :]) & (doc_ids[:, :, None] >= 0)
    past = same.tril(-1)
    own = torch.eye(count, dtype=torch.bool, device=doc_ids.device).expand(batch, -1, -1)
    # Columns are [clean, noisy]. Even an empty block has its own safe diagonal.
    clean = torch.cat((past | own, torch.zeros_like(past)), dim=2)
    noisy = torch.cat((past, own), dim=2)
    allowed = torch.cat((clean, noisy), dim=1)
    width = 2 * count * block_size
    mask = allowed[:, :, None, :, None].expand(-1, -1, block_size, -1, block_size)
    mask = mask.reshape(batch, 1, width, width)

    offsets = torch.arange(block_size, device=doc_ids.device)
    positions = past.sum(-1, keepdim=True) * block_size + offsets
    return mask, positions.flatten(1).repeat(1, 2)


def _resolve_inputs(doc_ids, pred):
    return (None, doc_ids) if pred is None else (doc_ids, pred)


class PackedMiniDLLM(MiniDLLM):
    """Training view of MiniDLLM. Load its state into MiniDLLM for ordinary decoding."""

    def __init__(self, config):
        use_time = getattr(config, "use_time_conditioning", True)
        if use_time and getattr(config, "block_time_mode", None) != "clean_history":
            raise ValueError("packed training requires block_time_mode='clean_history'")
        block_size = getattr(config, "block_size", BLOCK_SIZE)
        if type(block_size) is not int or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        loss_weighting = getattr(config, "loss_weighting", "token_sum")
        if loss_weighting not in LOSS_WEIGHTING_MODES:
            raise ValueError(f"unknown loss_weighting: {loss_weighting!r}")
        super().__init__(config)
        self.block_size = block_size
        self.loss_weighting = loss_weighting
        self._flex_block_mask_cache = {}

    def _get_flex_block_mask(self, length, block_size, device):
        key = (length, block_size, device)
        mask = self._flex_block_mask_cache.get(key)
        if mask is None:
            from torch.nn.attention.flex_attention import create_block_mask

            def mask_mod(b, h, q_idx, kv_idx):
                q_noisy = q_idx >= length
                k_noisy = kv_idx >= length
                q_blk = (q_idx % length) // block_size
                k_blk = (kv_idx % length) // block_size
                clean_ok = (~q_noisy) & (~k_noisy) & (q_blk >= k_blk)
                noisy_past = q_noisy & (~k_noisy) & (q_blk > k_blk)
                noisy_own = q_noisy & k_noisy & (q_blk == k_blk)
                return clean_ok | noisy_past | noisy_own

            width = 2 * length
            mask = create_block_mask(mask_mod, B=None, H=None, Q_LEN=width, KV_LEN=width, device=device)
            self._flex_block_mask_cache[key] = mask
        return mask

    def _project_hidden(self, targets, doc_ids=None, pred=None, *,
                        return_aux=False, return_counts=False, return_mask_counts=False):
        doc_ids, pred = _resolve_inputs(doc_ids, pred)
        block_size = self.block_size
        if (targets.ndim != 2 or targets.dtype != torch.long or not targets.numel()
                or targets.size(1) % block_size):
            raise ValueError(f"targets must be int64 [B, L] with L a positive multiple of {block_size}")
        batch, length = targets.shape
        count = length // block_size
        if doc_ids is not None and (
                not isinstance(doc_ids, torch.Tensor)
                or doc_ids.shape != (batch, count)
                or doc_ids.dtype != torch.long
                or doc_ids.device != targets.device):
            raise ValueError(f"doc_ids must be int64 [B, {count}] on the targets device")
        if (not isinstance(pred, torch.Tensor)
                or pred.shape != targets.shape
                or pred.dtype != torch.bool
                or pred.device != targets.device):
            raise ValueError("pred must be bool [B, L] on the targets device")

        mask_id = self.config.mask_token_id
        clean = targets.reshape(batch, count, block_size)
        supervised = pred.reshape_as(clean)
        real = clean != mask_id
        if doc_ids is not None:
            real = real & (doc_ids[:, :, None] >= 0)
        if (supervised & ~real).any():
            raise ValueError("pred cannot supervise padding or empty blocks")
        clean = clean.masked_fill(~real, mask_id)
        noisy = clean.masked_fill(supervised, mask_id)
        x = self.token_emb(torch.cat((clean, noisy), dim=1))
        flex_block_mask = None
        if doc_ids is None and _can_use_flex_attention(targets.device, self.config.dropout):
            flex_block_mask = self._get_flex_block_mask(length, block_size, targets.device)
            attention = None
            positions = torch.arange(length, device=targets.device).repeat(2)
        elif doc_ids is None:
            attention, positions = _block_layout(length, block_size, device=targets.device)
        else:
            attention, positions = _layout(doc_ids, block_size)
        cos, sin = self._get_rope_cache(length, targets.device)
        cos, sin = cos[positions], sin[positions]

        want_counts = bool(return_aux and return_counts)
        token_is_mask = (
            torch.cat((clean == mask_id, noisy == mask_id), dim=1)
            if want_counts and return_mask_counts else None
        )
        aux_losses = [] if return_aux else None
        layer_counts = [] if want_counts else None
        if self.use_time_conditioning:
            # Fixed-width tails retain visible MASK keys, but only real tokens count in t.
            fraction = supervised.sum(-1) / real.sum(-1).clamp_min(1)
            times = torch.cat((fraction.new_zeros(1), fraction.flatten())).to(x.dtype)
            mods = self.time_mod_proj(self.time_mlp(times[:, None])).view(-1, self.n_layers, 4, self.d_model)
            for i, block in enumerate(self.blocks):
                history = mods[:1, i].expand(batch, count, -1, -1)
                active = mods[1:, i].reshape(batch, count, 4, self.d_model)
                layer = torch.cat((history, active), dim=1).unsqueeze(2)
                blk_out = block(
                    x, cos, sin, *layer.unbind(3),
                    block_mask=attention, flex_block_mask=flex_block_mask,
                    return_aux_loss=return_aux, return_counts=want_counts,
                    token_is_mask=token_is_mask,
                )
                if want_counts:
                    x, layer_aux, counts = blk_out
                    if layer_aux is not None:
                        aux_losses.append(layer_aux)
                    if counts is not None:
                        layer_counts.append(counts)
                elif return_aux:
                    x, layer_aux = blk_out
                    if layer_aux is not None:
                        aux_losses.append(layer_aux)
                else:
                    x = blk_out
        else:
            for block in self.blocks:
                blk_out = block(
                    x, cos, sin,
                    block_mask=attention, flex_block_mask=flex_block_mask,
                    return_aux_loss=return_aux, return_counts=want_counts,
                    token_is_mask=token_is_mask,
                )
                if want_counts:
                    x, layer_aux, counts = blk_out
                    if layer_aux is not None:
                        aux_losses.append(layer_aux)
                    if counts is not None:
                        layer_counts.append(counts)
                elif return_aux:
                    x, layer_aux = blk_out
                    if layer_aux is not None:
                        aux_losses.append(layer_aux)
                else:
                    x = blk_out

        indices = pred.nonzero(as_tuple=True)
        hidden = self.norm_f(x[:, count:].flatten(1, 2)[indices])
        aux_loss = torch.stack(aux_losses).mean() if aux_losses else None
        expert_counts = torch.stack(layer_counts) if layer_counts else None
        return hidden, targets[indices], aux_loss, expert_counts

    def _project(self, targets, doc_ids=None, pred=None):
        hidden, labels, _, _ = self._project_hidden(targets, doc_ids, pred)
        return self.lm_head(hidden), labels

    def _chunked_ce_loss(self, hidden, labels, token_divisors=None, *, loss_chunk_tokens=None):
        n_tokens = labels.numel()
        if n_tokens == 0:
            return self.lm_head(hidden[:0]).sum().float() * 0.0
        if loss_chunk_tokens is not None:
            if type(loss_chunk_tokens) is not int or loss_chunk_tokens < 1:
                raise ValueError("loss_chunk_tokens must be a positive integer")
            if loss_chunk_tokens < n_tokens:
                def chunk_loss(h_c, l_c, d_c):
                    per = F.cross_entropy(self.lm_head(h_c).float(), l_c, reduction="none")
                    return (per / d_c).sum() if d_c is not None else per.sum()

                loss_sum = hidden.new_zeros((), dtype=torch.float32)
                use_ckpt = torch.is_grad_enabled()
                for start in range(0, n_tokens, loss_chunk_tokens):
                    end = min(start + loss_chunk_tokens, n_tokens)
                    h_c = hidden[start:end]
                    l_c = labels[start:end]
                    d_c = None if token_divisors is None else token_divisors[start:end]
                    if use_ckpt:
                        loss_sum = loss_sum + cp.checkpoint(chunk_loss, h_c, l_c, d_c, use_reentrant=False)
                    else:
                        loss_sum = loss_sum + chunk_loss(h_c, l_c, d_c)
                return loss_sum
        logits = self.lm_head(hidden)
        if token_divisors is None:
            return F.cross_entropy(logits.float(), labels, reduction="sum")
        return (F.cross_entropy(logits.float(), labels, reduction="none") / token_divisors).sum()

    def packed_logits(self, targets, doc_ids=None, pred=None):
        """Return raw supervised logits [N, vocab_size] in targets[pred] order."""
        return self._project(targets, doc_ids, pred)[0]

    def forward(self, targets, doc_ids=None, pred=None, *, loss_chunk_tokens=None,
                return_aux=False, return_counts=False, return_mask_counts=False):
        """Return FP32 loss sum: token CE sum (V4) or per-block mean CE sum (V5/V6 1/t ELBO).

        When return_aux=True, returns (ce_loss, aux_loss) or (ce_loss, aux_loss, expert_counts)
        if return_counts=True.
        """
        if return_counts and not return_aux:
            raise ValueError("return_counts requires return_aux=True")
        if return_mask_counts and not return_counts:
            raise ValueError("return_mask_counts requires return_counts=True")
        doc_ids, pred = _resolve_inputs(doc_ids, pred)
        hidden, labels, aux_loss, expert_counts = self._project_hidden(
            targets, doc_ids, pred, return_aux=return_aux,
            return_counts=return_counts, return_mask_counts=return_mask_counts,
        )
        if self.loss_weighting == "token_sum":
            token_divisors = None
        else:
            supervised = pred.reshape(targets.size(0), -1, self.block_size)
            counts = supervised.sum(dim=-1, keepdim=True).expand_as(supervised)[supervised]
            token_divisors = counts.float()
        ce_loss = self._chunked_ce_loss(hidden, labels, token_divisors, loss_chunk_tokens=loss_chunk_tokens)
        if return_aux and return_counts:
            return ce_loss, aux_loss, expert_counts
        if return_aux:
            return ce_loss, aux_loss
        return ce_loss
