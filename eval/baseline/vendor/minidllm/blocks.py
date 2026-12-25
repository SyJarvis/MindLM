"""Build and collate masked-block examples and compute their diffusion loss."""

import torch
import torch.nn.functional as F


def build_block_sample(ids, prefix_len, block_size, mask_positions, mask_id, *, allow_empty_prefix=False):
    """Return (masked_ids, targets, pred_mask, time, valid_length).

    Positions are zero-based offsets within the current block. Tensor outputs
    have batch size one; time is the masked fraction of that block.
    """
    if ids.ndim != 1 or ids.dtype != torch.long or ids.numel() < 4:
        raise ValueError("ids must be a 1D long tensor with at least 4 tokens")
    if not (0 if allow_empty_prefix else 1) <= prefix_len < ids.numel() or block_size < 1:
        raise ValueError("prefix_len must leave a block and block_size must be positive")
    block_len = min(block_size, ids.numel() - prefix_len)
    positions = list(mask_positions)
    if not positions or len(set(positions)) != len(positions) or any(
        not isinstance(pos, int) or not 0 <= pos < block_len for pos in positions
    ):
        raise ValueError("mask_positions must be unique offsets within the current block")

    valid_length = prefix_len + block_len
    targets = ids[:valid_length].clone().unsqueeze(0)
    masked_ids = targets.clone()
    pred_mask = torch.zeros_like(targets, dtype=torch.bool)
    pred_mask[0, [prefix_len + pos for pos in positions]] = True
    masked_ids[pred_mask] = mask_id
    time = torch.tensor([len(positions) / block_len], device=ids.device)
    return masked_ids, targets, pred_mask, time, valid_length


def collate_blocks(batch, mask_id):
    length = max(item[4] for item in batch)
    inputs = torch.full((len(batch), length), mask_id, dtype=torch.long)
    targets = torch.full_like(inputs, mask_id)
    pred = torch.zeros_like(inputs, dtype=torch.bool)
    valid = torch.zeros_like(pred)
    times = torch.empty(len(batch), dtype=torch.float32)
    fields = len(batch[0])
    block_ids = torch.zeros_like(inputs) if fields == 6 else None
    for i, item in enumerate(batch):
        if len(item) != fields or fields not in (5, 6):
            raise ValueError("inconsistent block sample layout")
        masked, target, mask, t, n = item[:5]
        inputs[i, :n] = masked[0]
        targets[i, :n] = target[0]
        pred[i, :n] = mask[0]
        valid[i, :n] = True
        times[i] = t[0]
        if block_ids is not None:
            block_ids[i, :n] = item[5]
    batch_tensors = (inputs, targets, pred, times, valid)
    return batch_tensors if block_ids is None else (*batch_tensors, block_ids)


def _mean_ce_by_window(logits, targets, positions):
    per_token = F.cross_entropy(logits[positions], targets[positions], reduction="none")
    rows = positions.nonzero(as_tuple=True)[0]
    sums = per_token.new_zeros(targets.size(0)).index_add(0, rows, per_token)
    return sums / positions.sum(dim=1).clamp_min(1)


def block_reconstruction(model, batch, device):
    """Return per-window masked CE and its raw logits, labels and supervision mask."""
    inputs, targets, pred, times, valid = (x.to(device) for x in batch[:5])
    attention = {"key_valid": valid}
    if len(batch) == 6:
        attention["block_ids"] = batch[5].to(device)
    logits = model(inputs, times, **attention)
    return _mean_ce_by_window(logits, targets, pred), logits, targets, pred


def block_loss(model, batch, device):
    losses, _, _, _ = block_reconstruction(model, batch, device)
    return losses.mean()
