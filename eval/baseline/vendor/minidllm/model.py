"""MiniDLLM v2 — 增强版 LLaDA 风格离散掩码扩散语言模型 (Masked Diffusion Language Model).

相比 v1 的核心架构升级 (参考 docs/思考.md 与 docs/MODEL_COMPARISON.md):
1. 部分旋转位置编码 (Partial RoPE):
   - 替代原有的固定/可学习绝对位置嵌入 (Absolute Position Embedding)。
   - 支持外推与相对位置感知，支持配置 rope_theta (例如默认 10000.0 或长文本 1e6)。
   - 默认旋转每头前 50% 维度，剩余维度原样保留。
2. 原生高效双向自注意力 (Efficient Bidirectional SDPA):
   - 采用 PyTorch 原生 `F.scaled_dot_product_attention`，自动利用 FlashAttention /
     Memory-Efficient Attention 内核，大幅降低内存占用与加速注意力计算。
   - Q/K 分头后先做 RMSNorm，再应用 RoPE；显式块掩码控制可见范围。
3. 多层自适应时间调制 (Multi-layer Adaptive Time Conditioning / adaLN 风格):
   - 替代 v1 仅在 Layer 0 输入端单一加和 t_emb 的设计。
   - 使用时间 MLP 将时间标量 t 投影后，为每个 Transformer Block 提供细粒度的尺度与偏置
     调制参数 (scale & shift modulation)，使每一层都能感知当前的加噪/去噪难度。
4. 规范继承与一致性:
   - 保持 RMSNorm、SwiGLU 门控前馈网络，Embedding 与 LM Head 默认独立。
   - 保留预训练掩码逻辑 `mask_sequence` (0.9 有效长度截断与至少 2 个 token 的边界检查)
     以及基于掩码位置的交叉熵损失 `forward_loss`。
5. 增强型迭代精炼生成算法 (Iterative Refinement with Editing / Re-masking):
   - 渐进揭掩码 (Progressive unmasking)，支持采样/贪心策略、温度调节 (temperature)。
   - 引入动态重掩码 / 编辑阈值 (editing_threshold / re-masking)：当已揭开位置的置信度低于
     指定阈值时，允许模型撤销决策重新掩盖，赋予扩散模型类似人类“下笔后修改”的纠错能力。
"""

import math
from numbers import Real
import os
import shutil
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

from .config import validate_moe_config


_DEFAULT_EDITING_THRESHOLD = object()
_COMPILED_FLEX_ROPE_ATTN = {}


def _can_use_flex_attention(device: torch.device, dropout_p: float = 0.0) -> bool:
    """Return True when CUDA flex_attention can be compiled safely with inductor."""
    if device.type != "cuda" or dropout_p != 0.0:
        return False
    cc = os.environ.get("CC")
    if not ((cc and shutil.which(cc)) or shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")):
        return False
    try:
        from torch.nn.attention.flex_attention import flex_attention  # noqa: F401
    except Exception:
        return False
    return True


def _get_compiled_flex_rope_attn(enable_gqa: bool):
    """Return a lazily compiled static-BlockMask flex_attention kernel."""
    key = bool(enable_gqa)
    fn = _COMPILED_FLEX_ROPE_ATTN.get(key)
    if fn is None:
        from torch.nn.attention.flex_attention import flex_attention

        def _run(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_mask):
            return flex_attention(q, k, v, block_mask=block_mask, enable_gqa=key)

        fn = torch.compile(_run)
        _COMPILED_FLEX_ROPE_ATTN[key] = fn
    return fn


# ==============================================================================
# 1. 基础规范化与门控前馈网络模块 (RMSNorm & SwiGLU)
# ==============================================================================

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (RMSNorm).

    计算公式:
        y = (x / RMS(x)) * weight
        RMS(x) = sqrt(mean(x^2) + eps)
    张量形状变换:
        输入 x: (*, dim)
        输出 y: (*, dim)
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x.pow(2).mean(-1, keepdim=True) 计算最后一个维度的均方根
        norm_x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm_x * self.weight


class SwiGLU(nn.Module):
    """SwiGLU (Swish-Gated Linear Unit) 前馈网络.

    计算公式:
        FFN(x) = (SiLU(x @ W_gate) * (x @ W_up)) @ W_down
    张量形状变换:
        输入 x: (B, L, dim)
        中间态: (B, L, hidden_dim)
        输出: (B, L, dim)
    """
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate = nn.Linear(dim, hidden_dim, bias=False)
        self.up = nn.Linear(dim, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MoEGate(nn.Module):
    """FP32 Softmax 路由器与可微序列级负载均衡损失（对齐 MindLM MoEGate）。"""

    def __init__(
        self,
        dim: int,
        n_routed_experts: int,
        top_k: int,
        aux_loss_alpha: float = 0.001,
        seq_aux: bool = True,
        norm_topk_prob: bool = True,
        routed_scaling_factor: float = 1.0,
    ):
        super().__init__()
        self.dim = dim
        self.n_routed_experts = n_routed_experts
        self.top_k = top_k
        self.alpha = aux_loss_alpha
        self.seq_aux = seq_aux
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor
        self.weight = nn.Parameter(torch.empty(n_routed_experts, dim))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        return_counts: bool = False,
        token_is_mask: Optional[torch.Tensor] = None,
    ):
        bsz = hidden_states.size(0)
        flat = hidden_states.reshape(-1, self.dim)
        total_tokens = flat.size(0)
        seq_len = total_tokens // max(bsz, 1)
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            logits = F.linear(flat.float(), self.weight.float())
            scores = logits.softmax(dim=-1)
            topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
            if self.norm_topk_prob:
                topk_weight = topk_weight / topk_weight.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            topk_weight = topk_weight * self.routed_scaling_factor

            aux_loss = None
            expert_counts = None
            if self.training and self.alpha > 0 and total_tokens > 0:
                if self.seq_aux:
                    seq_counts = scores.new_zeros(bsz, self.n_routed_experts)
                    seq_counts.scatter_add_(
                        1,
                        topk_idx.reshape(bsz, -1),
                        scores.new_ones(bsz, seq_len * self.top_k),
                    )
                    frequencies = seq_counts / (seq_len * self.top_k / self.n_routed_experts)
                    probabilities = scores.reshape(bsz, seq_len, -1).mean(dim=1)
                    aux_loss = (frequencies * probabilities).sum(dim=1).mean() * self.alpha
                    if return_counts:
                        expert_counts = seq_counts.sum(dim=0).detach()
                else:
                    flat_counts = scores.new_zeros(self.n_routed_experts)
                    flat_counts.scatter_add_(
                        0,
                        topk_idx.reshape(-1),
                        scores.new_ones(topk_idx.numel()),
                    )
                    frequencies = flat_counts * (self.n_routed_experts / topk_idx.numel())
                    aux_loss = (frequencies * scores.mean(dim=0)).sum() * self.alpha
                    if return_counts:
                        expert_counts = flat_counts.detach()
            elif return_counts:
                flat_counts = scores.new_zeros(self.n_routed_experts)
                if topk_idx.numel() > 0:
                    flat_counts.scatter_add_(
                        0,
                        topk_idx.reshape(-1),
                        scores.new_ones(topk_idx.numel()),
                    )
                expert_counts = flat_counts.detach()
            if return_counts and token_is_mask is not None:
                mask_counts = scores.new_zeros(self.n_routed_experts)
                if topk_idx.numel() > 0:
                    mask_weights = (
                        token_is_mask.reshape(-1, 1)
                        .expand(-1, self.top_k)
                        .to(dtype=scores.dtype)
                        .reshape(-1)
                    )
                    mask_counts.scatter_add_(0, topk_idx.reshape(-1), mask_weights)
                expert_counts = torch.stack((expert_counts, mask_counts.detach()), dim=0)
        if return_counts:
            return topk_idx, topk_weight, aux_loss, expert_counts
        return topk_idx, topk_weight, aux_loss


class MoEFeedForward(nn.Module):
    """Dropless SwiGLU MoE：每层 2 个融合 3D 专家参数 + CUDA grouped_mm 加速与等价参考回退。"""

    def __init__(
        self,
        dim: int,
        n_routed_experts: int,
        num_experts_per_tok: int,
        moe_intermediate_size: int,
        n_shared_experts: int = 1,
        shared_expert_intermediate_size: int = 0,
        aux_loss_alpha: float = 0.001,
        seq_aux: bool = True,
        norm_topk_prob: bool = True,
        routed_scaling_factor: float = 1.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.n_routed_experts = n_routed_experts
        self.top_k = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.n_shared_experts = n_shared_experts
        self.dropout = dropout

        self.gate = MoEGate(
            dim=dim,
            n_routed_experts=n_routed_experts,
            top_k=num_experts_per_tok,
            aux_loss_alpha=aux_loss_alpha,
            seq_aux=seq_aux,
            norm_topk_prob=norm_topk_prob,
            routed_scaling_factor=routed_scaling_factor,
        )
        # 每层路由专家融合为 2 个连续 3D 参数，零拷贝接入 torch._grouped_mm 与 FSDP2。
        self.gate_up_weight = nn.Parameter(torch.empty(n_routed_experts, 2 * moe_intermediate_size, dim))
        self.down_weight = nn.Parameter(torch.empty(n_routed_experts, dim, moe_intermediate_size))
        bound_in = 1.0 / math.sqrt(dim)
        bound_hidden = 1.0 / math.sqrt(moe_intermediate_size)
        nn.init.uniform_(self.gate_up_weight, -bound_in, bound_in)
        nn.init.uniform_(self.down_weight, -bound_hidden, bound_hidden)

        self.shared_expert = (
            SwiGLU(dim, shared_expert_intermediate_size) if n_shared_experts else None
        )

    def _can_use_grouped_mm(self, x: torch.Tensor) -> bool:
        if not x.is_cuda or not hasattr(torch, "_grouped_mm"):
            return False
        if self.dropout != 0.0 or x.numel() == 0:
            return False
        # H100 CUTLASS BF16 grouped_mm requires 16-byte (8-element) inner-dimension alignment.
        if (self.dim % 8) != 0 or (self.moe_intermediate_size % 8) != 0:
            return False
        if x.dtype == torch.bfloat16:
            return True
        return torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16

    def _sorted_dispatch(self, topk_idx: torch.Tensor):
        routes = topk_idx.reshape(-1)
        order = torch.argsort(routes.to(torch.int32), stable=False)
        counts = torch.zeros(self.n_routed_experts, device=topk_idx.device, dtype=torch.int32)
        counts.scatter_add_(
            0,
            routes.to(torch.int64),
            torch.ones(routes.numel(), device=topk_idx.device, dtype=torch.int32),
        )
        offs = counts.cumsum(0, dtype=torch.int32)
        tokens = order // topk_idx.shape[-1]
        return order, counts, offs, tokens

    def _forward_grouped_mm(
        self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weight: torch.Tensor
    ) -> torch.Tensor:
        flat_x = x.reshape(-1, self.dim)
        order, _, offs, tokens = self._sorted_dispatch(topk_idx)
        grouped_x = flat_x[tokens].to(torch.bfloat16)

        w_gate_up = self.gate_up_weight.to(torch.bfloat16)
        w_down = self.down_weight.to(torch.bfloat16)
        gate_up = torch._grouped_mm(grouped_x, w_gate_up.transpose(1, 2), offs=offs)
        gate, up = gate_up.chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        grouped_y = torch._grouped_mm(hidden, w_down.transpose(1, 2), offs=offs)

        weights = topk_weight.reshape(-1)[order].unsqueeze(-1)
        output = torch.zeros(flat_x.shape, device=x.device, dtype=torch.float32)
        output.index_add_(0, tokens, grouped_y.float() * weights)
        return output.reshape_as(x).to(x.dtype)

    def _forward_sorted_reference(
        self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weight: torch.Tensor
    ) -> torch.Tensor:
        """与 _forward_grouped_mm 共用排序/偏移分派的纯 PyTorch 参考实现（支持 CPU 校验）。"""
        flat_x = x.reshape(-1, self.dim)
        order, counts, offs, tokens = self._sorted_dispatch(topk_idx)
        grouped_x = flat_x[tokens]
        acc_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        grouped_y = torch.empty(grouped_x.shape, device=x.device, dtype=acc_dtype)
        start = 0
        for idx, count in enumerate(counts.tolist()):
            if count == 0:
                continue
            end = start + count
            gu = F.linear(grouped_x[start:end], self.gate_up_weight[idx])
            g, u = gu.chunk(2, dim=-1)
            h = F.silu(g) * u
            grouped_y[start:end] = F.linear(h, self.down_weight[idx]).to(acc_dtype)
            start = end
        weights = topk_weight.reshape(-1)[order].to(acc_dtype).unsqueeze(-1)
        output = torch.zeros(flat_x.shape, device=x.device, dtype=acc_dtype)
        output.index_add_(0, tokens, grouped_y * weights)
        return output.reshape_as(x).to(x.dtype)

    def _forward_reference(
        self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weight: torch.Tensor
    ) -> torch.Tensor:
        flat_x = x.reshape(-1, self.dim)
        acc_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        output = torch.zeros(flat_x.shape, device=x.device, dtype=acc_dtype)
        for idx in range(self.n_routed_experts):
            token_indices, slots = torch.where(topk_idx == idx)
            if token_indices.numel() == 0:
                continue
            gu = F.linear(flat_x[token_indices], self.gate_up_weight[idx])
            g, u = gu.chunk(2, dim=-1)
            h = F.silu(g) * u
            expert_out = F.linear(h, self.down_weight[idx]).to(acc_dtype)
            weights = topk_weight[token_indices, slots].to(acc_dtype)
            output.index_add_(0, token_indices, expert_out * weights.unsqueeze(-1))
        return output.reshape_as(x).to(x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_counts: bool = False,
        token_is_mask: Optional[torch.Tensor] = None,
    ):
        if return_counts:
            topk_idx, topk_weight, aux_loss, counts = self.gate(
                x, return_counts=True, token_is_mask=token_is_mask,
            )
        else:
            topk_idx, topk_weight, aux_loss = self.gate(x)
            counts = None
        if x.numel() == 0:
            output = torch.zeros_like(x)
        elif self._can_use_grouped_mm(x):
            output = self._forward_grouped_mm(x, topk_idx, topk_weight)
        else:
            output = self._forward_reference(x, topk_idx, topk_weight)
        if self.shared_expert is not None:
            output = output + self.shared_expert(x).to(x.dtype)
        if return_counts:
            return output, aux_loss, counts
        return output, aux_loss


# ==============================================================================
# 2. 旋转位置编码 (Rotary Position Embedding, RoPE)
# ==============================================================================

def precompute_rope_freqs_cis(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
    partial_rotary_factor: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """预先计算 RoPE 旋转位置编码所需的 cos 与 sin 缓存表.

    数学原理:
        theta_i = theta^(-2(i-1)/D), i in [1, D/2]
        m = 0, 1, ..., max_seq_len - 1
        freqs_{m, i} = m * theta_i
    参数:
        head_dim: 每个注意力头的完整维度
        max_seq_len: 支持的最大序列长度 L
        theta: 基频底数 (默认 10000.0, 扩大可扩展长文本上下文)
        device: 计算设备
        partial_rotary_factor: 参与旋转的前缀比例，旋转维度 D 必须为正偶数
    返回:
        cos: 形状为 (max_seq_len, rotary_dim // 2)
        sin: 形状为 (max_seq_len, rotary_dim // 2)
    """
    if not math.isfinite(partial_rotary_factor) or not 0 < partial_rotary_factor <= 1:
        raise ValueError("partial_rotary_factor must be finite and in (0, 1]")
    rotary_dim = int(head_dim * partial_rotary_factor)
    if rotary_dim <= 0 or rotary_dim % 2:
        raise ValueError("partial_rotary_factor must produce a positive even rotary_dim")
    dim_indices = torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device)
    freqs = 1.0 / (theta ** (dim_indices / rotary_dim))
    # 生成时间序列步长 t: (max_seq_len,)
    t = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    # 外积得到位置角度表: (max_seq_len, rotary_dim // 2)
    freqs = torch.outer(t, freqs)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """对 Query 或 Key 施加二维复数平面旋转嵌入 (RoPE).

    张量形状变换:
        x: (B, num_heads, L, head_dim)
        cos, sin: (L, rotary_dim // 2) 或逐行指定文档位置的 (B, L, rotary_dim // 2)
    计算方式:
        将前 rotary_dim 维切分为相邻配对分量，剩余维度原样保留
        旋转变换矩阵为 [[cos, -sin], [sin, cos]]:
            x1_rot = x1 * cos - x2 * sin
            x2_rot = x1 * sin + x2 * cos
        随后重新交错合并为 (B, num_heads, L, head_dim)
    """
    B, H, L, D = x.shape
    rotary_dim = cos.shape[-1] * 2
    if (cos.shape != sin.shape or cos.ndim not in (2, 3) or cos.shape[-2] < L
            or (cos.ndim == 3 and cos.shape[0] != B)
            or not 0 < rotary_dim <= D):
        raise ValueError("RoPE cache must cover the sequence and fit the head dimension")
    # 共享位置表或每行独立位置表均广播到所有注意力头。
    cos = cos[..., :L, :].reshape(-1, 1, L, rotary_dim // 2).to(dtype=x.dtype, device=x.device)
    sin = sin[..., :L, :].reshape(-1, 1, L, rotary_dim // 2).to(dtype=x.dtype, device=x.device)

    # 交错切片: 偶数与奇数索引
    x1 = x[..., :rotary_dim:2]
    x2 = x[..., 1:rotary_dim:2]

    # 旋转计算
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos

    rotated = torch.stack([out1, out2], dim=-1).flatten(-2)
    return torch.cat((rotated, x[..., rotary_dim:]), dim=-1)


# ==============================================================================
# 3. 原生高效双向自注意力机制 (SDPA Attention)
# ==============================================================================

class Attention(nn.Module):
    """基于 PyTorch 原生 scaled_dot_product_attention (SDPA) 的双向多头自注意力.

    设计特点:
    - 分头后的 Q/K RMSNorm 与 Partial RoPE。
    - 通过显式 attention mask 支持块间单向、块内双向注意力。
    - 原生 F.scaled_dot_product_attention 会在 CUDA 上自动启用 FlashAttention-2 /
      Memory-Efficient Attention，极大优化显存与吞吐量。
    """
    def __init__(self, dim: int, n_heads: int, head_dim: int, dropout: float = 0.0,
                 use_qk_norm: bool = True, norm_eps: float = 1e-6, n_kv_heads: Optional[int] = None):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        if type(self.n_kv_heads) is not int or self.n_kv_heads < 1 or n_heads % self.n_kv_heads:
            raise ValueError("n_kv_heads must be a positive divisor of n_heads")
        self.head_dim = head_dim
        self.dropout = dropout
        # 融合投影 Q, K, V
        self.qkv = nn.Linear(dim, (n_heads + 2 * self.n_kv_heads) * head_dim, bias=False)
        self.q_norm = RMSNorm(head_dim, eps=norm_eps) if use_qk_norm else nn.Identity()
        self.k_norm = RMSNorm(head_dim, eps=norm_eps) if use_qk_norm else nn.Identity()
        # 输出线性层
        self.o = nn.Linear(n_heads * head_dim, dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_valid: Optional[torch.Tensor] = None,
        block_mask: Optional[torch.Tensor] = None,
        flex_block_mask=None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ):
        """前向传播:
        输入:
            x: (B, L, dim)
            cos, sin: (max_seq_len, rotary_dim // 2)
            flex_block_mask: 可选 CUDA flex_attention 静态 BlockMask（双流块因果加速）
            past_kv: 可选前序冻结块缓存 (k_past, v_past)，各为 (B, n_kv_heads, P, head_dim)
            use_cache: True 时同时返回更新后的 (k_cache, v_cache)
        输出:
            out: (B, L, dim)，或 use_cache=True 时返回 (out, (k_cache, v_cache))
        """
        B, L, _ = x.shape
        if past_kv is not None:
            if (not isinstance(past_kv, tuple) or len(past_kv) != 2
                    or past_kv[0].ndim != 4 or past_kv[1].ndim != 4
                    or past_kv[0].shape != past_kv[1].shape
                    or past_kv[0].shape[0] != B
                    or past_kv[0].shape[1] != self.n_kv_heads
                    or past_kv[0].shape[3] != self.head_dim):
                raise ValueError("past_kv must be a (k, v) tuple of shape (B, n_kv_heads, P, head_dim)")
            if flex_block_mask is not None:
                raise ValueError("past_kv cannot be combined with flex_block_mask")
        if key_valid is not None:
            if not isinstance(key_valid, torch.Tensor) or key_valid.shape != (B, L) or key_valid.dtype != torch.bool:
                raise ValueError("key_valid must be a bool tensor of shape (B, L)")
            if not key_valid.any(dim=1).all():
                raise ValueError("key_valid requires at least one true key per row")

        # 1. 投影 QKV 并拆分各注意力头
        sizes = (self.n_heads, self.n_kv_heads, self.n_kv_heads)
        q, k, v = self.qkv(x).view(B, L, sum(sizes), self.head_dim).split(sizes, dim=2)

        # 变换为标准多头格式: (B, n_heads, L, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # 2. 逐头 Q/K RMSNorm 使用 FP32 统计，再旋转前缀维度；V 保持不变。
        repeats = self.n_heads // self.n_kv_heads
        # MindLM GQA 在 FP32 旋转后才扩展 KV 头，旧 MHA 保留原旋转精度。
        rotary_dtype = torch.float32 if repeats > 1 else q.dtype
        q = apply_rotary_emb(self.q_norm(q.float()).to(rotary_dtype), cos, sin).to(v.dtype)
        k = apply_rotary_emb(self.k_norm(k.float()).to(rotary_dtype), cos, sin).to(v.dtype)
        if past_kv is not None:
            k_cache = torch.cat((past_kv[0], k), dim=2)
            v_cache = torch.cat((past_kv[1], v), dim=2)
        else:
            k_cache, v_cache = k, v
        present_kv = (k_cache, v_cache) if use_cache else None

        # 3. 静态 BlockMask flex_attention（CUDA 无 dropout）或 PyTorch 原生 SDPA
        attn_drop = self.dropout if self.training else 0.0
        if flex_block_mask is not None and _can_use_flex_attention(x.device, attn_drop):
            out = _get_compiled_flex_rope_attn(enable_gqa=(repeats > 1))(
                q, k_cache, v_cache, flex_block_mask,
            )
        else:
            if repeats > 1:
                k_attn = k_cache.repeat_interleave(repeats, dim=1)
                v_attn = v_cache.repeat_interleave(repeats, dim=1)
            else:
                k_attn, v_attn = k_cache, v_cache
            attn_mask = block_mask if block_mask is not None else (
                key_valid[:, None, None, :] if key_valid is not None else None
            )
            out = F.scaled_dot_product_attention(
                q, k_attn, v_attn,
                attn_mask=attn_mask,
                dropout_p=attn_drop,
                is_causal=False,
            )  # 形状: (B, n_heads, L, head_dim)

        # 4. 拼接多头并经由输出线性层投回原始隐藏维度
        out = self.o(out.transpose(1, 2).reshape(B, L, self.n_heads * self.head_dim))
        return (out, present_kv) if use_cache else out


# ==============================================================================
# 4. 多层自适应时间调制 Transformer 块 (adaLN-style Block)
# ==============================================================================

class Block(nn.Module):
    """带自适应时间条件调制的 Transformer Block (adaLN / Scale & Shift Modulation).

    结构流程:
        1. Attention 子层:
           - 先将归一化后的隐状态通过时间调制参数进行缩放和平移:
             x_norm = norm1(x) * (1 + scale_attn) + shift_attn
           - 经过注意力计算后加回主干残差: x = x + Attention(x_norm)
        2. FFN (SwiGLU) 子层:
           - 同样通过时间调制参数进行缩放和平移:
             x_norm = norm2(x) * (1 + scale_ffn) + shift_ffn
           - 经过 SwiGLU 计算后加回主干残差: x = x + SwiGLU(x_norm)

    调制参数来源:
        由 MiniDLLM 的全局时间模块对每个 block 独立投影输出 (scale_attn, shift_attn, scale_ffn, shift_ffn)。
    """
    def __init__(
        self,
        dim: int,
        n_heads: int,
        head_dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
        use_qk_norm: bool = True,
        norm_eps: float = 1e-6,
        n_kv_heads: Optional[int] = None,
        moe_config: Optional[dict] = None,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.norm1 = RMSNorm(dim, eps=norm_eps)
        self.attn = Attention(dim, n_heads, head_dim, dropout=dropout,
                              use_qk_norm=use_qk_norm, norm_eps=norm_eps, n_kv_heads=n_kv_heads)
        self.norm2 = RMSNorm(dim, eps=norm_eps)
        self.use_moe = moe_config is not None
        self.ffn = (
            MoEFeedForward(dim=dim, dropout=dropout, **moe_config)
            if self.use_moe
            else SwiGLU(dim, hidden_dim)
        )
        self.dropout = nn.Dropout(dropout)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self._compiled_block_forward = None
        self._compiled_input_shape = None

    def _block_forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        scale_attn: Optional[torch.Tensor] = None,
        shift_attn: Optional[torch.Tensor] = None,
        scale_ffn: Optional[torch.Tensor] = None,
        shift_ffn: Optional[torch.Tensor] = None,
        key_valid: Optional[torch.Tensor] = None,
        block_mask: Optional[torch.Tensor] = None,
        flex_block_mask=None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        return_aux_loss: bool = False,
        return_counts: bool = False,
        token_is_mask: Optional[torch.Tensor] = None,
    ):
        # --- 1. Attention 模块 (可选 adaLN 调制) ---
        normed_attn = self.norm1(x)
        if scale_attn is not None:
            normed_attn = normed_attn * (1.0 + scale_attn) + shift_attn
        # 打包训练保留 (B, blocks, tokens, dim) 以广播块级时间调制，仅在注意力内展平。
        attn_result = self.attn(
            normed_attn.flatten(1, -2), cos, sin,
            key_valid=key_valid, block_mask=block_mask,
            flex_block_mask=flex_block_mask,
            past_kv=past_kv, use_cache=use_cache,
        )
        if use_cache:
            attn_out, present_kv = attn_result
        else:
            attn_out, present_kv = attn_result, None
        x = x + self.dropout(attn_out.reshape_as(x))

        # --- 2. FFN (SwiGLU / MoE) 模块 (可选 adaLN 调制) ---
        normed_ffn = self.norm2(x)
        if scale_ffn is not None:
            normed_ffn = normed_ffn * (1.0 + scale_ffn) + shift_ffn
        aux_loss = None
        counts = None
        if self.use_moe:
            if return_counts:
                ffn_out, aux_loss, counts = self.ffn(
                    normed_ffn, return_counts=True, token_is_mask=token_is_mask,
                )
            else:
                ffn_out, aux_loss = self.ffn(normed_ffn)
        else:
            ffn_out = self.ffn(normed_ffn)
        x = x + self.dropout(ffn_out)

        if use_cache:
            return x, present_kv
        if return_aux_loss and return_counts:
            return x, aux_loss, counts
        if return_aux_loss:
            return x, aux_loss
        return x

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        scale_attn: Optional[torch.Tensor] = None,
        shift_attn: Optional[torch.Tensor] = None,
        scale_ffn: Optional[torch.Tensor] = None,
        shift_ffn: Optional[torch.Tensor] = None,
        key_valid: Optional[torch.Tensor] = None,
        block_mask: Optional[torch.Tensor] = None,
        flex_block_mask=None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        return_aux_loss: bool = False,
        return_counts: bool = False,
        token_is_mask: Optional[torch.Tensor] = None,
    ):
        """前向传播:
        输入:
            x: (B, L, dim) 或打包训练 (B, 2C, block_size, dim)
            cos, sin: (max_seq_len, rotary_dim // 2) RoPE 位置表
            scale_attn, shift_attn: 可选 (B, 1, dim) 时间条件缩放与偏置 (Attention 前)
            scale_ffn, shift_ffn: 可选 (B, 1, dim) 时间条件缩放与偏置 (FFN 前)
        返回:
            默认返回 x；use_cache=True 时返回 (x, present_kv)；
            return_aux_loss=True 时返回 (x, aux_loss) 或 (x, aux_loss, counts)。
        """
        block_fn = self._block_forward
        if (
            self._compiled_block_forward is not None
            and self.training
            and past_kv is None
            and not use_cache
            and (self._compiled_input_shape is None or tuple(x.shape[:-1]) == self._compiled_input_shape)
        ):
            block_fn = self._compiled_block_forward
        if (
            self.training
            and self.gradient_checkpointing
            and torch.is_grad_enabled()
            and past_kv is None
            and not use_cache
        ):
            return cp.checkpoint(
                block_fn,
                x, cos, sin,
                scale_attn, shift_attn, scale_ffn, shift_ffn,
                key_valid, block_mask, flex_block_mask,
                None, False, return_aux_loss, return_counts, token_is_mask,
                use_reentrant=False,
            )
        return block_fn(
            x, cos, sin,
            scale_attn, shift_attn, scale_ffn, shift_ffn,
            key_valid, block_mask, flex_block_mask,
            past_kv, use_cache, return_aux_loss, return_counts, token_is_mask,
        )


# ==============================================================================
# 5. MiniDLLM v2 模型主体
# ==============================================================================

class MiniDLLM(nn.Module):
    """MiniDLLM v2 — 小型高效离散掩码扩散语言模型.

    关键架构特点:
    - 词嵌入 (Token Embedding) 与输出头 (LM Head) 默认使用独立权重。
    - Q/K RMSNorm 后应用 Partial RoPE，默认旋转每头前 50% 维度。
    - 双向高效注意力 (Bidirectional SDPA)，充分发挥现代 GPU 硬件算力.
    - 每层独立的自适应时间调制 (Per-block adaLN modulation)，模型深度感知去噪阶段.
    - 保持掩码上限 0.9 与健壮边界保护，集成支持重掩码与编辑阈值的迭代生成能力.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.n_layers = config.n_layers
        self.partial_rotary_factor = getattr(config, "partial_rotary_factor", 0.5)
        self.block_time_mode = getattr(config, "block_time_mode", "global")
        if self.block_time_mode not in ("global", "clean_history"):
            raise ValueError("block_time_mode must be 'global' or 'clean_history'")
        self.use_time_conditioning = getattr(config, "use_time_conditioning", True)
        if type(self.use_time_conditioning) is not bool:
            raise ValueError("use_time_conditioning must be a bool")
        self.use_moe = bool(getattr(config, "use_moe", False))
        if self.use_moe:
            validate_moe_config(config)
        grad_ckpt = getattr(config, "gradient_checkpointing", "off")
        if grad_ckpt not in ("off", "all"):
            raise ValueError("gradient_checkpointing must be 'off' or 'all'")
        init_scheme = getattr(config, "init_scheme", "default")
        if init_scheme not in ("default", "mindlm"):
            raise ValueError("unsupported init_scheme")

        # 1. 词嵌入
        # MindLM 共享词表仅初始化一次，跳过 Embedding 的默认单位方差初始化。
        weight = torch.empty(config.vocab_size, config.d_model) if init_scheme == "mindlm" else None
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model, _weight=weight)

        # 2. RoPE 旋转位置编码缓存 (注册为 buffer，不参与梯度反传，自动适配 device)
        rope_theta = getattr(config, "rope_theta", 10000.0)
        cos, sin = precompute_rope_freqs_cis(
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=rope_theta,
            partial_rotary_factor=self.partial_rotary_factor,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # 3. 可选多层自适应时间条件生成网络 (Multi-layer Adaptive Time MLP)
        # V5 默认 use_time_conditioning=False（纯标准 LLM Transformer 主干，无 time_mlp / adaLN）
        if self.use_time_conditioning:
            time_hidden_dim = getattr(config, "time_hidden_dim", config.d_model)
            if type(time_hidden_dim) is not int or time_hidden_dim < 1:
                raise ValueError("time_hidden_dim must be a positive integer")
            self.time_mlp = nn.Sequential(
                nn.Linear(1, time_hidden_dim),
                nn.SiLU(),
                nn.Linear(time_hidden_dim, time_hidden_dim),
            )
            self.time_mod_proj = nn.Linear(time_hidden_dim, self.n_layers * 4 * self.d_model)

            # 初始化技巧: 将最后的调制投影层权重置零 (Zero-init)，
            # 使得初始状态下 scale=0, shift=0，模型等价于标准 Transformer，保障训练初期的稳定性。
            nn.init.zeros_(self.time_mod_proj.weight)
            nn.init.zeros_(self.time_mod_proj.bias)
        else:
            self.time_mlp = None
            self.time_mod_proj = None

        # 4. Transformer Block 堆叠（支持 Dense SwiGLU 与 Dropless MoE）
        ffn_hidden_dim = getattr(config, "ffn_hidden_dim", config.d_model * 4)
        first_k = getattr(config, "first_k_dense_replace", 0)
        moe_freq = getattr(config, "moe_layer_freq", 1)
        moe_kwargs = None
        if self.use_moe:
            moe_kwargs = dict(
                n_routed_experts=config.n_routed_experts,
                num_experts_per_tok=config.num_experts_per_tok,
                moe_intermediate_size=config.moe_intermediate_size,
                n_shared_experts=getattr(config, "n_shared_experts", 1),
                shared_expert_intermediate_size=getattr(config, "shared_expert_intermediate_size", 0),
                aux_loss_alpha=getattr(config, "aux_loss_alpha", 0.001),
                seq_aux=getattr(config, "seq_aux", True),
                norm_topk_prob=getattr(config, "norm_topk_prob", True),
                routed_scaling_factor=getattr(config, "routed_scaling_factor", 1.0),
            )
        blocks = []
        for layer_id in range(config.n_layers):
            layer_is_moe = (
                self.use_moe
                and layer_id >= first_k
                and (layer_id - first_k) % moe_freq == 0
            )
            blocks.append(Block(
                dim=config.d_model,
                n_heads=config.n_heads,
                n_kv_heads=getattr(config, "n_kv_heads", None),
                head_dim=config.head_dim,
                hidden_dim=ffn_hidden_dim,
                dropout=getattr(config, "dropout", 0.0),
                use_qk_norm=getattr(config, "use_qk_norm", True),
                norm_eps=getattr(config, "norm_eps", 1e-6),
                moe_config=moe_kwargs if layer_is_moe else None,
                gradient_checkpointing=(grad_ckpt == "all"),
            ))
        self.blocks = nn.ModuleList(blocks)

        # 5. 输出归一化与独立 LM Head
        norm_eps = getattr(config, "norm_eps", 1e-6)
        self.norm_f = RMSNorm(config.d_model, eps=norm_eps)
        tied = getattr(config, "tie_word_embeddings", False)
        head_device = "meta" if tied and init_scheme == "mindlm" else None
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False, device=head_device)
        if tied:
            self.lm_head.weight = self.token_emb.weight
        if init_scheme == "mindlm":
            nn.init.normal_(self.token_emb.weight, std=0.02)
            if not tied:
                nn.init.normal_(self.lm_head.weight, std=0.02)
            residual_std = 0.02 / math.sqrt(2 * self.n_layers)
            for block in self.blocks:
                if block.use_moe:
                    nn.init.normal_(block.attn.qkv.weight, std=0.02)
                    nn.init.normal_(block.ffn.gate.weight, std=0.02)
                    nn.init.normal_(block.ffn.gate_up_weight, std=0.02)
                    if block.ffn.shared_expert is not None:
                        nn.init.normal_(block.ffn.shared_expert.gate.weight, std=0.02)
                        nn.init.normal_(block.ffn.shared_expert.up.weight, std=0.02)
                    nn.init.normal_(block.attn.o.weight, std=residual_std)
                    nn.init.normal_(block.ffn.down_weight, std=residual_std)
                    if block.ffn.shared_expert is not None:
                        nn.init.normal_(block.ffn.shared_expert.down.weight, std=residual_std)
                else:
                    for layer in (block.attn.qkv, block.ffn.gate, block.ffn.up):
                        nn.init.normal_(layer.weight, std=0.02)
                    for layer in (block.attn.o, block.ffn.down):
                        nn.init.normal_(layer.weight, std=residual_std)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        """动态开关所有 Transformer Block 的激活检查点。"""
        flag = bool(enabled)
        for block in self.blocks:
            block.gradient_checkpointing = flag

    def _get_rope_cache(self, L: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取并按需动态扩展 RoPE 缓存表 (支持超出预设 max_seq_len 时的外推扩展)."""
        if L > self.rope_cos.size(0) or self.rope_cos.device != device:
            rope_theta = getattr(self.config, "rope_theta", 10000.0)
            target_len = max(L, self.rope_cos.size(0))
            cos, sin = precompute_rope_freqs_cis(
                head_dim=self.config.head_dim,
                max_seq_len=target_len,
                theta=rope_theta,
                device=device,
                partial_rotary_factor=self.partial_rotary_factor,
            )
            self.rope_cos = cos
            self.rope_sin = sin
        return self.rope_cos[:L], self.rope_sin[:L]

    def forward(
        self,
        input_ids: torch.Tensor,
        t: Optional[torch.Tensor] = None,
        key_valid: Optional[torch.Tensor] = None,
        block_ids: Optional[torch.Tensor] = None,
        *,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None,
        use_cache: bool = False,
        return_aux: bool = False,
    ):
        """模型前向传播:
        输入:
            input_ids: (B, L) 包含被掩码的 token id
            t: (B,) 掩码比例或连续时间标量，范围在 [0, 1]
            key_valid: 可选 (B, L) bool 张量，True 表示真实 token（包括 MASK token）
            block_ids: 可选 (L,) 或 (B, L) int64 张量，块间只允许访问当前及更早块，块内双向
            past_key_values: 可选每层冻结历史块 KV 缓存元组，长度等于 n_layers
            use_cache: True 时返回 (logits, present_key_values)
            return_aux: True 时返回 (logits, aux_loss)（不可与 use_cache 同时为 True）
        返回:
            logits: (B, L, vocab_size)，或按开关返回带缓存/辅助损失的元组
        """
        if use_cache and return_aux:
            raise ValueError("use_cache and return_aux cannot both be True")
        B, L = input_ids.shape
        device = input_ids.device
        past_len = 0
        if past_key_values is not None:
            if len(past_key_values) != self.n_layers:
                raise ValueError(f"past_key_values must have length {self.n_layers}")
            if key_valid is not None:
                raise ValueError("past_key_values cannot be combined with key_valid")
            if self.use_time_conditioning and self.block_time_mode != "clean_history":
                raise ValueError("past_key_values requires use_time_conditioning=False or block_time_mode='clean_history'")
            past_len = past_key_values[0][0].size(2) if self.n_layers else 0
        if key_valid is not None:
            if not isinstance(key_valid, torch.Tensor) or key_valid.shape != (B, L) or key_valid.dtype != torch.bool:
                raise ValueError("key_valid must be a bool tensor of shape (B, L)")
            if not key_valid.any(dim=1).all():
                raise ValueError("key_valid requires at least one true key per row")
        block_mask = None
        if block_ids is not None:
            if (not isinstance(block_ids, torch.Tensor) or block_ids.shape not in ((L,), (B, L))
                    or block_ids.dtype != torch.long or block_ids.device != device):
                raise ValueError("block_ids must be an int64 tensor of shape (L,) or (B, L) on input_ids.device")
            blocks = block_ids.unsqueeze(0) if block_ids.ndim == 1 else block_ids
            curr_mask = (blocks[:, :, None] >= blocks[:, None, :])[:, None, :, :]
            if past_len > 0:
                past_mask = torch.ones((blocks.size(0), 1, L, past_len), dtype=torch.bool, device=device)
                block_mask = torch.cat((past_mask, curr_mask), dim=-1)
            else:
                block_mask = curr_mask
            if key_valid is not None:
                block_mask = block_mask & key_valid[:, None, None, :]

        # 1. 词嵌入输入
        x = self.token_emb(input_ids)  # (B, L, d_model)

        # 2. 获取 RoPE 旋转位置编码 cos/sin 缓存
        cos, sin = self._get_rope_cache(past_len + L, device)
        if past_len > 0:
            cos, sin = cos[past_len:past_len + L], sin[past_len:past_len + L]

        # 3 & 4. 逐层 Transformer Block 计算（支持 Time-Free 或 adaLN 时间调制）
        present_kvs = [] if use_cache else None
        aux_losses = [] if return_aux else None
        if self.use_time_conditioning:
            if t is None:
                raise ValueError("t is required when use_time_conditioning=True")
            # Project each row's active time once; all finished blocks share t=0.
            times = t.reshape(B, 1).to(dtype=x.dtype)
            active_block = None
            if self.block_time_mode == "clean_history" and past_key_values is None:
                if block_ids is None:
                    raise ValueError("clean_history requires block_ids")
                valid_blocks = blocks if key_valid is None else blocks.masked_fill(
                    ~key_valid, torch.iinfo(blocks.dtype).min)
                active_block = blocks == valid_blocks.amax(dim=1, keepdim=True)
                if key_valid is not None:
                    active_block = active_block & key_valid
                times = torch.cat((times, times.new_zeros((1, 1))))
            time_mods = self.time_mod_proj(self.time_mlp(times)).view(-1, self.n_layers, 4, self.d_model)

            for l_idx, blk in enumerate(self.blocks):
                mods = time_mods[:B, l_idx].unsqueeze(1)
                if active_block is not None:
                    mods = torch.where(active_block[..., None, None], mods, time_mods[-1, l_idx])
                scale_attn, shift_attn, scale_ffn, shift_ffn = mods.unbind(dim=2)
                layer_past = None if past_key_values is None else past_key_values[l_idx]

                blk_out = blk(
                    x=x,
                    cos=cos,
                    sin=sin,
                    scale_attn=scale_attn,
                    shift_attn=shift_attn,
                    scale_ffn=scale_ffn,
                    shift_ffn=shift_ffn,
                    key_valid=key_valid,
                    block_mask=block_mask,
                    past_kv=layer_past,
                    use_cache=use_cache,
                    return_aux_loss=return_aux,
                )
                if use_cache:
                    x, present_kv = blk_out
                    present_kvs.append(present_kv)
                elif return_aux:
                    x, layer_aux = blk_out
                    if layer_aux is not None:
                        aux_losses.append(layer_aux)
                else:
                    x = blk_out
        else:
            for l_idx, blk in enumerate(self.blocks):
                layer_past = None if past_key_values is None else past_key_values[l_idx]
                blk_out = blk(
                    x=x,
                    cos=cos,
                    sin=sin,
                    key_valid=key_valid,
                    block_mask=block_mask,
                    past_kv=layer_past,
                    use_cache=use_cache,
                    return_aux_loss=return_aux,
                )
                if use_cache:
                    x, present_kv = blk_out
                    present_kvs.append(present_kv)
                elif return_aux:
                    x, layer_aux = blk_out
                    if layer_aux is not None:
                        aux_losses.append(layer_aux)
                else:
                    x = blk_out

        # 5. 输出归一化与 LM 预测头
        logits = self.lm_head(self.norm_f(x))
        if use_cache:
            return logits, tuple(present_kvs)
        if return_aux:
            aux_loss = torch.stack(aux_losses).mean() if aux_losses else None
            return logits, aux_loss
        return logits

    def forward_loss(
        self,
        masked_ids: torch.Tensor,
        mask: torch.Tensor,
        targets: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """在被掩码的预测目标位置计算交叉熵损失 (Cross-Entropy Loss).

        参数:
            masked_ids: (B, L) 输入包含 mask_token_id 的序列
            mask: (B, L) 布尔张量，True 表示需要计算损失的掩码位置
            targets: (B, L) 原始真实的 token_ids
            t: (B,) 时间标量 (掩码比例)
        返回:
            标量 Loss 张量
        """
        logits = self.forward(masked_ids, t)  # (B, L, V)
        # 仅截取掩码位置: logits[mask] 形状为 (N_masked, V), targets[mask] 形状为 (N_masked,)
        return F.cross_entropy(logits[mask], targets[mask])

    # ---- 掩码采样与调度工具函数 (Masking Utilities) ----
    @torch.no_grad()
    def mask_sequence(
        self,
        input_ids: torch.Tensor,
        t: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """从每行的有效 token 中采样生成预测掩码 (遵循 0.9 有效长度截断与至少 2 个 token 的边界检查).

        参数:
            input_ids: (B, L) 原始 token ids
            t: (B,) 每行采样的掩码比例，范围在 [0, 1]
            valid_mask: (B, L) 布尔张量，True 表示真实 token，False 为 padding 填充位
        返回:
            masked_ids: (B, L) 替换被掩位置为 mask_token_id 后的序列
            prediction_mask: (B, L) 布尔张量，True 标记本批次需要预测的掩码目标位置
        """
        prediction_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for b in range(input_ids.size(0)):
            valid_positions = valid_mask[b].nonzero(as_tuple=True)[0]
            length = valid_positions.numel()
            if length < 2:
                raise ValueError("pretrain requires at least two valid tokens per row")
            # 掩码比例上限设为 0.9，避免整行全被掩蔽退化为纯生成
            cap = int(0.9 * length)
            # 保证每行至少掩蔽 1 个 token，且不超过 cap
            n_mask = max(1, min(int(round(t[b].item() * length)), cap))
            # 从有效位置中随机无放回采样 n_mask 个
            selected = valid_positions[
                torch.randperm(length, device=input_ids.device)[:n_mask]
            ]
            prediction_mask[b, selected] = True

        masked_ids = input_ids.clone()
        masked_ids[prediction_mask] = self.config.mask_token_id
        return masked_ids, prediction_mask

    def sample_t(self, B: int, device: torch.device) -> torch.Tensor:
        """根据配置的时间掩码调度采样时间步 t (支持 linear 与 cosine 调度)."""
        t = torch.rand(B, device=device)
        schedule = getattr(self.config, "mask_schedule", "linear")
        if schedule == "cosine":
            t = 1.0 - torch.cos(t * math.pi / 2)
        return t

    # ---- 增强型迭代精炼生成算法 (Iterative Refinement Generation) ----
    def _validated_scores(
        self, logits: torch.Tensor, start: int = 0,
        positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """校验 logits 有限性、屏蔽 MASK token 并做最大值中心化，返回 FP32 scores。"""
        scores = logits.to(dtype=torch.float32, copy=True)
        valid = torch.isfinite(scores).all(dim=-1)
        scores[:, self.config.mask_token_id] = -torch.inf
        peak = scores.amax(dim=-1, keepdim=True)
        valid &= torch.isfinite(peak.squeeze(-1))
        if not valid.all():
            row = (~valid).nonzero()[0, 0]
            position = start + int(row if positions is None else positions[row])
            raise ValueError(f"non-finite logits or no valid token at position {position}")
        return scores.sub_(peak)

    def _generation_probs(
        self, logits: torch.Tensor, temperature: float = 1.0, start: int = 0,
        positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """仅在可写入文本的 token 上归一化；temperature=0 时返回未缩放概率供置信度使用。"""
        if not 0 <= temperature <= torch.finfo(torch.float32).max:
            raise ValueError("temperature must be non-negative and finite in float32")
        scores = self._validated_scores(logits, start, positions)
        if temperature > 0 and temperature != 1.0:
            scores = scores / max(temperature, 1e-6)
        return F.softmax(scores, dim=-1)

    def _select_tokens_from_logits(
        self, logits: torch.Tensor, temperature: float, sample: bool, start: int = 0,
        positions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """置信度始终按未缩放真实概率 (T=1) 计算；temperature=0 或 sample=False 时贪心选词。"""
        if not 0 <= temperature <= torch.finfo(torch.float32).max:
            raise ValueError("temperature must be non-negative and finite in float32")
        scores = self._validated_scores(logits, start, positions)
        conf_probs = F.softmax(scores, dim=-1)
        if not sample or temperature == 0:
            return conf_probs.max(-1)
        sample_probs = conf_probs if temperature == 1.0 else F.softmax(scores / max(temperature, 1e-6), dim=-1)
        pred = torch.multinomial(sample_probs, num_samples=1)
        return conf_probs.gather(-1, pred).squeeze(-1), pred.squeeze(-1)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        gen_len: int,
        steps: int = 32,
        temperature: float = 1.0,
        sample: bool = False,
        editing_threshold: Optional[float] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """通过迭代去噪 (Iterative Refinement / Progressive Unmasking) 生成指定长度的 token.

        算法流程:
        1. 序列初始化: [prompt_ids, MASK, MASK, ..., MASK]，长度为 L = len(prompt_ids) + gen_len。
        2. 在每一步扩散去噪迭代中:
           a. 统计当前未定 token 数量并计算时间比例 t = n_unknown / L 输入模型。
           b. 模型输出全序列 logits，根据温度计算预测 token 及置信度 (confidence)。
           c. 动态重掩码 / 编辑阈值 (Editing Threshold / Re-masking):
              如果设置了 editing_threshold，且某些此前已确认的生成位置置信度低于此阈值，
              将其重新置为未确认状态 (回退重新掩码)，实现自我修正与迭代反思。
           d. 确定当前步计划保留的掩码数 keep_masked = round(gen_len * (1 - (step+1)/steps))。
           e. 从所有未确定的位置中，选取模型预测置信度最高 (Top-K) 的 token 正式揭开定稿。
        3. 提前终止: 若所有未知位置均已确定，立即结束循环输出完整序列。

        参数:
            prompt_ids: (P,) 输入前缀 token id 一维张量
            gen_len: 需要续写生成的目标 token 数量
            steps: 迭代去噪总步数 (默认 32)
            temperature: 采样或 softmax 缩放温度 (默认 1.0)
            sample: 是否根据概率分布多项式采样 (True 为采样，False 为贪心 argmax)
            editing_threshold: 置信度重掩码阈值 (None 或 0.0 表示不启用重掩码；
                               若设为浮点数如 0.3，则此前已揭开但置信度低于 0.3 的位置重新被掩盖编辑)
            device: 运算设备
        返回:
            seq: (P + gen_len,) 包含完整 Prompt 与生成 Token 的一维张量
        """
        if steps < 1:
            raise ValueError("steps must be positive")
        if gen_len < 0:
            raise ValueError("gen_len must be non-negative")
        device = device or prompt_ids.device
        prompt_len = len(prompt_ids)
        L = prompt_len + gen_len

        # 初始化完整序列并填满 mask_token_id
        seq = torch.full((L,), self.config.mask_token_id, dtype=torch.long, device=device)
        seq[:prompt_len] = prompt_ids
        if gen_len == 0:
            return seq

        # known 标记已定稿位置：Prompt 区域永远为 True，不可被修改
        known = torch.zeros(L, dtype=torch.bool, device=device)
        known[:prompt_len] = True

        for i in range(steps):
            # 1. 动态重掩码 / 编辑反思检查 (Re-masking / Self-Correction)
            # 对已揭开但非 Prompt 的生成区域进行置信度再审查
            if editing_threshold is not None and editing_threshold > 0.0 and i > 0:
                # 评估当前所有非 prompt 且此前已被揭开的位置
                generated_mask = known.clone()
                generated_mask[:prompt_len] = False
                if generated_mask.any():
                    # 前向推断当前完整序列的置信度
                    curr_t = torch.tensor([(~known).sum().item() / L], device=device)
                    curr_logits = self.forward(seq.unsqueeze(0), curr_t)[0]
                    curr_probs = self._generation_probs(curr_logits, 1.0)
                    curr_conf = curr_probs.gather(-1, seq[:, None]).squeeze(-1)
                    # 找出置信度过低的可疑位置，重新重置为未确认 (重新交由后续步骤修复)
                    low_conf = (curr_conf < editing_threshold) & generated_mask
                    if low_conf.any():
                        known[low_conf] = False
                        seq[low_conf] = self.config.mask_token_id

            # 2. 计算当前未确定 token 比例并送入模型前向推理
            n_unknown_now = int((~known).sum().item())
            t = torch.tensor([n_unknown_now / L], device=device)

            logits = self.forward(seq.unsqueeze(0), t)[0]  # (L, vocab_size)

            # 3. 决定预测 Token 与对应的未缩放置信度 (temperature=0 等价于贪心)
            conf, pred = self._select_tokens_from_logits(logits, temperature, sample)

            # 4. 根据预设衰减进度表计算本轮结束时允许保留的最大未揭开数量
            # 线性衰减调度: 从 gen_len 递减至 0
            keep_masked = int(round(gen_len * (1.0 - (i + 1) / steps)))

            unknown_mask = ~known
            n_unmask = n_unknown_now - keep_masked

            # 5. 从未知区域中挑选置信度最高的 top-k 位置进行定稿填充
            if n_unmask > 0:
                conf_unknown = conf.clone()
                # 屏蔽已知位置，避免参与排序
                conf_unknown[~unknown_mask] = -float("inf")
                _, topk_idx = conf_unknown.topk(n_unmask)
                seq[topk_idx] = pred[topk_idx]
                known[topk_idx] = True

            # 若全部 token 已被确立揭开，则可提前完成迭代
            if known.all():
                break

        return seq

    # ---- 增强型分块半自回归掩码扩散生成算法 (Block-wise Semi-Autoregressive Diffusion) ----
    @torch.no_grad()
    def generate_blockwise(
        self,
        prompt_ids: torch.Tensor,
        gen_len: int,
        block_size: int = 16,
        steps_per_block: int = 16,
        temperature: float = 0.9,
        sample: bool = False,
        editing_threshold: Optional[float] = _DEFAULT_EDITING_THRESHOLD,
        repetition_penalty: float = 1.0,
        device: Optional[torch.device] = None,
        eos_token_id: Optional[int] = None,
        *,
        confidence_threshold: Optional[float] = None,
        denoise_trace: Optional[list] = None,
        early_eos: bool = True,
        open_tail: bool = False,
        use_cache: bool = False,
    ) -> torch.Tensor:
        """基于分块半自回归掩码扩散 (Block-wise Semi-Autoregressive Masked Diffusion, 如 LLaDA) 的文本生成.

        机制原理:
        1. 块间自回归，块内扩散 (Semi-Autoregressive):
           - 传统离散扩散模型在生成超长文本时，一次性对全序列所有 token 同时去噪，容易出现上下文依赖混乱或
             长程不一致性；而自回归模型虽擅长因果建模但只能严格从左到右单 token 串行生成。
           - 分块掩码扩散结合两者优势：将待生成序列划分成连续的局部块 (Block)。不同块之间按从左到右的自回归顺序
             依次推进；而在每一个活跃块 (Active Block) 内部，采用双向离散掩码扩散迭代去噪。
        2. 上下文冻结与块级单向注意力:
           - 对于当前块之前的所有历史 token (包括 Prompt 及此前已定稿的各个前序块)，全部冻结 (Frozen/Known)，
             既不能被重新掩蔽也不能被修改，作为稳定的强先验上下文。
           - Prompt 同样按 block_size 切分为块间单向、块内双向的连续前缀块，确保任意块内双向跨度不超过
             block_size；当前活跃块可关注全部前序块及块内 token，前序块不能关注未来块。
        3. 重复惩罚机制 (Repetition Penalty):
           - 当 repetition_penalty > 1.0 时，对活跃块未定位置处、且在先验上下文或当前块已定稿位置中已出现过的
             token ID 对应的 logit 进行折扣惩罚：
             若 logit > 0 则 logit = logit / repetition_penalty；
             若 logit <= 0 则 logit = logit * repetition_penalty。
             有效抑制掩码扩散在跨块或同块内去噪时可能产生的局部双写与退化循环。
        4. 块内渐进揭掩码与动态编辑反思:
           - 在当前活跃块内，迭代执行 steps_per_block 步去噪。每步根据块内未定掩码比例设置时间步 t，计算模型预测分布。
           - 支持块级动态重掩码 (editing_threshold)：若块内此前揭开的位置置信度过低，可重新退回掩码状态进行自纠错重写。
           - 默认按线性进度定稿。设置 confidence_threshold 后，每轮确认所有达标候选，若无达标则确认概率最高的一个。
             动态模式只预测未定位置，达到步数上限时用本轮预测补齐当前块。

        参数:
            prompt_ids: (P,) 输入前缀 token id 一维张量
            gen_len: 需要续写生成的目标 token 总数量
            block_size: 每个分块包含的最大 token 数量 (默认 16)
            steps_per_block: 每个分块的最大去噪步数 (默认 16)
            temperature: 采样或 softmax 缩放温度 (默认 0.9)
            sample: 是否根据概率分布多项式采样 (True 为采样，False 为贪心 argmax)
            editing_threshold: 重掩码阈值。默认 0.3，启用动态定稿或记录轨迹时默认关闭，且不支持正值。
            repetition_penalty: 重复惩罚系数 (默认 1.0 表示不惩罚；若 > 1.0 则降低历史 token 的采样概率)
            device: 运算设备 (若为 None 则默认跟随 prompt_ids.device)
            eos_token_id: 仅检查新生成且已定稿的 token。未指定时生成固定长度。
            confidence_threshold: 候选 token 的最低确认概率，范围 [0, 1]。None 使用线性调度。
            denoise_trace: 可选列表，每轮追加块编号、轮次、剩余数、定稿数、达标数、保底与强制补齐情况。
                           因 EOS 跳过的未定位置记为 skipped_after_eos，已写入的后缀计入 committed。
            early_eos: 默认在每轮定稿后截到最左 EOS，冻结该边界，只继续补全前面的空位。
                       False 保留整块定稿后再截断的行为。
            open_tail: 若为 True 且 gen_len 不是 block_size 的整数倍，尾块仍按满 block_size 去噪，
                       仅在有效窗口内检查 EOS 并于返回前截断至 gen_len，避免短尾块分布外触发假 EOS。
            use_cache: 若为 True，对冻结的前序块启用块级 Prefix KV Cache（仅支持 Time-Free 或 clean_history）。
        返回:
            seq: 完整 Prompt 加最多 gen_len 个生成 token，提前结束时包含首个生成的 EOS。
        """
        if block_size < 1:
            raise ValueError("block_size must be positive")
        if steps_per_block < 1:
            raise ValueError("steps_per_block must be positive")
        if gen_len < 0:
            raise ValueError("gen_len must be non-negative")
        if use_cache and self.use_time_conditioning and self.block_time_mode != "clean_history":
            raise ValueError("use_cache requires use_time_conditioning=False or block_time_mode='clean_history'")
        dynamic = confidence_threshold is not None
        if dynamic and (not isinstance(confidence_threshold, Real) or not 0 <= confidence_threshold <= 1):
            raise ValueError("confidence_threshold must be finite and in [0, 1]")
        if denoise_trace is not None and not isinstance(denoise_trace, list):
            raise ValueError("denoise_trace must be a list")
        if editing_threshold is _DEFAULT_EDITING_THRESHOLD:
            editing_threshold = None if dynamic or denoise_trace is not None else 0.3
        if (dynamic or denoise_trace is not None) and editing_threshold not in (None, 0.0):
            raise ValueError("confidence_threshold and denoise_trace require editing_threshold=None or 0")
        device = device or prompt_ids.device
        curr_seq = prompt_ids.to(device=device).clone()
        total_generated = 0
        prompt_len = curr_seq.size(0)
        # 按 block_size 切分 prompt，确保任意块内双向跨度 <= block_size，与预训练块因果布局对齐。
        block_ids = torch.arange(prompt_len, dtype=torch.long, device=device) // block_size
        next_block_id = (prompt_len + block_size - 1) // block_size
        gen_block_index = 0
        check_eos = early_eos and eos_token_id is not None and eos_token_id != self.config.mask_token_id
        past_kv = None
        t_zero = torch.zeros((1,), device=device) if use_cache else None
        if use_cache and gen_len > 0 and prompt_len > 0:
            _, past_kv = self.forward(
                curr_seq.unsqueeze(0), t_zero, block_ids=block_ids, use_cache=True,
            )

        while total_generated < gen_len:
            valid_block_len = min(block_size, gen_len - total_generated)
            curr_block_len = block_size if open_tail else valid_block_len
            curr_block_start = curr_seq.size(0)
            curr_block_end = curr_block_start + curr_block_len

            # 为当前活跃块追加 mask_token_id 占位符
            block_masks = torch.full(
                (curr_block_len,),
                self.config.mask_token_id,
                dtype=torch.long,
                device=device,
            )
            curr_seq = torch.cat([curr_seq, block_masks], dim=0)
            block_ids = torch.cat([
                block_ids,
                torch.full((curr_block_len,), next_block_id, dtype=torch.long, device=device),
            ])
            next_block_id += 1

            # known 标记已定稿位置：当前块之前的所有 token 均已冻结，块内初始全为 False
            known_block = torch.zeros(curr_block_len, dtype=torch.bool, device=device)
            pending = torch.arange(curr_block_len, device=device) if dynamic else None
            eos_committed = False
            remaining = curr_block_len

            for step in range(steps_per_block):
                # 1. 块级动态重掩码 / 编辑反思检查 (Re-masking / Self-Correction within Active Block)
                if editing_threshold is not None and editing_threshold > 0.0 and step > 0:
                    editable = known_block[:-1] if eos_committed else known_block
                    if editable.any():
                        n_unmask_block = int((~known_block).sum().item())
                        t_edit = torch.tensor([n_unmask_block / curr_block_len], device=device)
                        if use_cache and past_kv is not None:
                            edit_block_logits = self.forward(
                                curr_seq[curr_block_start:curr_block_end].unsqueeze(0),
                                t_edit,
                                past_key_values=past_kv,
                            )[0]
                        else:
                            edit_logits = self.forward(curr_seq.unsqueeze(0), t_edit, block_ids=block_ids)[0]
                            edit_block_logits = edit_logits[curr_block_start:curr_block_end]
                        edit_probs = self._generation_probs(edit_block_logits, 1.0, curr_block_start)
                        current = curr_seq[curr_block_start:curr_block_end]
                        edit_conf = edit_probs.gather(-1, current[:, None]).squeeze(-1)

                        low_conf = (edit_conf < editing_threshold) & known_block
                        if eos_committed:
                            low_conf[-1] = False
                        if low_conf.any():
                            known_block[low_conf] = False
                            low_conf_indices = low_conf.nonzero(as_tuple=True)[0]
                            curr_seq[curr_block_start + low_conf_indices] = self.config.mask_token_id

                # 2. 计算当前块内未定 token 比例作为时间标量 t
                n_unknown_block = pending.numel() if dynamic else int((~known_block).sum().item())
                t = torch.tensor([n_unknown_block / curr_block_len], device=device)

                # 3. 完整序列（或缓存增量）前向传播，注意力限制为块间单向、块内双向
                if use_cache and past_kv is not None:
                    block_logits = self.forward(
                        curr_seq[curr_block_start:curr_block_end].unsqueeze(0),
                        t,
                        past_key_values=past_kv,
                    )[0]  # (curr_block_len, V)
                else:
                    logits = self.forward(curr_seq.unsqueeze(0), t, block_ids=block_ids)[0]  # (curr_len, V)
                    block_logits = logits[curr_block_start:curr_block_end]  # (curr_block_len, V)
                if dynamic:
                    block_logits = block_logits.index_select(0, pending)

                # 4. 在活跃块位置施加重复惩罚 (Repetition Penalty)，覆盖前序块及当前块已定稿 token
                if repetition_penalty > 1.0:
                    committed = curr_seq[curr_seq != self.config.mask_token_id]
                    if committed.numel():
                        block_logits = block_logits.to(dtype=torch.float32, copy=True)
                        prior_tensor = torch.unique(committed)
                        selected_logits = block_logits[:, prior_tensor]
                        penalized = torch.where(
                            selected_logits > 0,
                            selected_logits / repetition_penalty,
                            selected_logits * repetition_penalty,
                        )
                        block_logits[:, prior_tensor] = penalized

                # 5. 计算未缩放置信度与预测 Token (temperature=0 等价于贪心选词，但保留真实置信度排序)
                conf, pred = self._select_tokens_from_logits(
                    block_logits, temperature, sample, curr_block_start, pending
                )

                # 6. 只写入当前块未定位置，最后一步在同一次前向中全部定稿。
                if dynamic:
                    chosen = conf >= confidence_threshold
                    if denoise_trace is not None:
                        eligible = int(chosen.sum().item())
                    if step + 1 == steps_per_block:
                        curr_seq[curr_block_start + pending] = pred
                        n_unmask = n_unknown_block
                    else:
                        # 有达标项时最大值已在其中。直接加入最大值可避免同步检查是否为空。
                        chosen.scatter_(0, conf.argmax().view(1), True)
                        curr_seq[curr_block_start + pending] = torch.where(chosen, pred, self.config.mask_token_id)
                        pending = pending[~chosen]
                        n_unmask = n_unknown_block - pending.numel()
                else:
                    keep_masked = int(round(curr_block_len * (1.0 - (step + 1) / steps_per_block)))
                    if eos_committed:
                        # 缩短后的线性计划可能超过剩余空位，即使执行编辑也至少净推进一个位置。
                        keep_masked = min(keep_masked, remaining - 1)
                    n_unmask = n_unknown_block - keep_masked
                    if n_unmask > 0:
                        conf_unknown = conf.clone()
                        conf_unknown[known_block] = -float("inf")
                        _, topk_idx = conf_unknown.topk(n_unmask)
                        curr_seq[curr_block_start + topk_idx] = pred[topk_idx]
                        known_block[topk_idx] = True

                remaining = n_unknown_block - n_unmask
                skipped = 0
                if check_eos and n_unmask:
                    # 只读当前块实际写入的结果；open_tail 尾块仅在有效窗口 valid_block_len 内检查 EOS。
                    active_full = curr_seq[curr_block_start:].tolist()
                    active_window = active_full[:valid_block_len]
                    if eos_token_id in active_window:
                        eos_committed = True
                        curr_block_len = active_window.index(eos_token_id) + 1
                        valid_block_len = curr_block_len
                        curr_block_end = curr_block_start + curr_block_len
                        skipped = active_full[curr_block_len:].count(self.config.mask_token_id)
                        remaining -= skipped
                        curr_seq = curr_seq[:curr_block_end]
                        block_ids = block_ids[:curr_block_end]
                        known_block = known_block[:curr_block_len]
                        if dynamic:
                            # pending 始终按原位置递增，裁掉的未定项都在尾部。
                            pending = pending[:remaining]

                if denoise_trace is not None:
                    denoise_trace.append(dict(
                        block=gen_block_index, step=step + 1, remaining=n_unknown_block,
                        committed=n_unmask, eligible=eligible if dynamic else None,
                        fallback=dynamic and eligible == 0,
                        forced=n_unmask - max(1, eligible) if dynamic else 0,
                    ))
                    if skipped:
                        denoise_trace[-1]["skipped_after_eos"] = skipped
                if not remaining:
                    break

            if eos_committed:
                return curr_seq
            if valid_block_len < curr_block_len:
                curr_block_end = curr_block_start + valid_block_len
                curr_seq = curr_seq[:curr_block_end]
                block_ids = block_ids[:curr_block_end]
            if not early_eos and eos_token_id is not None:
                eos_offsets = (curr_seq[curr_block_start:] == eos_token_id).nonzero(as_tuple=True)[0]
                if eos_offsets.numel():
                    return curr_seq[:curr_block_start + int(eos_offsets[0]) + 1]
            total_generated += valid_block_len
            gen_block_index += 1
            if use_cache and total_generated < gen_len:
                if past_kv is None:
                    _, past_kv = self.forward(
                        curr_seq.unsqueeze(0), t_zero, block_ids=block_ids, use_cache=True,
                    )
                else:
                    _, past_kv = self.forward(
                        curr_seq[curr_block_start:curr_block_end].unsqueeze(0),
                        t_zero,
                        past_key_values=past_kv,
                        use_cache=True,
                    )

        return curr_seq
