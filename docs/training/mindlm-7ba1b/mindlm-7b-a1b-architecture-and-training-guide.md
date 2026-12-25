# MindLM-7B-A1B 模型结构与训练策略说明

> 更新日期：2026-12-21  
> 基准配置文件：[config/mindlm_7b_a1b_qwentk.json](../../../config/mindlm_7b_a1b_qwentk.json)（`max_seq_len=2048`、`vocab_size=151,669`）  
> 核心实现：[mindlm/modeling_mindlm.py](../../../mindlm/modeling_mindlm.py)、[training_utils.py](../../../training_utils.py)、[pipeline/trainer.py](../../../pipeline/trainer.py)、[pipeline/parquet_stream.py](../../../pipeline/parquet_stream.py)  
> 硬件与运行时基线：8× NVIDIA H100 96GB（`h100-03`），PyTorch `2.13.0+cu130`、Triton `3.7.1`、`flash-attn-4`、`flash-linear-attention`

---

## 1. 概述与版本定位

`MindLM-7B-A1B` 是一款 **总参 7.01B、单 token 激活参 1.06B（非嵌入 0.75B）** 的混合架构自回归语言模型，核心由两大设计轴线构成：

1. **3:1 混合注意力主干**：24 层 Transformer 中，每 4 层为一组 `[3 × GatedDeltaNet + 1 × GQA Attention]`，共 **18 层线性注意力 + 6 层标准全注意力**，兼顾线性复杂度/恒定推理状态与全局精确检索能力。
2. **全层细粒度 Dropless MoE**：24 层全部替换为 MoE（无 Dense FFN 层），每层包含 **128 个细粒度路由专家（Top-8 激活，`I=336`）+ 1 个常驻共享专家（`I=672`）**，总参中 90.46% 位于路由专家，单 token 仅激活 15.19% 总参数。

---

## 2. 模型结构图

![MindLM-7B-A1B Architecture (v2)](./mindlm-7b-a1b-architecture-v2.png)

> 高清矢量版本见 [mindlm-7b-a1b-architecture-v2.svg](./mindlm-7b-a1b-architecture-v2.svg)（历史 v1 版本保留于 [mindlm-7b-a1b-architecture.png](./mindlm-7b-a1b-architecture.png) / [mindlm-7b-a1b-architecture.svg](./mindlm-7b-a1b-architecture.svg)）。下文 ASCII 图按主训练单卡 microbatch 规格（`B=16, T=2048, D=2048`）标注精确张量形状。

### 2.1 全模型宏观拓扑图

```text
  input_ids: [B=16, T=2048] (int64, vocab=151,669)
       │
       ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  tok_embeddings: Embedding(151669, 2048)  ◄── tied weight ──┐       │
  │  cast to BF16 under autocast  (BF16 residual stream)        │       │
  └─────────────────────────────────────────────────────────────┼───────┘
       │  h: [16, 2048, 2048] (BF16)                            │
       ▼                                                        │
  ╔═════════════════════════════════════════════════════════════╪═══════╗
  ║  Repeat × 6 Stages  (Total 24 TransformerBlocks, layer 0..23)       ║
  ║                                                             │       ║
  ║   ┌─────────────────────────────────────────────────────┐   │       ║
  ║   │ Block 4k + 0 : RMSNorm -> GatedDeltaNet -> +h       │   │       ║
  ║   │                RMSNorm -> MOEFeedForward -> +h      │   │       ║
  ║   ├─────────────────────────────────────────────────────┤   │       ║
  ║   │ Block 4k + 1 : RMSNorm -> GatedDeltaNet -> +h       │   │       ║
  ║   │                RMSNorm -> MOEFeedForward -> +h      │   │       ║
  ║   ├─────────────────────────────────────────────────────┤   │       ║
  ║   │ Block 4k + 2 : RMSNorm -> GatedDeltaNet -> +h       │   │       ║
  ║   │                RMSNorm -> MOEFeedForward -> +h      │   │       ║
  ║   ├─────────────────────────────────────────────────────┤   │       ║
  ║   │ Block 4k + 3 : RMSNorm -> GQA Attention (RoPE+FA4)  │   │       ║
  ║   │                -> +h -> RMSNorm -> MOEFeedForward   │   │       ║
  ║   └─────────────────────────────────────────────────────┘   │       ║
  ║   * 每层均输出 layer_aux_loss，24 层取均值汇总为 aux_loss     │       ║
  ║   * 训练期每层默认开启 non-reentrant activation checkpoint    │       ║
  ╚═════════════════════════════════════════════════════════════╪═══════╝
       │  h: [16, 2048, 2048] (BF16)                            │
       ▼                                                        │
  ┌─────────────────────────────────────────────────────────────┼───────┐
  │  Final RMSNorm(dim=2048, eps=1e-6) -> BF16                  │       │
  └─────────────────────────────────────────────────────────────┼───────┘
       │  last_hidden_state: [16, 2048, 2048] (BF16)            │
       ▼                                                        │
  ┌─────────────────────────────────────────────────────────────┴───────┐
  │  Tied LM Head: Linear(2048 -> 151669, bias=False)                   │
  │  • 训练期：_FusedChunkedLinearCE (chunk=4096, 单遍零重算 FP32 CE)    │
  │  • 推理期：logits [B, T, 151669]                                    │
  └─────────────────────────────────────────────────────────────────────┘
       │
       ▼
  total_loss = ce_sum + sup_tokens * mean(aux_loss_0..23)
```

### 2.2 双类注意力子层内部结构对比

```text
  [A] GatedDeltaNet (18 层: 0,1,2, 4,5,6, ..., 20,21,22) — 无 RoPE
  ─────────────────────────────────────────────────────────────────────
  x: [16, 2048, 2048] (BF16)
    ├──► in_proj_qkv (2048->3072) ─► Depthwise Causal Conv1d(k=4) ─► SiLU
    │         └─► split into Q, K, V: each [16, 2048, 8, 128]
    ├──► in_proj_a (2048->8) ─► g = -exp(A_log) * softplus(a + dt_bias)  (FP32)
    ├──► in_proj_b (2048->8) ─► beta = sigmoid(b)                        (FP32)
    ├──► in_proj_z (2048->1024) ─► gate z: [16, 2048, 8, 128]
    │
    ▼  (Q, K, V, g, beta)
  FLA chunk_gated_delta_rule (chunk_size=64, kernel 内置 Q/K L2Norm + 1/sqrt(128))
    │  核心递推 (FP32 state S[8,128,128]):
    │    S <- exp(g) * S
    │    S <- S + k ⊗ (beta * (v - k @ S))
    │    o <- q @ S
    ▼  core_out: [16, 2048, 8, 128]
  gated_norm(core_out, z) = RMSNorm_FP32(core_out) * SiLU(z)
    │
    ▼  [16, 2048, 1024]
  out_proj (1024->2048) ─► [16, 2048, 2048] (BF16)

  [B] Standard GQA Attention (6 层: 3, 7, 11, 15, 19, 23) — 4:1 GQA + RoPE
  ─────────────────────────────────────────────────────────────────────
  x: [16, 2048, 2048] (BF16)
    ├──► wq (2048->2048) ─► [16, 2048, 16, 128] ─┐
    ├──► wk (2048->512)  ─► [16, 2048,  4, 128] ─┼─► Real (cos, sin) RoPE (theta=10000)
    └──► wv (2048->512)  ─► [16, 2048,  4, 128] ─┘
    │
    ▼
  mindlm::flash_attn_4_causal_fwd (custom_op, causal=True, native GQA 16:4)
    │  (推理带 past_key_values 时切至 repeat_kv + PyTorch SDPA)
    ▼  [16, 2048, 2048]
  wo (2048->2048) ─► [16, 2048, 2048] (BF16)
```

### 2.3 `MOEFeedForward` 路由与 `torch._grouped_mm` 数据流

```text
  x: [16, 2048, 2048] (BF16) ──► flat_x: [N=32768, 2048]
    │
    ├──► [Shared Path] shared_experts: SwiGLU(2048 -> 672 -> 2048) ───────────┐
    │                                                                         │
    └──► [Routed Path]                                                        │
          │                                                                   │
          ▼                                                                   │
     MoEGate (autocast=False, 强制 FP32):                                     │
       logits = linear(x.float(), W_gate[128, 2048])                          │
       scores = softmax(logits, dim=-1)                                       │
       topk_weight, topk_idx = topk(scores, k=8)  (归一化, scale=1.0)         │
       aux_loss = seq_aux(frequencies, scores) * 0.001                        │
          │                                                                   │
          ▼  Zero-Host-Sync Token Dispatch (0 次 nonzero/item/cpu)            │
       routes = topk_idx.reshape(-1)                   # [M=262,144]          │
       order  = argsort(routes.int32(), stable=False)  # 按专家聚拢           │
       counts = zeros(128).scatter_add_(0, routes, 1)  # 固定长度直方图       │
       offs   = counts.cumsum(0, dtype=int32)          # [128] 累计偏移       │
       tokens = order // 8                                                    │
       grouped_x = flat_x[tokens].to(BF16)             # [262,144, 2048]      │
          │                                                                   │
          ▼  Pack 128 专家权重 (BF16) + 合并 w1/w3 为 w13 [128, 672, 2048]    │
       gate_up = torch._grouped_mm(grouped_x, w13.T, offs=offs)  # [M, 672]   │
       gate, up = gate_up.chunk(2, dim=-1)                       # [M, 336]×2 │
       hidden = SiLU(gate) * up                                  # [M, 336]   │
       grouped_y = torch._grouped_mm(hidden, w2.T, offs=offs)    # [M, 2048]  │
          │                                                                   │
          ▼  FP32 加权归约                                                     │
       output_fp32.index_add_(0, tokens, grouped_y.float() * topk_w[order])   │
          │                                                                   │
          ▼  cast to BF16                                                     ▼
       routed_out [16, 2048, 2048]  ──────────────────(+)─────────────────────┘
                                                       │
                                                       ▼
                                           ffn_out: [16, 2048, 2048] (BF16)
```

---

## 3. 模型参数配置表与精确参数量拆解

### 3.1 完整超参配置表

来源：[config/mindlm_7b_a1b_qwentk.json](../../../config/mindlm_7b_a1b_qwentk.json)

| 分类 | 配置字段 | 值 | 说明 |
| :--- | :--- | :--- | :--- |
| **模型标识** | `model_type` / `model_name` | `"mindlm"` / `"MindLM-7B-A1B-QwenTK"` | HuggingFace `AutoModelForCausalLM` 注册类型 |
| **主干维度** | `dim` / `n_layers` | `2048` / `24` | Pre-Norm 架构，`RMSNorm` `norm_eps=1e-6` |
| **词表与上下文** | `vocab_size` / `max_seq_len` | `151,669` / `2048` | Qwen3 tokenizer；文档边界符 `<\|endoftext\|>` (`151643`) |
| **权重绑定** | `tie_word_embeddings` | `true` | `tok_embeddings.weight` 与 `output.weight` 共享同一参数张量 |
| **混合层排布** | `use_linear_attn` / `layer_types` | `true` / `["linear_attention"×3, "attention"]×6` | 18 层 GDN + 6 层标准 Attention（索引 `3, 7, 11, 15, 19, 23`） |
| **标准 Attention** | `n_heads` / `n_kv_heads` / `head_dim` | `16` / `4` / `128` | 4:1 GQA；实数 RoPE (`theta=10000.0`)；`attention_backend="flash_attn_4"` |
| **GatedDeltaNet** | `linear_attn_heads` / `head_dim` | `8` / `128` | `key_dim=value_dim=1024`，`conv_dim=3072`，无 RoPE |
| **GDN 内核参数** | `conv_kernel_size` / `linear_attn_chunk_size` / `linear_attn_backend` | `4` / `64` / `"fla"` | 深度因果 Conv1d + FLA `chunk_gated_delta_rule` |
| **MoE 拓扑** | `use_moe` / `first_k_dense_replace` / `moe_layer_freq` | `true` / `0` / `1` | 全 24 层均为 MoE，无 Dense FFN 层 |
| **路由专家** | `n_routed_experts` / `num_experts_per_tok` / `moe_intermediate_size` | `128` / `8` / `336` | SwiGLU（`w1, w2, w3` 无 bias），`multiple_of=16` |
| **共享专家** | `n_shared_experts` / `shared_expert_intermediate_size` | `1` / `672` | 1 个常驻 SwiGLU 共享专家（宽度 = 2 个路由专家） |
| **路由机制** | `scoring_func` / `router_dtype` / `router_bias` | `"softmax"` / `"float32"` / `false` | `norm_topk_prob=true`，`routed_scaling_factor=1.0`，`drop_tokens=false`（dropless） |
| **负载均衡** | `seq_aux` / `aux_loss_alpha` | `true` / `0.001` | 序列级负载均衡辅助损失，24 层取平均 |
| **正则与默认** | `dropout` / `torch_dtype` / `gradient_checkpointing` / `use_cache` | `0.0` / `"bfloat16"` / `"all"` / `false` | 预训练零 dropout；全层非重入激活重计算 |

### 3.2 分模块精确参数量与激活参数量拆解

基于 `MindLM(MindLMConfig(**load_config("mindlm_7b_a1b_qwentk")))` 在 meta device 上精确核验：

| 模块 | 形状明细（单层） | 单层参数量 | 层数 | 全模型参数量 | 单 Token 激活参数量 | 占总参比 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Token Embedding（含绑定 LM Head）** | `[151669, 2048]` | — | 1 | `310,618,112` | `310,618,112` | `4.43%` |
| **GatedDeltaNet 注意力** | `in_proj_qkv(3072×2048)`, `in_proj_z(1024×2048)`, `out_proj(2048×1024)`, `in_proj_a/b(8×2048)×2`, `conv1d(3072×1×4)`, `A_log/dt_bias(8)×2` | `10,530,832` | 18 | `189,554,976` | `189,554,976` | `2.70%` |
| **标准 GQA Attention** | `wq(2048×2048)`, `wk(512×2048)`, `wv(512×2048)`, `wo(2048×2048)` | `10,485,760` | 6 | `62,914,560` | `62,914,560` | `0.90%` |
| **MoE 路由专家（128 个/层）** | 单专家 `w1/w3(336×2048)`, `w2(2048×336)` = `2,064,384` | `264,241,152` | 24 | `6,341,787,648` | `396,361,728`（Top-8） | `90.46%` |
| **MoE 共享专家（1 个/层）** | `w1/w3(672×2048)`, `w2(2048×672)` | `4,128,768` | 24 | `99,090,432` | `99,090,432` | `1.41%` |
| **MoE Router (`MoEGate`)** | `weight(128×2048)` | `262,144` | 24 | `6,291,456` | `6,291,456` | `0.09%` |
| **RMSNorm** | `attention_norm(2048)` + `ffn_norm(2048)` + `final norm(2048)` | `4,096` | 24 (+1) | `100,352` | `100,352` | `<0.01%` |
| **总计（含共享 Embedding）** | — | — | — | **`7,010,357,536` (`7.01B`)** | **`1,064,931,616` (`1.06B`)** | **`100.00%`** |
| **总计（不含 Embedding）** | — | — | — | **`6,699,739,424` (`6.70B`)** | **`754,313,504` (`0.75B`)** | **`95.57%`** |

### 3.3 权重初始化与无衰减规则

见 [mindlm/modeling_mindlm.py](../../../mindlm/modeling_mindlm.py)（`MindLM._init_weights`）：
- **普通 Linear / Embedding**：$\mathcal{N}(0, 0.02^2)$，且通过 `_mindlm_v3_initialized` 幂等标记确保绑定权重和重载模型不被二次改写。
- **残差出口投影缩放**：每层注意力出口（`wo` / `out_proj`）与所有 FFN/专家出口（`w2`）按 $0.02 / \sqrt{2 \times n\_layers} = 0.02 / \sqrt{48} \approx 0.002887$ 初始化，稳定 24 层深残差流方差。
- **GatedDeltaNet 状态参数**：`A_log = log(Uniform(0, 16))`、`dt_bias = inv_softplus(exp(Uniform(log 0.001, log 0.1)))`，两者均标记 `_no_weight_decay = True`，优化器中与 `RMSNorm` 权重一起归入 `weight_decay = 0.0` 参数组。

---

## 4. 核心模块设计详解

### 4.1 3:1 混合注意力主干

- **GatedDeltaNet（18 层）**：
  - 采用完整预测-残差更新规则（Delta Rule）：每个时间步先以门控系数 $e^{g_t} \in (0, 1)$ 衰减旧记忆 $S_{t-1}$，再用 $k_t$ 读出当前预测值 $k_t^\top S_{t-1}$，仅将预测残差 $\beta_t (v_t - k_t^\top S_{t-1})$ 写回状态矩阵 $S_t \in \mathbb{R}^{128 \times 128}$（FP32 累积）。
  - 局部位置感知由 `Conv1d(groups=3072, kernel_size=4)` + `SiLU` 提供，因此 GDN 层**不加 RoPE**。
  - CUDA 训练和长序列 prefill 自动走 FLA `chunk_gated_delta_rule`（`chunk_size=64`，kernel 内部融合 Q/K L2Norm 与 $1/\sqrt{128}$ 缩放）；调用点用 `@_disable_compile` 隔离，使前后的线性投影、`conv1d`、`softplus` 与 `gated_norm` 均可被 `torch.compile` 融合。
- **标准 GQA Attention（6 层）**：
  - 每 4 层布置 1 层，负责跨长距离的精确键值检索（如复制、实体指代、长程依赖）。
  - 采用 4:1 GQA（16 Q heads / 4 KV heads）压缩 KV Cache 至 1/4；使用**实数 `(cos, sin)` RoPE**（取代复数 `view_as_complex`，避免 Inductor 复数算子回退），训练与无 cache prefill 走已注册 `@torch.library.custom_op` 的 `mindlm::flash_attn_4_causal_fwd/bwd`（编译期 0 graph break）。

### 4.2 全层细粒度 Dropless MoE

- **FP32 路由与序列级均衡**：`MoEGate` 显式关闭 `autocast` 在 FP32 下计算路由 logits 与 softmax，防止 BF16 下 128 路专家竞争出现排序抖动或下溢；`seq_aux=True` 在单条序列内统计各专家频率与平均路由概率的内积并乘以 `aux_loss_alpha=0.001`，避免 batch 级统计掩盖序列内坍缩。
- **CUDA `torch._grouped_mm` 零同步路径**：
  - 当满足 CUDA + `torch._grouped_mm` 可用 + BF16 + `dropout=0` + 16-byte 对齐（`dim % 8 == 0` 且 `moe_intermediate_size % 8 == 0`）时，自动启用零 host-sync 路径：
    1. `argsort(routes.int32(), stable=False)` + 固定长度 `scatter_add_` + `cumsum(int32)` 计算专家偏移 `offs`（彻底消除 `aten::nonzero` 与 `aten::bincount` 的 host sync 与 graph break）；
    2. 将每层 128 专家的 `w1` 与 `w3` 合并为 `w13 [128, 672, 2048]`，一次 `torch._grouped_mm` 同时算出 `gate` 与 `up`，省去一半 `grouped_x` HBM 读带宽；
    3. 经 `SiLU(gate) * up` 后再做一次 `w2 [128, 2048, 336]` 的 `torch._grouped_mm`，按 FP32 路由权重 `index_add_` 写回并与共享专家相加。
  - 单卡 H100 主 shape（`N=32768`）实测：单层 `Checkpoint+Backward` 从原 Python 循环的 **`161.02 ms` 降至 `30.91 ms`（5.21×）**，且均匀分布、Zipf 倾斜分布与含空专家边界的 `out_rel_rms` 与 `dw_rel_rms` 均为 `0.0`（空专家梯度严格为 `0`）。
- **无痛回退**：CPU、FP32 或非 8 对齐测试 shape 自动回退到原始逐专家参考循环，确保 CPU 单测、旧 PyTorch 与 HF 推理 100% 兼容。

### 4.3 混合精度契约

| 组件 / 数据流 | 计算 / 存储精度 | 原因 |
| :--- | :--- | :--- |
| 模型主权重（Master Weights） | FP32 | 保证小学习率更新精度与 AdamW 数值稳定 |
| 残差流（Embedding 输出、`RMSNorm` 输出、Block 输入输出） | BF16（`autocast` 开启时） | 消除隐藏的 FP32 残差流泄漏，减少各层 Linear 重复 FP32→BF16 转换 |
| `RMSNorm` 内部方差/权重乘、GDN 状态 `S`、MoE Router/加权累加、CE `log_softmax` 与 `dW` 累加 | FP32 | 防止归一化、长程递推、128 路路由与 151K 词表交叉熵出现下溢或舍入漂移 |
| Attention (FA4)、GDN 投影、MoE Grouped GEMM、LM Head GEMM | BF16 Tensor Core | 吃满 H100 BF16 算力 |

---

## 5. 设计亮点与关键取舍（Trade-offs）

### 5.1 架构层取舍

| 维度 | 当前选择 | 收益 | 代价与约束 |
| :--- | :--- | :--- | :--- |
| **注意力比例** | 18 层 GDN + 6 层 GQA（3:1） | 3/4 层为线性复杂度，推理状态恒定、长序列显存与计算大幅降低；保留 1/4 全注意力保底精确召回 | 6 层全注意力仍需 RoPE 与 KV Cache，长上下文延展时需对这 6 层做 RoPE 扩展 |
| **MoE 粒度** | 全 24 层 128 路由专家 Top-8 + 1 共享专家 | 细粒度专家组合空间远大于粗粒度 8-expert MoE；共享专家吸收通用语言知识，缓解路由抖动 | 参数总量达 9,531 个张量；若无 Grouped GEMM，逐专家循环会产生百万级 kernel launch |
| **专家宽度对齐** | `moe_intermediate_size = 336`（`16 × 21`） | 精准贴合总参 7B / 激活 1B 预算，且满足 H100 CUTLASS BF16 `grouped_mm` 的 16-byte（8 元素）对齐硬约束 | 非 64/128 对齐，在极小 batch 推理时 tile 利用率略逊于 512 整数倍 |
| **词表与绑定** | `vocab_size = 151,669`（Qwen3）+ `tie_word_embeddings=true` | 中英/代码压缩率高，与项目 0.3B-QwenTK 对照体系及 SFT 模板统一；共享权重节省 `310.6M` 参数（~1.24 GB FP32） | 词表投影成为优化后第一大剩余 GPU 热点（占 32.7% GPU 时间），训练期必须做 chunked CE 避免显存爆炸 |

### 5.2 系统与工程取舍

1. **MoE 权重保留 128 个独立 `nn.Linear`（而非改为 3D 融合参数）**
   - 单卡 H100 实测：3D 融合参数 `w13/w2` 的单层 `Ckpt+Bwd` 为 `28.06 ms`，保留 128 个独立 `nn.Linear` 并在前向 stack 为 `30.91 ms`（仅差 `2.85 ms` ≈ 9%）。
   - **取舍**：为了 **100% 兼容历史 7B checkpoint、HF `export_model.py`（9,530 safetensors keys）与全部单元测试**，当前选择保留 128 独立权重；若未来需要进一步压榨最后 ~8–10% 吞吐，可通过 3D 参数 + `state_dict` 双向 hook 升级。
2. **逐层 `TransformerBlock` 编译（而非整模型单图 `torch.compile`）**
   - 7B-A1B 共有 9,531 个权重张量与 18 个 FLA custom kernel，整模型单图追踪极易编译超时；改为在每个 `TransformerBlock` 上挂 `_compiled_block_forward`（不改写 `nn.Module` 子树），并附带静态 shape guard（非标准 shape 或 `eval()` 自动走 eager）。
   - **收益**：单层 MoE 显存从 `12.50 GiB` 砍半至 **`6.22 GiB`**、8 卡端到端再提速 **1.52×**，且 `weights.pt` 保持 **0 个 `_orig_mod.` 前缀**、彻底消除 EOF 尾步重编译。
3. **ZeRO-1 路径移除 DDP 包装，改用窗口末单次 128 MiB 分桶 `SUM` All-Reduce**
   - PyTorch DDP 在 `gradient_as_bucket_view=True` 下开启 `no_sync()` 会额外分配第二份 26 GiB 梯度缓冲导致 OOM；此前禁用 `no_sync()` 又导致 `accum=16` 时每步重复做 **16 次 26 GiB 全量 All-Reduce**（12.5s/step）。
   - **解法**（[pipeline/trainer.py](../../../pipeline/trainer.py)）：在 `zero_stage=1` 下直接跳过 DDP 包装，初始化 broadcast 权重，前 15 个 microbatch 零通信本地累积，窗口末用单个可复用 128 MiB buffer 做一次分桶 `SUM` All-Reduce（通信降 **16×**、零 26 GiB 额外缓冲），并用极小 `int8` bitmap 精确保留全局未激活专家 `grad=None` 语义。
   - **实测避坑**：无 DDP 时发现 `ZeroRedundancyOptimizer.zero_grad(set_to_none=True)` 只清空本地 1/8 分片梯度（残留 22.9 GiB 梯度），且 `train()` 局部变量 `grads` 持续持有 26 GiB 引用；通过统一 `self._zero_grad()`（同时清 `optimizer` 与 `model` 全部 `.grad`）+ `del grads` 彻底解决，峰值显存从 90+ GiB OOM 稳定降至 **`71.3 GiB`**。
4. **单遍 100B+ 预训练采用在线 Parquet Row-Group 流式打包（替代离线 `.bin` 全量预分词）**
   - 离线将 100B+ tokens 写入 `uint32 .bin` 需数小时预处理 + ~450 GB 磁盘，单遍训练只读一次；改为 [pipeline/parquet_stream.py](../../../pipeline/parquet_stream.py) 5 秒扫完 338 个 Parquet footer 生成 manifest + 1,024 篇静态冻结验证集，训练期按 Row-Group 全局 PCG64 打乱、按 token 缺口精确维持 85:15 配比、后台线程批量调用 Rust fast tokenizer 预取，并随 batch 携带 O(1) 精确断点续训快照。
   - 实测单进程吞吐达 **`476.8k tok/s`**（单卡 GPU 需求的 27×），正式 8×H100 运行 `u2..1257` 零抖动（`min 32.01s / median 33.63s / max 35.46s`）。

---

## 6. 训练策略与实战配置

### 6.1 分布式、显存与算子策略（8×H100 96GB 推荐配置）

| 配置项 | 推荐值 | 说明与实测边界 |
| :--- | :--- | :--- |
| 分布式策略 | 8×H100 `zero_stage=1`（无 DDP 分桶同步） | 静态显存：权重 `26.1 GiB` + 梯度 `26.1 GiB` + ZeRO-1 优化器分片 `6.5 GiB` ≈ `58.8 GiB` |
| 激活检查点 | `--gradient_checkpointing all` | 实测峰值 `71.3–77.2 GiB / 95.8 GiB`（安全余量 ~18–24 GiB）；**禁止使用 `linear_attn`**（6 层 Attention 不重算导致 u1 涨至 `88.6 GiB`、u2 OOM） |
| 词表损失分块 | `--loss_chunk_tokens 4096`（`_FusedChunkedLinearCE`） | 单遍计算 logits + FP32 CE + `dh`/`dw`，消除 `checkpoint` 重算与 64× `aten::add_` |
| 图编译 | `--compile` | 自动启用逐层 `TransformerBlock` 编译与静态 shape guard |
| 环境变量 | `NCCL_NVLS_ENABLE=0`、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`、`OMP_NUM_THREADS=4`、`RAYON_NUM_THREADS=4`、`TOKENIZERS_PARALLELISM=true` | 避免 NVLS 异常与显存碎片，同时释放 8 进程 Rust 批量分词并行度 |

### 6.2 超参、优化器与数据配方对照

| 项目 | FineWeb-Edu 10BT（已完成） | SmolLM Corpus 100BT（正式运行中） |
| :--- | :--- | :--- |
| 运行标识 | `pretrain-7b-a1b-qwentk-10bt-20261215` | `pretrain-7b-a1b-smollm-100bt-20261220` |
| 数据后端与配比 | 离线 `MegatronIndexedBackend`（FineWeb-Edu 100BT） | 在线 `ParquetStreamBackend`（`fineweb-edu-dedup` 85% + `cosmopedia-v2` 15%） |
| 验证集 | 1,024 篇 heldout（`1,008,719` 监督 tokens） | 1,024 篇静态冻结 heldout（两源各 512 篇，源自末位排除分片） |
| 全局 Batch | `16 × 16 × 8 = 2,048` 序列（`4,194,304 tok/update`） | 同左（`4,194,304 tok/update`） |
| 总预算与步数 | `10.00B` tokens（`2,384` updates） | **`100.00B` tokens（`23,842` updates）** |
| 学习率调度 | Cosine `5e-4 → 5e-5`（`min_lr_ratio=0.1`），`warmup=100` | Cosine `5e-4 → 5e-5`（`min_lr_ratio=0.1`），`warmup=500` |
| 优化器与裁剪 | `AdamW(betas=(0.9, 0.95), wd=0.1)`, `grad_clip=1.0` | 同左 |
| 评测 / 保存频率 | `eval=250`, `save=500`（5 份 × 84 GB ≈ 421 GB） | `eval=500`, `save=2000`（12 份 × 84 GB ≈ 1.0 TB，安全适配 `/data` 余量） |
| W&B 监控 | 离线 + 宿主 live-sync | 容器 `--network none` + 宿主从 step 0 起 `wandb beta sync --live` |

### 6.3 实测吞吐演进与瓶颈转移

在 `h100-03` 8×H100、`batch=16 × accum=16`（`4.19M tok/update`）同口径下：

| 阶段 | 配置要点 | 稳态单步耗时 | 稳态吞吐 | 相对 12-15 加速 | 100B 预计耗时 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 12-15 历史基线 | 旧主干，离线 `.bin`，`chunk=512`，DDP 16× All-Reduce | `130.36 s` | `32.2k tok/s` | `1.00×` | `~36.0 天` |
| Stage 1 基线 | 合入 BF16 残差流/RMSNorm、实数 RoPE、FA4 custom_op | `117.63 s` | `35.7k tok/s` | `1.11×` | `~32.5 天` |
| Stage 2 实验 A | + `torch._grouped_mm` + Fused CE `4096` + ZeRO-1 单次分桶同步（Eager） | `46.75 s` | `89.7k tok/s` | `2.79×` | `~12.9 天` |
| Stage 2 实验 B | + 逐层 `--compile`（离线 `.bin` 实测） | **`30.71 s`** | **`136.6k tok/s`**（峰值 `139.3k`） | **`4.24×`** | **`~8.5 天`** |
| **当前 100B 正式跑** | 实验 B + 在线 Parquet 流式 85:15 混合（`u2..1257` 实测均值） | **`33.61 s`** | **`124.8k tok/s`** | **`3.88×`** | **`~9.2 天`** |

**Profiler 热点转移（Rank-0，`batch=16 × accum=4` 整步对照）**：
- GPU 活跃并集占比：**`41.66% → 86.46%`**（`+44.8 pp`）；CUDA kernel launch 数：**`1,123,690 → 192,980`**（`-5.8×`）。
- 各模块绝对 GPU 耗时变化：
  - **MoE**：`9,494 ms (47.1%) → 1,754 ms (23.4%)`（**5.4× 加速**，`aten::nonzero` 7.3s CPU 开销彻底归零）
  - **NCCL 通信**：`3,128 ms (15.5%) → 350 ms (4.7%)`（**8.9× 加速**，`accum=16` 下通信降 16×）
  - **LM Head + Chunked CE**：`3,745 ms (18.6%) → 2,450 ms (32.7%)`（**1.53× 加速**，现为第一大剩余热点）
  - **GatedDeltaNet (18 层)**：`1,706 ms → 1,144 ms (15.3%)`；**StdAttn (6 层)**：`423 ms → 78.5 ms (1.05%)`；**Other / Optimizer**：`21.7% / 1.2%`。
- **后续潜在提速方向**：若下一代训练需进一步突破 `150k–180k tok/s`，首要目标为 **Triton/Liger Fused Linear Cross-Entropy（攻克 32.7% LM Head 热点）** 与 **MoE 3D 融合参数（消除 128 权重 stack 及部分 Other 拷贝开销）**。

---

## 7. 推理缓存与 HF 导出规范

### 7.1 混合推理缓存（`MindLMCache`）

`MindLM.forward(..., use_cache=True)` 返回不可变的 `MindLMCache(seq_length, layers)`，按层类型分别维护两种缓存结构：
- **18 层 GatedDeltaNet（`GatedDeltaNetCache`）**：固定大小的因果卷积历史 `conv_state [B, 3072, 3]` + FP32 递推状态 `recurrent_state [B, 8, 128, 128]`，**显存占用与生成长度无关（O(1)）**。
- **6 层标准 GQA Attention（`AttentionCache`）**：原生 4-head KV Cache `key/value [B, T_past, 4, 128]`（仅在 SDPA 回退时 `repeat_kv` 展开，存储不膨胀）。

### 7.2 Checkpoint 与 HuggingFace 导出规范

- **训练原子 Checkpoint**：每份 `checkpoints/update_XXXXXXXX/` 包含 `weights.pt`（`9,531` 个 FP32 tensors，`28.05 GB`，0 个 `_orig_mod.` 前缀）、8 份分片 ZeRO-1 优化器状态 `optim_rank0000..0007.pt`（合计 `~56.09 GB`）、`train_state.pt`、`COMMIT_MANIFEST.json` 与 `checksums.json`。
- **HF 导出**（[scripts/export_model.py](../../../scripts/export_model.py)）：将 `weights.pt` 导出为标准 `model.safetensors`（BF16 约 `13.37 GB`，`9,530` keys，自动去除与 `tok_embeddings.weight` 绑定的重复 `output.weight`），附带 `modeling_mindlm.py`、`config.json` 与 `qwen3_tokenizer`，支持 `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` 直接加载；在无 CUDA / FLA / FA4 的推理环境中，GDN、Attention 与 MoE 均自动回退至纯 PyTorch 等价实现。
