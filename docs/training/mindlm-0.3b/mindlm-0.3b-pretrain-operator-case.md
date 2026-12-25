# MindLM 0.3B 预训练算子优化 Case

记录日期：2026-11-27。状态：**源码基线清单；尚未采集 profiler 或建立性能基线**。

## 1. 范围与证据边界

本 case 面向 `pretrain.py --data_mode streaming --model_config mindlm_0.3b` 的 CUDA 预训练路径，用于后续算子优化、数值对照和性能验收。

- 依据本地当前工作区的配置和实现，不保证与远端正在运行的代码逐文件一致。工作区包含未提交变更，正式 benchmark 应额外保存代码版本及 diff、配置和训练合同。
- 近期现场观察到 h100-03 上的 MindLM 预训练命令包含上述模式和配置；该历史观察不代表本文发布时服务器状态，也不能替代实际运行配置。
- 本文中的 shape 来自配置默认值；batch size、序列长度、loss chunk size、checkpoint 策略等以运行参数、解析后的配置和 `PRETRAIN_CONTRACT` 为准。
- 未运行 GPU benchmark，没有 kernel 时间、吞吐、带宽或加速比数据。源码调用不等同于 profiler 中的最终 CUDA kernel 名称。
- 本文不涉及此前 BOPENG 的 Hy-MT2 QAT/蒸馏任务。

源码依据：

- [模型配置](../../config/mindlm_0.3b.json)
- [模型实现](../../mindlm/modeling_mindlm.py)：`RMSNorm`、`apply_rotary_emb`、`Attention`、`FeedForward`、`TransformerBlock`、`MindLM`
- [预训练入口](../../pretrain.py)：`forward_loss`、`build_optimizer`、`PackedPretrainTrainer._optimizer_update`
- [Loss 实现](../../training_utils.py)：`masked_lm_head_loss`
- [模型配置构建](../../mindlm/config.py)及[训练说明](../pretrain.md)

## 2. 模型规格：纯 Attention，而非 GDN 混合模型

| 项目 | 当前配置默认值 |
|---|---|
| Transformer blocks | 32，全部为 `attention` |
| 隐藏维度 D | 960 |
| Query heads / KV heads | 15 / 5，GQA 分组比 3 |
| Head dimension | 64 |
| FFN intermediate dimension F | 2560 |
| 词表 V | 6400；构建配置时以实际 tokenizer 为准 |
| 最大序列长度 T | 2048；以运行时解析后的值为准 |
| Attention backend | `flash_attn_4` |
| Dropout | 0 |
| Norm epsilon | `1e-5` |
| Gradient checkpointing | `all`，可由训练参数覆盖 |
| 精度 | CUDA 训练要求 BF16 autocast，模型参数 FP32 |

旧版 0.2B 的“12 层 GDN + 4 层 Attention、dim 768”不适用于本 case。虽然配置中保留 `linear_attn_backend: fla` 等字段，但 `use_linear_attn=false` 且所有层均为 Attention，**不执行 GDN、FLA gated delta rule 或 GDN 的 depthwise Conv1d**。训练入口对 backend 字段的要求不等于该 backend 一定有实际调用。

## 3. 执行路径与 Shape

记 B 为单 rank microbatch size，T 为序列长度，N=B×T，C 为单个 LM-head loss chunk 的监督 token 数（默认上限 256）。以下是逻辑 shape，view/reshape 不一定产生独立 kernel 或内存拷贝。

```text
input_ids [B,T]
  → Embedding [B,T,960]
  → 32 × Transformer block:
      RMSNorm
      → Q/K/V projections
      → RoPE(Q,K)
      → causal GQA FlashAttention 4
      → output projection
      → residual add
      → RMSNorm
      → SwiGLU FFN
      → residual add
  → final RMSNorm [B,T,960]
  → 按 loss_mask 选择监督位置
  → 分块 LM Head [C,6400] + FP32 CE
  → loss sum
  → backward / DDP 梯度同步
  → 按全局监督 token 数归一化 / clip / fused AdamW
```

### 3.1 模型算子清单

| ID | 模块 / 算子 | 逻辑 shape 或公式 | 当前实现与融合边界 |
|---|---|---|---|
| OP-01 | Embedding | `[B,T] → [B,T,960]` | `nn.Embedding` 查表 |
| OP-02 | RMSNorm | `x × rsqrt(mean(x²)+eps) × weight` | 手写 PyTorch：FP32 归约、类型转换及逐元素操作；未显式使用 fused RMSNorm |
| OP-03 | Q projection | `[N,960] × [960,960]` | 独立无 bias `nn.Linear` |
| OP-04 | K / V projections | 各为 `[N,960] × [960,320]` | 两个独立无 bias `nn.Linear`，未 packed QKV |
| OP-05 | RoPE | Q `[B,T,15,64]`，K `[B,T,5,64]` | 转 FP32、相邻元素组成复数、复数乘位置编码、转回原 dtype；不在 FA4 内完成 |
| OP-06 | Causal GQA Attention | Q 如上，K/V `[B,T,5,64]`，输出 `[B,T,15,64]` | `flash_attn.cute.flash_attn_func(..., causal=True)`；原生传入 GQA heads，不先显式 repeat KV |
| OP-07 | Attention output projection | `[N,960] × [960,960]` | 独立无 bias `nn.Linear` |
| OP-08 | Residual add | `[B,T,960] + [B,T,960]` | 普通张量加法，未显式 add-norm 融合 |
| OP-09 | FFN gate / up projections | 各为 `[N,960] × [960,2560]` | `w1`、`w3` 分开调用，未 packed gate/up |
| OP-10 | SwiGLU activation | `silu(w1(x)) × w3(x)` | 独立 `F.silu` 和逐元素乘，未显式 fused SwiGLU |
| OP-11 | FFN down projection | `[N,2560] × [2560,960]` | 无 bias `nn.Linear` |
| OP-12 | Dropout | `p=0` | 模块存在但不执行随机丢弃；不是当前优化重点 |

投影表中的矩阵按数学乘法方向表示；`nn.Linear.weight` 的实际存储 shape 是 `[out_features,in_features]`。底层 GEMM 及其 backward 的具体 kernel 需 profiler 确认。

每次完整模型前向的静态调用数（不含 loss、反向和 checkpoint 重算）：

- RMSNorm：`32×2+1 = 65` 次。
- Attention：32 次；Q/K/V/O Linear 合计 `32×4 = 128` 次。
- FFN：`32×3 = 96` 次 Linear；32 次 SiLU 和32次门控乘法。
- Residual add：`32×2 = 64` 次。
- 这些不是 CUDA kernel 数；激活重计算会增加实际执行次数。

### 3.2 Attention 的边界

当前 CUDA、无 past cache 的训练路径直接使用 FA4，不走 `F.scaled_dot_product_attention` 或手写 softmax fallback。训练使用 `causal=True`，不使用推理的 KV cache。

Attention 类仍分配用于 fallback 的布尔上三角 mask buffer，但 FA4 训练分支不使用它。不要把该 buffer 的存在误判为训练显式物化了完整 Attention score。位置编码表的预计算也应与每步执行的 RoPE 区分。

### 3.3 Loss 算子清单

`pretrain.forward_loss` 令模型 `return_logits=False`，先得到最终 hidden states，再调用 `masked_lm_head_loss`：

| ID | 算子 | 当前实现 |
|---|---|---|
| OP-13 | 监督位置筛选 | 展平 hidden/targets/mask，`nonzero(mask>0)` 生成索引，分块 gather |
| OP-14 | LM Head | 每块 `[C,960] → [C,V]`，不是一次性物化全序列 logits |
| OP-15 | Cross Entropy | logits 转 FP32，`F.cross_entropy(..., reduction='none')` |
| OP-16 | Mask 加权与归约 | 每 token loss 乘 mask，求和；训练使用 `reduction='sum'` |
| OP-17 | Chunk checkpoint | 每块 head + CE 使用 `checkpoint(..., use_reentrant=False)`，反向重算 |

当前是**分块重计算的普通 Linear + CE，不是 fused linear-cross-entropy**。它降低词表维中间结果的保留量，但可能增加小 GEMM、kernel launch 和重算成本，需测量判断。

零监督 rank 有专门的零 loss 路径，保持必要的参数梯度连接；替换 loss 时须保留分布式尾批语义。

## 4. 反向、优化器与通信

| ID | 环节 | 当前实现 |
|---|---|---|
| OP-18 | Block checkpoint | 默认 `all`，使用非 reentrant checkpoint；反向时重算需要的前向操作 |
| OP-19 | Backward | autograd 调用 Linear、FA4、RoPE、RMSNorm、SwiGLU、CE 等对应 backward |
| OP-20 | 梯度全局归一化 | `all_reduce` 汇总监督 token 数，逐参数 `grad.mul_(world_size/token_count)` |
| OP-21 | Gradient clip | `torch.nn.utils.clip_grad_norm_`，检查非有限值 |
| OP-22 | 参数更新 | CUDA 下 `optim.AdamW(..., fused=True)`；矩阵 decay，bias/一维参数等 no-decay |
| OP-23 | 梯度同步 | `DistributedDataParallel`；当前训练循环未见 `no_sync`，不能假定累积窗口只在最后一个 microbatch 同步 |
| OP-24 | 辅助通信 | 显式 `dist.all_reduce` 汇总可用 batch、token 数、指标等 |

参数 FP32，BF16 autocast 不代表整个 block 的每个中间张量都为 BF16；例如 norm、残差及权重相乘可能影响 dtype。应在 profiling/微基准时记录真实输入输出 dtype 和 stride。训练 `GradScaler` 当前为禁用状态。

训练入口未见 `torch.compile` 调用；不能假设外围逐元素算子已经被编译器自动融合。Streaming tokenize/packing 在 CPU 数据路径，需单独记录等待时间，不混入 GPU 算子加速结论。

## 5. 候选优化 Case

以下是候选方向，**不是根据实测排出的优先级，也不是已实现的优化**。每项都必须同时评估 forward、backward、checkpoint 重算及端到端收益。

| Case | 优化对象 | 可尝试方向 | 主要约束与风险 |
|---|---|---|---|
| CASE-01 | RMSNorm / residual | fused RMSNorm；residual-add-norm | 保持 FP32 归约、eps、权重与输出 dtype 语义；add-norm 融合需兼容 block 边界和 checkpoint |
| CASE-02 | QKV projections | 合并为 `960 → 1600` 投影，再 split 为 960/320/320 | 保持 GQA layout、RoPE/FA4 可接受 stride；处理参数及 optimizer checkpoint 映射 |
| CASE-03 | RoPE | fused rotary kernel，减少 FP32/复数中间操作 | 保持当前相邻元素配对方式、位置索引及梯度语义，不能误用另一种 half-split 布局 |
| CASE-04 | SwiGLU | gate/up 打包为 `960 → 5120`；融合 SiLU 与乘法 | 测量打包后 GEMM 与切分 stride，验证 backward 和参数映射 |
| CASE-05 | LM Head + CE | fused linear CE；调整 chunk 大小 | FP32 CE、mask 权重、sum reduction、零监督 rank、共享权重梯度语义必须保留 |
| CASE-06 | Gradient update | 评估梯度缩放、clip 的 foreach / 融合方案 | 保持全局 token 加权与 clip 顺序，不破坏 fused AdamW 的语义 |
| CASE-07 | 重计算策略 | 对照 `all` 与允许的其他 checkpoint 策略 | 属于内存/计算调度优化，不是单一 kernel 优化；以显存预算约束吞吐对照 |
| CASE-08 | DDP 与数据流水 | 观察通信重叠、同步空洞、CPU tokenize 等待 | 与 GPU kernel 优化分开归因；单卡提升不等于 8 卡提升 |

FA4 已是专用 Attention 实现，可先作为固定基线；是否进一步优化 Attention 必须根据 trace 中的占比判断，不能预设它不是瓶颈。

## 6. Benchmark 与验收口径

### 6.1 固定并保存的实验条件

- GPU 型号/数量、驱动、CUDA、PyTorch、FA4、Triton 及相关包版本。
- commit、未提交 diff、解析后的模型配置、训练合同和完整命令。
- B/T/V、梯度累积、监督 token 数及 mask 分布、loss chunk size。
- 参数/激活/归约 dtype、输入 stride、是否 compile、checkpoint 策略。
- 单卡与多卡分别记录；固定输入、初始权重、随机数状态和 optimizer 初始状态。

### 6.2 正确性先行

1. 与现有实现比较 forward 输出、loss、输入梯度和参数梯度，记录最大绝对误差、相对误差等；按 dtype/归约规模预先约定容差，不要求 BF16 bitwise 一致。
2. 对照至少一次完整 optimizer update，检查参数更新、grad norm、非有限值及 weight decay/no-decay 语义。
3. 覆盖不满 batch、loss chunk 尾块、mask、零监督 rank、梯度累积和分布式尾部窗口。
4. 对 packed projection 等参数布局变更，验证旧 checkpoint 权重、optimizer 状态及保存恢复映射。
5. 用短程训练对照确认 loss 没有异常偏移，再讨论长期训练收益。

### 6.3 性能测量

- 分别记录 forward、backward、optimizer、通信和 CPU 数据等待；用 trace 确认实际 kernel 与重算次数。
- 微基准使用预热、CUDA 同步或 CUDA events、多次测量；记录中位数及波动，排除首次编译/初始化成本。
- 端到端记录 optimizer update 时间、实际监督 tokens/s、峰值 allocated/reserved 显存；同时报告显存与计算折中。
- 对比必须保持有效 batch、token 口径、checkpoint 和数据模式一致；不同策略对照应显式标注。
- 不在他人的活动训练上擅自执行 profiler 或 benchmark；占用 GPU、启动额外任务需单独获得许可。

### 6.4 现有 benchmark 的适用范围

仓库已有 [scripts/bench_train_step.py](../../scripts/bench_train_step.py)，支持 synthetic 单卡 step 测量和 `--profile`。但它目前**不能直接代表本 case 的完整预训练 step**：

- 先构造完整 logits，再走 `masked_language_model_loss`，不是 `pretrain.forward_loss` 的分块 head 路径。
- optimizer 使用普通构造方式，没有与预训练入口显式对齐 `fused=True` 和 decay 分组。
- 未复现生产训练的全局 token 梯度归一化、clip、DDP 和在线数据流水。
- `--compile` 是可选实验分支，不代表预训练默认启用 compile。

可以复用它做模型侧诊断，但正式验收应先对齐真实训练路径，或明确标注差异；本文没有修改或运行该脚本。

## 7. 结果登记模板

| 字段 | 基线 | 优化版本 |
|---|---|---|
| 版本 / diff / 环境 | 待记录 | 待记录 |
| Case ID / 变更范围 | 待记录 | 待记录 |
| B/T/累积/卡数/监督 token 数 | 待记录 | 待记录 |
| dtype / checkpoint / loss chunk | 待记录 | 待记录 |
| 输出 / loss / 梯度 / 更新误差 | 待测 | 待测 |
| forward / backward / optimizer 时间 | 待测 | 待测 |
| update 时间 / tokens/s / 波动 | 待测 | 待测 |
| 峰值 allocated / reserved 显存 | 待测 | 待测 |
| 通信和数据等待 / trace 路径 | 待测 | 待测 |
| 正确性结论 / 端到端收益 / 遗留风险 | 待验证 | 待验证 |

当前结论：**普通 PyTorch Dense Transformer 外围算子 + FA4 Attention + 分块重计算 CE + fused AdamW + DDP**。尚无实测数据可以确定优化优先级或承诺加速比。
