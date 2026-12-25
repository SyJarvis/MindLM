# MindLM-7B-A1B（7.01B 总参 / 0.75B 非嵌入激活参）预训练优化对比报告

> 创建日期：2026-12-21\
> 测试硬件：`h100-03`（8× NVIDIA H100 96GB），镜像 `zrk/mindlm-pretrain:20261127-cu130-fa4`（PyTorch `2.13.0+cu130`、Triton `3.7.1`、FA4、FLA）\
> 目标模型：`mindlm_7b_a1b_qwentk`（24 层：18 GDN + 6 GQA，全层 128 路由专家 Top-8 + 1 共享专家，`vocab=151,669`，`seq=2048`，总参 `7,010,357,536` / 激活参 `1,064,931,616` / 非嵌入激活参 `754,313,504`）\
> 相关代码提交：`9a89b8a`、`1f8a2d0`、`1a20fc1`

---

## 1. 核心结论速览

通过 **MoE 原生 `torch._grouped_mm`（`w13` 合并）+ 单遍零重算 Fused Chunked Linear CE + ZeRO-1 单次分桶 All-Reduce + 逐层 `--compile`** 四项核心优化，在 8×H100 相同全局 Batch（`batch=16 × accum=16 × 8 = 4,194,304 tok/update`）下：

- **离线 `.bin` 同口径稳态加速**：从 2026-12-15 历史正式跑的 **`32.2k tok/s`（`130.36 s/step`）** 提升至 **`136.6k tok/s`（`30.71 s/step`，峰值 `139.3k`）**，端到端提速 **`4.24×`**（相对 Stage 1 基线 `35.7k tok/s` 提速 **`3.83×`**）；Peak VRAM 从 `77.8 GiB` 反而降至 **`71.3 GiB`**。
- **在线 Parquet 85:15 流式正式 100B 预训练**：在零额外 ~450 GB 磁盘拷贝、零数小时离线预分词的前提下，前 `1,573` 步实测稳态 **`124.8k tok/s`（`33.61 s/step`，极低抖动）**，相对历史基线提速 **`3.88×`**，100B tokens 总训练周期从 **`~36.0 天`** 压缩至 **`~9.2 天`**（10B 节点预计 `~22.4h` vs 历史 `86.24h`）。
- **GPU 效率质变**：Rank-0 Profiler 实测 GPU 活跃并集占比从 **`41.66%` 跃升至 `86.46%`（`+44.8 pp`）**，CUDA kernel launch 数减少 **`5.8×`**（`1,123,690 → 192,980`）。

---

## 2. 端到端优化演进对比（8×H100，`4.19M tok/update`）

| 阶段 / 实验 | 数据后端 | 核心配置变化 | 稳态单步耗时 | 稳态吞吐 | 相对 12-15 加速 | 相对 Stage 1 加速 | Peak VRAM (alloc / resv) | 100B 预计耗时 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **历史 12-15 正式跑** | 离线 `.bin` | 旧主干，Python MoE 循环，`chunk=512`，DDP 16× All-Reduce | `130.36 s` | `32.2k tok/s` | `1.00×` | — | — | `~36.0 天` |
| **Stage 1 基线** | 离线 `.bin` | 合入 0.3B 通用优化（BF16 残差/RMSNorm、Real RoPE、FA4 custom_op、`foreach`） | `117.63 s` | `35.7k tok/s` | `1.11×` | `1.00×` | `77.8 / 82.7 GiB` | `~32.5 天` |
| **Stage 2 实验 A（Eager）** | 离线 `.bin` | + `torch._grouped_mm` MoE + `_FusedChunkedLinearCE(4096)` + ZeRO-1 单次分桶同步 | `46.75 s` | `89.7k tok/s` | `2.79×` | `2.52×` | `75.8 / 78.4 GiB` | `~12.9 天` |
| **Stage 2 实验 B（Compile）** | 离线 `.bin` | + 逐层 `TransformerBlock` `--compile`（带静态 shape guard） | **`30.71 s`** | **`136.6k tok/s`**（峰值 `139.3k`） | **`4.24×`** | **`3.83×`** | **`71.3 / 73.7 GiB`** | **`~8.5 天`** |
| **原生零补丁终验** | 离线 `.bin` | 直接运行 `pipeline.cli train`（无任何 wrapper 补丁，u2 稳态） | **`30.28 s`** | **`138.5k tok/s`** | **`4.30×`** | **`3.88×`** | `~71.3 GiB` | **`~8.4 天`** |
| **Stage 3–4 正式 100B 跑** | **在线 Parquet** | 实验 B + 在线 Row-Group 85:15 流式打包（`u2..1257` 实测均值） | **`33.61 s`** | **`124.8k tok/s`** | **`3.88×`** | **`3.50×`** | `77.2 GiB` | **`~9.2 天`** |

---

## 3. 单卡 MoE Grouped GEMM 算子选型对比（Stage 2A）

在 `h100-03` GPU 0、真实主训练 shape（`B=16, T=2048, N=32768, D=2048, E=128, top8, I=336, shared=672`）下，对比了 4 种实现（均检验均匀路由、Zipf 倾斜路由与含空专家边界）：

| 候选方案 | Compile 图/断点数 | Forward (ms) | Fwd+Bwd (ms) | Ckpt+Bwd (ms) | Peak Alloc (GiB) | 相对 Baseline 0 (Ckpt+Bwd) | 正确性结论 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Baseline 0（生产 128 专家循环）** | — | `33.18` | `103.48` | `161.02` | `9.01` | `1.00×` | 参考基线 |
| **Candidate B（H100 Triton 3D, compile）** | `1 / 1` | `11.84` | `42.04` | `53.85` | `6.20` | `2.99×` | 主 shape `dw2_rel_rms=0.27`（淘汰） |
| **Candidate A2（`_grouped_mm` 128-stack, eager）** | — | `15.76` | `36.46` | `51.92` | `12.50` | `3.10×` | 全部 `out/dw_rel_rms = 0.0`，空专家 `dW = 0.0` |
| **Candidate A2（`_grouped_mm` 128-stack, compile）** | **`1 / 0`** | `9.97` | `21.09` | **`30.91`** | **`6.22`** | **`5.21×`** | **已采纳**：100% 保留原有 `state_dict` 与 HF 导出兼容 |
| **Candidate A1（`_grouped_mm` 3D 融合, compile）** | `1 / 0` | `8.52` | `19.25` | `28.06` | `6.22` | `5.74×` | 备选：比 A2 快 ~9%，但需改 `state_dict` 结构 |

**关键结论**：
- PyTorch 2.13 原生 `torch._grouped_mm`（CUTLASS Hopper WGMMA）支持完整 BF16 前向与原生反向（含奇数 token 数与空专家严格 `dW=0`），全面击败手写 Triton 候选。
- 开启 `torch.compile` 后，Inductor 将 `grouped_x` 切片、`w13` 合并、SwiGLU 与加权 `index_add_` 深度融合，**单层显存直接砍半（`12.50 → 6.22 GiB`）且再快 `1.68×`**。

---

## 4. Rank-0 Profiler 深度对比（优化前 vs 优化后）

同口径 `batch=16 × accum=4`（Rank-0 整步 update 3，离线解析完整 trace）：

| 指标 / 模块 | Stage 1 优化前 (`prof_a4`) | Stage 2C 优化后 (`prof_opt_a4`) | 变化 / 加速比 |
| :--- | ---: | ---: | :--- |
| Profiler 整步窗口 | `43.712 s` | **`8.661 s`** | **5.05× 更短** |
| **GPU Active 比例（并集/墙钟）** | `41.66%` | **`86.46%`** | **+44.8 pp** |
| CUDA Kernel Launch 次数 | `1,123,690` | **`192,980`** | **减少 5.8×** |
| CPU Self 总耗时 | `36,397 ms` | **`8,833 ms`** | **减少 4.1×**（`aten::nonzero` 7.36s 归零） |
| **MoE 路由与专家计算** | `9,494 ms` (`47.1%`) | **`1,754 ms`** (`23.4%`) | **5.4× 加速** |
| **NCCL 通信** | `3,128 ms` (`15.5%`) | **`350 ms`** (`4.7%`) | **8.9× 加速**（`accum=16` 下通信降 16×） |
| **LM Head + Chunked CE** | `3,745 ms` (`18.6%`) | **`2,450 ms`** (`32.7%`) | **1.53× 加速**（跃居第一大剩余热点） |
| **GatedDeltaNet (18 层)** | `1,706 ms` (`8.5%`) | **`1,144 ms`** (`15.3%`) | **1.49× 加速**（FLA 核心仅 ~263 ms） |
| **Std Attention (6 层)** | `423 ms` (`2.1%`) | **`78.5 ms`** (`1.05%`) | **5.4× 加速** |
| **Other / Optimizer** | `1,581 / 91 ms` | `1,622 / 91 ms` | `21.7% / 1.2%` |

---

## 5. 关键工程排障与被排除的负向尝试

### 5.1 实测排查并根治的两个隐蔽 ZeRO-1 显存/数值陷阱
移除 DDP 包装改为 `_manual_grad_sync` 单次分桶同步后，初版在 update 2 触发 `89.5 GiB` OOM，经逐微步显存追踪定位到两个极隐蔽缺陷：
1. **`ZeroRedundancyOptimizer.zero_grad(set_to_none=True)` 只清空本地 1/8 分片参数的 `.grad`**，其余 7/8 参数（`~22.9 GiB`）梯度永久残留并在下一轮累加（既 OOM 又污染数值）。
2. **`trainer.train()` 中局部变量 `grads = [p.grad ...]` 在循环结束时未释放**，导致上一轮 `26.1 GiB` 梯度张量持续驻留到下一轮反向结束。

**根治**（[pipeline/trainer.py](../../../pipeline/trainer.py)）：统一改用 `self._zero_grad()`（同时执行 `optimizer.zero_grad(set_to_none=True)` 与 `model.zero_grad(set_to_none=True)`），并在缩放与范数检查后立即 `del grads`。修复后 `zero_grad` 显存稳定回落至 `32.7 GiB`，峰值稳定在 **`71.3 GiB`**。

### 5.2 被实测排除的方案
- **`--gradient_checkpointing linear_attn`（实验 C）**：仅重算 18 层 GDN、不重算 6 层 Attention，导致 u1 峰值飙升至 **`88.56 GiB`** 并在 u2 `_FusedChunkedLinearCE` 处 OOM，确认不可行；正式训练坚持 `--gradient_checkpointing all`。
- **手写 Triton Grouped GEMM（Candidate B）**：在 H100 上慢于原生 `torch._grouped_mm`（`53.85 ms` vs `30.91 ms`）且主 shape `dw2` 出现数值误差，不采用。
- **离线全量预分词 `.bin`（针对 100B+ 单遍训练）**：需数小时 CPU 预处理 + ~450 GB 额外磁盘；改用在线 Parquet Row-Group 流式后端（[pipeline/parquet_stream.py](../../../pipeline/parquet_stream.py)）5 秒完成 2.28 亿篇文档索引，单进程 `bench-io` 实测 **`476.8k tok/s`**（单卡 GPU 需求的 27×），正式跑仅多花 ~2.9 s/step 且零抖动。

---

## 6. 数值等价与全链路验收证据

- **逐步 Loss / Grad Norm 严格对齐**（同 seed、同数据序列）：
  - Stage 1 基线：`u1=12.3349 (7.420)` → `u2=12.3338 (7.442)` → `u3=12.1273 (7.808)`
  - Stage 2 实验 A（Eager）：`u1=12.3349 (7.418)` → `u2=12.3338 (7.440)` → `u3=12.1273 (7.808)`
  - Stage 2 原生零补丁终验（Compile）：`u1=12.3349 (7.418)` → `u2=12.3336 (7.438)` → `u3=12.1273 (7.807)`
- **Checkpoint / Strict Resume / HF Export 全通过**：
  - `weights.pt` 保持 **`9,531` keys**、0 个 `_orig_mod.` 前缀，与历史 7B checkpoint 键集合逐字一致；8 份 ZeRO-1 优化器分片全部 SHA-256 校验通过；
  - 从 `update_00000005` strict resume 至 `update 6`：`loss=10.9033 / gnorm=54.59` 与历史正式跑同步（`10.9031 / 54.63`）严格吻合；
  - `scripts/export_model.py` 导出 `9,530` keys BF16 `model.safetensors`（`13.37 GB`），重加载校验全绿。
- **100B 正式运行长稳验证**（`pretrain-7b-a1b-smollm-100bt-20261220`）：已连续稳定运行至 `update 1,573`（`6.60B` tokens），`val_loss` 单调收敛 `2.8382 (@500) → 2.3191 (@1000) → 2.1558 (@1500)`，`u2..1257` 单步耗时 `min 32.01s / median 33.63s / max 35.46s`，零 OOM、零 NaN、零 spike。

---

## 7. 下一阶段潜在优化方向

当前 Profiler 已把剩余瓶颈清晰指向两处：
1. **LM Head + Cross-Entropy（占 32.7% GPU）**：引入 Triton / Liger Fused Linear Cross-Entropy，避免在 chunk 内显式物化完整 `[4096, 151669]` FP32 logits 与 `log_probs`。
2. **Other（占 21.7% GPU）与 MoE 权重布局**：若未来版本允许在 `state_dict` 保存/加载层做双向切分映射，将 128 个独立 `nn.Linear` 升级为 3D 融合权重（`w13 [128, 672, 2048]`、`w2 [128, 2048, 336]`），可进一步消除 9,216 个独立权重张量的 cast/stack 与拷贝开销。
