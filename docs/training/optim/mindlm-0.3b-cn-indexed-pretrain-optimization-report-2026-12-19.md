# MindLM-0.3B 预训练算子与管线优化实测对比报告

> 日期：2026-12-19  
> 执行集群：`h100-03`（`reexen-h100-03`，8× NVIDIA H100 96GB）  
> 训练镜像：`zrk/mindlm-pretrain:20261127-cu130-fa4`（PyTorch 2.13.0+cu130、Triton 3.7.1、flash-attn-4 4.0.0b19）  
> 关联方案：[mindlm-0.3b-cn-indexed-retrain-plan-2026-12-16.md](../mindlm-0.3b-cn-indexed-retrain-plan-2026-12-16.md)  
> 关联实验记录：[mindlm-0.3b-cn-indexed-pretrain-experiment-log-2026-12-19.md](../mindlm-0.3b/mindlm-0.3b-cn-indexed-pretrain-experiment-log-2026-12-19.md)  
> 尝试与代码详录（含成功/失败对比）：[mindlm-0.3b-pretrain-optimization-attempts-and-lessons-2026-12-19.md](./mindlm-0.3b-pretrain-optimization-attempts-and-lessons-2026-12-19.md)  
> 算子基线清单：[mindlm-0.3b-pretrain-operator-case.md](../mindlm-0.3b/mindlm-0.3b-pretrain-operator-case.md)

---

## 1. 核心结论（基于全 1 Epoch 真实完赛数据）

在**完全保持模型结构（`mindlm_0.3b`，32 层纯 Attention，320.78M 唯一参数）、词表（`mindlm_tokenizer`，vocab 6400）、数据索引（`pretrain_t2t_index`，2.263B supervised tokens）与全局有效 batch（1,024 序列 = 2,097,152 tokens/update）不变**的前提下，我们通过 **Profiler 定位 → 单卡双基线算子验证 → 三阶段无破坏优化**，完成了正式 1 epoch 预训练（`pretrain-0.3b-cn-indexed-20261219`，`train.exit=0`，`global_update=1082`）。

| 对比口径 | 优化前基线（同机同配置） | 优化后正式全量实测（1,082 updates） | 加速比 / 收益 |
|---|---:|---:|---:|
| **满步中位步时（Update 2–1077, 1,076 步）** | `4.898 s/step`（Prof3: `5.059 s`） | **`1.725 s/step`**（最佳稳态 `1.686 s`） | **2.84×**（相对 Prof3 **2.93×**，耗时 **-64.8%**） |
| **满步均值步时（含 164 次周期性抖动）** | `4.898 s/step`（Prof3: `5.059 s`） | **`1.835 s/step`** | **2.67×**（相对 Prof3 **2.76×**，耗时 **-62.5%**） |
| **满步 8 卡吞吐（中位 / 均值）** | `428,129 tok/s`（单卡 `53.5k`） | **`1,215,860`** / **`1,142,862 tok/s`**（单卡 `152.0k` / `142.9k`） | **+184.0%** / **+166.9%** |
| **有效 MFU（vs H100 BF16 989 TFLOP/s）** | `12.5%` | **`35.5%`**（中位）/ **`33.3%`**（满步均值） | **+23.0 个百分点** |
| **主体训练耗时（排除末 5 步尾批重编译）** | 推算 `~90–93 min`（~5,450 s） | **`~34m 52s`（~2,092 s）** | **~2.60×** |
| **整趟端到端墙钟（含 init/编译/4 eval/3 save/末 5 步尾批重编译）** | 推算 `~90–93 min`（原方案估 2.5–3h） | **`42m 56s`（2,576 s）** | **~2.12×**（实省 **~47–50 分钟**，端到端有效吞吐 `878.5k tok/s`） |
| **单卡峰值显存** | `14.7 GiB / 96 GiB`（闲置 85%） | **`42.7–45.0 GiB / 96 GiB`** | 换取大幅提速，仍留 **~50 GiB** 安全余量 |
| **单步 CUDA Kernel 数 / GPU 活跃比** | `56,222` / `84.2%` | **`18,096` / `96.5%`** | Kernel 数 **-67.8%**，空泡 **-92.6%** |
| **收敛质量（1 epoch `val_loss`）** | 历史 12-11 `h100-04` 2 epochs 4.53B tok：`1.9001` | **1 epoch 2.26B tok：`1.7496`（PPL 5.75）** | 半数 token 即反超 `-0.1505`，零 NaN / 零发散 |

> **关键发现（正式全量暴露出的隐性尾部长尾）**：正式 run 全程 `42m 56s`（`2,576 s`）中，1,076 个满步合计仅用 **`32m 54s`（1,974.5 s）**，初始化 + 4 次 eval + 3 次 checkpoint 仅约 **`1m 12s`**，而最后 **5 个尾步（Update 1078–1082）因 EOF 变长/dummy 批触发 13 次 `torch.compile` 动态 shape 重编译，单独消耗了 `8m 04s`（483.9 s，占总耗时 18.8%）**。详见第 6 节与第 7 节改进建议。

---

## 2. 基准口径与测试环境

- **模型规模与 FLOPs 口径**：`mindlm_0.3b`（`dim=960, n_layers=32, n_heads=15, n_kv_heads=5, head_dim=64, hidden_dim=2560, vocab=6400, max_seq_len=2048`，全部为标准 causal GQA Attention），唯一参数量 `320,779,200`（`tok_embeddings` 与 `output` 绑定权重；不计绑定重复为 `326,923,200`）。按常规有效训练 FLOPs 口径 `6N + 6LdS ≈ 2.302 GFLOP/tok` 计算 MFU（不计 gradient checkpointing 带来的额外重算 FLOPs）。
- **优化前基线来源**：同集群 `h100-03`、同镜像、同数据索引、同全局 batch（`16×8=1024`）下的两轮未优化实测：
  - `pretrain-0.3b-cn-indexed-warmup2-20261219`：Update 1 `9.413s`、Update 2 稳态 **`4.8984 s`**（`428,129 tok/s`，显存 `14,663 MiB`）；
  - `pretrain-0.3b-cn-indexed-prof3-20261219`：Update 2 `5.070s`、Update 3（Profiler 采集）**`5.059 s`**（`414,511 tok/s`）。
- **数值一致性校验**：所有阶段均以相同随机种子（`seed=1337`）和数据顺序逐 step 对照 `loss`、`grad_norm_pre_clip`、`rank_batch_hash` 及导出 `weights.pt` 兼容性。

---

## 3. 逐阶段优化迭代与加速归因

| 阶段 | 实验标识 | 核心改动 | 稳态步时 | 8 卡吞吐 | 相对上阶段 | 相对初版 | 峰值显存/卡 |
|---|---|---|---:|---:|---:|---:|---:|
| **基线** | `warmup2` / `prof3` | `GC=all`, `16×8`, `chunk=1024`, Eager | `4.898 s` (`5.059 s`) | `428k` (`415k`) | — | **1.00×** | `14.7 GiB` |
| **阶段 1A** | `probe-stage1-gc-off-16x8` | `GC=off` + `chunk=8192` + 训练循环去同步与字节级 batch hash | `3.385 s` | `620k` | `1.45×` | **1.45×** | `62.5 GiB` |
| **阶段 1B** | `probe-stage1-gc-off-32x4` | Eager 下测试 `32×4`（显存触顶 93.1 GiB） | OOM | — | — | — | `>93.1 GiB` |
| **阶段 1C** | `probe-stage1-compile` | 开启 `--compile`（尚含 41 处 CUTLASS 断图 / 136 重编译 / 复数回退） | `2.105 s` | `996k` | `1.61×` | **2.33×** | `40.0 GiB` |
| **阶段 2** | `probe-stage2-compile-16x8` | 实数 `(cos, sin)` RoPE + FA4 `@torch.compiler.disable` + BF16 输出契约 `RMSNorm` | `1.819 s` | `1,153k` | `1.16×` | **2.69×** | `43.5 GiB` |
| **阶段 3（短程）** | `probe-stage3-fullgraph-16x8` / `verify15` | FA4 `@torch.library.custom_op` + BF16 残差流 + 全监督零同步 Loss + `chunk=32768` + `max_inflight=128` | `1.692 s`（15 步中位） | `1,239k` | `1.08×` | **2.90×** | `42.7–45.0 GiB` |
| **阶段 3（全量）** | **`pretrain-0.3b-cn-indexed-20261219`** | **同阶段 3，完整跑完 1 epoch（1,082 updates / 2.263B tok）** | **`1.725 s`（满步中位）**<br>**`1.835 s`（满步均值）** | **`1,216k`（中位）**<br>**`1,143k`（均值）** | — | **2.84×（中位）**<br>**2.67×（均值）** | **`45.0 GiB`** |

---

## 4. Profiler 算子级耗时结构变化（优化前 vs 优化后）

对比优化前（`prof3`，Update 3 墙钟 `5.060 s`）与阶段 3 优化后（`probe-stage3-prof-best`，Update 4 墙钟 `1.709 s`）的同口径 PyTorch Profiler 聚合结果：

| 类别 | 优化前 Prof3（GPU 合计 `4,191 ms`） | 优化后 Prof-I（GPU 合计 `1,635 ms`） | 耗时变化 | 说明 |
|---|---:|---:|---:|---|
| **Elementwise + Cast/Copy + Reduce + SiLU** | **2,743.0 ms（65.5%）** | **481.5 ms（29.4%）** | **-82.4%（快 5.70×）** | Triton 融合 norm/RoPE `263.0ms` + SiLU `137.8ms` + Eager `80.7ms`；其中 `add<float>` 由 `57.4ms` 降至 `14.1ms` |
| **GEMM（cuBLAS nvjet）** | 929.6 ms（22.2%） | **749.2 ms（45.8%）** | -19.4% | 消除 GC 前向重算；主要 GEMM 实测达 660–760 TFLOP/s（H100 峰值 67–77%） |
| **FlashAttention-4（fwd + bwd）** | 421.8 ms（10.1%） | **342.0 ms（20.9%）** | -18.9% | 消除 GC 前向重算（fwd 调用 `512 → 256`） |
| **NCCL AllReduce** | 59.3 ms（1.4%） | 62.3 ms（3.8%） | +3.0 ms | 通信始终非瓶颈（<4%） |
| **CPU 发射与同步墙钟空泡** | ~800 ms（15.8% 墙钟） | **~59 ms（3.5% 墙钟）** | **-92.6%** | `Self CUDA / Wall` 从 `84.2%` 提升至 **`96.5%`** |
| **单步 CUDA Kernel 发射总数** | `56,222` | **`18,096`** | **-67.8%** | `CompiledFunction` 亦由阶段 2 的 `1,552` 降至 `352`（DDP bucket 边界切分） |

---

## 5. 具体优化措施明细

### 5.1 模型算子与编译友好重构（[mindlm/modeling_mindlm.py](../../../mindlm/modeling_mindlm.py)）
1. **FA4 `@torch.library.custom_op` 全图封装**：将 `flash_attn.cute.interface._flash_attn_fwd` / `_flash_attn_bwd` 封装为 `mindlm::flash_attn_4_causal_fwd` / `bwd`（含 `register_fake`、`register_autograd`、重复导入防护及 mock/CPU fallback），将 Dynamo 断图从 `41 → 0`，Update 1 重编译从 `136 → 0`。
2. **复数 RoPE 改为实数 `(cos, sin)` 实现**：移除 `torch.view_as_complex` / `view_as_real`，改用精确等价的相邻维实数旋转并预缓存 `_rope_cos_sin`（训练前预热，向后兼容 `complex64 pos_cis`），彻底消除 Inductor 无法代码生成复数算子的回退。
3. **`RMSNorm` 统一 BF16 输出契约**：原实现 `self._norm(x.float()).type_as(x) * self.weight` 在 BF16 autocast 下与 FP32 master weight 相乘会隐式提升回 FP32（导致下游 5 个 Linear 重复做 FP32→BF16 cast，且 Inductor 下存在 `dweight` 数值偏差）；改为 `(self._norm(x.float()) * self.weight.float()).to(out_dtype)` 后，autocast 下直接输出 BF16 并消除冗余转换。
4. **BF16 残差流**：`tok_embeddings` 在 `autocast(bfloat16)` 下默认输出 FP32，导致 32 层残差流全程携带 2× 字节宽度的 FP32；改为在 autocast 启用时将 embedding 输出转为 `out_dtype`（BF16），减半 32 层残差读写带宽。

### 5.2 训练循环、同步消除与 Loss 快路径（[pipeline/trainer.py](../../../pipeline/trainer.py)、[pipeline/cli.py](../../../pipeline/cli.py)、[training_utils.py](../../../training_utils.py)）
1. **消除每步 ~290 次逐参数同步**：将逐参数 `param.grad.mul_(grad_scale)` + `torch.isfinite(param.grad).all()` 循环改为单次 multi-tensor `torch._foreach_mul_` + 单次 `torch._foreach_norm(..., ord=inf)` 有限性检查。
2. **合并 microbatch 统计与去重 EOF 通信**：取消每 microbatch 2 次 `.item()` 同步（16 次/步），改为 GPU 端累加并在窗口末尾合并为 1 次 `all_reduce` + 1 次同步；复用相邻 microbatch EOF 检查结果，减少每步 8 次冗余 `all_reduce`。
3. **字节级 `rank_batch_hash`**：用 `hashlib.sha256` 直接哈希连续张量原始字节，替代每步对 786,432 个整数做 `.tolist()` + `json.dumps`，提速两个数量级并保持完全确定性。
4. **`masked_lm_head_loss` 全监督零同步快路径**：为预训练满块新增 `all_supervised=True`，跳过 `mask_sum.item()` 和 `torch.nonzero()`（消除每步 16 次 CUDA→CPU 同步与 gather 拷贝），仍保留 `checkpoint` 不存词表级激活；将 `loss_chunk_tokens` 从 `1024` 调至 `32768`（vocab 6400 仅 1 chunk）。
5. **异步 H2D 与可选 `--compile`**：CUDA 输入启用 `pin_memory()` 配合 `non_blocking=True`；新增不改写 `training_contract` 的 `--compile` 参数，保持旧 checkpoint 与导出脚本 100% 兼容。

### 5.3 训练配置再平衡（[mindlm-0.3b-cn-indexed-retrain-plan-2026-12-16.md](../mindlm-0.3b-cn-indexed-retrain-plan-2026-12-16.md)）
- 关闭 `gradient_checkpointing`（`all → off`）：充分利用 96GB H100 空余显存，消除 32 层前向重算（约省 1/3 计算量与一半前向 kernel 数）。
- `max_inflight` 从 `32` 提至 `128`，修复原启动模板中 `/indexes:ro` 与 `$RUN:/work` 的挂载路径错位。

### 5.4 单卡双基线验证后主动放弃的“负优化 / 低 ROI”候选
为了避免引入无净收益的维护复杂度，我们在 `h100-03` GPU 0（同训练镜像）委托 `kernel-optim` 对关键算子做了严格的 **Eager + Inductor 双基线对照**，据实淘汰了以下方向：

| 候选方向 | 实测数据（H100 单卡 / 8 卡） | 决策与原因 |
|---|---|---|
| **手写 Triton RoPE custom-op** | Q+K fwd+bwd：复数 Eager `0.865ms` → 实数 Inductor **`0.230ms`**（3.77×）vs Triton custom-op `0.268ms`（compile 包裹 `0.398ms`）；仅 CUDA Graph 下 Triton `0.169ms` 略胜 6.1% | **不合入手写 Triton**，直接采用实数 `(cos, sin)` + Inductor，在当前非 Graph 训练下更快且零外部依赖 |
| **手写 Triton RMSNorm & Add+RMSNorm** | `N=32768, D=960` FP32 weight fwd+bwd：生产 Eager `2.528ms / 2.707ms` → BF16 契约 Inductor **`0.249ms / 0.310ms`**（8.7×–10.1×）vs 手写 Triton `0.282ms / 0.326ms`（Graph 下亦慢 3%–9%） | **不合入手写 Triton**，直接落入 BF16 输出契约交由 Inductor 融合 |
| **自定义 Fused Linear + CE** | Profiler 中 `V=6400` 的 CE 与 `aten::index`（`8.8ms`）未进 GPU 前列 | **不立项**，用 `chunk=32768` + `all_supervised=True` 即可消除调度与同步开销 |
| **`batch_size=32 × accum=4`** | 阶段 3 `--compile` 下显存升至 `73.3 GiB`（余量 20 GiB），稳态 `1.683s` 仅比 `16×8`（`1.696s` / `42.7 GiB`）快 ~1% | **不采用**，保留 `16×8` 换取 ~50 GiB 安全显存余量 |
| **合并 `wqkv` / `w13` 投影矩阵** | Profiler 实测 cuBLAS `nvjet` 已达 `660–760 TFLOP/s`（H100 峰值 67%–77%） | **不改动**，避免破坏 `state_dict` 键名与 HF 导出兼容 |

---

## 6. 正式 1 Epoch 全量结果与收敛验证

正式训练运行 `pretrain-0.3b-cn-indexed-20261219`（`21:24:30 → 22:07:26 CST`，总墙钟 **`42m 56s` = `2,576 s`**）：

### 6.1 耗时拆解（实测全周期）
| 阶段 | 耗时 | 占整趟总耗时 | 说明 |
|---|---:|---:|---|
| Update 1（含一次性 `torch.compile` + FA4 编译） | `45.5 s` | `1.8%` | 预期内一次性编译 |
| **满步主体训练（Update 2–1077，共 1,076 步）** | **`1,974.5 s`（`32m 54s`）** | **`76.7%`** | `min=1.686s / median=1.725s / mean=1.835s / max=3.087s`；其中 164 步 `>2.0s` 呈周期性 ~16–17 步轻微抖动 |
| **末 5 步尾批重编译（Update 1078–1082）** | **`483.9 s`（`8m 04s`）** | **`18.8%`** | 各 rank 尾批/dummy 微批形状变化触发 13 次 `forward` 动态 shape 重编译（`54.2s / 188.8s / 156.8s / 31.5s / 52.6s`） |
| 容器初始化 + 4 次 Eval + 3 次原子 Checkpoint 保存 | `~72.1 s`（`~1m 12s`） | `2.8%` | 极轻 |
| **整趟总计** | **`2,576 s`（`42m 56s`）** | **100%** | `train.exit=0`，累计 `2,263,079,025` supervised tokens |

### 6.2 收敛曲线与历史基线对比
- **本次优化版 1 epoch（2.263B tokens，1,082 updates）**：
  - `val_loss`（1,024 条固定验证集，288,163 supervised tokens）严格单调下降：
    - Update 250：`2.8697`（PPL `17.63`）
    - Update 500：`2.0408`（PPL `7.70`）
    - Update 750：`1.8352`（PPL `6.27`）
    - **Update 1000：`1.7496`（PPL `5.75`）**
  - 末步 `rolling_loss = 1.7504`，`loss = 1.6995`，全程零 NaN/Inf、零 loss spike。
- **对比历史 `h100-04` 旧管线运行**（`pretrain-0.3b-bsz2048-20261211`，旧 trainer + 2 epochs / 4.53B tokens）：旧版 2 epochs 终点 `val_loss = 1.9001`，本次优化管线在**仅 1 epoch（半数 tokens）下已达到 `1.7496`（低 `0.1505`）**，证明全部算子与编译优化未引入任何精度退化。
- **产物与兼容性验证**：
  - 本地 67/67 单测（含全量 DDP 分布式恢复测试）通过；
  - 最终原子 checkpoint `checkpoints/update_00001082/weights.pt` 保持原 291 个键（0 个 `_orig_mod.` 前缀），已通过 `scripts/export_model.py` strict load 导出为 `model.safetensors`（`641.6 MB`）；
  - W&B 云端 `jarvisshangye-nvidia/MindLM-Pretrain/y0k4q1ew` 同步完整（`state=finished`，`1,082/1,082` 步）。

---

## 7. 实测暴露出的下一阶段可优化项（供 SFT 与后续预训练参考）

1. **消除尾步/变长 shape 触发的 `torch.compile` 重编译（本轮白耗 `8m 04s` / 18.8%）**：
   - **预训练**：在 `pipeline/trainer.py` 中，当微批形状不等于常规 `(batch_size, max_seq_len)`（即尾步或 `_dummy_batch()`）时，将 `_dummy_batch()` 固定为 `(batch_size, max_seq_len)` 或在尾步回退调用未编译的 `self.model`——预计可直接省掉全部 `8m 04s`，将 1 epoch 总时长压至 **~34–35 分钟**（端到端提速 **~2.60×**）。
   - **SFT 阶段（高优先级提醒）**：SFT 天然为变长序列，直接开启静态 `--compile` 极易触发频繁重编译；建议先做 5–10 步冒烟对比（`--compile` vs 关闭 `--compile` 仅保留 `--gradient_checkpointing off` + 训练循环优化，或对 SFT batch 做固定分桶 padding / `dynamic=True`）。
2. **消除每 ~16–17 步一次的 2.5–3.1s 周期性抖动（约占满步均值的 `0.11 s/step` ≈ `2 分钟`）**：
   - 本次使用 `JsonlIndexedBackend` 在线 `pread` + JSON 解析 + 实时分词 + Python `deque` 打包；若后续重训多 epoch 或更大语料，可切换仓库已有的 `prep-tokens`（`token_indexed` 预分词二进制存储）进一步压低满步均值至 `~1.70 s/step`。
