# MindLM 训练性能优化 Checklist（5 条核心准则）

> 适用范围：PyTorch + CUDA（H100/H200）预训练与 SFT 管线优化  
> 沉淀来源：2026-12-19 MindLM-0.3B（8×H100 96GB）全周期实测优化（满步中位 `4.90s → 1.725s`，**2.84×**；有效 MFU `12.5% → 35.5%`）  
> 详录参考：[优化实测总报告](./mindlm-0.3b-cn-indexed-pretrain-optimization-report-2026-12-19.md) · [优化尝试与踩坑详录（含代码）](./mindlm-0.3b-pretrain-optimization-attempts-and-lessons-2026-12-19.md)

---

## 1. 先抓 Profiler 再动手，优先吃掉“重算与显存闲置”红利

不要凭直觉立项高复杂度自定义算子（如 Fused Linear+CE 或通信优化）；先用稳态 1 step PyTorch Profiler（跳过编译与预热步）定量拆解 GPU 耗时占比与显存余量。

- [ ] 采集稳态 1 step Profiler（`schedule(wait=1~2, warmup=1, active=1)`），分别统计 **GEMM / Attention / Elementwise+Cast+Reduce / NCCL / CPU 同步空泡** 占比。
- [ ] 检查单卡峰值显存占总显存比例；若显存严重闲置却开启了 `gradient_checkpointing=all`（前向 call 数为反向 2 倍），优先关闭或降级 checkpointing 拿回 ~33% 重算算力。
- [ ] 检查 `loss_chunk_tokens`：小词表下适当放大 chunk（如 `1024 → 32768`），在不物化整张词表激活（保留 `checkpoint`）的前提下消掉几十路微块调度开销。

---

## 2. 先做“编译器友好改写”，手写 Triton 必过“Eager + 同契约 Inductor”双基线

在 PyTorch 2.x + H100 上，消除阻碍 Inductor 融合的写法往往比手写自定义 kernel 更快且零维护成本。**严禁仅对比 Eager 就合入手写算子**。

- [ ] 排查并消除 Inductor 无法代码生成或强制回退的写法（如 `torch.view_as_complex` / `view_as_real` 改为等价实数 `(cos, sin)` 旋转）。
- [ ] 任何手写 Triton/CUDA 算子立项，均须在**目标训练镜像与真实 microbatch shape** 下同时对比 **生产 Eager** 与 **同数值契约 `torch.compile`（Inductor）** 两条基线，并区分普通调用（非 CUDA Graph）与 CUDA Graph 口径。
- [ ] 核验 `custom_op` 在被外层 `torch.compile` 包裹时的端到端 fwd+bwd 耗时；若在真实训练口径下未稳定跑赢同契约 Inductor，直接保留原生编译友好写法，不合入手写 kernel。

---

## 3. 专项审计 `autocast` 隐式 FP32 泄漏与训练循环 CPU↔GPU 同步气泡

两类最隐蔽、最容易拖垮 MFU 的性能杀手，必须逐项扫清：

- [ ] **审计 `autocast(bfloat16)` 下的真实张量 dtype**：
  - 检查 `nn.Embedding` 输出（默认不在 autocast BF16 白名单，易导致整条 32 层残差流静默变为 FP32、带宽翻倍）；
  - 检查 `RMSNorm` / `LayerNorm` 中 `BF16 × FP32 master weight` 是否隐式升回 FP32，导致下游多个 Linear 重复做 FP32→BF16 拷贝；统一在 FP32 内算完再单次 cast 为 `torch.get_autocast_dtype(...)`。
- [ ] **清零训练循环高频隐式同步**：
  - 梯度缩放与有限性检查改用单次 `torch._foreach_mul_` + 单次 `torch._foreach_norm(..., ord=inf)`，禁止 `for param` 循环内逐张量 `isfinite().all()`；
  - 推迟 microbatch 内 `.item()` 同步，改为设备端标量累加并在累积窗口末尾单次打包 `all_reduce`；
  - 预训练全监督满块跳过 `mask_sum.item()` 与 `torch.nonzero()`，走连续切片快路径；
  - `rank_batch_hash` 等审计哈希直接哈希连续张量原始字节（`tobytes()`），禁止在热路径对几十万 token 做 `.tolist()` + JSON 序列化；
  - CUDA H2D 配合 `pin_memory()` + `non_blocking=True`。

---

## 4. 开 `torch.compile` 必查断图与重编译日志，严防 EOF 尾批与变长序列（SFT）

`torch.compile` 能跑通且变快，不代表没有隐性断图或动态 shape 炸弹。

- [ ] 审计启动与稳态日志中的 `Graph break`、`Recompiling function` 及 Inductor fallback 告警，目标为稳态 **0 断图 / 0 重编译**。
- [ ] 外部未注册的 CUDA 算子（如 `flash_attn.cute`）优先用 `@torch.library.custom_op` + `register_fake` + `register_autograd` 封装（并做好重复导入防重注册），而非长期停留在 `@torch.compiler.disable`（会打碎每层 FX 图）。
- [ ] 在 `torch.compile` 之前预热惰性缓存表（如 RoPE `cos/sin` 表），避免首步因缓存构建触发额外断图。
- [ ] **尾批与变长序列红线**：静态 `--compile` 遇到非常规 shape（如预训练 EOF 短尾批 / `batch_size=1` 的 `_dummy_batch()`，或变长 SFT）会触发高频重编译并吞噬可观墙钟（实测预训练末 5 步重编译耗掉整趟 **18.8%** 时间）。非常规 shape 须 pad 到固定形状或回退未编译 eager 路径；变长 SFT 开启 `--compile` 前必须先跑短步冒烟确认无持续重编译。

---

## 5. 坚持端到端闭环验收：吞吐、收敛、导出与性价比四者缺一不可

单算子微基准收益 ≠ 整步收益；短步探针稳态 ≠ 全周期端到端表现。

- [ ] **数值与收敛对齐**：单变量迭代，核对同 `seed` 下多步 `loss`、`grad_norm_pre_clip`、`rank_batch_hash` 与周期 `val_loss`，确认无 NaN/Inf、无梯度精度漂移（特别注意 `dweight` 跨行归约与 compile 数值一致）。
- [ ] **Artifact 与导出兼容**：训练前先做含 `eval` + 原子 `checkpoint` 保存的短程端到端验收；核对 `weights.pt` 键名无 `_orig_mod.` 前缀污染，并用 `scripts/export_model.py` 实测 `strict=True` 导出与复载通过。
- [ ] **全周期墙钟与抖动复盘**：完赛后分别统计满步中位/均值步时、周期性 I/O 抖动占比与端到端有效吞吐（若在线 `pread`/分词成为新瓶颈，切换 `prep-tokens` 预分词存储而非盲调 `max_inflight`）。
- [ ] **理性权衡性价比**：对显存安全余量急剧缩小但提速不足 2% 的改动（如 `32×4`），或破坏 `state_dict` 兼容性但收益有限的改动（如在 cuBLAS 已达 70% 峰值时强拆/合并投影权重），果断放弃。
