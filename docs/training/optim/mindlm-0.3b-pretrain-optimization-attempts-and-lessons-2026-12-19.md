# MindLM-0.3B 预训练优化尝试全记录：成功方案、失败踩坑与代码对照

> 日期：2026-12-19  
> 目标模型：`mindlm_0.3b`（32 层纯 Attention，`dim=960`，`n_heads/n_kv_heads=15/5`，`hidden_dim=2560`，`vocab=6400`，`seq=2048`）  
> 测试平台：`h100-03`（8× NVIDIA H100 96GB，PyTorch 2.13.0+cu130，Triton 3.7.1，flash-attn-4 4.0.0b19）  
> 关联总报告：[mindlm-0.3b-cn-indexed-pretrain-optimization-report-2026-12-19.md](./mindlm-0.3b-cn-indexed-pretrain-optimization-report-2026-12-19.md)  
> 关联实验记录：[mindlm-0.3b-cn-indexed-pretrain-experiment-log-2026-12-19.md](../mindlm-0.3b/mindlm-0.3b-cn-indexed-pretrain-experiment-log-2026-12-19.md)

本文档按**“成功采纳（Part A）”**与**“失败 / 负优化 / 踩坑淘汰（Part B）”**两大部分，完整记录本次优化过程中每一次真实尝试的**假设、代码片段（Before/After 或候选实现）、实测数据与最终结论**，便于后续模型迭代（如 SFT、MoE/GDN、更大规模训练）直接复用经验、避免重复踩坑。

---

## 总览索引

| 编号 | 尝试内容 | 结果 | 关键实测依据 |
|---|---|---|---|
| **A1** | 关闭 `gradient_checkpointing` + 放大 `loss_chunk_tokens` | **采纳** | 步时 `4.90s → 3.39s`（1.45×），显存 `14.7G → 62.5G`（仍在 96G 安全区） |
| **A2** | 训练循环去同步（`_foreach_mul_` / 延后 `.item()` / 字节级 batch hash / `pin_memory`） | **采纳** | 消除每步 ~300+ 次 GPU→CPU 同步与 78.6 万整数 JSON 序列化 |
| **A3** | 接入可选 `--compile`（`torch.compile(self.model)`） | **采纳** | 步时 `3.39s → 2.11s`（累计 2.33×），显存反降 `62.5G → 40.0G` |
| **A4** | 复数 RoPE → 实数 `(cos, sin)` RoPE + 预热缓存 | **采纳** | 消除 Inductor 复数回退；单算子 `0.865ms → 0.230ms`（3.77×），显存减半 |
| **A5** | `RMSNorm` 统一 BF16 输出契约 | **采纳** | 消除 `BF16×FP32→FP32` 隐式升精度与 Inductor `dweight` 偏差；单算子 `2.528ms → 0.249ms`（10.1×） |
| **A6** | FA4 `@torch.library.custom_op` 全图封装 | **采纳** | `Graph break 41→0`、`Recompile 136→0`、`CompiledFunction 1552→352`，稳态 `1.82s → 1.70s` |
| **A7** | BF16 残差流（`tok_embeddings` 输出在 autocast 下转 BF16） | **采纳** | 32 层残差带宽减半，`add<float>` 由 `57.4ms → 14.1ms` |
| **A8** | `masked_lm_head_loss(all_supervised=True)` 全监督零同步快路径 | **采纳** | 消除每步 16 次 `mask_sum.item()` / `torch.nonzero()` 同步，保留 `checkpoint` 不存词表激活 |
| **B1** | 对未改造模型直接开 `--compile`（Probe C） | **踩坑→已修** | 虽快至 `2.11s`，但触发 CUTLASS 内部 41 处断图、136 次重编译与复数回退（已由 A4+A6 根治） |
| **B2** | `batch_size=32 × accum=4`（Probe B/E/H） | **淘汰** | Eager 下直接 OOM（93.1 GiB）；compile 下能跑但显存涨至 73.3 GiB、速度仅快 ~1% |
| **B3** | 手写 Triton Fused RoPE `custom_op`（合同 #1） | **淘汰** | 普通 compile 下 `0.398ms`（单调 `0.268ms`）慢于实数 Inductor `0.230ms`；仅 Graph 下快 6% |
| **B4** | 手写 Triton Fused RMSNorm / Add+RMSNorm（合同 #2） | **淘汰** | 普通与 Graph 下均慢于 BF16 契约 Inductor 3%–13%；但顺带挖出原生 `F.rms_norm` 与生产版精度坑 |
| **B5** | 过渡方案：仅用 `@torch.compiler.disable` 隔离 FA4 | **被替代** | 虽清掉 CUTLASS 内部断图，但 `CompiledFunction` 仍高达 1,552 次/步，已被 A6 取代 |
| **B6** | 静态 `--compile` 遇到 EOF 尾批变长触发动态 shape 重编译 | **暴露缺陷** | 正式 run 末 5 步触发 13 次重编译，白耗 **`8m 04s`（占总耗时 18.8%）**；对 SFT 是重大预警 |
| **B7** | 仅调大 `max_inflight: 32→128` 试图消除周期性 I/O 抖动 | **未根治** | 仍每 ~16–17 步出现一次 2.5–3.1s 抖动（164 步 >2.0s），需切换 `prep-tokens` |
| **B8** | 自定义 Fused Linear+CE 与 `wqkv`/`w13` 投影合并 | **直接放弃** | Profiler 证实 `V=6400` CE 非瓶颈、cuBLAS 已达 H100 峰值 67–77%，ROI 过低且破坏权重键兼容 |

---

## Part A：成功并最终采纳的优化（含 Before / After 代码）

### A1. 关闭 `gradient_checkpointing` + 放大 `loss_chunk_tokens`
- **动机**：初版 2-step 预热实测显存仅 `14.7 GiB / 96 GiB`（闲置 85%），但 Profiler 显示 `FlashAttnFunc`、`silu` 前向各调用 512 次（反向仅 256 次），证明 `gradient_checkpointing=all` 让 32 层前向全部重算一遍；且 `loss_chunk_tokens=1024` 导致每 microbatch 循环 32 次小 chunk checkpoint。
- **改动**（启动参数，[mindlm-0.3b-cn-indexed-retrain-plan-2026-12-16.md](../mindlm-0.3b-cn-indexed-retrain-plan-2026-12-16.md)）：
  ```bash
  # Before
  --gradient_checkpointing all --loss_chunk_tokens 1024

  # After
  --gradient_checkpointing off --loss_chunk_tokens 32768
  ```
- **实测效果**：叠加 A2 后，Eager 稳态步时由 `4.898 s → 3.385 s`（**1.45×**），loss/gnorm 与基线逐位一致，显存 `62.5 GiB`（开启 `--compile` 后进一步回落至 `42.7–45.0 GiB`）。

---

### A2. 消除训练主循环高频 GPU↔CPU 同步与 JSON 哈希阻塞
- **位置**：[pipeline/trainer.py](../../../pipeline/trainer.py)
- **痛点 1 — 逐参数缩放与 `isfinite` 检查（每 update 发射 ~290 个小 kernel + ~290 次 CUDA 同步）**：
  ```python
  # Before (pipeline/trainer.py)
  grad_scale = float(self.world_size) / float(global_tok)
  local_nonfinite = 0
  for param in self.model.parameters():
      if param.grad is not None:
          param.grad.mul_(grad_scale)
          if not torch.isfinite(param.grad).all():
              local_nonfinite = 1

  # After (pipeline/trainer.py): 单次 multi-tensor foreach + 单次 inf-norm 同步
  # 使用 ord=inf 保证不会像 L2 平方和那样在有限大值下误溢出，与原逻辑数学等价
  grad_scale = float(self.world_size) / float(global_tok)
  grads = [param.grad for param in self.model.parameters() if param.grad is not None]
  local_nonfinite = 0
  if grads:
      torch._foreach_mul_(grads, grad_scale)
      grad_inf_norms = torch._foreach_norm(grads, ord=float("inf"))
      if not bool(torch.isfinite(torch.stack(grad_inf_norms)).all().item()):
          local_nonfinite = 1
  ```
- **痛点 2 — 每 microbatch `.item()` 同步、冗余 EOF `all_reduce` 与非 pinned H2D**：
  ```python
  # Before (pipeline/trainer.py)
  def _forward_backward_microbatch(self, batch, sync_grads):
      input_ids = batch["input_ids"].to(self.device, non_blocking=True)
      ...
      return float(ce_sum.item()), int(round(float(sup_tokens.item())))  # 每次 microbatch 同步 2 次

  # After (pipeline/trainer.py): pin_memory + 返回设备标量，窗口末尾单次打包 all_reduce + 同步
  def _forward_backward_microbatch(self, batch, sync_grads):
      if self.device.type == "cuda":
          input_ids = batch["input_ids"].pin_memory().to(self.device, non_blocking=True)
          targets = batch["targets"].pin_memory().to(self.device, non_blocking=True)
          loss_mask = batch["loss_mask"].pin_memory().to(self.device, non_blocking=True)
      ...
      return ce_sum.to(dtype=torch.float64), sup_tokens.to(dtype=torch.float64)

  # 累积窗口末尾一次性打包规约（替代 16 次 .item() + 3 次独立 all_reduce）
  window_stats = torch.stack([
      window_ce_local,
      window_tok_local,
      torch.tensor(float(window_dummy_local), dtype=torch.float64, device=self.device),
  ])
  if dist.is_initialized() and self.world_size > 1:
      dist.all_reduce(window_stats, op=dist.ReduceOp.SUM)
  stats_cpu = window_stats.cpu().tolist()
  ```
- **痛点 3 — `rank_batch_hash` 每步把 786,432 个整数转 Python list 做 JSON 序列化**：
  ```python
  # Before (pipeline/trainer.py)
  window_batch_hashes.append(
      sha256_json([
          batch["input_ids"].tolist(),
          batch["targets"].tolist(),
          batch["loss_mask"].tolist(),
      ])
  )

  # After (pipeline/trainer.py): 直接对连续张量原始字节做 SHA-256（提速 >100×，确定性等价）
  def _hash_batch_tensors(input_ids, targets, loss_mask) -> str:
      digest = hashlib.sha256()
      for tensor in (input_ids, targets, loss_mask):
          arr = tensor.detach().cpu().contiguous().numpy()
          digest.update(f"{arr.shape}:{arr.dtype.str}:".encode("ascii"))
          digest.update(arr.tobytes())
      return digest.hexdigest()
  ```

---

### A3. 接入可选 `--compile`（不污染 `state_dict` 与 `training_contract`）
- **位置**：[pipeline/trainer.py](../../../pipeline/trainer.py)、[pipeline/cli.py](../../../pipeline/cli.py)
- **关键设计**：将 `self.model` 保留为未编译的原始 `MindLM`（保证优化器参数引用、checkpoint 保存 `weights.pt` 键名无 `_orig_mod.` 前缀、以及 `evaluate()` 干净执行），仅在喂给 `PipelineLossModule` 与 DDP 前做 `torch.compile(self.model)`，并在编译前预热 RoPE 表：
  ```python
  # pipeline/trainer.py
  self.model.to(self.device)
  if hasattr(self.model, "_rope_cos_sin"):
      self.model._rope_cos_sin(self.device)
  self.optimizer = build_pipeline_optimizer(self.model, ...)
  train_model: nn.Module = (
      torch.compile(self.model) if self.cfg.torch_compile else self.model
  )
  self.loss_module: nn.Module = PipelineLossModule(
      train_model,
      chunk_tokens=self.cfg.loss_chunk_tokens,
      aux_loss_mode=self.cfg.aux_loss_mode,
  )
  ```
- **实测效果**：在阶段 1A 基础上再提速 **1.61×**（`3.385 s → 2.105 s`），显存由 `62.5 GiB` 反降至 `40.0 GiB`，且导出 checkpoint 保持原 291 个键零污染。

---

### A4. 复数 RoPE → 实数 `(cos, sin)` RoPE
- **位置**：[mindlm/modeling_mindlm.py](../../../mindlm/modeling_mindlm.py)
- **动机**：Probe C 日志暴露 Inductor 明确告警 `does not support code generation for complex operators`，导致 32 层 `apply_rotary_emb` 完全未融合；`kernel-optim` 合同 #1 实测实数版本在 Inductor 下快 **3.77×**、显存减半。
- **Before / After**：
  ```python
  # Before (mindlm/modeling_mindlm.py): 复数视图导致 Inductor 回退 eager，且全量转 FP32 写回 HBM
  def apply_rotary_emb(xq, xk, pos_cis):
      xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
      xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
      pos_cis = unite_shape(pos_cis, xq_)
      xq_out = torch.view_as_real(xq_ * pos_cis).flatten(3)
      xk_out = torch.view_as_real(xk_ * pos_cis).flatten(3)
      return xq_out.type_as(xq), xk_out.type_as(xk)

  # After (mindlm/modeling_mindlm.py): 相邻维配对的纯实数等价实现，兼容 (cos, sin) 与旧版 pos_cis
  def precompute_rope_cos_sin(dim: int, end: int, theta: float = 10000.0, device=None):
      freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device)[: (dim // 2)].float() / dim))
      t = torch.arange(end, device=freqs.device)
      freqs = torch.outer(t, freqs).float()
      return torch.cos(freqs), torch.sin(freqs)

  def _rotate_real(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
      x_f = x.float()
      a = x_f[..., 0::2]
      b = x_f[..., 1::2]
      shape = [d if i == 1 or i == a.ndim - 1 else 1 for i, d in enumerate(a.shape)]
      c = cos.view(*shape)
      s = sin.view(*shape)
      return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2).type_as(x)

  def apply_rotary_emb(xq, xk, pos_cis):
      if isinstance(pos_cis, tuple):
          cos, sin = pos_cis
      else:
          cos, sin = pos_cis.real, pos_cis.imag
      return _rotate_real(xq, cos, sin), _rotate_real(xk, cos, sin)
  ```
- **实测效果**：Inductor 复数告警清零；与 A5/A6 配合使单步从 `2.105 s` 降至 `1.819 s → 1.692 s`。

---

### A5. `RMSNorm` 统一 BF16 输出契约
- **位置**：[mindlm/modeling_mindlm.py](../../../mindlm/modeling_mindlm.py)
- **动机**：在 `torch.amp.autocast("cuda", dtype=torch.bfloat16)` 中，`self.weight` 为 FP32 master weight，旧实现先把归一化结果 cast 回 `x`（BF16），再乘 FP32 `self.weight`，导致结果被 PyTorch 隐式升回 **FP32**，下游 `wq/wk/wv/w1/w3` 每层重复做 5 次 FP32→BF16 拷贝；同时 `kernel-optim` 发现旧实现在 Inductor 下存在少数 `dweight` 数值偏差。
- **Before / After**：
  ```python
  # Before (mindlm/modeling_mindlm.py): BF16 * FP32 -> 隐式输出 FP32
  def forward(self, x):
      output = self._norm(x.float()).type_as(x)
      return output * self.weight

  # After (mindlm/modeling_mindlm.py): FP32 内完成归一化与权重缩放，单次 cast 为 autocast dtype (BF16)
  def forward(self, x):
      out_dtype = (
          torch.get_autocast_dtype(x.device.type)
          if torch.is_autocast_enabled(x.device.type)
          else x.dtype
      )
      return (self._norm(x.float()) * self.weight.float()).to(out_dtype)
  ```
- **实测效果**：单算子（`N=32768, D=960`）在 Inductor 下 `2.528 ms → 0.249 ms`（**10.1×**），且全部 130 组前反向数值测试通过；非 autocast（CPU 单测 / FP32 推理）行为 100% 不变。

---

### A6. FA4 `@torch.library.custom_op` 全图封装
- **位置**：[mindlm/modeling_mindlm.py](../../../mindlm/modeling_mindlm.py)
- **动机**：`flash_attn.cute`（4.0.0b19）未注册任何 `torch.library` custom op，内部包含大量 `cutlass`/`cute` DSL 与 `is_fake_mode()` 分支，直接被 Dynamo 追踪引发 41 处内部断图与 136 次重编译；即使用 `@torch.compiler.disable` 隔离（B5）仍会造成每层 6 次 `CompiledFunction` 切分（1,552 次/步）。
- **终版实现**：
  ```python
  # mindlm/modeling_mindlm.py（带重复导入守卫，确保 HF trust_remote_code 二次导入不报错）
  @torch.library.custom_op("mindlm::flash_attn_4_causal_fwd", mutates_args=())
  def _mindlm_fa4_causal_fwd(
      query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
  ) -> Tuple[torch.Tensor, torch.Tensor]:
      out, lse, _p, _row_max = _flash_attn_4_fwd(
          query, key, value, causal=True, return_lse=True,
      )
      return out, lse

  @_mindlm_fa4_causal_fwd.register_fake
  def _(query, key, value):
      bsz, seqlen_q, n_heads, _ = query.shape
      out = query.new_empty((bsz, seqlen_q, n_heads, value.shape[-1]))
      lse = query.new_empty((bsz, n_heads, seqlen_q), dtype=torch.float32)
      return out, lse

  @torch.library.custom_op("mindlm::flash_attn_4_causal_bwd", mutates_args=())
  def _mindlm_fa4_causal_bwd(query, key, value, out, dout, lse):
      return _flash_attn_4_bwd(
          query, key, value, out, dout.contiguous(), lse,
          softmax_scale=None, causal=True,
      )

  @_mindlm_fa4_causal_bwd.register_fake
  def _(query, key, value, out, dout, lse):
      return torch.empty_like(query), torch.empty_like(key), torch.empty_like(value)

  def _fa4_setup_context(ctx, inputs, output):
      query, key, value = inputs
      out, lse = output
      ctx.save_for_backward(query, key, value, out, lse)

  def _fa4_backward(ctx, dout, _dlse):
      query, key, value, out, lse = ctx.saved_tensors
      if dout is None:
          dout = torch.zeros_like(out)
      return torch.ops.mindlm.flash_attn_4_causal_bwd(query, key, value, out, dout, lse)

  _mindlm_fa4_causal_fwd.register_autograd(_fa4_backward, setup_context=_fa4_setup_context)
  ```
- **实测效果**：`Graph break = 0`、`Recompiling function = 0`（满步），`CompiledFunction` 从 `1,552 → 352`（下降 77%），端到端步时从 `1.834 s → 1.705 s`。

---

### A7. BF16 残差流
- **位置**：[mindlm/modeling_mindlm.py](../../../mindlm/modeling_mindlm.py)
- **动机**：实测 `nn.Embedding` 不在 PyTorch autocast BF16 白名单中，导致 `h = self.tok_embeddings(input_ids)` 为 **FP32**，随后 32 层 `h = h + attn_output` 全部被提升为 FP32（每层 120 MiB vs 60 MiB）。
- **Before / After**：
  ```python
  # Before (mindlm/modeling_mindlm.py)
  h = self.tok_embeddings(input_ids)
  h = self.dropout(h)

  # After (mindlm/modeling_mindlm.py)
  h = self.tok_embeddings(input_ids)
  if torch.is_autocast_enabled(h.device.type):
      h = h.to(torch.get_autocast_dtype(h.device.type))
  h = self.dropout(h)
  ```
- **实测效果**：Profiler 中 `add<float>` 由 `57.4 ms → 14.1 ms`，Eager elementwise 减半（`151.3 ms → 80.7 ms`），loss 轨迹与基线对齐（1 epoch `val_loss=1.7496`）。

---

### A8. `masked_lm_head_loss` 全监督零同步快路径
- **位置**：[training_utils.py](../../../training_utils.py)、[pipeline/trainer.py](../../../pipeline/trainer.py)
- **动机**：预训练满块所有 token 均为有效监督（`tail_padded_records == 0` 且 `supervised_tokens == numel`），但旧代码每次 microbatch 仍执行 `mask_sum.item()` 与 `torch.nonzero(flat_mask > 0)`，造成每 update 16 次 GPU→CPU 同步与 fancy-index gather 拷贝。
- **After（保留 `checkpoint` 不存词表激活，并新增单测验证等价性）**：
  ```python
  # training_utils.py
  if all_supervised:
      total_tokens = flat_h.size(0)
      if total_tokens == 0:
          ...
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
  ```
  在 `pipeline/trainer.py` 中纯 CPU 判定 `all_supervised`（零 GPU 同步）：
  ```python
  all_supervised = (
      self.cfg.task == "pretrain"
      and not batch.get("is_dummy", False)
      and batch.get("tail_padded_records", 1) == 0
      and int(batch.get("supervised_tokens", -1)) == int(batch["input_ids"].numel())
  )
  ```

---

## Part B：失败、负优化或踩坑淘汰的尝试（含代码与实测教训）

### B1. 踩坑：直接对未改造模型开 `--compile`（Probe C）
- **做法**：在阶段 1C 直接对原 `MindLM` 执行 `torch.compile(self.model)`，未处理 `flash_attn.cute` 与复数 RoPE。
- **问题现象**：
  - Dynamo 深入追踪 `flash_attn/cute/testing.py:487`（`active_fake_mode()`）、`cutlass/cute/runtime.py`、`interface.py:446`（`functools.lru_cache`），触发 **41 处内部 graph break** 与 **136 次 `Recompiling function`**；
  - Inductor 报 `does not support code generation for complex operators`，32 层 RoPE 全部回退未融合路径；
  - 虽把步时压到 `2.105 s`，但距离干净全图（`1.692 s`）仍浪费了 ~24% 吞吐。
- **教训**：接入 `torch.compile` 后**必须审计日志中的 `Graph break`、`Recompiling function` 与 Inductor fallback 告警**，而不能只看“跑通且变快了”。

---

### B2. 失败/淘汰：增大 Micro-Batch 到 `batch_size=32 × accum=4`（Probe B / E / H）
- **假设**：将 `16×8` 改为 `32×4`（保持全局 1,024 序列不变）可把循环次数减半并提高 GEMM 的 `M` 维利用率。
- **实测结果**：
  - **Probe B（Eager + `GC=off`）**：首个 microbatch 直接 **OOM**（`93.09 GiB / 93.13 GiB`，`Tried to allocate 320.00 MiB`）；
  - **Probe E / H（`--compile` + BF16 残差流）**：虽然能跑通，但峰值显存高达 **`73.3–76.1 GiB`**（仅余 ~17–20 GiB，eval/save 缓冲余量小），而稳态步时仅从 `1.696 s` 缩到 `1.683 s`（**仅快 0.8%**，接近噪声）。
- **结论**：`M = 16 × 2048 = 32,768` 对 H100 `nvjet` GEMM 已充分饱和，盲目翻倍 micro-batch 性价比极差；**锁定 `16×8`**（`42.7–45.0 GiB`，安全余量 ~50 GiB）。

---

### B3. 淘汰：手写 Triton Fused RoPE `custom_op`（`kernel-optim` 合同 #1）
- **产物存档**：`/Users/mac/research/projects/kernel-agent/runs/mindlm-rope-contract1/mindlm_rope.py`
- **候选核心实现片段**（单次 Triton launch 融合 Q+K，用 `tl.fma` + `enable_fp_fusion=False` 匹配复数乘法 FMA 舍入，9 组测试 0 ULP 误差）：
  ```python
  @triton.jit
  def _rotate(Q, K, C, SINE, OQ, OK, NQ: tl.constexpr, NK: tl.constexpr,
              HQ: tl.constexpr, HK: tl.constexpr, SEQ: tl.constexpr,
              PAIRS: tl.constexpr, CS0: tl.constexpr, CS1: tl.constexpr,
              SS0: tl.constexpr, SS1: tl.constexpr, INV: tl.constexpr,
              BLOCK: tl.constexpr):
      pid = tl.program_id(0)
      nq_blocks = tl.cdiv(NQ, BLOCK)
      if pid < nq_blocks:
          i = pid * BLOCK + tl.arange(0, BLOCK)
          mask = i < NQ
          pos = (i // (HQ * PAIRS)) % SEQ
          d = i % PAIRS
          a = tl.load(Q + 2 * i, mask, other=0).to(tl.float32)
          b = tl.load(Q + 2 * i + 1, mask, other=0).to(tl.float32)
          c = tl.load(C + pos * CS0 + d * CS1, mask, other=0)
          s = tl.load(SINE + pos * SS0 + d * SS1, mask, other=0)
          if INV:
              s = -s
          tl.store(OQ + 2 * i, tl.fma(a, c, -b * s), mask)
          tl.store(OQ + 2 * i + 1, tl.fma(a, s, b * c), mask)
      else:
          ... # 同一 launch 内处理 K

  @torch.library.custom_op("mindlm_rope_c1::rotate", mutates_args=())
  def _rotate_op(q, k, c, s, inverse): ...
  ```
- **实测双基线对照（H100 GPU 0，`[16,2048,15,64]` + `[16,2048,5,64]`，fwd+bwd 中位数）**：
  - 生产复数 Eager：`0.8650 ms`
  - **实数 PyTorch + Inductor**：**`0.2296 ms`**（普通调用）/ `0.1795 ms`（CUDA Graph）
  - 手写 Triton `custom_op`：单独调用 `0.2683 ms`（慢 16.8%），**被 `torch.compile` 包裹后反慢到 `0.3975 ms`（慢 73%！）**；仅在 CUDA Graph 下 `0.1691 ms` 略快 6.1%。
- **踩坑与教训**：
  1. **只对比 Eager 会产生严重错觉**：Triton 相对复数 Eager 看似快 3.22×，但面对实数 Inductor 反而是**负优化**——因为 `@torch.library.custom_op` 在非 CUDA Graph 场景下有额外 Python/dispatcher 调度成本，且会阻断 Inductor 将 RoPE 与前后投影/视图继续融合。
  2. **精度踩坑记录**：首轮 Triton 用 `a*c - b*s` 出现极少数接近抵消位置的 1-ULP 差异，通过显式 `tl.fma(a, c, -b*s)` + `enable_fp_fusion=False` 才与 PyTorch 复数参考逐位对齐。
  3. **决策**：淘汰手写 Triton，直接采纳实数 PyTorch 交给 Inductor（即 A4）。

---

### B4. 淘汰：手写 Triton Fused RMSNorm & Residual-Add + RMSNorm（`kernel-optim` 合同 #2）
- **产物存档**：`/Users/mac/research/projects/kernel-agent/runs/mindlm-rmsnorm-contract2/mindlm_norm.py`
- **候选核心实现片段**（16 行/组、8 warps、无浮点 atomic 的两阶段 FP32 `dweight` 归约 + 双输出残差梯度合并）：
  ```python
  @triton.jit
  def _fwd(X, R, W, Y, H, V, D: tl.constexpr, EPS: tl.constexpr,
           ADD: tl.constexpr, BLOCK: tl.constexpr):
      row = tl.program_id(0); d = tl.arange(0, BLOCK); mask = d < D
      x = tl.load(X + row * D + d, mask, 0).to(tl.float32)
      if ADD:
          r = tl.load(R + row * D + d, mask, 0).to(tl.float32)
          x = (x + r).to(H.dtype.element_ty).to(tl.float32)
          tl.store(H + row * D + d, x, mask)
      inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
      w = tl.load(W + d, mask, 0).to(tl.float32)
      tl.store(Y + row * D + d, (x * inv) * w, mask)
      tl.store(V + row, inv)

  @triton.jit
  def _bwd(H, W, V, DY, DH, DX, DR, P, N: tl.constexpr, D: tl.constexpr,
           ADD: tl.constexpr, HAS_DY: tl.constexpr, HAS_DH: tl.constexpr,
           BLOCK: tl.constexpr, GROUP: tl.constexpr):
      ... # 计算 dx 与每组 partial dw，匹配 h cast 处的梯度舍入后再累加 dh_next

  @triton.jit
  def _dw(P, DW, D: tl.constexpr, G: tl.constexpr, BG: tl.constexpr, BD: tl.constexpr):
      ... # 第二阶段跨组 FP32 归约输出 dweight
  ```
- **实测双基线对照（H100 GPU 0，`N=32768, D=960`，FP32 master weight，fwd+bwd 中位数）**：

  | 算子 | 生产 Eager | 原生 `F.rms_norm` compile | **BF16 契约 Inductor** | 手写 Triton（单调） | compile 包裹 Triton | Graph（Inductor / Triton） |
  |---|---:|---:|---:|---:|---:|---:|
  | Standalone RMSNorm | `2.5281 ms` | `0.2587 ms` | **`0.2494 ms`** | `0.2821 ms` | `0.4401 ms` | **`0.1740`** / `0.1895 ms` |
  | Add + RMSNorm | `2.7070 ms` | `0.3368 ms` | **`0.3104 ms`** | `0.3260 ms` | `0.4726 ms` | **`0.2944`** / `0.3039 ms` |

- **两大意外收获（虽淘汰 kernel，但发现了关键隐患）**：
  1. PyTorch 2.13 原生 `F.rms_norm` 在 BF16 autocast + FP32 weight 下同样隐式输出 **FP32**；
  2. 生产原版 `self._norm(x.float()).type_as(x) * self.weight` 的 Inductor 编译版在部分 `dweight` 元素上未通过相对其 Eager 版的严格数值校验，而新 BF16 输出契约的 Inductor 版本全部通过且最快。
- **决策**：淘汰手写 Triton，仅将 BF16 输出契约直接合入原生 `RMSNorm`（即 A5）。

---

### B5. 过渡期方案：仅用 `@torch.compiler.disable` 隔离 FA4（阶段 2）
- **过渡代码**：
  ```python
  @_disable_compile
  def _call_flash_attn_4(query, key, value):
      output, _lse = _flash_attn_4(query, key, value, causal=True)
      return output
  ```
- **局限**：虽然立刻清掉了 CUTLASS 内部 41 处断图与 136 次重编译（步时 `2.105s → 1.819s`），但 Profiler 显示每层仍被拆出 6 个子图（`CompiledFunction = 1,552 次/步`），残差 `aten::add_`（65ms）无法与后续算子融合。
- **结论**：作为快速验证过渡有效，最终被 A6 `@torch.library.custom_op` 取代（`CompiledFunction 1552 → 352`，步时再降至 `1.692 s`）。

---

### B6. 正式全量暴露的缺陷：静态 `--compile` 在 EOF 尾步触发动态 shape 重编译
- **问题位置**：[pipeline/trainer.py](../../../pipeline/trainer.py) `_dummy_batch()` 与尾批 microbatch 路径：
  ```python
  # pipeline/trainer.py:1069-1071
  def _dummy_batch(self) -> dict[str, Any]:
      dummy_len = min(self.cfg.max_seq_len, 4) if self.cfg.task == "sft" else self.cfg.max_seq_len
      return make_zero_supervision_dummy_batch(1, dummy_len, self.pad_token_id)  # batch_size=1 != 16！
  ```
- **实测影响（正式 1 epoch 完赛数据）**：
  - 正常 1,076 个满步（Update 2–1077）全部为固定 shape `[16, 2048]`，**0 次重编译**，总耗时仅 `32m 54s`；
  - 到了最后 5 个尾步（Update 1078–1082），部分 rank 提前耗尽数据并交替出现短尾批和 `batch_size=1` 的 `_dummy_batch()`，触发了 **13 次 `Recompiling function forward`**，导致末 5 步分别耗时 **`54.24s / 188.78s / 156.78s / 31.51s / 52.58s` = `483.9 s`（`8m 04s`，占整趟总耗时 18.8%！）**。
- **修复建议（下一步立即可改，且直接适用于 SFT）**：
  1. 预训练尾步/dummy 批：将 `_dummy_batch()` 的 batch 维对齐到 `self.cfg.batch_size`（或当 `input_ids.shape != (batch_size, max_seq_len)` 时，在 `_forward_backward_microbatch` 里走未编译的 `self.model` / `eager` 路径），即可白省全部 **8 分钟**；
  2. **SFT 重要预警**：SFT 每批序列长度都在变化，绝不能直接照搬静态 `torch.compile(self.model)`，必须先测固定长度分桶 padding、`dynamic=True` 或关闭 `--compile`（仅保留 `GC=off` + A2/A5/A7）。

---

### B7. 未完全根治：仅调大 `max_inflight`（`32 → 128`）未能消除周期性步时抖动
- **尝试**：在 Probe G/H 观察到 update 5 出现 2.09s/2.37s 偶发慢步后，将 `--max_inflight` 从 `32` 调大至 `128`。
- **实测结果**：全量 1,076 个满步中仍存在 `164` 步 `>2.0s`、`61` 步 `>2.5s`（约每 16–17 步周期性出现一次 2.5–3.1s 抖动），把满步均值从 `1.725 s` 拉高到 `1.835 s`（全周期多耗约 2 分钟）。
- **判断**：抖动根源不在 inflight 队列深度不足，而在 `JsonlIndexedBackend` 宿主随机 `pread` / 在线 JSON 解析与分词 / Python 周期性 GC；后续若做多 epoch 或更大语料训练，建议切换仓库已有的 `prep-tokens`（`token_indexed` 预分词二进制存储）根治。

---

### B8. 经 Profiler 核算直接放弃的低 ROI 方向
- **自定义 Fused Linear + Cross-Entropy**：Profiler 显示 `vocab=6400` 词表很小，CE 与 `aten::index`（`8.8 ms`）不是主要瓶颈，开发数天级融合算子 ROI 极低；用 `loss_chunk_tokens=32768` + A8 零同步快路径即可解决。
- **合并 `wq/wk/wv → wqkv`、`w1/w3 → w13`**：Profiler 实测 cuBLAS `nvjet` 在 `[32768, 960]×[960, 2560]` 等主矩阵上已达到 **660–760 TFLOP/s**（H100 理论峰值 67%–77%），合并投影最多省 1%–2% 却会破坏 `state_dict` 键名与 HF 导出兼容，果断放弃。

---

## 总结：本次沉淀出的 4 条可复用工程原则

1. **先抓 Profiler 再动手，别凭直觉写大算子**：初版看似应该是 GEMM/Attention/CE 瓶颈，实测却是未融合小算子与 FP32 隐式拷贝占了 65.5%，CE 与 NCCL 均非瓶颈。
2. **手写 Triton 必须同时跑“Eager + 同契约 Inductor”双基线**：在 PyTorch 2.13 + H100 上，把源码改写为编译器友好形态（去掉复数视图、消除隐式 FP32 提升、给自定义 CUDA 算子补 `torch.library.custom_op`）交给 Inductor，往往既快于手写 Triton `custom_op` 又零维护成本。
3. **显存闲置也是性能浪费**：96GB H100 跑 0.3B 模型只用 14.7 GiB 却开着 `gradient_checkpointing=all`，关闭重算是回报最直接的“白捡提速”。
4. **全量实测不可被短步探针替代**：15 步验收一切完美，但全量跑完 1,082 步才暴露出 EOF 尾批触发 13 次动态 shape 重编译（白耗 8 分钟）和每 16–17 步周期抖动，为后续 SFT 提前排雷。
