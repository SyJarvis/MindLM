# MindLM-0.3B-QKNorm（Qwen3 Tokenizer）FineWeb-Edu 10BT 预训练方案

> 创建日期：2026-12-22\
> 目标：基于 0.3B PBT 对照实验（D 组）验证的新配方（`PBT=0.52M / LR=1e-3`）与新加入的 per-head QK-Norm，重跑一版高质量、且与 `MiniDLLM`（`minidllm_0.3b_qwentk_v5_b8_qknorm.json`）严格同构对齐的 0.3B AR 10BT 基线模型。\
> 关联报告：[mindlm-0.3b-pbt-ablation-experiment-report-2026-12-22.md](./mindlm-0.3b-pbt-ablation-experiment-report-2026-12-22.md)\
> 历史基线：[mindlm-0.3b-qwentk-fineweb-10bt-experiment-log-2026-12-14.md](./mindlm-0.3b-qwentk-fineweb-10bt-experiment-log-2026-12-14.md)

---

## 1. 架构变更与同构对齐

本次在保留原 `mindlm_0.3b_qwentk` 配置与所有历史 checkpoint 完全向后兼容的前提下，新增 `use_qk_norm` 开关（默认 `False`）和独立配置 [config/mindlm_0.3b_qwentk_qknorm.json](../../../config/mindlm_0.3b_qwentk_qknorm.json)：

| 参数 | `mindlm_0.3b_qwentk_qknorm` | `minidllm_0.3b_qwentk_v5_b8_qknorm` | 备注 |
| :--- | :--- | :--- | :--- |
| `dim` / `n_layers` | `960` / `32` | `960` / `32` | 一致 |
| `n_heads` / `n_kv_heads` / `head_dim` | `15` / `5` / `64`（3:1 GQA） | `15` / `5` / `64` | 一致 |
| `hidden_dim`（SwiGLU） | `2560` | `2560` | 一致 |
| `max_seq_len` / `norm_eps` / `rope_theta` | `2048` / `1e-5` / `10000.0` | `2048` / `1e-5` / `10000.0` | 一致 |
| `use_qk_norm` | **`true`**（RoPE 前 per-head `RMSNorm(64, eps=1e-5)`） | **`true`**（RoPE 前 per-head `RMSNorm(64, eps=1e-5)`） | 1:1 对齐 |
| `tie_word_embeddings` | `true` | `true` | 一致 |
| `vocab_size` | `151,669`（Qwen3） | `151,670`（Qwen3 + `[MASK]`） | 仅差 DLLM 掩码 token |
| 参数量 | `460,241,536`（`+4,096` QK-Norm） | `460,242,496`（`+960` mask emb） | 1D `q_norm`/`k_norm` 权重免 weight decay |

> 契约兼容性：`MindLMConfig.to_dict()` 在 `use_qk_norm=False` 时省略该字段，确保 `pretrain-7b-a1b-smollm-100bt-20261220` 等历史运行目录的 `contract_sha256` 字节级不变；当 `use_qk_norm=True` 时显式写入契约与 `config.json`，防止混用权重。

---

## 2. 训练配置与 12-14 旧跑对比

| 配置项 | 本次新跑（`qknorm + 0.52M + 1e-3`） | 12-14 旧跑（`无 qknorm + 2.1M + 5e-4`） |
| :--- | :--- | :--- |
| 运行名称 | `pretrain-0.3b-qwentk-qknorm-10bt-20261222` | `pretrain-0.3b-qwentk-10bt-20261214` |
| 容器名 | `mindlm-pretrain-0.3b-qwentk-qknorm-10bt-20261222` | `mindlm-pretrain-0.3b-qwentk-10bt-20261214` |
| 远端目录 | `/data/runke.zhong/MindLM/runs/pretrain-0.3b-qwentk-qknorm-10bt-20261222` | `/data/runke.zhong/MindLM/runs/pretrain-0.3b-qwentk-10bt-20261214` |
| 主机 / GPU | `h100-03` / 8× H100 96GB | `h100-03` / 8× H100 96GB |
| 数据源 | `/data/runke.zhong/fineweb-edu-indexed/packed`（`seed=1337`） | 相同 |
| 微批 × 累积 × 卡数 | `16 × 2 × 8 = 256` seq（`seq=2048`） | `128 × 8 = 1024` seq |
| **PBT（tokens / update）** | **`524,288`（`0.524M`）** | `2,097,152`（`2.10M`） |
| **峰值 LR / 调度** | **`1e-3` → `1e-4`（Cosine, `min_lr_ratio=0.1`）** | `5e-4` → `5e-5`（Cosine） |
| Warmup | `400` updates（`209.7M` tokens） | `100` updates（`209.7M` tokens） |
| 总更新步数 / 总 Tokens | `19,074` updates（`10,000,269,312` tokens = `10.00B`） | `4,768` updates（`9,999,220,736` tokens） |
| 优化器 | `AdamW(0.9, 0.95)`、`wd=0.1`、`grad_clip=1.0` | 相同 |
| 性能优化选项 | `--dtype bfloat16 --zero_stage 0 --gradient_checkpointing off --compile --loss_chunk_tokens 32768` | 未启用 compile / fused chunked CE |
| 验证间隔 | `eval_interval=1000`（每 `0.524B` tok，19 次至 `9.96B`） | `eval_interval=250`（每 `0.524B` tok，19 次至 `9.96B`） |
| 保存间隔 | `save_interval=2000`（每 `1.049B` tok，9 次 + 终点 `19074`） | `save_interval=500`（每 `1.049B` tok，9 次 + 终点 `4768`） |
| 预计吞吐 / 耗时（估算） | `~470k–480k tok/s`，**`~5.8–6.0 h`** | 实测 `~230k tok/s`，`12h 03m 35s` |

---

## 3. 验收标准

1. **上线前验证**：
   - 本地单测全通过（含 `QKNormTest` 的数值、梯度、KV cache、HF 保存重载与旧契约零变化验证）。
   - 同步代码至 `h100-03:/data/runke.zhong/MindLM`，在容器内验证 `test_model.py` + CUDA `flash_attn_4` + `torch.compile` 下的 `mindlm_0.3b_qwentk_qknorm` 前反向正常。
2. **起跑验收（Update 1–5）**：
   - 8×H100 显存均衡且无 OOM，第 1 步编译完成后第 2–5 步稳态吞吐达预期（`~450k+ tok/s`），`loss` 从 `~12.1` 正常下降，`grad_norm` 有限无 NaN，`dummy_microbatches=0`。
3. **里程碑对比观察**：
   - `3.15B` tokens（step `6,000`）：对照 D 组 3BT 终点（`2.9855`）与 12-14 同节点（`3.2175`）；
   - `9.96B` tokens（step `19,000`）：直接对比 12-14 终点 `val_loss = 2.9115`（PPL `18.38`）。
