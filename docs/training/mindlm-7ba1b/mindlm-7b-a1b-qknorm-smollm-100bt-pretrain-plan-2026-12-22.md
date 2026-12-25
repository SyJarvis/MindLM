# MindLM-7B-A1B-QKNorm（SmolLM-Corpus 100B）预训练方案（路线 B）

> 创建日期：2026-12-22\
> 状态：**配置、代码与单测已就绪；待 `0.3B QK-Norm 10BT` 凌晨结束后同步至 `h100-03` 并正式启动**\
> 关联报告：[mindlm-0.3b-pbt-ablation-experiment-report-2026-12-22.md](../mindlm-0.3b/mindlm-0.3b-pbt-ablation-experiment-report-2026-12-22.md) | [mindlm-7b-a1b-pretrain-optimization-report-2026-12-21.md](../optim/mindlm-7b-a1b-pretrain-optimization-report-2026-12-21.md)

---

## 1. 路线 B 决策摘要

综合 0.3B PBT 对照实验与 DeepSeek LLM（arXiv:2401.02954）超参经验，本次放弃从旧 `update_00002000`（8.39B，无 GQA QK-Norm、`4.19M` PBT）拼接续训，改用**路线 B 从头训练一条干净的 100B 正式基线**：
1. **全层 QK 归一化**：新增 [config/mindlm_7b_a1b_qwentk_qknorm.json](../../../config/mindlm_7b_a1b_qwentk_qknorm.json)（`use_qk_norm: true`），在 18 层 `GatedDeltaNet`（核内 QK L2-Norm）基础上为全部 **6 层 GQA**（layers 3, 7, 11, 15, 19, 23）补齐 RoPE 前 per-head `RMSNorm(head_dim=128, eps=1e-6)`（仅新增 `6 × 2 × 128 = 1,536` 参数，1D 权重自动免 weight decay）。
2. **PBT 对齐 `~1M`**：将 `accumulation_steps` 从 `16` 降至 **`4`**，得到 **`PBT = 1,048,576` tokens/update（`1.049M`）**，总更新步数提升 **4×**（`23,842 → 95,368`）。
3. **稳健峰值 LR + 标准 Cosine（暂不启用 WSD）**：峰值 LR 定为 **`4e-4`**（贴近 DeepSeek LLM 7B / DeepSeekMoE 16B 的 `4.2e-4`），配合 Cosine 退火至 `4e-5`（`min_lr_ratio=0.1`），累计有效优化步幅 `∑ LR` 仍达到旧 12-20 配置的 **`3.2×`**，兼具高步数密度与高数值稳定性。

---

## 2. 训练配置与 12-20 旧跑对照

| 配置项 | 本次路线 B（QKNorm + 1M PBT） | 12-20 旧跑（已停在 10.91B，保留不动） |
| :--- | :--- | :--- |
| 运行名称 | `pretrain-7b-a1b-qknorm-smollm-100bt-20261223` | `pretrain-7b-a1b-smollm-100bt-20261220` |
| 容器名 | `mindlm-pretrain-7b-a1b-qknorm-smollm-100bt-20261223` | `mindlm-pretrain-7b-a1b-smollm-100bt-20261220` |
| 远端目录 | `/data/runke.zhong/MindLM/runs/pretrain-7b-a1b-qknorm-smollm-100bt-20261223` | `/data/runke.zhong/MindLM/runs/pretrain-7b-a1b-smollm-100bt-20261220` |
| 模型配置 | `mindlm_7b_a1b_qwentk_qknorm`（`7.01B` 总 / `1.06B` 激活，`use_qk_norm=true`） | `mindlm_7b_a1b_qwentk`（`use_qk_norm=false`） |
| 数据源 | `/data/runke.zhong/smollm-parquet-stream-index`（`fineweb-edu-dedup=0.85, cosmopedia-v2=0.15`） | 一致 |
| 微批 × 累积 × 卡数 | `16 × 4 × 8 = 512` seq（`seq=2048`） | `16 × 16 × 8 = 2048` seq |
| **PBT（tokens / update）** | **`1,048,576`（`1.049M`）** | `4,194,304`（`4.194M`） |
| **峰值 LR / 调度** | **`4e-4` → `4e-5`（Cosine, `min_lr_ratio=0.1`）** | `5e-4` → `5e-5`（Cosine） |
| **Warmup** | **`2,000` updates**（`2.10B` tokens，对齐 DeepSeek 2K 步与旧跑 2.10B） | `500` updates（`2.10B` tokens） |
| **总更新步数 / 总 Tokens** | **`95,368` updates**（`100,000,595,968` tokens = `100.00B`） | `23,842` updates（`100.00B`） |
| 优化器 | `AdamW(0.9, 0.95)`、`wd=0.1`、`grad_clip=1.0` | 一致 |
| 性能优化选项 | `--dtype bfloat16 --zero_stage 1 --gradient_checkpointing all --compile --loss_chunk_tokens 4096` | 一致 |
| 验证间隔 | `eval_interval=2000`（每 `2.097B` tok，共 47 次，与旧跑按 token 对齐） | `eval_interval=500`（每 `2.097B` tok） |
| 保存间隔 | `save_interval=8000`（每 `8.389B` tok，11 次 + 终点 `95368` ≈ 1.0 TB） | `save_interval=2000`（每 `8.389B` tok） |
| W&B 追踪 | `--use_wandb_offline --wandb_project MindLM-Pretrain --wandb_run_name pretrain-7b-a1b-qknorm-smollm-100bt-20261223` + 宿主 live relay | 同上 |

---

## 3. 上线前流程与验收标准（待 0.3B 10BT 结束后执行）

1. **资源与残留清理**：
   - 确认 `mindlm-pretrain-0.3b-qwentk-qknorm-10bt-20261222` 已结束且 8×H100 全部释放；
   - 检查并停止旧 100B 残留的宿主 W&B live follower（如仍在运行）；
   - 确认 `/data` 剩余空间（当前 `~1.8 TB` 可用；如 12 份 checkpoint 需 ~1.0 TB，空间充足，旧 12-20 目录保留只读不动或按需后续清理）。
2. **代码同步与容器内预检**：
   - 同步本地新增/改动文件（`config/mindlm_7b_a1b_qwentk_qknorm.json`、`mindlm/config.py`、`training_utils.py`、`pipeline/trainer.py`、`pipeline/cli.py`、`tests/`）至 `h100-03:/data/runke.zhong/MindLM/`；
   - 在 `zrk/mindlm-pretrain:20261127-cu130-fa4` 容器内运行 `test_model.py` 并对 `mindlm_7b_a1b_qwentk_qknorm` 做 CUDA FA4 + FLA + `grouped_mm` MoE + `torch.compile` 1 步前反向预检。
3. **正式启动与起跑验收（Update 1–10）**：
   - 核验 8×H100 显存均衡（预计 `~77–79 GiB` / 卡）、无 OOM / NaN；
   - 重点观测 `accum=4` 下 ZeRO-1 的稳态 `tok/s`（对比旧 `accum=16` 的 `124.8k tok/s`），核算实际 100B 预计总耗时；
   - 同步挂起宿主 W&B live relay（`wandb-lan-relay`），确认从 step 0 起正常上传。
