# MindLM-7B-A1B（SmolLM-Corpus 100B）PBT≈1M 续训方案（保持 Cosine）

> 创建日期：2026-12-22\
> 状态：**已归档（备选方案 A）** — 最终拍板走 **路线 B（加 QK-Norm 从头跑 100B，`PBT=1.05M / LR=4e-4 / Cosine`）**，正式执行方案见 [mindlm-7b-a1b-qknorm-smollm-100bt-pretrain-plan-2026-12-22.md](./mindlm-7b-a1b-qknorm-smollm-100bt-pretrain-plan-2026-12-22.md)\
> 续训起点：`h100-03:/data/runke.zhong/MindLM/runs/pretrain-7b-a1b-smollm-100bt-20261220/checkpoints/update_00002000`（`8.389B` tokens，`contract_sha256=b65296f5…`）\
> 关联文档：[mindlm-0.3b-pbt-ablation-experiment-report-2026-12-22.md](../mindlm-0.3b/mindlm-0.3b-pbt-ablation-experiment-report-2026-12-22.md) | [continued-pretraining-cosine-to-wsd-guide.md](../continued-pretraining-cosine-to-wsd-guide.md)

---

## 1. 为什么将 7B-A1B PBT 从 4.19M 调整至 1.05M？

按 DeepSeek LLM 论文的 Scaling Law 拟合公式（`B_opt = 0.292 · C^0.3271`、`lr_opt = 0.3118 · C^-0.125`，对 `MindLM-7B-A1B` 激活非嵌入参数 `~750M` 计 `M ≈ 4.5e9 FLOPs/token`）：

| 预算节点 `D` | 总算力 `C = M·D` | DeepSeek 估算 `B_opt` | DeepSeek 估算 `lr_opt` | 原配置（12-20） |
| :--- | ---: | ---: | ---: | :--- |
| `10BT` | `4.50e19` | `~0.78M` | `~1.09e-3` | `4.19M / 5e-4` |
| `50BT` | `2.25e20` | `~1.33M` | `~8.91e-4` | `4.19M / 5e-4` |
| `100BT` | `4.50e20` | `~1.66M` | `~8.17e-4` | `4.19M / 5e-4` |

结合 0.3B PBT 对照实验结论（超临界大 batch 导致严重更新步数饥饿，且降 `accum` 至 1/4 吞吐代价极小）：
1. **PBT 对齐 `~1M`**：8×H100 下保持单卡 `micro_batch=16`、`seq=2048` 不变，将 `accumulation_steps` 从 `16` 下调至 **`4`**，得到 **`PBT = 1,048,576` tokens/update（`1.049M`）**，精准落在 `10BT–100BT` 最优窗口内（更新密度提升 **4×**）。
2. **无缝保留已训 8.39B 成果**：原训练有效 checkpoint `update_00002000` 仅消耗总预算的 **8.39%**，Cosine LR 仍在 **`4.954e-4`**（距峰值 `5e-4` 仅差 `0.9%`），采用 Strict Resume 加载全部模型权重、8 份 ZeRO-1 优化器分片与精确 Parquet row-group / packer 游标，**零重复数据、零重训浪费**。
3. **保持 Cosine 退火（暂不启用 WSD）**：将 `schedule_updates` 同步扩展至 `89,368` 后，`update 2001` 处的新 Cosine LR 为 **`4.997e-4`**（相对断点前 `4.954e-4` 仅 `+0.87%`，几乎完全连续），随后沿剩余 `91.61B` tokens 平滑退火至 `min_lr`。

---

## 2. 精确预算与超参对照

| 参数 | 原运行（12-20，Cosine） | 续训新运行（PBT≈1M，保持 Cosine） | 说明 |
| :--- | :--- | :--- | :--- |
| 运行目录 | `pretrain-7b-a1b-smollm-100bt-20261220`（保持只读不动） | `pretrain-7b-a1b-smollm-100bt-pbt1m-20261223` | 独立目录，不覆写历史资产 |
| 续训起点 | 从头 | `--resume_from .../update_00002000` | Strict Resume（权重 + ZeRO-1 优化器 + Parquet 游标） |
| 受控契约覆盖 | — | `--allow_lr_schedule_override --allow_accumulation_override` | 仅放行 `schedule_updates`/LR 与 `accumulation_steps`，其余严格校验 |
| `batch_size × accum × 8 × seq` | `16 × 16 × 8 × 2048` = `4.194M` | `16 × 4 × 8 × 2048` = **`1.049M`** | PBT 精确降为 1/4 |
| 已训 / 剩余 Tokens | `0 → 8.389B`（`2,000` steps） | `8.389B → 100.001B`（`+91.611B`） | 剩余精确 **`87,368`** updates |
| `--max_updates` / `--schedule_updates` | `23,842` | **`89,368`**（`2,000 + 87,368`） | `global_update` 从 `2,000` 续增 |
| LR 调度 | Cosine `5e-4 → 5e-5`（`min_lr_ratio=0.1`） | **保持 Cosine**（`--lr_schedule cosine --min_lr_ratio 0.1`） | 暂不启用 WSD；断点处 `4.954e-4 → 4.997e-4` 连续过渡 |
| 峰值 LR（待最终拍板） | `5e-4` | **`5e-4`（无缝衔接，最稳）** 或 **`6e-4–8e-4`（更贴 Scaling Law）** | 建议先确定是否动 LR |
| `--eval_interval` | `500`（每 `2.10B` tok） | **`2,000`**（每 `2.10B` tok） | 与原运行按 token 精确对齐 |
| `--save_interval` | `2,000`（每 `8.39B` tok） | **`8,000`**（每 `8.39B` tok） | 约 11 份 checkpoint（~0.9 TB），可控磁盘占用 |
| 其他优化参数 | `--zero_stage 1 --gradient_checkpointing all --compile --loss_chunk_tokens 4096` | **完全一致** | `source_weights=fineweb-edu-dedup=0.85,cosmopedia-v2=0.15` |

> **吞吐注记**：`accumulation_steps` 从 `16` 降到 `4` 会将 ZeRO-1 手动梯度 AllReduce 与 `optimizer.step()` 频率提高 4×。上线起跑前 5 步（`update 2001..2005`）需重点观测稳态 `tok/s`（对比原 `124.8k tok/s`）以量化真实通信占比。

---

## 3. 代码改造与本地验证清单

已完成以下最小化、向后兼容的代码改造：
- [training_utils.py](../../../training_utils.py)：新增 `wsd_learning_rate(step, total_steps, warmup_steps, decay_steps, base_lr, min_lr_ratio, decay_shape)`，支持 `inv_sqrt` / `linear` / `cosine` 与 `decay_steps=0`（无限 Stable）。
- [pipeline/trainer.py](../../../pipeline/trainer.py)：
  - `TrainerConfig` 新增 `lr_schedule`、`wsd_decay_updates`、`wsd_decay_shape`，放宽 `min_lr_ratio` 下界至 `0.0`；
  - 默认 `cosine` 时不在 `training_contract["training"]` 中写入新增键，保持所有历史 Cosine checkpoint 的 `contract_sha256` 字节级不变；
  - `IndexedPipelineTrainer` 新增 `allow_lr_schedule_override` 与 `allow_accumulation_override` 受控白名单覆盖，记录 `parent_checkpoint` 与 `resume_overrides` 溯源，并避免覆盖续训时意外劫持旧 W&B run ID。
- [pipeline/cli.py](../../../pipeline/cli.py)：暴露 `--lr_schedule`、`--wsd_decay_updates`、`--wsd_decay_shape`、`--allow_lr_schedule_override`、`--allow_accumulation_override`。
- 单测覆盖：[test_training_utils.py](../../../tests/test_training_utils.py)、[test_parquet_stream.py](../../../tests/test_parquet_stream.py)、[test_pipeline_training.py](../../../tests/test_pipeline_training.py)（含 2-rank ZeRO-1 MoE Cosine→WSD + `accum` 覆盖续训测试）。

---

## 4. 启动前操作步骤（待 0.3B 10BT 结束后执行）

1. 确认 `mindlm-pretrain-0.3b-qwentk-qknorm-10bt-20261222` 已结束且 8×H100 全部释放；
2. 清理原 100B 运行残留的宿主 W&B follower（如仍在运行）；
3. 同步 `training_utils.py`、`pipeline/trainer.py`、`pipeline/cli.py` 及对应测试文件至 `h100-03:/data/runke.zhong/MindLM/`；
4. 确认最终 **峰值 LR（保持 `5e-4` 还是上调至 `6e-4–8e-4`）**；
5. 委派 `mindlm-training-manager` 启动新目录续训容器（保持 Cosine，不启用 WSD），重点验收 `update 2001..2010` 的 `loss`、`grad_norm`、连续 `lr` 与 `accum=4` 下的稳态 `tok/s`。
