# MindLM-0.3B PBT（per-batch tokens）对照实验方案

> 创建日期：2026-12-22\
> 状态：**A / D 已完成**（2026-12-22 14:17 → 17:47 CST，两组均 `exit=0`），结果见第 5 节；完整实验报告见 [mindlm-0.3b-pbt-ablation-experiment-report-2026-12-22.md](./mindlm-0.3b-pbt-ablation-experiment-report-2026-12-22.md)\
> 目的：判断"大 batch + 低 LR"（现有配方）相对 scaling law 建议配方是否有明显 loss 损失，用于决定 `mindlm_7b_a1b_qwentk` 100B 训练从 `update_00002000` 恢复时的 PBT / LR。

---

## 1. 背景

| 训练（FineWeb 10BT） | 实际 PBT / LR | DeepSeek LLM scaling law 估算最优 PBT / LR |
| :--- | :--- | :--- |
| `mindlm_0.3b_qwentk`（12-14） | 2.10M / 5e-4 | ~0.63M / ~1.2e-3 |
| `mindlm_7b_a1b_qwentk`（12-15） | 4.19M / 5e-4 | ~0.79M / ~1.1e-3 |

估算公式：`B_opt = 0.292·C^0.3271`、`lr_opt = 0.3118·C^-0.125`，`C = M·D`，`M` 为非嵌入 FLOPs/token。

## 2. 实验设计（两组）

| 组 | PBT | 峰值 LR | 说明 |
| :--- | ---: | ---: | :--- |
| **A** | 2,097,152（2.1M） | 5e-4 | 现有配方 |
| **D** | 524,288（0.52M） | 1e-3 | scaling law 建议组合 |

> D 同时改变 PBT 与 LR，结果只回答"是否整套切换到 scaling law 配方"，不拆分单因素贡献。

### 共同条件
- 模型 `mindlm_0.3b_qwentk`，数据 `/data/runke.zhong/fineweb-edu-indexed/packed`（与 12-14 相同），`qwen3_tokenizer`，`seq=2048`，`seed=1337`，同一冻结验证集。
- 当前主干代码（`/data/runke.zhong/MindLM`），镜像 `zrk/mindlm-pretrain:20261127-cu130-fa4`。
- 两组并行，各占 4 张 H100（A：GPU 0–3；D：GPU 4–7），`world_size=4`，单卡 micro-batch 16。两组 world size 相同，按 token 计数据顺序完全一致。
- 训练预算：**3,001,024,512 tokens**，每组 Cosine 完整退火到预算末尾，`min_lr_ratio=0.1`。
- warmup 按 token 对齐（≈209.7M tokens），验证点按 token 对齐（每 ≈333.4M tokens，共 9 次，最后一步必有验证）。
- `--compile`、`--gradient_checkpointing off`、`--loss_chunk_tokens 32768`、BF16、`zero_stage=0`、AdamW(0.9, 0.95)、`wd=0.1`、`grad_clip=1.0`。

### 每组参数

| 参数 | A | D |
| :--- | ---: | ---: |
| `--accumulation_steps` | 16 | 4 |
| `--learning_rate` | 5e-4 | 1e-3 |
| `--max_updates` = `--schedule_updates` | 1431 | 5724 |
| `--warmup_updates` | 100 | 400 |
| `--eval_interval` | 159 | 636 |
| `--save_interval` | 1431（仅终点） | 5724（仅终点） |

## 3. 判定规则（终点 val_loss，同 token 数）

| 结果 | 7B-A1B 恢复时的动作 |
| :--- | :--- |
| D 比 A 低 ≥ 0.02 | PBT 降到 1–2M，LR 上调，并同时切换 WSD |
| 差距 ≤ 0.01 | 处在平坦区：保持 4.19M（最多降到 2.1M），优先吞吐 |
| 介于两者之间 | 取 2.1M 折中 |

同时记录两组稳态吞吐，评估 loss 收益相对时间成本。

## 4. 已知前置事项

- 7B-A1B 严格恢复会校验 `training_contract`，其中包含 `accumulation_steps`、`learning_rate`、`schedule_updates`、`warmup_updates`（[trainer.py](../../../pipeline/trainer.py#L846-L888)）。若结论是要改 PBT / LR，恢复前需要先加受控的 contract override。
- 7B-A1B 运行目录 `/data/runke.zhong/MindLM/runs/pretrain-7b-a1b-smollm-100bt-20261220` 在本实验期间保持不动。

## 5. 结果（A / D）

运行目录：`/data/runke.zhong/MindLM/runs/pbt-ablation-0.3b-A-2p1m-lr5e-4-20261222`、`.../pbt-ablation-0.3b-D-0p52m-lr1e-3-20261222`。两组均训练 `3,001,024,512` tokens，零 NaN / OOM。

| 已训练 tokens | A（2.1M / 5e-4） | D（0.52M / 1e-3） | D − A |
| ---: | ---: | ---: | ---: |
| 0.33B | 5.7527 | 3.9626 | −1.790 |
| 0.67B | 4.6330 | 3.4994 | −1.134 |
| 1.00B | 3.9820 | 3.3303 | −0.652 |
| 1.33B | 3.6838 | 3.2240 | −0.460 |
| 1.67B | 3.5252 | 3.1460 | −0.379 |
| 2.00B | 3.4284 | 3.0835 | −0.345 |
| 2.33B | 3.3640 | 3.0353 | −0.329 |
| 2.67B | 3.3230 | 3.0030 | −0.320 |
| **3.00B（终点）** | **3.2993** | **2.9855** | **−0.314** |

| 指标 | A | D |
| :--- | ---: | ---: |
| 更新步数 | 1,431 | 5,724 |
| 中位单步耗时 | 8.531 s | 2.167 s |
| 中位吞吐（4×H100） | 245,817 tok/s | 241,983 tok/s（−1.6%） |
| 纯训练耗时 | 3.423 h | 3.478 h |
| 触发梯度裁剪的步数 | 100 | 146 |

**结论**：D 终点比 A 低 `0.314`，远超 `0.02` 判定门槛；吞吐代价仅 `1.6%`。参照：12-14 的 0.3B 10BT 正式跑（2.1M / 5e-4）在 `6.29B` tokens 时 val 为 `2.9991`，D 用 `3.0B` tokens 已达到 `2.9855`。

**注意**：A 终点（3.2993）比 12-14 正式跑在 3.15B 处的中途值（3.2175）还差。可能原因是 A 只有 1,431 步，属于更新步数受限的情况，3B 的短 Cosine 让平均 LR 更低，反而少走了路。这不影响结论，但说明 2.1M PBT 下 0.3B 明显受更新步数限制。

**待定**：D 同时改了 PBT 和 LR。是否补跑 C（0.52M / 5e-4）以拆分 LR 的贡献，取决于 7B-A1B 恢复时是否需要动 LR。
