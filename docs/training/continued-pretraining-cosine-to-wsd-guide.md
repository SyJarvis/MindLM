# 持续预训练实战指南：从 Cosine Decay 迁移到 Warmup-Stable-Decay (WSD)

> 创建日期：2026-12-21  
> 适用范围：MindLM `pipeline/` 索引化与在线流式预训练（如 `MindLM-7B-A1B` 100B+ 持续预训练、多里程碑分叉评测与退火阶段）  
> 相关代码：[training_utils.py](../../training_utils.py)、[pipeline/trainer.py](../../pipeline/trainer.py)、[pipeline/cli.py](../../pipeline/cli.py)

---

## 1. 为什么持续预训练要从 Cosine 切换到 WSD？

传统的单终点 **Cosine Decay** 要求在开训前就把总 Token 预算（`schedule_updates`）彻底锁死，这在 100B+ 持续预训练中会带来三个硬伤：

1. **中间 Checkpoint 处于“欠退火态”**：在 100B Cosine 跑到 20B / 50B 时，学习率仍高悬在 `4.5e-4 / 2.75e-4`，直接拿去评测或做 SFT，效果明显逊于同预算退火完成的模型。
2. **无法无痛追加预算**：一旦 Cosine 走到终点（`min_lr = 5e-5`），若想继续从 100B 扩训到 200B，必须重新拉高学习率（Re-Warmup），容易引发 loss 跳变与表征遗忘。
3. **难以结合“数据退火”与“长上下文延展”**：高质量教材/代码/中文语料或 `2048 → 4096` 长序列最适合放在学习率快速下降的末期（最后 10%–15%），而 Cosine 的下降跨度拉得太长，难以精准配合数据配方切换。

**Warmup-Stable-Decay (WSD)** 将训练解耦为**一条永不退火的 Stable 主干 + 按需分叉的 Decay 退火分支**：

```text
  LR
  ▲
  │        Cosine (单终点锁死，中途未收敛，终点难扩训)
  │       .───''───.
  │     ╱            ╲
  │   ╱                ╲
  │ ╱                    '───
  └─────────────────────────────► Steps (T_total)

  LR
  ▲
  │      WSD Stable 主干 (恒定 peak_lr，可无限续训至 50B / 100B / 200B+)
  │     ┌───────────────────┬───────────────────┬───────────────►
  │   ╱                     │ ╲                 │ ╲
  │ ╱                       │   ╲ Decay@50B     │   ╲ Decay@100B (可叠加退火数据/4K上下文)
  │╱                        │     ╲             │     ╲
  └─────┴───────────────────┴───────┴───────────┴───────┴───────► Steps
     Warmup              分叉点 A            分叉点 B
```

---

## 2. 两种迁移场景与切换策略

从正在运行或已结束的 Cosine 训练迁移到 WSD，核心取决于 **切换点当前 LR 距离峰值 LR 已经跌落了多少**：

### 场景 A：Cosine 早期切换（LR 跌落 < 5%）— **Strict Resume 无缝切换（推荐）**

- **典型案例**：当前正在运行的 `pretrain-7b-a1b-smollm-100bt-20261220`（`schedule_updates=23842`, `warmup=500`, `peak_lr=5e-4`）。在首个 checkpoint **`update 2000`** 时，Cosine LR 约为 **`4.950e-4`**，仅比峰值 `5.000e-4` 低 **1.0%**。
- **切换方式**：
  - 使用 **Strict Resume**（加载 `weights.pt` + 8 份 ZeRO-1 优化器分片 `optim_rank*.pt` + `train_state.pt` 内的 RNG 与 Parquet 游标）；
  - **不做 Re-Warmup**：直接将 `lr` 设为恒定 `5e-4` 进入 WSD Stable 阶段；
  - 仅放行 `training_contract` 中的 LR 调度字段差异，模型、优化器一/二阶矩与数据消费游标 100% 连续，**0 步浪费、0 重复数据**。

### 场景 B：Cosine 中后期 / 已完成终点续训（LR 跌落 > 20%）— **Weights-Only + 短 Re-Warmup**

- **典型案例**：基于已跑完的 `pretrain-7b-a1b-qwentk-10bt-20261215`（`update_00002384`，LR 已退火至 `5e-5`）继续做 100B 预训练。
- **切换方式**：
  - **不要**直接沿用旧优化器并瞬时把 `lr` 拉高 10×（旧优化器的 `exp_avg_sq` 在低 LR 下已大幅收缩，瞬时拉高会产生巨大有效步长导致梯度爆炸）；
  - 使用 `--weights_only` 重置优化器状态，执行 **短 Re-Warmup（`200–500` updates）**；
  - 新 Stable 平台峰值 LR 建议设为原峰值的 **50%–70%**（如 `2.5e-4 – 3.5e-4`），再平稳进入持续预训练。

---

## 3. WSD 超参设计建议（以 7B-A1B 100B 为例）

总预算 `100B` tokens = `23,842` updates（`4,194,304 tok/update`）：

| 阶段 | 步数区间 | 占比 | 推荐设置 | 说明 |
| :--- | :--- | ---: | :--- | :--- |
| **Warmup** | `0 → 500` | `2.1%` | 线性 `0 → 5e-4` | 沿用现有配置 |
| **Stable** | `500 → 21,458` | `87.9%` | 恒定 **`5e-4`** | 若打算未来继续扩训到 150B+，可将主干设为纯 Stable（`wsd_decay_updates=0`），在需要出模型的节点单独分叉跑 Decay |
| **Decay** | `21,458 → 23,842` | **`10.0%`**（`~10B` tok） | **`5e-4 → 1e-5`（`min_lr_ratio=0.02` 或 `0.0`）** | WSD 末期把 LR 压低至 `0.0–0.02 × peak_lr`（低于 Cosine 常用的 `0.1`），退火收益更明显 |

### 衰减曲线选型（Decay Shape）

设退火进度 $p \in [0, 1]$，三种常见衰减公式对比：

| 曲线名称 | 公式 $\eta(p)$ | 特点与推荐度 |
| :--- | :--- | :--- |
| **`inv_sqrt`（`1 - sqrt`，推荐）** | $\eta_{\min} + (\eta_{\max} - \eta_{\min}) \cdot (1 - \sqrt{p})$ | 前段下降快、后段低 LR 停留更长；MiniCPM / WSD 原论文实测终态 loss 最低 |
| **`linear`（线性，最稳健）** | $\eta_{\min} + (\eta_{\max} - \eta_{\min}) \cdot (1 - p)$ | 行为极其可预测，对 Decay 步数长度不敏感，工业界最常用 |
| **`cosine`（余弦）** | $\eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})(1 + \cos(\pi p))$ | 过渡平滑，但在短 Decay 窗口（10%）下后段高 LR 停留偏久，终态通常略逊于前两者 |

### Decay 阶段的进阶玩法（数据与上下文退火）
进入最后 10%（`~10B` tokens）Decay 分支时，可以在不改变模型结构的前提下顺手叠加两项高收益策略：
1. **数据配方升级**：把 `smollm-corpus` 85:15 调整为更高密度的教材/数学/代码/中文混合比例（`--source_weights` 或切换退火数据源）；
2. **上下文延展**：在 Decay 阶段将 `max_seq_len` 从 `2048` 提升至 `4096`（配合调整 RoPE `theta`），以极低算力成本获得长上下文能力。

---

## 4. MindLM `pipeline/` 代码改造规格

当前 [training_utils.py](../../training_utils.py) 仅实现了 `cosine_learning_rate`，且 [pipeline/trainer.py](../../pipeline/trainer.py) 的 `strict resume` 会严格校验全部 `training_contract` 字段。支持 WSD 与无缝迁移仅需 3 处轻量改动：

### 4.1 [training_utils.py](../../training_utils.py)：新增 `wsd_learning_rate`

```python
def wsd_learning_rate(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    base_lr: float,
    min_lr_ratio: float = 0.02,
    decay_shape: str = "inv_sqrt",
) -> float:
    """Warmup-Stable-Decay schedule; decay_steps=0 keeps LR constant after warmup."""
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * step / warmup_steps
    if decay_steps <= 0:
        return float(base_lr)
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if step < decay_start:
        return float(base_lr)
    progress = min(max((step - decay_start) / max(decay_steps, 1), 0.0), 1.0)
    min_lr = base_lr * min_lr_ratio
    if decay_shape == "inv_sqrt":
        factor = 1.0 - math.sqrt(progress)
    elif decay_shape == "linear":
        factor = 1.0 - progress
    elif decay_shape == "cosine":
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        raise ValueError(f"unsupported wsd decay_shape: {decay_shape!r}")
    return float(min_lr + (base_lr - min_lr) * factor)
```

### 4.2 [pipeline/trainer.py](../../pipeline/trainer.py) & [pipeline/cli.py](../../pipeline/cli.py)

1. **`TrainerConfig` 与 CLI 参数**：
   - `--lr_schedule {cosine,wsd}`（默认 `cosine`，保持向后兼容）
   - `--wsd_decay_updates <int>`（默认 `0`，`0` 表示无限 Stable 主干；100B 固定终点可设 `2384`）
   - `--wsd_decay_shape {inv_sqrt,linear,cosine}`（默认 `inv_sqrt`）
   - `--allow_lr_schedule_override`（bool，默认 `False`）
2. **`strict resume` 合同校验白名单**：
   - 当 `--allow_lr_schedule_override` 开启时，仅忽略 `training_contract["training"]` 中 `lr_schedule`、`wsd_decay_updates`、`wsd_decay_shape`、`schedule_updates`、`min_lr_ratio` 的差异；
   - **依然严格校验** 模型结构、词表、数据 manifest SHA-256、全局 batch size、seed、dtype 与 `zero_stage`，防止误接不兼容 checkpoint。

---

## 5. 实操 Runbook（在 `update 2000` 从 Cosine 无缝切至 WSD）

以当前运行中的 `pretrain-7b-a1b-smollm-100bt-20261220` 为例：

1. **前置准备（不中断训练）**：
   - 完成第 4 节代码改动，通过本地单元测试（含 `Cosine -> WSD` strict resume 单元测试），同步更新后的文件至 `h100-03:/data/runke.zhong/MindLM`（注：运行中容器挂的是只读 `/src:ro`，建议等停容器后再同步或先放新代码目录，避免污染运行中进程动态 import）。
2. **等待 `update 2000` 原子 Checkpoint 落盘**：
   - 确认 `/data/runke.zhong/MindLM/runs/pretrain-7b-a1b-smollm-100bt-20261220/checkpoints/update_00002000/COMMIT_MANIFEST.json` 存在且 `LATEST.json` 已指向 `update_00002000`；
   - 确认 `metrics.jsonl` 已记录 `global_update=2000`。
3. **优雅停止原容器与确认资源释放**：
   - `docker stop -t 60 mindlm-pretrain-7b-a1b-smollm-100bt-20261220`，确认 8×H100 回到 `0 MiB / 0%`；
   - 同步已测通的 WSD 代码至 `/data/runke.zhong/MindLM` 并核对 SHA-256。
4. **启动 WSD 续训容器**：
   - 创建新运行目录（如 `pretrain-7b-a1b-smollm-100bt-wsd-20261221`），避免覆写原目录日志；
   - 传入 `--resume_from /old_run/checkpoints/update_00002000`（**不加** `--weights_only`）、`--allow_lr_schedule_override`、`--lr_schedule wsd --wsd_decay_updates 2384 --wsd_decay_shape inv_sqrt --min_lr_ratio 0.02`；
   - 同步启动宿主机 W&B live follower。
5. **切换后前 5 步验收（`update 2001..2005`）**：
   - `lr` 精确锁定在 `5.000e-04`（不再每步下滑）；
   - `loss` 与 `grad_norm_pre_clip` 紧贴 `update 2000` 平滑过渡，无尖峰、无 NaN；
   - 吞吐维持在 `~124k–126k tok/s`，显存稳定在 `~77.2 GiB`。

---

## 6. 关键避坑清单

- **绝不在首个 checkpoint 落盘前强杀训练**：否则已消耗的 tokens 与机时全部作废。
- **永远从 Stable 主干分叉做 Decay，不要拿 Decay 后的权重继续当主干续训**：每次想在 30B / 50B / 100B 出成品模型时，从对应 Stable checkpoint 分叉拉一个独立 Decay run；主干自身始终保持恒定 `peak_lr` 向前推进。
- **Decay 分叉目录与主干目录严格隔离**：防止覆盖 `LATEST.json` 或污染主干优化器状态。
- **WSD 终点 LR 应低于 Cosine**：Cosine 常用 `min_lr_ratio=0.1`，而 WSD 在短 Decay 窗口内建议压到 `0.02` 或 `0.0`，才能释放完整的退火红利。
