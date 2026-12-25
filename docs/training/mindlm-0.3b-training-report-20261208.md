# MindLM 0.3B 训练报告

记录日期：2026-12-08。本文时间均为北京时间（UTC+8）。

> **范围**：MindLM 0.3B Dense 模型（320,779,200 参数、6400 词表、2048 上下文）的两轮在线预训练与两轮 `lr=1e-5` SFT（已完成于 2026-11-28 13:22）。最终发布权重 `runs/weights/mindlm-0.3b-sft/` 对应主 SFT 第二轮 final（`epoch=1`、`step=77462`）的 BF16 HF 导出。

## 1. 训练结论与产线谱系

MindLM 0.3B 依次完成了 2 轮在线预训练（17,358 updates）与 2 轮 `lr=1e-5` SFT（共 77,462 updates，第二轮从首轮完整恢复训练状态），各阶段均正常完成。

- **Loss 收敛**：SFT 第二轮监督 token 加权训练 loss 从首轮 `1.151742` 降至 `1.093519`；固定验证集最终 loss 从 `1.138243` 降至 `1.001574`（第二轮最低点在 step 39500，为 `0.889931`）。
- **能力观察**：已有小样本问答与工具调用评测表明模型具备基础中文交互能力，但在事实性、重复控制、工具选择与参数格式上仍不稳定；目前尚未做大规模基准评测。

```text
pretrain-0.3b-online-20261127-d04qdqzn (2 epochs → epoch1 / step 17358)
  ├─ lr=5e-5 SFT 对照：epoch0 / step 38731（后于 step 38914 停止）
  └─ lr=1e-5 SFT 首轮：sft-0.3b-lr1e5-online-20261127 (epoch0 / step 38731)
       └─ 完整状态续训：sft-0.3b-lr1e5-epoch2-20261128 (epoch1 / step 77462)
            └─ BF16 HF 导出 → runs/weights/mindlm-0.3b-sft/
```

| 产物 | 对应阶段与说明 |
|---|---|
| 预训练最终权重 | `mindlm_pretrain_mindlm_0.3b_epoch1.pt`（3,849,842,365 B，epoch1 / step 17358） |
| 主 SFT 首轮权重 | `sft-0.3b-lr1e5-online-20261127`（epoch0 / step 38731） |
| 主 SFT 最终权重 | `mindlm_sft_streaming_epoch1.pt`（3,849,827,327 B，epoch1 / step 77462，本地 `runs/weights/mindlm-sft-lr1e5-epoch2-20261128/`） |
| 发布 HF 权重 | `runs/weights/mindlm-0.3b-sft/`（`model.safetensors` 641,588,432 B，BF16，290/290 张量与上述最终 PT 精确一致） |

## 2. 模型架构、数据与监督规则

### 2.1 模型结构与训练设置

- **架构**：32 层 Dense decoder-only Transformer（GQA Attention + SwiGLU FFN）；`dim=960`、`Q/KV heads=15/5`、`head_dim=64`、`FFN=2560`、RMSNorm（`ε=1e-5`）、RoPE、共享 embedding / LM head、`dropout=0`。
- **规模与分词器**：总参数 `320,779,200`，上下文 `2048`，词表 `6400`；BOS / EOS / PAD ID 为 `1 / 2 / 3`（`<s>` / `</s>` / `<pad>`），另含 `<unk>`；预训练与 SFT 共用同一训练词表与 `tokenizer.json`。
- **分布式与精度**：8 卡 DDP、BF16 autocast、FlashAttention 4、gradient checkpointing=`all`、分块 LM-head loss（`1024` tokens）；每卡 `batch=16`、`grad_accum=1`（全局 batch=128）。预训练满块每步为 `262,144` 监督 tokens；SFT 每步监督 tokens 随样本长度与 assistant mask 变化。

### 2.2 数据消费与 SFT Mask 规则

| 阶段 | 数据集与规模 | 消费与切分方式 |
|---|---|---|
| 预训练 | `pretrain_t2t.jsonl`（8,275,074,893 B） | 在线分词与 packing，文档分隔符 `</s>`，每块 2049 tokens 构造 2048 next-token targets；`heldout_ppm=5000`、`seed=1337`、`prefix_chars=30`、`shuffle_window=1024`、`source_line_modulo` 分片；每轮监督 `2,273,544,192` tokens，两轮合计 `4,547,088,384` tokens |
| 主 SFT | `sft_t2t.jsonl`（14,096,018,369 B，5,109,432 行） | 在线 JSONL 对话流；每轮保留 `4,956,429` 条（普通对话 `4,616,493` + 工具调用 `339,936`）；每轮监督 `2,503,007,576` tokens，两轮合计 `5,006,015,152` tokens |

SFT 每轮数据统计与监督边界：

- **过滤与计数**：过滤超长（>2048，不截断）`68,245` 条、空回答 `39` 条、错误 `7` 条；另记录 `tools_parse_errors=33,146`、`undefined_tool_call_rows=26,231`、`reasoning_kept=1,101,149`（与普通/工具分类存在交叠，非额外样本）。
- **监督范围**：渲染前删除 `reasoning_content`（不监督思维链），仅监督最终 assistant 回复、结构化工具调用及结束符，system / user / tool 返回仅作上下文。
- **模板与验证切分**：使用 `renderer_version=3`（`tokenizer.apply_chat_template(..., add_generation_prompt=False, return_assistant_tokens_mask=True)`）对齐右移后的 target mask；heldout 按归一化 messages/tools 哈希划分，每次验证最多 128 条（8 rank × 16）。

## 3. 训练时间线与超参数

| 阶段 | 起止时间（北京时间） | 耗时（含启停/验证/保存） | 更新步数 |
|---|---|---|---|
| 预训练（2 轮） | 11-27 18:57:10 — 22:12:06 | 3h14m56s | 1–17,358（每轮 8,679） |
| 主 SFT 首轮（`1e-5`） | 11-28 02:57:31 — 07:41:00 | 4h43m29s | 1–38,731 |
| 主 SFT 第二轮（`1e-5`） | 11-28 08:25:16 — 13:22:17 | 4h57m01s | 38,732–77,462（新增 38,731） |

- **预训练超参数**：峰值 `lr=5e-4`，warmup `344` 步（ratio `0.02`），余弦衰减至 `0.1×`（`5e-5`）；`schedule_updates=17200`（实际 EOF 至 `17358`，超出部分维持 `5e-5`）；`weight_decay=0.1`、`grad_clip=1`、`seed=1337`、`num_workers=0`，每 500 步验证与保存。
- **主 SFT 超参数与续训机制**：峰值 `lr=1e-5`，warmup `100` 步，余弦最小比例 `0.1`，`schedule_updates=77608`；`weight_decay=0.1`、`grad_clip=1`、`shuffle_window=1024`、`loss_chunk=1024`、`num_workers=0`，每 500 步验证与保存。
  - 首轮通过 `--resume_weights_only` 从预训练最终权重初始化新优化器，首轮末 `lr=5.522617e-6`。
  - 第二轮完整恢复模型、AdamW、scaler、8-rank 数据游标/RNG 及同一学习率调度（step 38732 `lr=5.522435e-6`，终步 step 77462 `lr=1.000080e-6`）。

## 4. 训练指标与吞吐

### 4.1 训练 Loss

整段及首尾 500 步窗口均按监督 token 加权计算：`Σ(loss_update × supervised_tokens_update) / Σsupervised_tokens_update`。

| 阶段 | 更新数 | 全段加权 Loss | 首 500 步 | 尾 500 步 | 监督 Tokens 总数 |
|---|---:|---:|---:|---:|---:|
| 预训练（2 轮） | 17,358 | 1.721416 | 4.579067 | 1.049374 | 4,547,088,384 |
| 主 SFT 首轮（`1e-5`） | 38,731 | 1.151742 | 1.198289 | 1.482625 | 2,503,007,576 |
| 主 SFT 第二轮（`1e-5`） | 38,731 | 1.093519 | 0.972933 | 1.461459 | 2,503,007,576 |

- 预训练两轮分轮加权 loss 分别为 `1.934909` 与 `1.507924`；主 SFT 两轮合计加权 loss 约 `1.122631`。
- SFT 样本长度与监督区域分布不均，且单步尾批样本极少（首轮末步仅 159 tokens、loss `0.021218`；第二轮末步仅 214 tokens、loss `1.132403`），不代表整轮均值或同分布表现。

### 4.2 验证 Loss

| 阶段 | 验证点数 | 关键节点（update: val_loss） | 最低点 | 最终点 |
|---|---:|---|---|---|
| 预训练 | 36 | `500`: 3.007511；`1000`: 2.639121；`8679`: 2.578987 | `12000`: 1.869412 | `17358`: 1.976570 |
| 主 SFT 首轮 | 78 | `500`: 1.047065；`1000`: 1.004014 | `1000`: 1.004014 | `38731`: 1.138243 |
| 主 SFT 第二轮 | 78 | `39000`: 0.938224；`39500`: 0.889931；`49000`: 0.922575；`77000`: 1.003725 | `39500`: 0.889931 | `77462`: 1.001574 |

预训练每验证点为 `262,144` 监督 tokens，SFT 为 `57,745` 监督 tokens。小验证集最低点不等价于通用能力最优；两阶段数据与 mask 口径不同，验证 loss 不可横向拼接。

### 4.3 训练吞吐（全 8 卡）

| 阶段 | 逐更新速度中位数 | 全周期平均速度（含启停/验证/保存） |
|---|---:|---:|
| 预训练 | 415,272 tokens/s | 388,768 tokens/s |
| 主 SFT 首轮 | 164,942 supervised tokens/s | 147,162 supervised tokens/s |
| 主 SFT 第二轮 | 164,280 supervised tokens/s | 140,452 supervised tokens/s |

注：SFT 吞吐分子仅统计 assistant 监督 token，不包含上下文及 padding token。

## 5. 同系列对照实验与评测观察

- **首轮学习率对照（`lr=5e-5` vs `lr=1e-5`）**：`5e-5` 对照组于 11-27 22:12:38 — 11-28 02:57:14 完成首轮 38,731 步（后在 38,914 步停止），首轮加权训练 loss `1.055147`，首轮末 val `1.115585`（最低 1000 步 `0.860985`）。小样本对比（[mindlm-0.3b-sft-lr-comparison-2026-11-28.md](mindlm-0.3b-sft-lr-comparison-2026-11-28.md)）中两组普通问答均存在事实错误、重复与截断；最终选用 `1e-5` 续训第二轮。
- **Best 恢复补跑（`sft-0.3b-lr1e5-epoch2-best-20261128`）**：11-28 21:25:38 — 11-29 02:02:23，从 step 39500 恢复续训 37,962 步至 77,462 步，后续最低 val 为 step 40000 的 `0.901599`，最终 val `1.001638`（与主线 final `1.001574` 接近，未作为发布权重）。
- **后续混合数据分支**：`mindlm-sft-mix-20261201-1herrsuc`（基于 continued 预训练底座）与 `mindlm-sft-mix-oldbase-20261202-7att73oe`（基于原 pretrain epoch1）为独立后续 SFT 分支，详见[混合数据对照记录](mindlm-0.3b-sft-data-mix-comparison-2026-12-02.md)。
- **小样本工具调用评测（主 SFT final）**：在 6 题固定中文场景（时间/天气工具、greedy、`max_tokens=120`，见[工具调用评测报告](../../runs/records/tool-call-comparison-20261203/report.md)）中，`native` 与 `api_english` 两种提示各通过 **3/6**（格式合法 5/6）。模型可处理显式时区与工具返回，但缺时区时擅自补参、普通问答出现多余/非法调用、天气问题误选时间工具。
