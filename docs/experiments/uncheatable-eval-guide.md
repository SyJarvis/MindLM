# UncheatableEval 评测指南（MindLM 版）

> 更新日期：2026-12-21\
> 适用对象：MindLM 预训练 Base 模型（HF 导出权重）\
> 基线实测：[runs/records/uncheatable-eval-0.3b-qwentk-10bt-20261215/REPORT.md](../../runs/records/uncheatable-eval-0.3b-qwentk-10bt-20261215/REPORT.md)\
> 官方仓库：<https://github.com/Jellyfish042/uncheatable_eval>（本地快照：`/Users/mac/Documents/Codex/2026-12-15/hf-https-huggingface-co-spaces-jellyfish042/work/eval`）\
> 远端工作目录：`h100-03:/data/runke.zhong/uncheatable_eval_work/`

本文把 2026-12-15 的初始操作说明与 `mindlm_0.3b_qwentk (10B)` 实测经验整理成一份可复用指南。

---

## 1. 它是什么

UncheatableEval 用**近期新生成的互联网文本**（arXiv、GitHub、新闻、AO3、Wikipedia 等）测试语言模型，避免预训练数据泄漏。它只评测 **Base Model**，直接加载本地 HF 权重，不需要 SFT，也不需要部署推理服务。

评测指标（均为负对数似然的派生物，**越低越好**）：

| 指标 | 含义 |
|---|---|
| `neg_log_prob_sum` | 负对数概率之和 |
| `bpc` | bits per character |
| `bpb` | bits per byte |
| `compression_rate` | 压缩率（`bpb / 8 × 100%`） |

优点：**支持跨 Tokenizer 对比**，适合自己从头预训练的模型。\
横向比较必须固定：**数据集月份、`bos_mode`、`chunk_size`、`batch_size`、精度**。

---

## 2. 评测数据

HF 上目前有 2026 年的四个数据集：

| 数据集 | 时间 |
|---|---|
| `Jellyfish042/UncheatableEval-2026-01` | 2026-01 |
| `Jellyfish042/UncheatableEval-2026-04` | 2026-04 |
| `Jellyfish042/UncheatableEval-2026-07` | 2026-07 |
| `Jellyfish042/UncheatableEval-2026-10` | 2026-10 |

选择**晚于模型预训练数据截止时间**的数据集；与排行榜模型对比时使用相同月份。\
MindLM 基线固定使用 `UncheatableEval-2026-10`：15 类别 × 500 条 = **7,500 条**。
本地冻结 parquet SHA-256：`bf8a59a3b4a248bfcb1af454594e83a39eee129340e049a11784a2536840748f`（231,058,018 B）。

---

## 3. 模型准备

评测要求模型目录能通过 `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` 正常加载，通常包含：

```text
model_dir/
├── config.json
├── model.safetensors
├── modeling_mindlm.py       # 自定义架构必需
├── tokenizer.json
├── tokenizer_config.json
└── ...
```

MindLM 导出使用仓库的 `scripts/export_model.py`，导出后应做单样本 logits / top-5 / greedy 续写一致性核验。\
注意：0.3B 导出版 `modeling_mindlm.py` 修复了 transformers 5.x 下 `pos_cis`/`mask` 未重建导致 logits 为 NaN 的问题（仓库原始模型代码未改）；新导出请沿用同一修复。

---

## 4. 环境与容器

实测环境（h100-03，单卡 H100）：

- 镜像：`zrk/mindlm-pretrain:20261127-cu130-fa4`\
  digest `sha256:a199eb7de4e36e74105a2db39928f93a2b166f9892c101582ad88e4ba54ac78c`
- CUDA 13.0 / torch 2.13.0+cu130 / transformers 5.12.1 / datasets 5.0.1
- 容器 `--network none`，离线；数据与模型预先落到宿主机 `/data/runke.zhong/uncheatable_eval_work/`
- 模型路径：`/data/runke.zhong/MindLM/runs/weights/mindlm-pretrain-0.3b-qwentk-10bt-20261214-update00004768-hf`

如果不用容器，裸机安装依赖：

```bash
git clone https://github.com/Jellyfish042/uncheatable_eval.git
cd uncheatable_eval
pip install transformers accelerate datasets \
    sentencepiece protobuf tqdm packaging safetensors
```

---

## 5. 评测步骤

### 5.1 确定 BOS mode（先做）

评测器会在每个 chunk 前加 1 个起始 token。官方推荐先用 `bos_mode_finder.py` 在 100 条 dev 集（`support/uncheatable_eval_dev.jsonl`）上扫描。

MindLM 评测适配脚本（位于 h100-03 的 `uncheatable_eval_work/scripts/`，非仓库内）：`bos_mode_finder_local.py`（相对上游的改动）：

- `chunk_size=2047`：MindLM `max_seq_len=2048`，上游默认 `4000` 会超长；
- 显式 `model_args={"dtype": torch.bfloat16, "device_map": "auto"}`；
- 每次模式评测结果保留到 `/work/logs/bos_mode_finder/*.json` 并汇总 `summary.json`（上游用临时目录会删掉）。

容器内运行方式：`run_in_container.sh <name> <gpu> <script> [args...]` 已封装镜像、离线环境变量与挂载，模型路径固定在脚本内的 `MODEL` 变量（更换模型时需先改脚本）。核心调用等价于：

```bash
sh scripts/run_in_container.sh bos-finder-0.3b 0 /work/scripts/bos_mode_finder_local.py \
  --model_name_or_path /work/models/mindlm-0.3b-qwentk-10bt-hf \
  --tokenizer_name_or_path /work/models/mindlm-0.3b-qwentk-10bt-hf \
  > logs/bos_mode_finder.log 2>&1
```

**0.3B 实测结果**（`bos_token_id` 为 `None`，因此未测 `add_default_bos`）：

| bos_mode | dev compression_rate | dev bpb |
|---|---:|---:|
| `add_default_eos`（ID 151645） | 18.2066% | 1.4565 |
| `add_newline_token`（ID 198） | **18.1992%**（选中） | 1.4559 |

两者差异只有约 0.007 个百分点，但比较不同 `bos_mode` 的模型结果不可混用。

### 5.2 正式评测

上游 `eval_single.py` 在该快照里配置尾部多了一个逗号，导致 `EvaluationConfig` 变成 tuple，**不要直接用**。使用本地脚本 `scripts/eval_local.py`，其与官方示例的差异：

1. `chunk_size=2047`（官方默认 4000）：评测器每 chunk 前拼 1 个 BOS token，`4000+1 > 2048` 会超长；超过 2047 的样本会被切块，块间不保留上下文（日志会有 `Test sequence length exceeds chunk_size` 警告）。
2. 不传 `attn_implementation="sdpa"`：transformers 5.12.1 对 remote-code MindLM 强检 SDPA 并抛错；模型自身配置走 CUDA flash attention（eval 无梯度，已实测正常）。
3. `model_args` 用 `dtype=torch.bfloat16`（非已弃用的 `torch_dtype`），`device_map="auto"`。
4. 模型与数据集均使用本地路径，适配离线容器（`--network none`）；`data` 传本地数据集目录而非 HF Hub 名称。

运行：

```bash
WORK=/data/runke.zhong/uncheatable_eval_work
cd "$WORK"
sh scripts/run_in_container.sh uncheatable-0.3b 0 /work/scripts/eval_local.py \
  --model_path /work/models/mindlm-0.3b-qwentk-10bt-hf \
  --tokenizer_path /work/models/mindlm-0.3b-qwentk-10bt-hf \
  --dataset /work/data/UncheatableEval-2026-10 \
  --bos_mode add_newline_token \
  --log_path /work/logs/eval-2026-10 \
  --chunk_size 2047 \
  > logs/eval-2026-10.log 2>&1
```

输出按类别生成 15 个 JSON 到 `logs/eval-2026-10/`，再用 `UncheatableEval-2026-10-summary.json` 里的整体/分类别指标汇总。

### 5.3 结果解读示例（0.3B 基线）

按样本数加权（7,500 条）：

| 指标 | 值 |
|---|---:|
| `neg_log_prob_sum` 均值 | 13030.383 |
| `bpc` | 2.8165 |
| `bpb` | 2.7082 |
| `compression_rate` | 33.85% |

类别宏平均：`bpc` 3.0087 / `bpb` 2.7820 / `compression_rate` 34.77%。\
可重点关注 `bpb` 与 `compression_rate`，并按英文新闻/百科（`bbc_news`、`ao3_english`、`wikipedia_english`）、学术（`arxiv_*`、`biorxiv_all`）、数学（`arxiv_math`）、代码（`github_*`）、非英语（`ao3_nonenglish`、`wikipedia_nonenglish`）分域对比。

---

## 6. 常见坑与注意事项

1. **`chunk_size` 必须 ≤ `max_seq_len - 1`**。evaluator 每 chunk 自动加 1 个 BOS token；MindLM 2048 上下文用 `2047`。
2. **不要照搬官方 `eval_single.py`**：当前快照有尾随逗号 bug。
3. **`bos_mode` 是否在 dev 上扫描过必须记录**；`bos_token_id=None` 时 `add_default_bos` 不可用，只能试 `add_default_eos` / `add_newline_token`。
4. **remote-code 模型慎传 `attn_implementation="sdpa"`**，让模型走自身配置的注意力实现。
5. **`dtype` 而非 `torch_dtype`**，避免 transformers 5.x 弃用警告。
6. **`batch_size=1`**：官方明确不支持更大 batch。
7. **默认不保存逐样本 loss**（`track_byte_wise_data=false` 等）；如需逐样本分析，需要自行开启并重跑。
8. **横向对比严格同口径**：同月份数据集、同 `chunk_size`、同 `bos_mode`、同精度、同 tokenizer/评估方式。MindLM 因上下文限制使用 `chunk=2047`，与排行榜上 `chunk=4000` 的模型并非严格可比。
9. **离线容器**：需提前下载好模型和数据集，并校验本地 parquet 的 SHA-256 与 HF LFS oid 一致；容器挂载 `/work:rw` 与模型只读。
10. **多卡**：`device_map="auto"` 多卡仅用于放得下大模型，不提升速度；0.3B 单卡即可。

---

## 7. 路径速查

| 内容 | 路径 |
|---|---|
| 官方 README（含 `# Guide`） | `/Users/mac/Documents/Codex/2026-12-15/hf-https-huggingface-co-spaces-jellyfish042/work/eval/README.md` |
| 原始中文操作说明（会话记录） | `/Users/mac/.codex/sessions/2026/12/15/rollout-2026-12-15T09-59-36-01a2776d-393c-7b43-8c26-a894dc5973d2.jsonl` |
| 0.3B 完整评测报告 | `runs/records/uncheatable-eval-0.3b-qwentk-10bt-20261215/REPORT.md` |
| 0.3B 精简报告 | `runs/records/uncheatable-eval-0.3b-qwentk-10bt-20261215/uncheatable_report.md` |
| 0.3B 汇总 JSON | `runs/records/uncheatable-eval-0.3b-qwentk-10bt-20261215/UncheatableEval-2026-10-summary.json` |
| 同口径对照实验计划 | `docs/experiments/0.3b-qwentk-10bt-scaling-baseline-comparison.md` |
| 远端脚本与日志 | `h100-03:/data/runke.zhong/uncheatable_eval_work/` |

> 注：`docs/eval.md` 是 MindLM 仓库自身的四个评测入口（续写 / PPL / SFT 单轮 / SFT 多轮）文档，与 UncheatableEval 无关。
