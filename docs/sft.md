# MindLM SFT

[`full_sft.py`](../full_sft.py) 直接实现分组 token-bin SFT 训练。模型代码位于 [`mindlm/`](../mindlm/)，默认 tokenizer 为仓库内 `tokenizers/mindlm_tokenizer`。

## 当前模型与训练

SFT 从完成预训练的 `mindlm_0.2b_gdn` checkpoint 初始化。主干为 16 层、dim 768、12 层 GDN 和 4 层标准注意力，上下文 4096；模型词表由实际 tokenizer 长度决定，当前为 6,400。

默认训练参数为 BF16、AdamW、学习率 `5e-5`、warmup 100 个 optimizer update、gradient clip 1.0、2 epochs，模型配置默认启用全量 gradient checkpointing。从预训练权重启动 SFT 时传 `--resume_weights_only`；继续同一次 SFT 则使用完整恢复状态。

```bash
python full_sft.py \
  --bin data/sft_tokens_4096.bin \
  --meta data/sft_tokens_4096.rows.jsonl \
  --resume_from out/mindlm_pretrain_mindlm_0.2b_gdn_latest.pt \
  --resume_weights_only
```

每次实验使用独立输出目录。bin 行序或长度变化后，旧 checkpoint 的恢复游标不再对应新数据，必须重新生成训练合同。

## 数据与监督

```bash
python -m data_process.pack_sft --csv data/sft_messages.csv
```

输入为已准备好的消息 CSV，默认路径为 `data/sft_messages.csv`。`messages` 保存 JSON 消息列表，可包含 `tools` 和 `source`。默认使用 MindLM 内置模板，渲染后超过 `--max_tokens 4096` 的样本整行丢弃。输出 `.bin`、`.rows.jsonl` 监督元信息和统计 JSON。

监督区间 `sup` 覆盖 assistant 正文及其末尾 `</s>`，不覆盖用户文本。`full_sft.py` 根据区间计算 assistant token loss，并按相近长度组 batch。

MindLM 模板不渲染工具 schema 和 tool-role 消息。带 `tools` 的行按无工具定义的对话渲染，计入 `tools_unrendered`；这不是完整的工具调用上下文训练。`--template_style qwen3` 仅作为显式兼容选项保留，需自行提供匹配的 tokenizer。旧 Qwen3 tokenizer 已不在主线资产中。

## 评测

SFT 评测统一接受 `--checkpoint`，并使用 checkpoint 的模型配置和匹配 tokenizer 的内置模板：

- [`eval/eval_sft.py`](../eval/eval_sft.py)：独立单轮问题。
- [`eval/eval_sft_multi.py`](../eval/eval_sft_multi.py)：实际生成回答参与后续上下文的多轮对话，也支持 `--interactive`。

```bash
python eval/eval_sft.py \
  --checkpoint out/mindlm_sft_grouped_latest.pt --greedy \
  --json_out out/eval/sft.json
```

全部四个评测入口、生成字段和 PPL 口径见 [`eval.md`](eval.md)。

## 历史工具训练设计（Qwen3 线）

以下保留旧工具数据实验的设计与观测，用于追溯；其中 Qwen3 模板、工具块和实验进度不是当前默认管线的说明。

### 每行工具数上限

`prepare_sft_qwen3.py --max_tools 8`（默认；0 = 关闭）。每行渲染进 `<tools>` 块的 schema 数量按 **called-first** 规则裁剪：

1. 本行消息中实际被调用的函数必须全部保留——监督区间里的 `<tool_call>` 不允许引用未定义工具；
2. 剩余名额从本行自己的 schema 列表按原顺序填充（干扰项与被调函数同域，迫使模型读 schema 选函数而非靠域偏好猜）；
3. 被调用函数数本身超过上限的行判无效并丢弃（计入 `invalid` 统计），不做截断。

依据（2026-09 实测，Tool_Use 全量 82,760 行 + 3,600 行渲染抽样）：

- 原始数据每行挂 p50=15 / p90=35 / max=55 个 schema，全集 14,026 个不同函数名；
- 单条 schema 渲染后约 150–170 token。cap=8 时 `<tools>` 块约 1,400 token（占 4096 的 ~34%），cap=10 约 1,666（41%），cap=20 达 63%、cap=30 达 76%，后两者会显著挤占对话与监督目标的空间并使可用行数下降；
- 参照 MiniMind：其 tool call 样本每条实际只挂 2–3 个工具（工具池 ~10 个），在 768 上下文即完成训练；
- called-first 裁剪经全量验证：0 行丢失被调用函数。

### E1 / E2 / E3 实验记录

实验按单变量顺序执行：

1. E1：只修 role-aware 监督 mask。
2. E2：E1 加入 tools 渲染贯通。
3. E3：E2 加入 10% 负样本。

验收要求：监督区间内不得出现 `<tool_response>` 或 `<|im_start|>`；每个监督段必须以 `<|im_end|>` 收尾；正例工具调用、负例拒答和普通生成评测均需通过；200-update smoke 的 loss、梯度、显存和吞吐正常。

每个实验使用独立 run 目录和 checkpoint，不能混用不同数据 bin 的恢复状态。

当前状态：E1 已落地（`sup` 区间 + grouped trainer）；E2 代码已完成（tools 列贯通渲染、审计指标 `rows_with_tools` / `tools_block_rendered` / `tools_parse_errors`、闭环评测脚本），待服务器重建 CSV/bin 后启动训练；E3 未实施。
