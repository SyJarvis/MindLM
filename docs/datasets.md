# 预训练数据清单

更新日期：2026-11-28。

本页记录适合 MindLM 当前约 321M 参数模型的中英文预训练候选及接入方式。
以下规模为发布方口径；各数据集使用的分词器不同，不能直接当作 `mindlm_tokenizer` 的 token 数。
这里的混合比例是待验证建议，尚未下载候选数据或改变当前训练配置。

## 候选语料

| 数据集 | 语言与内容 | 官方规模 | 建议用途 |
| --- | --- | --- | --- |
| [opencsg/Fineweb-Edu-Chinese-V2.1](https://huggingface.co/datasets/opencsg/Fineweb-Edu-Chinese-V2.1) | 按教育质量分层的中文网页正文 | `4_5` 高分层：17,790,513 篇，卡片约 70GB | 中文预训练的主要候选 |
| [opencsg/chinese-cosmopedia](https://huggingface.co/datasets/opencsg/chinese-cosmopedia) | 合成中文教材、故事和教程正文 | 约 1500 万篇、60B tokens | 少量补充中文教育与叙事内容 |
| [HuggingFaceTB/smollm-corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) | 英文教育网页、合成教材及 Python 代码 | `fineweb-edu-dedup` 220B、`cosmopedia-v2` 28B、`python-edu` 4B tokens | 英文预训练；代码单独决定是否加入 |
| [BAAI/IndustryCorpus](https://huggingface.co/datasets/BAAI/IndustryCorpus) | 清洗后的中英文行业正文，覆盖 18 个领域 | 中文 1TB、英文 2.4TB，合计 3.4TB | 按需要补充行业内容 |

- Fineweb-Edu-Chinese-V2.1 扩充了 `map-cc`、`opencsg-cc` 等来源，公开 Parquet 正文按 `2_3`、`3_4`、`4_5` 分层；起步可只选 [`4_5`](https://huggingface.co/datasets/opencsg/Fineweb-Edu-Chinese-V2.1/tree/main/4_5)。
- Chinese Cosmopedia 以中文维基、百科、知识问答和技术博客为种子，由 OpenCSG-Wukong-Enterprise-Long 生成不同文体的正文。
- SmolLM Corpus 的三个子集可以分别取用；上述 token 规模来自 [SmolLM 官方介绍](https://huggingface.co/blog/smollm)。
- IndustryCorpus 来源包括 WuDao、BAAI-CCI、RedPajama、SkyPile；3.4TB 是卡片描述的语料规模，不是压缩下载量。
- 各数据集官方仓库均提供公开文件；这里仅核对了数据卡和文件信息，未下载并检查全量正文。

## 版本与许可说明

- Fineweb-Edu-Chinese-V2.1 数据卡的中英文 token 数相差十倍，因此本清单不采用它的 token 总量，使用篇数和卡片大小描述规模。
- 同系列 [V2.3](https://huggingface.co/datasets/opencsg/Fineweb-Edu-Chinese-V2.3) 与 [V3](https://huggingface.co/datasets/opencsg/Fineweb-Edu-Chinese-V3) 已明确为 SFT 问答数据，应与 V2.1 正文预训练语料区分。
- 两个 OpenCSG 候选的数据卡 metadata 标注 `apache-2.0`，正文同时要求遵循 OpenCSG 社区许可，并注明商业用途需联系获取许可；不能仅依据 metadata 概括其全部条款。
- IndustryCorpus 数据卡标注 `apache-2.0`；SmolLM Corpus 各来源及代码子集的许可说明见其官方数据卡。
- 本页只记录官方标注，不作法律结论。实际选用时应核对对应版本的数据卡与许可文件，并记录下载版本。

## 当前 321M 模型的起步方案

1. 中文部分以 V2.1 的 `4_5` 高分网页为主，加入少量 Chinese Cosmopedia。
2. 英文部分以 SmolLM Corpus 的 `fineweb-edu-dedup` 为主，搭配 `cosmopedia-v2`；`python-edu` 在需要代码能力时单独加入。
3. 可先把中文、英文各占 50% 作为实验基线，比例按实际 `mindlm_tokenizer` token 数计算，不按篇数或文件大小计算。
4. 这是待验证基线，并非已证明的最优配比；根据独立中英文验证集的 loss、续写质量和实际训练预算再调整。
5. IndustryCorpus 可在需要行业覆盖时补充；它与其他网页语料可能存在来源重叠，混合前应检查重复。

## 接入当前在线预训练

[pretrain.py](../pretrain.py) 的在线入口使用本地 JSONL，每行至少包含一个字符串 `text` 字段，例如：

```json
{"text":"一篇完整的预训练正文。"}
```

- `source` 可作为可选来源标记；不要把 SFT 的 `messages` 或问答结构直接当作此处正文。
- 先将所选 Parquet 或其他原始格式整理为本地 JSONL，再指定 `--data_mode streaming --data_path /实际路径/语料.jsonl`。
- `--data_path` 接收本地文件路径，不能直接填 Hugging Face dataset ID；当前在线预训练入口也不直接读取 CSV。
- [在线数据处理代码](../data_process/pretrain_stream.py) 在训练读取时调用分词器，沿用 `mindlm_tokenizer`，无需预先生成 bin。
- SmolLM 的 FineWeb 和 Cosmopedia 子集已有 `text`；`python-edu` 提供代码元数据，需按官方说明通过 `blob_id` 从 Software Heritage S3 另取源码，再整理为 `text`。
- 准备混合数据时保留来源和版本记录，并用本项目分词器重新统计 token 配比。

## 按类别整理的候选清单

按“英文通用 / 中文通用 / 教科书 / 代码 / 数学 / 百科 / 长文本 / 结构化文本” 8 个类别整理的公开候选（含仓库 ID、子集、大小、字段、许可、gated 状态与本地已有数据核对）见 [pretrain-candidates-by-category-20261225.md](./datasets/pretrain-candidates-by-category-20261225.md)。

## 现有预训练数据格式盘点

已有数据（`pretrain_t2t.jsonl`、FineWeb-Edu 索引包、SmolLM、Chinese Cosmopedia、5070 代码语料）的位置、格式、字段及与 v1 目标的差异见 [existing-pretrain-data-format-20261225.md](./datasets/existing-pretrain-data-format-20261225.md)。

## 原有数据项

- `HuggingFaceTB/smollm-corpus`：已纳入上面的英文预训练候选。
- `pretrain_v2.json`：保留原记录；实际路径、JSON/JSONL 格式、字段及来源尚待确认，不作为当前训练默认数据源。
