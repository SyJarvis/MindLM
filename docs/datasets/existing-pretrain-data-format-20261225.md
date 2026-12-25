# 现有预训练数据集格式盘点

盘点日期：2026-12-25。

记录当前可用的预训练数据（含代码语料）的存放位置、文件格式、字段与规模，作为后续按 8 个类别整理预训练数据的起点。
配比表见 [pretrain-candidates-by-category-20261225.md](./pretrain-candidates-by-category-20261225.md)，目标规范见 [MindLM_Pretrain_Data_Format_v1.md](../MindLM_Pretrain_Data_Format_v1.md)。

## 1. 目标格式（v1 规范摘要）

当前训练入口 [pretrain.py](../../pretrain.py) / [pretrain_stream.py](../../data_process/pretrain_stream.py) 读取的在线预训练格式是：

```json
{"text": "一篇完整的预训练正文。", "source": "可选来源标记"}
```

- `text` 必需（string），`source` 可选；其余额外字段可保留但训练只读 `text`。
- JSONL 每行一个对象；本地路径，不能直接填 HF dataset ID。
- 离线打包 `data_process/pack_pretrain.py` 输出 `train.bin/train.json/heldout.bin/heldout.json/manifest.json`，record 为 `sequence_length + 1` 个 token，`input_ids = 前 seq_len`，`targets = 后移一位`。
- 索引化管线 `pipeline/` 走 `JsonlIndexedBackend`，要求源文件是逐行 JSONL（含 `text`），并在 `manifest.json` 记录源路径与 `size_bytes`。
- `MindLM_Pretrain_Data_Format_v1.md` 约定：基座文档使用 `<|im_end|>` 作文档边界（当前 `pretrain_stream.py`/`pack_pretrain.py` 默认是 `<|endoftext|>` 151643，接入前需确认），普通文本不包 ChatML，打包为 `input_ids(uint32)` + `loss_mask(uint8)`。
- `tokenizers/mindlm_tokenizer`（vocab 6400）与 `tokenizers/qwen3_tokenizer`（vocab 151669）是两套词表，不能混用；更换 tokenizer 需重新分词/重新打包。

## 2. 已有预训练数据集

### 2.1 `pretrain_t2t.jsonl`（中文 SFT/混入式文本）

- 位置：`h100-04:/home/runke/MiniDLLM/data/pretrain_t2t.jsonl`（8.28 GB，8,468,827 行，SHA `31efc9a6...`）；`/home/runke/pretrain_t2t.jsonl` 为副本。
- 格式：JSONL，每行 **仅 `{"text": "..."}`**（抽查前 20 万行无 `source` 字段）。
- 内容：中文任务/指令风格文本，可见一条为“给定一段文本和关键词列表，删除……”，含多轮对话式续写与问答口吻，不是纯网页正文。
- 对应打包：`h100-03:/data/runke.zhong/mindlm-cn-indexed-20261216/pretrain_t2t_index/`（`backend_type=jsonl_indexed`，`vocab_size=6400`，`boundary_token_id=2` `</s>`，train 8,384,104 条，dedup_dropped 1,209）。
- 现有训练脚本默认 `--data_path`/`--input_jsonl` 即指向该文件。

### 2.2 FineWeb-Edu 100BT 打包产物（英文通用）

- 位置：`h100-03:/data/runke.zhong/fineweb-edu-indexed/packed/`
- 格式：`mindlm_indexed_pretrain_v1`（Megatron MMIDIDX v1），tool 报告见 [fineweb-edu-100bt-indexed.md](./fineweb-edu-100bt-indexed.md)。
- 文件：`fineweb100bt_train.bin`（370 GB，int32）、`train.idx`（1.9 GB）、`fineweb100bt_heldout.bin`（1.9 GB）、`heldout.idx`、`fineweb100bt_meta.json`。
- 元信息：`dtype=int32`，`sequence_length=4096`，`tokens_per_sequence=4097`，`tokenizer_vocab_size=151669`，`boundary_token=<|endoftext|>`（id 151643），`train 96,788,658 篇 / 99.15B tokens`，`heldout 482,028 篇 / 0.50B tokens`。
- 源文本：`/data/runke.zhong/fineweb-edu-indexed/corpus.jsonl`（435 GB，每行仅 `{"text": "..."}`）。
- 注意：用了 `qwen3_tokenizer` 打包，与 `mindlm_tokenizer`（6400）不兼容；`pipeline/` 主分支尚未直接接入该格式，读取器在独立 worktree 的 `data_process/indexed_pretrain.py`。

### 2.3 SmolLM 语料（英文）

- 位置：`h100-03:/data/runke.zhong/smollm-corpus/`
  - `fineweb-edu-dedup/` 513 GB（约 220B token）
  - `cosmopedia-v2/` 114 GB（约 28B token）
  - `python-edu/` 615 MB（仅元数据，需按 `blob_id` 从 Software Heritage S3 取源码）
- 格式：原始 Parquet（子集目录下 shard），字段含 `text` 等；尚未转成 `pretrain_t2t` 的 JSONL，也尚未用 `mindlm_tokenizer` 重新分词。

### 2.4 中文 Cosmopedia（中文教材/合成文本）

- 位置：`h100-03:/data/runke.zhong/chinese-cosmopedia-text.jsonl`（127 GB）、`chinese-cosmopedia/`（原始仓库）
- 格式：JSONL，字段 `text`（另有 `score`/`source`/`data_format` 等），可直接作为在线预训练 JSONL 候选。

## 3. 已有代码语料（5070，约 1.4 TB）

均按仓库文件粒度存放，Parquet 分片；不同来源字段名不统一，**没有 `text` 字段**，需要转换/重命名后再进入预训练管线。

### `/mnt/data1/datasets/`（10 个 repo，约 667 GB）

| 目录 | 分片数 | schema | 备注 |
| --- | ---: | --- | --- |
| `gitee-code/data/*.parquet` | 468 | `code, repo_name, path, language, license, size` | 536 GB，中文代码主来源 |
| `google-code-archive` | 71 | 同上 | 47 GB |
| `gitcode-code` | 34 | 同上 | 40 GB |
| `gitgud-code` | 17 | `code, repo_name, path, language, license, size`（部分列可空） | 18 GB |
| `notabug-code` | 12 | 同上 | 12 GB |
| `ms-codeplex-archive` | 10 | 同 gitee | 3.6 GB |
| `gitflic-code` | 6 | **`file_text, language, file_name`**（字段不同） | 8.6 GB |
| `gitverse-code` | — | 同 gitee | 2.0 GB |
| `jihulab-code` | — | 同 gitee | 1.5 GB |
| `moshub-code` | — | 同 gitee | 0.5 GB |

### `/mnt/data2/datasets/`（约 729 GB）

| 目录 | schema | 备注 |
| --- | --- | --- |
| `github_code_2025_clean/part-*.parquet` | `repo_id, size, file_path, content, sha1` | 270 GB；字段名 `content`/`file_path`/`repo_id`，与 data1 不同 |
| `nyuuzyou_all/<repo>/` | 各子集原始结构 | 460 GB；含 `gitcode-code/gitee-pilot/gitflic-code/gitgud-code/gitverse-code/google-code-archive/jihulab-code/moshub-code/ms-codeplex-archive/notabug-code` 等子目录，底下是 `clean/final/stage1/stage3` 等中间结果 |
| `lhl-FLUNG-LCM/` | — | 17 GB，其他任务数据 |

### 字段与目标规范的差异

- 预训练入口只认 `{"text": ...}`；代码语料需映射：多数为 `text = code`（或 `file_text` / `content`），另带上 `repo_name/path/language/license` 等元信息作为额外字段（当前 `pretrain_stream.py` 会忽略除 `text`/`source` 外的字段）。
- 若按 `MindLM_Pretrain_Data_Format_v1.md` 的 code schema，需统一成 `id/repo_name/path/language/content/license` 并在 renderer 层决定是否加 repo/file 分隔符或 FIM。
- `gitflic-code` 只有 `file_text/file_name/language`，无 repo/license/size，需要单独补字段或降级处理。
- 本地还没有 `source` 字段标记，后续按类别混料时需补 `source="code/<repo>/<子集>"`。

## 4. 现有数据与 8 类别的对应关系

| 类别 | 已有本地数据 | 状态 |
| --- | --- | --- |
| 英文通用 | `fineweb-edu-indexed`（Qwen 分词）、`smollm-corpus/fineweb-edu-dedup`（Parquet） | 有，但分词/格式与 `mindlm_tokenizer` 不统一 |
| 中文通用 | `chinese-cosmopedia-text.jsonl`（127 GB）、`pretrain_t2t.jsonl`（8.4M 行中文任务文本） | 可直接 JSONL；`pretrain_t2t` 偏指令/对话风格 |
| 教科书 | `chinese-cosmopedia-text.jsonl` 部分内容 | 偏合成，真正教材（OpenStax 等）未下载 |
| 代码 | `/mnt/data1/datasets`、`/mnt/data2/datasets` 约 1.4 TB | 有，字段/格式待统一为 JSONL |
| 数学 | 无 | 未下载（候选见配比清单） |
| 百科 | 无 | 未下载（候选见配比清单） |
| 长文本 | 无 | 未下载（候选见配比清单） |
| 结构化文本 | 无 | 未下载（候选见配比清单） |

## 5. 待确认与缺口

1. **文档边界 token 不统一**：现网 `pretrain_stream.py`/`pack_pretrain.py` 默认 `<|endoftext|>`（151643，Qwen 词表），`MindLM_Pretrain_Data_Format_v1.md` 约定 `<|im_end|>`；而 `mindlm_tokenizer`（6400）打包用的是 `</s>`（id 2）。训练前需按实际 tokenizer 明确边界 token。
2. **词表不统一**：`fineweb-edu-indexed` 用 `qwen3_tokenizer`（151669），`pretrain_t2t_index` 用 `mindlm_tokenizer`（6400），当前 pipeline 只能消费与自己 tokenizer 一致的索引，不能直接混用。
3. **所有代码语料都没有 `text` 字段**，也未做 `source` 标记和去重/许可过滤。
4. 5070 的 `/mnt/data3`（360 GB）是 `zeya-song` 的 gitee 清洗中间产物（`gitee_code_clean` 等），非本任务数据，且目录权限受限。
5. 数学/百科/长文本/结构化文本 4 类本地完全没有，需按候选清单下载。
