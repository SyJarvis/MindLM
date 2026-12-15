# FineWeb-Edu 100BT 索引打包数据集（`h100-03`）

> 记录时间：2026-12-14  
> 所在服务器：`h100-03`（`reexen-h100-03`）  
> 对应格式：`mindlm_indexed_pretrain_v1`（Megatron `MMIDIDX` v1 布局）

---

## 1. 概述与来源

本数据集来自 HuggingFace [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) 的 `sample/100BT` 子集（英文教育/科普/百科/通识网页长文），已于 `h100-03` 上完成全量下载、展开为 JSONL，并使用 **Qwen3 tokenizer** 完成全量离线分词与文档级索引打包。

| 项目 | 值 |
|---|---|
| 上游仓库 | `HuggingFaceFW/fineweb-edu` (`sample/100BT`) |
| 原始 Parquet 文件数 | `140` 个（`286,394,522,604` 字节 / `267 GB`，2026-12-04 17:02 完成校验） |
| 总文档数 | `97,270,686` 篇（`empty_text_rows = 0`） |
| 展开 JSONL 大小 | `466,099,671,420` 字节（`435 GB`），每行仅含 `{"text": "..."}` |
| 展开 JSONL SHA-256 | `88def5ad5e8cfa972d8c5b5121efddbe27b2da5c8eae287304401ac78e40d482` |
| 打包完成时间 | `2026-12-09 19:02 CST` |

---

## 2. 服务器路径与文件清单

### 2.1 原始 Parquet（`267 GB`）
- `/data/runke.zhong/fineweb-edu/sample/100BT/`（`000_00000.parquet` 等共 140 个文件）
- 清单与完成标记：
  - `/data/runke.zhong/fineweb-edu/requested-manifest.json`
  - `/data/runke.zhong/fineweb-edu/download-complete.json`（`matched: 140, expected: 140`）

### 2.2 展开与打包目录（共 `808 GB`）
- 根目录：`/data/runke.zhong/fineweb-edu-indexed/`
  - `corpus.jsonl`（`435 GB`）：展开后的纯文本 JSONL
  - `packed/`（`374 GB`）：分词打包后的最终产物

| 文件 | 大小 | 说明 |
|---|---:|---|
| `packed/fineweb100bt_train.bin` | `370 GB` (`396,615,490,308` B) | 训练集 little-endian `int32` token 流 |
| `packed/fineweb100bt_train.idx` | `1.9 GB` | 训练集 Megatron `MMIDIDX` v1 文档索引 |
| `packed/fineweb100bt_heldout.bin` | `1.9 GB` (`2,005,146,008` B) | 验证集 little-endian `int32` token 流 |
| `packed/fineweb100bt_heldout.idx` | `9.2 MB` | 验证集 Megatron `MMIDIDX` v1 文档索引 |
| `packed/fineweb100bt_meta.json` | `1,003 B` | 完整元信息、切分统计与 SHA-256 指纹 |

---

## 3. 分词、切分与校验规格（来自 `fineweb100bt_meta.json`）

- **格式**：`mindlm_indexed_pretrain_v1`
  - `.bin`：原始小端 `int32`（`<i4`）连续拼接的文档 token ID，每篇文档末尾附加 1 个边界 token。
  - `.idx`：Megatron `MMIDIDX\x00\x00` v1 格式（`dtype_code=4`，int32），记录每篇文档长度与偏移，支持 `mmap` 零拷贝随机读取与全局文档级 shuffle。
- **Tokenizer**：Qwen3 tokenizer（`vocab_size = 151,669`）
  - `tokenizer_sha256`：`54bb02c1a606dc0e7a5137a38837788d17dbeb61948a71be6b32d475070c7985`
  - **文档边界 token**：`<|endoftext|>`（`boundary_token_id = 151643`）
- **预设序列长度**：`sequence_length = 4096`（`tokens_per_sequence = 4097`）
- **Train / Heldout 切分**：
  - 规则：`seed = 1337`，`heldout_ppm = 5000`（`0.5%`），按标准化文本前 `prefix_chars = 30` 字符分组哈希防近似重复泄漏。

| Split | 文档数 | Token 总数 | `.bin` 字节数 | `.bin` SHA-256 |
|---|---:|---:|---:|---|
| `train` | `96,788,658` | `99,153,872,577`（`~99.15B`） | `396,615,490,308` | `24cfef5e02d81cf1fe8113c179d1b81cb3107dc2fc2ddf707c687c40f0cdf5fb` |
| `heldout` | `482,028` | `501,286,502`（`~0.50B`） | `2,005,146,008` | `9c70a77405d9933f631c0aec2641ff16049e20f6da6fcd5d783d7b7e24b92647` |

---

## 4. 内容分布概况

详见 2026-12-09 的分层抽样初查报告：[fineweb-content-audit-20261209.md](./fineweb-content-audit-20261209.md)（140 文件 × 20 篇 = 2,800 篇、2.85M Qwen tokens）。

关键词规则主类信号占比（非严格语义金标，仅作内容组成参考）：

- **非数学 STEM 候选**（含大量生物、医学、健康、环境、科普）：`43.34%` token
- **通识教育 / 人文候选**（文学、历史、社科等）：`26.76%` token
- **未归类（`uncertain`）**（植物、宗教、历史、健康、能源、心理等通用文章）：`21.88%` token
- **数学词表候选**：`4.86%` token
- **编程词表候选**：`3.07%` token
- **其他**：`0.09%` token

---

## 5. 使用注意事项

1. **文档边界符与草案差异**：本数据集打包使用的边界符是 **`<|endoftext|>`（`151643`）**，而 [MindLM_Pretrain_Data_Format_v1.md](../MindLM_Pretrain_Data_Format_v1.md) 草案约定的是 `<|im_end|>`（`151645`）。接入预训练前需明确统一边界符语义（直接沿用 `151643` 或在读取时按需映射）。
2. **主分支读取器状态**：当前 `MindLM` 主分支 `pipeline/` 尚未直接接入 `mindlm_indexed_pretrain_v1`；配套的 `IndexedPretrainDataset` 实现位于独立 worktree 的 `data_process/indexed_pretrain.py`（支持按 `seed` 做全局文档随机排列、`sequence_length + 1` 切窗及多卡分片）。
3. **10BT 预训练用法**：若只需约 `10B` tokens 做预训练，无需重新分词或筛选，可直接基于 `fineweb100bt_train.{bin,idx}` 做全局文档级随机排列并消费前 `10B` tokens（或按步数提前停止）。
4. **已废弃的衍生作业**：2026-12-10 启动的人文 10BT 筛选作业 `/data/runke.zhong/fineweb-humanities-10bt-20261210` 已于 2026-12-14 停止并清理，原始 `fineweb-edu` 与本 `fineweb-edu-indexed` 均保持完整未动。
