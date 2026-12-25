# 预训练数据候选清单（按 8 个类别整理）

更新日期：2026-12-25。

按 MindLM 预训练配比表的 8 个类别整理 Hugging Face 上可直接下载的公开候选。
本页只做“找数据”，不计算需要多少 token。所有仓库 ID 都已核对存在、是否 gated、
文件大小（HF API `/tree/main` 统计，以 GB 计；部分仓库文件数被 API 截断，标 `≥`）和示例字段。

> 本地已有：`h100-03:/data/runke.zhong/`（FineWeb-Edu 打包产物、smollm-corpus、chinese-cosmopedia-text.jsonl）、
> `5070:/mnt/data1/datasets`、`/mnt/data2/datasets`（代码语料约 1.4TB）。已在表内标“✅已有”。

## 1. 英文通用

| 仓库 | 子集/配置 | 大小 | 字段 | 许可 | 备注 |
| --- | --- | ---: | --- | --- | --- |
| `HuggingFaceFW/fineweb-edu` | `sample/10BT`、`sample/100BT`、`default` | 2037 GB（全量） | text, score, … | odc-by | ✅已有：`h100-03:/data/runke.zhong/fineweb-edu-indexed/packed`（100BT，已用 qwen3_tokenizer 打包） |
| `HuggingFaceFW/fineweb` | `default` | 1782 GB | text, … | odc-by | 网页通用英文，质量分层见 `score` 字段 |
| `HuggingFaceFW/fineweb-edu-score-2` | `default` | — | — | odc-by | FineWeb-Edu 的重新打分版 |
| `HuggingFaceTB/smollm-corpus` | `fineweb-edu-dedup` | 513 GB | text | odc-by | ✅已有：`h100-03:/data/runke.zhong/smollm-corpus/` |
| `mlfoundations/dclm-baseline-1.0` | `default` | 228 GB | text | cc-by-4.0 | DCLM 清洗流水线的基线语料 |
| `togethercomputer/RedPajama-Data-V2` | `default` | — | text | 见卡片 | 多个子集（quality 分层） |
| `allenai/dolma` | `v1_6`/`v1_7` | — | text | odc-by | 大而全的引用型语料，可按 tag 筛 |
| `epfml/FineWeb2-HQ` | `default` | — | text | 见卡片 | FineWeb2 高质量多语过滤版 |

## 2. 中文通用

| 仓库 | 子集/配置 | 大小 | 字段 | 许可 | 备注 |
| --- | --- | ---: | --- | --- | --- |
| `opencsg/Fineweb-Edu-Chinese-V2.1` | `4_5`（高教育分层）、`3_4`、`2_3` | 185 GB（全量） | text, score, source | apache-2.0（另有社区协议） | 中文主候选，优先取 `4_5/` |
| `opencsg/chinese-fineweb-edu` | `default` | — | text | apache-2.0 | V2.1 旧版，被 V2.1 替代，可忽略 |
| `openbmb/Ultra-FineWeb` | `default`（zh/en 两个 split） | ≥1115 GB | text 等 | apache-2.0 | 中文高质量过滤网页，`data/` 目录 |
| `Skywork/SkyPile-150B` | `default` | 665 GB | text | Skywork 社区许可（商用需看条款） | 150B token 中文网页去重版 |
| `m-a-p/MAP-CC` | `zh_cc.jsonl.gz.part01..`、`zh_baike`、`zh_books` | 1606 GB | text | cc-by-nc-nd-4.0（**非商用**） | 中文 CC 分块；注意 NC 许可 |
| `BAAI/IndustryCorpus` | `default`（`industry_type` 字段） | 1040 GB（中英合计） | text, industry_type | apache-2.0 | 18 个行业领域，可按领域挑 |
| `opencsg/chinese-cosmopedia` | `default` | 70 GB | text, score, source, data_format | apache-2.0 | ✅已有：`h100-03:/data/runke.zhong/chinese-cosmopedia-text.jsonl`（127 GB JSONL） |
| `epfml/FineWeb2-HQ` | `cmn_Hani` 等语言配置 | — | text | 见卡片 | FineWeb2 中文高质量子集 |

## 3. 教科书

| 仓库 | 子集/配置 | 大小 | 字段 | 许可 | 备注 |
| --- | --- | ---: | --- | --- | --- |
| `HuggingFaceTB/cosmopedia` | `openstax`、`khanacademy`、`stanford`、`auto_math_text`、`stories`、`wikihow`、`web_samples_v1/v2` | 92 GB | text, prompt, format, audience, seed_data | apache-2.0 | 合成教材/教程/故事，按配置取；`openstax`/`khanacademy` 最像教科书 |
| `crumb/openstax-text` | `default` | 0.2 GB | text | cc-by-4.0 | OpenStax 教材纯文本 |
| `HuggingFaceTB/openstax_paragraphs` | `default` | 很小 | text | cc-by-4.0 | OpenStax 段落级，小但干净 |
| `common-pile/libretexts_filtered` | `default` | 0.1 GB | text | 见卡片 | LibreTexts 教材清洗版 |
| `MedRAG/textbooks` | `default` | 0.2 GB | text | 见卡片 | 医学/STEM 教材，小 |
| `RainPPR/china-textbook` | `default`（列 `pdf`） | 28 GB | pdf（需 OCR/解析） | 见卡片 | 中国教材 PDF 扫描件，需转换 |
| `opencsg/chinese-cosmopedia` | `default` | 70 GB | text, source | apache-2.0 | 合成中文教材/教程 |
| `openbmb/Ultra-FineWeb-L3` | `Ultra-FineWeb-L3-zh-QA-Synthetic`、`-zh-Multi-Style-Synthetic` | ≥1061 GB | uid, content, style | apache-2.0 | 合成问答/多文体，偏教育 |
| `laion/academic-textbook-links` | `default` | 链接表 | url 等 | cc-by-nc-4.0 | 只有教材链接，需自己抓取，不作首选 |

## 4. 代码

| 仓库 | 子集/配置 | 大小 | 字段 | 许可 | 备注 |
| --- | --- | ---: | --- | --- | --- |
| `HuggingFaceTB/stack-edu` | `Python`、`Cpp`、`C`、`Java`、`JavaScript`、`Rust`、`Go`、`Markdown`、`SQL` 等 15 个语言配置 | 17.5 GB | blob_id, repo_name, path, content?（见卡片） | 见卡片 | StarCoder2 教育过滤代码，按语言分配置 |
| `jordangong/the-stack-v2-smollm3` | `default` 及按语言 18 个配置 | 大（API 分片） | content, language, license_type, … | 见卡片 | The Stack v2 重打包，带 content 字段，**免 gated** |
| `bigcode/the-stack-v2` | 按语言 | 大 | — | 见卡片 | **gated（需申请）**，正式源 |
| `bigcode/starcoderdata` | 按语言 | 大 | — | 见卡片 | **gated**，旧版代码语料 |
| `HuggingFaceTB/smollm-corpus` | `python-edu` | 0.6 GB | text + 元数据，需按 blob_id 取源码 | odc-by | ✅已有：`h100-03:/data/runke.zhong/smollm-corpus/python-edu` |
| 本地代码语料 | — | ~1.4 TB | parquet（去重后的仓库/文件） | 各自数据卡 | ✅已有：`5070:/mnt/data1/datasets`（gitee-code 536G、google-code-archive 47G、gitcode-code 40G 等 10 个）与 `/mnt/data2/datasets`（github_code_2025_clean 270G、nyuuzyou_all 460G） |

## 5. 数学

| 仓库 | 子集/配置 | 大小 | 字段 | 许可 | 备注 |
| --- | --- | ---: | --- | --- | --- |
| `HuggingFaceTB/finemath` | `finemath-4plus`、`finemath-3plus`、`infiwebmath-4plus`、`infiwebmath-3plus` | 149 GB | text, score, int_score, url, … | odc-by | 英文数学网页主候选，按 `int_score` 分层 |
| `open-web-math/open-web-math` | `default` | 27 GB | text, url, date | 见卡片（odc-by 类） | 数学网页，约 14B token |
| `EleutherAI/proof-pile-2` | `arxiv`、`algebraic-stack`、`open-web-math` | 51 GB | text（数据在子目录） | 见卡片 | 数学论文 + 代数题解 + 数学网页 |
| `IFM/MegaMath` | `megamath-web-pro`、`megamath-web`、`megamath-text-code-block`、`megamath-qa`、`megamath-translated-code`、`megamath-code` | 314 GB | 见各子目录 parquet | odc-by | 多源数学（网页/合成 QA/代码块） |
| `GAIR/MathPile` | 按来源 | — | text | **gated** | arXiv/教材/网页数学，需申请 |
| `finemath/math_web_zh_data_preview` | `default` | — | — | **gated** | 中文数学网页预览 |
| `Mxode/CMID-Chinese_Math_Instruct_Dataset` | `default` | 小 | instruct 格式 | 见卡片 | 中文数学指令数据，偏 SFT，可作清洗后文本来源 |
| 备选 | — | — | — | — | `MetaMath`、`NuminaMath-CoT`、`MathInstruct` 等多为 QA/SFT 格式，不属于纯预训练正文 |

## 6. 百科

| 仓库 | 子集/配置 | 大小 | 字段 | 许可 | 备注 |
| --- | --- | ---: | --- | --- | --- |
| `wikimedia/wikipedia` | `20231101.zh`、`20231101.en`（共 323 个语言配置） | 72 GB（全量） | id, url, title, text | cc-by-sa-3.0 / gfdl | 英文 + 中文 Wikipedia 正文 |
| `wikimedia/structured-wikipedia` | `enwiki_namespace_0`、`frwiki_namespace_0` | 73 GB | abstract, sections, tables, infoboxes, … | cc-by-sa-4.0 | 结构化 Wikipedia，也可用于结构化文本 |
| `m-a-p/MAP-CC` | `zh_baike.jsonl.gz.part01` | 含在 1606 GB 内 | text | cc-by-nc-nd-4.0 | 中文百科子集（非商用） |
| `lars1234/baidu-baike-dataset` | `default` | 17 GB | text | 见卡片 | 百度百科，许可/质量需核对 |
| `BAAI/IndustryCorpus` | `default` | 1040 GB | id, text, industry_type | apache-2.0 | 含部分百科类领域内容，可按 industry_type 过滤 |

## 7. 长文本

| 仓库 | 子集/配置 | 大小 | 字段 | 许可 | 备注 |
| --- | --- | ---: | --- | --- | --- |
| `emozilla/pg19` | `default`（train/validation/test） | 7 GB | text, book_id 等 | apache-2.0 | Gutenberg 长书，经典长上下文评测基准 |
| `manu/project_gutenberg` | `en`、`zh` 等多语言 | 14 GB | text | 见卡片 | 古登堡计划书籍，可直接当长文本 |
| `allenai/peS2o` | `default` | 308 GB | text, title, authors, … | odc-by | 开放获取论文全文，天然长文档 |
| `EleutherAI/proof-pile-2` | `arxiv` | 含在 51 GB 内 | text | 见卡片 | arXiv LaTeX 论文，长文本+数学 |
| `HuggingFaceTB/cosmopedia` | `stories`、`web_samples_v1/v2` | 含在 92 GB 内 | text | apache-2.0 | 合成故事/长文，长度可筛 |
| `cerebras/SlimPajama-627B` | `books` | — | text | **gated** | 仅作备选，需申请 |

## 8. 结构化文本

| 仓库 | 子集/配置 | 大小 | 字段 | 许可 | 备注 |
| --- | --- | ---: | --- | --- | --- |
| `wikimedia/structured-wikipedia` | `enwiki_namespace_0`、`frwiki_namespace_0` | 73 GB | abstract, sections, tables, infoboxes, references, … | cc-by-sa-4.0 | 表格/infobox 结构，可直接序列化为文本 |
| `HuggingFaceH4/stackexchange_2025_md` | 按站点 179 个配置（如 `ai.stackexchange.com`） | 127 GB | Title, Body, Answers, Tags, ThreadText, … | 见卡片 | StackExchange 问答，Markdown/HTML 结构，含 Markdown 文本 |
| `common-pile/stackexchange_filtered` | `default` | 35 GB | text, metadata, source | 见卡片 | StackExchange 清洗版，统一 text 字段 |
| `HuggingFaceTB/stack-edu` | `Markdown`、`SQL` 等配置 | 含在 17.5 GB 内 | blob_id, path, content | 见卡片 | 按文件类型筛出的 Markdown/SQL 结构文本 |
| `nvidia/Synthetic-Tables-V1` | `default` | — | table 文本/SQL | 见卡片 | 合成表格，质量/许可需核对，备选 |

## 获取与核对方式

- 查看文件清单与大小：`https://huggingface.co/api/datasets/<repo>/tree/main`（递归加 `?recursive=true`）。
- 先看前几行字段：`https://datasets-server.huggingface.co/first-rows?dataset=<repo>&config=<cfg>&split=train`。
- 下载：`hf download <repo> --include "<子集>/*" --local-dir /data/...`；hf-mirror 端点：`HF_ENDPOINT=https://hf-mirror.com`。
- gated 仓库（`bigcode/the-stack-v2`、`bigcode/starcoderdata`、`GAIR/MathPile`、`finemath/math_web_zh_data_preview`、`cerebras/SlimPajama-627B`）需先在 HF 页面申请再下载。
- 下载后统一整理为 `{"text": "...", "source": "<类别>/<repo>/<子集>"}` JSONL，再用 `tokenizers/mindlm_tokenizer` 重新统计 token。
- 许可提醒：`m-a-p/MAP-CC`（cc-by-nc-nd-4.0）、`laion/academic-textbook-links`（cc-by-nc-4.0）、`Skywork/SkyPile-150B`（Skywork 社区许可）、OpenCSG 系列（社区协议，商用需联系）需逐条确认；`indian-school-textbooks-corpus`、`RainPPR/china-textbook` 仅有 PDF，需要额外解析。
