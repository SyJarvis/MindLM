# MindLM 0.3B：两次 SFT 训练对照报告（旧配方 vs 混合数据+新底座）

整理日期：2026-12-02；本文时间均为北京时间（UTC+8）。
用途：同一模型架构与参数量（320,779,200），两次训练数据配方不同，本文汇总两次训练的身份、数据、结果与截至 2026-12-02 10:07 的对照评测结论，并登记正在运行的底座消融。

---

## 0. 结论速览

| | 训练 A（旧配方） | 训练 B（mix 混合+新底座） |
| --- | --- | --- |
| 最终权重 | `sft-0.3b-lr1e5-epoch2-20261128/mindlm_sft_streaming_epoch1.pt`（两轮完成） | `mindlm-sft-mix-20261201-1herrsuc/out/mindlm_sft_streaming_epoch1.pt`（两轮完成） |
| 12 题同条件评测 | EOS **11/12**，427 tokens，事实/格式题基本全对 | EOS **6/12**，978 tokens，行星中英错配、算术错误、格式指令不守 |
| 定位 | **当前最佳对话候选** | 退化；val_loss 更低但对话质量更差 |

> 注意：B 的 val_loss 0.9812 与 A 的 val 口径分属不同数据分布，**不可直接比数值**；评测以同题集同解码参数的输出对照为准。

两次实验同时变更了 **SFT 数据配方**与 **SFT 起点的预训练底座**，变量不单一；正在运行的底座消融（见 §6）就是为了拆开这个归因。

---

## 1. 共同的模型架构（完全相同）

- 参数量：320,779,200（约 321M），模型 `mindlm_0.3b`
- 结构：dim 960，32 层纯 Attention，头 15 / KV 头 5，FFN 2560，RMSNorm ε=1e-5
- tokenizer：mindlm_tokenizer，词表 6400；seq 2048
- 两次训练 docker 镜像同为 `sha256:a199eb7de4e36e…4ba54ac78c`（Python 3.12 / torch 2.13.0+cu130）
- 服务器：h100-03（reexen-h100-03，192.168.40.19），8×H100

## 2. 训练 A：旧配方 SFT（lr=1e-5，两轮）

- **run**：`/home/runke.zhong/MindLM-sft-lr1e5-20261127/runs/sft-0.3b-lr1e5-epoch2-20261128`
- **SFT 起点**：原始两轮在线预训练 epoch1 完成（step 17358，`/home/runke.zhong/MindLM/runs/pretrain-0.3b-online-20261127-d04qdqzn/out/mindlm_pretrain_mindlm_0.3b_epoch1.pt`，SHA256 `93652aee…`）
- **SFT 数据**：`/home/runke.zhong/data/sft_t2t.jsonl`，14,096,018,369 字节、5,109,432 行，SHA256 `b5dab3d…`；在线分词，只监督 assistant 正文/工具调用/结束符，不监督 `reasoning_content`；超长整行丢弃
- **训练合同**：8 卡、batch16/rank、累积1、BF16、seq2048、lr1e-5、warmup100、余弦至最低 lr（schedule 预算 77608）、clip1.0、wd0.1、seed42；epochs=2 由 epoch2 run 完整恢复接续（首轮 38,731 updates 是独立 run，见 [docs/training/mindlm-0.3b-sft-lr-comparison-2026-11-28.md](training/mindlm-0.3b-sft-lr-comparison-2026-11-28.md)）
- **完成状态**：2026-11-28 05:22 结束，train.exit=0；末步 update 77462 / epoch 2；最终 val_loss 1.0016
- **权重**：`mindlm_sft_streaming_epoch1.pt`，3,849,827,327 字节，SHA256 `c186f4daaaa5536c6459f722106cca5ffc12b5d6d61e5af00a42260acb65018d`；已拉取 Mac 并导出 HF safetensors（`runs/weights/mindlm-sft-lr1e5-epoch2-20261128-hf/`，BF16 612MiB）

## 3. 训练 B：mix 混合数据 SFT（两轮，12-01）

- **run**：`/data/runke.zhong/mindlm-sft-mix-20261201-1herrsuc`（容器 ID `8f237474…`）
- 预训练底座（关键差异）：继续预训练产物 `/data/runke.zhong/mindlm-continued-20261130/formal-out/mindlm_pretrain_mindlm_0.3b_epoch0.pt`（step 159839，`--resume_weights_only` 重建 optimizer，start_update=0）
  - 该继续预训练：原始 epoch1 权重起步（`/old.pt`），语料 `combined.jsonl` **23,984,175 行 / 135 GB** = 原 pretrain_t2t 8,468,827 行 / 8.28GB（SHA `31efc9a6…` 一致核对）+ **新增 15,515,348 行 / 约 127 GB，来源已实测指认为 `opencsg/chinese-cosmopedia` 全量**（合成中文教程/教材叙事语料：11-28~30 下载 58 个 parquet 共 66GB → `chinese-cosmopedia-text.jsonl` 15,515,348 行 / 136.3 GB，行数与 combined 新增行数完全吻合；下载/转换脚本与日志留存服务器）。lr 5e-6；末 val_loss 2.399。注意：`docs/datasets.md` 里 11-28 的候选清单（smollm-corpus 627GB、Ultra-FineWeb 141GB 等也已下载到服务器）中只有 chinese-cosmopedia 进了 combined；新增语料为**中文合成类容**，此前"英文为主"的推测已更正。
- **SFT 数据**：`/data/runke.zhong/sft-mix-20261201-ob_shgq2/data/sft_t2t_mixed.jsonl`，13,420,555,017 字节、6,163,844 行，SHA256 `f9a858ad…`：
  - 原 t2t 4,805,119 行（**78%**，旧语料过滤超长/坏行后的量）
  - open_perfectblend 新增 1,358,725 行（**22%**，英文公开指令集）：
    MetaMathQA 386,043 / UltraInteract 272,266 / ultrachat_200k 207,855 / orca-math 199,705 / evol-codealpaca 111,264 / ultrafeedback 63,099 / AutoIF 61,492 / lmsys-arena-sharegpt 57,001 等
- **训练合同**：8 卡、batch16、累积1、BF16、seq2048、lr1e-5、warmup100、clip1.0、wd0.1、seed1337；epochs2、schedule_updates 92596（抽样估算预算，epoch 按 EOF 结束）；训练源码冻结 37 文件 manifest；W&B offline
- **完成状态**：2026-12-02 01:48 结束，train.exit=0；末步 update 93836 / epoch 2；最终 val_loss **0.9812**
- **权重**：`out/mindlm_sft_streaming_epoch1.pt`（两轮完成）、`epoch0.pt`（仅第一轮）、`best.pt`/`latest.pt` 同刻 = epoch1

## 4. 同题集对照评测（2026-12-02，GPU0，同镜像容器）

题集：12 题（lr-comparison 同源题集 `comparison-prompts.txt` 复制为 `prompts12.txt`）；解码：greedy、seed1337、max_new_tokens128。评测入口为各 run 冻结 `eval/eval_sft.py`。

| 指标 | A lr1e5-epoch2 | B mix-epoch1 |
| --- | --- | --- |
| EOS 命中 | **11/12** | 6/12 |
| 总生成 tokens | 427（收敛） | 978（近半打满截断） |
| 翻译“你好，世界” | “Hello, world” ✅ | " Hello, world!" ⚠️（可翻但格式歪） |
| 太阳系 8 行星 | 8 个全对、一句收尾 ✅ | 只列 4 个且“水星(Jupiter)”“金星(Sagittarius)” ❌ |
| 17+28 | =49 ✅ | **=43** ❌ |
| 只输出 JSON | JSON 块 ✅ | 答非所问讲 Python json 模块 ❌ |
| 只回答城市名 | “北京。”（3 token）✅ | “中国的首都是北京。” ⚠️ |
| 三条建议≤20字 | 达标 ✅ | 三条超长 ⚠️ |
| 气温无地点追问 | 诚实拒答 ✅ | 反问要地点（合理）✅ |
| 机器学习/LLM/美食 | 简洁正确 | 内容通顺但过度展开、打满截断 |

结果 JSON 与逐题对照（服务器）：`/home/runke.zhong/mindlm-eval-out/`：`lr1e5-epoch2-gpu12-20261202.json`、`mix-epoch1-gpu12-20261202.json`、`compare12.txt`。

**失败模式画像（B）**：① 停不下来——多数题膨胀到 128 截断，EOS 稀疏；② 事实/概念污染——英文数据里的 Jupiter/Sagittarius 顶掉了中文行星词；③ 格式指令遵循退化——“只输出/只回答”类约束失效。方向上与 SFT 新增 22% 英文指令集一致，但见 §5 归因限制。

## 5. 归因限制（为什么不能说“加数据没用”）

B 相对 A 同时存在三个差异，非单变量：

1. **SFT 起点底座不同**：A=原始预训练 epoch1（8.28GB 语料两轮在线预训练）；B=继续预训练 step159839（新增 135GB 中 chinese-cosmopedia 占 127GB 再练）。该继续预训练底座**从未单独做过对话评测**；其新增语料为**中文合成教程/教材类**（非英文），底座影响的性质见 §6 消融。
2. **SFT 数据配方不同**：A=纯 t2t；B=t2t + 22% 英文指令混合。行星题的英文概念污染（Jupiter/Sagittarius）**只能来自 SFT 的英文混合**（底座新增是中文语料），这条归因链现在更清晰了。
3. val_loss 口径不同分布，0.98 vs 1.00 不可比；loss 降了但能力评测退化，再次说明小题集对照不可用训练 loss 替代。
4. 另一个待排查的底座因素：继续预训练 val_loss 2.399 明显偏高（原始两轮预训练完成时约 1.7 口径不同但仍在同分布），127GB 中文合成教程文体会把模型往"教程式长篇文本生成"上拉——这可以同时解释 B 的"停不下来"（合成教程类文本少 EOS）与"中文事实反而变差"（合成内容的伪事实模式）。§6 消融结束后可验证。

## 6. 正在运行的消融（截至 2026-12-02 10:07）

`/data/runke.zhong/mindlm-sft-mix-oldbase-20261202-7att73oe`：**固定 mix 数据与训练合同，只把起点换回原始预训练 epoch1**（SHA `93652aee…`，step17358）——正是为拆开 §5 的变量 1。

- 状态：running（2026-12-02 00:36 启动），update 9873 / epoch 1，loss ~1.18，八卡各自占用正常；`train.exit` 未出现
- 权重策略与 B 相同（latest/best/epoch0/epoch1）；固定 12 题评测计划已写入 `evaluation-argv.json`（对 epoch0、epoch1 分别评）
- 本地登记：`runs/records/mindlm-sft-mix-oldbase-20261202-7att73oe/`

该 run 结束后的三方对照将给出：
- oldbase-epoch1 vs A：**数据配方**的净效应（同底座、同解码）
- oldbase-epoch1 vs B：**底座**的净效应（同 mix 数据）

## 7. 建议的下一步

1. 等 §6 跑完（预计当晚），对 epoch0/epoch1 出全部三组 12 题对照，再下数据 vs 底座的结论。
2. 若确证英文混合是主因：优先尝试**降比例**（22%→5–8%）或对英文数据做中英指令混合改写，而不是直接回退。
3. 若底座是主因：继续预训练的 135GB 语料配比需复查（该语料无 manifest，建议以后拼接时强制留 source 标记）。
4. A 的权重已导出 Transformers safetensors（含 modeling 修复，见 `runs/weights/mindlm-sft-lr1e5-epoch2-20261128-hf/README.md`），可作为当前部署候选；文档记录了导出踩坑（persistent=False buffer 不随 safetensors 重建、BF16 dtype 转换毁 complex RoPE 表）。

---

### 附：证据文件

- 上一轮 lr 对照（首轮训练身份与日志全套）：`docs/training/mindlm-0.3b-sft-lr-comparison-2026-11-28.md` 与 `runs/records/mindlm-sft-{lr1e5,lr5e5}-20261128/`
- A 两轮完成：REMOTE.md 条目“h100-03:MindLM-SFT”（epoch2 启动/完成记录）
- B 训练与评测：REMOTE.md 条目“h100-03:mindlm-sft-mix-20261201-1herrsuc”（含 2026-12-02 数据构成实测与 GPU 12 题对照）
- 消融 run：`runs/records/mindlm-sft-mix-oldbase-20261202-7att73oe/`（PLAN.md、launch-plan.json、run-status.json）
- 预训练语料实测：combined.jsonl 23,984,175 行、原 pretrain_t2t SHA `31efc9a6…`，见 REMOTE.md 同条目
