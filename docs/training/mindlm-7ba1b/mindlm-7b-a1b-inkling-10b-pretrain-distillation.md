# MindLM-7B-A1B × Inkling-2-Mini-Base 全程预训练蒸馏

2026-12-25 · 实验设计草案 · 尚未运行

另一条路线见[先自主预训练，再蒸馏继续预训练](mindlm-7b-a1b-inkling-continued-pretraining.md)，其中包含论文对照和 10B 检查点分支实验。

**主实验从随机初始化的第一个优化步开始，同时计算真实文本交叉熵（CE）和教师分布蒸馏损失（KD），直至累计 10B 个有效预测位置。** 同一批文本同时提供两种监督，每个位置只计一次。没有独立 CE 预热阶段，也无需再准备第二份 10B 语料。学习率可以正常预热。

要回答两个问题：给定相同训练文本，Inkling 能否让 MindLM 更快学会预测未见文本？计入教师推理成本后，达到同一验证损失是否更省 GPU 小时？

## 1. 师生模型与输入对齐

- 教师使用 [thinkingmachines/Inkling-2-Mini-Base](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base)，冻结参数，使用评估模式，只做文本前向。对每个真实前缀预测下一个 token，无需逐字生成续写。
- 学生从 [mindlm_7b_a1b.json](../../../config/mindlm_7b_a1b.json) 派生独立配置，保留 24 层混合注意力、128 个路由专家和 Top-8 路由。只对齐输出概率，不匹配循环层、中间状态或专家编号。
- 两端共用同一版本的 Inkling tokenizer。固定模型和 tokenizer 的 revision，记录文件校验值、BOS/EOS、文档分隔规则及有效输出 ID。用原始文本重新编码，旧 Qwen token ID 不能复用。
- [教师配置](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/blob/main/config.json) 标注 201,024 个输出槽位，未补齐大小为 200,058。学生拟采用 201,024 行，按实际 tokenizer 和教师实现核实有效文本输出集合，统一屏蔽补齐行及不参与文本预测的保留位，再做归一化。保留合法 EOS，检查每个有效标签均在集合内。
- 原配置词表 151,669，维度 2,048，输入输出权重共享。若维持共享，增加 101,079,040 个参数。7B-A1B 沿用架构名称，正式报告重新统计参数和吞吐。

## 2. 10B 训练语料与统一格式

首轮验证聚焦 **英文通用 + 代码（Python / C++ / C）+ 数学**，突出结构化推理与语言底座信号，全程固定比例混采，避免同时改变训练分布和蒸馏强度。

| 主类别 | 比例 | 预算 | `domain` 标签 | `source` 与数据来源 |
|---|---:|---:|---|---|
| 英文通用（网页） | 45% | 4.5B | `en_general` | `fineweb-edu-dedup`（可复用现有库存） |
| 英文通用（教材） | 10% | 1.0B | `en_general` | `cosmopedia-v2`（可复用现有库存） |
| 代码 — Python | 12% | 1.2B | `code_python` | `code-python`：`HuggingFaceTB/stack-edu`（`Python`） |
| 代码 — C++ | 10% | 1.0B | `code_cpp` | `code-cpp`：`HuggingFaceTB/stack-edu`（`Cpp`） |
| 代码 — C | 8% | 0.8B | `code_c` | `code-c`：`HuggingFaceTB/stack-edu`（`C`） |
| 数学 | 15% | 1.5B | `math` | `finemath-4plus`：`HuggingFaceTB/finemath`（`finemath-4plus`） |
| **合计** | **100%** | **10.0B** | | |

> **数据源说明**：`HuggingFaceTB/stack-edu` 在 Hugging Face 上仅分发 Software Heritage 的 `blob_id` 元数据，不含代码正文，准备语料时需按 `blob_id` 从 AWS S3 `softwareheritage` 桶回源拉取并过滤缺失项，再落盘为统一 Parquet。

### 统一 Raw Parquet 数据格式

原始语料统一落盘为分片 **Parquet**，与 tokenizer 解耦（不预拼 BOS/EOS），原生对接仓库内 [pipeline/token_store.py](../../../pipeline/token_store.py) 与 [pipeline/parquet_stream.py](../../../pipeline/parquet_stream.py)：

| 列名 | 类型 | 必填 | 约定 |
|---|---|:-:|---|
| `id` | `string` | 是 | 全局唯一溯源 ID（如 `fineweb_edu:<file>:<row>`、`stack_edu_cpp:<blob_id>`） |
| `text` | `string` | 是 | 清洗并归一化后的原始文本或源码正文 |
| `source` | `string` | 是 | 细粒度来源名，对应上表 6 个来源 |
| `domain` | `string` | 是 | 分域验证与分层切分标签：`en_general`、`code_python`、`code_cpp`、`code_c`、`math` |
| `group_id` | `string` | 是 | 防泄漏分组键：代码填仓库名（`repo_name`），防止同一仓库跨训练/验证集泄漏；网页与数学填文档簇或 `id` |
| `language` | `string` | 可选 | `en` / `python` / `cpp` / `c` |
| `license` | `string` | 可选 | 授权标记，便于合规审计 |

### 切分、编码与打包规则

1. 核验来源、授权和质量，做跨源去重及评测集去污染。先用 Inkling tokenizer 跑通 100M 小样本，确认特殊符号、边界和 S3 回源质量无误后，再批量准备全量 10B。
2. 按 `group_id` 划分训练和独立验证集（验证集不计入 10B），五个 `domain` 均保留独立验证切片。编码后按有效预测位置统计配额，记录各 `source` 实际消耗，避免按文档行数抽样造成长度偏差。
3. 首轮序列长度取 4096。代码尽量保留完整文件。两端读取同一份打包结果，使用相同上下文边界和位置规则。屏蔽 padding 与跨文档首 token 预测，保留文档结束预测。屏蔽损失无法阻断注意力，若后端不支持文档隔离，双方均采用 EOS 拼接并记录这一选择。

## 3. 每一步如何训练

例如一条序列为 [BOS, A, B, EOS]，师生分别在 BOS、A、B 三个位置输出分布。CE 的目标依次是 A、B、EOS，KD 在相同位置比较师生对所有有效候选的预测。移位只执行一次。

设 z_t、z_s 为教师和学生的有效输出，M 为有效位置集合。首轮取温度 T = 1、蒸馏权重 α = 0.5，全程固定。这是实验起点，尚未确定最优值。

```text
p_t = softmax(z_t / T)
p_s = softmax(z_s / T)
CE  = mean_M[-log softmax(z_s)[真实标签]]
KD  = mean_M[sum_vocab p_t * (log p_t - log p_s)]
L   = (1 - α) * CE + α * T² * KD + L_aux
```

L_aux 沿用学生现有 MoE 辅助损失及其权重，只计一次。跨卡、跨梯度累积批次按有效位置总数归一化。教师无梯度，学生通过 CE 和 KD 共同更新。T = 1 时，主损失的梯度等价于学习一半真实标签、一半教师概率的混合目标。

## 4. 先验证可行性，再扩到 10B

**首要依赖是教师后端能否返回所有输入位置的分布。** 仅返回生成 token 或真实标签的 logprob 无法计算完整 KL。先用短序列验证教师权重格式、推理后端和输出接口。

- **正确性测试**：手工检查英文通用、Python、C++、C、数学及 EOS 样本的 ID 和标签移位。相同 logits 的 KD 应接近零，α = 0 应复现 CE 基线，教师梯度应为空。确认屏蔽的无效词表槽位在块内先切片/排除再做 FP32 `log_softmax`，避免出现 `NaN`。比较分块与完整实现的损失和学生梯度。
- **显存测试**：单条 4096 × 201024 的 BF16 logits 约 1.53 GiB，尚未计入另一端和 FP32 临时量。优先按位置分块执行输出投影和损失，在块内用 FP32 归一化并及时释放。检查峰值显存，防止反向图保留全部块。
- **缓存取舍**：10B 位置的全量 BF16 logits 约 4.02 PB。优先在线计算。如需离线缓存，可试教师 Top-32 加剩余概率质量，学生对同一 ID 集合及其余桶计算 KL。该近似丢失尾部分布信息，须与完整 KL 做小样对照。仅每项 int32 ID 和 FP16 概率就约 1.92 TB，另计尾部和索引。
- **恢复训练**：保存数据游标、混采随机状态、累计有效位置、教师版本及损失配置。若使用缓存，按实际打包序列和上下文校验，避免文本相同但前缀不同导致错配。

## 5. 对照与判断标准

| 组别 | 从第一个优化步开始 | 预算 |
|---|---|---|
| 主实验 | CE + KD，α = 0.5 | 10B |
| 对照 | 仅 CE，α = 0 | 先跑 100M，条件允许延伸至 10B |

对照组单独消耗算力。两组使用相同学生初始权重、Inkling tokenizer、数据顺序、批量和**同一条按 10B 规划的学习率计划**（避免前 100M 与续跑阶段日程不一致）。先比较前 100M，主实验可直接续跑，前 100M 计入 10B。若预算只允许主实验，保留完整 10B 全程蒸馏，明确无法据此断言蒸馏优于 CE。

- 在 100M、500M、1B、2B、5B、10B 保存检查点。按 5 个 `domain`（`en_general`、`code_python`、`code_cpp`、`code_c`、`math`）逐域报告固定验证集 CE、教师到学生 KL、专家负载和训练吞吐，并补充复制/关联检索/少样本检查以监测蒸馏是否引起上下文能力退化。若对照提前结束，仅在共同区间比较。
- 以真实标签验证 CE 为主要指标。教师 KL 下降但验证 CE 无改善时，检查各领域教师质量、分词和掩码，再用短分支测试降低 α。
- 分别画验证 CE 对累计有效 token 和累计 GPU 小时的曲线。包含教师前向、缓存生成和学生训练开销。只有达到同一验证 CE 所需的总 GPU 小时更少，才能声称节省算力。

## 6. 仓库落地顺序

1. 从 [mindlm_7b_a1b.json](../../../config/mindlm_7b_a1b.json) 派生 Inkling 词表版本，确认权重共享和特殊 ID；注意 [training_utils.py](../../../training_utils.py) 的 `build_model_config` 当前会直接用 `len(tokenizer)` 覆盖 `config.vocab_size`，落地时须区分有效词表大小（200,058）与补齐输出槽位数（201,024），避免补齐行被静默裁掉。
2. 按第 2 节的 5 列 Raw Parquet 格式准备语料（复用 `fineweb-edu-dedup` / `cosmopedia-v2`，下载 `finemath-4plus`，经 S3 回源 `stack-edu` 的 Python/C++/C），经 [pipeline/](../../../pipeline/)（`token_store.py` 或 `parquet_stream.py`）完成 Inkling 重编码、按 `group_id` 切分分域验证集、按 token 权重混采与 O(1) 可恢复性校验（注意旧 [pretrain.py](../../../pretrain.py) 的 `packed` 模式不支持多卡，分布式训练统一走 `pipeline/` 链路）。
3. 参考 [training_utils.py](../../../training_utils.py) 的 `_FusedChunkedLinearCE` 分块融合思路，在训练入口接入冻结教师及块内有效词表 FP32 KD，保留纯 CE 回归路径；同时核验 DDP 与梯度累积按全局有效位置总数归一化（而非各卡等权平均）。
4. 通过短序列正确性测试、4096 长度显存测试和 100M 小样本端到端验证后，启动 10B 配对实验。

本文只定义实验方案，不修改已有训练任务。尚待实测的关键项是教师逐位置输出支持、`stack-edu` S3 回源吞吐、显存及端到端训练速度。
