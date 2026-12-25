# MindLM 从零设计的训练管线方案

> 状态：架构提案。本文定义拟议的数据、训练、恢复与验收合同，不表示功能已经实现或性能已经测量。
> 范围：预训练与 SFT，dense 与 MoE，支持通过明确合同接入不同 tokenizer；不启动训练，不调整任何正在运行的 7B 任务。

## 1. 目标与最小架构

目标是在有界资源内完成可审计的数据准备、充分混合的训练采样、token 加权优化、精确恢复和固定验证。
核心方案采用 **immutable JSONL + map-style 字节索引 + 每 epoch 全局排列 + rank 分片 + 在线分词**。
优先采用简单、可验证的实现；不要求预先生成全量 token bin，也不同时建设多套调度框架。

```text
raw JSONL → manifest / schema / normalization / dedup / grouped split
          → immutable byte-offset index + sample metadata
          → epoch permutation → rank shard → tokenize / render
          → pretrain packing 或 SFT padding + masks
          → token-normalized optimizer update → atomic checkpoint
          → fixed validation + auditable metrics
```

配置名称沿用 `max_seq_len`、`seed`、`num_workers` 等项目术语。
[预训练入口说明](../pretrain.md)、[SFT 入口说明](../sft.md)仅用于定位项目接口；本文全部默认值均为拟议选择，不等同于现有命令行为。

## 2. 不可变数据与准备产物

### 2.1 原始资产与身份

- 原始 JSONL 只读保留，以文件 SHA-256、字节数、行数和逻辑 source ID 登记；禁止原地重排或覆盖。
- manifest 记录 schema、编码、许可、数据域、采集版本、准备代码版本及全部派生产物哈希。
- 每条记录保留原始文件哈希、字节 offset、字节长度和行号，以支持定位；路径变更不应改变内容身份。
- `sample_id` 由原始资产身份与行位置确定；规范化内容哈希、去重组 ID 单独保存，不用数组下标作为稳定身份。
- 同内容多条来源保留 provenance 关系；重复代表项按固定规则选择，不能由并行任务完成顺序决定。

### 2.2 校验、规范化与去重

预训练 schema 要求 `text: string`，允许 `source/domain`；SFT 要求完整 `messages`，工具样本携带可验证的 `tools`。
准备阶段拟执行 UTF-8/JSON/schema 校验、空文本与角色检查、控制字符策略、Unicode 与换行规范化。
规范化应保留代码缩进等语义，规则编号、参数、前后计数与拒绝原因均写入统计。
原文不被规范化结果覆盖；索引指向原文，读取时执行同一冻结规则，或引用单独的规范化 JSONL 派生物。

在 split 之前做精确去重；近重复、同文档切片、同会话、同题变体组成防泄漏 group。
近重复算法、阈值与连通分组版本必须冻结；不声称有限规则能识别所有语义近似。
全流程记录 raw、schema-valid、normalized、deduplicated、split、token-filtered、supervised 等数量及各原因计数。
训练时发现内容不符合准备合同应明确报错，不静默跳样本改变采样序列。

### 2.3 固定分组切分

- 用冻结的 group ID 与 split seed 计算哈希桶，固定分配 train/validation/test；epoch seed 不参与切分。
- 同一 group 只能归属一个 split；跨 source 的重复组也必须一致，切分与 world size、rank、worker 无关。
- 按语言、领域、来源等预先定义 strata，统计每组分布；多域 group 用固定归属规则处理。
- 用各 stratum 内 group 哈希选择固定验证 ID，设定容量与最低覆盖；小域保留不足说明，不复制样本凑数。
- 验证不是文件前缀，也不是每次重抽；代表性报告需给出各域样本数、长度分布和监督 token 数。
- 分组哈希比例仅保证统计意义上的比例，不承诺每域恰好等于目标百分比；如需精确配额应冻结完整组分配表。
- 测试集只用于预先声明的最终评测，不能进入训练采样或学习率选择循环。

## 3. 轻量离线索引

拟议 PREP 仅扫描原始行，生成 byte offset、文件 ID、长度、sample/group ID、split、domain 与过滤状态。
**索引构建不强制分词**；token 长度和监督 token 计数可在可选预检或按需缓存中生成。
索引 schema 与规范化、去重、split、过滤规则独立编号，manifest 绑定所有版本。
SFT 的 tokenizer 相关超长过滤需要专门资格表；冻结后才确定有效训练集合与排列长度。
资格扫描可只保存长度与有效性，不必保存 token 序列；不得用字符长度冒充精确 token 长度。

拟采用连续二进制数组与只读 mmap，避免把数百万条元信息展开为 Python 对象。
以 500 万条为容量示例：int64 offset 约 40 MB，int64 permutation 约 40 MB，uint32 length 约 20 MB。
file ID、sample/group ID、域、资格位图等另计；40 MB 为十进制，约 38.1 MiB，不是总内存上限。
还需预算排列生成 workspace、每 rank 视图、页缓存、tokenizer、批次队列和 packing buffer。
共享 mmap 可共享文件页，但 RSS、物理驻留和多进程私有分配应分别测量，不能简单相加或一概视为零。

## 4. 全局采样、混合与分布式尾部

### 4.1 每 epoch 排列与 rank 分片

默认对有效 train ID 集合生成 seed 派生的全局排列 `P_e`，然后才按 `P_e[r::W]` 分给 rank。
随机数算法、库版本、seed 派生规则、索引顺序和排列哈希进入合同；默认将 int64 排列保存为磁盘 mmap。
排列必须覆盖 `[0, N)` 且为双射；可替代为经过覆盖性验证的确定性双射，不以普通哈希取模替代排列。
每 epoch 使用不同 seed，validation/test ID 与顺序不随 epoch 变化。

普通 DDP 要求各 rank 参与相同次数的同步更新；默认在全局样本层截去 `N % W` 个尾项，并记录 ID 与数量。
各 rank 再按统一 microbatch/累积协议处理 pack 数量差异，不能因某 rank 先 EOF 而直接退出 collective。
可选 padding 策略重复确定的 ID 使长度可整除，必须统计重复样本及其监督 token；不能宣称无重复。
默认 drop 策略也不能宣称每 epoch 使用所有样本；被丢弃项可能随 epoch 排列改变。
如要求完全一次覆盖，需另行设计不等长 rank 的 collective EOF、空批次与归一化协议，并通过专项验收。

### 4.2 来源权重与 epoch 定义

默认自然分布模式只排列，不改变 source 频次；随机排列不等同于配比控制或重采样。
可选 source schedule 在排列层之外运行：先确定各源配额与位置，再消费各源内部排列。
无放回配额模式需说明源耗尽后的停止或配额截断；跨 epoch 轮换未选数据时保存各源游标。
有放回模式允许同条重复，按固定 draws 或 token budget 定义 epoch，记录实际覆盖率与重复率。
不能同时承诺任意权重、有限源无放回、所有源一次覆盖和固定 epoch 长度。

row 比例与 token 比例分别声明：长文本域会改变 token 配比，SFT 还需区分输入 token 与监督 token。
若按 token 配额调度，需冻结长度元数据或定义在线预算结算与超额策略；所有舍入和剩余额处理确定化。
streaming weighted interleave 仅作为超大远端数据的可选模式；它不天然等于有限集合全局均匀排列，恢复协议单独验收。

## 5. 分词、读取与并行预算

默认按全局逻辑序号读取 JSONL，在线规范化与分词，采用有界 prefetch；先以 `num_workers=0` 建立参考序列。
可选 token cache 以内容、规范化、tokenizer、renderer 和 mask 版本组成 key，缓存命中不改变输出序列。
多 worker 仅负责确定性转换；主进程按逻辑序号合并，不按 worker 返回时间排列。
逻辑序列先于 rank/worker 分配定义；改变 worker 数不能改变某位置的 sample ID，严格恢复仍校验执行合同。
设置 CPU 线程、队列条数与总字节上限，避免 tokenizer 线程与 worker 线程叠加超配。

全局随机访问可能带来 SSD 小块随机 seek、页缓存压力；应实测 mmap、pread、批量读取与缓存策略。
允许先并发读取再按原序交付，不允许把按块排序读取后的顺序直接作为同一个排列。
block shuffle 或局部窗口打乱属于另一采样合同，须独立命名、记录随机性口径并验收。
prefetch 已发出不代表已消费；精确恢复必须保存队列状态，或从已提交游标确定性重算尚未消费的工作。

## 6. 预训练：文档、边界与 packing

采样单位是完整文档；split 与排列均先于 packing，不能先拼 token 再切分数据集。
正文用不自动插入特殊符号的编码方式；边界 token 从 tokenizer 合同解析，必要时追加且不重复添加。
文档边界与对话 EOS 可以不同：Qwen 合同可分别选择 `<|endoftext|>` 与 `<|im_end|>`，ID 不硬编码。
边界本身作为 next-token 监督目标；是否允许跨文档 attention 在合同中声明，默认允许并依赖边界区分。

以拟议 `max_seq_len=2048` 为例，packer 构造 2049 token：`input=record[:-1]`、`target=record[1:]`，各长 2048。
默认相邻 record 共享一个边界 token：每次消费 2048 token 并保留最后一个作为下一输入，避免漏掉连接处的 next-token 对。
长文可跨 record；每个 token 的 sample ID 与文内位置映射到 packed record，便于审计。
文档在全局序列之后分给 rank，各 rank 独立 packing；world size 改变会改变组合，严格恢复不允许切换。
worker 不单独持有隐式 packer；rank 主 packer 按逻辑序列串行更新，确保并发读取不改变组合。

epoch 尾部默认输出有效的短 pack 并 padding，其 target padding mask 为零；不足两个 token 的尾部计数后丢弃。
尾部不隐式跨 epoch 携带；如选择跨 epoch buffer，必须成为另一明确合同并保存 epoch 标记与余量。
各 rank pack 数量不同采用同步 EOF 协议：每轮共同判断是否仍有有效输入，耗尽 rank 提供零监督 dummy。
全局都耗尽时一起结束；多出的 dummy 不计入有效样本、token 或 coverage。

## 7. SFT：完整会话与监督语义

完整 conversation 是采样、去重、split 与长度过滤单位，不能把同一会话的轮次分到不同 split。
默认一会话一序列并 padding，不引入跨会话 packing；未来启用时须另外定义 attention 与位置边界。
超长会话整条过滤，不截断工具调用链或 assistant EOS；记录 sample ID、token 长度、原因与过滤版本。
零监督、未知角色、无匹配工具定义、非法调用等资格条件在冻结训练索引前验证。

- system/user 文本、工具 schema、tool response 为上下文，不参与 loss。
- assistant 正文与 assistant 发出的 tool-call payload 参与 loss，包括合同声明的回答/调用终止 EOS。
- role header、控制符、换行等逐项定义是否监督，不能用正文搜索推测角色边界。
- 默认不训练 reasoning：移除显式 reasoning 字段或按冻结规则排除其监督；模板自动产生的思考控制符同样明确处理。
- padding、被排除 span 和目标序列之外的位置全部 `ignore_index`，shift 后 mask 必须与 target 坐标一致。

Qwen 接入需冻结 tokenizer 文件、special-token map、chat template、库版本及 generation-span renderer 哈希。
训练渲染 `add_generation_prompt=False`；生成评测使用匹配的 assistant generation prompt 和同一非 reasoning 策略。
模板 generation mask 需核验 assistant 普通回答、工具调用与 EOS；不支持的模板直接拒绝，不猜测 token ID。
构建模板 fixture，逐 token 展示角色、目标与监督位，覆盖用户正文包含模板标记的情况。
模型 embedding/head 维度应与词表及新增特殊 token 合同一致；更换 tokenizer 属于新数据/训练合同。

## 8. 更新语义与数值合同

### 8.1 全局监督 token 归一化

每个累积窗口令 rank `r` 的有效监督 CE 总和为 `S_r`，有效 token 总数为 `T_r`。
目标是 `L = sum_r(S_r) / sum_r(T_r)`，不能先平均每条样本或每个 microbatch 的 mean loss。
假设标准 DDP 对梯度取 world-size 平均，令每 rank 反传 `W * S_r / T_global`，得到目标梯度。
若预先未知 `T_global`，可累积 `S_r` 的梯度，再在同步后按 `W / T_global` 缩放；两种路径只能选一种。
不得再除一次累积步数；token 数应使用 target mask，MoE router auxiliary loss 则独立定义系数与归一化。

累积期间前若干 microbatch 使用 `no_sync()`，最后一次所有 rank 同步；EOF 时也执行共同的尾窗口协议。
单 rank 零监督提供连接模型图的零损失与必要 dummy forward/backward，参与相同 collective。
若 `T_global=0`，所有 rank 一起跳过 optimizer 与 scheduler update，不做除零，不推进有效更新计数。
MoE 还需核验专家路由 collective 与 unused-parameter 策略，不能仅凭 dense dummy 测试判定等价。

### 8.2 精度、裁剪与内存

提议 FP32 主参数/optimizer 状态与 BF16 autocast；FP16 若启用必须保存 scaler，BF16 不默认依赖 scaler。
CE 汇总、token 计数与关键归一化采用足够精度；分别记录 local/global loss、非有限值与溢出状态。
梯度完成同步、unscale 和 token 归一化后，检查有限性，再统计裁剪前范数、执行裁剪、记录裁剪后范数与系数。
任一 rank 非有限需全局一致决定停止或跳步，所有 rank 的 optimizer/scheduler/scaler 状态保持一致。

内存预算包括参数、梯度、optimizer、DDP buckets、激活、attention workspace、MoE 通信、队列与 checkpoint 峰值。
sequence length、microbatch、gradient checkpointing 与累积步数按端到端测量选择；静态状态估算不能保证显存可容纳。
`max_updates` 是硬停止条件；`estimated_updates` 只用于容量估计，不能冒充精确 tokenization 后的更新数。
scheduler 按成功 optimizer update 推进；warmup、总预算、最小学习率与尾窗口规则冻结，恢复时不重置。

## 9. 精确恢复与原子 checkpoint

### 9.1 训练合同和游标

checkpoint 拟保存以下合同哈希：数据 manifest、索引/资格表、split ID、排列算法、tokenizer、renderer、mask、mix schedule、模型与代码。
同时保存 world size、rank 划分、packing、batch/累积、精度、优化器与 scheduler 参数，缺失或不一致时拒绝严格恢复。
默认仅在完成 optimizer update 后提交 checkpoint；若开放累积中间保存，须额外保存部分梯度与累积 token 分母。

每 rank 状态包括 epoch、全局逻辑位置、source 游标、已发出/已消费位置、提交位置、pack buffer 及 token provenance。
保存 RNG（Python/NumPy/CPU/CUDA）、模型、optimizer、scheduler、scaler，以及各 rank 本地随机状态。
已发出的预取队列可完整序列化，或从稳定起点重放并验证下一个 batch 哈希；不能仅保存 loader 发出计数。
严格恢复后续 sample ID、pack/mask、loss、学习率与更新应与连续运行逐项比较；浮点容差与确定性后端另行声明。

默认 world size 变化拒绝恢复；弹性恢复作为独立协议，需重新定义未消费全局序列和 pack 边界，不承诺逐步数值等价。
weights-only 仅作新 run 初始化，重置优化器/游标/scheduler，并登记 parent checkpoint，不称为同一次精确恢复。

### 9.2 分布式提交

所有 rank 在共同 update 边界参与保存；分片 optimizer 由所有 rank 参与 consolidation，不能只让 rank 0 调用 collective。
rank 0 在同一文件系统写唯一临时路径，保存所有 rank 状态、校验和与完成 manifest，flush/fsync 后原子 rename 发布。
多个文件时先写临时目录与校验清单，再原子发布目录或提交指针；消费者只接受完整提交，不读取半写产物。
rank 0 捕获磁盘写入/空间/rename 异常，将成功状态或错误 broadcast 给所有 rank，之后共同继续或终止。
rank 崩溃导致 collective 无法完成时由超时与 launcher 统一退出；不能假设 broadcast 能恢复已经失联的进程。
保留上一份有效 checkpoint，只有新提交校验通过才更新 latest 指针；存储峰值与 consolidation CPU/GPU 暂存单独预算。

## 10. 验证、生成与观测

验证固定 eval IDs、顺序、renderer 与 mask，独立于训练 RNG；评估不改变训练游标或 pack buffer。
各 rank 累加 `sum_CE` 和 `sum_supervised_tokens` 后 all-reduce，汇报比值与 `exp(loss)`，不平均 rank mean。
验证采样默认不重复；需要等长 forward 时用零权 dummy，而非把重复 ID 计入分母。
同时输出 domain loss、样本/有效 token 数、过滤数与覆盖；零 token 域标为不可计算，不记成零 loss。
验证预算若为固定子集，需冻结明确 ID，且不能把该指标写为全量验证。

checkpoint 生成评测冻结 prompts、生成参数与 stop-token 合同；EOS 从匹配 tokenizer 动态解析并区分文档结束/对话结束。
记录正确终止比例、长度、工具调用结构与必要的人工审阅，不把 fixture 或短跑当成 benchmark 结论。
训练阶段切换或模板变化应建立独立可比较评测合同，测试集保持隔离。

W&B 默认 offline，绑定稳定 run ID；同一次严格恢复沿用 ID 与单调 optimizer step，之后显式 sync。
每个独立实验或并行分支使用唯一 run/output ID，登记 parent 与合同哈希；不能合并不同合同的曲线。
epoch 是独立字段，不用重置 step 表示；同步重试需避免重复提交相同 event ID。
记录 raw CE sum/token count、update loss、学习率、梯度范数/裁剪、吞吐、加载等待、显存、EOF/dummy 与各域比例。
滚动 loss 由窗口内 CE 总和/监督 token 总和计算，窗口长度与 raw 指标同时保留，不用视觉平滑代替真实数值。
异常值保留并标注，不删除、重标 step 或裁轴制造效果；样本追踪仅记 ID、域、长度、mask 和授权存储位置。
原始文本、工具参数与个人信息默认不上传 W&B；内容抽查需访问控制、脱敏、留存期限与审计记录。

## 11. 分阶段落地与验收门禁

以下均为待执行的验收要求，不代表已经通过；每阶段产物经审查后才进入下一阶段。

| 阶段 | 拟议产物 | 明确门禁 |
|---|---|---|
| PREP | CPU manifest、索引、统计、split IDs | 全量哈希可复算；group 跨 split 交集为零；计数守恒 |
| CPU dry-run | 小语料 sampler/renderer/packer | ID、token、mask 与尾部黄金输出完全一致；不加载大模型 |
| 分布式 fixture | 2/3 rank 小模型或合成图 | 不整除 N、零监督与不等 pack 数均结束；梯度对齐单进程参考 |
| 短 GPU 运行 | 经授权的有限更新独立 run | 有限梯度、固定 eval、内存与恢复证据齐全；预算到点停止 |
| 扩容候选 | 端到端容量与吞吐报告 | 数据/数值门禁通过，资源预算经批准；不触碰正在运行任务 |

### 11.1 必须具备的可重复测试

1. 构造按 domain 连续排序的合成 JSONL，保留排列前后各窗口域计数、最长同域段和 sample-ID 序列。
   对固定 seed 验证确定输出与双射覆盖；统计混合指标使用预先固定容差，不声称每个小窗口比例精确。
2. 验证无放回覆盖、drop/padding 的明确数量，以及加权 quota/replacement 各自的频率、重复与源耗尽语义。
3. 在 world size 1/2/3 和不同 rank/worker 下验证 split 完全一致；固定 world size 下逻辑排列与 worker 数无关。
4. 验证预训练 EOS、2049→2048 shift、record 连接处目标、短尾 padding 与各 rank pack 数不同时的 EOF。
5. 验证 SFT 多轮、tool call、tool response、reasoning、EOS、模板标记正文、超长和零监督的逐 token mask。
6. 用不同长度/监督密度 microbatch 对比单进程全局 token CE 梯度，覆盖累积尾窗、零监督 rank 与全局零 token。
7. 连续运行与保存恢复对比：包含非 epoch 边界、非文档边界的 pack buffer、非空 prefetch 与不同源剩余额。
   在同合同下核对后续 batch 哈希、优化器/学习率/随机状态与权重；浮点等价标准预先写明。
8. 注入截断 checkpoint、错误哈希、磁盘满、rename 失败与 rank 退出，验证不发布半成品、统一退出和上一提交可读。
9. 校验 world-size/数据/tokenizer/模板合同不匹配会拒绝严格恢复；weights-only 建立新 run 并清空训练状态。

### 11.2 性能验收口径

端到端计时包含 JSONL I/O、在线分词、render/mask、packing、通信、optimizer、验证和 checkpoint，不只测 GPU kernel。
分别记录冷/热缓存、SSD 类型、worker/线程、batch/context、dense/MoE、软件版本与峰值 CPU/GPU 内存。
报告有效监督 tokens/s、输入 tokens/s、样本/s、padding/dummy 比例、P50/P95 等待与恢复重放耗时。
性能目标由代表性短跑与预算评审后制定；本文不承诺吞吐提升，也不把容量算术当作实测结果。

## 12. 拟议最小配置与范围边界

| 配置项 | 示例提案 | 合同含义 |
|---|---|---|
| 数据模式 | indexed JSONL | 原始文件不可变，map-style mmap 索引 |
| 排列 | global memmap int64 | 每 epoch seed 派生，全局先排列后分片 |
| 混合 | natural，无 replacement | source weighting 显式另选 |
| 上下文 | 2048 | 预训练构造 2049 token，非项目既有默认声明 |
| workers / prefetch | 0 / 有界 2 batch | 参考路径；扩展前先做序列等价验证 |
| DDP 样本尾部 | drop `N % W` | 记录未使用 ID；pack 尾部采用 collective EOF |
| SFT 长度策略 | 整会话超长过滤 | tokenizer 相关资格表冻结并计数 |
| 恢复 | strict，同 world size | 合同哈希和全部 rank 状态一致 |
| 停止 | 明确 max_updates | scheduler 预算独立声明，不以估算替代停止 |
| 观测 | W&B offline | 同 run 严格恢复，独立分支唯一 ID |

首期只建设上述索引参考路径及必要门禁；token cache、弹性恢复、streaming interleave 和 SFT packing 作为独立候选。
本提案不修改模型、训练脚本、数据文件或现有作业；落地应另行审批，每阶段只接受可复算产物与实际执行证据。
