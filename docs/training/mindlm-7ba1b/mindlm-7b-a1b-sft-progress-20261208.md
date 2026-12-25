# MindLM-7B-A1B 预训练 + SFT 全阶段训练报告

## 报告范围与模型身份

**本报告的“全阶段”仅指当前 MindLM-7B-A1B 的从零预训练 r03 + 接续该 7B 权重的 SFT，不包含旧 MindLM-0.3B。** 两者属于不同模型与训练 run 谱系；当前 7B 不是由旧 0.3B 扩容后续训。旧 0.3B 的 loss 曲线、数据统计、训练步数与评测结果均不拼入本报告，也不与当前 7B 作跨模型比较。

| 身份字段 | 旧 MindLM-0.3B-SFT（仅作身份辨别，不属于本报告训练范围） | 当前 MindLM-7B-A1B（本报告对象） |
|---|---|---|
| 总参数量 | 320,779,200 | 7,010,357,536 |
| 架构 | Dense decoder-only Transformer；GQA 15 个查询头 / 5 个 KV 头 | MoE，128 routed experts、Top8；GDN 线性注意力 + 全注意力混合 |
| 层数 / 隐藏维度 | 32 / 960 | 24 / 2048 |
| 分词器 / 词表大小 | `mindlm_tokenizer` / 6400 | 冻结 Qwen3 tokenizer / 151669 |
| 最大上下文 | 2048 | 4096 |
| 本次可核身份与谱系边界 | 本地导出目录 `runs/weights/mindlm-0.3b-sft/`；不据已改名目录猜测旧 run 或父权重 | `pretrain-7b-a1b-qwen-zero1-20261203-r03` → `sft-7b-a1b-zero1-20261207`（attempt2） |

旧模型字段依据本地 [中文 README](../../runs/weights/mindlm-0.3b-sft/README.md) 与 [config.json](../../runs/weights/mindlm-0.3b-sft/config.json) 核对；随附 tokenizer 的词表与 merges 和仓库 `tokenizers/mindlm_tokenizer/` 一致，不据此声称所有 tokenizer 文件逐字相同。当前 7B 身份依据文末已归档的 r03 启动日志、PRETRAIN_CONTRACT 与 SFT 谱系证据核对。本报告中的 **预训练 update6772、最终 pretrain val_loss=2.383439771，以及 SFT update2872、最新固定 SFT val_loss=1.112286933，全部只属于当前 7B**；既不代表旧 0.3B 的结果，也不作为跨模型能力比较。历史 0.3B reference 图如用作呈现样式参考，仅代表风格，不是当前 7B 实测证据。

**报告日期：2026年12月8日；SFT现场快照固定为17:51:48（北京时间，UTC+8），不是实时状态。** 统计截止日志 update 2872，日志最后修改时间为17:51:39。本报告仅进行只读核查与文档归档，没有启动评测、改动训练配置/源码/容器或修改权重。

## 一、总体结论

1. **预训练已完成，正式 SFT 仍处于第一轮早期。** r03 预训练以 update 6772 正常结束，真实退出码0，最终验证损失2.38343977。当前 SFT 已完成2872次优化器更新，容器仍在运行，无OOM、无重启，训练退出文件尚不存在。
2. **训练数值与工程链路已跑通，但不能据此判定模型质量达标。** 已记录的2872步 loss/grad_norm 均有限；周期验证与真实大 checkpoint 保存已执行至2500步。最近100步平均训练 loss 为1.465825；最新固定验证 loss 为1.112287，较2000步的1.075990回升，应继续观察，不能仅凭单次回升认定过拟合。
3. **当前速度对应月级训练周期。** 最近100步约33.480秒/update、616.58监督token/秒（八卡合计）。按156756步调度预算线性外推，尚余约59.63天的纯训练更新时间；这不是完成日期承诺，且不含后续验证、保存、故障与其他额外耗时。真实epoch结束由数据EOF决定，而非预算步数决定。
4. **现有质量证据仅为2500步checkpoint的六题CPU定性小测。** 已出现身份误述、格式不遵循、重复及工具调用失败，六题均达到32token上限而截断。尚无正式benchmark成绩或相对底座提升结论。

## 全阶段总览与时间线

本报告覆盖同一MindLM-7B-A1B模型从随机初始化预训练到权重接续SFT的完整已执行阶段，而非仅报告SFT。这里的“全阶段”指预训练及当前SFT，不表示SFT已完成。使用**Qwen3分词器**不代表加载Qwen基座模型权重；模型是本项目7B-A1B MoE，GDN线性注意力与全注意力混合结构。

| 时间（北京时间） | 阶段与事实 |
|---|---|
| 12月3日15:56:39 | r03从零初始化，8卡正式预训练启动；r01/r02在启动层失败，没有优化器更新 |
| 12月7日05:52:34 | r03一轮数据EOF完成，update6772，真实train.exit=0 |
| 12月7日，预训练结束后 | 最终epoch0权重10前缀raw续写及动态双停止符复验；是历史小样本观察，不是benchmark |
| 12月7日09:48:41 | SFT attempt2从r03最终epoch0模型权重初始化，新建SFT优化器 |
| 12月8日16:33—16:35 | 历史SFT step2500 CPU六题小测完成 |
| 12月8日17:51:48 | 本报告保留的SFT只读快照：update2872，首轮进行中；没有用补充预训练证据的采集时刻冒充SFT实时进度 |

| 合同项目 | 预训练r03 | SFT正式运行 |
|---|---|---|
| 数据 | `pretrain_t2t.jsonl`，8,275,074,893字节 | `sft_t2t.jsonl`，14,096,018,369字节 |
| 初始化/目标 | 随机初始化；packed文本全部有效目标token | r03最终模型权重；assistant最终正文、tool calls、结束符监督 |
| 模型/分词器 | MindLM 7,010,357,536参数；冻结Qwen3 tokenizer | 同模型配置及相同四文件tokenizer，Renderer4仅补内存mask注解 |
| ctx/并行/精度 | 4096；8卡、ZeRO1、BF16 autocast、FP32参数、checkpointing all | 相同 |
| batch/累积 | 1/rank × accum8 × 8卡；名义64 packed序列/update | 1/rank × accum8 × 8卡；名义64对话记录/update |
| 每步token口径 | 完整update为262144目标token，尾部不完整update除外 | 变长输入/assistant-only监督，不能用64×4096充当实际token |
| LR/warmup | 2e-4 / 132；最终2e-5 | 1e-5 / 100；快照9.99305376e-6 |
| epoch/调度 | 1轮；预算6600、实际6772，EOF结束 | 2轮；预算156756，快照2872，EOF结束 |
| 验证 | 每500步及EOF；每次524288目标token | 每500步；快照每次41583监督token |

两阶段的loss、token/s分母及样本不同，表中并列用于解释合同，**不能直接相减或相除宣称SFT质量提升或性能退化倍数**。后文SFT证据和数值保持原17:51:48快照。

## 预训练完整报告：r03（已完成）

### P1. 运行身份、数据与冻结合同

正式run为 `/data/runke.zhong/MindLM/runs/pretrain-7b-a1b-qwen-zero1-20261203-r03`；宿主 `reexen-h100-03`（SSH `h100-03`），容器同run名、ID前缀 `ff53b985d970`。本次只读inspect确认exited、ExitCode=0、OOMKilled=false、RestartCount=0；`work/logs/train.exit`真实内容为0。12月3日15:56:39至12月7日05:52:34，按整秒时间戳为**85小时55分55秒**（309355秒，即3天13小时55分55秒）；exit文件mtime为05:52:34.080028，容器FinishedAt为05:52:34.090504706。启动时间精度只到秒的墙钟差，不伪称纳秒精确训练计时。

- 数据只读挂载：宿主 `/home/runke.zhong/data/pretrain_t2t.jsonl` → 容器 `/data/pretrain_t2t.jsonl`，**不是sft_t2t.jsonl**。本次stat为8,275,074,893字节、mtime_ns=1794357593000000000，与启动冻结数据身份一致。日志PRETRAIN_CONTRACT的SHA256为 `31efc9a6fa7430769c0e78cde1c8ec0273ac7bbad20614c0ee58bccef327cc9d`；本次未全语料重哈希或分词，不把stat等同内容校验。
- 从零训练MindLM `mindlm_7b_a1b`，7,010,357,536总参数，约1.065B active/token；24层、dim2048、128 routed experts、Top8、vocab151669，GDN + attention混合，不是Qwen模型继续预训练。四文件Qwen tokenizer摘要见原始contract，与后续SFT一致；EOS属性为 `<|im_end|>`，训练文档边界动态解析为 `<|endoftext|>`。
- 冻结entrypoint/actual-argv与实际contract核对：ctx4096、8×H100、batch1/rank、accum8、ZeRO Stage1、BF16 autocast（参数/Adam FP32）、gradient_checkpointing=all、epochs1、peak LR2e-4、warmup132、schedule_updates6600、limit_updates0、weight_decay0.1、clip1、loss_chunk256、seed1337、num_workers0、shuffle_window1024、heldout5000ppm、prefix_chars30。每500步eval/save，log_interval1，validation_max_records128全局（16/rank）、eval batch1；W&B offline ID `tnut8v2o`，不代表已同步云端。
- 在线JSONL分词与packing，名义1×8×8=64个packed训练序列/update，**不是64条原始JSONL记录**；完整update为8×1×8×4096=262144目标token。全6772条指标中6763条是完整update，最后9条因分布式各rank陆续EOF而有效token减少，最终仅24576目标token。全部日志 `supervised_tokens` 求和为**1,774,190,592**，这是已执行优化更新的目标token计数，不是原始语料精确总token数，不能加尾数后冒充全量分词结果。
- 实际6772大于预算6600是**学习率调度预算不作硬停止、自然EOF控制结束**：冻结 `pretrain.py` 的 `build_training_plan` 将schedule_updates作为LR horizon（行572—590），`distributed_batches_with_last`直到全部流EOF（行806—819），训练停止上限只检查limit_updates（行1251—1254），当前为0。末指标验证LR=2e-5；最后记录 `train_discarded_tail_tokens=21836`。该tail计数不能解释或归因“多出的172步”，没有此因果证据。

r01是network-none容器hostname/rendezvous解析失败，exit1；r02是嵌套shell引号解析失败，exit2。冻结amendment记录两者均0个contract、0个metrics、0个checkpoint，没有rank训练更新；仅作启动历史，**不与独立r03的loss曲线拼接**。冻结准备文档的“未启动”和启动STATUS的“运行中”是历史状态，以本次最终exit及完整日志为完成依据。

### P2. 完整训练loss趋势与验证序列

已解析全部**6772条PRETRAIN_METRICS JSON**，update1—6772连续无缺失/重复，loss、pre-clip grad_norm、LR及吞吐均有限。首步loss=12.309349760，最终loss=1.894937555；首100步均值8.265250、范围6.097749—12.309350；末100步（6673—6772）均值2.011721、范围1.648058—2.274977。以下分段窗口均为100个update的算术均值，不是全语料验证，也不是token加权epoch loss：

| Update窗口 | train loss均值 |
|---|---:|
| 1—100 | 8.265250 |
| 501—600 | 3.343605 |
| 1001—1100 | 2.749368 |
| 1501—1600 | 2.137437 |
| 2001—2100 | 2.056552 |
| 2501—2600 | 2.130494 |
| 3001—3100 | 2.044595 |
| 3501—3600 | 1.964192 |
| 4001—4100 | 2.130876 |
| 4501—4600 | 1.676223 |
| 5001—5100 | 1.269251 |
| 5501—5600 | 1.798270 |
| 6001—6100 | 1.627876 |
| 6501—6600 | 0.995454 |
| 6673—6772 | 2.011721 |

训练早期显著下降，后期按在线数据组成有明显非单调波动（如6501—6600较低、末100步回升），不能只取最低训练loss或末尾单点作能力结论。全部周期与EOF验证如下，每次验证524288目标token：

| Update | pretrain val_loss | 位置 |
|---:|---:|---|
| 500 | 3.661512764 | 首次周期验证 |
| 1000 | 3.063460585 | 周期验证 |
| 1500 | 2.866488088 | 周期验证 |
| 2000 | 2.608324969 | 周期验证 |
| 2500 | 2.490183173 | 周期验证 |
| 3000 | 2.448596075 | 周期验证 |
| 3500 | 2.574610483 | 周期验证 |
| 4000 | 2.369412498 | 周期验证 |
| 4500 | 2.398583813 | 周期验证 |
| 5000 | 2.437101346 | 周期验证 |
| 5500 | 2.432161404 | 周期验证 |
| 6000 | 2.469171339 | 周期验证 |
| 6500 | 2.332260343 | 全部已记录验证的最低值 |
| 6772 | 2.383439771 | 最终EOF验证 |

**独立重算最低值为update6500的2.332260343，不是update4000的2.369412498。** 最终2.383439771比最佳回升0.051179428，仍低于首次3.661512764。该有界固定heldout窗口不是完整验证集或benchmark；仅凭回升不能确认过拟合或推导总体能力。

### P3. 吞吐、计时与工程完成证据

全部update以 `supervised_tokens / tokens_per_second` 还原训练更新时间，再用token总和/时间总和聚合：全程约**7128.60目标token/s、36.752秒/update**，单步吞吐中位数7125.98。排除首步及9个不完整尾部update，6762步聚合7134.87 token/s、中位数7126.05，实测范围6826.53—10282.22；不能把全部观测写成严格7k—7.8k区间。首步2087.68 token/s，末步因少量有效token为947.62；末100步聚合6859.82 token/s。初期完整窗口也有超过8k的观测，而大多数记录约7k；完整原始统计见analysis.json。

这些是8卡合计、packed预训练全部目标token；SFT前述616.58是assistant-only监督token/s，两者不是同口径。训练器在eval/save前形成metrics，并在之后重置计时，聚合速度不含周期验证与约84GB checkpoint写盘等成本，**不能用该速度还原全部85小时55分55秒墙钟**，也不未经验证归因瓶颈。

日志保存：update500、1000、…、6500均有latest保存，EOF update6772记录latest→epoch0→latest；只有一轮，因此仅epoch0完成权重，没有epoch1。正式根目录下 `work/checkpoints/` 本次stat：

| 文件 | 字节数 | mtime（北京时间） | 证据层级 |
|---|---:|---|---|
| `mindlm_pretrain_mindlm_7b_a1b_epoch0.pt` | 84,137,070,175 | 12月7日04:48:43.184072 | 本次保存日志+stat；历史续写strict load与metadata |
| `mindlm_pretrain_mindlm_7b_a1b_latest.pt` | 84,137,070,175 | 12月7日05:51:48.722466 | 本次保存日志+stat，不据同size推断同hash |

epoch0历史实测SHA256为 `728cdf68252c1fbbd2d39b826a170de56e167ba321418f016a7542adffaff245`；历史续写读取内部metadata为stage=pretrain、epoch0、step6772、epoch_complete=true，strict load所有keys匹配。本次**没有重新加载/复制84GB权重或全量哈希**，不把保存日志、stat或历史metadata混称本次完整内容校验。latest是滚动原子替换，不是永久step6500归档；最低val对应的历史latest曾保存，但本次未发现独立best权重，不能承诺仍可取回6500版本。

### P4. 最终预训练raw续写观察（历史10题，不是benchmark）

最终epoch0/step6772真实H100测试为无chat模板的固定10条raw前缀，greedy/max_new96，包含中文解释、常识、自然、故事、列表，英文解释/故事，Python add/factorial及算术。初版误将tokenizer.eos属性 `<|im_end|>` 单独用作停止符，忽略了预训练文档边界 `<|endoftext|>`，所以跨文档输出不能全视为同篇退化。后续同条件复验从冻结tokenizer与训练contract**动态解析双stop**（本次实际解析ID为151643/151645，不应在通用入口硬编码）。

双stop历史复验生成709个新token、709次forward logits均有限；3/10命中文档边界并立即停止，其余7题96token截断。9/10与初版截至首stop的IDs严格一致；英文故事第11个新token存在跨run差异，根因未确认，不写成10/10精确复现。中文短解释/应用列举较通顺；`12 + 8 =`局部续出20；两个简单Python函数首行正确但未执行代码。已观察月球公转周期混淆、沸点/健康列表循环、故事漂移与重复，英文选择题格式污染和严重复读，事实可靠性与长文/英文能力仍有明显短板。

这是10题原始续写的定性证据，既不是指令/工具评测，也不是受控底座—SFT对照；不能由此或后续六题SFT小测宣称SFT带来能力改善。具体raw、停止/复现边界见文末两份历史续写报告。

---

## SFT阶段（保留17:51:48快照）

## 二、任务身份、输入与训练合同

### 2.1 运行身份与谱系

| 项目 | 已核实内容 |
|---|---|
| 服务器 | SSH别名 `h100-03`，实测 `reexen-h100-03` |
| 正式run | `/data/runke.zhong/MindLM/runs/sft-7b-a1b-zero1-20261207` |
| 当前容器 | `mindlm-sft-7b-a1b-zero1-20261207-attempt2`，ID前缀 `7b2e83f5bee2` |
| 启动时间 | 2026-12-07 09:48:41，北京时间；至快照约32小时03分 |
| 模型 | `mindlm_7b_a1b`，7,010,357,536参数；24层、dim2048、128 routed experts、Top8、vocab151669 |
| 初始化 | r03最终 `mindlm_pretrain_mindlm_7b_a1b_epoch0.pt`，pretrain/epoch0完成/step6772；仅加载模型权重，新建SFT优化器 |
| 基础镜像 | `sha256:a199eb7de4e36e74105a2db39928f93a2b166f9892c101582ad88e4ba54ac78c`；torch2.13.0+cu130 |
| W&B | offline，run ID `b8n05z7e`，不代表已同步云端 |

底座历史全量SHA256为 `728cdf68252c1fbbd2d39b826a170de56e167ba321418f016a7542adffaff245`。本次没有重读84GB权重做全量哈希或加载元数据；模型身份结合启动冻结记录、实际SFT_CONTRACT及历史加载证据确认。

首个启动尝试曾因容器DNS问题在零worker、零更新阶段退出，证据已保留。attempt2是本任务唯一进入正式训练的运行，当前RestartCount=0；不应重跑启动器，也不应把首个已退出容器当作待恢复训练。

### 2.2 数据与分词器

- 数据原件：`/home/runke.zhong/data/sft_t2t.jsonl`，14,096,018,369字节；启动时全量SHA256为 `b5dab3d590b3b4ae3bfeec891ba0c76b0de5acbec4f4b078dcd3912eb1735c79`，与现场训练合同一致。本次未重复全语料哈希或全量分词。
- 使用与r03逐文件相同的冻结Qwen3 tokenizer；`tokenizer_config.json` SHA256为 `d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101`。实际合同中EOS为 `<|im_end|>`，PAD为 `<|endoftext|>`；完整四文件摘要保存在本次snapshot的SFT_CONTRACT中。
- 在线JSONL分词、最长4096；监督assistant最终正文、工具调用及结束符，排除独立思考内容；未声明工具的调用整行过滤，超长对话整行丢弃。
- **Renderer4是必要的mask兼容处理，而不是改写语料或tokenizer。** 原冻结Qwen模板缺少generation标注，直接索取assistant mask会得到零mask。已验收方案对固定SHA白名单模板仅在内存增加generation注解；冻结文件、渲染文本与token IDs不变，header/think不纳入监督，正文/tool calls/im_end纳入监督。真实Qwen针对性用例及2048行审计已验证文本/IDs不变。
- 历史分层抽样为64等byte段×32完整行：2048行中2028 train、8 heldout、8工具声明问题、4超长。估算每epoch约5,016,185条训练记录，描述性区间约445万—558万；不是精确有效记录数。由此形成两轮156756步调度预算，不能当作准确训练总步数。

### 2.3 当前固定配置

8张H100；batch1/rank、梯度累积8、全局64记录/update；BF16 autocast、FP32参数、ZeRO Stage1；gradient checkpointing=all；2epochs；peak LR=1e-5、warmup100；weight decay0.1、grad clip1；loss chunk256；seed1337；shuffle window1024；num_workers0。heldout5000ppm（0.5%），validation_max_records128、eval batch1，每500步执行训练器既定验证并保存，log_interval1、limit_steps0；`NCCL_NVLS_ENABLE=0`。

## 三、现场进度与损失

| 指标 | 本次快照 |
|---|---:|
| 当前epoch | 1/2（日志按1起算；首轮尚未完成） |
| 最新update | 2872 |
| 调度预算参考进度 | 1.8321%（2872/156756，不是精确数据完成率） |
| 最新训练loss | 1.639487 |
| 最新pre-clip grad_norm | 1.050016 |
| 最新LR | 9.99305376e-6 |
| 最近100步窗口 | update2773—2872 |
| 最近100步loss均值 | 1.465825 |
| 最近100步loss范围 | 1.153412—1.732599 |
| 数值有限性 | 已记录全部2872步loss、grad_norm均有限 |

训练loss均值是100个update的算术均值，不是额外运行的全数据验证。单步loss随样本组成波动，不宜单点判断训练是否改善。

### 全部已产生的周期验证序列

| Update | SFT val_loss | 验证监督token数 |
|---:|---:|---:|
| 500 | 1.261329249 | 41583 |
| 1000 | 1.137807405 | 41583 |
| 1500 | 1.090528477 | 41583 |
| 2000 | 1.075990315 | 41583 |
| 2500 | 1.112286933 | 41583 |

验证在早期整体下降，最近一次回升约0.03630。当前是有界固定验证窗口，不等同完整heldout验证，更不是通用能力评测；应结合后续多个检查点、训练窗口与输出质量再判断。r03最终预训练val_loss为2.383439771，来自预训练目标及不同验证数据/监督范围，**不能与这里的SFT loss直接比较来量化能力提升**。

## 四、速度、资源与时间预算

最近100步的计时按每步 `supervised_tokens / supervised_tokens_per_second` 还原；聚合吞吐以token总数除以还原时间总和计算，而非简单平均每步速率。

| 指标 | 观测结果 |
|---|---:|
| 平均训练更新时间 | 33.480秒/update |
| 单步计时范围 | 32.716—40.912秒 |
| 八卡监督token吞吐 | 616.58 token/s |
| 八卡padded输入token吞吐 | 703.88 token/s |
| 预算剩余更新 | 153884 |
| 按本窗口速度外推剩余纯更新时间 | 59.63天（约两个月） |

日志计时在周期验证/保存之前计算，并在之后重置，因此上述速度不覆盖周期性验证与checkpoint写盘耗时；所选100步也没有500步边界。不能以 `64×4096` 充当每步实际token量，也不能把此速度与独立CPU推理耗时作性能对比。外推依赖样本长度、环境和速度保持近似稳定；真实EOF总步数不确定，完整墙钟预计还需额外开销。本报告不因训练慢而擅改batch、上下文、精度、ZeRO策略或其他配置，也不将慢速未经验证地归因于某一内核、通信或数据环节。

现场资源：8×H100，每卡95830MiB；已用显存87071—89489MiB（约85.0—87.4GiB），瞬时GPU利用率0—48%。compute PID与本训练8个worker（4177850—4177857）逐一对应。单次利用率不能代表长期平均，也不能据其中一张卡瞬时0%判定停训。`/data` 可用3,078,610,444,288字节（约2.80TiB），使用率58%；不是永久空间保障。容器Running=true、OOMKilled=false、RestartCount=0；Running状态下inspect里的ExitCode=0不作“训练成功结束”依据。

W&B原生离线文件 `run-b8n05z7e.wandb` 为68,780,032字节，mtime为17:51:21；路径为 `work/logs/wandb/offline-run-20261207_015205-b8n05z7e/`。本次核对离线声明、文件存在/大小/时间，没有重新解析全部W&B history，也未做云同步。

## 五、checkpoint与工程验证状态

- 正式日志已出现update500、1000、1500、2000、2500的 `Saved checkpoint`。因此真实ZeRO训练的周期保存链路已跑通，不再仅是“等待首次保存”。历史CPU验证包括实际双rank ZeRO优化器恢复/缓存/保存与exact-resume；本地40项SFT、固定镜像40项SFT及22项pretrain测试已通过。本任务未重跑这些测试。
- 当前latest路径：`work/checkpoints/mindlm_sft_streaming_latest.pt`，84,137,055,111字节（84.14GB/约78.36GiB）；本次stat：dev64512、inode11603784、root:1003、0600，mtime为2026-12-08 14:24:58北京时间，与2500步保存及历史CPU小测固定snapshot一致。
- 保存实现以临时文件后原子替换latest，latest是滚动路径，不应据文件名臆造永久step快照。报告期间未复制或全量加载checkpoint，**本次仅亲查保存日志和stat，未亲查当前权重内部metadata或重新验证全量可恢复性**。
- 历史CPU六题评测实际加载过同inode的2500步固定硬链接，metadata确认step2500/epoch0/sft、strict模型加载成功。该证据支持模型加载路径已走通，不等同正式大模型全Adam/八rank恢复演练。
- `work/logs/train.exit`当前不存在，且worker仍存在、最新指标新鲜；没有首轮完成权重或两轮完成结论。日志前后stat一致（701952字节、mtime17:51:39），本次读取窗口内未发生追加。

## 六、现有输出质量证据与边界

历史2500步checkpoint于12月8日16:33—16:35完成CPU六题小测，greedy、真实Qwen chat template、enable_thinking=False、每题最多32个新token；六题共192token、192次forward全部logits有限。该审计PASS仅说明执行与数值检查通过，不是质量验收PASS。

| 题型 | 已观察结果 |
|---|---|
| 中文一句话介绍 | 可读，但自称“由阿里云开发”，未守一句话要求后截断 |
| 12+8，只答数字 | 开头算得20，但附带解释，严格gold `20`不匹配 |
| 标准气压水沸点 | 回答100摄氏度正确，随后继续展开并截断 |
| 英文一句话解释ML | 首句合理，随后重复同一句 |
| Python add，只给代码 | 出现 `return a + b`，但有多余中文说明；未执行代码 |
| 显式schema的天气工具题 | 输出无关Python代码，未形成符合schema的工具调用；未执行工具 |

**六题全部因32token预算用尽而停止，没有生成EOS。** 这是短预算下的观测，不能外推“长生成永不停止”，也不能声称停止行为已合格；工具题失败同样不能外推总体工具能力。没有正式benchmark、总体准确率、受控底座对比或GPU正式路径质量验收。CPU FP32/reference与训练BF16/GPU fused路径不等价，不能比较其绝对速度或默认视为数值一致。

r03预训练历史十前缀双停止符复验有3/10命中停止，9/10与先前输出截至stop前缀精确一致，英文故事一题存在跨run差异且根因未定。这只是预训练续写/停止策略的小样本证据，不能代替当前SFT聊天能力结论。

## 七、风险、已知待办与下一检查点

1. **时间成本：** 当前纯更新时间已是月级；按近期速度完成预算尚需约59.63天，完整墙钟更长。下一阶段应先确认此成本是否符合项目目标；任何加速方案另行提出并获授权，不在本报告中实施。
2. **验证趋势：** 2500步val较2000步回升，先观察3000、3500等后续固定窗口，不直接归因为过拟合，也不凭此自动停止或改学习率。
3. **输出质量：** 指令格式、重复、身份与工具能力仍有明显短板。当前尚早且样本/预算极小，既不能宣布失败定型，也不能用下降的loss掩盖输出问题。
4. **停止符工具链：** 现有 `eval/eval_common.py` 直接传 `tokenizer.eos_token_id`，尚未统一为与训练文档边界/assistant end匹配的动态双停止符解析策略。历史独立探针曾验证动态解析 `<|endoftext|>`、`<|im_end|>` 两个单token，但不等于通用eval入口已修复。需后续独立修改、回归及真实验证；本次不修改脚本，也不把未经验证的tokenizer属性list包装当作可用方案。
5. **恢复与存储：** latest滚动原子替换，应在任何后续评测/恢复前重新固定并核身份；本次没有做正式大checkpoint全状态恢复演练。持续关注保存耗时、磁盘与离线W&B增长，不能盲目重启或删除权重。
6. **下一计划内检查点：** update3000的训练器既定验证与保存。相对本快照还余128步，按近期速度约71.4分钟纯训练，另加验证/保存等开销。届时只读核对容器/退出、最新loss窗口、val、保存日志与stat、GPU/磁盘即可；本报告未新建自动巡检或启动额外eval。

## 八、证据索引与核验范围

预训练补充证据：[mindlm-7b-a1b-pretrain-report-20261208-175828](../../runs/records/mindlm-7b-a1b-pretrain-report-20261208-175828/)。[snapshot.json](../../runs/records/mindlm-7b-a1b-pretrain-report-20261208-175828/snapshot.json)保存完整train.log、冻结entrypoint/argv/plan/amendment、数据与权重stat和冻结源码；[metrics.json](../../runs/records/mindlm-7b-a1b-pretrain-report-20261208-175828/metrics.json)为全部6772条JSON；[analysis.json](../../runs/records/mindlm-7b-a1b-pretrain-report-20261208-175828/analysis.json)、[analyze.py](../../runs/records/mindlm-7b-a1b-pretrain-report-20261208-175828/analyze.py)可复算全部val、窗口、token总量与吞吐；[train-final.log](../../runs/records/mindlm-7b-a1b-pretrain-report-20261208-175828/train-final.log)、[container-final.json](../../runs/records/mindlm-7b-a1b-pretrain-report-20261208-175828/container-final.json)分别为EOF保存/退出与容器完成证据；[核验结果](../../runs/records/mindlm-7b-a1b-pretrain-report-20261208-175828/verification.json)与[实际文档diff](../../runs/records/mindlm-7b-a1b-pretrain-report-20261208-175828/report.diff)记录链接、数值及原SFT章节保留检查。采集时间见snapshot，不改变SFT快照时间。

SFT快照证据目录：[sft-7b-a1b-progress-20261208-175148](../../runs/records/sft-7b-a1b-progress-20261208-175148/)。

- [snapshot.json](../../runs/records/sft-7b-a1b-progress-20261208-175148/snapshot.json)：远端时间、完整选取指标、日志stat、容器/进程/GPU/磁盘/checkpoint/W&B现场快照。
- [analysis.json](../../runs/records/sft-7b-a1b-progress-20261208-175148/analysis.json)、[analyze.py](../../runs/records/sft-7b-a1b-progress-20261208-175148/analyze.py)：全部val及最近100步统计、速度/ETA公式，可本地复算；[train-selected.log](../../runs/records/sft-7b-a1b-progress-20261208-175148/train-selected.log)和[train-tail.log](../../runs/records/sft-7b-a1b-progress-20261208-175148/train-tail.log)保留原始片段。
- [r03-final.json](../../runs/records/sft-7b-a1b-progress-20261208-175148/r03-final.json)：本次只读补核r03真实exit0、最终update/val及epochs_complete。
- [启动及CPU验收记录](../../runs/records/sft-7b-a1b-launch-20261207/summary.md)：固定输入身份、Renderer4、测试与attempt历史。
- [2500步CPU六题报告](../../runs/records/sft-7b-a1b-eval-20261208/REPORT.md)、[原始结果](../../runs/records/sft-7b-a1b-eval-20261208/results.json)、[独立审计](../../runs/records/sft-7b-a1b-eval-20261208/verification.json)：本报告质量描述的历史依据，没有重跑。
- [r03最终续写](../../runs/records/pretrain-7b-a1b-final-continuation-20261207/REPORT.md)、[双停止符复验](../../runs/records/pretrain-7b-a1b-final-continuation-qwen-stop-20261207/REPORT.md)：预训练历史小样本能力与复现边界。

本次验收限于文档路径、相对链接、表格数值与证据一致性、时间/stat和Markdown空白检查；未执行新训练、推理、正式benchmark或全项目测试。原工作区已有大量未提交改动，均保留，不计入本报告变更。
