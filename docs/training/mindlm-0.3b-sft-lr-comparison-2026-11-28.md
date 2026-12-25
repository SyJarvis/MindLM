# MindLM 0.3B：SFT 学习率对照记录

记录日期：2026-11-28；本文时间均为北京时间（UTC+8）。比较 `lr=1e-5` 与 `lr=5e-5` 两组已完成的首轮 SFT checkpoint：均为 `epoch=0`（零基首轮）、`step=38731`、`epoch_complete=true`。两组使用相同评测源码、题目和生成设置。

在本次两道工具样例、两种解码模式中，5e-5 组的调用格式和工具选择优于 1e-5 组，天气调用与模拟结果回填均完成。但其默认最终回复编造了“多云”，普通问答也仍有错误；这不是总体能力得分。

2026-11-28 **08:38 的评测前快照**显示，1e-5 组后续第二轮仍在运行；这是历史快照，不代表阅读时的实时状态。本记录没有启动新训练。

## 1e-5 组训练身份与日志

完整训练日志已保存为 [train.log](../../runs/records/mindlm-sft-lr1e5-20261128/train.log)，共 9,196,418 字节；与远端核对的 SHA256 为 `7622e90988d6b1fbb1e55ea1a525a5eb34d3d23abfd1b1499fe9cb7b7a076749`。[退出码](../../runs/records/mindlm-sft-lr1e5-20261128/train.exit)为 0，日志包含连续 38,731 条更新指标及完整结束记录。

| 项目 | 实际记录 |
| --- | --- |
| 服务器与模型 | `h100-03` / `reexen-h100-03`；320,779,200 参数，约 321M |
| 结构 | 32 层纯 Attention；隐藏维度 960，注意力头 15/5，FFN 2560，RMSNorm ε=1e-5；词表 6400，最大长度 2048 |
| 首轮运行时间 | 2026-11-28 02:57:31–07:41:00；容器运行约 4 小时 43 分 29 秒 |
| 数据与加载 | `/home/runke.zhong/data/sft_t2t.jsonl`；在线分词，普通对话和工具数据；只监督 assistant 答案、工具调用及结束符，不加入 `reasoning_content` |
| 并行与批量 | 8 张 H100，每卡 batch 16，梯度累积 1；完整更新通常为 128 条记录，token 数随样本变化 |
| 优化配置 | BF16，峰值学习率 `1e-5`，warmup 100 updates，余弦衰减，梯度裁剪 1.0，weight decay 0.1，gradient checkpointing=`all` |
| 本次训练长度 | 实际命令为 `--epochs 1`；保留 `schedule_updates=77608` 的调度预算，首轮在自然 EOF 的第 38,731 次更新结束 |
| 验证与保存 | 每 500 updates 验证、保存；配置 `validation_max_records=128`；末次 `val_loss=1.1382428500`，监督 token 数 57,745 |

实际训练保留 **4,956,429 条记录**，其中工具记录 339,936 条；这是完整首轮的数据统计，不是抽样估计。末步学习率为 `5.522617037212441e-6`。末步训练 loss `0.021218257880060928` 仅对应 **159 个监督 tokens 的尾部小批次**，不能当作整轮平均 loss；W&B 摘要中的学习率也经过显示舍入。详细统计见 [training-summary.json](../../runs/records/mindlm-sft-lr1e5-20261128/training-summary.json)，实际参数见 [training-argv.json](../../runs/records/mindlm-sft-lr1e5-20261128/training-argv.json)。

远端定位信息（依据 [remote-training-source.json](../../runs/records/mindlm-sft-lr1e5-20261128/remote-training-source.json)）：

- 首轮 run：`/home/runke.zhong/MindLM-sft-lr1e5-20261127/runs/sft-0.3b-lr1e5-online-20261127`
- 训练日志：上述 run 下的 `logs/train.log`；退出码：`logs/train.exit`。
- W&B 离线记录：上述 run 下的 `logs/wandb/offline-run-20261127_185815-6oag17aw`。此处记录离线路径，未据此宣称已同步到云端。
- 权重所在 Docker volume：`mindlm-sft-checkpoints-runke-20261127`；卷内相对路径：`sft-0.3b-lr1e5-online-20261127/mindlm_sft_streaming_epoch0.pt`。

本次评测 checkpoint 大小 **3,849,827,263 字节**，SHA256 为 `677b4a40007cbff0c418b9177b0d1d2f81df2d5ba9abad07016879ed1c6c8903`。保存配置、tokenizer 匹配校验与训练身份见 [checkpoint-metadata.json](../../runs/records/mindlm-sft-lr1e5-20261128/checkpoint-metadata.json)。

## 5e-5 组训练身份

5e-5 组也选用已完成的首轮 `epoch0`、`step=38731` 权重，大小同为 3,849,827,263 字节，SHA256 为 `d9ec9103361b8c5af831d7b15f6af86886d24ffab94d6c1bbbe73df15eace226`。两份保存的模型配置相同；训练 contract 的差异为峰值学习率 `1e-5 / 5e-5` 与计划 `epochs=1 / 2`，其他保存字段一致，两组调度预算均为 77,608 updates。

2026-11-28 **08:46:54 的快照**显示，5e-5 原训练容器已退出，`ExitCode=137`、`OOMKilled=false`，且 `logs/train.exit` 文件不存在。原 run 在首轮 checkpoint 保存后又记录了 183 次更新，到 `step=38914` 后停止；本次使用的是完整首轮权重，不能把原 run 描述为两轮自然完成或退出 0。依据见 [checkpoint-metadata.json](../../runs/records/mindlm-sft-lr5e5-20261128/checkpoint-metadata.json)、[provenance.json](../../runs/records/mindlm-sft-lr5e5-20261128/provenance.json) 与 [训练摘要](../../runs/records/mindlm-sft-lr5e5-20261128/training-summary.json)。

5e-5 首轮末次 `val_loss=1.1155845706`，监督 token 数同为 57,745；首轮保留记录数同为 4,956,429。其首轮末训练 loss 也只对应 159 个监督 tokens，不能用作整轮均值，更不能拿后续 `step=38914` 的指标替代首轮 checkpoint 的结果。实际参数见 [training-argv.json](../../runs/records/mindlm-sft-lr5e5-20261128/training-argv.json)。

- 远端 run：`/home/runke.zhong/MindLM-sft-prepared-20261127/runs/sft-0.3b-online-20261127`；训练日志位于其 `logs/train.log`。
- 权重位于同一 Docker volume，卷内路径为 `sft-0.3b-online-20261127/mindlm_sft_streaming_epoch0.pt`。
- W&B 离线目录位于该 run 下的 `logs/wandb/offline-run-20261127_141322-6764u99k`。
- [完整训练日志](../../runs/records/mindlm-sft-lr5e5-20261128/train.log)为 9,252,914 字节，SHA256 为 `7111db43367e88fb76c947eec6a0753bfcac87737aaa3267b6e584d301b2be38`。

## 评测设置与结果

两组都在同一固定镜像中使用 **CPU、4 线程**执行，CUDA 未初始化，checkpoint 只读。`eval/eval_sft.py` 原样运行默认 7 问，`eval/eval_tool.py` 原样运行默认 2 问；采样参数均为 `temperature=0.7`、`top_k=8`、`seed=1337`、`max_new_tokens=256`。每组另对工具两题补跑一次 `--greedy`，其余参数不变。两组各三次评测命令均退出 0；退出成功表示脚本完成，不代表回答正确。

| 样例 / 设置 | 1e-5 | 5e-5 |
| --- | --- | --- |
| 问候、机器学习、翻译 / 默认采样 | 能问候、给出基本定义并译为 `Hello, world` | 同样能回答这三题，翻译外带引号 |
| 大语言模型 / 默认采样 | 给出训练数据、理解及生成能力的概述 | 出现“大语言模型是一种基于大语言模型……”的循环定义 |
| 中国美食 / 默认采样 | 表述重复、不准确；256 tokens 截断，末尾为 `以小�` | 重复列出麻婆豆腐等问题；同样在 256 tokens 截断 |
| 太阳系八大行星 / 默认采样 | 遗漏水星，并列入冥王星 | 只列出五项，包含冥王星 |
| 海水为何咸 / 默认采样 | 归因于硫酸盐，事实解释有误 | “在海水中溶解和溶解”等循环表述，没有有效解释 |
| 北京温度、你好 / 默认采样 | 天气 JSON 解析失败；你好正常直答 | 正确调用并回填 26.5℃；最终回复额外编造“多云”；你好未调用工具 |
| 北京温度、你好 / greedy | 两题均产生非法参数；你好误调用天气工具 | 正确调用并回填；最终回复措辞不准；你好未调用工具 |

1e-5 天气调用输出中的原始坏 JSON 为：

```text
<tool_call>{"name": "get_current_temperature", "arguments": {"location"}}</tool_call>
```

`location` 后缺少冒号和值。1e-5 默认工具评测的 `parse_errors=1`，greedy 为 2；两次 `tool_rounds` 都为 0，**该组 mock 工具均未执行**，也未验证工具结果回传后的最终回答。

5e-5 在两种解码模式中都生成了可解析的调用：

```json
{"name": "get_current_temperature", "arguments": {"location": "北京"}}
```

两次工具评测均为 `parse_errors=0`、`tool_rounds=1`，mock 实际返回 `{"location":"北京","temperature":26.5,"unit":"celsius"}`，随后进入下一轮生成。默认最终原文为“北京现在是北京的当前温度，多云，气温为26.5°C。”；其中“多云”不在工具结果中。greedy 原文为“北京现在是北京时间26.5度。”，温度值保留但措辞不准。**26.5℃是固定模拟数据，不是真实天气查询**；这里只跑通了这个工具例子的调用与回填，不能据此宣称广泛工具能力或最终回答可靠性已通过。

普通单轮两组分别生成 389 / 392 tokens，均为 7 问中 6 问遇到 EOS；美食题的截断来自生成上限，两组记录均为 `context_limited=false`。

## 复查与复现

- 1e-5 原始输出：[普通单轮](../../runs/records/mindlm-sft-lr1e5-20261128/single.json)、[默认工具](../../runs/records/mindlm-sft-lr1e5-20261128/tool.json)、[greedy 工具](../../runs/records/mindlm-sft-lr1e5-20261128/tool-greedy.json)。
- 5e-5 原始输出：[普通单轮](../../runs/records/mindlm-sft-lr5e5-20261128/single.json)、[默认工具](../../runs/records/mindlm-sft-lr5e5-20261128/tool.json)、[greedy 工具](../../runs/records/mindlm-sft-lr5e5-20261128/tool-greedy.json)。
- 1e-5 实际命令：[普通单轮](../../runs/records/mindlm-sft-lr1e5-20261128/single.command.json)、[默认工具](../../runs/records/mindlm-sft-lr1e5-20261128/tool.command.json)、[greedy 工具](../../runs/records/mindlm-sft-lr1e5-20261128/tool-greedy.command.json)；[容器参数与挂载](../../runs/records/mindlm-sft-lr1e5-20261128/docker-argv.json)。
- 5e-5 实际命令：[普通单轮](../../runs/records/mindlm-sft-lr5e5-20261128/single.command.json)、[默认工具](../../runs/records/mindlm-sft-lr5e5-20261128/tool.command.json)、[greedy 工具](../../runs/records/mindlm-sft-lr5e5-20261128/tool-greedy.command.json)；[容器参数与挂载](../../runs/records/mindlm-sft-lr5e5-20261128/docker-argv.json)。命令里的 `/source`、`/checkpoints`、`/evidence` 是容器内路径，应连同挂载复用。
- 当时状态与执行结果：[1e-5 的 08:38 快照](../../runs/records/mindlm-sft-lr1e5-20261128/preflight.json)、[1e-5 默认评测完成记录](../../runs/records/mindlm-sft-lr1e5-20261128/completion.json)、[1e-5 greedy 退出码](../../runs/records/mindlm-sft-lr1e5-20261128/tool-greedy.exit)、[5e-5 评测完成记录](../../runs/records/mindlm-sft-lr5e5-20261128/completion.json)。
- 代码身份：[共同评测文件清单](../../runs/records/mindlm-sft-lr1e5-20261128/requested-eval-manifest.json)、[1e-5 训练源码清单](../../runs/records/mindlm-sft-lr1e5-20261128/training-source-manifest.json)。其余证据保存在 [1e-5 records](../../runs/records/mindlm-sft-lr1e5-20261128/) 与 [5e-5 records](../../runs/records/mindlm-sft-lr5e5-20261128/)。

`runs/records/` 受 `.gitignore` 忽略，是本地持久证据副本；原远端日志和权重仍按上述路径保留。本次保存未执行 Git 提交。
