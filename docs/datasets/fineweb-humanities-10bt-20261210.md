# FineWeb-Edu 通识教育/人文候选 10BT：执行与恢复

## 当前结果（2026-12-10）

**已完成实现与小型测试，已启动全文候选扫描；尚未生成10BT训练子集。**

- 源100BT构建已于12月9日19:02完成，不再是增长中的partial。meta：97,270,686源行，96,788,658 train文档/99,153,872,577 token，482,028 heldout文档/501,286,502 token。
- 2026-12-10 10:17:05 CST唯一启动扫描容器 `fineweb-humanities-scan-20261210`。初检Python宿主PID `700431`，nice19；容器限1 CPU、3GiB RAM，I/O idle优先级，不使用GPU/网络。
- 独立目录 `/data/runke.zhong/fineweb-humanities-10bt-20261210`；`scan.log`、`status.json`、`candidates.sqlite`、`job.lock`；结束才写 `scan.exit`。
- **受控自动接续已启动**：10:20:25 CST watcher shell PID `701363`（监督父进程701362，`docker wait` 701366），日志 `watcher.log`，持久PID `watcher.pid`（记录监督父PID），最终 `watcher.exit`。它等待同一scan容器exit0、scan.exit0、status与SQLite progress一致且complete、候选池≥10B，才唯一启动export容器；不足/错误停止，无回退别类。export独立限1CPU/8GiB，nice19/ionice3，无GPU/网络，脚本规则与路径不变；先复核396GB源bin SHA，再复制约40GB，再自动独立逐段验收。`export.exit`、`verify.exit`、`verification.json`为后续证据，当前尚不存在，不能当作已通过。
- 首50,000篇耗时182.71s，246,849,374字节，约1.35MB/s；候选11,553篇/13,814,975 token，16篇逐token检查通过。**首批短窗粗估剩余95.8小时（约4天）**，不保证全量吞吐；后续源bin SHA/随机复制/独立验证还需额外时间，不计入该ETA。不需要每分钟轮询，后台watcher负责接续。
- 既有7B SFT作业、源corpus/bin/idx/tokenizer未修改。数据挂载只读；/data启动前余2.7TiB，/home仅27GiB，所有远端产物写/data。

## 规则与抽样合同

规则取自[原报告结果](../../runs/records/fineweb-content-audit-20261209/results.json)的完整 `classification_cues`，至少两个不同cue，互斥优先级数学→编程→非数学STEM→通识人文→其他→uncertain。代码逐类提前退出与原评分规则在主类上等价。只保留 `general-education-humanities` 的 **train** 文档；这是词法候选，不是真实语义标签。原26.76%仅抽样估计，57.11%非互斥标签不用于筛选。

每篇用原split代码同义算法重建train/heldout ordinal：NFC/CRLF/CR→LF/strip，再空白折叠前30字符SHA，seed1337、heldout_ppm5000。**编码仍是原text**，并非normalized text。索引MMIDIDX v1，34字节头、N个int32长度、N个int64 byte pointer、N+1个int64 document index，bin为little-endian int32；1.9GB idx并非异常。

扫描逐篇验证连续pointer/document index/最后边界ID（meta为151643），使用idx长度累积真实候选token，不全量重新tokenize。每split首8篇、固定hash约每100000篇一次逐token重编码核对bin。全量源JSONL SHA/行数/大小、各split篇数/token数与meta必须一致后才标scan complete。断点恢复重新读取并hash已提交prefix，不把suffix hash冒称全量hash。资产size/mtime/inode、规则/script/tokenizer hash与配置变动拒绝续跑；tokenizer整目录fingerprint与原meta必须一致。原索引没有文档文本hash；SQLite额外保留候选text SHA。

完整候选池必须足够10,000,000,000 token；不足则拒绝，不补别类。固定seed `20261210`，每候选用SHA256(`fineweb-humanities-v1/`+十进制seed+`/`+uint64be源row)排序，digest并列以row打破。把SHA256视为伪随机函数时得到近似均匀文档排列，无放回；不是严格等token入样概率，不从源前缀截取，也不做语义去重。原语料中不同源row的重复文本可能保留。

按随机序依次完整复制原bin文档，最后一篇只复制剩余token前缀达到精确10BT，不伪造EOS。`selection.jsonl`记录源row/train ordinal/JSONL offset/bin pointer/原长/选长/随机key/text SHA；meta明确末文截断、末token和边界未保留。heldout只记录源只读引用，不复制进训练。

## 验证证据

仓库使用unittest（`tests/README.md`）。执行：

```sh
/Users/mac/.venvs/mindlm/bin/python -m unittest discover -s tests -p test_fineweb_humanities.py -v
```

4项实际通过，日志[unit-tests.log](../../runs/records/fineweb-humanities-10bt-20261210/unit-tests.log)。覆盖原主类等价、真实tokenizer/索引103-token精确导出及末文截断、train-only/随机排序/无重复row、恢复与从头输出逐字节一致、变化源与错位token拒绝、不足池拒绝、不覆盖已发布产物。未完成真实全量扫描、候选池总量、10BT导出与全量输出复验。

## 查询与恢复

先查，不重复启动：

```sh
ssh h100-03 'docker inspect fineweb-humanities-scan-20261210; tail -3 /data/runke.zhong/fineweb-humanities-10bt-20261210/scan.log; cat /data/runke.zhong/fineweb-humanities-10bt-20261210/status.json'
```

启动命令冻结于记录目录 `launch-scan.sh`；脚本遇到同名容器（包括已退出）拒绝启动。断线不影响容器，不能因本地SSH退出重发业务。恢复时先核验 `scan.exit`、Docker State、日志/锁/SQLite，确认已停止后才用同一镜像、同一挂载路径、同一冻结脚本和参数执行；不要覆盖代码或规则。SQLite事务提交与progress检查点同步，未提交尾部会回滚；重启会重读已处理源prefix用于全量hash。不得删除候选数据库或原容器以盲重跑。

完成扫描后由记录目录 `watch-export.sh` 受控接续；**不要人工另开重复export**。需要人工恢复时先审查watcher和export容器状态、exit及锁，确认没有活跃任务后，才按该脚本的完整 `docker run` 命令恢复。导出保持相同路径、seed、token预算、脚本、规则与tokenizer；独占锁阻止并发扫描/导出；有 `published` 或 `publication.partial` 时拒绝覆盖，失败partial要先调查，不盲删。导出先复核396GB源train bin SHA，再按随机序复制约40GB到 `publication.partial/train10bt.bin` 和MMIDIDX `train10bt.idx`，写meta后整个目录原子rename为 `published`。仅 `published/meta.json` 存在才算发布；用户验收还需 `verification.json` passed及verify.exit0。导出8GiB RAM/单CPU/低I/O优先级，SQLite临时文件放/job（数据盘）；若内存或空间不足停止，不自动放宽。当前scan尚未完成，导出和真实输出验证都未开始。

交付前仍须对真实输出独立复验：随机顺序/唯一row、逐row主类与split、selection与bin逐段对应、idx长度/pointer合计精确10B、输出SHA/边界/末文截断记录、heldout未混入，再更新报告。当前仅启动，不声称上述真实验收通过。
