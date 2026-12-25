# 从 h100-03 上传 wandb 离线记录

> **2026-12-18 注**：本文是 12-14 针对 h100-03 的**历史口径**（训练结束后事后上传 / 反向隧道中转）。现行统一手册（含「训练 step 0 起同步」约定、5070 root 容器 live follower、h100-04 日志适配器、各机差异与排障）见 [`~/research/wandb-sync/README.md`](/Users/mac/research/wandb-sync/README.md)。本文保留原文供参考。

h100-03 不能直连 `api.wandb.ai`，所以上传由 Mac 中转：Mac 把自己的 Clash 端口反向隧道给 h100-03，h100-03 上的 `wandb sync` 走这个隧道。转发链路的细节（两种给代理的方式、怎么分段验证、故障判断）见 [`wandb-proxy-forwarding.md`](./wandb-proxy-forwarding.md)。

## 用法

```bash
export WANDB_API_KEY=...            # jarvisshangye, entity jarvisshangye-nvidia
export WANDB_ENTITY=jarvisshangye-nvidia
export WANDB_PROJECT=MindLM-SFT

cd ~/research/MindLM/scripts
./wandb_upload_remote.sh h100-03 \
  /data/runke.zhong/MindLM/runs/sft-7b-a1b-zero1-20261207/work/logs/wandb/offline-run-20261207_015205-b8n05z7e
```

先加 `--dry-run` 只跑到检查阶段，不实际上传。

## 脚本做了什么

1. 在 h100-03 上找一个没被占用的端口，开反向隧道到 Mac 的 `127.0.0.1:7897`，并确认隧道真的能通到 `api.wandb.ai`。
2. 把远端 run 目录**复制**到 `h100-03:/tmp/wandb-upload/offline-run-<id>`，只在副本上操作，不碰正在写的原目录。
3. 扫描 `.wandb` 的数据存储格式，若尾部是写了一半的记录就截断（备份留在目录外，避免被当成 run 附件上传）。截断只影响「最后一条校验通过的记录之后」的字节，前面所有记录都已通过 CRC 校验，不会丢已写入的训练数据。
4. 查服务端该 run 已有多少行历史；已有就拒绝，除非显式给 `--allow-append`。
5. 带着 `HTTPS_PROXY` 指向隧道执行 `wandb sync`，然后回查服务端行数确认真的传上去了。

## 两个必须知道的坑

- **不能重复 sync 同一个 run。** `wandb sync` 是按服务端已有行数往后续传的，不是补齐缺失部分。我实测把同一个探针 run 传两次，行数从 5 变成 10，等于整体重复。所以脚本默认拒绝第二次上传；确实要重传只能换一个新的 run id。
- **冻结副本必须保留 `offline-run-` 目录名。** `wandb beta sync` 会用目录名前缀判断 run 是否 offline，名字不对就当作 online run 直接跳过，而且**返回成功**、什么也没传。我在测试中先踩了这个坑，脚本现在会检查 `wandb` 输出里有没有 `Finished syncing`，没有就报错退出。

## 环境前提

- Mac 侧 Clash 需开 `allow-lan`，mixed-port 7897（当前配置已满足）。
- h100-03 上需要 `~/wandb-sync-venv`（wandb 0.30.0）。`/usr/bin/python3` 受 PEP668 管理，不能直接装包。重建命令：
  ```bash
  ssh h100-03 'python3 -m venv ~/wandb-sync-venv && ~/wandb-sync-venv/bin/pip install wandb==0.30.0'
  ```
- `/home` 只剩约 27G。脚本只复制单个 run（本次 350M），不落整棵 wandb 目录。

## 已验证的结果

2026-12-14 实测：sft-7b-a1b-zero1-20261207 的 run `b8n05z7e` 上传成功，服务端 `MindLM-SFT/b8n05z7e` 为 14856 行历史（本地数据在 update 14858 处被 SIGKILL 打断，尾部的记录没写完）。那次上传在末尾报了 `incomplete record`，正是这个报错催生了截断工具。

截断工具 `wandb_truncate.py` 的验证：

- 7 个单元测试通过（`python3 -m unittest discover -s MindLM/scripts -p 'test_wandb_truncate.py'`），覆盖完整记录、半个记录头、分片记录缺尾段、块内 padding、CRC 损坏后仍有后续记录等情况。
- 对真实文件 `run-b8n05z7e.wandb`：`complete_records=155338`、`last_complete_offset=366243119`、丢掉尾部 4817 字节；执行 `--apply` 后再次扫描为 `already_clean`，说明可重复执行。
- 用截断后的同一份 366MB 数据以新 run id 重新上传，`wandb` 完整走完 14855 步并输出 `Finished syncing`，没有再报 `incomplete record`（该验证 run 已删除）。

设计取舍：扫描器把“最后一条校验通过的记录之后的所有字节”都视为可截断，因为写入是顺序追加的，被 kill 的进程不可能留下「空洞 + 后面还有好记录」的结构。真正的中途损坏（坏记录后面还有能解析的记录）不会发生在这类文件里，所以工具不再保留「拒绝处理」的分支，改为在 `note` 里写清是「半个记录」还是「无法解析的尾部」，并始终保留 `.pre-truncate` 备份。

第二个真实上传（同一天）：预训练 run `tnut8v2o`（`pretrain-7b-a1b-qwen-zero1-20261203-r03`，185MB 数据、75173 条记录）。注意它的离线目录在 `work/logs/wandb/offline-run-20261203_075823-tnut8v2o`，不是 `wandb/` 下。尾部 `already_clean`，服务端原有 0 行，同步输出 `Finished syncing`，回查服务端 `historyLineCount=6772`，与本地 `history` 记录数 6772 完全一致，state=`finished`。上传耗时约 6 分钟，主要花在服务端逐段提交 history 上。

## 跟随仍在运行的训练（live 同步）

训练没结束时不能用上面的一次性同步：文件还在增长，冻结副本会截掉后半段，而且事后不能再 sync 同一个 run（会重复）。这种情况用 `wandb_follow_live.sh`：

```bash
scp MindLM/scripts/wandb_follow_live.sh h100-03:~/wandb-live-sync/follow-live.sh
ssh h100-03 'cd ~/wandb-live-sync && WANDB_API_KEY=... nohup setsid ./follow-live.sh <offline-run 目录> >/dev/null 2>&1 &'
```

它用 `wandb beta sync --live` 跟上文件增量，进程退出就退避重试（最长 120s），发现 `incomplete record` 直接 exit 2 交给截断流程，`touch ~/wandb-live-sync/STOP` 干净退出。日志在 `~/wandb-live-sync/follow.log` 与 `live-*.log`。

实测 `1e9xwn9d`（`pretrain-0.3b-qwentk-10bt-20261214`）跟随有效，服务端 `lastStep` 与本地 `train.log` 的 update 号同步推进，增量段连续无重复。

## 待办

- `wandb-sync-probe` 项目里所有测试 run 已删除（`runCount=0`），项目本身还在（GraphQL 没有 `deleteProject` mutation），需要的话在网页端手动删。真实上传在：
  - `jarvisshangye-nvidia/MindLM-SFT/runs/b8n05z7e`
  - `jarvisshangye-nvidia/MindLM-Pretrain/runs/tnut8v2o`
  - `jarvisshangye-nvidia/MindLM-Pretrain/runs/1e9xwn9d`（live 跟随中）
