# wandb 上传的代理转发

> **2026-12-18 注**：本文是 12-14 针对 h100-03 的**历史口径**。现行统一手册（含 LAN 直连代理优先、5070 root 容器方案、h100-04 日志适配器、各机差异与排障）见 [`~/research/wandb-sync/README.md`](/Users/mac/research/wandb-sync/README.md)。本文保留原文供参考。

h100-03 的出口被挡，训练容器更是完全没有网络。本文只讲**转发链路本身**：数据怎么从一台没有外网的主机走到 `api.wandb.ai`。上传脚本的用法、踩过的坑见 [`wandb-remote-upload.md`](./wandb-remote-upload.md)。

## 链路

```
┌──────────────────────────┐
│ 训练容器                  │  NetworkMode: none
│ （无网卡、无 DNS）         │  只把记录写进 /work/wandb/run-<id>.wandb
└───────────┬──────────────┘
            │ 写文件（不联网）
┌───────────▼──────────────┐
│ h100-03 宿主 192.168.40.19 │  出网被挡：直连 api.wandb.ai/healthz 得 403
└───────────┬──────────────┘  但能访问同网段内的 Mac
            │ HTTPS（走代理）
┌───────────▼──────────────┐
│ Mac 192.168.30.106:7897   │  Clash Verge，mixed-port，allow-lan: true
└───────────┬──────────────┘
            │
      api.wandb.ai
```

三个要点：

1. **联网的不是训练进程，而是宿主机上单独跑的 `wandb sync`。** 容器 `NetworkMode: none`，连 DNS 都解析不了，所以在容器里设 `WANDB_BASE_URL`、`HTTPS_PROXY` 都不会有任何效果。训练只负责把 records 追加进 `.wandb` 文件，这个文件躺在宿主可见的路径上。
2. **`wandb` 只认 `HTTPS_PROXY` 环境变量。** 它不做代理自动发现，也不读系统代理设置。
3. **Mac 是唯一出口。** Mac 一关，整条链路断；训练本身不受影响，只是继续往本地文件堆积，等链路恢复再补传。

## 两种把 Mac 代理交给 h100-03 的方式

区别只在"h100-03 用哪个地址找到 Mac 的代理"，出口都是同一个 Clash。

### A. SSH 反向隧道（一次性上传用）

由 Mac 主动发起，把 Mac 自己的 7897 映射到 h100-03 的一个高位端口：

```bash
ssh -N -R 18081:127.0.0.1:7897 \
    -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=20 \
    h100-03
```

之后在 h100-03 上：

```bash
export HTTPS_PROXY=http://127.0.0.1:18081
```

`wandb_upload_remote.sh` 在这条基础上做了四件事，每件都对应一个实际会踩到的问题：

- 在 18081-18120 里逐个试探选一个没人占的端口。不能固定用 18081：上一次异常退出的隧道若还活着，探测会连到旧隧道上并"成功"，把端口冲突掩盖掉。
- 加 `ExitOnForwardFailure=yes`，端口被占时立刻失败退出，而不是开着一个假的隧道继续跑。
- 建完先用 `curl -x http://127.0.0.1:<port> https://api.wandb.ai/healthz` 确认真的能通到 wandb，才继续上传。只看进程活着是不够的——隧道进程在、转发不通是常见状态。
- 隧道生命周期和脚本绑定，`trap cleanup EXIT` 保证退出时关掉，不留可用但无人管理的通道。

**为什么一次性上传选它**：不依赖 Mac 的 IP 稳定性，也不依赖 `allow-lan` 一直开着。隧道由 Mac 主动发起，会话结束即消失。

### B. 直连 Mac 的 Clash 端口（长时间跟随用）

h100-03 直接连 Mac 的局域网 IP：

```bash
export HTTPS_PROXY=http://192.168.30.106:7897
export HTTP_PROXY=http://192.168.30.106:7897
export WANDB_BASE_URL=https://api.wandb.ai
```

这是 `~/wandb-live-sync/follow-live.sh` 现在用的方式。前提是 Clash Verge 配置里有 `allow-lan: true` 和 `bind-address: '*'`，否则 7897 只监听回环，局域网连不上。

**为什么 live 跟随选它**：跟随要持续几小时到一整天，直连省掉隧道进程的维护和端口管理。代价是依赖 Mac 开机、Clash 在跑、LAN 允许、IP 不变，任一项变化就断——所以跟随脚本必须自带重试。

## 验证

三段分别验，断了能直接定位。

```bash
# 1. Mac 本地代理可用（应得 200）
curl -s -o /dev/null -w "%{http_code}\n" -x http://127.0.0.1:7897 https://api.wandb.ai/healthz

# 2. h100-03 直连 Mac 代理可用（B 方式；应得 200）
ssh h100-03 'curl -s -o /dev/null -w "%{http_code}\n" -x http://192.168.30.106:7897 https://api.wandb.ai/healthz'

# 3. 隧道可用（A 方式；隧道开着时）
ssh h100-03 'curl -s -o /dev/null -w "%{http_code}\n" -x http://127.0.0.1:18081 https://api.wandb.ai/healthz'
```

对比基线：h100-03 **不带代理**直连是 `403`，不是超时。403 说明请求到达了 wandb 但被挡在出口策略上，既不是 DNS 问题也不是端口不通。

想看上传是否真在推进，查服务端而不是看进程：

```bash
curl -s -X POST https://api.wandb.ai/graphql \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $WANDB_API_KEY" \
  -d '{"query":"query($e:String!,$p:String!){project(name:$p,entityName:$e){run(name:\"<run-id>\"){state historyLineCount historyKeys}}}","variables":{"e":"jarvisshangye-nvidia","p":"MindLM-Pretrain"}}'
```

`historyLineCount` 只用来看"有没有在涨"。实际推进到第几步要看 `historyKeys.lastStep`：`system/*` 系统指标行也计入总数，行数约是本地历史记录数的两倍，直接比对会误判成重复。

## 故障判断

| 现象 | 位置 | 原因 |
| --- | --- | --- |
| 三步都 200，上传仍不动 | — | 不是网络问题，去查 `.wandb` 尾部是否 `incomplete record` |
| 第 1 步 200，第 2 步不通 | Mac → host 网段 | Clash 没开、`allow-lan` 被改回 false、Mac IP 变了或休眠 |
| 第 3 步连上但返回 `000` | 隧道 | 端口冲突或隧道进程已死，重开 |
| 直连返回 403 | h100-03 出口 | 没带代理变量，检查 `HTTPS_PROXY` 是否在 `wandb` 启动前 export |
| 长时间 `lastStep` 不动 | 跟随进程 | 看 `~/wandb-live-sync/follow.log` 有无 `attempt N exited`，重试在退避中 |

## 安全边界

`allow-lan: true` 加 `bind-address: '*'` 意味着 **7897 对整个局域网开放且无认证**，同网段任何主机都能把它当出口用。

这是现有架构的既有状态，不是上传功能引入的。要收窄有两个方向：Clash 侧用 `lan-allowed-ips` 限定来源网段，或改用 A 方式（隧道只对那条 SSH 会话的 host 可见）。

## 实测记录

2026-12-14，h100-03（`reexen-h100-03`，192.168.40.19）与 Mac（192.168.30.106 / 192.168.45.200）之间：

- Mac 上跑的是 Clash Verge（`verge-mihomo`），生效配置为 `~/Library/Application Support/io.github.clash-verge-rev.clash-verge-rev/clash-verge.yaml`：`mixed-port: 7897`、`allow-lan: true`、`bind-address: '*'`。`~/.config/clash/config.yaml` 是另一份 `mixed-port: 7890` / `allow-lan: false` 的旧配置，**不生效**，别按它排查。
- h100-03 直连 `api.wandb.ai/healthz` = 403；带 `-x http://192.168.30.106:7897` = 200；GraphQL POST 同样 200。
- 走隧道（A 方式）时也是 200，且 `wandb sync` 能完整提交 history 与文件流。
- wandb 的文件上传走同域 `/files/{entity}/{project}/{run}/file_stream`，不需要 `files.wandb.ai`，所以只代理 `api.wandb.ai` 一个域就够。
