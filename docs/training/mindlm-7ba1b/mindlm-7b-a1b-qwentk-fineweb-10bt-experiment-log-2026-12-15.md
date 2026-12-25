# MindLM-7B-A1B (Qwen3 Tokenizer) FineWeb-Edu 10BT 预训练实验产出记录

> 创建时间：2026-12-19 16:08 CST（北京时间 UTC+8）\
> 当前状态：**已完成**（`2026-12-15 17:23:10 → 2026-12-19 07:37:22 CST`，总墙钟耗时 `86h 14m 12s`，`train.exit=0`，`global_update=2384`，8 卡已释放至 `0 MiB / 0%`）\
> 关联方案：[mindlm-7b-a1b-qwentk-fineweb-10bt-pretrain-plan-2026-12-15.md](./mindlm-7b-a1b-qwentk-fineweb-10bt-pretrain-plan-2026-12-15.md)\
> 关联 0.3B 同口径对照：[mindlm-0.3b-qwentk-fineweb-10bt-experiment-log-2026-12-14.md](./mindlm-0.3b-qwentk-fineweb-10bt-experiment-log-2026-12-14.md)\
> 关联数据：[fineweb-edu-100bt-indexed.md](../datasets/fineweb-edu-100bt-indexed.md)

---

## 1. 实验标识与合同指纹

| 字段 | 值 |
|---|---|
| 实验名称 | `pretrain-7b-a1b-qwentk-10bt-20261215` |
| 运行主机 | `h100-03`（`reexen-h100-03`，8× NVIDIA H100 96GB） |
| 容器名称 | `mindlm-pretrain-7b-a1b-qwentk-10bt-20261215` |
| 容器 ID | `65728a7688f8be9c46ffcbfecfec334f0f4c1e1e50d9be2e59263852786692cd` |
| 容器状态 | `exited`，`ExitCode=0`，`OOMKilled=false` |
| 镜像 | `zrk/mindlm-pretrain:20261127-cu130-fa4`（`sha256:a199eb7de4e36e74…`） |
| 远端运行目录 | `/data/runke.zhong/MindLM/runs/pretrain-7b-a1b-qwentk-10bt-20261215` |
| 合同指纹 (`contract_sha256`) | `cab67daa148361ec930b1c334ab872326dd2e8a337dd567f4b315c30e6a2b307` |
| 模型配置 | `mindlm_7b_a1b_qwentk`（`7,010,357,536` 总参 / `1,064,931,616` 激活参，`vocab_size=151,669`） |
| 核心超参 | `bsz=256×8=2048`（`4,194,304 tok/step`）、`seq=2048`、`lr=5e-4→5e-5`、`warmup=100`、`AdamW(0.9, 0.95)`、`wd=0.1`、`zero_stage=1`、`max_updates=2384`（`9,999,220,736` tokens） |
| 数据排列 | `96,788,658` 篇训练文档全库 PCG64 无放回全局 shuffle（`seed=1337`，`permutations/perm_global_seed1337_epoch0_6e157c76dea13704.npy`，`774,309,392 B`） |
| W&B 运行 | `MindLM-Pretrain` / Run ID `jih7w7gn`（本地离线目录 `wandb/offline-run-20261215_092445-jih7w7gn`，`run-jih7w7gn.wandb` `180.4 MB`） |

### 本次实验前合并的代码改动
- `7c5d1fc`：`fix(pipeline): align CUDA fused AdamW step tensors on resume`
- `9064480`：`feat(pipeline): shard ZeRO-1 optimizer checkpoints per rank`
- `86886b4`：`feat(config): add mindlm_7b_a1b_qwentk model config`
- `6b15509`：`fix(pipeline): disable DDP no_sync under ZeRO-1 to avoid duplicate grad buffers`

---

## 2. 运行时间线

| 时间（CST） | 事件 | 结果 / 备注 |
|---|---|---|
| `2026-12-15 16:26–17:02` | 完成 7B-A1B 管线改造提交 | 合入 `7c5d1fc` / `9064480` / `86886b4` / `6b15509` |
| `2026-12-15 17:23:10` | 启动 8×H100 正式训练容器 | `mindlm-pretrain-7b-a1b-qwentk-10bt-20261215` 启动，生成 `training_contract.json` 与全局排列文件 |
| `2026-12-15 17:24:45` | W&B 离线 run 初始化 | `offline-run-20261215_092445-jih7w7gn` 创建，宿主机 live-sync 跟随同步 |
| `2026-12-16 11:10:00` | 提交 `update_00000500`（`2.10B` tokens） | `train=3.1828`，`val_loss=3.1813`，`gnorm=0.203` |
| `2026-12-17 05:17:04` | 提交 `update_00001000`（`4.19B` tokens） | `train=2.8369`，`val_loss=2.8593`（此前在 step 750 已跌破 `3.0`），`gnorm=0.109` |
| `2026-12-17 23:27:36` | 提交 `update_00001500`（`6.29B` tokens） | `train=2.7229`，`val_loss=2.7166`，`gnorm=0.081` |
| `2026-12-18 17:38:10` | 提交 `update_00002000`（`8.39B` tokens） | `train=2.6162`，`val_loss=2.6394`，`gnorm=0.065` |
| `2026-12-19 07:36:08` | 提交最终 `update_00002384`（`10.00B` tokens） | `LATEST.json` 更新指向 `update_00002384`；`loss=2.6356`，`rolling_loss=2.6281`，`lr=5.000e-05` |
| `2026-12-19 07:37:22` | 容器正常退出 | `ExitCode=0`，`OOMKilled=false`，`logs/train.exit=0`，`stopped_by_max_updates=true`；宿主机 live-sync 日志记录 `Finished syncing` 并生成 `.wandb.synced` |
| `2026-12-19 12:06` | `h100-03` 现场核验 | 8×H100 全部 `0 MiB / 0%`，无计算进程；`/data` 剩余 `2.2 TB`（`67%` 已用） |

---

## 3. 训练指标记录

所有 `2,384` 条 `train_update` 记录步号连续（`1..2384`），累计监督 token **`9,999,220,736`**，`non_finite=0`，`dummy_microbatches=0`。

| Update | Tokens（累计） | Train Loss | Rolling Loss (20) | Val Loss | LR | Grad Norm (pre-clip) | 吞吐 (tok/s) | 单步耗时 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `4.19M` | `12.3347` | `12.3347` | — | `0.000e+00` | `7.423` | `19,339` | `216.88s` |
| `2` | `8.39M` | `12.3336` | `12.3342` | — | `5.000e-06` | `7.437` | `33,405` | `125.56s` |
| `3` | `12.58M` | `12.1270` | `12.2651` | — | `1.000e-05` | `7.810` | `33,658` | `124.62s` |
| `10` | `41.94M` | `9.8635` | `11.0810` | — | `4.500e-05` | `12.764` | `36,531` | `114.82s` |
| `20` | `83.89M` | `8.5718` | `10.1281` | — | `9.500e-05` | `2.728` | `42,399` | `98.92s` |
| `50` | `209.72M` | `6.9429` | `7.2184` | — | `2.450e-04` | `1.686` | `40,268` | `104.16s` |
| `100` | `419.43M` | `5.8106` | `5.9795` | — | `4.950e-04` | `0.939` | `33,031` | `126.98s` |
| `250` | `1.05B` | `3.9208` | `3.9867` | `3.8877` | `4.953e-04` | `0.236` | `31,580` | `132.82s` |
| `500` | `2.10B` | `3.1828` | `3.2034` | `3.1813` | `4.670e-04` | `0.203` | `32,200` | `130.26s` |
| `750` | `3.15B` | `2.9552` | `2.9890` | `2.9711` | `4.161e-04` | `0.162` | `32,071` | `130.78s` |
| `1000` | `4.19B` | `2.8369` | `2.8641` | `2.8593` | `3.488e-04` | `0.109` | `32,117` | `130.59s` |
| `1250` | `5.24B` | `2.7977` | `2.7944` | `2.7763` | `2.728e-04` | `0.082` | `32,477` | `129.15s` |
| `1500` | `6.29B` | `2.7229` | `2.7273` | `2.7166` | `1.971e-04` | `0.081` | `32,190` | `130.30s` |
| `1750` | `7.34B` | `2.6942` | `2.6866` | `2.6712` | `1.305e-04` | `0.074` | `31,976` | `131.17s` |
| `2000` | `8.39B` | `2.6162` | `2.6518` | `2.6394` | `8.082e-05` | `0.065` | `31,868` | `131.61s` |
| `2250` | `9.44B` | `2.6123` | `2.6287` | **`2.6200`** | `5.387e-05` | `0.066` | `32,146` | `130.48s` |
| `2384` | `10.00B` | `2.6356` | `2.6281` | — | `5.000e-05` | `0.063` | `32,376` | `129.55s` |

> 说明：`eval_interval=250`，因此末步 `2384` 未再触发周期验证；最近一次 heldout 验证在 `update 2250`（`val_loss=2.620012`，PPL ≈ `13.74`，`val_supervised_tokens=1,008,719`）。

---

## 4. 与 `mindlm_0.3b_qwentk` 同口径对比（FineWeb-Edu 10BT）

两项实验使用同一份 `FineWeb-Edu 100BT` 离线索引数据、同一 `qwen3_tokenizer`（`151,669`）、同一 `max_seq_len=2048`、同一 `seed=1337` 及相同总 token 预算（`9,999,220,736` tokens）：

| 对比维度 | `mindlm_0.3b_qwentk`（Dense 基线） | `mindlm_7b_a1b_qwentk`（MoE + LA） | 差异 |
|---|---:|---:|---|
| 总参数 / 激活非嵌入参数 | `460.2M` / `314.6M` | `7.01B` / `754.3M` | 总参 `15.2×`，激活非嵌入 `2.40×` |
| 全局 Batch / Updates | `2.10M tok` × `4,768` | `4.19M tok` × `2,384` | 同 `10.00B` tokens |
| 总耗时（8×H100） | `12h 03m 35s` | `86h 14m 12s` | `7.15×` |
| 稳态吞吐 | `~230k tok/s` | `~32.2k tok/s` | 约 `0.14×`（较旧 7B `r03` 的 `~7k tok/s` 提升 `~4.5×`） |
| 1.05B tok `val_loss` | `3.9190`（step 500） | `3.8877`（step 250） | `-0.0313` |
| 2.10B tok `val_loss` | `3.3865`（step 1000） | `3.1813`（step 500） | `-0.2052` |
| 3.15B tok `val_loss` | `3.2175`（step 1500） | `2.9711`（step 750） | `-0.2464`（3.15B 即逼近 0.3B 10B 终点） |
| 6.29B tok `val_loss` | `2.9991`（step 3000） | `2.7166`（step 1500） | `-0.2825` |
| **末次 `val_loss` / PPL** | **`2.9115` / `18.38`**（step 4750, `9.96B`） | **`2.6200` / `13.74`**（step 2250, `9.44B`） | **`-0.2915`（PPL `-4.64`）** |

---

## 5. 实验产出清单（`h100-03`）

根目录：`/data/runke.zhong/MindLM/runs/pretrain-7b-a1b-qwentk-10bt-20261215/`

### 5.1 原子 Checkpoints（共 5 份，合计 `~420.69 GB`）

每份 checkpoint 均含完整 `weights.pt`（`28,045,720,489 B` ≈ `28.05 GB`）、8 份分片 ZeRO-1 优化器 `optim_rank0000..0007.pt`（各 `~7.01 GB`，合计 `~56.09 GB`）、`train_state.pt`、`COMMIT_MANIFEST.json` 与 `checksums.json`：

| 目录 | 提交时间（CST） | 总大小 | 状态 / 备注 |
|---|---|---:|---|
| `checkpoints/update_00000500` | `2026-12-16 11:10:00` | `84.14 GB` | 已提交 |
| `checkpoints/update_00001000` | `2026-12-17 05:17:04` | `84.14 GB` | 已提交 |
| `checkpoints/update_00001500` | `2026-12-17 23:27:36` | `84.14 GB` | 已提交 |
| `checkpoints/update_00002000` | `2026-12-18 17:38:10` | `84.14 GB` | 已提交 |
| **`checkpoints/update_00002384`** | **`2026-12-19 07:36:08`** | **`84.14 GB`** | **`LATEST.json` 指向此目录（最终产物）** |

- **最终权重文件**：`checkpoints/update_00002384/weights.pt`
  - 大小：`28,045,720,489` 字节（`26.12 GiB`）
  - SHA-256：`5cf151e10d7901c4ffbf165de26da9ac0949cdc6fd602276a5c0c059cba527f3`
  - `checksums.json` SHA-256：`f0a8e4929b9dd443565be54b9dd0845b161c5ff45f82c5bb2b84a4479f84bd05`

### 5.2 日志、合同与追踪产物
- **训练合同**：`training_contract.json`（`contract_sha256: cab67daa148361ec930b1c334ab872326dd2e8a337dd567f4b315c30e6a2b307`）
- **逐指标记录**：`metrics.jsonl`（`1,285,718 B`，完整 `2,384` 行）
- **控制台与退出码**：`logs/train.log`（`313,923 B`）、`logs/train.exit`（`0`）、`logs/torchrun.pid`
- **数据排列**：`permutations/perm_global_seed1337_epoch0_6e157c76dea13704.npy`（`774,309,392 B`）
- **W&B 追踪**：
  - 离线包：`wandb/offline-run-20261215_092445-jih7w7gn/run-jih7w7gn.wandb`（`180,412,951 B`）
  - 同步状态：宿主机 `/home/runke.zhong/operations/wandb-live-sync/jih7w7gn-live-20261215.log`（`2026-12-19 07:37`）末尾记录 `uploading history steps 2383-2383, summary` 与 `Finished syncing`，且同目录已生成 `run-jih7w7gn.wandb.synced`（注：本次仅核对本地同步日志与标记，未直接请求 W&B 云端 API 复核最终 state）。

---

## 6. 稳定性、性能观察与待办

- **数值与稳定性**：全程 `2,384` 步零 OOM、零 NaN/Inf、零 loss spike。仅前 `113` 步（主要集中在 warmup 早期）触发梯度裁剪，step 100 后 `grad_norm` 平滑回落并稳定在 `0.063–0.082`，全程 `val_loss` 严格单调下降且与 `rolling_loss` 紧密贴合。
- **吞吐分布**：跳过第 1 步编译（`216.88s`）后，第 2–2384 步单步耗时 `min=97.53s` / `median=130.36s` / `mean=129.75s` / `max=134.40s`（对应吞吐中位 `32,175 tok/s`、均值 `32,368 tok/s`）。前 ~50 步较快（`98–115s`），随后稳定在 `~130s/step`。
- **已知良性告警与优化线索**：
  - `logs/train.log` 启动期出现 `FutureWarning: broadcast_buffers is deprecated`、`nvidia_cutlass_dsl` `UserWarning`，以及 8 个 rank 均输出 `find_unused_parameters=True was specified in DDP constructor, but did not find any unused parameters in the forward pass`。后者提示后续可在短步验证下评估关闭 `find_unused_parameters` 以减少图遍历开销。
- **尚未完成的下游产出**：
  - 尚未导出 HF safetensors 权重；
  - 尚未运行 `UncheatableEval-2026-10` 评测及生成质量抽查；
  - 尚未在 `update_00002384` 上补测最后 134 步后的 `val_loss`（最后一次自动验证在 `update 2250`）。
