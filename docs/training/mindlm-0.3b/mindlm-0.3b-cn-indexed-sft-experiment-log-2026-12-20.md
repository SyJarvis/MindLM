# MindLM-0.3B（原版中文语料 + 原版 Tokenizer）SFT 实验记录

> 创建时间：2026-12-20 10:15 CST（北京时间 UTC+8）\
> 当前状态：**已完成**（`2026-12-19 22:14:48 → 2026-12-20 01:57:34 CST`，总耗时 `3h 42m 46s`，`train.exit=0`，`global_update=9170`，8 卡已释放至 `0 MiB / 0%`）\
> 关联方案：[mindlm-0.3b-cn-indexed-retrain-plan-2026-12-16.md](../mindlm-0.3b-cn-indexed-retrain-plan-2026-12-16.md) 第 6 节\
> 关联预训练：[mindlm-0.3b-cn-indexed-pretrain-experiment-log-2026-12-19.md](./mindlm-0.3b-cn-indexed-pretrain-experiment-log-2026-12-19.md)

---

## 1. 实验标识与合同指纹

| 字段 | 值 |
|---|---|
| 实验名称 | `sft-0.3b-cn-indexed-20261219` |
| 运行主机 | `h100-03`（`reexen-h100-03`，8× NVIDIA H100 96GB） |
| 容器名称 | `mindlm-sft-0.3b-cn-indexed-20261219` |
| 容器 ID | `f89df1aa110a0ddbcaa89cadd46f590a5d82846c684844c43e7a495b68a9ed5e` |
| 容器状态 | `exited`，`ExitCode=0`，`OOMKilled=false` |
| 镜像 | `zrk/mindlm-pretrain:20261127-cu130-fa4`（`sha256:a199eb7de4e36e74105a2db39928f93a2b166f9892c101582ad88e4ba54ac78c`） |
| 远端运行目录 | `/data/runke.zhong/MindLM/runs/sft-0.3b-cn-indexed-20261219`（总大小 `72 GB`） |
| 合同指纹 (`contract_sha256`) | `f43557db7c4ca325fd2d1242e4e6dfa95cd07fbc1fadcdbaf510afc2b417de45` |
| 初始化 (`parent_checkpoint`) | `/pretrain_run/checkpoints/update_00001082`（`--weights_only`，预训练最终 checkpoint） |
| 模型配置 | `mindlm_0.3b`（`326,923,200` 参数，`vocab_size=6400`） |
| 核心超参 | `bsz=16×8=1024`、`seq=2048`、`epochs=2`、`schedule_updates=9172`、`lr=1e-5→1e-6`、`warmup=100`、`AdamW(0.9, 0.95)`、`wd=0.1`、`grad_clip=1.0`、`zero_stage=0`、`tail_policy=drop` |
| 管线优化配置 | `--compile`、`--gradient_checkpointing off`、`--loss_chunk_tokens 32768`、`--num_workers 4`、`--max_inflight 128`、BF16 |
| 数据 | `sft_t2t_index` + `eligibility/`（`index_manifest_sha256: 02c2647dea63718c624ac0e97ad04464b05790c71d9714ced744bb558dbe88a3`；train eligible `4,694,050` 条，validation eligible `1,004` 条 `529,065` supervised tokens） |
| 数据排列 | 全库 PCG64 无放回全局 shuffle（`seed=1337`，epoch 0/1 各 4,585 满步 + 尾步，共 `9,170` updates） |
| W&B 运行 | `jarvisshangye-nvidia/MindLM-SFT` / Run ID `kzykkbfv`（`state=finished`，`historyLineCount=9170`，`lastStep=9170`；离线目录 `wandb/offline-run-20261219_141521-kzykkbfv`，`run-kzykkbfv.wandb` `18,090,377 B`） |

---

## 2. 运行时间线

| 时间（CST） | 事件 | 结果 / 备注 |
|---|---|---|
| `2026-12-19 22:09` | SFT 6 步冒烟（`runs/probe-sft-smoke-20261219`） | loss `1.9378 → 1.9192`，稳态 `1.33–1.41s/step`，`graph break/recompile = 0`，无 OOM |
| `2026-12-19 22:14:48` | 启动 8×H100 正式 SFT 容器 | `mindlm-sft-0.3b-cn-indexed-20261219` 启动，生成 `training_contract.json`、permutations、`metrics.jsonl` 与 W&B offline 目录 |
| `2026-12-19 22:19:19` | 启动宿主 W&B live follower | `~/wandb-live-relay-sft-20261219/`（通用 `follow-live.sh`，`--train-exit`，直连 LAN 代理），22:20 首批 0–103 行 |
| `2026-12-19 22:16:30` | Update 1（含一次性编译） | `loss=1.9378`、`gnorm=1.678`、`dt=101.202s`，`lr=0` |
| `2026-12-19 22:16:32` 起 | 进入稳态 | 满步 `~1.27–1.45s/step`（约 `40 万 tok/s`，每步约 `52.7 万` 监督 token） |
| `2026-12-19 22:38` | 首次验证（Update 250） | `val_loss=1.5990`、`train=1.6228`、`gnorm=0.357`，提交 `update_00000500` 之前 |
| `2026-12-20 00:02` | Epoch 0 结束（Update 4585） | 尾批 19,658 tokens、`dt=58.444s`；原子提交 `checkpoints/update_00004585`（`epoch_complete=true`）；epoch 1 从 Update 4586 继续 |
| `2026-12-20 01:57:34` | 训练正常结束（Update 9170） | `train.exit=0`、`epoch=1`、`stopped_by_max_updates=false`；原子提交 `checkpoints/update_00009170`（`epoch_complete=true`，`LATEST.json` 指向它）；8 卡释放至 `0 MiB / 0%` |
| `2026-12-20 01:57:34` | W&B live follower 收尾 | `attempt 1 exited rc=0`，`sync exited 0 with trainer exit marker present; done`；云端 `MindLM-SFT/kzykkbfv` `state=finished`、`historyLineCount=9170`、`lastStep=9170` |

---

## 3. 训练指标记录

`9,170` 条 `train_update` 记录步号连续（`1..9170`）；epoch 0 为 update `1–4585`（4,584 满步 + 尾步），epoch 1 为 `4586–9170`（4,584 满步 + 尾步），`schedule_updates=9172` 为 LR 余弦冻结 horizon。累计监督 token **`4,832,622,256`**（满步 `9,158` 个 × ~`52.5 万` + 2 个 epoch 尾步 + update 1 编译步），无 NaN/Inf。

| Update | Epoch | Train Loss | Rolling Loss (20) | Val Loss | LR | Grad Norm (pre-clip) | 监督 Tokens | 单步耗时 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | 0 | `1.9378` | `1.9378` | — | `0.000e+00` | `1.678` | `532,932` | `101.20s`（含编译） |
| `2` | 0 | `1.9808` | `1.9591` | — | `1.000e-07` | `1.712` | `523,858` | `1.406s` |
| `3` | 0 | `1.9780` | `1.9653` | — | `2.000e-07` | `1.691` | `515,557` | `1.297s` |
| `100` | 0 | `1.7048` | `1.7226` | — | `9.900e-06` | `0.349` | `539,776` | `1.390s` |
| `250` | 0 | `1.6228` | `1.6334` | `1.5990` | `9.994e-06` | `0.357` | `518,517` | `1.296s` |
| `500` | 0 | `1.5752` | `1.5842` | `1.5440` | `9.957e-06` | `0.365` | `516,857` | `1.309s` |
| `1000` | 0 | `1.5757` | `1.5254` | `1.4846` | `9.784e-06` | `0.374` | `536,633` | `1.408s` |
| `2000` | 0 | `1.4332` | `1.4572` | `1.4183` | `9.062e-06` | `0.393` | `540,050` | `1.339s` |
| `3000` | 0 | `1.4044` | `1.4135` | `1.3782` | `7.917e-06` | `0.402` | `528,291` | `1.458s` |
| `4000` | 0 | `1.4371` | `1.3864` | `1.3502` | `6.485e-06` | `0.417` | `519,960` | `1.370s` |
| `4585` | 0 | `1.4679` | `1.3751` | — | `5.581e-06` | `2.033` | `19,658` | `58.444s`（epoch 尾批） |
| `5000` | 1 | `1.3432` | `1.3632` | `1.3310` | `4.936e-06` | `0.431` | `511,548` | `1.291s` |
| `6000` | 1 | `1.3553` | `1.3515` | `1.3181` | `3.454e-06` | `0.440` | `512,210` | `1.316s` |
| `7000` | 1 | `1.3323` | `1.3376` | `1.3091` | `2.215e-06` | `0.429` | `531,207` | `1.315s` |
| `8000` | 1 | `1.3216` | `1.3307` | `1.3037` | `1.366e-06` | `0.440` | `529,631` | `1.271s` |
| `9000` | 1 | `1.3120` | `1.3238` | **`1.3004`** | `1.008e-06` | `0.443` | `520,095` | `1.428s` |
| `9169` | 1 | `1.3232` | `1.3316` | — | `1.000e-06` | `0.441` | `526,968` | `1.305s` |
| `9170` | 1 | `1.5028` | `1.3341` | — | `1.000e-06` | `2.710` | `14,427` | `55.582s`（epoch 尾批） |

> 说明：`eval_interval=250`、`val_supervised_tokens=529,065`，共 `36` 次验证（update `250..9000`），`val_loss` 从 `1.5990`（PPL `4.95`）**严格单调下降**至 `1.3004`（PPL `3.67`；末次验证在 update 9000，最后 170 步未再触发）。`update 9170` 的 loss 偏高是因为尾批仅 14,427 tokens 且包含尾步 `gnorm` 波动，非发散。

---

## 4. 资源、稳定性与性能观察

- **显存占用**：SFT 序列长度可变，峰值较预训练（~45 GiB/卡）明显上升，运行期间观测到单卡约 `53–90 GiB`（rank 0 最高约 `89,970 MiB`），全程未 OOM，结束后 8 卡 `0 MiB / 0%`。
- **吞吐与步时**：跳过第 1 步编译（`101.20s`）后，满步 `9,158` 个单步耗时 `min=1.176s / median=1.358s / mean=1.413s`，仅 `74` 步 `>2.0s`；总实际墙钟 `3h 42m 46s`（比方案预计的 4.5–6h 快，归因于 1.36s/step 稳态）。
- **Epoch 尾批与重编译**：epoch 0 尾步 `update 4585`（`19,658` tokens，`dt=58.44s`）与 epoch 1 尾步 `update 9170`（`14,427` tokens，`dt=55.58s`）只产生单次慢步，`train.log` 中 **0 次 `Recompiling function`、0 次 `Graph break`**（与预训练不同：SFT 没有 dummy batch，尾批 shapes 未触发 Dynamo guard 重编译）。
- **梯度与数值**：`grad_norm` 稳态 `0.35–0.44`；无 OOM、无 NaN/Inf、无 loss spike。
- **W&B 同步**：live follower 从 step 0 起上传，22:20 首批 0–103；训练结束同秒完成收尾，云端 `MindLM-SFT/kzykkbfv` `state=finished`、`historyLineCount=9170`（与本地 `metrics.jsonl` 一致）、`lastStep=9170`，summary `val_loss=1.30036`、`loss=1.50284`、`rolling_loss=1.33408`、`lr=1.000002e-6`。

---

## 5. 实验产出清单（`h100-03`）

根目录：`/data/runke.zhong/MindLM/runs/sft-0.3b-cn-indexed-20261219/`（总大小 `72 GB`）

### 5.1 原子 Checkpoints（共 20 份）

每份含 `weights.pt`（`1,283,233,339 B`）、`train_state.pt`（`~2.57 GB`）、`COMMIT_MANIFEST.json`、`checksums.json`：

| 目录 | 提交时间（CST） | 备注 |
|---|---|---|
| `checkpoints/update_00000500` … `update_00004500`（9 份） | 12-19 22:28 – 00:00 | 每 500 步提交 |
| `checkpoints/update_00004585` | `2026-12-20 00:02` | **epoch 0 结束**（`epoch_complete=true`） |
| `checkpoints/update_00005000` … `update_00009000`（9 份） | 00:04 – 01:54 | 每 500 步提交 |
| **`checkpoints/update_00009170`** | **`2026-12-20 01:57`** | **`LATEST.json` 指向此目录（最终产物）；`epoch_complete=true`** |

- **最终权重文件**：`checkpoints/update_00009170/weights.pt`
  - 大小：`1,283,233,339` 字节
  - SHA-256：`7aa3798d8b56937c5945b1e61c5f410ae944515453602df9813b678425759896`
  - `train_state.pt` SHA-256：`2c22cb157dac5054d98c2beb203424c3aa6ddd85cf8dc87ac37a59f10e4fa5ef`
- **导出验证**：`scripts/export_model.py --checkpoint <run>/checkpoints/update_00009170 --tokenizer_path /src/tokenizers/mindlm_tokenizer` 通过 strict load 并生成 `model.safetensors`（`641,588,432 B`）。
- **阶段性可交付权重**：`checkpoints/update_00004585`（epoch 0 结束）保留可视需要评测。

### 5.2 日志、合同与追踪产物
- **训练合同**：`training_contract.json`（`contract_sha256: f43557db7c4ca325fd2d1242e4e6dfa95cd07fbc1fadcdbaf510afc2b417de45`，`parent_checkpoint: /pretrain_run/checkpoints/update_00001082`）
- **逐指标记录**：`metrics.jsonl`（`9,170` 行）
- **控制台与退出码**：`logs/train.log`（`1,092,622 B`）、`logs/train.exit`（`0`）、`logs/torchrun.pid`
- **启动脚本**：`launch.sh`
- **W&B 追踪**：`wandb/offline-run-20261219_141521-kzykkbfv/run-kzykkbfv.wandb`（`18,090,377 B`，已带 `.wandb.synced`）；宿主 follower 日志 `~/wandb-live-relay-sft-20261219/`

---

## 6. 结论与后续

- **最终结论**：SFT 2 epochs 共 `9,170` updates，全程 `3h 42m 46s`，`train.exit=0`、`epoch_complete=true`，累计监督 `4.833B tokens`；`val_loss` 从 `1.5990` 严格单调降至 `1.3004`（PPL `4.95 → 3.67`，末次验证 update 9000），无 OOM/NaN/发散。最终权重 `checkpoints/update_00009170` 可被导出脚本加载。
- **后续待办**：
  - 下游评测（`eval/eval_sft.py` / `eval/eval_sft_multi.py` / UncheatableEval / 生成质量抽查）；
  - 最终 HF safetensors 正式导出（`update_00009170`，可对比 `update_00004585`）；
  - 用 `export_model.py` 产物跑 chat 工具（`scripts/chat_api.py` 等）冒烟。
