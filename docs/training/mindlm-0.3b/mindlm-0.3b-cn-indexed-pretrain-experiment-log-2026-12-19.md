# MindLM-0.3B（原版中文语料 + 原版 Tokenizer）预训练实验记录

> 创建时间：2026-12-19 22:12 CST（北京时间 UTC+8）\
> 当前状态：**已完成**（`2026-12-19 21:24:30 → 22:07:26 CST`，总耗时 `42m 56s`，`train.exit=0`，`global_update=1082`，8 卡已释放至 `0 MiB / 0%`）\
> 关联方案：[mindlm-0.3b-cn-indexed-retrain-plan-2026-12-16.md](../mindlm-0.3b-cn-indexed-retrain-plan-2026-12-16.md)\
> 关联 SFT：待启动（`sft-0.3b-cn-indexed-20261219`，方案第 6 节）

---

## 1. 实验标识与合同指纹

| 字段 | 值 |
|---|---|
| 实验名称 | `pretrain-0.3b-cn-indexed-20261219` |
| 运行主机 | `h100-03`（`reexen-h100-03`，8× NVIDIA H100 96GB） |
| 容器名称 | `mindlm-pretrain-0.3b-cn-indexed-20261219` |
| 容器 ID | `bb1f6952c46ec7636d9e1d7a5950dbddf44eadb6c00b21e971f0709b8f3327ac` |
| 容器状态 | `exited`，`ExitCode=0`，`OOMKilled=false` |
| 镜像 | `zrk/mindlm-pretrain:20261127-cu130-fa4`（`sha256:a199eb7de4e36e74105a2db39928f93a2b166f9892c101582ad88e4ba54ac78c`） |
| 远端运行目录 | `/data/runke.zhong/MindLM/runs/pretrain-0.3b-cn-indexed-20261219` |
| 合同指纹 (`contract_sha256`) | `cc7da9ec34e3c91493192132fc199473a39396cde420abada1f8463bd93c2d89` |
| 模型配置 | `mindlm_0.3b`（`326,923,200` 参数，`318,462,720` 非嵌入参数，`vocab_size=6400`） |
| 核心超参 | `bsz=16×8=1024`（`2,097,152 tok/step`）、`seq=2048`、`lr=5e-4→5e-5`、`warmup=100`、`AdamW(0.9, 0.95)`、`wd=0.1`、`grad_clip=1.0`、`zero_stage=0`、`epochs=1`（EOF 自然结束）、`schedule_updates=1082` |
| 管线优化配置 | `--compile`、`--gradient_checkpointing off`、`--loss_chunk_tokens 32768`、`--num_workers 4`、`--max_inflight 128`、BF16 |
| 数据 | `pretrain_t2t_index`（`index_manifest_sha256: 10f55132fb64abd4cf34d9c285882774787771f050c3565f293c5c406541be25`；train `8,384,104` 条） |
| 数据排列 | 全库 PCG64 无放回全局 shuffle（`seed=1337`，`permutations/perm_global_seed1337_epoch0_b1bb24b95ff877c3.npy`，`67,072,960 B`） |
| W&B 运行 | `jarvisshangye-nvidia/MindLM-Pretrain` / Run ID `y0k4q1ew`（`state=finished`，`historyLineCount=1082`，`lastStep=1082`；离线目录 `wandb/offline-run-20261219_132459-y0k4q1ew`，`run-y0k4q1ew.wandb` `2,684,873 B`） |

### 本次实验前合入的管线改动（本地未提交工作区，已同步 h100-03 `/data/runke.zhong/MindLM`）
- `pipeline/trainer.py`、`pipeline/cli.py`：`rank_batch_hash` 原始字节哈希；microbatch 统计延后到窗口末尾单次 `all_reduce`；复用 EOF 状态；`_foreach_mul_`/`_foreach_norm`；`pin_memory()`；新增 `--compile` / `TrainerConfig.torch_compile`。
- `mindlm/modeling_mindlm.py`：实数 `(cos, sin)` RoPE；`@torch.compiler.disable` 包裹 FA4 调用与 RoPE 表生成；`RMSNorm.forward` 输出 BF16；FA4 `@torch.library.custom_op`（`mindlm::flash_attn_4_causal_fwd` / `_bwd` + fake + autograd）；BF16 残差流；训练前预热 RoPE 表。
- `training_utils.py`、`tests/test_training_utils.py`：`masked_lm_head_loss(all_supervised=True)` 零同步快路径；本地 39 项单测通过。

---

## 2. 运行时间线

| 时间（CST） | 事件 | 结果 / 备注 |
|---|---|---|
| `2026-12-19 13:30–21:20` | 阶段 1–3 优化与探针验收 | Probe A–I 与 `verify15` 端到端 15 步验证：稳态 `~1.69s/step`、峰值 `45,010 MiB`、graph break/recompile 均为 0 |
| `2026-12-19 21:24:30` | 启动 8×H100 正式训练容器 | `mindlm-pretrain-0.3b-cn-indexed-20261219` 启动，生成 `training_contract.json`、`permutations/`、`metrics.jsonl` 与 W&B offline 目录 |
| `2026-12-19 21:31:28` | 启动宿主 W&B live follower | `~/wandb-live-relay-20261219/`（通用 `follow-live.sh`，`--train-exit`，直连 LAN 代理），首批 0–195 行 |
| `2026-12-19 21:24:30–21:25:16` | Update 1（含一次性编译） | `loss=8.9468`、`gnorm=9.297`、`dt=45.492s`，`lr=0` |
| `2026-12-19 21:25:17` 起 | 进入稳态（Update 2–4） | `dt=1.695–1.697s`（`~1.236M tok/s`），loss `8.9471 → 8.7494 → 8.4352` |
| `2026-12-19 21:41` | 首次周期验证 + 保存（Update 500） | `val_loss=2.0408`、`train=2.0587`、`gnorm=0.256`，提交 `checkpoints/update_00000500` |
| `2026-12-19 21:56` | 二次保存（Update 1000） | `val_loss=1.7496`、`train=1.7531`、`gnorm=0.158`，提交 `checkpoints/update_00001000` |
| `2026-12-19 22:07:26` | 训练正常结束（Update 1082） | `train.exit=0`、`epoch=0`、`stopped_by_max_updates=false`；原子提交 `checkpoints/update_00001082`（`epoch_complete=true`），`LATEST.json` 指向它；8 卡释放至 `0 MiB / 0%` |
| `2026-12-19 22:07:37` | W&B live follower 收尾 | `attempt 1 exited rc=0`（`Finished syncing`），`attempt 2` 返回 `No runs to sync`，`sync exited 0 with trainer exit marker present; done`；云端 `state=finished`、`historyLineCount=1082`、`lastStep=1082` |

---

## 3. 训练指标记录

所有 `1,082` 条 `train_update` 记录步号连续（`1..1082`），累计监督 token **`2,263,079,025`**（其中 `1,077` 个满步 × `2,097,152` + 尾批 `4,446,321`），`loss` 无 NaN/Inf，`dummy_microbatches` 仅出现在最后 4 个尾步（`1079–1082`：`21 / 43 / 55 / 21`）。

| Update | Tokens（累计） | Train Loss | Rolling Loss (20) | Val Loss | LR | Grad Norm (pre-clip) | 吞吐 (tok/s) | 单步耗时 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `2.10M` | `8.9468` | `8.9468` | — | `0.000e+00` | `9.297` | `46,099` | `45.49s` |
| `2` | `4.19M` | `8.9471` | `8.9470` | — | `5.000e-06` | `9.135` | `1,235,962` | `1.697s` |
| `3` | `6.29M` | `8.7494` | `8.8811` | — | `1.000e-05` | `9.905` | `1,237,256` | `1.695s` |
| `10` | `20.97M` | `8.0128` | `8.3842` | — | `4.500e-05` | `4.481` | `1,239,965` | `1.691s` |
| `20` | `41.94M` | `7.5357` | `8.0765` | — | `9.500e-05` | `1.564` | `1,237,007` | `1.695s` |
| `50` | `104.86M` | `5.9934` | `6.5574` | — | `2.450e-04` | `1.434` | `1,226,327` | `1.710s` |
| `100` | `209.72M` | `4.6051` | `4.8285` | — | `4.950e-04` | `0.650` | `1,223,243` | `1.714s` |
| `250` | `524.29M` | `2.8994` | `2.9044` | `2.8697` | `4.749e-04` | `0.709` | `1,217,680` | `1.722s` |
| `500` | `1.05B` | `2.0587` | `2.0717` | `2.0408` | `3.403e-04` | `0.256` | `1,200,276` | `1.747s` |
| `750` | `1.57B` | `1.8418` | `1.8550` | `1.8352` | `1.661e-04` | `0.183` | `1,215,684` | `1.725s` |
| `1000` | `2.10B` | `1.7531` | `1.7682` | `1.7496` | `5.789e-05` | `0.158` | `1,207,407` | `1.737s` |
| `1078` | `2.26B` | `1.7463` | `1.7524` | — | `5.003e-05` | `0.158` | `37,715` | `54.24s`（尾批重编译） |
| `1082` | `2.26B` | `1.6995` | `1.7504` | — | `5.000e-05` | `0.624` | `1,803` | `52.58s`（尾批重编译） |

> 说明：`eval_interval=250`，`val_supervised_tokens=288,163`（1024 条 validation，每卡 128 条）；4 次验证 `val_loss` 严格单调下降：`2.8697 → 2.0408 → 1.8352 → 1.7496`（PPL `17.63 → 7.70 → 6.27 → 5.75`）。末步 `1082` 未再触发验证。

---

## 4. 资源、稳定性与性能观察

- **显存占用**：8 卡峰值约 `45.0 GiB`（`verify15` 实测 `45,010 MiB`），正式 run 全程无 OOM，8 卡结束后回到 `0 MiB / 0%`。
- **吞吐与步时**：跳过第 1 步编译（`45.49s`）后，满步 `1,076` 个（update `2–1077`）单步耗时 `min=1.686s / median=1.725s / mean=1.835s / max=3.087s`，吞吐中位 **`1,215,860 supervised tok/s`**。其中 `164` 步 `>2.0s`、`61` 步 `>2.5s`（呈约每 16–17 步一次的周期性 2.5–3.1s 抖动，Probe G/verify15 中已观察到同类现象；疑为宿主数据读取/GC jitter 或周期性内核/分配器行为，非阻塞项）。
- **尾步重编译**：`update 1078–1082` 因各 rank 尾批形状不同（`dummy_microbatches` `0/21/43/55/21`，`input_ids` 长度变化）触发每个 rank 的 `forward` 动态形状重编译，`train.log` 共 `13` 次 `Recompiling function forward in /src/mindlm/modeling_mindlm.py:1047`（rank 0/3/5 各 1 次，其余各 2 次；`Graph break = 0`），属预期尾步形状变化。末 5 步耗时 `54.24s / 188.78s / 156.78s / 31.51s / 52.58s`（`1079–1082` 含 dummy 微批）。
  - **原因**：1 epoch 到 EOF 时各 rank 尾批大小不同（`input_ids.size(0)` 出现 `1/2/4/6/13/15`，正常固定 `16`），且 `make_zero_supervision_dummy_batch` 生成的 dummy 批形状为 `(1, 2048)`，触发了 Dynamo 的 guard 失败：`tensor 'input_ids' size mismatch at index 0. expected 16, actual 1/2/4/6/13/15`、`1966080*input_ids.size()[0] >= 5242880 (can_fuse)`、`2 <= input_ids.size()[0]`。DDP 每步等待最慢 rank，重编译 30–50s 被串行叠加，导致这 5 步被放大到约 8 分钟。
  - **处理**：一次性尾部问题，非数值/数据/硬件故障。确认 `Graph break = 0`、loss/gnorm 正常、无 OOM 后未改代码、未重启，让其自然跑完；尾步正常提交 `update_00001082`（`epoch_complete=true`）。
  - **后续改进项（非阻塞）**：让尾批保持固定形状（如尾批 pad 到 `batch_size=16` / `--tail_policy pad`，或 dummy 批改为 `(batch_size, seq_len)`），或尾批走 eager 分支；SFT 变长序列阶段需留意动态形状重编译次数。
- **周期性步时抖动**：满步中位 `1.725s`，但 `124` 步 `>2.2s`（`61` 步 `>2.5s`），约每 15–17 步一次（峰值 `~3.1s`），`verify15` 探针中同样可见。未完全定位；loss/gnorm/`rank_batch_hash` 均正常，判断与数据无关，疑为宿主侧数据读取、Python GC 或周期性分配器/内核行为，非阻塞项。影响：平均步时由 `1.725s` 抬到 `1.835s`（约 `+6%`），不影响收敛。后续可在预取/GC/尾批形状优化后再做 profiler 定位。
- **梯度与数值**：全程 `clip_coef<1` 出现 `97` 次，集中在 warmup 早期至 update `397`（最后 5 次为 `391–394, 397`），`grad_norm` 后段稳定在 `0.15–0.62`；零 OOM、零 NaN/Inf、零 loss spike。
- **W&B 同步**：宿主 live follower 从 step 0 起增量上传，训练结束 11 秒内完成收尾；云端 `MindLM-Pretrain/y0k4q1ew` `state=finished`、`historyLineCount=1082`（与本地 `metrics.jsonl` 1,082 行一致）、`lastStep=1082`，summary 末值 `loss=1.6995 / rolling_loss=1.75043 / lr=5e-5`。

---

## 5. 实验产出清单（`h100-03`）

根目录：`/data/runke.zhong/MindLM/runs/pretrain-0.3b-cn-indexed-20261219/`（总大小 `12 GB`）

### 5.1 原子 Checkpoints（共 3 份，每份 `3.75 GB`）

每份含 `weights.pt`（`1,283,233,339 B`）、`train_state.pt`（`~2.57 GB`）、`COMMIT_MANIFEST.json` 与 `checksums.json`：

| 目录 | 提交时间（CST） | 状态 / 备注 |
|---|---|---|
| `checkpoints/update_00000500` | `2026-12-19 21:41` | 已提交；`val_loss=2.0408` |
| `checkpoints/update_00001000` | `2026-12-19 21:56` | 已提交；`val_loss=1.7496` |
| **`checkpoints/update_00001082`** | **`2026-12-19 22:07`** | **`LATEST.json` 指向此目录（最终产物）；`epoch_complete=true`** |

- **最终权重文件**：`checkpoints/update_00001082/weights.pt`
  - 大小：`1,283,233,339` 字节
  - SHA-256：`e5c833484a1a56e6b50851cb365cd2f79cc2b9c703aa96501eec7d5798618381`（与 `checksums.json` 一致）
  - `train_state.pt` SHA-256：`0afdf1fe39c92b89b35aa81eade3adcad9196dcde692fa2ec574e1fbc34e1a08`
  - 键名：`291` 键，无 `_orig_mod.` 前缀（`tok_embeddings.weight` … `norm.weight`, `output.weight`），`torch.float32`（export 时转 BF16）
- **导出验证**：`scripts/export_model.py --checkpoint <run>/checkpoints/update_00001082 --tokenizer_path /src/tokenizers/mindlm_tokenizer`（容器内 `HOME=/tmp`）通过 strict load 并生成 `model.safetensors`（`641,588,432 B`），可用于 `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`。

### 5.2 日志、合同与追踪产物
- **训练合同**：`training_contract.json`（`6,154 B`，`contract_sha256: cc7da9ec34e3c91493192132fc199473a39396cde420abada1f8463bd93c2d89`，`parent_checkpoint: null`）
- **逐指标记录**：`metrics.jsonl`（`581,581 B`，`1,082` 行）
- **控制台与退出码**：`logs/train.log`（`152,994 B`）、`logs/train.exit`（`0`）、`logs/torchrun.pid`
- **启动脚本**：`launch.sh`
- **数据排列**：`permutations/perm_global_seed1337_epoch0_b1bb24b95ff877c3.npy`（`67,072,960 B`）
- **W&B 追踪**：
  - 离线包：`wandb/offline-run-20261219_132459-y0k4q1ew/run-y0k4q1ew.wandb`（`2,684,873 B`），已带 `.wandb.synced` 标记
  - 宿主 follower 日志：`/home/runke.zhong/wandb-live-relay-20261219/`（`follow.log` 末尾 `sync exited 0 with trainer exit marker present; done`）

---

## 6. 结论与后续

- **最终结论**：1 epoch 预训练全程 `42m 56s` 完成，`global_update=1082`、`train.exit=0`、`epoch_complete=true`，累计监督 `2.263B tokens`；`val_loss` 从 `2.8697`（step 250）严格单调降至 `1.7496`（step 1000，PPL `5.75`），`rolling_loss` 末值 `1.7504`，无 OOM/NaN/发散。最终权重 `checkpoints/update_00001082` 可被导出脚本加载，作为阶段 2 SFT 的初始化底座。
- **待办**：
  - 阶段 2 SFT：`sft-0.3b-cn-indexed-20261219`，从 `update_00001082 --weights_only` 初始化，2 epochs / `schedule_updates=9172` / `lr=1e-5`，启动前先做短步冒烟确认变长序列下 `--compile` 的重编译情况；
  - 下游评测（如 UncheatableEval / 生成质量抽查）与最终 HF safetensors 正式导出。
