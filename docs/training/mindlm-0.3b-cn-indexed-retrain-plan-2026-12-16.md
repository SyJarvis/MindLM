# MindLM-0.3B（原版中文语料 + 原版 Tokenizer）最新管线重训方案

> 日期：2026-12-16（2026-12-20 更新执行状态）  
> 状态：**阶段 1 预训练已完成（2026-12-19 21:24–22:07 CST，1,082 updates，`train.exit=0`）；阶段 2 SFT 已完成（2026-12-19 22:14–2026-12-20 01:57 CST，9,170 updates，`train.exit=0`）**。索引与 SFT eligibility 均已在 h100-03 完成，rc=0  
> 预训练记录：[mindlm-0.3b-cn-indexed-pretrain-experiment-log-2026-12-19.md](./mindlm-0.3b/mindlm-0.3b-cn-indexed-pretrain-experiment-log-2026-12-19.md)  
> SFT 记录：[mindlm-0.3b-cn-indexed-sft-experiment-log-2026-12-20.md](./mindlm-0.3b/mindlm-0.3b-cn-indexed-sft-experiment-log-2026-12-20.md)  
> 执行服务器：待分配的新服务器（本文按 8×H100、镜像 `zrk/mindlm-pretrain:20261127-cu130-fa4` 编写）  
> 模型配置：复用 [config/mindlm_0.3b.json](../../config/mindlm_0.3b.json)（**不新建配置文件**）  
> 参考方案：[mindlm-0.3b-qwentk-fineweb-10bt-pretrain-plan-2026-12-14.md](./mindlm-0.3b-qwentk-fineweb-10bt-pretrain-plan-2026-12-14.md)

---

## 1. 目标与范围

在**完全保持原版数据集与原版分词器**的前提下，用 `pipeline/` 最新索引化训练管线（全局 PCG64 shuffle、`batch 16×8`、`accum 8`、`loss_chunk_tokens=1024`、BF16、`zero_stage=0`、AdamW betas=(0.9,0.95)）重新训练一遍 MindLM-0.3B，包含两个阶段：

1. **预训练**：1 epoch（用户已确认方案 A，`epochs=1`）。
2. **SFT**：从预训练最终 checkpoint `--weights_only` 初始化，2 epochs（沿用原版 SFT 配方，见第 6 节）。

**保持不变**：
- 数据：`pretrain_t2t.jsonl`（8,275,074,893 B / 8,468,827 行，SHA-256 `31efc9a6fa7430769c0e78cde1c8ec0273ac7bbad20614c0ee58bccef327cc9d`）与 `sft_t2t.jsonl`（14,096,018,369 B / 5,109,432 行，SHA-256 `b5dab3d590b3b4ae3bfeec891ba0c76b0de5acbec4f4b078dcd3912eb1735c79`）。
- 分词器：`tokenizers/mindlm_tokenizer`（`mindlm_tokenizer`，vocab **6400**，bos/eos/pad/unk = `1/2/3/0`，chat template 已带 `{%- generation -%}` 标注）。
- 模型：`mindlm_0.3b`（32 层标准 Attention、dim 960、n_heads/n_kv_heads 15/5、hidden_dim 2560、`max_seq_len=2048`、320,779,200 参数）。

**改为最新方案**：数据读取走 `pipeline/` 的 `JsonlIndexedBackend`（不可变 JSONL 索引 + 全库 PCG64 无放回全局排列 `seed=1337`），训练走 `pipeline/cli.py train` 的 `IndexedPipelineTrainer`，超参数整体对齐 2026-12-14 qwentk 方案（仅模型/数据/词表不同）。

**为什么不需要新建模型配置文件**：`config/mindlm_0.3b.json` 与 `config/mindlm_0.3b_qwentk.json` 逐字段比较后唯一差异是 `vocab_size`（6400 vs 151669）。`build_model_config("mindlm_0.3b", tokenizer=...)` 在加载时会用 tokenizer 实际长度和特殊 token ID 自动对齐词表；1 epoch 属于训练 CLI 参数，会写入运行目录的 `training_contract.json`，不属于模型 JSON 配置。

> 参考：`h100-04` 已于 2026-12-11～12-12 用较旧代码在本套数据上完成过一版训练（`pretrain-0.3b-bsz2048-20261211` 2 epochs/1,082 updates，val 6.2178→1.9001；`sft-0.3b-bsz2048-20261211` 2 epochs/4,586 updates，val 1.8066→1.5141），但那是 `batch 32×8`、旧 trainer 且 contract 无 AdamW betas。本计划用今天本地/h100-03 同步的最新代码重新执行，并以独立 run 目录保存，不覆盖旧产物。

---

## 2. 数据索引与资格表（已在 h100-03 重建）

新索引目录：`h100-03:/data/runke.zhong/mindlm-cn-indexed-20261216/`（属主 `runke.zhong`）。

### 2.1 已完成

| 产物 | 状态 | 计数 |
|---|---|---|
| `pretrain_t2t_index/`（429M） | **rc=0**（7m18s） | raw 8,468,827；dedup 丢 1,209；unique 8,467,618；train **8,384,104**；validation_pool 41,576；validation_selected **1,024**；test **41,938** |
| `sft_t2t_index/`（279M+） | **rc=0**（9m11s） | raw 5,109,432；reject 59,423（`empty_assistant_answer` 39、`invalid_messages_schema` 7、`invalid_tools_schema` 33,146、`unknown_tool_call` 26,231）；valid 5,050,009；dedup 丢 244,728；unique 4,805,281；train **4,757,492**；validation_selected **1,024**；test **23,672** |
| `sft_t2t_index/eligibility/` | **rc=0**（19:16 CST，约 1h25m；manifest sha `d8ea308c…`） | `ok=4,741,165` / `overlong=64,116`；train eligible **4,694,050**（supervised 2,416,311,851 tok）、validation eligible **1,004**（529,065 tok）、test eligible **23,341**（11,998,762 tok），与 h100-04 同口径一致 |

参数：两套均 `--split_seed 1337 --val_ppm 5000 --test_ppm 5000 --validation_max_records 1024 --num_buckets 32 --num_workers 1`；pretrain 额外 `--group_prefix_chars 30`，SFT 不传。eligibility：`--tokenizer_path /src/tokenizers/mindlm_tokenizer --max_seq_len 2048`。

**确定性校验已做**：新索引的 `index/`、`splits/`、`dedup_provenance.jsonl`、`split_report.json` 聚合 SHA-256 与 h100-04 12-11 索引逐位一致（pretrain `b36d91d9…e78af`、sft `ee5df34a…c790`）；仅 `manifest.json` 因记录的源文件绝对路径不同而不同（pretrain `10f55132…`、sft `02c2647d…`；split_report：pretrain `9f7e0497…`、sft `b43db2b2…`）。

### 2.2 原样复现命令（新服务器重建时参考）

```bash
python3 -m pipeline.cli prep --task pretrain \
  --input "/home/runke.zhong/data/pretrain_t2t.jsonl::pretrain_t2t::general" \
  --out_dir /work/pretrain_t2t_index \
  --split_seed 1337 --val_ppm 5000 --test_ppm 5000 \
  --validation_max_records 1024 --group_prefix_chars 30 \
  --num_buckets 32 --num_workers 1

python3 -m pipeline.cli prep --task sft \
  --input "/home/runke.zhong/data/sft_t2t.jsonl::sft_t2t::general" \
  --out_dir /work/sft_t2t_index \
  --split_seed 1337 --val_ppm 5000 --test_ppm 5000 \
  --validation_max_records 1024 --num_buckets 32 --num_workers 1

python3 -m pipeline.cli eligibility \
  --index_dir /work/sft_t2t_index \
  --tokenizer_path /src/tokenizers/mindlm_tokenizer \
  --max_seq_len 2048
```

### 2.3 迁移到新服务器

- 索引很小，**直接拷贝 `pretrain_t2t_index/`、`sft_t2t_index/`（含 `eligibility/`）到新服务器**即可（共约 0.9G）；或在新服务器按 2.2 重跑（确定性一致）。
- **关键**：`manifest.json` 的 `sources[].path` 记录绝对路径 `/home/runke.zhong/data/pretrain_t2t.jsonl` 和 `/home/runke.zhong/data/sft_t2t.jsonl`，`JsonlIndexedBackend` 启动时会按该路径（缺失时按 `resolved_path`）打开原始 JSONL 并校验 `size_bytes`。因此新服务器训练容器必须把两份原数据**只读挂载到相同容器内路径** `/home/runke.zhong/data/pretrain_t2t.jsonl`、`/home/runke.zhong/data/sft_t2t.jsonl`（或者在本地重跑 prep 使 manifest 记录新路径）。启动时会做 size 校验，无需重复全量哈希。

---

## 3. 预训练设置（方案 A：1 epoch）

| 项目 | 值 |
|---|---|
| 模型配置 | `--model_config mindlm_0.3b`（vocab 6400） |
| 分词器 | `--tokenizer_path /src/tokenizers/mindlm_tokenizer` |
| 任务 | `--task pretrain`，`--index_dir /indexes/pretrain_t2t_index` |
| 序列长度 | `--max_seq_len 2048` |
| 分布式 | 8×H100 DDP `--zero_stage 0`，`NCCL_NVLS_ENABLE=0` |
| 全局 batch | `--batch_size 16 --accumulation_steps 8`（8 rank × 16 × 8 = **1,024 序列/update**） |
| Tokens / update | **2,097,152**（1024 × 2048） |
| Epoch / 步数 | `--epochs 1`，由数据 EOF 结束；`--schedule_updates 1082`（预期 1,081 个满步 + 1 个尾步，共 **1,082 updates**，约 2.26B supervised tokens） |
| Warmup / LR | `--warmup_updates 100`，`--learning_rate 5e-4`，`--min_lr_ratio 0.1`（余弦到 5e-5） |
| 优化器 | `--weight_decay 0.1 --adam_beta1 0.9 --adam_beta2 0.95 --grad_clip 1.0` |
| 精度与损失 | `--dtype bfloat16`，`--loss_chunk_tokens 32768`（2026-12-19 实测优化：vocab 6400 满块走零同步连续切片快路径，仍保留 checkpoint） |
| 其他 | `--gradient_checkpointing off`，`--compile`，`--tail_policy drop`，`--seed 1337`，`--num_workers 4 --max_inflight 128` |
| 评测/保存/日志 | `--eval_batch_size 16 --eval_interval 250 --save_interval 500 --log_interval 1`，`--use_wandb_offline` |
| 预计时长 | 2026-12-19 `h100-03` 8×H100 15 步端到端实测中位 **1.692 s/step**（~1.24M tok/s，峰值显存 45.0 GiB/卡）→ 1,082 updates 约 **33–38 分钟**（含首步编译 ~46s、eval 与 checkpoint） |

说明：
- **不传 `--max_updates`**，让 `epochs=1` 自然按 EOF 结束；`schedule_updates=1082` 只作为学习率余弦的冻结 horizon（对齐 qwentk 方案中 `max_updates = schedule_updates` 的写法但避免提前截断尾步）。
- 单 epoch 的监督 token 量取决于新索引打包：h100-04 同代码路径在 2048 序列/step 下 epoch0 实测 541 updates、2,263,079,025 supervised tokens；折半到 1024 序列/step 即约 1,082 updates。
- 不新建模型配置；`training_contract.json` 会自动记录以上全部参数、索引/分词器哈希和代码合同。

---

## 4. 新服务器执行步骤

### 4.1 起跑前检查（全部确认后才会启动）

1. **主机/环境**：SSH 身份、8×H100 全部空闲（`nvidia-smi` 每卡 ~0 MiB 且无 compute 进程，不能只看 util 瞬时值）、`/data` 或 `/home` 可用空间 ≥ 50G。
2. **代码**：同步本地 `/Users/mac/research/MindLM` 到新服务器（例如 `/data/runke.zhong/MindLM` 或新服务器用户目录），核对 `pipeline/`、`data_process/`、`mindlm/`、`training_utils.py`、`config/mindlm_0.3b.json`、`tokenizers/mindlm_tokenizer/*`；训练容器只读挂载为 `/src`。
3. **镜像**：`zrk/mindlm-pretrain:20261127-cu130-fa4`（`sha256:a199eb7de4e36e74105a2db39928f93a2b166f9892c101582ad88e4ba54ac78c`）；确认容器内 `transformers` / `tokenizers` / `torch` 可导入。
4. **CPU 预检**（隔离 CPU 容器，`--network none --user 1002:1003`）：
   - `AutoTokenizer.from_pretrained("tokenizers/mindlm_tokenizer")` 得到 `len=6400`、bos/eos/pad=1/2/3；
   - `open_indexed_backend` 打开 pretrain/sft 索引，记录 `num_records` 与 split 计数；
   - 用 `pipeline/sampling.py` 验证全库 PCG64 排列可生成（pretrain 8,384,104 条约 0.4s）；
   - 确认 SFT `eligibility_manifest.json` 的 `index_manifest_sha256` 与新 `sft_t2t_index/manifest.json` 一致、计数符合预期；
   - 用真实样本验证 `SFTSampleRenderer.render_document` 不抛 `DataContractViolationError`（模板为 `{%- generation -%}`，`supervised_chat_template` 应判定 annotated，不 fail closed）。
5. **资源命名**：新建独立 run 目录，绝不覆盖旧 run。

### 4.2 预训练启动模板

假设新服务器代码在 `/data/runke.zhong/MindLM`、资产在 `/data/runke.zhong/mindlm-cn-indexed-20261216`、run 目录为 `/data/runke.zhong/MindLM/runs/pretrain-0.3b-cn-indexed-20261216`（按新服务器实际用户名/路径替换；数据只读挂载到 manifest 记录的容器内路径）：

```bash
RUN=/data/runke.zhong/MindLM/runs/pretrain-0.3b-cn-indexed-20261216
mkdir -p "$RUN/logs" "$RUN/wandb-cache"
# 启动脚本写入 $RUN/launch.sh（被容器执行），核心命令：
cat > "$RUN/launch.sh" <<'EOF'
#!/usr/bin/env bash
set -uo pipefail
cd /src
torchrun --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 --master_port=29500 \
  --nproc_per_node=8 --max_restarts=0 -m pipeline.cli train \
  --index_dir /indexes/pretrain_t2t_index \
  --out_dir /work \
  --model_config mindlm_0.3b \
  --tokenizer_path /src/tokenizers/mindlm_tokenizer \
  --task pretrain \
  --max_seq_len 2048 \
  --batch_size 16 \
  --accumulation_steps 8 \
  --epochs 1 \
  --schedule_updates 1082 \
  --warmup_updates 100 \
  --learning_rate 5e-4 \
  --min_lr_ratio 0.1 \
  --weight_decay 0.1 \
  --adam_beta1 0.9 --adam_beta2 0.95 \
  --grad_clip 1.0 \
  --loss_chunk_tokens 32768 \
  --dtype bfloat16 \
  --zero_stage 0 \
  --gradient_checkpointing off \
  --compile \
  --tail_policy drop \
  --num_workers 4 --max_inflight 128 \
  --eval_batch_size 16 \
  --eval_interval 250 --save_interval 500 --log_interval 1 \
  --seed 1337 \
  --use_wandb_offline \
  --wandb_project MindLM-Pretrain \
  --wandb_run_name pretrain-0.3b-cn-indexed-20261216 > /work/logs/train.log 2>&1 &
pid=$!
echo $pid > /work/logs/torchrun.pid
wait $pid
rc=$?
echo $rc > /work/logs/train.exit
exit $rc
EOF
chmod +x "$RUN/launch.sh"

docker run -d \
  --name mindlm-pretrain-0.3b-cn-indexed-20261216 \
  --restart no --gpus all --network none \
  --hostname mindlm-pretrain-0.3b-cn-indexed-20261216 \
  --add-host mindlm-pretrain-0.3b-cn-indexed-20261216:127.0.0.1 \
  --ipc host --user "$(id -u):$(id -g)" \
  --ulimit memlock=-1 --ulimit stack=67108640 \
  -e NCCL_NVLS_ENABLE=0 -e WANDB_MODE=offline \
  -e WANDB_DIR=/work/logs -e WANDB_CACHE_DIR=/work/wandb-cache \
  -e HOME=/work -e PYTHONPATH=/src -e OMP_NUM_THREADS=4 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -v /data/runke.zhong/MindLM:/src:ro \
  -v /data/runke.zhong/mindlm-cn-indexed-20261216:/indexes:ro \
  -v "$RUN":/work \
  -v /home/runke.zhong/data/pretrain_t2t.jsonl:/home/runke.zhong/data/pretrain_t2t.jsonl:ro \
  -v /home/runke.zhong/data/sft_t2t.jsonl:/home/runke.zhong/data/sft_t2t.jsonl:ro \
  -w /src \
  zrk/mindlm-pretrain:20261127-cu130-fa4 \
  bash /work/launch.sh
```

> 挂载路径以 manifest 记录的 `/home/runke.zhong/data/*.jsonl` 为准：如果新服务器原数据在别的目录，只需把宿主文件只读挂载到容器内这个路径；或者在新服务器重跑 prep 生成新索引。容器内必须能读到 `/indexes/pretrain_t2t_index/manifest.json` 里的源路径。索引资产只读挂到 `/indexes:ro`，独立运行目录 `$RUN` 读写挂到 `/work`，避免训练产物与共享索引目录混放。

### 4.3 起跑验收

- 容器 `running`、`OOMKilled=false`；8 卡利用率上升、每卡显存正常（0.3B 级别远小于 95G）。
- `logs/train.log` 出现 `update 1`（含一次性 `torch.compile` + FA4 编译约 ~46s）：loss 应在 ln(6400)≈8.76 附近（首步略高属正常），lr=0，gnorm 有限；update 2 起进入稳态（~1.69s/step、~1.24M tok/s），loss 下降、lr 按 warmup（每步 5e-6）上升，且日志 `Graph break = 0`、`Recompiling function = 0`。
- `training_contract.json` 已写入且 `world_size=8`、`vocab_size=6400`、`boundary_token_id=2`（`</s>`）等符合预期；`permutations/` 生成，记录 epoch0 排列 SHA 前缀。
- 预计 **~33–38 分钟** 完成；验收：`logs/train.exit == 0`，`global_update=1082`，`epoch_complete` checkpoint，8 卡释放。

---

## 5. 监控与恢复

- 日志：`<run>/logs/train.log`；指标：`<run>/metrics.jsonl`（每 update 一行，含 loss/rolling_loss/lr/grad_norm/supervised_tokens/step_seconds，`eval_interval` 步带 `val_loss`）；退出码：`<run>/logs/train.exit`（仅训练进程退出时写入）。
- 历史/checkpoint：`checkpoints/update_XXXXXXXX/` 每 500 步原子提交，`checkpoints/LATEST.json` 指向最新；`permutations/` 缓存 PCG64 排列。
- **防重复启动**：同一 run 目录和容器名只启动一次；续训前先核对 `train.exit`、容器状态、`LATEST.json` 与 metrics 末尾，再决定是否用 `--resume_from <checkpoint>`（完整状态恢复）或 `--resume_from <checkpoint> --weights_only`（仅权重）。
- 异常排查：否定时先查 `train.log` 尾部、`metrics.jsonl` 最后一行、`nvidia-smi`、`docker inspect ... OOMKilled`；不因 SSH 断开或容器无输出立即盲重启。
- W&B 离线目录：`<run>/logs/wandb/offline-run-*`（由 `WANDB_DIR=/work/logs` 决定）；需要上云时在宿主机用已有 `scripts/wandb_upload_remote.sh` / `wandb_follow_live.sh` 流程（容器内无网络，`WANDB_MODE=offline`）。

---

## 6. SFT 阶段（预训练成功后启动）

前置：预训练 `train.exit == 0`，最终 checkpoint 位于 `<pretrain_run>/checkpoints/update_00001082/`（`LATEST.json` 指向）。

**与预训练一致采用 `batch_size 16 × accumulation_steps 8`（全局 1,024 序列/step）**，沿用原版 SFT 配方：

| 项目 | 值 |
|---|---|
| 任务/数据 | `--task sft --index_dir /indexes/sft_t2t_index --eligibility_dir /indexes/sft_t2t_index/eligibility` |
| 初始化 | `--resume_from /pretrain_run/checkpoints/update_00001082 --weights_only`（SFT 容器需将预训练 run 目录只读挂载到 `/pretrain_run:ro`） |
| 模型/分词器 | 同预训练：`mindlm_0.3b` + `/src/tokenizers/mindlm_tokenizer` |
| Epoch / 步数 | `--epochs 2`，`--schedule_updates 9172`（1 epoch ≈ 4,586 updates @1024 seq/step；按数据 EOF 结束） |
| Warmup / LR | `--warmup_updates 100`，`--learning_rate 1e-5`，`--min_lr_ratio 0.1` |
| 其余 | `batch_size 16 --accumulation_steps 8 --max_seq_len 2048 --weight_decay 0.1 --adam_beta1 0.9 --adam_beta2 0.95 --grad_clip 1.0 --loss_chunk_tokens 32768 --dtype bfloat16 --zero_stage 0 --gradient_checkpointing off --compile --num_workers 4 --max_inflight 128 --eval_interval 250 --save_interval 500 --seed 1337 --use_wandb_offline`（注：SFT 为变长序列，启用 `--compile` 前建议先做 5 步冒烟确认无动态 shape 频繁重编译；若重编译较多则去掉 `--compile` 保留 `--gradient_checkpointing off`） |
| 预计时长 | 开启优化后预计约 **4.5–6 小时**（实测校正） |

说明：
- SFT 单 epoch 以 eligibility 冻结后的 `train=4,694,050` 条样本为准（h100-04 已验证 2,293 updates/epoch @2048 seq/step → 4,586 updates/epoch @1024 seq/step）。
- 如希望 SFT 总步数减半，可改用 `--batch_size 32 --accumulation_steps 8`（2 epochs = 4,586 updates，约 10h）；除此之外 SFT 参数与上表相同，启动前确认即可。
- SFT run 独立目录，例如 `<runs>/sft-0.3b-cn-indexed-20261216`，容器名 `mindlm-sft-0.3b-cn-indexed-20261216`，启动模板与 4.2 相同，仅替换 `--task/--index_dir/--eligibility_dir/--resume_from/--weights_only/--epochs/--schedule_updates/--learning_rate/--wandb_project/--wandb_run_name` 等参数与 run 目录。

---

## 7. 验收清单

1. 预训练：`train.exit=0`，`global_update=1082`（1 epoch），loss/val_loss 无 NaN/发散，checkpoint `update_00001082` 存在且 `LATEST.json`/`training_contract.json` 完整；8 卡释放。
2. SFT：`train.exit=0`，到达 EOF（预期 `global_update≈9172`），val_loss 收敛无异常，最终 checkpoint 可被导出脚本加载。
3. 记录：训练结束后补写实验记录文档（对照 `mindlm-0.3b-qwentk-fineweb-10bt-experiment-log-2026-12-14.md` 格式），保存 `training_contract.json`、`train.exit`、关键 metrics 与 W&B 离线目录位置。
4. 不覆盖、不重跑已完成的 h100-04 旧 run；新 run 全部使用独立目录。

---

## 8. 2026-12-19 算子与编译优化实测记录（h100-03, 8×H100 96GB）

基于 `h100-03` 实测 PyTorch Profiler 与单卡算子双基线（Eager + Inductor）验证，完成了三阶段无破坏性优化（`state_dict` 键与 HF 导出 100% 兼容）：

| 阶段 | 核心改动 | 稳态步时 | 8 卡吞吐 | 相对初版 | 单卡峰值显存 | 单步 Kernel 数 / MFU |
|---|---|---:|---:|---:|---:|---:|
| 初版基线 | `GC=all`, `16×8`, chunk 1024 | 4.90 s | 428k tok/s | 1.00× | 14.7 GiB | 56,222 / 12.5% |
| 阶段 1A | `GC=off`, chunk 8192 + 训练循环去同步（`_foreach_mul_`/`_foreach_norm`、延迟 `.item()`、字节级 batch hash、`pin_memory`） | 3.385 s | 620k tok/s | 1.45× | 62.5 GiB | — / 18.1% |
| 阶段 1C | `+ --compile`（初版含 41 处 CUTLASS 断图 / 136 次重编译 / 复数 RoPE 回退） | 2.105 s | 996k tok/s | 2.33× | 40.0 GiB | — / 29.0% |
| 阶段 2 | 实数 `(cos, sin)` RoPE + FA4 `@torch.compiler.disable` + BF16 输出契约 `RMSNorm` | 1.819 s | 1,153k tok/s | 2.69× | 43.5 GiB | 20,207 / 33.6% |
| **阶段 3（终版）** | **FA4 `@torch.library.custom_op` 全图封装 + BF16 残差流 + `masked_lm_head_loss` 全监督零同步快路径 + `chunk=32768`** | **1.692 s**（15 步中位） | **1,239k tok/s** | **2.90×** | **45.0 GiB**（含 eval/save） | **18,096 / 36.2%** |

关键工程结论：
- **为什么不引入手写 Triton custom-op 替换 RoPE / RMSNorm**：经 `kernel-optim` 在目标镜像（PyTorch 2.13 + Triton 3.7.1）与 H100 GPU 0 上做严格双基线对照，在修复复数 RoPE 与 RMSNorm FP32 隐式提升后，Inductor 生成代码在非 CUDA Graph 普通调用下均快于手写 Triton custom-op（RoPE `0.230ms` vs `0.268–0.398ms`；RMSNorm `0.249ms` vs `0.282ms`；Add+RMSNorm `0.310ms` vs `0.326ms`），因此采用原生编译器友好写法直接交给 Inductor，零维护成本且收益最大。
- **端到端验证**：15-step 验收（`runs/probe-stage3-e2e-verify15-20261219`）`train.exit=0`，`Graph break=0`、`Recompiling function=0`，Update 1–15 loss 平滑下降（`8.9468→7.8084`），Update 10 `val_loss=7.9770`，`weights.pt` 291 键无 `_orig_mod.` 前缀，`scripts/export_model.py` 导出复载通过。
