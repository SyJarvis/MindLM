# MindLM-7B-A1B (Qwen3 Tokenizer) FineWeb-Edu 10BT 训练计划

> 创建日期：2026-12-19（补录并定稿 2026-12-15 预训练方案与后续阶段规划）\
> 服务器：`h100-03`（`reexen-h100-03`，8× NVIDIA H100 96GB）\
> 运行目录：`/data/runke.zhong/MindLM/runs/pretrain-7b-a1b-qwentk-10bt-20261215`\
> 容器名称：`mindlm-pretrain-7b-a1b-qwentk-10bt-20261215`\
> 关联产出记录：[mindlm-7b-a1b-qwentk-fineweb-10bt-experiment-log-2026-12-15.md](./mindlm-7b-a1b-qwentk-fineweb-10bt-experiment-log-2026-12-15.md)\
> 关联 0.3B 对照方案：[mindlm-0.3b-qwentk-fineweb-10bt-pretrain-plan-2026-12-14.md](./mindlm-0.3b-qwentk-fineweb-10bt-pretrain-plan-2026-12-14.md)\
> 关联数据文档：[fineweb-edu-100bt-indexed.md](../datasets/fineweb-edu-100bt-indexed.md)

---

## 1. 训练目标与设计背景

1. **与 `0.3b-qwentk` 同口径对比 MoE + Linear Attention 架构收益**：在完全相同的离线索引数据（`FineWeb-Edu 100BT`）、相同词表（`Qwen3 Tokenizer`，`vocab=151,669`）、相同上下文长度（`max_seq_len=2048`）、相同随机种子（`seed=1337`）与相同 token 预算（`~10.00B` tokens）下，对 `MindLM-7B-A1B`（`7.01B` 总参 / `1.06B` 激活参，18 层线性注意力 + 6 层全注意力 + 128-expert Top-8 MoE）执行从零预训练，直接量化相对稠密基线 `mindlm_0.3b_qwentk`（`460M` 总参 / `315M` 非嵌入）的损失下降与下游压缩率增益。
2. **验证新 `pipeline/` 索引化管线在大模型 + ZeRO-1 下的稳定性**：相比 2026-12-03 历史 `r03`（旧流式 JSONL、`seq=4096`、`~7k tok/s`），切入 `MegatronIndexedBackend` 全库 PCG64 全局 shuffle、`ZeRO-1` 按 rank 分片保存优化器状态，并修复 ZeRO-1 下 DDP `no_sync` 导致的梯度缓存重复问题。
3. **形成可复用的 7B-A1B 英文预训练底座与后续路线**：Phase 1（10B 英文预训练）完成后，基于统一评测（`UncheatableEval-2026-10`）结果决定 Phase 2 走向（继续预训练扩预算 / 延上下文 / 混入中文与代码语料后再接 SFT）。

---

## 2. 模型配置（`mindlm_7b_a1b_qwentk`）

配置文件：[config/mindlm_7b_a1b_qwentk.json](../../config/mindlm_7b_a1b_qwentk.json)（已注册至 [mindlm/config.py](../../mindlm/config.py)，提交 `86886b4`）。相较原 [config/mindlm_7b_a1b.json](../../config/mindlm_7b_a1b.json)，仅修改 `model_name`（`MindLM-7B-A1B-QwenTK`）与 `max_seq_len`（`4096 → 2048`，对齐 `0.3b-qwentk` 10BT 对照）。

| 参数项 | 值 | 说明 |
|---|---:|---|
| `dim` | `2048` | 隐藏维度 |
| `n_layers` | `24` | 混合注意力：18 层 `linear_attention`（`fla` gated delta rule，8 heads，chunk 64，conv 4）+ 6 层全 `attention`（每 4 层 1 层，GQA 16/4 heads，`flash_attn_4`） |
| `use_moe` / `moe_layer_freq` | `true` / `1` | 全部 24 层均为 MoE（`first_k_dense_replace=0`） |
| `n_routed_experts` / `num_experts_per_tok` | `128` / `8` | Top-8 Softmax 路由（`norm_topk_prob=true`，`router_dtype=float32`，`drop_tokens=false`） |
| `moe_intermediate_size` | `336` | 单个 routed expert SwiGLU 中间维 |
| `n_shared_experts` / `shared_expert_intermediate_size` | `1` / `672` | 每层 1 个常驻 shared expert |
| `aux_loss_alpha` / `seq_aux` | `0.001` / `true` | 序列级负载均衡辅助损失（`aux_loss_mode=token_weighted`） |
| `vocab_size` | `151,669` | Qwen3 tokenizer（`tokenizers/qwen3_tokenizer`，权重绑定） |
| `max_seq_len` | `2048` | Phase 1 预训练上下文长度 |
| `norm_eps` | `1e-6` | RMSNorm epsilon |
| `gradient_checkpointing` | `all` | 全层激活重计算 |
| **总参数量** | **`7,010,357,536` (`7.01B`)** | `tok_embeddings` 与 `output` 权重绑定 |
| Embedding 参数（权重绑定） | `310,618,112` (`310.62M`) | 占总参数 `4.43%` |
| 非 Embedding 参数 | `6,699,739,424` (`6.70B`) | 其中 routed experts `6,341,787,648` (`6.34B`)、shared experts `99,090,432` (`99.09M`) |
| **单 Token 激活参数（含 Embedding）** | **`1,064,931,616` (`1.06B`)** | Top-8/128 路由专家 + 共享专家 + 注意力 + Norm + Embedding |
| **单 Token 激活参数（非 Embedding）** | **`754,313,504` (`754.31M`)** | 约为 `mindlm_0.3b_qwentk` 非嵌入主干（`314.64M`）的 `2.40×` |

---

## 3. 数据与全局 Shuffle 方案

- **数据源**：`h100-03` `/data/runke.zhong/fineweb-edu-indexed/packed`（容器只读挂载为 `/data/fineweb`）
  - 格式：`mindlm_indexed_pretrain_v1`（小端 `int32` `.bin` + Megatron `MMIDIDX` v1 `.idx` + `fineweb100bt_meta.json`，`meta_sha256: 3ba29891e08b130e…`）
  - 训练集：`96,788,658` 篇文档、`99,153,872,577` tokens（`~99.15B`，`bin_sha256: 24cfef5e02d81cf1…`）
  - 验证集：从 `482,028` 篇 `heldout` 文档（`bin_sha256: 9c70a77405d9933f…`）中固定取前 `1,024` 篇用于周期性 `val_loss` 评测（本次实际有效监督 token 为 `1,008,719`）
- **边界与打包**：
  - `MegatronIndexedBackend` 在读取每篇文档时剥离尾部单个存储边界符 `<|endoftext|>`（`151643`），由 `OverlapStreamPacker` 统一拼接并切分为 `max_seq_len=2048` 连续序列。
- **全局 Shuffle**：
  - 对全部 `96,788,658` 篇训练文档执行确定性 PCG64 无放回全局排列（`seed=1337`，落盘于 `permutations/perm_global_seed1337_epoch0_6e157c76dea13704.npy`，`774,309,392 B`）。
  - Phase 1 消费约 `10.00B` tokens，仅占全库 `~10.08%`，单遍无重复。

---

## 4. Phase 1 预训练超参与预算（已执行并完成）

| 项目 | 设置 | 说明 |
|---|---|---|
| 分布式策略 | 8×H100 DDP + **ZeRO-1** (`zero_stage=1`) | `NCCL_NVLS_ENABLE=0`、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| 精度 | `bfloat16` autocast + FP32 master | `loss_chunk_tokens=512` 分块交叉熵，`gradient_checkpointing=all` |
| 全局 Batch Size | **`2,048` 序列 (`256 × 8`)** | 单卡 `batch_size=16 × accumulation_steps=16` |
| Tokens / Update | **`4,194,304` (`~4.19M`)** | `2,048 × 2,048`（相对 `0.3b-qwentk` 扩大 `2×`，降低通信与 MoE 调度占比） |
| 总更新步数 | **`2,384` updates** | `max_updates = schedule_updates = 2384`，总计 **`9,999,220,736` tokens (`~10.00B`)** |
| Warmup | `100` updates | 线性预热（占总步数 `4.19%`） |
| 学习率调度 | Cosine `5e-4 → 5e-5` | `min_lr_ratio=0.1` |
| 优化器 | `AdamW(betas=(0.9, 0.95))` | `weight_decay=0.1`，`grad_clip=1.0` |
| 数据预取 | `num_workers=4`, `max_inflight=32` | 有序并发预取 |
| 评测 / 保存 / 日志 | `eval=250` (`eval_batch_size=8`), `save=500`, `log=1` | 原子提交 checkpoint（优化器按 rank 分片）；`--use_wandb_offline` |

### 启动前针对 7B + ZeRO-1 完成的工程改动
- `7c5d1fc`：`fix(pipeline): align CUDA fused AdamW step tensors on resume`（修复 fused AdamW 续训时 step tensor 设备对齐问题）
- `9064480`：`feat(pipeline): shard ZeRO-1 optimizer checkpoints per rank`（优化器状态改为 8 个 `optim_rank0000..0007.pt` 独立落盘，避免单 rank 内存/IO 瓶颈）
- `86886b4`：`feat(config): add mindlm_7b_a1b_qwentk model config`（新增并注册 `mindlm_7b_a1b_qwentk`）
- `6b15509`：`fix(pipeline): disable DDP no_sync under ZeRO-1 to avoid duplicate grad buffers`（ZeRO-1 模式下禁用 DDP `no_sync`，消除重复梯度缓冲导致的显存膨胀）

### Phase 1 实际启动命令（`h100-03`）
```bash
docker run -d \
  --name mindlm-pretrain-7b-a1b-qwentk-10bt-20261215 \
  --restart no --gpus all --network none \
  --hostname mindlm-pretrain-7b-a1b-qwentk-10bt-20261215 \
  --ipc host --user 1002:1003 \
  -e NCCL_NVLS_ENABLE=0 -e WANDB_MODE=offline \
  -e WANDB_DIR=/work/logs -e WANDB_CACHE_DIR=/work/wandb-cache \
  -e HOME=/work/cache -e PYTHONPATH=/src -e OMP_NUM_THREADS=4 \
  -e TOKENIZERS_PARALLELISM=false -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -v /data/runke.zhong/MindLM:/src:ro \
  -v /data/runke.zhong/fineweb-edu-indexed/packed:/data/fineweb:ro \
  -v /data/runke.zhong/MindLM/runs/pretrain-7b-a1b-qwentk-10bt-20261215:/work \
  -w /src \
  zrk/mindlm-pretrain:20261127-cu130-fa4 \
  bash -c 'set -o pipefail; torchrun --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 --master_port=29500 --nproc_per_node=8 --max_restarts=0 -m pipeline.cli train --index_dir /data/fineweb --out_dir /work --model_config mindlm_7b_a1b_qwentk --tokenizer_path /src/tokenizers/qwen3_tokenizer --task pretrain --max_seq_len 2048 --batch_size 16 --accumulation_steps 16 --eval_batch_size 8 --epochs 1 --max_updates 2384 --schedule_updates 2384 --warmup_updates 100 --learning_rate 5e-4 --min_lr_ratio 0.1 --weight_decay 0.1 --adam_beta1 0.9 --adam_beta2 0.95 --grad_clip 1.0 --loss_chunk_tokens 512 --dtype bfloat16 --zero_stage 1 --gradient_checkpointing all --num_workers 4 --max_inflight 32 --eval_interval 250 --save_interval 500 --log_interval 1 --seed 1337 --use_wandb_offline --wandb_project MindLM-Pretrain --wandb_run_name pretrain-7b-a1b-qwentk-10bt-20261215 > /work/logs/train.log 2>&1 & pid=$!; echo $pid > /work/logs/torchrun.pid; wait $pid; rc=$?; echo $rc > /work/logs/train.exit; exit $rc'
```

### Phase 1 完成验收标准（均已通过）
1. `logs/train.exit == 0`、`ExitCode == 0`、`OOMKilled == false`，且完整走到 `global_update=2384`（`stopped_by_max_updates=true`）；
2. `metrics.jsonl` 连续无缺失、无 NaN/Inf、`dummy_microbatches == 0`；
3. `val_loss` 全程单调收敛，且明显优于同预算 `mindlm_0.3b_qwentk`（`2.9115`）；
4. 最终原子 checkpoint `checkpoints/update_00002384` 提交完整（`COMMIT_MANIFEST.json` + `checksums.json` + `LATEST.json`），8 卡全部释放至 `0 MiB / 0%`。

---

## 5. 后续阶段规划（待确认与执行）

Phase 1 已于 `2026-12-19 07:37 CST` 正常收官，当前 `h100-03` 8×H100 空闲。建议按以下顺序推进后续阶段：

### 阶段 A：HF 导出与统一口径基线评测（P0，建议立即执行）
1. **HF 导出与等价校验**：
   - 将 `/data/runke.zhong/MindLM/runs/pretrain-7b-a1b-qwentk-10bt-20261215/checkpoints/update_00002384/weights.pt` 导出为 HuggingFace safetensors 目录（附带 `modeling_mindlm.py`、`config.json` 与 `qwen3_tokenizer`），做单样本 logits / top-5 / greedy 续写一致性核验。
2. **UncheatableEval-2026-10 评测（与 `0.3b-qwentk` 严格同口径）**：
   - 沿用 [0.3b-qwentk-10bt-scaling-baseline-comparison.md](../experiments/0.3b-qwentk-10bt-scaling-baseline-comparison.md) 相同冻结数据集与参数（`chunk_size=2047`、`batch_size=1`、`bf16`、`bos_mode` dev 扫描），直接对比 `7b-a1b-qwentk @ 10B` 与 `0.3b-qwentk @ 10B`（基线 `bpb=2.7082`）在英文新闻/百科/学术/数学/代码上的分域 `bpb` 收益。
3. **末步补充验证与定性抽查**：
   - Phase 1 最后一次周期验证在 `update 2250`（`val_loss=2.6200`），`update 2384` 未触发整除 eval；可在评测脚本顺手补测 `update_00002384` 在同一 1,024 篇 heldout 上的 `val_loss` 及英文续写抽样，同时检查各层 MoE 路由负载均衡情况。

### 阶段 B：吞吐优化与后续训练路线（P1，视阶段 A 结果定案）
Phase 1 稳态吞吐约 `32.2k tok/s`（`~130s/update`，10B 耗时 `~86.2h`），在扩大 token 预算前应先消除已知瓶颈，再决定训练方向：

- **工程加速前置项**（参考 [wiki/mindlm-7b-1a/pretrain/README.md](../../wiki/mindlm-7b-1a/pretrain/README.md) 与本次日志观察）：
  1. 本次 `train.log` 确认 DDP `find_unused_parameters=True` 未发现未使用参数，可先经短步验证评估关闭该选项以消除每步额外 autograd 图遍历开销；
  2. 接入/验证 MoE grouped GEMM / Triton dispatch 优化（`wiki/ops/moe_and_grouped_expert/`），将 7B-A1B 的 10B 耗时从 ~3.6 天压低后再扩训更大预算。
- **可选训练路线（待用户拍板）**：
  - **路线 1：FineWeb-Edu 继续预训练（英文能力 / Scaling 探索）**
    - 当前仅消费 `99.15B` 中的 `10.0B`（`10.1%`），`7.01B` 总参 / `1.06B` 激活参在 `10B` 远未过训（`val_loss` 至 step 2250 仍持续下降）。
    - 可基于 `update_00002384` 续训至 `30B–50B`（或改 WSD 调度）并在末期做 `2048 → 4096` 上下文扩展。
  - **路线 2：中英混合继续预训练 → SFT（通用对话 / 工具调用落地）**
    - 本次 Phase 1 语料为纯英文 FineWeb-Edu，**不建议直接拿当前权重做中文 SFT**；如需面向中文对话/工具调用，应先混入中文与代码语料进行一段继续预训练，再按 `pipeline/` 索引化 SFT 流程接续微调。

### 阶段 C：存储与运维清理（可选）
- 本次 5 个中间 checkpoint 共占用约 `420.7 GB`（每份 `84.14 GB`，其中 `optim_rank0000..0007.pt` 占 `56.09 GB`、`weights.pt` 占 `28.05 GB`）；目前 `h100-03` `/data` 剩余 `2.2 TB`（67%），暂不紧迫；确认无需从 `500/1000/1500/2000` 续训后，可只保留 `update_00002384` 全量及中间步 `weights.pt`（可回收约 `224 GB`）。
- 宿主机 `h100-03` 上仍有 2026-12-14 旧 0.3B run `1e9xwn9d` 的 `follow-live.sh`（PID `1845972`）空转，确认无用后可按常规流程停止。
