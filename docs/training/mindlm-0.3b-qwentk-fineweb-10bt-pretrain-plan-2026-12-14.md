# MindLM-0.3B (Qwen3 Tokenizer) FineWeb-Edu 10BT 预训练方案

> 日期：2026-12-14  
> 服务器：`h100-03`（`reexen-h100-03`，8× NVIDIA H100 96GB）  
> 运行目录：`/data/runke.zhong/MindLM/runs/pretrain-0.3b-qwentk-10bt-20261214`  
> 容器名称：`mindlm-pretrain-0.3b-qwentk-10bt-20261214`  
> 关联数据文档：[fineweb-edu-100bt-indexed.md](../datasets/fineweb-edu-100bt-indexed.md)

---

## 1. 训练目标与设计背景

1. **统一词表到 Qwen3 Tokenizer**：基于原 `MindLM-0.3B`（32 层标准 Attention 主干）新建配置 [mindlm_0.3b_qwentk.json](../../config/mindlm_0.3b_qwentk.json)，将 `vocab_size` 从 `6,400` 切换为 `151,669`，与 `FineWeb-Edu 100BT` 离线预分词数据及 `7B-A1B` 词表体系对齐。
2. **接入全库全局 Shuffle 管线**：使用 `pipeline/` 索引化训练框架及新增的 `MegatronIndexedBackend` 直接读取 `mindlm_indexed_pretrain_v1`（`.bin/.idx`），对全部 `96,788,658` 篇文档做确定性 PCG64 无放回全局排列，避免旧流式管线局部窗口打乱导致的分布漂移。
3. **10B Tokens 预算验证**：在 8×H100 上消费约 `10.0B` tokens（单卡 128 序列 × 8 卡 = 1,024 序列/step），验证大词表 0.46B 模型的预训练收敛质量与吞吐，为后续中文/混合语料预训练或 SFT 建立可控基线。

---

## 2. 模型配置（`mindlm_0.3b_qwentk`）

配置文件：[config/mindlm_0.3b_qwentk.json](../../config/mindlm_0.3b_qwentk.json)（已注册至 [mindlm/config.py](../../mindlm/config.py)）。

| 参数项 | 值 | 说明 |
|---|---:|---|
| `dim` | `960` | 隐藏维度 |
| `n_layers` | `32` | 全标准 Attention（无线性注意力 / MoE） |
| `n_heads` / `n_kv_heads` | `15` / `5` | GQA（`head_dim=64`） |
| `hidden_dim` | `2560` | SwiGLU 中间层维度 |
| `vocab_size` | `151,669` | Qwen3 tokenizer（`tokenizers/qwen3_tokenizer`） |
| `max_seq_len` | `2048` | 训练上下文长度 |
| `norm_eps` | `1e-5` | RMSNorm epsilon |
| `attention_backend` | `flash_attn_4` | H100 FA4 算子 |
| `gradient_checkpointing` | `all` | 全层激活重计算 |
| **总参数量** | **`460,237,440` (`460.24M`)** | 较原 0.3B (`320.78M`) 增加 `+139.46M` (`+43.47%`) |
| Embedding 参数（权重绑定） | `145,602,240` (`145.60M`) | 占总参数 `31.64%`（`tok_embeddings` 与 `output` 共享） |
| 非 Embedding 主干参数 | `314,635,200` (`314.64M`) | 占总参数 `68.36%`，与原 `mindlm_0.3b` 完全一致 |

---

## 3. 数据与全局 Shuffle 方案

- **数据源**：`h100-03` `/data/runke.zhong/fineweb-edu-indexed/packed`（容器只读挂载为 `/data/fineweb`）
  - 格式：`mindlm_indexed_pretrain_v1`（小端 `int32` `.bin` + Megatron `MMIDIDX` v1 `.idx` + `fineweb100bt_meta.json`）
  - 训练集：`96,788,658` 篇文档、`99,153,872,577` tokens（`~99.15B`）
  - 验证集：从 `482,028` 篇 `heldout` 文档中固定取前 `1,024` 篇用于周期性 `val_loss` 评测
- **读取与边界处理**（[pipeline/token_store.py](../../pipeline/token_store.py) `MegatronIndexedBackend`）：
  - 启动时强制校验 `len(tokenizer) == 151669` 及 `.bin`/`.idx` 字节数与文档数一致性。
  - 使用 `mmap` + 线程安全 `os.pread` 零拷贝随机读；读取每篇文档时自动剥离存储尾部单个 `<|endoftext|>`（`151643`），交由 `OverlapStreamPacker` 统一追加边界符，避免双 EOS。
- **全局 Shuffle**：
  - 由 [pipeline/sampling.py](../../pipeline/sampling.py) 的 `generate_epoch_permutation()` 对全部 `96,788,658` 篇文档执行确定性 **PCG64 全库无放回随机排列**（`seed=1337`，epoch 0 排列 SHA-256 前缀 `ebd9af5887f3c20d`，实测耗时 `5.41s`，落盘于 `permutations/`）。
  - 8 卡通过 `rank_ids = sequence[rank::world_size]` 取互不重叠分片。

---

## 4. 训练超参与预算

| 项目 | 设置 | 说明 |
|---|---|---|
| 分布式策略 | 8×H100 DDP (`zero_stage=0`) | `NCCL_NVLS_ENABLE=0` |
| 精度 | `bfloat16` autocast + FP32 master | `loss_chunk_tokens=1024` 分块交叉熵 |
| 全局 Batch Size | **`1,024` 序列 (`128 × 8`)** | 单卡 `batch_size=16 × accumulation_steps=8` |
| Tokens / Update | **`2,097,152` (`~2.10M`)** | `1,024 × 2,048` |
| 总更新步数 | **`4,768` updates** | `max_updates = schedule_updates = 4768`，合计 **`~10.00B` tokens** |
| Warmup | `100` updates | 线性预热（约 `2.1%` 总步数） |
| 学习率调度 | Cosine `5e-4 → 5e-5` | `min_lr_ratio=0.1` |
| 优化器 | **`AdamW(betas=(0.9, 0.95))`** | `weight_decay=0.1`（bias/1D 参数豁免），`grad_clip=1.0` |
| 数据预取 | `num_workers=4`, `max_inflight=32` | 有序并发预取 |
| 评测 / 保存 / 日志 | `eval=250`, `save=500`, `log=1` | 原子提交 checkpoint；`--use_wandb_offline` |

> **为什么选 `128×8` 而非 `256×8`**：在 `max_seq_len=2048` 下，`128×8` 对应 `2.10M tok/step`、`4,768` 次参数更新，搭配 `lr=5e-4` 更接近 0.46B / 10B 规模的样本效率甜点区；`256×8`（`4.19M tok/step`）总更新步数会减半至 `~2,384` 步。

---

## 5. 执行与验证记录

### 5.1 起跑前预检（2026-12-14 10:48 CST）
- 8×H100 全空（`0 MiB / 0%`，无计算进程），`/data` 可用 `2.7 TB`。
- 容器内执行 [test_megatron_indexed_backend.py](../../tests/test_megatron_indexed_backend.py)：`4/4` 通过。
- 真实打开 `/data/fineweb`（`96,788,658` train / `1,024` val）并校验首篇解码文本及全库 PCG64 shuffle（`5.41s`）通过。

### 5.2 正式启动命令
```bash
docker run -d \
  --name mindlm-pretrain-0.3b-qwentk-10bt-20261214 \
  --restart no --gpus all --network none \
  --hostname mindlm-pretrain-0.3b-qwentk-10bt-20261214 \
  --add-host mindlm-pretrain-0.3b-qwentk-10bt-20261214:127.0.0.1 \
  --ipc host --user "$(id -u):$(id -g)" \
  --ulimit memlock=-1 --ulimit stack=67108640 \
  -e NCCL_NVLS_ENABLE=0 -e WANDB_MODE=offline \
  -e WANDB_DIR=/work/logs -e WANDB_CACHE_DIR=/work/wandb-cache \
  -e HOME=/work -e PYTHONPATH=/src -e OMP_NUM_THREADS=4 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -v /data/runke.zhong/MindLM:/src:ro \
  -v /data/runke.zhong/fineweb-edu-indexed/packed:/data/fineweb:ro \
  -v /data/runke.zhong/MindLM/runs/pretrain-0.3b-qwentk-10bt-20261214:/work \
  -w /src \
  zrk/mindlm-pretrain:20261127-cu130-fa4 \
  bash -c 'set -o pipefail; torchrun --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 --master_port=29500 --nproc_per_node=8 --max_restarts=0 -m pipeline.cli train --index_dir /data/fineweb --out_dir /work --model_config mindlm_0.3b_qwentk --tokenizer_path /src/tokenizers/qwen3_tokenizer --task pretrain --max_seq_len 2048 --batch_size 16 --accumulation_steps 8 --eval_batch_size 16 --epochs 1 --max_updates 4768 --schedule_updates 4768 --warmup_updates 100 --learning_rate 5e-4 --min_lr_ratio 0.1 --weight_decay 0.1 --adam_beta1 0.9 --adam_beta2 0.95 --grad_clip 1.0 --loss_chunk_tokens 1024 --dtype bfloat16 --gradient_checkpointing all --num_workers 4 --max_inflight 32 --eval_interval 250 --save_interval 500 --log_interval 1 --seed 1337 --use_wandb_offline --wandb_project MindLM-Pretrain --wandb_run_name pretrain-0.3b-qwentk-10bt-20261214 > /work/logs/train.log 2>&1 & pid=$!; echo $pid > /work/logs/torchrun.pid; wait $pid; rc=$?; echo $rc > /work/logs/train.exit; exit $rc'
```

### 5.3 起跑验收实测（2026-12-14 10:50 CST）
- **容器与 GPU**：`running`、`OOMKilled=false`；8×H100 利用率 `100%`，每卡显存 `19,153 MiB / 95,830 MiB`。
- **前 3 步指标**：
  - `update 1`：`loss=12.1174`（$\ln(151669) \approx 11.93$）、`lr=0.000e+00`、`gnorm=14.841`、`tok=2,097,152`
  - `update 2`：`loss=12.1114`、`lr=5.000e-06`、`gnorm=14.569`、`237.3k tok/s`（`8.84s/step`）
  - `update 3`：`loss=11.8066`、`lr=1.000e-05`、`gnorm=14.964`、`228.2k tok/s`（`9.19s/step`）
- **预计时长**：按 `~9.0s/step` 计，完成 4,768 updates（10B tokens）预计约 **12 小时**。

---

## 6. 监控、恢复与后续验收

- **日志与退出码**：
  - `/data/runke.zhong/MindLM/runs/pretrain-0.3b-qwentk-10bt-20261214/logs/train.log`
  - `/data/runke.zhong/MindLM/runs/pretrain-0.3b-qwentk-10bt-20261214/metrics.jsonl`
  - `/data/runke.zhong/MindLM/runs/pretrain-0.3b-qwentk-10bt-20261214/logs/train.exit`（仅训练进程退出时写入）
- **W&B 离线可视化**（Run ID `1e9xwn9d`）：
  ```bash
  cd /Users/mac/research/wandb-viewer && \
  python3 sync_and_serve.py h100-03 \
    /data/runke.zhong/MindLM/runs/pretrain-0.3b-qwentk-10bt-20261214/wandb \
    --local-dir /tmp/wb-mirror-03b --port 8766 --resync 30 --upload-dir /tmp/wb-uploads
  ```
- **断点恢复**：每 500 步原子提交 checkpoint 并更新 `checkpoints/LATEST.json`，中断后核查 `logs/train.exit` 与最新 checkpoint，确认无同容器运行后再使用 `--resume_from` 严格按同 `training_contract.json` 续训，不得重复盲启。
- **完成验收项**：
  1. `logs/train.exit == 0` 且到达 `update 4768`（`~10.0B` tokens）；
  2. `train_loss` 与 `val_loss` 全程无 NaN/发散；
  3. 8 卡释放至 `0 MiB / 0%`；
  4. 对最终 checkpoint 做文本续写/PPL 抽查并按需导出 HF safetensors。
