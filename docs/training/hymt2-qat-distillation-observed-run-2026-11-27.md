# Hy-MT2 QAT / 蒸馏任务：观测快照（2026-11-27）

> 本文仅记录 2026-11-27 17:11 CST 在 `h100-03` 取得的现场快照及其命令行信息。它是瞬时观测，不代表当前状态；未检查任务代码或远端文件。

## 已观测事实

- 主机：`reexen-h100-03`；任务所有者：`BOPENG`。
- 共有 8 张 H100 GPU，每张显存约 77.9–78.5 GiB。
- 快照时 GPU 0–5、7 利用率为 100%；GPU 6 利用率为 0%，但显存同样被占用。
- 进程 PID 为 `572922`–`572929`，父进程 PID `572903`；启动时间为 17:10:43。
- 命令参数中给出的 teacher 源文件为 `model/Hy-MT2-1.8B-1.25Bit.gguf`，学生检查点路径为 `output/hymt2-v1-exact`。这些只是参数中出现的路径/文件名，不足以确认模型架构或文件内容。
- 曾尝试只读列出 `/home/BOPENG/work/angelslim-hymt2-sherry-20261127/...` 下的文件，但收到 `Permission denied`；未尝试绕过权限。

## 启动命令

```bash
/home/BOPENG/work/angelslim-hymt2-sherry-20261127/qat-v1/cuda-env/bin/python -u qat-v1/mfu-20261127/joint-b360-short-fa2-gateup-stride-recheck/qat_hymt2.py --ddp --student output/hymt2-v1-exact --teacher teacher --teacher-hidden-cache qat-v1/mfu-20261127/dev4608-b360-pool-capacity/targets --source-gguf model/Hy-MT2-1.8B-1.25Bit.gguf --train qat-v1/mfu-20261127/capacity-dev4608/train.jsonl --validation qat-v1/data/validation.jsonl --context 256 --threads 4 --bucket-cap-mib 25 --fused-materialization --fused-distillation --fused-swiglu --packed-projections --fused-rmsnorm --aligned-vocab --packed-teacher-gateup --fused-adamw-clip --rotary-mode rotary_norm --packed-sequences --norm-projection --fused-residual --streaming-adamw --fold-rotary-k --reuse-teacher-logits --length-bucket-batches 0 --schedule-updates 144 --warmup-updates 0 --peak-gate 0.75 --record-step-performance --shard-plan qat-v1/mfu-20261127/joint-b360-short-fa2-gateup-stride-recheck/ddp-buckets-b240-h100.json --prefetch-shard-teacher --overlap-next-gpu-check --packed-qkv-gradient --distillation-tile-order both --direct-vocab-gradient --publish-prefix-layers 2 --publish-effective-weights --shard-effective-masters --grouped-owner-materialization --overlap-guard-poll-with-update --adaptive-gpu-cooldown --gpu-cooldown-poll-ms 30 --gpu-cooldown-scope startup --reuse-mlp-activations gate-up --streamed-student-rows 4096 --rebuild-projection-normalized qkv --short-attention-vjp --overlap-gate-up-dw --expected-allocator-backend cudaMallocAsync --batch-size 360 --cache-train-batches 8 --nsys-step 8 --nsys-rank 6 --stop-after 9 --report qat-v1/mfu-20261127/joint-b360-short-nsys-rank6/train.json
```

## 可作出的有限判断

从命令参数看，这是一个使用 `--ddp` 的任务，并指定了 student、teacher、teacher hidden cache、teacher logits 复用及蒸馏/融合相关选项。命令同时提供了训练、验证路径及多项优化参数。此处仅描述参数表面含义，不据此推断具体实现。

## 未核实事项

未检查实现代码、配置文件、数据内容或检查点。因而不能确认损失函数、量化格式或算法、优化器的具体行为、数据集内容与切分、teacher/student 架构，也不能确认任务最终是否完成。文件名中的 `1.25Bit` 不构成对实际量化格式或算法的验证。

## 后续核实清单（由所有者提供）

- [ ] 提供有权限访问的任务源码及相关配置/分片计划。
- [ ] 提供训练与验证数据的说明（必要时提供可安全查看的样本/清单）。
- [ ] 提供 teacher、student 检查点元数据，以及 hidden/logit cache 的说明。
- [ ] 提供任务结束状态和报告，以核对实际训练步数及结果。
