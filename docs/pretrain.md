# MindLM 预训练

当前训练入口为 [`pretrain.py`](../pretrain.py)。模型代码位于 [`mindlm/`](../mindlm/)，结构继续采用 16 层、dim 768、12 层 GDN 与 4 层标准注意力、4096 上下文。

## 数据与 tokenizer

预训练源为 H100 上的 `/home/runke/MiniDLLM/data/pretrain_t2t.jsonl`。命令必须在能访问该文件的机器运行；`--input_jsonl` 或 `--data_path` 也可以指定本地副本。

预训练和离线打包默认使用仓库内的 `tokenizers/qwen3_tokenizer`；当前 SFT 默认入口尚未迁移，需另行核验，不得混用。`build_model_config` 根据 `len(tokenizer)` 和特殊 token ID 构建配置，覆盖 JSON 的历史词表值。Qwen 文档边界默认采用声明为特殊 token 的 `<|endoftext|>`；模型/聊天 EOS 保留 tokenizer 定义的 `<|im_end|>`，两者用途不同，不改写 tokenizer 文件。特殊 token ID 从 tokenizer 读取，不硬编码。显式传 `--boundary_token` 可覆盖边界；旧 tokenizer 可通过 `--tokenizer_path` 显式选择，默认回退到其 EOS。

更换 tokenizer 必须重新分词；旧 bin 和 6,400 词表权重不能直接用于新词表完整续训。原 0.3B 主干在新词表下参数量会增加，序列长度仍由模型配置决定，不继承 tokenizer 的上下文上限。

JSONL 每行保存一个对象，`text` 是必需的字符串字段，`source` 可选。2026-11-27 对 H100（SSH 别名 `h100-04`）源文件抽样的前 128 行均只包含 `text`；这不是全量语料审计。离线与在线模式共用 [`data_process/pretrain_stream.py`](../data_process/pretrain_stream.py)，数据参数相同时产生相同的 packed record：

1. 按规范化文本的前缀分组哈希，将同组文档分入同一 train 或 heldout split。
2. 各 split 分别累计固定大小的文档窗口，按 seed 派生的全文哈希排序后 tokenize，避免将全量语料载入内存。
3. 正文使用 `add_special_tokens=False` 编码；文末尚无文档边界时追加所选边界 token（Qwen 默认 `<|endoftext|>`），避免重复添加。
4. 每个 split 独立打包成 `max_seq_len + 1` 个 token 的 record。默认每条 4097 个 token，前 4096 个为输入，右移一位为监督目标。
5. 长文可以跨多个 record；不为短文单独 padding。最后不足一个完整 record 的尾部丢弃，并记录统计。

默认数据参数：

| 参数 | 默认值 |
|---|---:|
| `max_seq_len` | 4096 |
| `seed` | 1337 |
| `heldout_ppm` | 5000（约 0.5%） |
| `prefix_chars` | 30 |
| `shuffle_window` | 1024 |

前缀分组用于隔离 train/heldout，不等同于全文去重。不同 tokenizer、切分参数或数据内容应使用不同输出目录，并重新生成训练合同。

同参数下两条数据通路生成的 token record 相同。离线训练会按 epoch 再打乱 record；在线训练每个 epoch 重复固定的文档窗口顺序，两种模式的训练 batch 顺序因此不同。

## 离线 tokenize 与 bin 训练

先使用数据处理模块生成 packed 文件：

```bash
python -m data_process.pack_pretrain \
  --input_jsonl /home/runke/MiniDLLM/data/pretrain_t2t.jsonl \
  --output_dir data/pretrain_t2t
```

输出为 `train.bin`、`train.json`、`heldout.bin`、`heldout.json` 和 `manifest.json`。每个 bin 使用小端 uint32，JSON 描述 record 宽度、数量、词表和边界 token。各 split 的统计包含 `discarded_tail_tokens`，表示不足一个完整 record 而丢弃的尾部 token 数。训练时传文件前缀，不包含扩展名：

```bash
python pretrain.py --data_mode packed \
  --train_data_prefix data/pretrain_t2t/train \
  --validation_data_prefix data/pretrain_t2t/heldout \
  --output_dir out/pretrain_packed
```

离线模式从 packed 数据规模和 `--epochs` 计算学习率计划，适合反复训练同一批 token。数据准备与训练必须使用一致的 tokenizer。

## 在线 tokenize 训练

```bash
python pretrain.py --data_mode streaming \
  --data_path /home/runke/MiniDLLM/data/pretrain_t2t.jsonl \
  --schedule_updates 100000 \
  --num_workers 0 \
  --output_dir out/pretrain_streaming
```

在线模式在训练时读取 JSONL、tokenize 和 packing，不要求预先生成 bin。当前仅支持 `--num_workers 0`，数据窗口和 token 缓冲保持有界。

`--schedule_updates` 指定 warmup/cosine 学习率计划的预算，示例 `100000` 不是语料规模估计，也不是训练停止条件。训练按 `--epochs` 自然读取到 EOF（默认 3 遍）；如需在绝对 optimizer update N 暂停，另传 `--limit_updates N`，恢复时保持原学习率预算。

在线 heldout 评估默认最多读取 `--validation_max_records 1024` 条 packed record，使用确定性的有限子集，以避免每次评估遍历全部 heldout token。这与离线模式的完整 heldout 评估口径不同，比较 loss 时应明确验证集合。

## 训练与恢复

两种模式均采用按实际监督 token 数加权的梯度累积，处理不满 batch 和 epoch 尾部的累积窗口。默认 AdamW、学习率 `2e-4`、warmup 比例 2%、最低学习率比例 0.1、weight decay 0.1、gradient clip 1.0。CUDA 路径按固定模型配置使用 BF16 autocast、FP32 参数、FLA 和 FlashAttention 4。

checkpoint 保存模型、optimizer、scaler、训练游标和随机数状态，以及模型配置、训练参数、数据和 tokenizer 信息。两种数据模式均可用 `--resume_from` 从当前完整 checkpoint 继续训练；恢复时校验模型、数据、tokenizer 和训练设置，并检查游标完整性。

在线恢复从 JSONL 开头重放确定性 tokenize/packing，并跳过已经消费的 record，再继续更新模型。这种方式不保存整个语料到内存，但恢复游标越靠后，重放耗时越长。`--limit_updates` 可用于短跑和恢复检查，不改变学习率计划。

## 可选 ZeRO-1（多 rank 在线训练）

`--zero_stage 0` 是默认值，继续使用普通 AdamW；`--zero_stage 1` 使用 PyTorch
`ZeroRedundancyOptimizer` 分片 AdamW 状态，要求已初始化的分布式进程组且
`world_size > 1`。当前分布式入口仅支持 streaming，通过 `torchrun` 启动，例如：

```bash
WANDB_MODE=offline torchrun --standalone --nproc_per_node=8 pretrain.py \
  --model_config mindlm_7b_a1b --data_mode streaming \
  --data_path /path/to/pretrain_t2t.jsonl --schedule_updates 100000 \
  --epochs 1 --batch_size 1 --gradient_accumulation_steps 8 \
  --zero_stage 1 --device cuda --dtype bfloat16 --num_workers 0 \
  --use_wandb --output_dir out/pretrain_7b_zero1
```

示例学习率预算须按实际训练计划选择，不代表已测吞吐或语料规模。ZeRO-1 不分片模型或梯度，
不把 FP32 参数改成 BF16；DDP 启用 `gradient_as_bucket_view=True`，避免额外完整梯度 bucket 副本。
按 7,010,357,536 参数、8 rank、FP32 参数/梯度和两份 Adam moment 计算，静态状态约
58.76 GiB/卡，尚未计入激活、通信、临时分配与 checkpoint 传输峰值；不能据此保证 80 GB 卡可运行。

保存 checkpoint 时所有 rank 必须参与 optimizer consolidation，然后仅 rank 0 原子写入原有完整
checkpoint 格式。完整 optimizer 状态由 PyTorch 汇总到 CPU；NCCL 传输仍可能暂存一个 shard
于 GPU，需预留显存和主机内存。写入后释放汇总缓存。恢复先在 CPU 读取完整 checkpoint，
各 rank 只将自身拥有的 optimizer 状态加载到参数设备，不构造完整 GPU Adam 状态。
ZeRO 阶段属于不可变训练合同：stage 0 不新增合同字段，以兼容旧 checkpoint；stage 1
保存 `zero_stage: 1`，恢复时不允许切换阶段，且必须保持原 world size。

## 文档边界与生成停止

预训练将所选文档边界（Qwen 默认 `<|endoftext|>`）作为文档结束位置的 next-token target；它不是 instruction-answer 专用的回答终止标签。生成是否在任意短提示后立即停止，不能单独用来判断文档边界学习效果。可从 heldout 文档的真实结尾截取前缀，检查 EOS 概率或生成终止情况。

## 验证

```bash
python -m unittest discover -s tests -p 'test_pretrain_*.py' -v
python -m unittest discover -s tests -p test_model.py -v
```

测试使用小型 CPU 配置和临时数据。真实 H100 数据的完整预处理、训练吞吐及 CUDA 后端需要在对应服务器环境验证。
