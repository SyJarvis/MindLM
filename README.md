# MindLM

MindLM 的当前主线是固定模型结构的预训练与 SFT。训练入口为 `pretrain.py` 和 `full_sft.py`。

## 模型与数据

- **模型代码**：[`mindlm/modeling_mindlm.py`](mindlm/modeling_mindlm.py)，配置加载器为 [`mindlm/config.py`](mindlm/config.py)。
- **当前训练模型**：[`config/mindlm_0.3b.json`](config/mindlm_0.3b.json)，约 321M 参数，32 层 Attention、dim 960、15/5 个 Q/KV 头、FFN 2560、上下文 2048。使用时显式传入 `--model_config mindlm_0.3b`；训练入口默认配置仍为 `mindlm_0.2b_gdn`。
- **其他配置**：`mindlm_0.2b_gdn` 保留 16 层混合注意力结构；`config/mindlm.json` 是未注册为命令行选项的 16 层纯 Attention 参考配置。
- **Tokenizer**：预训练和 SFT 默认使用 [`tokenizers/mindlm_tokenizer`](tokenizers/mindlm_tokenizer)，实际词表为 6,400。训练构建模型时按 tokenizer 设置词表大小与特殊 token ID。
- **数据源**：h100-03 上的 `/home/runke.zhong/data/pretrain_t2t.jsonl` 与 `/home/runke.zhong/data/sft_t2t.jsonl`。在能访问这些文件的机器执行命令；本地使用时替换为本地副本路径。
- **数据处理**：[`pack_pretrain.py`](data_process/pack_pretrain.py) 打包预训练 JSONL，[`pack_sft.py`](data_process/pack_sft.py) 打包 SFT 消息 CSV；[`pretrain_stream.py`](data_process/pretrain_stream.py) 和 [`sft_stream.py`](data_process/sft_stream.py) 分别提供在线预训练与在线 SFT 数据流。

## 预训练：两种数据模式

离线模式先 tokenize、切分和打包，再从二进制文件训练：

```bash
python -m data_process.pack_pretrain \
  --input_jsonl /home/runke.zhong/data/pretrain_t2t.jsonl \
  --max_seq_len 2048 \
  --output_dir data/pretrain_t2t

python pretrain.py --data_mode packed --model_config mindlm_0.3b \
  --train_data_prefix data/pretrain_t2t/train \
  --validation_data_prefix data/pretrain_t2t/heldout
```

在线模式直接读取 JSONL，在训练时 tokenize 和打包：

```bash
python pretrain.py --data_mode streaming --model_config mindlm_0.3b \
  --data_path /home/runke.zhong/data/pretrain_t2t.jsonl \
  --schedule_updates 100000 \
  --num_workers 0
```

`100000` 仅为学习率计划预算示例，应按实际训练计划设置。在线模式按 `--epochs` 遍历数据（默认 2 遍），不会在达到 `--schedule_updates` 时自动结束；需要提前暂停时使用 `--limit_updates`。预训练默认峰值学习率 `5e-4`、BF16、梯度裁剪 `1.0`，warmup 后余弦衰减至峰值的 10%。两种模式共用确定性 train/heldout 切分和 packing 规则，文档边界为 `</s>`。在线模式支持 `torchrun --nproc_per_node=N pretrain.py ...`，按 rank 分片并保存各 rank 的恢复状态。

## SFT

SFT 支持离线 bin 和在线分词。离线模式接收消息 CSV，生成 token bin 与助手监督区间：

```bash
python -m data_process.pack_sft --csv data/sft_messages.csv \
  --max_tokens 2049 --bin data/sft_tokens_2048.bin \
  --meta data/sft_tokens_2048.rows.jsonl --stats data/sft_tokens_2048.json

python full_sft.py --data_mode packed --model_config mindlm_0.3b \
  --bin data/sft_tokens_2048.bin --meta data/sft_tokens_2048.rows.jsonl \
  --resume_from out/mindlm_pretrain_mindlm_0.3b_epoch1.pt \
  --resume_weights_only
```

在线模式接收包含 `messages` 或 `conversations` 的 JSONL，也支持 `messages` CSV：

```bash
python full_sft.py --data_mode streaming --model_config mindlm_0.3b \
  --data_path /home/runke.zhong/data/sft_t2t.jsonl \
  --schedule_updates 100000 --batch_size 16 --num_workers 0 \
  --resume_from out/mindlm_pretrain_mindlm_0.3b_epoch1.pt \
  --resume_weights_only --out_dir out/sft-online
```

在线 SFT 可用 `torchrun --nproc_per_node=N full_sft.py ...` 多卡训练；离线 grouped 模式保留单卡。`--schedule_updates` 按有效对话记录数与实际全局 batch 估算，完整轮次由 EOF 决定。`--resume_weights_only` 从权重新建优化器；省略该选项时按数据与训练合同完整恢复。

两种 SFT 数据模式共用 MindLM 模板，保留工具 schema、结构化调用与工具返回；只监督助手最终回答、工具调用及结束符。`reasoning_content` 不进入输入或损失；超长、空回答和未声明函数的结构化调用整行过滤并计数。模板与特殊 token 说明见 [`tokenizers/README.md`](tokenizers/README.md)。

## 评测

`eval/` 的生成入口使用 `--checkpoint` 加载 MindLM `.pt` 权重，默认 tokenizer 与训练一致。

| 入口 | 用途 |
|---|---|
| `eval/eval_pretrain.py` | 预训练模型原始文本续写 |
| `eval/eval_ppl.py` | packed heldout 上按有效 token 加权的 loss / PPL |
| `eval/eval_sft.py` | 单轮对话批量检查 |
| `eval/eval_sft_multi.py` | 将模型实际回答带入下一轮的多轮检查或交互对话 |
| `eval/eval_tool.py` | 工具调用与 mock 返回的两题示例检查 |
| `eval/eval_candidate.py` | 固定 30 题候选评测、保存原始回答并汇总人工评分 |

例如：

```bash
python eval/eval_sft.py \
  --checkpoint out/mindlm_sft_streaming_epoch0.pt \
  --greedy --json_out out/eval/sft.json
```

各入口参数见 `--help`；候选评测分为 `generate`、`score` 和 `validate` 子命令，生成回答不会自动给出质量分数。

## 安装与验证

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

测试按模型、数据、训练和评测职责归类，命名规则与按领域运行方法见 [`tests/README.md`](tests/README.md)。

CPU 测试需要 PyTorch、Transformers 等项目依赖；CUDA 训练还需匹配模型配置的 FLA 与 FlashAttention 4 后端。`docs/project/` 和 `docs/archive/` 保留历史实验记录，历史路径与参数不作为当前训练默认值。
