# MindLM 评测

当前保留四个评测入口，使用 [`eval/eval_common.py`](../eval/eval_common.py) 统一加载模型、选择 tokenizer、生成和写入 JSON。模型直接从 MindLM `.pt` checkpoint 加载。

## 通用参数与结果

所有入口使用 `--checkpoint PATH`，默认 tokenizer 为仓库内的 `tokenizers/mindlm_tokenizer`，可以用 `--tokenizer_path` 显式覆盖。模型结构优先读取 checkpoint 内的 `config`，加载时校验词表是否与 tokenizer 一致；不会将小模型或不同层数的 checkpoint 强行套入固定训练配置。`--device cpu` 可用于低成本检查，CUDA 环境须具备模型配置选择的后端。

生成入口共享以下参数：

| 参数 | 作用 |
|---|---|
| `--greedy` | 使用贪心解码 |
| `--seed` | 固定采样种子 |
| `--temperature` | 采样温度 |
| `--top_k` | 采样候选 token 上限 |
| `--max_new_tokens` | 本轮最多生成 token 数 |
| `--json_out` | 保存结构化评测结果 |

不传 `--greedy` 且温度大于零时使用采样。续写结果的 `text` 只包含新生成内容并去掉末尾 EOS；`new_tokens` 包含生成的 EOS，`hit_eos` 根据实际生成 token 判断。因上下文空间不足产生的短输出不会自动记作 EOS 命中。渲染过的对话使用 `add_special_tokens=False` 再编码，避免重复添加特殊 token。

以下示例从仓库根目录运行。checkpoint 路径需替换为实际训练产物。

## 1. 预训练续写

```bash
python eval/eval_pretrain.py \
  --checkpoint out/mindlm_pretrain_mindlm_0.2b_gdn_latest.pt \
  --device cpu --greedy --max_new_tokens 128 \
  --json_out out/eval/pretrain.json
```

使用原始文本提示检查语言续写，不套用 SFT 对话模板。`--prompts` 可指定逗号分隔的文本或每行一个提示的文件，`--show_ids` 打印生成 token ID。JSON 保留输入提示与续写结果，便于比较固定提示下的 checkpoint。续写流畅度和 EOS 命中率不等同于任务准确率。

## 2. Heldout PPL

```bash
python eval/eval_ppl.py \
  --checkpoint out/mindlm_pretrain_mindlm_0.2b_gdn_latest.pt \
  --packed_prefix data/pretrain_t2t/heldout \
  --num_records 256 --batch_size 4 --device cpu \
  --json_out out/eval/ppl.json
```

`--packed_prefix` 指向 `.bin` / `.json` 文件前缀。加载复用训练用的 `PackedPretrainDataset`，校验 record 宽度、文件大小、词表及文档边界等元数据。`--num_records 0` 评估全部记录；正数最多选择开头的指定记录数。`--loss_chunk_tokens` 控制分块计算的 token 数，默认 256。

平均 NLL 为全部有效监督 token 的 loss 总和除以 token 总数，PPL 为其指数。最后一个不满 batch 的权重按实际 token 数计算。比较不同模型时应固定 tokenizer、heldout 数据和选取记录范围。

## 3. SFT 单轮

```bash
python eval/eval_sft.py \
  --checkpoint out/mindlm_sft_grouped_latest.pt \
  --device cpu --greedy --max_new_tokens 256 \
  --json_out out/eval/sft.json
```

默认执行内置问题集，每个问题独立使用 tokenizer 的内置 chat template。`--questions`（别名 `--prompts`）可指定逗号分隔的问题或每行一个问题的文件。

## 4. SFT 多轮与交互

```bash
python eval/eval_sft_multi.py \
  --checkpoint out/mindlm_sft_grouped_latest.pt \
  --device cpu --greedy --max_new_tokens 200 \
  --json_out out/eval/sft_multi.json

python eval/eval_sft_multi.py \
  --checkpoint out/mindlm_sft_grouped_latest.pt --interactive
```

内置多轮问题覆盖名字记忆、指代和话题延续。第一轮回答由模型生成，再把该回答和后续用户问题一起送入下一轮，不预填理想助手回答。结果包含完整消息历史和每轮生成统计。`--questions`（别名 `--prompts`）指定一段连续对话的用户轮；不能与 `--interactive` 同时使用。交互模式输入 `quit`、`exit` 或 `q` 退出。

## 验证

```bash
python -m unittest discover -s tests -p test_evaluation.py -v
```

测试覆盖模型加载、生成边界、实际多轮历史和 PPL 统计。模型质量结论需要使用正式 checkpoint 和明确的评测数据范围；微型测试模型仅用于验证实现。
