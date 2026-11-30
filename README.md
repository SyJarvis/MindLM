# MindLM

## 项目简介

MindLM 是一个面向语言模型学习与实验的开源项目，包含预训练和监督微调（SFT）的流程。可以结合实现了解文本如何转为训练样本、模型如何计算损失和更新参数，并在此基础上开展自己的训练实验。

模型主体使用 PyTorch 实现，采用仅解码器的自回归 Transformer 结构，参数量约 3.21 亿。注意力采用分组查询注意力（GQA）与 RoPE 位置编码，前馈网络使用 SwiGLU，具体结构与参数见“模型结构”。

仓库包含数据分词与打包、预训练、SFT 及推理评测脚本，支持在线分词和离线 bin 两种数据加载方式。预训练以预测下一个 token 为目标；SFT 使用带角色的对话和工具调用数据，训练目标包括指令响应、多轮上下文利用及结构化工具调用。配套评测提供文本续写、单轮与多轮对话、工具调用检查，用于观察不同训练配置和权重的表现。

## 快速开始

### 环境安装

使用 Python 3.11。在仓库根目录创建虚拟环境并安装依赖：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

GPU 训练与 CUDA 推理还需安装 FlashAttention 4。该后端面向 NVIDIA Hopper、Blackwell GPU，硬件支持与 CUDA 安装选项见[官方说明](https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute)。

```bash
python -m pip install flash-attn-4==4.0.0b19
python -m pip check
```

CPU 推理无需安装 FlashAttention 4。后续命令均在虚拟环境中、仓库根目录下执行；数据路径为 `data/`，训练输出路径为 `out/`。

### 模型推理

推理加载训练生成的 `.pt` checkpoint。将 `--checkpoint` 替换为权重路径；下面的路径对应实验部分的训练输出。模型配置优先从 checkpoint 读取，缺少配置时使用 `--config` 指定的配置。

使用预训练权重做文本续写：

```bash
python eval/eval_pretrain.py \
  --checkpoint out/pretrain/mindlm_pretrain_mindlm_0.3b_latest.pt \
  --config mindlm_0.3b --prompts "人工智能的发展" \
  --max_new_tokens 128 --greedy
```

使用 SFT 权重做单轮对话：

```bash
python eval/eval_sft.py \
  --checkpoint out/sft/mindlm_sft_streaming_latest.pt \
  --config mindlm_0.3b --questions "请用简单的话解释什么是机器学习" \
  --max_new_tokens 256 --greedy
```

多轮交互会将历史回答带入下一轮，输入 `quit` 或 `exit` 退出：

```bash
python eval/eval_sft_multi.py \
  --checkpoint out/sft/mindlm_sft_streaming_latest.pt \
  --config mindlm_0.3b --interactive
```

工具调用示例会提供工具定义、解析模型调用，并将模拟结果送回模型：

```bash
python eval/eval_tool.py \
  --checkpoint out/sft/mindlm_sft_streaming_latest.pt \
  --config mindlm_0.3b --json_out out/eval/tool.json
```

温度工具返回固定的模拟数据。推理默认在 CUDA 可用时使用 GPU，也可添加 `--device cpu` 使用 FP32 推理。输入与生成内容的总长度最多为 2,048 token。

## 实验

实验使用 `data/pretrain_t2t.jsonl` 和 `data/sft_t2t.jsonl`，格式见“数据介绍”。训练配置通过 `--model_config mindlm_0.3b` 指定。

在线模式的 `--schedule_updates` 设置整个训练的学习率计划步数，每个 epoch 在遍历完数据后结束。示例值 `100000` 需要按数据量、GPU 数、batch size 和梯度累积次数调整。`GPU_COUNT` 设置参与训练的 GPU 数。

### 预训练

预训练从随机初始化开始，使用原始文本训练模型根据上下文预测下一个 token。训练目标是学习语言表达、文本中的知识与上下文关系，为文本续写和后续指令学习提供基础。

**在线分词训练：**

```bash
GPU_COUNT=1
torchrun --standalone --nproc_per_node="$GPU_COUNT" pretrain.py \
  --model_config mindlm_0.3b \
  --data_mode streaming --data_path data/pretrain_t2t.jsonl \
  --tokenizer_path tokenizers/mindlm_tokenizer \
  --output_dir out/pretrain \
  --epochs 2 --schedule_updates 100000 \
  --batch_size 8 --gradient_accumulation_steps 4 \
  --learning_rate 5e-4 --warmup_ratio 0.02 \
  --grad_clip 1.0 --dtype bfloat16 \
  --gradient_checkpointing all --num_workers 0
```

`batch_size` 是每张卡的微批大小，完整更新的全局 batch 为 `GPU_COUNT × 8 × 4` 个定长序列。训练使用 AdamW，先 warmup，再余弦衰减至峰值学习率的 10%（本例为 `5e-5`）。默认按确定性规则留出 0.5% 的文档作为验证集，训练时记录 loss 并定期验证、保存 checkpoint。

**先分词保存 bin，再训练：**

```bash
python -m data_process.pack_pretrain \
  --input_jsonl data/pretrain_t2t.jsonl \
  --tokenizer_path tokenizers/mindlm_tokenizer \
  --max_seq_len 2048 --output_dir data/pretrain_packed

python pretrain.py \
  --model_config mindlm_0.3b --data_mode packed \
  --train_data_prefix data/pretrain_packed/train \
  --validation_data_prefix data/pretrain_packed/heldout \
  --output_dir out/pretrain-packed \
  --epochs 2 --batch_size 8 --gradient_accumulation_steps 4 \
  --learning_rate 5e-4 --warmup_ratio 0.02 \
  --grad_clip 1.0 --dtype bfloat16
```

打包输出包含 `train.bin`、`heldout.bin` 及各自元数据；输出目录必须尚不存在。packed 模式使用单进程训练，并自动按数据规模计算学习率计划。预训练 checkpoint 命名为 `mindlm_pretrain_mindlm_0.3b_latest.pt`，续训时向原命令添加 `--resume_from <checkpoint路径>`。

### SFT

SFT 在预训练权重上使用带角色的对话数据继续训练，目标是学习遵循指令、回答问题、利用多轮上下文，以及生成结构化工具调用并依据返回结果回答。

损失只计算助手的最终回答、工具调用和结束符；用户消息、系统消息、工具定义与工具返回只作为上下文。`reasoning_content` 会在数据处理时移除，不加入输入和训练目标。

**在线分词训练：**

```bash
GPU_COUNT=1
torchrun --standalone --nproc_per_node="$GPU_COUNT" full_sft.py \
  --model_config mindlm_0.3b \
  --data_mode streaming --data_path data/sft_t2t.jsonl \
  --tokenizer_path tokenizers/mindlm_tokenizer \
  --resume_from out/pretrain/mindlm_pretrain_mindlm_0.3b_latest.pt \
  --resume_weights_only --out_dir out/sft \
  --epochs 2 --schedule_updates 100000 \
  --batch_size 8 --accumulation_steps 4 \
  --learning_rate 1e-5 --warmup_iters 100 \
  --grad_clip 1.0 --dtype bfloat16 \
  --gradient_checkpointing all --num_workers 0
```

本例选择 `1e-5` 作为 SFT 峰值学习率；脚本默认值是 `5e-5`。warmup 后余弦衰减至峰值的 10%。在线 SFT 默认留出 0.5% 的对话作为验证集，`batch_size` 按每张卡的对话条数计数，长度不同的对话在批内补齐。

`--resume_weights_only` 表示只加载模型参数，重新建立 SFT 优化器和学习率计划。恢复同一次 SFT 训练时，应改用 SFT checkpoint 并去掉该选项，保留原训练配置以恢复进度。

**先分词保存 bin，再训练：**

SFT 打包入口读取消息 CSV，列格式见下文。`2049` 包含预测目标所需的额外一个 token，对应最长 2,048 token 的模型输入。

```bash
python -m data_process.pack_sft \
  --csv data/sft_messages.csv --tokenizer tokenizers/mindlm_tokenizer \
  --max_tokens 2049 \
  --bin data/sft_tokens_2048.bin \
  --meta data/sft_tokens_2048.rows.jsonl \
  --stats data/sft_tokens_2048.json

python full_sft.py \
  --model_config mindlm_0.3b --data_mode packed \
  --bin data/sft_tokens_2048.bin --meta data/sft_tokens_2048.rows.jsonl \
  --resume_from out/pretrain/mindlm_pretrain_mindlm_0.3b_latest.pt \
  --resume_weights_only --out_dir out/sft-packed \
  --epochs 2 --token_budget 8192 --accumulation_steps 4 \
  --learning_rate 1e-5 --warmup_iters 100 \
  --grad_clip 1.0 --dtype bfloat16
```

packed SFT 使用单进程按长度分组训练，`token_budget` 限制每个微批补齐后的输入 token 数。在线与 packed 模式共用对话模板及助手监督规则，超长对话整条过滤，不截断工具交互。在线 checkpoint 为 `mindlm_sft_streaming_latest.pt`，packed checkpoint 为 `mindlm_sft_grouped_latest.pt`。

## 数据介绍

### tokenizer

预训练、SFT 与推理共用 [`tokenizers/mindlm_tokenizer`](tokenizers/mindlm_tokenizer) 中的 BPE tokenizer。词表大小为 **6,400**，包含以下特殊 token：

| Token | ID | 用途 |
|---|---:|---|
| `<unk>` | 0 | 未知 token |
| `<s>` | 1 | 序列／对话轮次起始标记 |
| `</s>` | 2 | 文档／对话轮次结束标记 |
| `<pad>` | 3 | 补齐标记 |

普通对话经内置模板渲染为：

```text
<s>user
你好</s>
<s>assistant
你好！</s>
```

工具定义放在 `<tools>...</tools>` 中，助手调用放在 `<tool_call>...</tool_call>` 中。数据文件保存结构化消息，由 tokenizer 统一渲染。模型上下文长度为 2,048 token，不由 tokenizer 配置中的长度上限决定。

### Pretrain 数据

`pretrain_t2t.jsonl` 使用 UTF-8 编码，每行一个 JSON 对象，`text` 是必需的字符串，空文本会跳过。中文、英文均使用相同格式，正文中的换行用 `\n` 表示：

```jsonl
{"text":"人工智能是研究如何让计算机完成智能任务的技术。\n语言模型可以根据上下文预测后续文本。"}
{"text":"A language model learns to predict the next token from the preceding context."}
```

可选的 `source` 字段不进入正文。数据流会在文末缺少结束符时追加 `</s>`，再连续打包。每条定长记录包含 2,049 个 token，前 2,048 个作为输入、后 2,048 个作为预测目标。末尾不足一条记录的 token 丢弃。离线 bin 使用 little-endian `uint32` 保存 token ID，并附带长度、切分及 tokenizer 等元数据。

### SFT 数据

在线 SFT 使用 `sft_t2t.jsonl`，每行一段完整对话。推荐顶层字段为 `messages`，也接受 `conversations`；消息使用 `role` 和 `content`。支持 `system`、`user`、`assistant`、`tool` 四种角色，其中 `system` 如存在必须是第一条。

单轮与多轮对话示例：

```jsonl
{"messages":[{"role":"user","content":"你好"},{"role":"assistant","content":"你好！有什么可以帮你？"}]}
{"messages":[{"role":"system","content":"请简洁地回答问题。"},{"role":"user","content":"我叫小明。"},{"role":"assistant","content":"你好，小明。"},{"role":"user","content":"我叫什么名字？"},{"role":"assistant","content":"你叫小明。"}]}
```

工具调用记录同时保存工具定义、助手调用、工具返回与最终回答。以下为展开后的单条记录，写入 JSONL 时应压缩为一行：

```json
{
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_current_temperature",
        "description": "获取指定城市的当前温度",
        "parameters": {
          "type": "object",
          "properties": {"location": {"type": "string"}},
          "required": ["location"]
        }
      }
    }
  ],
  "messages": [
    {"role": "system", "content": "需要查询实时温度时调用工具，并依据返回结果回答。"},
    {"role": "user", "content": "北京现在多少度？"},
    {
      "role": "assistant",
      "content": "",
      "tool_calls": [
        {
          "id": "call_1",
          "type": "function",
          "function": {
            "name": "get_current_temperature",
            "arguments": {"location": "北京"}
          }
        }
      ]
    },
    {"role": "tool", "tool_call_id": "call_1", "name": "get_current_temperature", "content": "{\"location\":\"北京\",\"temperature\":26.5,\"unit\":\"celsius\"}"},
    {"role": "assistant", "content": "北京当前温度为 26.5℃。"}
  ]
}
```

`tools` 使用非空的函数定义列表；普通对话省略该字段或设为 `null`，不要填 `[]`。调用的函数名必须已在 `tools` 中声明。`arguments` 可使用 JSON 对象或编码后的 JSON 对象字符串；`tool` 消息的 `content` 是字符串。每条有效样本至少包含一个非空助手回答或工具调用。

离线 SFT 使用 CSV：必需列 `messages` 保存 JSON 编码的消息数组，可选列 `tools` 保存 JSON 编码的工具定义。普通对话的 `tools` 留空。例如 `data/sft_messages.csv`：

```csv
messages,tools
"[{""role"":""user"",""content"":""你好""},{""role"":""assistant"",""content"":""你好！""}]",
```

打包后，`.bin` 保存 `uint32` token ID，`.rows.jsonl` 保存每段对话的起始位置、长度和助手监督区间，`.json` 保存统计信息。在线 SFT 也支持上述 CSV 格式。

## 模型结构

### 结构

MindLM 采用仅解码器的 Transformer 结构，由 token embedding、32 个 Transformer block、最终 RMSNorm 和语言模型输出层组成。

每个 block 先通过 RMSNorm，再做带因果掩码的分组查询注意力（GQA）并加残差；随后通过 RMSNorm、SwiGLU 前馈网络并加残差。Q、K 使用 RoPE 位置编码，没有额外的 Q/K 归一化。输入 embedding 与输出层共享权重，推理支持 KV cache。

CUDA 训练与初始提示处理使用 FlashAttention 4；CPU 和带缓存的后续解码使用 PyTorch 注意力路径。模型实现见 [`mindlm/modeling_mindlm.py`](mindlm/modeling_mindlm.py)。

### 配置

配置文件：[`config/mindlm_0.3b.json`](config/mindlm_0.3b.json)。

| 项目 | 配置 |
|---|---|
| 参数量 | 320,779,200（约 3.21 亿，共享权重计一次） |
| 层数 | 32，全部为 Attention 层 |
| 隐藏维度 | 960 |
| Q / KV 头数 | 15 / 5 |
| 每头维度 | 64 |
| FFN 中间维度 | 2,560 |
| FFN 激活 | SwiGLU |
| 词表大小 | 6,400 |
| 最大序列长度 | 2,048 |
| RMSNorm epsilon | `1e-5` |
| RoPE theta | `10000`，由代码默认值固定 |
| Dropout | `0.0` |
| Attention 后端 | `flash_attn_4` |
| 梯度检查点 | `all` |

训练入口通过 `--model_config mindlm_0.3b` 加载配置，并按实际 tokenizer 对齐词表大小及特殊 token ID。学习率、batch size、训练轮次等由训练命令设置，不在模型 JSON 中。

## 开源协议

本项目采用 [MIT License](LICENSE)。
