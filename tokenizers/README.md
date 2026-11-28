# Tokenizers

当前预训练与 SFT 主线使用本目录的 `mindlm_tokenizer/`。训练和数据处理命令默认解析仓库内该目录，也可以用各入口的 tokenizer 参数显式覆盖；覆盖时必须保证数据、模型和训练/推理模板一致。

## mindlm_tokenizer

- 本地 BPE tokenizer，实际 `len(tokenizer) = 6400`。
- 特殊 token：`<unk>` = 0、`<s>` = 1、`</s>` = 2、`<pad>` = 3。
- 预训练正文编码不自动添加 BOS/EOS；数据流在文末尚无 EOS 时追加 `</s>`，再打包为固定宽度 record。
- `tokenizer_config.json` 的 `model_max_length` 为 32768；`mindlm_0.3b` 的模型上下文为 2048，`mindlm_0.2b_gdn` 为 4096。tokenizer 上限不改变模型上下文，离线打包长度应与选定模型一致。
- `config/mindlm_0.2b_gdn.json` 保留历史词表值 151669。训练入口通过 `build_model_config` 按实际 tokenizer 长度和特殊 token ID 覆盖这些值，不需要手动修改模型 JSON。

## SFT 模板

`python -m data_process.pack_sft` 与在线 `StreamingSFTDataset` 共用 `data_process/sft_stream.py`，直接调用 tokenizer 内置模板。用户轮和助手轮使用 `<s>` / `</s>` 标记，助手监督区间包含回答末尾的 EOS。

模板渲染工具 schema、助手的 `<tool_call>` 与 tool-role 返回消息。工具返回是上下文，不计入助手损失；助手最终内容、结构化调用和 `</s>` 参与监督。数据规范化排除 `reasoning_content`，并拒绝格式错误的工具信息、未声明函数的结构化调用和没有最终回答或调用的对话。

打包器不再提供 `--template_style` 兼容分支，当前打包器仅使用 MindLM 模板。

## 一致性

离线 packed 数据和在线 tokenize 使用同一套 token ID 与文档边界规则。重新生成数据或恢复训练时，应保持 tokenizer 文件、切分 seed、边界 token 和模型配置合同一致。目录中的其他 tokenizer 资产不改变主线默认选择。
