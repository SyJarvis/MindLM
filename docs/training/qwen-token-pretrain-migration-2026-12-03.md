# Qwen3 tokenizer：预训练链路迁移（2026-12-03）

## 范围

仅迁移预训练默认 tokenizer 与文档边界规则；未启动正式训练，未改历史权重或 tokenizer 资产本身。SFT/评测默认模板尚未迁移，不代表全项目切换完成。

## 修改

- `pretrain.py` 和 `data_process/pack_pretrain.py` 默认使用 `tokenizers/qwen3_tokenizer`。
- `data_process/pretrain_stream.py`：默认优先采用声明为特殊 token 的 `<|endoftext|>` 作为文档边界，否则回退 tokenizer EOS；显式 `--boundary_token` 仍可覆盖。底层 loader 与上层 dataset 共用解析逻辑。
- 保留 tokenizer 的聊天 EOS `<|im_end|>`；模型配置仍通过 tokenizer 实际长度及特殊 token ID 生成，不硬编码 ID。
- 增加真实 Qwen tokenizer 测试：文档边界与聊天 EOS 分离、显式覆盖、模型 ID/词表同步、uint32 打包、在线/离线一致和文末边界不重复追加。
- 更新 `docs/pretrain.md`。旧 tokenizer 通过显式参数仍可选择；旧分词数据和旧权重不能直接用于新词表续训。

## 验证

- 本地测试尝试：环境缺 pandas，导入失败；未安装或改变依赖。
- 服务器固定镜像 `sha256:a199eb7de4e36e74105a2db39928f93a2b166f9892c101582ad88e4ba54ac78c`，无 GPU、network=none、源码只读。
- 命令：`python -m unittest discover -s tests -v`。
- 首轮 136 项中新增断言两处失败：普通词项 `</s>` 确实存在于 Qwen 词表；NumPy uint32 元数据为 `<u4`。修正断言，未削弱对边界选择或 dtype 的验证。
- 最终全量：**136 tests in 90.753s，OK，进程 exit 0**；原始日志 `runs/qwen-token-migration-20261203/tests-final.log`，退出码 `tests-final.exit`。
- `git diff --check`：通过。
- 聊天 API 旧导出模板测试沿用验收 fixture 的只读挂载；未上传模型或修改测试绕过该用例。

## 未验证与后续

- CUDA/Flash Attention、大词表 BF16 显存及吞吐尚未验证。
- `full_sft.py`、`data_process/sft_stream.py`、`data_process/pack_sft.py`、`eval/eval_common.py` 仍有旧 tokenizer 或消息标记默认值；下一阶段需单独迁移模板与监督区间，并保留旧模型评测的显式兼容路径。
- 本次不新增训练实验编号：这是训练代码验收，不是已启动的模型训练实验。

证据：服务器 `/data/runke.zhong/MindLM/runs/qwen-token-migration-20261203/`；本地 `runs/records/qwen-token-migration-20261203/`。
