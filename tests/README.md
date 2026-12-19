# 测试

文件统一使用 `test_<领域>[_<职责>].py`，按被验证的行为归类。文件名不包含实验阶段、历史版本号或笼统的 `smoke`、`imports`；同一领域的边界检查和数值测试放在对应文件内，用测试类区分。

| 文件 | 覆盖范围 |
|---|---|
| [test_model.py](test_model.py) | 模型配置与初始化、前向与生成、注意力数值和后端选择 |
| [test_export_model.py](test_export_model.py) | HF 导出流程、checkpoint/contract 配置解析、tied 权重与重载一致性 |
| [test_pretrain_data.py](test_pretrain_data.py) | JSONL 打包、bin 数据校验、离线与在线数据一致性 |
| [test_pretrain_training.py](test_pretrain_training.py) | 离线与在线预训练、梯度累积、学习率计划、DDP 不均衡分片与精确恢复 |
| [test_sft_data.py](test_sft_data.py) | 工具模板、助手监督区间、在线/离线一致性、过滤与分片 |
| [test_sft_training.py](test_sft_training.py) | 离线与在线 SFT、完整恢复、仅权重初始化及 DDP 空 rank |
| [test_training_utils.py](test_training_utils.py) | 公共 masked loss 的数值与梯度、checkpoint 序列化 |
| [test_evaluation.py](test_evaluation.py) | 基础评测入口、模型加载、生成边界、多轮历史与 PPL |
| [test_candidate_evaluation.py](test_candidate_evaluation.py) | 候选题集、mock 工具协议、多轮历史、人工评分绑定与输出保护 |

从仓库根目录运行全量测试：

```bash
python -m unittest discover -s tests -v
```

按领域筛选，例如只运行预训练测试：

```bash
python -m unittest discover -s tests -p 'test_pretrain_*.py' -v
```

测试使用小型 CPU 模型、临时数据和本地 tokenizer；DDP 测试需要本地进程间通信权限，macOS 可设置 `GLOO_SOCKET_IFNAME=lo0`。候选题集在 `eval/cases/candidate_suite_v1.json`，其验证与评分测试无需 PyTorch。CUDA 数值、真实语料吞吐及正式模型效果需要在对应环境另行验证。
