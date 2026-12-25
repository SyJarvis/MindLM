# MindLM Planned Experiments

本目录用于记录计划开展的对照实验、Scaling Law 验证与评测方案（先立项留档，执行完成后将结果回填或链接至 `runs/records/` 与 `docs/training/`）。

## 实验清单

| 编号 / 文档 | 状态 | 主题 |
|---|---|---|
| [0.3b-qwentk-10bt-scaling-baseline-comparison.md](./0.3b-qwentk-10bt-scaling-baseline-comparison.md) | 计划中 | `mindlm_0.3b_qwentk (10B)` 与同规模开源模型（`Pythia-410M@step5000`、`SmolLM/SmolLM2-360M`、`Qwen2.5-0.5B`）的同口径 `UncheatableEval-2026-10` 对照及 Scaling Law 定位 |
| [uncheatable-eval-guide.md](./uncheatable-eval-guide.md) | 工具指南 | UncheatableEval Base 模型评测操作指南（环境、BOS mode、MindLM 适配参数、常见坑）及 0.3B 实测结果 |
