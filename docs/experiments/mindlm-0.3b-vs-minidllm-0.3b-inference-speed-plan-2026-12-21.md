# MiniDLLM V5-B8-0.3B 推理生成速度实验

> **范围已冻结（2026-12-22）**：只评测最新 **MiniDLLM V5-B8**。后续不再运行 V4，也不启动新的 MindLM 速度测量；原三路 AR/V4/V5 比较及加速比目标取消。此前 MindLM/V4 的运行与配对仅保留为历史执行证据。
>
> **研究问题**：同一 Qwen3 tokenizer、英文 raw continuation、单张 H100、BF16、batch=1 条件下，V5-B8、Time-Free 的 S={1,2,4,8} 配置，其原始生成速度、prefix-cache 开销、显存与输出质量如何？S=8 为质量锚点。
>
> **当前状态（2026-12-22）**：修复了 warmup 返回值的解包错误；本机 47/47、固定镜像 24/24 测试通过，`attestation-v11-attestation` 活体验真通过且未初始化 CUDA。`screen-v2` 的 S1/S2/S4/S8 全部完成：8 个独立 off/on 对均 exit 0、exact，40/40 配对（8 prompts × 5 reps），该 16-token 筛查不是最终结果。正式 `formal-v1` 已依筛查放行后开始 32 prompts、128/256 raw tokens 的测量，尚无最终速度/质量结论。

---

## 1. 唯一当前模型与执行资产

| 项目 | 固定身份 |
|---|---|
| 模型 | `v5-packed-0.3b-qwentk`，Time-Free、B=8、460,238,400 参数 |
| 权重 | `/weights/minidllm-v5-b8-0.3b-qwentk-step4768.pt`，pretrain step 4,768，`pretrain_step` 导出 |
| 权重 SHA-256 | `58c212f9b128c0775713634e937dcd67a622e9894c0ed2ba2c9d39c969579e3c` |
| 训练身份 | 输入 9,999,220,736 tokens；sample cursor 4,882,432；冻结 BF16 schedule；permutation SHA 由 runner 校验 |
| Tokenizer | `/code/tokenizers/qwen3_tokenizer`，vocab 151,669；checkpoint 中的 tokenizer SHA 须一致 |
| 硬件 | h100-03 物理 GPU0，`NVIDIA H100`，UUID `GPU-4013b751-17e0-4ac6-0d1c-b3ddfd7a9200`，容器逻辑 `cuda:0` |
| 镜像 | `sha256:a199eb7de4e36e74105a2db39928f93a2b166f9892c101582ad88e4ba54ac78c` |
| 当前 runner SHA-256 | `1ad4d4b93c91a8e83f088f40f13dbe573273e3ac58258ba8a83b0f9a4af26501` |
| 当前 tests SHA-256 | `eb82ed3b0d902d86a1d76960427517677a945ebb7ea3ff8a4949acb950c873b7` |
| 推理快照 provenance | commit `1d964b19414237e39650cbedc6e4f183ae433205`；未证明与 V5 训练运行源码完全相同，结果不得混称训练快照 |

统一执行根：

- 宿主：`h100-03:/data/runke.zhong/MindLM/runs/eval-baseline-0.3b-20261221/`
- 容器：`code/` 为 `/code:ro`，`weights/` 为 `/weights:ro`，`results/` 为 `/results:rw`，`attach/` 为 `/attestation:ro`。
- 本机对应源码：`eval/baseline/`、`tests/test_generation_baseline.py`。
- `eval/baseline/run_generation_baseline.py` 是实际计时入口；`run_gate_pair.py` 串行启动 cache off/on 独立进程。`launch_generation_run.py` 是宿主验真与资源门禁。
- 32 条 raw English continuation prompts 位于 `eval/baseline/prompts.json`，无 chat template、无自动 BOS、`prepend_eot=false`；详情以实际文件为准。

## 2. 生成与计时口径

- **只测生成，不启动训练**：不恢复 h100-03 已暂停的 7B 训练，不操作 h100-04 的他人任务；发现新占用时不得停止他人作业或绕过资源门禁。
- Greedy：MiniDLLM `sample=False`、`temperature=1.0`、`repetition_penalty=1.0`；无 editing/re-masking，无动态 confidence 扫描。batch=1、BF16。
- 固定 B=8。扫描 `S={1,2,4,8}`，S 是 `steps_per_block`，S=8 是质量锚点。
- 每个返回序列必须有恰好指定数量的 **raw generated tokens**：正式 128 或 256。不能把努力的 forward 数当作吞吐。
- 不向计时 decoder 传 EOS，以禁止提前截断；不把隐含的 API `early_eos` 参数解释为测量支持提前停止。检查无 MASK、token 属于 tokenizer 范围，并验证每一块 denoise 终态。
- EOT=`151643` 前的 `visible_tokens`、EOS 命中率和文本统计另行记录。这些是不同 observable，不得称“固定可见长度”。带 EOT 的 raw 输出仍计入原定计算预算。
- Prefix-cache 是冻结 prompt/已完成干净块的 K/V 复用。当前活跃块每轮仍重算；cache-on 比 cache-off 多 prompt prefill 与非末块的 clean-history append。这不等价于 AR 式逐 token 增量缓存。
- 时间区间从已编码 prompt IDs 的生成调用开始，至调用返回，前后 CUDA sync。包含 prefill（cache-on）、所有 denoise、cache 构建/更新、Python/host argmax、trace bookkeeping。
- 不含模型加载、tokenizer 编码和结果序列化。CUDA-event 收集单独收费/记录，从 `generation_seconds` 中减去；`seconds` 保留含其开销的包络时间。CUDA event forward 时间只是计时代理。
- 主吞吐为 `raw generated tokens / generation_seconds`，另记录整包络时间及预充轮次。首轮、失败轮与 warmup 不得混入正式统计。
- `first_block_output_seconds` 是完整 block 0 定稿时的宿主墙钟观测点，前有 CUDA sync，位于 clean-cache append 前、bulk-tensor API 返回前；**不是流式 API 首 token**。
- 峰值包含逐次 `torch.cuda.max_memory_allocated` 和 `max_memory_reserved`，不得与全设备采样混淆。

## 3. 启动门禁与身份比较

每次生成或验真都是新 launch、新容器和新输出目录。`launch_generation_run.py` 在实际启动前固定：

- 宿主机为 `reexen-h100-03`，镜像 ID、GPU0 UUID 与型号匹配；
- GPU0 为 0 MiB、0%，无 compute 进程；
- 单卡 `device=0` 到逻辑 `cuda:0`；
- `--network none`，无 privileged、无新增 capabilities；
- **`--pid=host --security-opt apparmor=unconfined -v /proc:/host-proc:ro`** 的实际身份以 `docker-argv.json` 为准。proc 是只读 bind mount；启动器没有额外 `--mount-type` 选项。

验真比较 `/proc/PID/{cmdline,cwd,root,mountinfo,ns}` 等宿主链接及当前容器挂载/proc证据，不能只信 env 声明。`--attestation-only` 不初始化 CUDA、不加载 tokenizer/checkpoint/model，以 `exact=true`、`cuda_initialized_before_validation=false` 为通过条件。

Cache off/on 分独立进程，逐 `(prompt_index, rep)` 严格比较：

- 完整 token IDs、完整 denoise trace、forward-per-block 数；
- off 各 forward 不带 KV，on 每层的 K/V 形状、长度、prompt prefill 和 clean-block append 顺序；
- 配置、prompt IDs/文件与源码/权重/tokenizer、宿主/GPU/镜像身份。

这里的 `exact` **不包括 bitwise logits 或 kernel 等价**。比较器只规范化 cache、输出/复核路径等本次 I/O 开关；其他生成设置和不可变身份均不可变。正常 off/on 配对仍验证当前活体验真，`--compare-existing` 可用于既有产物只读比较但需要当前 launcher 验证，不能用宿主 Python 旁路。未通过结果不覆盖。

## 4. 验证及历史证据边界

### 已通过的历史门禁

- `attestation-v10-attestation`：`exact=true`、`attestation_only=true`、`cuda_initialized_before_validation=false`，不加载模型/tokenizer。
- `gate-v6` V5-B8-S8 off/on：`20261221T175148Z-900ea624e7` / `20261221T175208Z-8e9b2ce3b8`，原始配对 `exact=true`，无 mismatches。它只有 16 raw tokens、prompt 0、rep 1、warmup 0；**不是正式测速或加速证据**。
- 早期 MindLM/V4 gate-v6 也具有历史 exact 证据，但它们不再产生 AR/V4 对比结论。

### 本次 warmup 修复

- 原 `screen-v1/v5-b8-s1-off`，launch `20261221T180124Z-8129952cce`：第一轮 warmup 时异常退出 1，`TypeError: 'float' object is not subscriptable`；没有 measurement 或有效筛查速度数据。
- 原因是 `timed_call()` 返回 `((generated, info), elapsed)`，旧循环误用 `_, info = ...`。现改为 `(_, warmup_info), _ = timed_call(...)`，记录 `warmup_info["generation_seconds"]`。
- 新增 `WarmupRunnerTests.test_main_warmup_runs_v5_step_one_multi_block_generation`：通过真实 `main()` 执行两次 warmup、B8/S1、16-token 两块和两次正式测量，检查完整 denoise trace 与 cache 结构。
- 本机 `python -m unittest tests.test_generation_baseline tests.test_model`：**47/47 通过**。固定镜像 `python3 -m unittest tests.test_generation_baseline`：**24/24 通过**。
- `attestation-v11-attestation`：launch `20261221T180724Z-f05de0e782`，exact，CUDA 在验真前未初始化，实际 `docker-argv.json` 保留要求的宿主 proc 身份与网络限制。

## 5. 仅 V5 的执行顺序

### A. 8-prompt 筛查（当前环节）

在 `screen-v2` 下，顺序 S=1、2、4、8；固定 B=8、length=16 raw tokens、prompt 0..7、warmup=2、正式 reps=5。每个 S 顺序做 cache-off，再独立 cache-on 并立即 exact 比较。每一对应有 40 个非 warmup measurement 和一份 `cache-verification.json`（位于 on 结果目录）。

筛查回答接口、调度及性能范围是否合理；它不是 32-prompt 正式结果，也不从 16-token 门户外推正式品质。

### B. 32-prompt 正式生成测量

仅筛查所有配对通过且没有身份/正确性错误后，在全新正式目录依次执行：

- 全部 S={1,2,4,8}；
- 每个 S 分别 length=128、256 raw tokens；
- prompt 0..31、warmup=2、每点正式 repetition 5 次；
- cache off/on 独立进程及逐 160 个 `(prompt, rep)` 记录的 exact 配对。

每对均保留独立 metadata、measurements、host attach、log 和 exact verdict。若 GPU0 有新工作占用，只能等待/另行安排，不能停止其作业。

### C. 汇总与文本质量

最终必须报告 S=B8 质量锚点，不只最快配置：

- 每 S、length、cache 的 raw-token tok/s 分布，逐 prompt 均值/中位数与5次重复范围；必要时补 bootstrap 描述区间，明确不是独占性能证明；
- forward/token、denoise-round 数、first-block 观测、显存、event-collection 等；
- EOT 前可见长度/EOS rate、重复3/4-gram 和 distinct 比率，区分 raw 计算吞吐与 visible 文本长度；
- 至少保留文本/token IDs，支持小规模盲读以识别少步配置的语义退化；
- cache-off/on 的速度对比不代表 logits 或 kernel bitwise 等价，更不能构造已取消的 AR/V4 加速比。

最终报告需列出每个结果的 launch ID、源码/权重/镜像身份和任何失败证据。GPU 启动前瞬时门禁不是全程独占租约，需将这个限制与实际环境一并说明。失败先读原始 JSON/日志，避免零散无限重试；早停、异常或缺失配对都不能写成完成。

## 6. 当前交付表格（待真实证据填充）

| 范围与状态 | 证据 |
|---|---|
| S8 最小 cache 配对，16 tokens，1 prompt，1 rep | `gate-v6/v5-b8-s8-{off,on}` exact；仅正确性 |
| warmup 故障 | `screen-v1/v5-b8-s1-off` + launch `20261221T180124Z-8129952cce`，exit 1，无数值结果 |
| 最新活体验真 | `attestation-v11-attestation`，exact，验真前未初始化 CUDA |
| 8-prompt 筛查 | `screen-v2` 执行中，待读取各 S 的 logs/exit、measurements 和 verdict |
| 128/256 正式测量 | 尚未开始，须由筛查放行 |
| 最终速度、显存与质量报告 | 尚无，不可预先声明 |
