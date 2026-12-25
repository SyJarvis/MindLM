# MindLM server acceptance — 2026-12-03

Scope: current local project deployed to `/data/runke.zhong/MindLM`; no formal training or GPU execution. Image fixed to `sha256:a199eb7de4e36e74105a2db39928f93a2b166f9892c101582ad88e4ba54ac78c`.

## Source review

Compared against `MindLM_Bak_1203/MindLM-sft-lr1e5-20261127`:

- Current model/training code adds MoE routing and auxiliary losses; existing `mindlm_0.3b` remains dense (`use_moe=false`), 320,779,200 parameters.
- Current SFT entry no longer accepts the historical `--checkpoint_dir` and `--best_checkpoint` flags. Do not reuse historical launch commands unchanged.
- Current SFT loss goes through the public model forward rather than manually iterating the backbone. Numerical/gradient behavior is covered by existing small-model tests, not inferred from file similarity.
- Source hashes and full diff are retained in remote acceptance artifacts.

## Checks

- `CUDA_VISIBLE_DEVICES='' python docker/verify_runtime.py`: PASS, exit 0; verifies exact package versions and loaded NCCL without initializing CUDA.
- `python -m pip check`: PASS, exit 0; no broken requirements.
- Initial `python -m unittest discover -s tests -v`: 133 tests, one error. `test_native_exported_template_roundtrip` depends on tokenizer files under the local HF export path omitted from source deployment. No training-code failure was reported in this run. Do not count this initial run as passing.
- Remediation: copied only tokenizer.json, tokenizer_config.json and chat_template.jinja into an acceptance fixture; mounted it read-only at the expected export path. No model weights uploaded, no tests skipped or modified. Host `runs/weights/...-hf` is an empty mountpoint, NOT a deployed model.
- Final `python -m unittest discover -s tests -v`: PASS, exit 0; 133 tests in 88.253s, OK. Targeted chat API retest: 11 tests in 0.582s, OK. No test code or production code modified. The exported-tokenizer fixture mount is required to reproduce this full-suite result on the server.
- Checkpoint CPU mmap/meta shape check: PASS for original pretrain epoch1 (step17358) and original SFT epoch1 (step77462); each has 291 matching model keys/shapes, vocab6400, epoch_complete=true. This is not full trainer resume or numerical-equivalence proof.
- Data-path bounded read: original pretrain, original SFT and mixed SFT files exist and first JSONL row parses. No full corpus scan/hash or tokenization performed.

## Known gaps and next gates

- `docs/sft.md` describes the older packed/GDN workflow and is not an authoritative launch recipe for the current streaming 0.3B path. Source/CLI and frozen run manifests take precedence; update docs before publishing a new recipe.
- CPU tests do not establish CUDA/FA4/NCCL functionality, BF16 training stability, real throughput, or exact full-size old-checkpoint resume.
- Existing DDP deprecation/gradient-stride warnings should be tracked but are not by themselves failures.
- Next: review CPU test outcome, then bounded GPU forward/backward/save/resume checks with fresh idle-resource checks and independent scratch output; no formal training until experiment objective/data/budget are fixed.

Artifacts: remote `/data/runke.zhong/MindLM/runs/acceptance-20261203/`; local mirror `runs/records/acceptance-20261203/`.
