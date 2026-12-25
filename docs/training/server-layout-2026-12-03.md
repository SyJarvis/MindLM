# h100-03 MindLM directory layout — 2026-12-03

## Intended layout

- `/data/runke.zhong/MindLM`: current local working-tree project deployed from `/Users/mac/research/MindLM`; `.git`, Python caches and local `runs/weights` excluded. Uncommitted source/docs included.
- `/data/runke.zhong/MindLM/runs/<run-name>`: historical training logs, configurations, evaluations and retained checkpoints.
- `/data/runke.zhong/MindLM/runs/records`: local experiment records, kept separate from remote run contents.
- `/data/runke.zhong/MindLM/runs/migration-20261203/migration.json`: per-move file sizes/SHA256 and completion state. Consult this file to confirm actual completion, not this layout description alone.
- `/data/runke.zhong/MindLM_Bak_1203`: old server project and old SFT preparation source trees.
- `/home/runke.zhong/MindLM`: compatibility symlink to the new project after successful migration.

## Safety and compatibility

Original run paths are retained as compatibility symlinks. Historical launch scripts/JSON retain their original absolute paths and are records, not approved new launch commands. Existing containers retain their original bind mounts and were not stopped/reconfigured; do not assume `mindlm-general-runke` uses the new source tree. New training requires a fresh container with explicitly reviewed new mounts.

Dataset directories are not run directories and are not moved by this operation. In particular, continued-pretraining `combined.jsonl`, cache and its old source remain in `/data/runke.zhong/mindlm-continued-20261130`; its formal logs, output and smoke artifacts are consolidated under `MindLM/runs/mindlm-continued-20261130`.

The retained final old-recipe SFT checkpoint is copied from the existing Docker volume to `MindLM/runs/sft-0.3b-lr1e5-epoch2-20261128/out/mindlm_sft_streaming_epoch1.pt` and checked against SHA256 `c186f4daaaa5536c6459f722106cca5ffc12b5d6d61e5af00a42260acb65018d`. The original volume is retained; no Docker assets are deleted.

This is a filesystem/source deployment change, not training authorization or runtime validation. No new training is started.
