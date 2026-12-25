"""CLI entry points for MindLM indexed training pipeline (prep, prep-tokens, eligibility, bench-io, train)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Optional, Sequence

from pipeline.backends import OrderedPrefetchIterator
from pipeline.parquet_stream import (
    ParquetPretrainRankStream,
    ParquetSourceSpec,
    ParquetStreamBackend,
    prepare_parquet_stream_manifest,
)
from pipeline.prep import PrepConfig, SourceSpec, build_eligibility_table, prepare_jsonl_index
from pipeline.sampling import generate_epoch_permutation
from pipeline.token_store import (
    CorpusInputSpec,
    TokenPrepConfig,
    open_indexed_backend,
    prepare_token_index,
)


def _cmd_prep(args: argparse.Namespace) -> int:
    sources = []
    for item in args.input:
        parts = item.split("::")
        path = parts[0]
        source_name = parts[1] if len(parts) > 1 and parts[1] else Path(path).stem
        domain = parts[2] if len(parts) > 2 and parts[2] else source_name
        sources.append(SourceSpec(path=path, source_name=source_name, domain=domain))
    cfg = PrepConfig(
        task=args.task,
        split_seed=args.split_seed,
        val_ppm=args.val_ppm,
        test_ppm=args.test_ppm,
        validation_max_records=args.validation_max_records,
        min_validation_per_domain=args.min_validation_per_domain,
        group_prefix_chars=args.group_prefix_chars,
        num_buckets=args.num_buckets,
        num_workers=args.num_workers,
    )
    manifest = prepare_jsonl_index(sources, args.out_dir, config=cfg)
    print(json.dumps(manifest["counts"], indent=2, sort_keys=True))
    return 0


def _cmd_prep_tokens(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    inputs = []
    for item in args.input:
        parts = item.split("::")
        path = parts[0]
        source_name = parts[1] if len(parts) > 1 and parts[1] else Path(path).stem
        domain = parts[2] if len(parts) > 2 and parts[2] else source_name
        inputs.append(
            CorpusInputSpec(
                path=path,
                source_name=source_name,
                domain=domain,
                text_column=args.text_column,
                domain_column=args.domain_column,
                source_column=args.source_column,
                group_column=args.group_column,
            )
        )
    cfg = TokenPrepConfig(
        split_seed=args.split_seed,
        val_ppm=args.val_ppm,
        test_ppm=args.test_ppm,
        validation_max_records=args.validation_max_records,
        min_validation_per_domain=args.min_validation_per_domain,
        group_prefix_chars=args.group_prefix_chars,
        dedup=not args.no_dedup,
        num_buckets=args.num_buckets,
        num_workers=args.num_workers,
        tokenize_batch_size=args.tokenize_batch_size,
        parquet_batch_size=args.parquet_batch_size,
    )
    manifest = prepare_token_index(
        inputs=inputs,
        out_dir=args.out_dir,
        tokenizer=tokenizer,
        tokenizer_path=args.tokenizer_path,
        config=cfg,
    )
    print(json.dumps(manifest["counts"], indent=2, sort_keys=True))
    return 0


def _cmd_prep_parquet_stream(args: argparse.Namespace) -> int:
    sources = []
    for item in args.input:
        parts = item.split("::")
        path = parts[0]
        source_name = parts[1] if len(parts) > 1 and parts[1] else Path(path).stem
        domain = parts[2] if len(parts) > 2 and parts[2] else source_name
        sources.append(
            ParquetSourceSpec(
                path=path,
                source_name=source_name,
                domain=domain,
                text_column=args.text_column,
                val_holdout_files=args.val_holdout_files,
            )
        )
    manifest = prepare_parquet_stream_manifest(
        sources=sources,
        out_dir=args.out_dir,
        val_docs_per_source=args.val_docs_per_source,
        split_seed=args.split_seed,
    )
    print(json.dumps(manifest["counts"], indent=2, sort_keys=True))
    return 0


def _parse_source_weights(raw: Optional[str], source_names: Sequence[str]) -> Optional[dict[int, float]]:
    if not raw:
        return None
    name_to_id = {name: idx for idx, name in enumerate(source_names)}
    weights: dict[int, float] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"invalid --source_weights entry {part!r}; expected name=weight or id=weight")
        key, val_str = part.split("=", 1)
        key = key.strip()
        val = float(val_str.strip())
        if val <= 0:
            raise ValueError(f"source weight for {key!r} must be positive")
        if key in name_to_id:
            sid = name_to_id[key]
        elif key.isdigit():
            sid = int(key)
        else:
            raise ValueError(f"unknown source {key!r}; available sources: {list(source_names)}")
        weights[sid] = val
    return weights or None


def _cmd_eligibility(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    manifest = build_eligibility_table(
        index_dir=args.index_dir,
        tokenizer=tokenizer,
        max_seq_len=args.max_seq_len,
        tokenizer_path=args.tokenizer_path,
        out_dir=args.out_dir,
        boundary_token=args.boundary_token,
    )
    print(json.dumps(manifest["splits"], indent=2, sort_keys=True))
    return 0


def _cmd_bench_io(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    tokenizer = (
        AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
        if args.tokenizer_path
        else None
    )
    with open_indexed_backend(args.index_dir, tokenizer=tokenizer, tokenizer_path=args.tokenizer_path) as backend:
        if isinstance(backend, ParquetStreamBackend):
            if tokenizer is None:
                raise ValueError("--tokenizer_path is required for bench-io on parquet_stream")
            from data_process.pretrain_stream import resolve_boundary_token

            boundary_id = resolve_boundary_token(tokenizer)[1]
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else boundary_id
            sw = _parse_source_weights(getattr(args, "source_weights", None), backend.source_names)
            stream = ParquetPretrainRankStream(
                backend=backend,
                tokenizer=tokenizer,
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                boundary_token_id=boundary_id,
                pad_token_id=pad_id,
                seed=args.seed,
                epoch=0,
                rank=0,
                world_size=1,
                source_weights=sw,
                prefetch_batches=args.max_inflight if args.num_workers > 0 else 0,
            )
            t0 = time.monotonic()
            total_tok = 0
            batches = 0
            dom_tok: dict[str, int] = {d: 0 for d in backend.domain_names}
            try:
                for _ in range(args.max_samples):
                    batch = stream.next_microbatch()
                    if batch is None:
                        break
                    batches += 1
                    total_tok += int(batch["supervised_tokens"])
                    for did, cnt in batch["domain_token_counts"].items():
                        dom_tok[backend.domain_names[int(did)]] += int(cnt)
            finally:
                stream.close()
            dt = max(time.monotonic() - t0, 1e-9)
            print(
                json.dumps(
                    {
                        "index_dir": str(args.index_dir),
                        "backend_type": backend.backend_type,
                        "batches": batches,
                        "batch_size": args.batch_size,
                        "seq_len": args.seq_len,
                        "total_tokens": total_tok,
                        "elapsed_seconds": dt,
                        "tokens_per_second": total_tok / dt,
                        "domain_tokens": dom_tok,
                        "domain_ratios": {
                            k: (v / total_tok if total_tok > 0 else 0.0) for k, v in dom_tok.items()
                        },
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        train_ids = backend.get_split_ids("train")
        plan = generate_epoch_permutation(train_ids, seed=args.seed, epoch=0)
        limit = min(args.max_samples, len(plan.sequence))
        subset = plan.sequence[:limit]

        def read_and_opt_tokenize(idx: int) -> int:
            if backend.provides_tokens:
                ids, _sid, _did = backend.read_tokens(idx)
                return len(ids)
            doc = backend.read_document(idx)
            if tokenizer is None:
                return len(doc.get("text", ""))
            if backend.manifest["task"] == "pretrain":  # type: ignore[attr-defined]
                return len(tokenizer(doc["text"], add_special_tokens=False)["input_ids"])
            return sum(len(m["content"]) for m in doc["messages"])

        t0 = time.monotonic()
        total_units = 0
        count = 0
        it = OrderedPrefetchIterator(
            subset,
            read_and_opt_tokenize,
            num_workers=args.num_workers,
            max_inflight=args.max_inflight,
        )
        for _lp, _idx, units in it:
            total_units += units
            count += 1
        dt = max(time.monotonic() - t0, 1e-9)
        print(
            json.dumps(
                {
                    "index_dir": str(args.index_dir),
                    "backend_type": backend.backend_type,
                    "samples": count,
                    "num_workers": args.num_workers,
                    "max_inflight": args.max_inflight,
                    "tokenized": backend.provides_tokens or (tokenizer is not None),
                    "elapsed_seconds": dt,
                    "samples_per_second": count / dt,
                    "units_per_second": total_units / dt,
                },
                indent=2,
                sort_keys=True,
            )
        )
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    import torch
    import torch.distributed as dist
    from transformers import AutoTokenizer

    from pipeline.trainer import IndexedPipelineTrainer, TrainerConfig
    from training_utils import build_model_config

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    dist_initialized = False

    cuda_available = torch.cuda.is_available()
    use_cuda = cuda_available and (args.device is None or args.device != "cpu")
    if world_size > 1:
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = f"cuda:{local_rank}"
            dist_backend = "nccl"
        else:
            device = args.device or "cpu"
            dist_backend = "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=dist_backend)
            dist_initialized = True
        rank = dist.get_rank()
    else:
        device = args.device if args.device is not None else (f"cuda:{local_rank}" if cuda_available else "cpu")

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
        model_config = build_model_config(args.model_config, tokenizer=tokenizer)
        if args.gradient_checkpointing is not None:
            model_config.gradient_checkpointing = args.gradient_checkpointing

        max_seq_len = args.max_seq_len if args.max_seq_len is not None else int(model_config.max_seq_len)
        eval_batch_size = args.eval_batch_size if args.eval_batch_size is not None else args.batch_size
        trainer_cfg = TrainerConfig(
            task=args.task,
            max_seq_len=max_seq_len,
            batch_size=args.batch_size,
            accumulation_steps=args.accumulation_steps,
            epochs=args.epochs,
            max_updates=args.max_updates,
            schedule_updates=args.schedule_updates,
            warmup_updates=args.warmup_updates,
            learning_rate=args.learning_rate,
            min_lr_ratio=args.min_lr_ratio,
            lr_schedule=args.lr_schedule,
            wsd_decay_updates=args.wsd_decay_updates,
            wsd_decay_shape=args.wsd_decay_shape,
            weight_decay=args.weight_decay,
            adam_beta1=args.adam_beta1,
            adam_beta2=args.adam_beta2,
            grad_clip=args.grad_clip,
            loss_chunk_tokens=args.loss_chunk_tokens,
            dtype=args.dtype,
            zero_stage=args.zero_stage,
            seed=args.seed,
            tail_policy=args.tail_policy,
            num_workers=args.num_workers,
            max_inflight=args.max_inflight,
            eval_interval=args.eval_interval,
            save_interval=args.save_interval,
            eval_batch_size=eval_batch_size,
            log_interval=args.log_interval,
            device=device,
            torch_compile=args.compile,
            use_wandb_offline=args.use_wandb_offline,
            wandb_project=args.wandb_project,
            wandb_run_name=args.wandb_run_name,
            wandb_run_id=args.wandb_run_id,
        )

        with open_indexed_backend(
            args.index_dir,
            eligibility_dir=args.eligibility_dir,
            tokenizer=tokenizer,
            tokenizer_path=args.tokenizer_path,
        ) as backend:
            parsed_source_weights = _parse_source_weights(args.source_weights, backend.source_names)
            if parsed_source_weights is not None:
                trainer_cfg = TrainerConfig(
                    **{
                        **trainer_cfg.__dict__,
                        "source_weights": parsed_source_weights,
                        "mixing_mode": (
                            "natural"
                            if isinstance(backend, ParquetStreamBackend)
                            else "weighted_with_replacement"
                        ),
                    }
                )
            trainer = IndexedPipelineTrainer(
                model_config=model_config,
                trainer_config=trainer_cfg,
                backend=backend,
                tokenizer=tokenizer,
                out_dir=args.out_dir,
                tokenizer_path=args.tokenizer_path,
                resume_from=args.resume_from,
                weights_only=args.weights_only,
                allow_lr_schedule_override=args.allow_lr_schedule_override,
                allow_accumulation_override=args.allow_accumulation_override,
            )
            summary = trainer.train()
        if rank == 0:
            print(json.dumps(summary, indent=2, sort_keys=True))
    finally:
        if dist_initialized and dist.is_initialized():
            dist.destroy_process_group()
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MindLM indexed training pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prep", help="Build immutable JSONL mmap index and manifests")
    p_prep.add_argument("--input", action="append", required=True, help="path[::source_name[::domain]]")
    p_prep.add_argument("--out_dir", required=True)
    p_prep.add_argument("--task", choices=("pretrain", "sft"), default="pretrain")
    p_prep.add_argument("--split_seed", type=int, default=1337)
    p_prep.add_argument("--val_ppm", type=int, default=5000)
    p_prep.add_argument("--test_ppm", type=int, default=5000)
    p_prep.add_argument("--validation_max_records", type=int, default=None)
    p_prep.add_argument("--min_validation_per_domain", type=int, default=0)
    p_prep.add_argument("--group_prefix_chars", type=int, default=None)
    p_prep.add_argument("--num_buckets", type=int, default=32)
    p_prep.add_argument("--num_workers", type=int, default=1)
    p_prep.set_defaults(func=_cmd_prep)

    p_tok = sub.add_parser(
        "prep-tokens",
        help="Build sharded document-level uint32 token store directly from Parquet/JSONL inputs",
    )
    p_tok.add_argument("--input", action="append", required=True, help="file_or_dir[::source_name[::domain]]")
    p_tok.add_argument("--out_dir", required=True)
    p_tok.add_argument("--tokenizer_path", required=True)
    p_tok.add_argument("--text_column", default="text")
    p_tok.add_argument("--domain_column", default="domain")
    p_tok.add_argument("--source_column", default="source")
    p_tok.add_argument("--group_column", default="group_id")
    p_tok.add_argument("--split_seed", type=int, default=1337)
    p_tok.add_argument("--val_ppm", type=int, default=5000)
    p_tok.add_argument("--test_ppm", type=int, default=5000)
    p_tok.add_argument("--validation_max_records", type=int, default=None)
    p_tok.add_argument("--min_validation_per_domain", type=int, default=0)
    p_tok.add_argument("--group_prefix_chars", type=int, default=None)
    p_tok.add_argument("--no_dedup", action="store_true", help="Single-pass tokenize without cross-file dedup")
    p_tok.add_argument("--num_buckets", type=int, default=32)
    p_tok.add_argument("--num_workers", type=int, default=1)
    p_tok.add_argument("--tokenize_batch_size", type=int, default=256)
    p_tok.add_argument("--parquet_batch_size", type=int, default=4096)
    p_tok.set_defaults(func=_cmd_prep_tokens)

    p_pq = sub.add_parser(
        "prep-parquet-stream",
        help="Scan Parquet footers and create an online row-group streaming manifest + frozen validation docs",
    )
    p_pq.add_argument("--input", action="append", required=True, help="file_or_dir[::source_name[::domain]]")
    p_pq.add_argument("--out_dir", required=True)
    p_pq.add_argument("--text_column", default="text")
    p_pq.add_argument("--val_holdout_files", type=int, default=1)
    p_pq.add_argument("--val_docs_per_source", type=int, default=512)
    p_pq.add_argument("--split_seed", type=int, default=1337)
    p_pq.set_defaults(func=_cmd_prep_parquet_stream)

    p_elig = sub.add_parser("eligibility", help="Build frozen tokenizer eligibility table")
    p_elig.add_argument("--index_dir", required=True)
    p_elig.add_argument("--tokenizer_path", required=True)
    p_elig.add_argument("--max_seq_len", type=int, required=True)
    p_elig.add_argument("--out_dir", default=None)
    p_elig.add_argument("--boundary_token", default=None)
    p_elig.set_defaults(func=_cmd_eligibility)

    p_bench = sub.add_parser("bench-io", help="Benchmark indexed random pread (jsonl_indexed or token_indexed)")
    p_bench.add_argument("--index_dir", required=True)
    p_bench.add_argument("--tokenizer_path", default=None)
    p_bench.add_argument("--max_samples", type=int, default=2000)
    p_bench.add_argument("--num_workers", type=int, default=4)
    p_bench.add_argument("--max_inflight", type=int, default=32)
    p_bench.add_argument("--seed", type=int, default=1337)
    p_bench.add_argument("--batch_size", type=int, default=16)
    p_bench.add_argument("--seq_len", type=int, default=2048)
    p_bench.add_argument("--source_weights", default=None)
    p_bench.set_defaults(func=_cmd_bench_io)

    p_train = sub.add_parser("train", help="Run indexed pretrain/SFT training (single-process or torchrun DDP)")
    p_train.add_argument("--index_dir", required=True)
    p_train.add_argument("--out_dir", required=True)
    p_train.add_argument("--model_config", required=True)
    p_train.add_argument("--tokenizer_path", required=True)
    p_train.add_argument("--task", choices=("pretrain", "sft"), default="pretrain")
    p_train.add_argument(
        "--eligibility_dir",
        default=None,
        help="Optional frozen eligibility directory for SFT/filtered training",
    )
    p_train.add_argument("--max_seq_len", type=int, default=None)
    p_train.add_argument("--batch_size", type=int, default=2)
    p_train.add_argument("--accumulation_steps", type=int, default=1)
    p_train.add_argument("--epochs", type=int, default=1)
    p_train.add_argument("--max_updates", type=int, default=None)
    p_train.add_argument("--schedule_updates", type=int, default=100)
    p_train.add_argument("--warmup_updates", type=int, default=10)
    p_train.add_argument("--learning_rate", type=float, default=5e-4)
    p_train.add_argument("--min_lr_ratio", type=float, default=0.1)
    p_train.add_argument("--lr_schedule", choices=("cosine", "wsd"), default="cosine")
    p_train.add_argument("--wsd_decay_updates", type=int, default=0)
    p_train.add_argument("--wsd_decay_shape", choices=("inv_sqrt", "linear", "cosine"), default="inv_sqrt")
    p_train.add_argument("--weight_decay", type=float, default=0.1)
    p_train.add_argument("--adam_beta1", type=float, default=0.9)
    p_train.add_argument("--adam_beta2", type=float, default=0.95)
    p_train.add_argument("--grad_clip", type=float, default=1.0)
    p_train.add_argument("--loss_chunk_tokens", type=int, default=256)
    p_train.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    p_train.add_argument("--zero_stage", type=int, choices=(0, 1), default=0)
    p_train.add_argument("--seed", type=int, default=1337)
    p_train.add_argument("--tail_policy", choices=("drop", "pad"), default="drop")
    p_train.add_argument("--num_workers", type=int, default=0)
    p_train.add_argument("--max_inflight", type=int, default=16)
    p_train.add_argument("--eval_interval", type=int, default=0)
    p_train.add_argument("--save_interval", type=int, default=0)
    p_train.add_argument("--eval_batch_size", type=int, default=None)
    p_train.add_argument("--log_interval", type=int, default=1)
    p_train.add_argument("--gradient_checkpointing", choices=("off", "linear_attn", "all"), default=None)
    p_train.add_argument("--resume_from", default=None)
    p_train.add_argument("--weights_only", action="store_true")
    p_train.add_argument(
        "--allow_lr_schedule_override",
        action="store_true",
        help="Allow changing LR/schedule fields on strict resume while still checking model/data/batch contracts",
    )
    p_train.add_argument(
        "--allow_accumulation_override",
        action="store_true",
        help="Allow changing accumulation_steps on strict resume while keeping microbatch/data cursor continuity",
    )
    p_train.add_argument("--use_wandb_offline", action="store_true")
    p_train.add_argument("--wandb_project", default="MindLM-Pipeline")
    p_train.add_argument("--wandb_run_name", default=None)
    p_train.add_argument("--wandb_run_id", default=None)
    p_train.add_argument("--device", default=None)
    p_train.add_argument(
        "--source_weights",
        default=None,
        help="Optional comma-separated source weights, e.g. 'fineweb-edu-dedup=0.85,cosmopedia-v2=0.15'",
    )
    p_train.add_argument("--compile", action="store_true", help="Enable torch.compile on the training model")
    p_train.set_defaults(func=_cmd_train)

    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
