#!/usr/bin/env python3
"""Materialize deterministic JSONL pretraining records for offline training."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from data_process.pretrain_stream import StreamingPretrainLoader, resolve_boundary_token

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_JSONL = "data/pretrain_t2t.jsonl"
DEFAULT_TOKENIZER_PATH = REPOSITORY_ROOT / "tokenizers" / "qwen3_tokenizer"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def tokenizer_fingerprint(path):
    path = Path(path).resolve()
    files = {}
    for item in sorted(path.rglob('*')):
        if item.is_symlink():
            raise ValueError(f'Tokenizer symlinks are not supported: {item}')
        if item.is_file():
            files[item.relative_to(path).as_posix()] = {
                'size_bytes': item.stat().st_size,
                'sha256': sha256_file(item),
            }
    if not files:
        raise ValueError(f'Empty tokenizer directory: {path}')
    serialized = json.dumps(files, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return {'path': str(path), 'files': files, 'sha256': hashlib.sha256(serialized).hexdigest()}


def load_tokenizer(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path), local_files_only=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_jsonl", type=Path, default=Path(DEFAULT_INPUT_JSONL))
    parser.add_argument("--tokenizer_path", type=Path, default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--max_seq_len", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--heldout_ppm", type=int, default=5000)
    parser.add_argument("--prefix_chars", type=int, default=30)
    parser.add_argument("--shuffle_window", type=int, default=1024)
    parser.add_argument("--boundary_token", default=None, help="Defaults to Qwen <|endoftext|> when declared special, otherwise tokenizer EOS")
    args = parser.parse_args(argv)
    if min(args.max_seq_len, args.prefix_chars, args.shuffle_window) < 1:
        parser.error("sequence length, prefix length and shuffle window must be positive")
    if not 0 < args.heldout_ppm < 1_000_000:
        parser.error("heldout_ppm must be between 1 and 999999")
    return args


def prepare(args):
    input_path = Path(args.input_jsonl).resolve()
    tokenizer_path = Path(args.tokenizer_path).resolve()
    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite output directory: {output_dir}")
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    input_stat = input_path.stat()
    input_info = {"path": str(input_path), "size_bytes": input_stat.st_size,
                  "sha256": sha256_file(input_path)}
    tokenizer_info = tokenizer_fingerprint(tokenizer_path)
    tokenizer = load_tokenizer(tokenizer_path)
    boundary, boundary_id = resolve_boundary_token(tokenizer, args.boundary_token)
    loader = StreamingPretrainLoader(
        input_path, tokenizer, seq_len=args.max_seq_len, seed=args.seed,
        heldout_ppm=args.heldout_ppm, prefix_chars=args.prefix_chars,
        window_rows=args.shuffle_window, boundary_token_id=boundary_id,
    )
    manifest = {
        "format": "mindlm_pretrain_jsonl_v1", "status": "complete",
        "input": input_info, "tokenizer": tokenizer_info,
        "parameters": {"max_seq_len": args.max_seq_len, "seed": args.seed,
                       "heldout_ppm": args.heldout_ppm, "prefix_chars": args.prefix_chars,
                       "shuffle_window": args.shuffle_window, "boundary_token": boundary},
        "splits": {},
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # Publish a directory containing both valid splits and its manifest together.
    # A failure removes staging files and leaves no completed output directory.
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}.", dir=output_dir.parent) as temporary:
        staging = Path(temporary)
        for split in ("train", "heldout"):
            digest = hashlib.sha256()
            records = 0
            with (staging / f"{split}.bin").open("wb", buffering=1024 * 1024) as stream:
                for record in loader.stream(split):
                    encoded = np.asarray(record, dtype="<u4").tobytes()
                    stream.write(encoded)
                    digest.update(encoded)
                    records += 1
            if not records:
                raise ValueError(f"{split} contains no full packed sequence")
            metadata = {
                "format": "mindlm_packed_pretrain_v1", "dtype": "<u4", "loss_mask_dtype": "uint8",
                "sequence_length": args.max_seq_len, "tokens_per_record": args.max_seq_len + 1,
                "tokenizer_vocab_size": len(tokenizer), "boundary_token": boundary,
                "boundary_token_id": boundary_id, "add_boundary": True,
                "split": split, "seed": args.seed, "heldout_ppm": args.heldout_ppm,
                "prefix_chars": args.prefix_chars, "window_rows": args.shuffle_window,
                "source_jsonl": str(input_path), "source_sha256": input_info["sha256"],
                "tokenizer_sha256": tokenizer_info["sha256"],
                **dict(loader.stats),
                "supervised_tokens": records * args.max_seq_len,
                "size_bytes": (staging / f"{split}.bin").stat().st_size,
                "sha256": digest.hexdigest(),
            }
            assert metadata["packed_tokens"] + metadata["discarded_tail_tokens"] == metadata["stream_tokens"]
            (staging / f"{split}.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
            manifest["splits"][split] = metadata
            print(f"{split}: {records} records; {metadata['discarded_tail_tokens']} tail tokens discarded", flush=True)
        final_stat = input_path.stat()
        if (final_stat.st_size, final_stat.st_mtime_ns) != (input_stat.st_size, input_stat.st_mtime_ns):
            raise ValueError("Input JSONL changed during packing")
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        if output_dir.exists():
            raise FileExistsError(f"Refusing to overwrite output directory: {output_dir}")
        os.rename(staging, output_dir)
    return manifest


def main(argv=None):
    args = parse_args(argv)
    prepare(args)
    print(f"Packed pretraining data saved to {args.output_dir}")


if __name__ == "__main__":
    main()
