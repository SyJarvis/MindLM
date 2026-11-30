"""Evaluate token-weighted held-out perplexity on validated packed data."""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_process.pretrain_stream import resolve_boundary_token
from dataset import PackedPretrainDataset
from eval.eval_common import add_model_arguments, load_model, write_json
from pretrain import evaluate, validate_dataset_boundary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--packed_prefix", required=True, help="Held-out <prefix>.bin/.json")
    parser.add_argument("--num_records", type=int, default=256, help="Leading records to evaluate; 0 = all")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--loss_chunk_tokens", type=int, default=256)
    parser.add_argument("--boundary_token", default=None, help="Defaults to the tokenizer EOS token")
    args = parser.parse_args(argv)
    if args.num_records < 0 or args.batch_size < 1 or args.loss_chunk_tokens < 1:
        parser.error("num_records must be non-negative; batch_size and loss_chunk_tokens must be positive")
    return args


def evaluate_ppl(model, tokenizer, args):
    prefix = Path(args.packed_prefix)
    metadata = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
    length = metadata.get("sequence_length")
    if type(length) is not int or not 1 <= length <= model.config.max_seq_len:
        raise ValueError(f"packed sequence_length {length!r} must be positive and within model context {model.config.max_seq_len}")
    boundary, boundary_id = resolve_boundary_token(tokenizer, args.boundary_token)
    dataset = PackedPretrainDataset(prefix, length, len(tokenizer), boundary_token=boundary)
    validate_dataset_boundary(dataset, boundary_id)
    records = min(args.num_records, len(dataset)) if args.num_records else len(dataset)
    loader = DataLoader(Subset(dataset, range(records)), batch_size=args.batch_size, shuffle=False, num_workers=0)
    device = torch.device(args.device)
    metrics = evaluate(model, loader, device, "bfloat16" if device.type == "cuda" else "float32",
                       args.loss_chunk_tokens)
    mean_nll = metrics["val_loss"]
    return {"heldout_prefix": str(prefix), "records": records,
            "tokens": metrics["val_supervised_tokens"], "mean_nll": mean_nll, "ppl": math.exp(mean_nll)}


def main(argv=None):
    args = parse_args(argv)
    model, tokenizer, metadata = load_model(args)
    summary = evaluate_ppl(model, tokenizer, args)
    payload = {"model": metadata, **summary}
    print(json.dumps(summary, ensure_ascii=False))
    write_json(args.json_out, payload)
    return payload


if __name__ == "__main__":
    main()
