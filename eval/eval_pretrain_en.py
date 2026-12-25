"""Probe English raw-text continuation, repetition and EOS for a MindLM checkpoint."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from eval.eval_common import (add_generation_arguments, add_model_arguments, generate_text,
                              load_model, parse_prompts, write_json)

DEFAULT_PROMPTS = (
    "Artificial intelligence is",
    "The capital of France is",
    "Photosynthesis is the process by which",
    "Water boils at",
    "Python is a programming language that",
    "In the 18th century the Industrial Revolution",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    add_generation_arguments(parser, max_new_tokens=100)
    parser.set_defaults(
        config="mindlm_0.3b_qwentk",
        tokenizer_path=str(PROJECT_ROOT / "tokenizers" / "qwen3_tokenizer"),
        temperature=0.7,
        top_p=0.8,
        top_k=20,
    )
    parser.add_argument("--prompts", help="Comma-separated prompts, or a file with one prompt per line")
    parser.add_argument("--show_ids", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    prompts = parse_prompts(args.prompts, DEFAULT_PROMPTS)
    model, tokenizer, metadata = load_model(args)
    results = []
    for index, prompt in enumerate(prompts):
        reply = generate_text(model, tokenizer, prompt, args, seed=args.seed + index)
        distinct = len(set(reply["token_ids"]))
        result = {"prompt": prompt, **reply, "distinct_tokens": distinct,
                  "distinct_ratio": distinct / reply["new_tokens"] if reply["new_tokens"] else 0.0}
        results.append(result)
        print(f"Prompt: {prompt}\nContinuation: {reply['text']}\n"
              f"new_tokens={reply['new_tokens']} hit_eos={reply['hit_eos']}\n")
        if args.show_ids:
            print(f"token_ids={reply['token_ids']}")
    total = sum(item["new_tokens"] for item in results)
    summary = {"prompts": len(results), "total_new_tokens": total,
               "avg_new_tokens": total / len(results),
               "eos_hits": sum(item["hit_eos"] for item in results),
               "distinct_token_ratio": sum(item["distinct_tokens"] for item in results) / total if total else 0.0,
               "seed": args.seed, "greedy": args.greedy, "temperature": args.temperature,
               "top_k": args.top_k, "top_p": args.top_p, "max_new_tokens": args.max_new_tokens}
    payload = {"model": metadata, "summary": summary, "results": results}
    print(json.dumps(summary, ensure_ascii=False))
    write_json(args.json_out, payload)
    return payload


if __name__ == "__main__":
    main()
