"""Evaluate independent single-turn conversations using the saved chat template."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.eval_common import (add_generation_arguments, add_model_arguments, generate_text,
                              load_model, parse_prompts, render_chat, write_json)

QUESTIONS = (
    "你好",
    "解释什么是机器学习",
    "什么是大语言模型",
    "推荐一些中国的美食",
    '将"你好,世界"翻译为英文',
    "太阳系的8大行星分别是什么",
    "海水为什么是咸的？"
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    add_generation_arguments(parser)
    parser.add_argument("--questions", "--prompts", dest="questions",
                        help="Comma-separated questions, or a file with one question per line")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    questions = parse_prompts(args.questions, QUESTIONS)
    model, tokenizer, metadata = load_model(args)
    results = []
    for index, question in enumerate(questions):
        prompt = render_chat(tokenizer, [{"role": "user", "content": question}])
        reply = generate_text(model, tokenizer, prompt, args, seed=args.seed + index)
        results.append({"question": question, **reply})
        print(f"用户: {question}\n助手: {reply['text']}\n")
    summary = {"questions": len(results), "new_tokens_total": sum(item["new_tokens"] for item in results),
               "eos_hits": sum(item["hit_eos"] for item in results),
               "seed": args.seed, "greedy": args.greedy, "temperature": args.temperature,
               "top_k": args.top_k, "max_new_tokens": args.max_new_tokens}
    payload = {"model": metadata, "summary": summary, "results": results}
    print(json.dumps(summary, ensure_ascii=False))
    write_json(args.json_out, payload)
    return payload


if __name__ == "__main__":
    main()
