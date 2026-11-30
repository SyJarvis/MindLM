"""Evaluate multi-turn chat using the model's own preceding answers."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.eval_common import (add_generation_arguments, add_model_arguments, generate_text,
                              load_model, parse_prompts, render_chat, write_json)

CONVERSATIONS = (
    ("你好，我叫小明，我喜欢打篮球。", "我叫什么名字？我喜欢什么运动？"),
    ("我想养一只猫，但是担心照顾不好。", "那它一个月大概要花多少钱？"),
    ("推荐几个适合初学者的编程语言。", "第一个语言学大概要多久？之后能做什么项目？"),
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    add_generation_arguments(parser, max_new_tokens=200)
    parser.add_argument("--questions", "--prompts", dest="questions",
                        help="User turns in one conversation: comma-separated text or a newline-delimited file")
    parser.add_argument("--interactive", action="store_true", help="Chat interactively; enter quit or exit to finish")
    args = parser.parse_args(argv)
    if args.interactive and args.questions is not None:
        parser.error("--interactive and --questions cannot be combined")
    return args


def run_conversation(model, tokenizer, questions, args, *, seed=None):
    messages, turns = [], []
    first_seed = args.seed if seed is None else seed
    for index, question in enumerate(questions):
        messages.append({"role": "user", "content": question})
        prompt = render_chat(tokenizer, messages)
        reply = generate_text(model, tokenizer, prompt, args, seed=first_seed + index)
        messages.append({"role": "assistant", "content": reply["text"]})
        turns.append({"question": question, **reply})
        print(f"用户: {question}\n助手: {reply['text']}\n")
    return {"messages": messages, "turns": turns}


def interactive_questions():
    while True:
        try:
            question = input("用户: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if question.lower() in {"quit", "exit", "q"}:
            return
        if question:
            yield question


def main(argv=None):
    args = parse_args(argv)
    model, tokenizer, metadata = load_model(args)
    conversations = ([interactive_questions()] if args.interactive else
                     [parse_prompts(args.questions, ())] if args.questions is not None else CONVERSATIONS)
    results, next_seed = [], args.seed
    for questions in conversations:
        result = run_conversation(model, tokenizer, questions, args, seed=next_seed)
        next_seed += len(result["turns"])
        results.append(result)
    turns = [turn for result in results for turn in result["turns"]]
    summary = {"conversations": len(results), "turns": len(turns),
               "new_tokens_total": sum(turn["new_tokens"] for turn in turns),
               "eos_hits": sum(turn["hit_eos"] for turn in turns),
               "seed": args.seed, "greedy": args.greedy, "temperature": args.temperature,
               "top_k": args.top_k, "max_new_tokens": args.max_new_tokens}
    payload = {"model": metadata, "summary": summary, "results": results}
    print(json.dumps(summary, ensure_ascii=False))
    write_json(args.json_out, payload)
    return payload


if __name__ == "__main__":
    main()
