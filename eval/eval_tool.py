"""Minimal single-question tool-call check: generate <tool_call>, run a mock tool, feed the result back."""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.eval_common import (add_generation_arguments, add_model_arguments, generate_text,
                              load_model, parse_prompts, render_chat, write_json)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_temperature",
            "description": "获取指定城市的当前温度",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string", "description": "城市名称"}},
                "required": ["location"],
            },
        },
    },
]

# The second question does not need a tool, so it checks that the model answers directly.
QUESTIONS = (
    "北京现在多少度？",
    "你好",
)

TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def execute_tool(name, arguments):
    """Mock implementation; replace with a real call when needed."""
    if name == "get_current_temperature":
        return {"location": arguments.get("location"), "temperature": 26.5, "unit": "celsius"}
    return {"error": f"unknown tool: {name}"}


def parse_tool_calls(text):
    """Parse the {"name", "arguments"} JSON that the chat template writes inside <tool_call> tags."""
    calls = []
    for block in TOOL_CALL_RE.findall(text):
        try:
            call = json.loads(block)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid tool_call JSON: {exc}") from None
        if not isinstance(call, dict) or not isinstance(call.get("name"), str):
            raise ValueError(f"tool_call without a string name: {block!r}")
        if not isinstance(call.get("arguments", {}), dict):
            raise ValueError(f"tool_call arguments must be an object: {block!r}")
        calls.append({"name": call["name"], "arguments": call.get("arguments", {})})
    return calls


def run_tool_dialogue(model, tokenizer, question, args, *, max_rounds=3):
    messages = [{"role": "user", "content": question}]
    rounds = []
    for round_index in range(max_rounds):
        prompt = render_chat(tokenizer, messages, tools=TOOLS)
        reply = generate_text(model, tokenizer, prompt, args, seed=args.seed + round_index)
        record = {"round": round_index, **reply}
        rounds.append(record)
        try:
            calls = parse_tool_calls(reply["text"])
        except ValueError as exc:
            record["error"] = str(exc)
            return {"final": None, "rounds": rounds}
        if not calls:
            return {"final": reply["text"], "rounds": rounds}

        content = TOOL_CALL_RE.sub("", reply["text"]).strip()
        messages.append({
            "role": "assistant",
            "content": content,
            "tool_calls": [{"type": "function", "function": call} for call in calls],
        })
        record["tool_results"] = []
        for call in calls:
            result = execute_tool(call["name"], call["arguments"])
            record["tool_results"].append({"name": call["name"], "result": result})
            messages.append({"role": "tool", "name": call["name"],
                             "content": json.dumps(result, ensure_ascii=False)})
    return {"final": None, "rounds": rounds}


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
    for question in questions:
        dialogue = run_tool_dialogue(model, tokenizer, question, args)
        results.append({"question": question, **dialogue})
        print(f"用户: {question}\n最终回复: {dialogue['final']}")
        for record in dialogue["rounds"]:
            if record.get("tool_results"):
                print(f"  第{record['round']}轮工具调用: {record['tool_results']}")
            if record.get("error"):
                print(f"  第{record['round']}轮解析失败: {record['error']}")
        print()
    summary = {"questions": len(results),
               "tool_rounds": sum(1 for item in results for r in item["rounds"] if r.get("tool_results")),
               "parse_errors": sum(1 for item in results for r in item["rounds"] if r.get("error")),
               "final_answers": sum(1 for item in results if item["final"] is not None),
               "seed": args.seed, "greedy": args.greedy, "temperature": args.temperature,
               "top_k": args.top_k, "max_new_tokens": args.max_new_tokens}
    payload = {"model": metadata, "tools": TOOLS, "summary": summary, "results": results}
    print(json.dumps(summary, ensure_ascii=False))
    write_json(args.json_out, payload)
    return payload


if __name__ == "__main__":
    main()
