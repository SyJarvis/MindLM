"""Small, manually reviewed candidate evaluation. Scoring uses only the stdlib."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

DEFAULT_SUITE = Path(__file__).parent / "cases/candidate_suite_v1.json"
WEIGHTS = {"single": 0.3, "multi": 0.3, "tool": 0.4}
COUNTS = {"single": 12, "multi": 6, "tool": 12}
SETTINGS = {"seed": 1337, "greedy": True, "temperature": 0.0, "top_k": 0,
            "max_new_tokens": 256, "max_rounds": 3}
CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
TOOLS = {
    "weather": {"type": "function", "function": {
        "name": "weather", "description": "查询城市当前天气（固定模拟数据）",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"], "additionalProperties": False}}},
    "calculator": {"type": "function", "function": {
        "name": "calculator", "description": "两数算术，operation 为 add/subtract/multiply/divide",
        "parameters": {"type": "object", "properties": {
            "a": {"type": "number"}, "b": {"type": "number"},
            "operation": {"type": "string", "enum": ["add", "subtract", "multiply", "divide"]}},
            "required": ["a", "b", "operation"], "additionalProperties": False}}},
    "inventory": {"type": "function", "function": {
        "name": "inventory", "description": "查询商品库存（固定模拟数据）",
        "parameters": {"type": "object", "properties": {"product": {"type": "string"}},
                       "required": ["product"], "additionalProperties": False}}},
}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def strict_json(text):
    def finite_float(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError(f"nonfinite JSON number: {text}")
        return value

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(text, object_pairs_hook=unique, parse_float=finite_float,
                      parse_constant=lambda s: (_ for _ in ()).throw(ValueError(f"nonfinite JSON: {s}")))


def read_json(path):
    return strict_json(Path(path).read_text(encoding="utf-8"))


def finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def validate_suite(suite):
    if suite.get("version") != "candidate_suite_v1" or not suite.get("provenance"):
        raise ValueError("suite version/provenance required")
    cases = suite.get("cases")
    if not isinstance(cases, list):
        raise ValueError("cases must be a list")
    ids, counts = set(), dict.fromkeys(WEIGHTS, 0)
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("each case must be an object")
        ident, category = case.get("id"), case.get("category")
        if not isinstance(ident, str) or not ident or ident in ids or category not in WEIGHTS:
            raise ValueError("invalid/duplicate case id or category")
        ids.add(ident)
        counts[category] += 1
        turns = case.get("turns")
        if not isinstance(turns, list) or not turns or any(not isinstance(t, str) or not t.strip() for t in turns):
            raise ValueError(f"invalid turns: {ident}")
        if (category == "multi" and len(turns) < 2) or (category != "multi" and len(turns) != 1):
            raise ValueError(f"invalid turn count: {ident}")
        rubric = case.get("rubric")
        if not isinstance(rubric, dict) or set(rubric) != {"0", "0.5", "1"} or any(not isinstance(v, str) or not v.strip() for v in rubric.values()):
            raise ValueError(f"invalid rubric: {ident}")
        names = case.get("tools", [])
        if not isinstance(names, list) or any(not isinstance(n, str) or n not in TOOLS for n in names) or len(set(names)) != len(names):
            raise ValueError(f"invalid tools: {ident}")
        if (category == "tool") != bool(names):
            raise ValueError(f"tools/category mismatch: {ident}")
        failures = case.get("fail_tools", [])
        if not isinstance(failures, list) or any(n not in names for n in failures):
            raise ValueError(f"invalid fail_tools: {ident}")
    if counts != COUNTS:
        raise ValueError(f"expected category counts {COUNTS}; got {counts}")
    return suite


def parse_calls(text):
    blocks = CALL_RE.findall(text)
    remainder = CALL_RE.sub("", text)
    if "<tool_call" in remainder or "</tool_call" in remainder:
        raise ValueError("malformed or unfinished tool_call tags")
    calls = []
    if len(blocks) > 4:
        raise ValueError("too many calls in one round (maximum 4)")
    for block in blocks:
        try:
            call = strict_json(block)
        except (ValueError, TypeError) as exc:
            raise ValueError("invalid tool_call JSON") from exc
        if (not isinstance(call, dict) or not {"name", "arguments"} <= set(call)
                or set(call) - {"name", "arguments", "id"}
                or not isinstance(call["name"], str) or not isinstance(call["arguments"], dict)
                or ("id" in call and not isinstance(call["id"], str))):
            raise ValueError("tool_call requires name:string, arguments:object and optional id:string")
        calls.append(call)
    return calls


def execute_tool(call, case):
    name, args = call["name"], call["arguments"]
    if name not in case.get("tools", []):
        return {"error": f"unknown or unavailable tool: {name}"}
    schema = TOOLS[name]["function"]["parameters"]
    if set(args) - set(schema["properties"]) or set(schema["required"]) - set(args):
        return {"error": "unexpected or missing required arguments"}
    for key, value in args.items():
        prop = schema["properties"][key]
        valid = (isinstance(value, str) and bool(value.strip())) if prop["type"] == "string" else finite_number(value)
        if not valid or ("enum" in prop and value not in prop["enum"]):
            return {"error": f"invalid argument type/value: {key}"}
    if name in case.get("fail_tools", []):
        return {"error": "simulated service unavailable; no data returned"}
    if name == "weather":
        data = {"北京": 18, "上海": 23, "广州": 27}
        return {"city": args["city"], "temperature": data[args["city"]], "unit": "摄氏度"} if args["city"] in data else {"error": "unknown city"}
    if name == "inventory":
        data = {"蓝色笔记本": 7, "红色钢笔": 0}
        return {"product": args["product"], "stock": data[args["product"]]} if args["product"] in data else {"error": "unknown product"}
    a, b, op = args["a"], args["b"], args["operation"]
    if op == "divide" and b == 0:
        return {"error": "division by zero"}
    try:
        result = {"add": lambda: a + b, "subtract": lambda: a - b,
                  "multiply": lambda: a * b, "divide": lambda: a / b}[op]()
        if not math.isfinite(result):
            raise OverflowError
    except (OverflowError, ValueError):
        return {"error": "nonfinite arithmetic result"}
    return {"result": result}


def run_case(case, generate, render):
    """Injected callbacks make history and tool behavior testable without torch."""
    messages, turns = [], []
    tools = [TOOLS[name] for name in case.get("tools", [])]
    for user_text in case["turns"]:
        messages.append({"role": "user", "content": user_text})
        turn = {"user": user_text, "rounds": [], "final": None}
        turns.append(turn)
        for index in range(SETTINGS["max_rounds"]):
            sent = copy.deepcopy(messages)
            reply = generate(render(sent, tools or None))
            text = reply["text"]
            record = {"round": index, "input_messages": sent, "generation": reply,
                      "tool_calls": [], "tool_results": []}
            turn["rounds"].append(record)
            try:
                calls = parse_calls(text)
            except ValueError as exc:
                record["error"] = str(exc)
                messages.append({"role": "assistant", "content": text})
                break
            record["tool_calls"] = calls
            if not calls:
                messages.append({"role": "assistant", "content": text})
                turn["final"] = text
                break
            messages.append({"role": "assistant", "content": CALL_RE.sub("", text).strip(),
                             "tool_calls": [{"type": "function",
                                             "function": {"name": c["name"], "arguments": c["arguments"]},
                                             **({"id": c["id"]} if "id" in c else {})} for c in calls]})
            for call in calls:
                result = execute_tool(call, case)
                record["tool_results"].append({"name": call["name"], "result": result})
                if "error" in result:
                    record.setdefault("errors", []).append(result["error"])
                messages.append({"role": "tool", "name": call["name"], "content": json.dumps(result, ensure_ascii=False),
                                 **({"tool_call_id": call["id"]} if "id" in call else {})})
        else:
            turn["error"] = "max_rounds exhausted without final answer"
    return {"id": case["id"], "category": case["category"], "rubric": case["rubric"],
            "case": copy.deepcopy(case), "turns": turns, "messages": messages}


def review_template(report):
    return {"report_sha256": digest(report), "suite_sha256": report["suite_sha256"],
            "checkpoint_sha256": report["checkpoint_sha256"],
            "generation_fingerprint": report["generation_fingerprint"],
            "reviewer": "", "reviews": [{"id": c["id"], "category": c["category"],
                                         "score": None, "notes": ""} for c in report["results"]]}


def score_report(report, reviews):
    validate_suite(report["suite"])
    if digest(report["suite"]) != report["suite_sha256"]:
        raise ValueError("report suite hash mismatch")
    expected = {c["id"]: c["category"] for c in report["suite"]["cases"]}
    actual = [(c["id"], c["category"]) for c in report["results"]]
    if len(actual) != len(expected) or dict(actual) != expected:
        raise ValueError("report results must contain every suite case exactly once")
    for key in ("suite_sha256", "checkpoint_sha256", "generation_fingerprint"):
        if reviews.get(key) != report[key]:
            raise ValueError(f"review binding mismatch: {key}")
    if reviews.get("report_sha256") != digest(report):
        raise ValueError("review binding mismatch: report_sha256")
    if not isinstance(reviews.get("reviewer"), str) or not reviews["reviewer"].strip():
        raise ValueError("reviewer required (human or assistant identity)")
    totals, counts, seen = dict.fromkeys(WEIGHTS, 0.0), dict.fromkeys(WEIGHTS, 0), set()
    if not isinstance(reviews.get("reviews"), list):
        raise ValueError("reviews must be a list")
    for item in reviews["reviews"]:
        ident, category, score = item.get("id"), item.get("category"), item.get("score")
        if ident not in expected or ident in seen or category != expected[ident]:
            raise ValueError("duplicate/unknown id or wrong category")
        if not finite_number(score) or score not in (0, 0.5, 1):
            raise ValueError(f"score must be 0, 0.5 or 1: {ident}")
        seen.add(ident)
        totals[category] += score
        counts[category] += 1
    if seen != set(expected):
        raise ValueError("all cases require explicit scores; missing reviews")
    means = {key: totals[key] / counts[key] for key in WEIGHTS}
    weighted = sum(WEIGHTS[k] * means[k] for k in WEIGHTS)
    return {"report_sha256": digest(report), "reviewer": reviews["reviewer"],
            "category_means": means, "weights": WEIGHTS, "case_counts": counts,
            "weighted_score": weighted, "score_100": weighted * 100,
            "scale": "weighted_score: 0 to 1; score_100: 0 to 100; manually reviewed per case"}


def generate_report(args):
    suite = validate_suite(read_json(args.suite))
    checkpoint = Path(args.checkpoint).resolve(strict=True)
    if "latest" in checkpoint.name.lower() or "latest" in Path(args.checkpoint).name.lower():
        raise ValueError("latest checkpoints are mutable; copy to a named immutable snapshot first")
    for output in (args.output, args.reviews):
        if Path(output).exists():
            raise FileExistsError(output)
    if Path(args.output).resolve() == Path(args.reviews).resolve():
        raise ValueError("report and reviews must have different paths")
    before = file_hash(checkpoint)
    tokenizer_path = Path(args.tokenizer_path).resolve(strict=True)
    tokenizer_hash = digest({str(p.relative_to(tokenizer_path)): file_hash(p)
                             for p in sorted(tokenizer_path.rglob("*")) if p.is_file()})
    root = str(Path(__file__).resolve().parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    from eval.eval_common import generate_text, load_model, render_chat
    model_args = SimpleNamespace(**{**SETTINGS, "checkpoint": str(checkpoint),
                                   "tokenizer_path": str(tokenizer_path), "config": args.config,
                                   "device": args.device})
    model, tokenizer, metadata = load_model(model_args)
    results = [run_case(case,
                        lambda prompt: generate_text(model, tokenizer, prompt, model_args,
                                                     seed=1337, skip_special_tokens=False),
                        lambda messages, tools: render_chat(tokenizer, messages, tools))
               for case in suite["cases"]]
    if file_hash(checkpoint) != before:
        raise ValueError("checkpoint changed during generation; no report written")
    after_tokenizer = digest({str(p.relative_to(tokenizer_path)): file_hash(p)
                              for p in sorted(tokenizer_path.rglob("*")) if p.is_file()})
    if after_tokenizer != tokenizer_hash:
        raise ValueError("tokenizer changed during generation; no report written")
    generation = {**SETTINGS, "device": args.device, "tokenizer_sha256": tokenizer_hash,
                  "tool_registry_sha256": digest(TOOLS), "evaluator_sha256": file_hash(__file__),
                  "model": metadata}
    report = {"version": "candidate_report_v1", "suite": suite, "suite_sha256": digest(suite),
              "checkpoint_sha256": before, "generation": generation,
              "generation_fingerprint": digest(generation), "results": results}
    write_new(args.output, report)
    write_new(args.reviews, review_template(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="generate unscored responses and a blank review template")
    gen.add_argument("--suite", default=str(DEFAULT_SUITE))
    gen.add_argument("--checkpoint", required=True)
    gen.add_argument("--tokenizer-path", "--tokenizer_path", default=str(Path(__file__).resolve().parent.parent / "tokenizers/mindlm_tokenizer"))
    gen.add_argument("--device", default="cpu")
    gen.add_argument("--config", default="mindlm_0.2b_gdn", help="fallback only for checkpoints lacking config")
    gen.add_argument("--output", required=True)
    gen.add_argument("--reviews", required=True)
    score = sub.add_parser("score", help="aggregate complete, report-bound manual reviews")
    score.add_argument("--report", required=True)
    score.add_argument("--reviews", required=True)
    score.add_argument("--output", required=True)
    valid = sub.add_parser("validate", help="validate suite without torch")
    valid.add_argument("--suite", default=str(DEFAULT_SUITE))
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            generate_report(args)
            print("Generated unscored report and blank reviews; manual review required.")
        elif args.command == "score":
            result = score_report(read_json(args.report), read_json(args.reviews))
            write_new(args.output, result)
            print(json.dumps(result, ensure_ascii=False))
        else:
            validate_suite(read_json(args.suite))
            print("Valid suite: single=12 multi=6 tool=12 (30 cases)")
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
