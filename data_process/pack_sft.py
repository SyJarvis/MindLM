"""Render an SFT messages-CSV into packed token bins for grouped SFT training.

Rows may carry a ``tools`` column (JSON array of OpenAI-style function schemas).
The MindLM template renders ``<s>assistant`` headers and ``</s>`` turn ends.
It omits tool schemas, counted in ``tools_unrendered``; XML in assistant
message content is still supervised.
"""
import argparse
import csv
import json
import struct
from pathlib import Path

from transformers import AutoTokenizer

REPO = str(Path(__file__).resolve().parents[1])

ASSISTANT_HEADER = "<s>assistant\n"
TURN_END = "</s>"


def render_row(tok, messages):
    """Return the MindLM chat-template text and token IDs for one row."""
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False,
    )
    if not isinstance(text, str):
        text = "".join(block.get("text", "") if isinstance(block, dict) else str(block) for block in text)
    ids = tok(text, add_special_tokens=False).input_ids
    return text, ids


class ToolsParseError(ValueError):
    """A non-empty CSV tools cell is not a valid non-empty schema list."""


def parse_tools(raw):
    """Decode the CSV ``tools`` cell into a non-empty schema list or None.

    Only an empty or whitespace-only cell means "no tools". Any other invalid
    value raises ``ToolsParseError`` so callers cannot silently render it as a
    tools-free row.
    """
    if not raw or not str(raw).strip():
        return None
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ToolsParseError("tools must be valid JSON") from exc
    if not isinstance(value, list) or not value:
        raise ToolsParseError("tools must decode to a non-empty list")
    return value


def assistant_sup_intervals(ids, assistant_ids, turn_end_ids, keep):
    """Supervised intervals in Y=ids[1:] coordinates.

    Each interval covers one assistant body (including ``<tool_call>`` blocks)
    plus its closing ``</s>``, stored as ``[start, length)`` pairs.
    """
    sup = []
    cursor = 0
    while cursor <= keep - len(assistant_ids):
        if ids[cursor:cursor + len(assistant_ids)] != assistant_ids:
            cursor += 1
            continue
        body_start = cursor + len(assistant_ids)
        end = next((i for i in range(body_start, keep - len(turn_end_ids) + 1)
                    if ids[i:i + len(turn_end_ids)] == turn_end_ids), None)
        if end is None:
            break
        # seq index s is target index s-1 in Y; ignore the header itself.
        target_start = max(0, body_start - 1)
        target_end = min(keep - 1, end + len(turn_end_ids) - 1)
        if target_start < target_end:
            sup.append([target_start, target_end - target_start])
        cursor = end + len(turn_end_ids)
    return sup


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=f"{REPO}/data/sft_messages.csv")
    parser.add_argument("--tokenizer", default=f"{REPO}/tokenizers/mindlm_tokenizer")
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--bin", default=f"{REPO}/data/sft_tokens_4096.bin")
    parser.add_argument("--meta", default=f"{REPO}/data/sft_tokens_4096.rows.jsonl")
    parser.add_argument("--stats", default=f"{REPO}/data/sft_tokens_4096.json")
    parser.add_argument("--progress_every", type=int, default=500000)
    args = parser.parse_args(argv)

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    # The turn end must be a vocab token; the assistant header must encode
    # without UNK.
    if TURN_END not in tok.get_vocab():
        raise SystemExit(
            f"tokenizer {args.tokenizer} has no turn-end token {TURN_END!r}"
        )
    header_ids = tok(ASSISTANT_HEADER, add_special_tokens=False).input_ids
    if not header_ids or tok.unk_token_id in header_ids:
        raise SystemExit(
            f"tokenizer {args.tokenizer} cannot encode the assistant header "
            f"{ASSISTANT_HEADER!r}"
        )
    stats = {"total": 0, "errors": 0, "over_long": 0, "tokens": 0, "answer_tokens": 0,
             "rows_with_tools": 0, "tools_parse_errors": 0,
             "tools_unrendered": 0, "template_style": "mindlm"}
    lengths = []

    assistant_ids = header_ids
    turn_end_ids = tok(TURN_END, add_special_tokens=False).input_ids

    out = open(args.bin, "wb")
    meta = open(args.meta, "w", encoding="utf-8")
    with open(args.csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            stats["total"] += 1
            if stats["total"] % args.progress_every == 0:
                print(f"... {stats['total']} rows, over_long={stats['over_long']}", flush=True)
            try:
                tools = parse_tools(row.get("tools"))
            except ToolsParseError:
                stats["tools_parse_errors"] += 1
                continue
            if tools:
                stats["rows_with_tools"] += 1
                stats["tools_unrendered"] += 1
            try:
                messages = json.loads(row["messages"])
                _, ids = render_row(tok, messages)
            except Exception:
                stats["errors"] += 1
                continue
            if len(ids) > args.max_tokens:
                stats["over_long"] += 1
                continue
            keep = len(ids)
            sup = assistant_sup_intervals(ids, assistant_ids, turn_end_ids, keep)
            if not sup:
                stats["errors"] += 1
                continue
            out.write(struct.pack(f"<{keep}I", *ids[:keep]))
            meta.write(json.dumps({
                "off": stats["tokens"],
                "n": keep,
                "sup": sup,
                "src": row.get("source", ""),
            }) + "\n")
            stats["tokens"] += keep
            stats["answer_tokens"] += sum(length for _, length in sup)
            lengths.append(keep)
    out.close()
    meta.close()

    lengths.sort()
    n = len(lengths)
    stats.update({
        "kept": n,
        "mean_len": round(sum(lengths) / n, 1) if n else 0,
        "p50": lengths[n // 2] if n else 0,
        "p90": lengths[int(n * 0.9)] if n else 0,
        "p99": lengths[int(n * 0.99)] if n else 0,
        "max": lengths[-1] if n else 0,
        "le_256": sum(l <= 256 for l in lengths),
        "le_512": sum(256 < l <= 512 for l in lengths),
        "le_1024": sum(512 < l <= 1024 for l in lengths),
        "le_2048": sum(1024 < l <= 2048 for l in lengths),
        "le_4096": sum(2048 < l <= 4096 for l in lengths),
    })
    with open(args.stats, "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
