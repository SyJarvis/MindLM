"""Render an SFT messages-CSV into packed token bins for grouped SFT training.

Rows may carry a ``tools`` column (JSON array of OpenAI-style function schemas).
The MindLM template retains tool schemas, assistant calls and tool results.
Only assistant bodies and their ``</s>`` turn ends are supervised.
"""
import argparse
import csv
import json
import struct
from pathlib import Path

from transformers import AutoTokenizer
from data_process.sft_stream import (ASSISTANT_HEADER, TURN_END, ToolsParseError, UnknownToolCallError,
                                     encode_sft_record, parse_tools, prepare_messages, render_row)

REPO = str(Path(__file__).resolve().parents[1])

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
             "tools_rendered": 0, "undefined_tool_call_rows": 0, "template_style": "mindlm"}
    lengths = []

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
            try:
                messages = json.loads(row["messages"])
                messages, tools = prepare_messages(messages, tools)
                if tools:
                    stats["rows_with_tools"] += 1
                ids, sup = encode_sft_record(tok, messages, tools)
            except ToolsParseError:
                stats["tools_parse_errors"] += 1
                continue
            except UnknownToolCallError:
                stats["undefined_tool_call_rows"] += 1
                continue
            except Exception:
                stats["errors"] += 1
                continue
            if len(ids) > args.max_tokens:
                stats["over_long"] += 1
                continue
            keep = len(ids)
            if tools:
                stats["tools_rendered"] += 1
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
