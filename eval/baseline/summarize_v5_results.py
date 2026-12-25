#!/usr/bin/env python3
"""Read-only aggregation of already launcher-verified V5 measurement pairs.

This does not perform a fresh host attestation or declare a cache gate. It
requires the trusted verdict made by the online cache-on runner, audits output
shape and pairing, and derives raw-token timing and visible-text statistics.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

EXPECTED = {"model": "minidllm-v5-b8", "precision": "bf16", "device": "cuda:0"}
MODEL_ID = "v5-packed-0.3b-qwentk"


def summarize_pair(parent: Path):
    off = parent.parent / (parent.name + "-off")
    on = parent.parent / (parent.name + "-on")
    verdict = json.loads((on / "cache-verification.json").read_text(encoding="utf-8"))
    if not verdict["exact"] or verdict["mismatches"]:
        raise ValueError(f"{parent.name}: no accepted exact cache verdict")
    metas = [json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
             for directory in (off, on)]
    for meta in metas:
        assert all(meta["config"][key] == value for key, value in EXPECTED.items())
        assert meta["model"]["model_version"] == MODEL_ID
        assert meta["model"]["step"] == 4768
        assert meta["model"]["params"] == 460238400
        assert meta["model"]["model_config"]["block_size"] == 8
        assert meta["model"]["model_config"]["use_time_conditioning"] is False
        assert meta["model"]["checkpoint_kind"] == "pretrain_step"
    assert off != on
    assert metas[0]["config"]["cache"] is False
    assert metas[1]["config"]["cache"] is True
    assert metas[0]["config"]["steps"] == metas[1]["config"]["steps"]
    assert metas[0]["source_sha256"] == metas[1]["source_sha256"]
    output = {"label": parent.name, "paired_outputs": verdict["matched_pairs"],
              "verdict": str(on / "cache-verification.json"), "directions": {}}
    volumes = []
    for direction, directory in zip(("off", "on"), (off, on)):
        rows = [json.loads(line) for line in
                (directory / "measurements.jsonl").read_text(encoding="utf-8").splitlines()]
        keys = [(row["prompt_index"], row["rep"]) for row in rows]
        assert len(rows) == len(set(keys)) == verdict["matched_pairs"]
        assert len({row["prompt_index"] for row in rows}) * 5 == len(rows)
        assert {row["rep"] for row in rows} == set(range(5))
        assert all(len(row["token_ids"]) == row["requested_tokens"] == row["returned_tokens"]
                   for row in rows)
        assert all(row["returned_tokens"] >= row["visible_tokens"] and not row["mask_residue"]
                   for row in rows)
        assert all((row["requested_tokens"] + 7) // 8 == row["blocks"]
                   == len(row["forward_calls_per_block"]) for row in rows)
        assert all(len(row["denoise_trace"]) == sum(row["forward_calls_per_block"])
                   for row in rows)
        volumes.append({key: row["requested_tokens"] for key, row in zip(keys, rows)})
        tps = [row["tokens_per_second"] for row in rows]
        by_prompt = [[row for row in rows if row["prompt_index"] == prompt]
                     for prompt in sorted({row["prompt_index"] for row in rows})]
        output["directions"][direction] = {
            "records": len(rows),
            "prompts": len(by_prompt),
            "requested_tokens": sorted({row["requested_tokens"] for row in rows}),
            "mean_tokens_per_second": statistics.mean(tps),
            "median_tokens_per_second": statistics.median(tps),
            "min_tokens_per_second": min(tps), "max_tokens_per_second": max(tps),
            "mean_of_prompt_median_tokens_per_second": statistics.mean(
                statistics.median(row["tokens_per_second"] for row in group)
                for group in by_prompt),
            "prompt_then_repetition_means": [
                {"prompt_index": group[0]["prompt_index"],
                 "requested_tokens": group[0]["requested_tokens"],
                 "mean_seconds": (mean_seconds := statistics.mean(
                     row["generation_seconds"] for row in group)),
                 "min_seconds": min(row["generation_seconds"] for row in group),
                 "max_seconds": max(row["generation_seconds"] for row in group),
                 "tokens_per_second_from_repetition_mean_seconds":
                     group[0]["requested_tokens"] / mean_seconds,
                 "mean_visible_tokens": statistics.mean(row["visible_tokens"] for row in group),
                 "mean_first_block_seconds": statistics.mean(
                     row["first_block_output_seconds"] for row in group),
                 "max_peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in group),
                 "max_peak_reserved_bytes": max(row["peak_reserved_bytes"] for row in group)}
            for group in by_prompt],
            "mean_visible_tokens": statistics.mean(row["visible_tokens"] for row in rows),
            "eos_rate": statistics.mean(row["hit_eos"] for row in rows),
            "mean_repeat_3gram": statistics.mean(row["repeat_3gram"] for row in rows),
            "mean_repeat_4gram": statistics.mean(row["repeat_4gram"] for row in rows),
            "mean_distinct_ratio": statistics.mean(row["distinct_ratio"] for row in rows),
            "mean_first_block_seconds": statistics.mean(
                row["first_block_output_seconds"] for row in rows),
            "max_peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in rows),
            "max_peak_reserved_bytes": max(row["peak_reserved_bytes"] for row in rows),
            "total_raw_generated_tokens": sum(row["requested_tokens"] for row in rows),
            "source_sha256": metas[direction == "on"]["source_sha256"]["eval/baseline/run_generation_baseline.py"],
            "model": metas[direction == "on"]["model"],
            "host_launch_ids": [meta["host_attestation"]["launch_id"] for meta in metas],
        }
    assert volumes[0] == volumes[1]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, nargs="+",
                        help="Common label of trusted cache-on/-off results (one cache-suffixed directory also accepted).")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quiet", action="store_true", help="write JSON without duplicating it to stdout")
    args = parser.parse_args()
    parents = [path.with_name(path.name.removesuffix("-off").removesuffix("-on"))
               for path in args.pairs]
    payload = {"scope": "single V5-B8 model only; no AR/V4 speedup",
               "raw_tokens": "Fixed generation computation budget. Visible tokens before EOT are separate and not fixed.",
               "first_output": "First full block host observation, not a streaming API token latency.",
               "results": [summarize_pair(path.resolve()) for path in parents]}
    raw = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise ValueError(f"refuse to overwrite {args.output}")
    args.output.write_text(raw, encoding="utf-8")
    if not args.quiet:
        print(raw, end="")


if __name__ == "__main__":
    main()
