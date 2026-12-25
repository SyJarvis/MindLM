#!/usr/bin/env python3
"""Execute a fresh sequential cache-off/on gate on the captured h100-03.

Every model run and every final comparison is a separate launcher-attested
process. No output directory is overwritten. Run only on h100-03, for example:

  python3 run_gate_pair.py gate-v5/mindlm mindlm --checkpoint-sha256 SHA
  python3 run_gate_pair.py gate-v5/v4-s16 minidllm-v4 --checkpoint-sha256 SHA --steps 16
  python3 run_gate_pair.py gate-v5/v5-b8-s8 minidllm-v5-b8 --checkpoint-sha256 SHA --steps 8

Use --attestation-only first after a source deployment. --compare revalidates
existing complete off/on artifacts in a live attesting process without model
loading or CUDA initialization. A cache comparison is not the later speed
benchmark; the latter requires warmup, repetitions and all selected prompts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2].resolve(strict=True)
TOKENIZER = "/code/tokenizers/qwen3_tokenizer"
MINDLM_CHECKPOINT = ("/mindlm-assets/runs/pretrain-0.3b-qwentk-10bt-20261214/"
                     "checkpoints/update_00004768")
MINDLM_PERMUTATION = ("/mindlm-assets/runs/pretrain-0.3b-qwentk-10bt-20261214/"
                      "permutations/perm_global_seed1337_epoch0_6e157c76dea13704.npy")
CHECKPOINTS = {
    "mindlm": (MINDLM_CHECKPOINT, "bfcff83bc5adb3a97dfe9d8969dadb9f69df9a07ea09daf070668b4fe4bb7494"),
    "minidllm-v4": ("/weights/minidllm-v4-0.3b-qwentk-step4768.pt",
                     "4d2338add3245d126b85023a82cab30bb64b45970448773f32bb351f0ed7ae34"),
    "minidllm-v5-b8": ("/weights/minidllm-v5-b8-0.3b-qwentk-step4768.pt",
                        "58c212f9b128c0775713634e937dcd67a622e9894c0ed2ba2c9d39c969579e3c"),
}


def invoke(*arguments):
    command = ["python3", str(HERE / "launch_generation_run.py"), str(ROOT), *map(str, arguments)]
    print("__RUN__ " + json.dumps(command), flush=True)
    subprocess.run(command, check=True)


def validate_label(label):
    path = Path(label)
    if path.is_absolute() or ".." in path.parts or len(path.parts) > 4:
        raise ValueError("output label must be a short relative results path")


def base_arguments(label, model, checkpoint_sha, length, warmup, repeats, prompts):
    validate_label(label)
    checkpoint, expected = CHECKPOINTS[model]
    if checkpoint_sha.lower() != expected:
        raise ValueError("checkpoint SHA-256 does not match the frozen model")
    if length < 1 or warmup < 0 or repeats < 1:
        raise ValueError("invalid generation/warmup/repetition budget")
    return ["--model", model, "--checkpoint", checkpoint,
            "--expected-checkpoint-sha256", checkpoint_sha.lower(),
            "--tokenizer", TOKENIZER, "--output-dir", f"/results/{label}",
            "--length", str(length), "--warmup", str(warmup), "--repeats", str(repeats),
            "--precision", "bf16", "--prompt-selection", prompts]


def pair(label, model, checkpoint_sha, steps, length, warmup, repeats, prompts):
    maximum = {"mindlm": 0, "minidllm-v4": 16, "minidllm-v5-b8": 8}[model]
    if model == "mindlm":
        if steps not in (None, 0):
            raise ValueError("mindlm is autoregressive and takes no diffusion steps")
        steps = 0
    elif steps is None:
        steps = maximum
    if steps < 1 and model != "mindlm" or steps > maximum:
        raise ValueError(f"--steps must be in [1,{maximum}] for {model}")
    step_arguments = [] if model == "mindlm" else ["--steps", str(steps)]
    for cache in ("off", "on"):
        arguments = base_arguments(label + "-" + cache, model, checkpoint_sha,
                                   length, warmup, repeats, prompts)
        arguments += ["--cache", cache, *step_arguments]
        if model == "mindlm":
            arguments += ["--permutation", MINDLM_PERMUTATION]
        if cache == "on":
            arguments += ["--verify-against", f"/results/{label}-off/measurements.jsonl"]
        invoke(*arguments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", help="relative results/ directory without -off/-on")
    parser.add_argument("model", choices=tuple(CHECKPOINTS))
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--length", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--prompt-selection", default="0")
    parser.add_argument("--attestation-only", action="store_true")
    parser.add_argument("--compare", action="store_true",
                        help="only re-verify the existing pair, without generating")
    args = parser.parse_args()
    if args.attestation_only:
        if args.compare:
            parser.error("--compare and --attestation-only are exclusive")
        arguments = base_arguments(args.label + "-attestation", args.model,
                                   args.checkpoint_sha256, args.length,
                                   args.warmup, args.repeats, args.prompt_selection)
        invoke(*arguments, "--cache", "off", "--attestation-only")
    elif args.compare:
        off, on = Path(f"/results/{args.label}-off"), Path(f"/results/{args.label}-on")
        output = off.parent / (args.label.rsplit("/", 1)[-1] + "-comparison")
        if output.exists() or (off / "cache-verification.json").exists():
            raise ValueError("refusing to overwrite an existing comparison verdict")
        off_measurements = off / "measurements.jsonl"
        on_measurements = on / "measurements.jsonl"
        invoke("--model", args.model, "--checkpoint", "/unused", "--tokenizer", TOKENIZER,
               "--output-dir", output, "--cache", "off", "--compare-existing",
               on_measurements, off_measurements)
    else:
        pair(args.label, args.model, args.checkpoint_sha256, args.steps,
             args.length, args.warmup, args.repeats, args.prompt_selection)


if __name__ == "__main__":
    main()
