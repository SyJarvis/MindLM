#!/usr/bin/env python3
"""Frozen, batch-one generation benchmark for MindLM AR and MiniDLLM.

One process loads one model/configuration. No training state is modified.
Use run_cache_gate.py to compare independent cache-on/cache-off processes
exactly before accepting formal timing.

Timing uses greedy fixed-length raw-continuation decoding. EOS never shortens
timed generation: MiniDLLM passes no EOS ID because even early_eos=False
truncates at a block end. Standard prefix-KV is enabled for both implementations
(not an AR-like incremental cache for the active MiniDLLM block).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

THIS_DIR = Path(__file__).resolve().parent
VENDOR = THIS_DIR / "vendor"
MINDLM_ROOT = THIS_DIR.parents[1]
if str(VENDOR) in sys.path:
    sys.path.remove(str(VENDOR))
sys.path.insert(0, str(VENDOR))
if str(MINDLM_ROOT) not in sys.path:
    sys.path.insert(1, str(MINDLM_ROOT))

MODEL_VERSIONS = {
    "minidllm-v4": "v4-packed-0.3b-qwentk",
    "minidllm-v5-b8": "v5-packed-0.3b-qwentk",
}
PERMUTATION_SHA256 = "ebd9af5887f3c20d04f5dd524223d76699e45808daa37e6d800e2cf72d2507c5"
EOT_ID = 151643
VOCAB_SIZE = 151669
MASK_ID = 151669
INPUT_TOKENS = 9_999_220_736
EXPECTED_HOSTNAME = "reexen-h100-03"
EXPECTED_IMAGE_ID = "sha256:a199eb7de4e36e74105a2db39928f93a2b166f9892c101582ad88e4ba54ac78c"
EXPECTED_GPU0_UUID = "GPU-4013b751-17e0-4ac6-0d1c-b3ddfd7a9200"


def host_attestation():
    """Verify env declarations against an active host launcher via read-only host proc."""
    from verify_host_attestation import validate_host_attestation
    path = Path(os.environ.get("BENCHMARK_ATTESTATION", THIS_DIR / "host-attestation.json"))
    record = json.loads(path.read_text(encoding="utf-8"))
    return validate_host_attestation(record)


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("mindlm", "minidllm-v4", "minidllm-v5-b8"), required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--prompts", type=Path, default=THIS_DIR / "prompts.json")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--length", type=int, default=128)
    p.add_argument("--cache", choices=("on", "off"), required=True)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--confidence", type=float, default=None)
    p.add_argument("--editing-threshold", type=float, default=None)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--permutation", type=Path, default=None,
                   help="MindLM frozen epoch-0 permutation.npy; its raw uint64 hash is checked")
    p.add_argument("--seed", type=int, default=713)
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--prompt-selection", default="all",
                   help="all, inclusive zero-based FIRST:LAST, or comma-separated indices")
    p.add_argument("--expected-checkpoint-sha256", default=None)
    p.add_argument("--verify-against", type=Path, default=None,
                   help="cache-off measurements.jsonl; requires current --cache on")
    p.add_argument("--attestation-only", action="store_true",
                   help="validate this live launch without initializing CUDA or loading a model")
    p.add_argument("--compare-existing", type=Path, nargs=2, default=None)
    return p


def canonical_bytes(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_args(args):
    if type(args.length) is not int or args.length < 1:
        raise ValueError("--length must be positive")
    if args.steps is not None and args.steps < 1:
        raise ValueError("--steps must be positive")
    if args.confidence is not None and (not math.isfinite(args.confidence)
                                       or not 0 <= args.confidence <= 1):
        raise ValueError("--confidence must be finite and in [0,1]")
    if args.editing_threshold is not None and (not math.isfinite(args.editing_threshold)
                                              or args.editing_threshold < 0):
        raise ValueError("--editing-threshold must be non-negative and finite")
    if args.model == "mindlm":
        for name in ("steps", "confidence", "editing_threshold"):
            if getattr(args, name) is not None:
                raise ValueError(f"--{name.replace('_', '-')} is a diffusion-only option")
        args.steps = 0
    elif args.steps is None:
        args.steps = 8 if args.model == "minidllm-v5-b8" else 16
    if args.warmup < 0 or args.repeats < 1:
        raise ValueError("non-negative warmup and positive repeats required")
    if args.expected_checkpoint_sha256 is not None and len(args.expected_checkpoint_sha256) != 64:
        raise ValueError("expected checkpoint SHA-256 must be 64 hexadecimal characters")
    args.cache = args.cache == "on"
    if args.verify_against is not None and not args.cache:
        raise ValueError("--verify-against requires --cache on")
    if args.prompt_selection == "all":
        selection = None
    elif ":" in args.prompt_selection:
        fields = args.prompt_selection.split(":")
        if len(fields) != 2:
            raise ValueError("prompt selection must be all, FIRST:LAST or comma-separated indices")
        first, last = (int(x) for x in fields)
        if not 0 <= first <= last:
            raise ValueError("invalid inclusive prompt range")
        selection = range(first, last + 1)
    else:
        selection = [int(x) for x in args.prompt_selection.split(",")]
        if not selection or len(set(selection)) != len(selection) or min(selection) < 0:
            raise ValueError("invalid prompt indices")
    args.selected_prompt_indices = list(selection) if selection is not None else None
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    return args


def select_prompts(prompts, ids, selected):
    if selected is None:
        yield from enumerate(zip(prompts, ids))
        return
    if selected[-1] >= len(prompts):
        raise ValueError("prompt selection exceeds prompt file")
    yield from ((index, (prompts[index], ids[index])) for index in selected)


def source_identity():
    roots = [THIS_DIR / p for p in (
        "run_generation_baseline.py", "eval_baseline_support.py", "run_cache_gate.py",
        "prompts.json", "verify_host_attestation.py",
        "vendor/minidllm/model.py", "vendor/minidllm/config.py",
        "vendor/minidllm/blocks.py", "vendor/minidllm/packed_model.py",
        "vendor/minidllm/packed_data.py", "vendor/minidllm/pretrain_data.py",
        "vendor/config/minidllm_0.3b_qwentk.json",
        "vendor/config/minidllm_0.3b_qwentk_v5_b8.json",
    )]
    roots += [MINDLM_ROOT / p for p in (
        "mindlm/modeling_mindlm.py", "mindlm/config.py", "scripts/export_model.py",
        "training_utils.py", "config/mindlm_0.3b_qwentk.json",
    )]
    return {str(p.relative_to(MINDLM_ROOT)): file_sha256(p) for p in roots}


def load_tokenizer(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    if len(tok) != VOCAB_SIZE or tok.convert_tokens_to_ids("<|endoftext|>") != EOT_ID:
        raise ValueError("expected the frozen Qwen3 tokenizer with EOT=151643")
    prompt_data = json.loads(args.prompts.read_text(encoding="utf-8"))
    prompts = prompt_data["prompts"]
    if prompt_data.get("prepend_eot") is not False or prompt_data.get("eos_token_id") != EOT_ID:
        raise ValueError("prompt contract must use raw continuation and EOT=151643")
    ids = [tok.encode(p, add_special_tokens=False) for p in prompts]
    if any(not x for x in ids):
        raise ValueError("empty prompt after tokenization")
    if any(len(x) + args.length > 2048 for x in ids):
        raise ValueError("prompt plus requested generation exceeds context length")
    return tok, prompt_data, prompts, ids


def synchronize(device):
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def minidllm_cache_shape(layer):
    """Return both K/V shapes; MiniDLLM uses [batch, kv_heads, seq, head_dim]."""
    if not isinstance(layer, (tuple, list)) or len(layer) != 2:
        raise ValueError("MiniDLLM layer cache must contain exactly K and V")
    k_shape, v_shape = tuple(layer[0].shape), tuple(layer[1].shape)
    if len(k_shape) != 4 or k_shape != v_shape or k_shape[0] != 1:
        raise ValueError("MiniDLLM cache must be equal-rank-four K/V tensors with batch one")
    return k_shape, v_shape


class BlockReadyTrace(list):
    """Observe finalized block zero without changing MiniDLLM's forward calls."""
    def __init__(self, block_size, ready):
        super().__init__()
        self.block_size = block_size
        self.ready = ready
        self.observed_block_ready_seconds = None

    def append(self, record):
        super().append(record)
        if self.observed_block_ready_seconds is not None:
            return
        block = record.get("block")
        if len(self) == 1 and block != 0:
            raise ValueError("MiniDLLM trace must begin with generation block zero")
        if block != 0:
            raise ValueError("MiniDLLM trace advanced before block zero was completely ready")
        remaining = record.get("remaining")
        committed = record.get("committed")
        if (type(remaining) is not int or type(committed) is not int
                or not 0 <= committed <= remaining <= self.block_size
                or len(self) == 1 and remaining != self.block_size):
            raise ValueError("MiniDLLM first-block trace accounting is inconsistent")
        if committed == remaining:
            # This point precedes clean-block cache append. The block is fully
            # committed but the bulk tensor API has not returned to its caller.
            self.observed_block_ready_seconds = self.ready()


def timed_call(device, fn):
    synchronize(device)
    start = time.perf_counter()

    def seconds_since_start():
        synchronize(device)
        return time.perf_counter() - start

    info = {"clock_start_seconds": start}
    generated, generation_info = fn(seconds_since_start)
    generation_info.pop("clock_start_seconds", None)
    info.update(generation_info)
    synchronize(device)
    elapsed = time.perf_counter() - start
    # MiniDLLM's CUDA-event collection is peripheral bookkeeping and is charged
    # explicitly rather than hidden by subtracting a host-side duration.
    info["event_collection_seconds"] = info.pop("event_collection_seconds", 0.0)
    info["generation_seconds"] = elapsed - info["event_collection_seconds"]
    return (generated, info), elapsed


def runtime_identity(device):
    import torch
    # torch._C._CUuuid.__str__ omits nvidia-smi's literal GPU- prefix.
    gpu_uuid = "GPU-" + str(torch.cuda.get_device_properties(device).uuid).removeprefix("GPU-")
    return {
        "hostname": os.uname().nodename,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "python": sys.version,
        "gpu": torch.cuda.get_device_name(device),
        "gpu_uuid": gpu_uuid,
        "capability": list(torch.cuda.get_device_capability(device)),
        "device": str(device),
        "image_id": os.environ.get("BENCHMARK_IMAGE_ID", "unreported"),
        "physical_gpu": os.environ.get("BENCHMARK_PHYSICAL_GPU", "unreported"),
        "torch_cuda": torch.version.cuda,
    }


def require_runtime_contract(identity, args):
    errors = []
    if identity["hostname"] != EXPECTED_HOSTNAME:
        errors.append("hostname")
    if identity["image_id"] != EXPECTED_IMAGE_ID:
        errors.append("image_id")
    if identity["physical_gpu"] != "GPU0" or identity["device"] != "cuda:0":
        errors.append("physical GPU0 / logical cuda:0 mapping")
    if identity["gpu_uuid"] != EXPECTED_GPU0_UUID:
        errors.append("physical GPU0 UUID")
    if identity["gpu"] != "NVIDIA H100":
        errors.append("H100 identity")
    if args.precision != "bf16":
        errors.append("BF16 measurement precision")
    if errors:
        raise ValueError("runtime measurement contract mismatch: " + ", ".join(errors))



def distinct_metrics(ids, eos):
    visible = ids[:ids.index(eos)] if eos in ids else ids
    out = {"returned_tokens": len(ids), "visible_tokens": len(visible),
           "hit_eos": eos in ids, "distinct_ratio": len(set(visible)) / len(visible) if visible else 0.0,
           "token_ids": ids}
    for n in (3, 4):
        grams = [tuple(visible[i:i + n]) for i in range(len(visible) - n + 1)]
        distinct = len(set(grams))
        out[f"repeat_{n}gram"] = ((len(grams) - distinct) / len(grams)) if grams else 0.0
    return out


def verify_mindlm_contract(cfg):
    """Match the registered AR contract, not merely a checkpoint filename."""
    reference = json.loads((MINDLM_ROOT / "config" / "mindlm_0.3b_qwentk.json").read_text())
    reference.pop("model_type", None)
    actual = {key: value for key, value in cfg.items() if key in reference}
    if set(actual) != set(reference) or actual != reference:
        raise ValueError("MindLM architecture/registered config mismatch")
    if cfg.get("use_linear_attn") is not False or cfg.get("layer_types") != ["attention"] * 32:
        raise ValueError("MindLM must be the dense AR+GQA attention path")


class MindLMAdapter:
    def __init__(self, args, device):
        import torch
        from eval_baseline_support import (
            check_mindlm_training_budget, extract_mindlm_state,
            load_mindlm_training_state, verify_permutation, verify_tokenizer,
        )
        from mindlm.modeling_mindlm import MindLM, MindLMConfig
        self.device = device
        atomic_dir = args.checkpoint.is_dir()
        ckpt = args.checkpoint / "weights.pt" if atomic_dir else args.checkpoint
        state, checkpoint_cfg, meta, config_source = extract_mindlm_state(ckpt)
        cfg, state_meta = load_mindlm_training_state(args.checkpoint if atomic_dir else ckpt, atomic_dir)
        if cfg is not None and checkpoint_cfg is not None and cfg != checkpoint_cfg:
            raise ValueError("checkpoint.config differs from its train_state contract")
        if cfg is None:
            # A legacy standalone model checkpoint retains its own architecture
            # and metadata; a pure state dict necessarily requires train_state.
            if checkpoint_cfg is None:
                raise ValueError("stateless MindLM weights require complete train_state.pt")
            cfg = checkpoint_cfg
        if state_meta is not None:
            meta.update(step=state_meta["manifest"]["global_update"],
                        epoch=state_meta["manifest"]["epoch"],
                        training_stage=state_meta["manifest"]["training_stage"])
        elif state_meta is None:
            state_meta = {"train_state_sha256": None, "contract_sha256": None}
        verify_mindlm_contract(cfg)
        self.model = MindLM(MindLMConfig(**cfg))
        if "tok_embeddings.weight" in state:
            if tuple(state["tok_embeddings.weight"].shape) != tuple(self.model.tok_embeddings.weight.shape):
                raise ValueError("MindLM embedding shape differs from architecture")
        self.model.load_state_dict(state, strict=True)
        dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
        # .to(dtype=...) preserves the complex RoPE buffer, unlike .float().
        self.model = self.model.to(device=device, dtype=dtype).eval()
        if cfg is not None:
            reference = json.loads((MINDLM_ROOT / "config" / "mindlm_0.3b_qwentk.json").read_text())
            # MindLMConfig.to_dict adds HF and MoE defaults. All registered
            # architecture keys must match exactly, plus explicit dense-AR.
            actual = {key: cfg.get(key) for key in reference if key != "model_type"}
            if actual != {key: value for key, value in reference.items() if key != "model_type"}:
                raise ValueError("MindLM saved config differs from registered config")
        budget = None
        if state_meta.get("contract_sha256") is not None:
            if args.permutation is None:
                raise ValueError("--permutation is required for the frozen MindLM training identity")
            permutation = verify_permutation(args.permutation)
            budget = check_mindlm_training_budget(state_meta["train_state"], state_meta["contract"],
                                                  permutation)
            tokenizer_hashes = verify_tokenizer(args.tokenizer, state_meta["contract"])
        self.meta = {"checkpoint": str(ckpt), "config_source": config_source or "train_state.pt.model_config", **meta,
                     "model_config": cfg, "params": sum(p.numel() for p in self.model.parameters()),
                     "train_state_sha256": state_meta.get("train_state_sha256"),
                     "contract_sha256": state_meta.get("contract_sha256"),
                     "training_budget": budget, "tokenizer_files": tokenizer_hashes}
        del state

    @contextlib.contextmanager
    def inference(self, bf16):
        import torch
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            yield

    def generate(self, ids, args):
        import torch
        info = {"forward_calls": 0, "forward_seconds": [], "cache_lengths": []}
        x = torch.tensor([ids], device=self.device)
        with self.inference(args.precision == "bf16"):
            original = self.model.forward
            events = []

            def counted(*a, **kw):
                info["cache_lengths"].append(None if kw.get("past_key_values") is None
                                                 else kw["past_key_values"].seq_length)
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                result = original(*a, **kw)
                end.record()
                events.append((start, end))
                return result

            self.model.forward = counted
            try:
                out = self.model.generate(input_ids=x, max_new_tokens=args.length,
                    eos_token_id=None, do_sample=False, use_cache=args.cache)
            finally:
                self.model.forward = original
        collect_start = time.perf_counter()
        for start, end in events:
            end.synchronize()
            info["forward_seconds"].append(start.elapsed_time(end) / 1000.0)
        info["event_collection_seconds"] = time.perf_counter() - collect_start
        info["forward_calls"] = len(events)
        if info["forward_calls"] != args.length:
            raise ValueError("MindLM did not produce the fixed generation length")
        expected_cache = ([None] + [len(ids) + i for i in range(args.length - 1)]) if args.cache else [None] * args.length
        if info["cache_lengths"] != expected_cache:
            raise ValueError("MindLM cache/prefill/decode structure is not the requested semantics")
        return out[0, len(ids):].tolist(), info


class MiniDLLMAdapter:
    def __init__(self, args, device):
        import torch
        from minidllm.config import (config_0_3b_qwentk, config_0_3b_qwentk_v5_b8,
            qwentk_model_config, qwentk_v5_model_config)
        from minidllm.model import MiniDLLM
        from minidllm.pretrain_data import tokenizer_sha
        self.device = device
        saved = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
        version = saved.get("model_version")
        expected = MODEL_VERSIONS[args.model]
        if version != expected:
            raise ValueError(f"expected {expected}, got {version!r}")
        if type(saved.get("step")) is not int or saved["step"] != 4768:
            raise ValueError(f"MiniDLLM must use integer step 4768, got {saved.get('step')!r}")
        tokenizer_digest = tokenizer_sha(args.tokenizer)
        if saved["manifest"]["tokenizer_sha256"] != tokenizer_digest:
            raise ValueError("tokenizer digest differs from checkpoint")
        is_v5 = args.model == "minidllm-v5-b8"
        cfg = config_0_3b_qwentk_v5_b8("cpu") if is_v5 else config_0_3b_qwentk("cpu")
        actual_cfg = saved.get("config")
        expected_cfg = qwentk_v5_model_config(cfg) if is_v5 else qwentk_model_config(cfg)
        if actual_cfg != expected_cfg or actual_cfg.get("max_seq_len") != 2048:
            raise ValueError("checkpoint architecture differs from frozen configuration")
        if cfg.block_size != (8 if is_v5 else 16) or cfg.mask_token_id != MASK_ID:
            raise ValueError("unexpected MiniDLLM block/mask identity")
        if saved["manifest"]["stats"]["train_tokens"] != INPUT_TOKENS:
            raise ValueError("MiniDLLM checkpoint is not frozen 10B-token input contract")
        if saved.get("permutation_sha256") != PERMUTATION_SHA256:
            raise ValueError("MiniDLLM data permutation does not match frozen 10B contract")
        cfg.device = str(device)
        self.model = MiniDLLM(cfg)
        self.model.load_state_dict(saved["model_state_dict"], strict=True)
        dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
        self.model = self.model.to(device=device, dtype=dtype).eval()
        self.meta = {"checkpoint": str(args.checkpoint), "model_version": version,
                     "step": saved.get("step"), "permutation_sha256": saved.get("permutation_sha256"),
                     "tokenizer_sha256": tokenizer_digest,
                     "model_config": actual_cfg, "params": sum(p.numel() for p in self.model.parameters()),
                     "input_tokens": INPUT_TOKENS, "sample_cursor": saved.get("sample_cursor"),
                     "schedule": saved["schedule"], "source_manifest": saved["manifest"],
                     "checkpoint_kind": saved.get("checkpoint_kind")}
        if saved["schedule"].get("precision") != "bf16" or saved.get("sample_cursor") != 4_882_432:
            raise ValueError("MiniDLLM schedule/sample cursor differs from the frozen BF16 10B run")
        if saved.get("checkpoint_kind") != "pretrain_step":
            raise ValueError("MiniDLLM checkpoint is not a pretrain-step export")
        del saved

    @contextlib.contextmanager
    def inference(self, bf16):
        import torch
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            yield

    def generate(self, ids, args, first_block_ready=None):
        import torch
        info = {"forward_calls": 0, "forward_seconds": [], "cache_lengths": [],
                "block_ready_seconds": {}, "first_block_output_seconds": None}
        x = torch.tensor(ids, device=self.device)
        trace = (BlockReadyTrace(self.model.config.block_size, first_block_ready)
                 if first_block_ready is not None else [])
        events = []
        with self.inference(args.precision == "bf16"):
            original = self.model.forward

            def counted(*a, **kw):
                cache = kw.get("past_key_values")
                # Each frozen-history cache is a list of (K,V) tensors with
                # K/V layout [batch, kv_heads, sequence, head_dim].
                info["cache_lengths"].append(None if cache is None else tuple(
                    tuple(shape[2] for shape in minidllm_cache_shape(layer))
                    for layer in cache))
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                result = original(*a, **kw)
                end.record()
                events.append((start, end))
                return result

            self.model.forward = counted
            try:
                out = self.model.generate_blockwise(
                    x, gen_len=args.length, block_size=self.model.config.block_size,
                    steps_per_block=args.steps, temperature=1.0, sample=False,
                    editing_threshold=args.editing_threshold, repetition_penalty=1.0,
                    eos_token_id=None, confidence_threshold=args.confidence,
                    denoise_trace=trace, early_eos=True, open_tail=False, use_cache=args.cache,
                )
            finally:
                self.model.forward = original
        collect_start = time.perf_counter()
        for start, end in events:
            end.synchronize()
            info["forward_seconds"].append(start.elapsed_time(end) / 1000.0)
        info["event_collection_seconds"] = time.perf_counter() - collect_start
        info["forward_calls"] = len(events)
        info["denoise_trace"] = list(trace)
        if first_block_ready is not None:
            if trace.observed_block_ready_seconds is None:
                raise ValueError("first generation block did not become completely ready")
            info["first_block_output_seconds"] = trace.observed_block_ready_seconds
            info["block_ready_seconds"] = {"0": trace.observed_block_ready_seconds}
        blocks = math.ceil(args.length / self.model.config.block_size)
        expected_forwards = len(info["denoise_trace"]) + blocks if args.cache else len(info["denoise_trace"])
        if info["forward_calls"] != expected_forwards:
            raise ValueError(f"unexpected forward count {info['forward_calls']} != {expected_forwards}; trace={info['denoise_trace']}")
        if not info["denoise_trace"]:
            raise ValueError("MiniDLLM produced no denoise trace")
        for block in range(blocks):
            block_trace = [record for record in info["denoise_trace"] if record["block"] == block]
            if not block_trace:
                raise ValueError("MiniDLLM denoise trace has a missing block")
            previous_remaining = None
            previous_committed = None
            for record in block_trace:
                remaining, committed = record["remaining"], record["committed"]
                if (type(remaining) is not int or type(committed) is not int
                        or not 0 <= committed <= remaining <= self.model.config.block_size
                        or previous_remaining is not None
                        and remaining != previous_remaining - previous_committed):
                    raise ValueError("MiniDLLM denoise trace accounting is inconsistent")
                previous_remaining, previous_committed = remaining, committed
            final = block_trace[-1]
            if final["committed"] != final["remaining"]:
                raise ValueError("last MiniDLLM block round did not finalize")
        trace_blocks = [record.get("block") for record in info["denoise_trace"]]
        expected_blocks = list(range(blocks))
        if sorted(set(trace_blocks)) != expected_blocks or len(trace_blocks) != len(info["denoise_trace"]):
            raise ValueError("MiniDLLM denoise trace has missing or duplicate blocks")
        if any(record.get("skipped_after_eos") for record in trace):
            raise ValueError("fixed-length probe unexpectedly encountered EOS truncation")
        if any(length is not None for length in info["cache_lengths"]) != args.cache:
            raise ValueError("MiniDLLM cache presence differs from requested setting")
        prefill_full = info["forward_seconds"][:args.steps] if not args.cache else info["forward_seconds"][:args.steps + 1]
        info["first_round_forward_sum_seconds"] = sum(prefill_full)
        return out[len(ids):].tolist(), info


def read_measurements(path):
    records = {}
    with Path(path).open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            rec = json.loads(line)
            key = (rec.get("prompt_index"), rec.get("rep"))
            if key in records:
                raise ValueError(f"duplicate measurement pair {key}")
            if rec.get("returned_tokens") != rec.get("requested_tokens") or rec.get("mask_residue"):
                raise ValueError(f"invalid fixed-length output at line {line_number}")
            for field in ("token_ids", "prompt_tokens", "requested_tokens"):
                if field not in rec:
                    raise ValueError(f"missing {field} at line {line_number}")
            records[key] = rec
    if not records:
        raise ValueError("empty measurements")
    return records


def comparable_host_attestation(record):
    """Compare semantic launch identity, excluding only this pair's I/O/cache flags."""
    comparable = dict(record)
    for key in ("launch_id", "host_pid", "host_mountinfo_audit", "host_mount_namespace",
                "host_proc_self_identity", "host_argv", "created_utc", "compute_after",
                "gpu_before", "compute_before"):
        comparable.pop(key, None)
    launch = comparable.pop("host_launch_argv", None)
    if not isinstance(launch, list) or len(launch) < 3 or any(type(x) is not str for x in launch):
        comparable["invalid_host_launch_argv"] = launch
        return comparable
    try:
        # Config canonicalization does not trust a differently ordered or
        # edited command line: only cache direction and result/gate paths are
        # discarded. Model, weights, seed, device and all generation settings
        # remain strict comparison inputs. Malformed evidence is returned as
        # a structured gate mismatch, rather than escaping through argparse.
        with contextlib.redirect_stderr(io.StringIO()):
            config = vars(validate_args(args_parser().parse_args(launch[2:])))
    except (SystemExit, TypeError, ValueError):
        comparable["invalid_host_launch_argv"] = launch
        return comparable
    for key in ("cache", "output_dir", "verify_against", "attestation_only", "compare_existing"):
        config.pop(key, None)
    comparable["host_launch_identity"] = launch[:2] + [config]
    return comparable


def compare_measurements(current_path, reference_path, meta_path, *, write_verdict=True,
                         verify_current_attestation=True):
    """Exact pairwise ID/schedule gate, rejecting incomplete or cross-host comparisons."""
    current_path, reference_path, meta_path = map(Path, (current_path, reference_path, meta_path))
    current = read_measurements(current_path)
    reference = read_measurements(reference_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    reference_meta_path = reference_path.parent / "metadata.json"
    if not reference_meta_path.is_file():
        raise ValueError(f"reference metadata is required: {reference_meta_path}")
    reference_meta = json.loads(reference_meta_path.read_text(encoding="utf-8"))
    mismatch = []
    # A cache gate must be on-vs-off only: every other execution setting and
    # identity, including model checkpoint and hardware/image, must match.
    for section in ("config", "runtime"):
        expected = dict(reference_meta.get(section, {}))
        actual = dict(meta.get(section, {}))
        if section == "config":
            # These fields define the two independent artifact destinations
            # and optional gate invocation; they do not alter model execution.
            for key in ("cache", "output_dir", "verify_against"):
                expected.pop(key, None)
                actual.pop(key, None)
        for key in sorted(set(expected) | set(actual)):
            if actual.get(key) != expected.get(key):
                mismatch.append({"type": section, "key": key,
                                 "current": actual.get(key), "reference": expected.get(key)})
    if meta["config"].get("cache") is not True or reference_meta["config"].get("cache") is not False:
        mismatch.append({"type": "cache_direction", "key": "current=on/reference=off"})
    for key in ("model", "source_sha256", "prompts_sha256", "prompt_ids_sha256", "tokenizer",
                "vendor_source_provenance"):
        if meta.get(key) != reference_meta.get(key):
            mismatch.append({"type": "identity", "key": key})
    if EXPECTED_HOSTNAME != meta.get("runtime", {}).get("hostname"):
        mismatch.append({"type": "runtime", "key": "expected_hostname"})
    expected_attestation = comparable_host_attestation(reference_meta.get("host_attestation", {}))
    actual_attestation = comparable_host_attestation(meta.get("host_attestation", {}))
    if expected_attestation != actual_attestation:
        mismatch.append({"type": "host_attestation", "key": "immutable machine/image/GPU facts"})
    if verify_current_attestation and meta.get("host_attestation") != host_attestation():
        mismatch.append({"type": "runtime", "key": "stale_or_unverified_host_attestation"})
    for key in sorted(set(current) | set(reference)):
        a, b = current.get(key), reference.get(key)
        if a is None or b is None:
            mismatch.append({"type": "missing_pair", "prompt_index": key[0], "rep": key[1]})
            continue
        for field in ("token_ids", "prompt_tokens", "requested_tokens",
                      "forward_calls_per_block", "denoise_trace"):
            if a.get(field) != b.get(field):
                mismatch.append({"type": field, "prompt_index": key[0], "rep": key[1]})
        on_calls, off_calls = a.get("cache_lengths"), b.get("cache_lengths")
        is_ar = meta["config"].get("model") == "mindlm"
        if is_ar:
            expected_cache = ([None] + [a["prompt_tokens"] + i for i in range(a["requested_tokens"] - 1)]
                              if a["requested_tokens"] > 0 else [])
            on_ok = isinstance(on_calls, list) and on_calls == expected_cache
            off_ok = isinstance(off_calls, list) and off_calls == [None] * a["requested_tokens"]
            if (not on_ok or not off_ok or len(on_calls) != len(off_calls)
                    or len(on_calls) != a["forward_calls"] or b["forward_calls"] != a["forward_calls"]):
                mismatch.append({"type": "ar_cache_structure", "prompt_index": key[0], "rep": key[1]})
        else:
            blocks = a.get("blocks")
            rounds = a.get("forward_calls_per_block")
            trace = a.get("denoise_trace")
            denoise_count = sum(rounds) if isinstance(rounds, list) and all(type(n) is int for n in rounds) else -1
            valid = (isinstance(blocks, int) and blocks > 0
                     and isinstance(rounds, list) and len(rounds) == blocks
                     and all(type(n) is int and n > 0 for n in rounds)
                     and isinstance(trace, list) and denoise_count > 0 and len(trace) == denoise_count
                     and isinstance(on_calls, list) and isinstance(off_calls, list)
                     and len(off_calls) == denoise_count == b.get("forward_calls")
                     and all(call is None for call in off_calls)
                     and len(on_calls) == denoise_count + blocks == a.get("forward_calls")
                     and bool(on_calls) and on_calls[0] is None)
            if not valid:
                mismatch.append({"type": "mini_cache_structure", "prompt_index": key[0], "rep": key[1]})
            else:
                # Extra forwards are one prompt prefill plus one clean-history
                # append after every non-final block. Active-block K/V still
                # gets recomputed every round; only frozen prefix K/V is reused.
                on_calls = list(on_calls)
                previous = 0

                def valid_layer(call, expected_length, allow_empty=False):
                    if call is None:
                        return allow_empty and expected_length == 0
                    if not call:
                        return False
                    return all(isinstance(layer, (list, tuple)) and len(layer) == 2
                               and layer[0] == layer[1] == expected_length
                               for layer in call)

                # Failures belong to this pair, not to an independently
                # discovered token-ID mismatch from the same prompt/rep.
                structure_failed = False
                if on_calls.pop(0) is not None:
                    mismatch.append({"type": "mini_prompt_prefill_cache", "prompt_index": key[0], "rep": key[1]})
                    structure_failed = True
                previous = a["prompt_tokens"]
                if not isinstance(previous, int) or previous <= 0:
                    mismatch.append({"type": "mini_prompt_length", "prompt_index": key[0], "rep": key[1]})
                    previous = 0
                    structure_failed = True
                offset = 0
                for block, round_count in enumerate(rounds):
                    block_trace = trace[offset:offset + round_count]
                    offset += round_count
                    actual_size = None
                    previous_remaining = None
                    previous_committed = None
                    trace_failed = False
                    for step, record in enumerate(block_trace, 1):
                        if not isinstance(record, dict) or record.get("block") != block or record.get("step") != step:
                            mismatch.append({"type": "mini_trace_order", "prompt_index": key[0], "rep": key[1]})
                            trace_failed = True
                            break
                        remaining, committed = record.get("remaining"), record.get("committed")
                        if (type(remaining) is not int or type(committed) is not int
                                or not 0 <= committed <= remaining
                                or previous_remaining is not None
                                and remaining != previous_remaining - previous_committed):
                            mismatch.append({"type": "mini_trace_accounting", "prompt_index": key[0], "rep": key[1]})
                            trace_failed = True
                            break
                        if step == 1:
                            actual_size = remaining
                        previous_remaining, previous_committed = remaining, committed
                    if trace_failed:
                        structure_failed = True
                        if block + 1 < blocks:
                            on_calls.pop(0)
                        continue
                    final = block_trace[-1]
                    if actual_size is None or actual_size <= 0 or final["remaining"] != final["committed"]:
                        # The call order is known even though this block's
                        # trace is invalid. Consume this block's forwards and
                        # its optional append before stopping validation;
                        # leftover records are a distinct structural error.
                        for _ in range(round_count):
                            on_calls.pop(0)
                        if block + 1 < blocks:
                            on_calls.pop(0)
                        mismatch.append({"type": "mini_trace_finalization", "prompt_index": key[0], "rep": key[1]})
                        break
                    for _ in range(round_count):
                        call = on_calls.pop(0)
                        if not valid_layer(call, previous, allow_empty=True):
                            mismatch.append({"type": "mini_active_cache_structure", "prompt_index": key[0], "rep": key[1]})
                            structure_failed = True
                            break
                    if block + 1 < blocks:
                        append = on_calls.pop(0)
                        if not valid_layer(append, previous) or previous <= 0:
                            mismatch.append({"type": "mini_clean_cache_append", "prompt_index": key[0], "rep": key[1]})
                            structure_failed = True
                            break
                        previous += actual_size
                    if structure_failed:
                        break
                if on_calls:
                    mismatch.append({"type": "mini_cache_consumption", "prompt_index": key[0], "rep": key[1]})
    payload = {"reference": str(reference_path), "current": str(current_path),
               "exact": not mismatch and bool(current) and set(current) == set(reference),
               "mismatches": mismatch, "matched_pairs": len(current) if not mismatch else 0,
               "comparison": "per-prompt/repetition exact token IDs, complete denoise schedules, "
                             "forward-per-block counts, and cache call structure; not bitwise kernel/logit equality",
               "identity": "same source/checkpoint/prompt/execution/runtime; only cache differs"}
    out_path = meta_path.parent / "cache-verification.json"
    if write_verdict:
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not payload["exact"]:
        raise ValueError(f"cache gate failed: {mismatch[:3]}")
    return payload


def main(argv=None):
    args = validate_args(args_parser().parse_args(argv))
    if args.compare_existing is not None and (args.attestation_only or args.verify_against is not None):
        raise ValueError("--compare-existing is exclusive with generation comparison/attestation flags")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if args.output_dir.exists():
        raise ValueError(f"output directory already exists: {args.output_dir}")
    if args.compare_existing is not None:
        host_attestation()
        current, reference = args.compare_existing
        verdict = compare_measurements(current, reference, current.parent / "metadata.json",
                                       write_verdict=False, verify_current_attestation=False)
        (args.output_dir / "cache-verification.json").parent.mkdir(parents=True, exist_ok=False)
        (args.output_dir / "cache-verification.json").write_text(
            json.dumps(verdict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(verdict, ensure_ascii=False, indent=2), flush=True)
        return 0
    if args.attestation_only:
        from verify_host_attestation import validate_host_attestation
        import torch
        attest_start = time.perf_counter()
        attestation = host_attestation()
        verdict = {
            "exact": True,
            "attestation_only": True,
            "cuda_initialized_before_validation": torch.cuda.is_initialized(),
            "seconds": time.perf_counter() - attest_start,
            "launch_id": attestation["launch_id"],
            "host_pid": attestation["host_pid"],
            "hostname": attestation["hostname"],
        }
        if verdict["cuda_initialized_before_validation"]:
            raise ValueError("attestation-only validation must not initialize CUDA")
        (args.output_dir / "attestation-verification.json").parent.mkdir(parents=True, exist_ok=False)
        (args.output_dir / "attestation-verification.json").write_text(
            json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
        print(f"__ATTESTATION_VERIFIED__ launch_id={verdict['launch_id']} host_pid={verdict['host_pid']}", flush=True)
        return 0
    import torch
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("this benchmark requires an explicitly chosen CUDA device")
    torch.cuda.set_device(device)
    require_runtime_contract(runtime_identity(device), args)
    torch.manual_seed(args.seed)
    _, prompt_data, prompts, prompt_ids = load_tokenizer(args)
    checkpoint_path = args.checkpoint / "weights.pt" if args.checkpoint.is_dir() else args.checkpoint
    checkpoint_sha = file_sha256(checkpoint_path)
    if args.expected_checkpoint_sha256 and checkpoint_sha != args.expected_checkpoint_sha256.lower():
        raise ValueError("checkpoint SHA-256 differs from the explicitly expected identity")
    if args.checkpoint.is_dir():
        expected_weights = json.loads((args.checkpoint / "checksums.json").read_text())["weights.pt"]
        if expected_weights != checkpoint_sha:
            raise ValueError("MindLM weights.pt does not match checksums.json")
    adapter = MindLMAdapter(args, device) if args.model == "mindlm" else MiniDLLMAdapter(args, device)
    if adapter.meta.get("step") != 4768:
        raise ValueError(f"must use committed/pretrain step 4768, got {adapter.meta.get('step')!r}")
    outdir = args.output_dir
    outdir.mkdir(parents=True, exist_ok=False)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config["checkpoint_sha256"] = checkpoint_sha
    metadata = {
        "config": config, "model": adapter.meta, "source_sha256": source_identity(),
        "prompts_sha256": file_sha256(args.prompts), "prompt_ids_sha256": digest(prompt_ids),
        "tokenizer": {"path": str(args.tokenizer), "files": {
            str(p.relative_to(args.tokenizer)): file_sha256(p)
            for p in sorted(args.tokenizer.rglob("*")) if p.is_file()}},
        "runtime": runtime_identity(device),
        "host_attestation": host_attestation(),
        "vendor_source_provenance": {
            "kind": "independent inference snapshot, not the exact training-run source trees",
            "commit": "1d964b19414237e39650cbedc6e4f183ae433205",
            "note": "The V4/V5 training-run sources are not proven identical to this snapshot; prompt blocking and inference code differences must be preserved in the report.",
        },
        "timing_contract": {
            "fixed_raw_computation_budget_tokens": args.length,
            "visible_output_note": "EOS is not passed to the timed decoder; visible lengths before EOT=151643 are reported separately and are not fixed.",
            "eos_truncation": False,
            "mindlm_path": "MindLM.generate(native prefix cache / full-prefix no-cache)",
            "minidllm_path": "MiniDLLM.generate_blockwise prefix-KV; active block recompute each round",
            "includes": "prompt prefill, incremental decode, active-block denoise, clean-block cache append, Python/host argmax and trace bookkeeping",
            "excludes": "model loading, tokenizer encoding, output serialization, event collection (recorded separately)",
            "first_block_note": "MiniDLLM first_block_output_seconds is wall-clock at finalized block-zero trace, after a host CUDA sync and before clean-block cache append; the bulk tensor API has not streamed a response. MindLM first_forward_seconds is only a CUDA-event proxy, not host-observed token streaming.",
            "forward_calls_per_block_key": "actual denoise records only; MiniDLLM forward_calls additionally includes prefix prefill/cache append when cache=on",
        },
    }
    (outdir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    path = outdir / "measurements.jsonl"
    selected = list(select_prompts(prompts, prompt_ids, args.selected_prompt_indices))
    first_selected = selected[0][1][1]

    def invoke(first_block_ready=None):
        ids = invoke.ids
        if args.model == "mindlm":
            return adapter.generate(ids, args)
        return adapter.generate(ids, args, first_block_ready=first_block_ready)

    invoke.ids = first_selected

    warmup_seconds = []
    for warmup in range(args.warmup):
        (_, warmup_info), _ = timed_call(device, invoke)
        warmup_seconds.append(warmup_info["generation_seconds"])
        print(f"warmup={warmup} elapsed={warmup_info['generation_seconds']:.3f}s", flush=True)
    for index, (prompt, ids) in selected:
        invoke.ids = ids
        for rep in range(args.repeats):
            torch.manual_seed(args.seed + index + rep)
            torch.cuda.reset_peak_memory_stats(device)
            (generated, info), elapsed = timed_call(device, invoke)
            if len(generated) != args.length or MASK_ID in generated:
                raise ValueError(f"invalid output length or MASK residue for prompt={index}, rep={rep}")
            if any(token < 0 or token >= VOCAB_SIZE for token in generated):
                raise ValueError("generated token outside tokenizer vocabulary")
            result = distinct_metrics(generated, EOT_ID)
            result.update({
                "prompt_index": index, "prompt": prompt, "rep": rep,
                "requested_tokens": args.length, "mask_residue": False,
                "seconds": elapsed, "generation_seconds": info["generation_seconds"],
                "event_collection_seconds": info["event_collection_seconds"],
                "tokens_per_second": args.length / info["generation_seconds"],
                "prompt_tokens": len(ids), "forward_calls": info["forward_calls"],
                "forward_calls_per_token": info["forward_calls"] / args.length,
                "forward_seconds": info["forward_seconds"],
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "prefill_seconds": info["forward_seconds"][0] if args.cache else None,
                "decode_seconds": info["generation_seconds"] - (info["forward_seconds"][0] if args.cache else 0.0),
                "first_forward_seconds": info["forward_seconds"][0] if args.model == "mindlm" else None,
                "first_usable_output_seconds": None,
                "first_block_output_seconds": info.get("first_block_output_seconds"),
                "block_ready_seconds": info.get("block_ready_seconds"),
                "cache_lengths": info.get("cache_lengths"),
            })
            if args.model == "mindlm":
                result.update({"blocks": None, "denoise_rounds": args.length,
                               "forward_calls_per_block": None, "first_round_forward_sum_seconds": None})
            else:
                block_size = adapter.model.config.block_size
                blocks = math.ceil(args.length / block_size)
                result.update({
                    "blocks": blocks, "denoise_rounds": len(info["denoise_trace"]),
                    "denoise_trace": info["denoise_trace"],
                    "forward_calls_per_block": [sum(
                        1 for record in info["denoise_trace"] if record["block"] == b)
                        for b in range(blocks)],
                    "first_round_forward_sum_seconds": info["first_round_forward_sum_seconds"],
                })
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            print(f"prompt={index:02d} rep={rep} total={result['generation_seconds']:.4f}s "
                  f"tok/s={result['tokens_per_second']:.3f} forwards={info['forward_calls']}", flush=True)
    if args.verify_against is not None:
        verdict = compare_measurements(path, args.verify_against, outdir / "metadata.json")
        print(f"__CACHE_VERIFIED__ matched_pairs={verdict['matched_pairs']}", flush=True)
    print(f"__DONE__ count={len(selected) * args.repeats} output={outdir}", flush=True)
    return 0


if __name__ == "__main__":
    main()
