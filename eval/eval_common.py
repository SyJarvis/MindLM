"""Shared checkpoint loading, generation and output for MindLM evaluation."""

from __future__ import annotations

import contextlib
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_TOKENIZER_DIR = "tokenizers/mindlm_tokenizer"


def supported_configs():
    from mindlm.config import SUPPORTED_CONFIGS
    return tuple(SUPPORTED_CONFIGS)


def default_tokenizer_path(override=None):
    return str(override) if override else str(PROJECT_ROOT / DEFAULT_TOKENIZER_DIR)


def add_model_arguments(parser):
    import torch
    parser.add_argument("--checkpoint", required=True, help="MindLM .pt training checkpoint")
    parser.add_argument("--config", choices=supported_configs(), default="mindlm_0.2b_gdn",
                        help="Fallback architecture for checkpoints without a saved config")
    parser.add_argument("--tokenizer_path", default=default_tokenizer_path())
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--json_out", default=None)


def add_generation_arguments(parser, max_new_tokens=256):
    parser.add_argument("--max_new_tokens", type=int, default=max_new_tokens)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=8)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--seed", type=int, default=1337)


def load_model(args):
    """Load .pt weights using their saved architecture and validate vocabulary."""
    import torch
    from transformers import AutoTokenizer
    from mindlm.modeling_mindlm import MindLM, MindLMConfig
    from training_utils import build_model_config, extract_model_state

    tokenizer_path = default_tokenizer_path(args.tokenizer_path)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = extract_model_state(checkpoint)
    saved_config = checkpoint.get("config")
    if saved_config is not None and not isinstance(saved_config, dict):
        raise ValueError("checkpoint config must be a dictionary")
    config = MindLMConfig(**saved_config) if saved_config is not None else build_model_config(args.config, tokenizer)
    vocab_size = len(tokenizer)
    for name in ("tok_embeddings.weight", "output.weight"):
        if name in state and state[name].shape[0] != vocab_size:
            raise ValueError(f"checkpoint/tokenizer vocabulary mismatch: {name} has {state[name].shape[0]} "
                             f"tokens, tokenizer has {vocab_size}; pass the matching --tokenizer_path")
    if config.vocab_size != vocab_size:
        raise ValueError(f"checkpoint/tokenizer vocabulary mismatch: config has {config.vocab_size} "
                         f"tokens, tokenizer has {vocab_size}; pass the matching --tokenizer_path")
    model = MindLM(config)
    model.load_state_dict(state, strict=True)
    # Module.float() preserves complex RoPE buffers, unlike to(dtype=float32).
    model = model.float().to(args.device).eval()
    metadata = {key: checkpoint.get(key) for key in ("step", "epoch", "training_stage")}
    metadata.update(checkpoint=str(args.checkpoint), tokenizer_path=tokenizer_path,
                    config=config.to_dict(), config_source="checkpoint" if saved_config is not None else args.config,
                    device=str(args.device))
    return model, tokenizer, metadata


@contextlib.contextmanager
def inference_context(device):
    """FP32 CPU inference; BF16 autocast on CUDA for the fused kernels."""
    import torch
    on_cuda = torch.device(device).type == "cuda"
    with torch.inference_mode(), torch.autocast(
        device_type="cuda" if on_cuda else "cpu", dtype=torch.bfloat16, enabled=on_cuda,
    ):
        yield


def render_chat(tokenizer, messages, tools=None):
    prompt = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    if not isinstance(prompt, str):
        raise ValueError("chat template must render a string")
    return prompt


def generate_text(model, tokenizer, prompt, args, *, seed=None, skip_special_tokens=True):
    """Return only the continuation, with EOS measured from generated token ids."""
    import torch
    if args.max_new_tokens < 1 or args.top_k < 0 or not math.isfinite(args.temperature) or args.temperature < 0:
        raise ValueError("max_new_tokens must be positive; top_k and temperature must be non-negative")
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(args.device)
    if inputs.ndim != 2 or inputs.shape[0] != 1 or inputs.shape[1] == 0:
        raise ValueError("prompt must encode to one non-empty sequence")
    prompt_tokens = inputs.shape[1]
    remaining = model.config.max_seq_len - prompt_tokens
    if remaining < 0:
        raise ValueError(f"prompt has {prompt_tokens} tokens, exceeding model context {model.config.max_seq_len}")
    budget = min(args.max_new_tokens, remaining)
    new_ids = []
    if budget:
        device = torch.device(args.device)
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(args.seed if seed is None else seed)
            with inference_context(device):
                output = model.generate(
                    input_ids=inputs, max_new_tokens=budget,
                    eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                    do_sample=not args.greedy and args.temperature > 0,
                    temperature=args.temperature, top_k=args.top_k, use_cache=True,
                )
            new_ids = output[0, prompt_tokens:].tolist()
    eos = tokenizer.eos_token_id
    eos_ids = set(eos) if isinstance(eos, (list, tuple)) else {eos} if eos is not None else set()
    hit_eos = any(token in eos_ids for token in new_ids)
    content_ids = new_ids[:-1] if new_ids and new_ids[-1] in eos_ids else new_ids
    return {
        "text": tokenizer.decode(content_ids, skip_special_tokens=skip_special_tokens),
        "new_tokens": len(new_ids), "hit_eos": hit_eos, "token_ids": new_ids,
        "prompt_tokens": prompt_tokens, "max_new_tokens": budget,
        "context_limited": args.max_new_tokens > remaining,
    }


def parse_prompts(spec, defaults):
    """Read newline-delimited prompts from a file, or a comma-separated list."""
    if spec is None:
        return list(defaults)
    try:
        is_file = Path(spec).is_file()
    except OSError:
        is_file = False
    text = Path(spec).read_text(encoding="utf-8") if is_file else spec
    prompts = [item.strip() for item in (text.splitlines() if is_file or "\n" in text else text.split(",")) if item.strip()]
    if not prompts:
        raise ValueError("at least one non-empty prompt is required")
    return prompts


def write_json(path, payload):
    if path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
