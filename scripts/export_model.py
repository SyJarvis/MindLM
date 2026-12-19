"""
MindLM 模型导出脚本
将 MindLM checkpoint 导出为 HuggingFace transformers 格式 (model.safetensors)

支持两种 checkpoint:
1. 标准 MindLM checkpoint（含 ``model`` state dict，可选 ``config``/``step``/...）
2. 纯 state dict ``.pt``（例如 pipeline 的 ``checkpoints/update_xxx/weights.pt``）；
   配置优先读取邻近的 ``training_contract.json``，否则回退 ``--config``。
"""

import json
import os
import shutil
import sys
from pathlib import Path

import torch

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from mindlm.modeling_mindlm import MindLM, MindLMConfig
from mindlm.config import SUPPORTED_CONFIGS
from training_utils import build_model_config, extract_model_state


def _resolve_checkpoint_path(checkpoint_path):
    path = Path(checkpoint_path)
    if path.is_dir():
        candidate = path / "weights.pt"
        if not candidate.is_file():
            raise FileNotFoundError(
                f"checkpoint directory {path} does not contain weights.pt"
            )
        return candidate
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return path


def _load_training_contract_config(ckpt_path, max_levels=3):
    """Find training_contract.json near a pure-state checkpoint (1..3 levels up)."""
    directory = ckpt_path.parent
    for level in range(max_levels + 1):
        contract_path = directory / "training_contract.json"
        if contract_path.is_file():
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
            if not isinstance(contract, dict):
                return None
            inner = contract.get("contract", contract)
            candidates = []
            if isinstance(inner, dict):
                candidates.append(inner.get("model_config"))
            candidates.append(contract.get("model_config"))
            for config_dict in candidates:
                if isinstance(config_dict, dict):
                    return config_dict
        directory = directory.parent
    return None


def _extract_state_and_config(checkpoint, ckpt_path, config_name):
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get("model"), dict):
        state = extract_model_state(checkpoint)
        saved_config = checkpoint.get("config")
        meta = {
            "step": checkpoint.get("step"),
            "epoch": checkpoint.get("epoch"),
            "training_stage": checkpoint.get("training_stage"),
        }
        source = "checkpoint.config"
        if saved_config is None:
            saved_config = _load_training_contract_config(ckpt_path)
            source = "training_contract.json" if saved_config is not None else config_name
        return state, saved_config, meta, source

    if (isinstance(checkpoint, dict) and checkpoint
            and all(isinstance(v, torch.Tensor) for v in checkpoint.values())):
        state = dict(checkpoint)
        saved_config = _load_training_contract_config(ckpt_path)
        source = "training_contract.json" if saved_config is not None else config_name
        return state, saved_config, {"step": None, "epoch": None, "training_stage": None}, source

    raise ValueError(
        "Unsupported checkpoint format: expected a dict with 'model' state dict "
        "or a pure state dict of tensors"
    )


def _align_token_ids(config, tokenizer):
    """Match config token ids/vocab with the tokenizer (same as build_model_config)."""
    config.vocab_size = len(tokenizer)
    if tokenizer.pad_token_id is not None:
        config.pad_token_id = tokenizer.pad_token_id
    if tokenizer.bos_token_id is not None:
        config.bos_token_id = tokenizer.bos_token_id
    elif "<|endoftext|>" in getattr(tokenizer, "all_special_tokens", []):
        config.bos_token_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    if tokenizer.eos_token_id is not None:
        config.eos_token_id = tokenizer.eos_token_id


def _ensure_tied(model):
    # Some torch/transformers conversion paths replace Parameter objects and
    # break weight sharing; always re-tie after load/convert.
    if model.output.weight is not model.tok_embeddings.weight:
        model.output.weight = model.tok_embeddings.weight
    if model.output.weight is not model.tok_embeddings.weight:
        raise RuntimeError("failed to restore tied tok_embeddings/output weights")


def _strip_duplicate_tied_key(output_dir):
    """Ensure output.weight is not duplicated in safetensors."""
    safetensors_path = Path(output_dir) / "model.safetensors"
    if not safetensors_path.is_file():
        return []
    from safetensors import safe_open
    with safe_open(str(safetensors_path), framework="pt") as handle:
        keys = list(handle.keys())
        metadata = handle.metadata() or {}
    if "output.weight" not in keys:
        return keys
    from safetensors.torch import load_file, save_file
    tensors = load_file(str(safetensors_path))
    tensors.pop("output.weight", None)
    save_file(tensors, str(safetensors_path), metadata=metadata)
    return list(tensors.keys())


def _from_pretrained_dtype(model_cls, output_dir, torch_dtype):
    kwargs = dict(trust_remote_code=True, local_files_only=True)
    try:
        return model_cls.from_pretrained(output_dir, dtype=torch_dtype, **kwargs)
    except TypeError:
        # transformers < 4.56 uses torch_dtype instead of dtype.
        return model_cls.from_pretrained(output_dir, torch_dtype=torch_dtype, **kwargs)


def export_model(config_name, checkpoint_path, output_dir, dtype="bfloat16", tokenizer_path=None):
    """
    导出模型为 HuggingFace transformers 格式

    Args:
        config_name: 回退模型配置名 (如 mindlm_0.2b_gdn)
        checkpoint_path: checkpoint 文件或包含 weights.pt 的目录
        output_dir: 输出目录
        dtype: 权重精度 (bfloat16/float16/float32)
        tokenizer_path: tokenizer 目录；默认 tokenizers/mindlm_tokenizer
    """
    if dtype not in ("bfloat16", "float16", "float32"):
        raise ValueError(f"unsupported dtype: {dtype}")
    torch_dtype = getattr(torch, dtype)
    ckpt_path = _resolve_checkpoint_path(checkpoint_path)

    # 1. tokenizer
    if tokenizer_path is None:
        tokenizer_path = str(project_root / "tokenizers" / "mindlm_tokenizer")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path, trust_remote_code=True, local_files_only=True,
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    vocab_size = len(tokenizer)
    print(f"Tokenizer 词表大小: {vocab_size}")

    # 2. checkpoint + config
    print(f"加载 checkpoint: {ckpt_path}")
    checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    state, saved_config, meta, source = _extract_state_and_config(
        checkpoint, ckpt_path, config_name,
    )
    print(f"配置来源: {source}; metadata: {meta}")

    for key in ("tok_embeddings.weight", "output.weight"):
        if key in state and state[key].shape[0] != vocab_size:
            raise ValueError(
                f"checkpoint/tokenizer vocabulary mismatch: {key} has "
                f"{state[key].shape[0]} tokens, tokenizer has {vocab_size}; "
                f"pass the matching --tokenizer_path"
            )
    if saved_config is not None:
        if not isinstance(saved_config, dict):
            raise ValueError("checkpoint config must be a dictionary")
        config = MindLMConfig(**saved_config)
        if config.vocab_size != vocab_size:
            raise ValueError(
                f"checkpoint/tokenizer vocabulary mismatch: config has "
                f"{config.vocab_size} tokens, tokenizer has {vocab_size}; "
                f"pass the matching --tokenizer_path"
            )
        _align_token_ids(config, tokenizer)
    else:
        config = build_model_config(config_name, tokenizer)

    if "tok_embeddings.weight" in state and "output.weight" in state:
        if not torch.equal(state["tok_embeddings.weight"], state["output.weight"]):
            raise ValueError(
                "checkpoint has different tok_embeddings.weight and output.weight; "
                "MindLM requires tied embeddings"
            )

    # 3. build model and load weights strictly
    model = MindLM(config)
    model.load_state_dict(state, strict=True)
    model = model.to(dtype=torch_dtype)
    _ensure_tied(model)
    param_keys = set(model.state_dict().keys())
    if param_keys != set(state.keys()):
        raise RuntimeError(
            f"state_dict key mismatch after load: "
            f"unexpected={sorted(param_keys - set(state))} "
            f"missing={sorted(set(state) - param_keys)}"
        )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params / 1e6:.2f}M")

    # 4. save model
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=True)
    saved_keys = _strip_duplicate_tied_key(output_dir)
    if "output.weight" in saved_keys:
        raise RuntimeError("tied output.weight was duplicated in model.safetensors")
    print(f"模型已保存: {output_dir}/ (safetensors keys: {len(saved_keys)})")

    # 5. config.json: architectures + auto_map
    config_path = os.path.join(output_dir, "config.json")
    with open(config_path, "r", encoding="utf-8") as f:
        config_dict = json.load(f)
    config_dict["architectures"] = ["MindLM"]
    config_dict["auto_map"] = {
        "AutoConfig": "modeling_mindlm.MindLMConfig",
        "AutoModelForCausalLM": "modeling_mindlm.MindLM",
    }
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)

    # 6. copy modeling code + __init__.py
    shutil.copy2(
        project_root / "mindlm" / "modeling_mindlm.py",
        os.path.join(output_dir, "modeling_mindlm.py"),
    )
    Path(output_dir, "__init__.py").touch(exist_ok=True)

    # 7. save tokenizer
    tokenizer.save_pretrained(output_dir)

    # 8. reload verification
    print("\n验证导出结果...")
    reloaded_config = AutoConfig.from_pretrained(output_dir, trust_remote_code=True)
    reloaded = _from_pretrained_dtype(AutoModelForCausalLM, output_dir, torch_dtype)
    reloaded.eval()
    reload_params = sum(p.numel() for p in reloaded.parameters())
    if reload_params != total_params:
        raise RuntimeError(
            f"reloaded parameter count mismatch: {reload_params} != {total_params}"
        )
    if reloaded.output.weight is not reloaded.tok_embeddings.weight:
        raise RuntimeError("reloaded model does not share tied embeddings")
    if reloaded.output.weight.dtype != torch_dtype:
        raise RuntimeError(
            f"reloaded dtype mismatch: {reloaded.output.weight.dtype} != {torch_dtype}"
        )
    for name, buffer in reloaded.named_buffers():
        if buffer.is_complex():
            raise RuntimeError(f"reloaded model still has complex buffer {name}")
    sample = torch.tensor([[0, 1]], dtype=torch.long)
    with torch.inference_mode():
        logits = reloaded(input_ids=sample).logits
    if not torch.isfinite(logits).all():
        raise RuntimeError("reloaded model produced non-finite logits")
    print(f"验证通过！重新加载参数量: {reload_params / 1e6:.2f}M, "
          f"config_type={type(reloaded_config).__name__}, dtype={reloaded.output.weight.dtype}")

    # 9. print output files and usage
    print("\n导出文件列表:")
    for f in sorted(os.listdir(output_dir)):
        full = os.path.join(output_dir, f)
        if not os.path.isfile(full):
            continue
        size = os.path.getsize(full)
        if size > 1024 * 1024:
            print(f"  {f}: {size / 1024 / 1024:.1f} MB")
        else:
            print(f"  {f}: {size / 1024:.1f} KB")

    print("\n使用方式:")
    print("  from transformers import AutoModelForCausalLM, AutoTokenizer")
    print(f'  model = AutoModelForCausalLM.from_pretrained("{output_dir}", trust_remote_code=True)')
    print(f'  tokenizer = AutoTokenizer.from_pretrained("{output_dir}", trust_remote_code=True)')
    return reloaded


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MindLM 模型导出")
    parser.add_argument("--config", choices=SUPPORTED_CONFIGS, default="mindlm_0.2b_gdn",
                        help="回退模型配置名")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="checkpoint 文件 (.pt/.pth) 或包含 weights.pt 的目录")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="输出目录")
    parser.add_argument("--tokenizer_path", type=str, default=None,
                        help="Tokenizer 目录；默认使用 tokenizers/mindlm_tokenizer")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["bfloat16", "float16", "float32"],
                        help="权重精度")
    args = parser.parse_args()

    export_model(args.config, args.checkpoint, args.output_dir, args.dtype, args.tokenizer_path)
