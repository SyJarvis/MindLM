"""MiniDLLM configuration — a small LLaDA-style masked-diffusion language model."""
from dataclasses import dataclass
import json
import math
from pathlib import Path


QWEN3_VOCAB_SIZE = 151669  # Tokenizer vocabulary, excluding the diffusion MASK.
QWEN3_EOT_ID = 151643
QWEN3_CHAT_EOS_ID = 151645
QWEN3_CONFIG_NAME = "minidllm_0.3b_qwentk"
QWEN3_MODEL_VERSION = "v4-packed-0.3b-qwentk"
QWEN3_V5_CONFIG_NAME = "minidllm_0.3b_qwentk_v5"
QWEN3_V5_B8_CONFIG_NAME = "minidllm_0.3b_qwentk_v5_b8"
QWEN3_V5_MODEL_VERSION = "v5-packed-0.3b-qwentk"
QWEN3_V6_7B_A1B_CONFIG_NAME = "minidllm_7ba1b_qwentk"
QWEN3_V6_MODEL_VERSION = "v6-packed-moe-qwentk"
# MiniDLLM tokenizer_sha and MindLM tokenizer_fingerprint use different protocols.
QWEN3_TOKENIZER_SHA256 = "9635621108b138306cbc7077996c0690653e9cc313f3d8a2829a09ac13ad9669"
QWEN3_INDEXED_SHA256 = "54bb02c1a606dc0e7a5137a38837788d17dbeb61948a71be6b32d475070c7985"


@dataclass
class MiniDLLMConfig:
    # Architecture
    vocab_size: int = 6401            # 6400 BPE + 1 mask token
    mask_token_id: int = 6400
    d_model: int = 768
    n_layers: int = 8
    n_heads: int = 8
    head_dim: int = 96
    max_seq_len: int = 384
    dropout: float = 0.0
    norm_eps: float = 1e-6
    use_qk_norm: bool = True
    partial_rotary_factor: float = 0.5
    tie_word_embeddings: bool = False
    use_time_conditioning: bool = True

    # Data / tokenizer
    tokenizer_path: str = "/mnt/data2/reexen_datasets/llm_training/MindDiffLLM/mindlm_tokenizer"
    data_path: str = "/mnt/data2/reexen_datasets/llm_training/minimind_orig/pretrain_t2t.jsonl"

    # Diffusion (masking schedule)
    mask_schedule: str = "linear"     # linear | cosine

    # Training
    batch_size: int = 16
    max_steps: int = 300
    lr: float = 3e-4
    warmup_steps: int = 20
    grad_clip: float = 1.0
    weight_decay: float = 0.01
    log_every: int = 10
    eval_every: int = 100
    seed: int = 0
    device: str = "mps"               # auto-detect if "auto"

    # Checkpoints
    out_dir: str = "out"
    pretrain_ckpt: str = "out/pretrain.pt"

    def __post_init__(self):
        if self.device == "auto":
            import torch
            self.device = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu")


def config_800m(device="cpu"):
    cfg = MiniDLLMConfig(device=device)
    cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.head_dim = 1280, 24, 10, 128
    cfg.ffn_hidden_dim = 5120
    return cfg


@dataclass(kw_only=True)
class _Qwen3Config(MiniDLLMConfig):
    n_kv_heads: int
    ffn_hidden_dim: int
    rope_theta: float
    block_time_mode: str
    init_scheme: str
    time_hidden_dim: int = 32
    block_size: int = 16
    mask_sampling: str = "full_partial_50pct"
    loss_weighting: str = "token_sum"
    model_type: str = "minidllm"
    model_name: str = ""
    use_moe: bool = False
    first_k_dense_replace: int = 0
    moe_layer_freq: int = 1
    n_routed_experts: int = 0
    num_experts_per_tok: int = 0
    n_shared_experts: int = 0
    moe_intermediate_size: int = 0
    shared_expert_intermediate_size: int = 0
    scoring_func: str = "softmax"
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.0
    router_bias: bool = False
    router_dtype: str = "float32"
    aux_loss_alpha: float = 0.001
    seq_aux: bool = True
    drop_tokens: bool = False
    gradient_checkpointing: str = "off"

    def __post_init__(self):
        super().__post_init__()
        if self.gradient_checkpointing not in ("off", "all"):
            raise ValueError("gradient_checkpointing must be 'off' or 'all'")
        if self.use_moe:
            validate_moe_config(self)


def validate_moe_config(cfg):
    """Validate MoE architecture fields (aligned with MindLM MoE contract)."""
    if not getattr(cfg, "use_moe", False):
        return
    for name in ("n_routed_experts", "num_experts_per_tok", "moe_layer_freq", "moe_intermediate_size"):
        value = getattr(cfg, name, None)
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer for MoE")
    if cfg.num_experts_per_tok > cfg.n_routed_experts:
        raise ValueError("num_experts_per_tok cannot exceed n_routed_experts")
    first_k = getattr(cfg, "first_k_dense_replace", 0)
    if type(first_k) is not int or not 0 <= first_k < cfg.n_layers:
        raise ValueError("first_k_dense_replace must be between 0 and n_layers - 1")
    n_shared = getattr(cfg, "n_shared_experts", 0)
    if type(n_shared) is not int or n_shared not in (0, 1):
        raise ValueError("n_shared_experts must be 0 or 1")
    if n_shared:
        shared_dim = getattr(cfg, "shared_expert_intermediate_size", None)
        if type(shared_dim) is not int or shared_dim < 1:
            raise ValueError("shared_expert_intermediate_size must be a positive integer")
    if getattr(cfg, "scoring_func", "softmax") != "softmax":
        raise ValueError("scoring_func='softmax' is required")
    if getattr(cfg, "router_dtype", "float32") != "float32" or getattr(cfg, "router_bias", False):
        raise ValueError("MoE requires router_dtype='float32' and router_bias=False")
    if getattr(cfg, "drop_tokens", False):
        raise ValueError("Only dropless MoE (drop_tokens=False) is supported")
    if type(getattr(cfg, "norm_topk_prob", True)) is not bool or type(getattr(cfg, "seq_aux", True)) is not bool:
        raise ValueError("norm_topk_prob and seq_aux must be bool")
    scale = getattr(cfg, "routed_scaling_factor", 1.0)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("routed_scaling_factor must be finite and positive")
    alpha = getattr(cfg, "aux_loss_alpha", 0.001)
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("aux_loss_alpha must be finite and nonnegative")


def config_0_3b_qwentk(device="cpu"):
    """MindLM 0.3B backbone dimensions with Qwen3 tokens and one diffusion MASK."""
    path = Path(__file__).resolve().parents[1] / "config" / f"{QWEN3_CONFIG_NAME}.json"
    return _Qwen3Config(device=device, data_path="", **json.loads(path.read_text(encoding="utf-8")))


def config_0_3b_qwentk_v5(device="cpu", config_name=QWEN3_V5_CONFIG_NAME):
    """Time-free V5 0.3B backbone with Qwen3 tokens, uniform 1..B masking and block-mean ELBO."""
    path = Path(__file__).resolve().parents[1] / "config" / f"{config_name}.json"
    return _Qwen3Config(device=device, data_path="", **json.loads(path.read_text(encoding="utf-8")))


def config_0_3b_qwentk_v5_b8(device="cpu"):
    """Time-free V5 0.3B backbone with block_size=8."""
    return config_0_3b_qwentk_v5(device=device, config_name=QWEN3_V5_B8_CONFIG_NAME)


def config_7b_a1b_qwentk(device="cpu"):
    """Time-free V6 7B-A1B MoE backbone (24L, d=2048, GQA 16Q/4KV, 128E top-8 d=336 + 1S d=672)."""
    return config_0_3b_qwentk_v5(device=device, config_name=QWEN3_V6_7B_A1B_CONFIG_NAME)


def qwentk_model_config(cfg):
    """Architecture fields shared by the Qwen3 V4 checkpoint writer and evaluator."""
    keys = ("vocab_size", "mask_token_id", "d_model", "n_layers", "n_heads", "n_kv_heads",
            "head_dim", "ffn_hidden_dim", "max_seq_len", "dropout", "norm_eps", "rope_theta",
            "use_qk_norm", "partial_rotary_factor", "tie_word_embeddings", "block_time_mode",
            "init_scheme", "time_hidden_dim")
    return {key: getattr(cfg, key) for key in keys}


def qwentk_v5_model_config(cfg):
    """Architecture and recipe fields shared by the Qwen3 V5 checkpoint writer and evaluator."""
    keys = ("vocab_size", "mask_token_id", "d_model", "n_layers", "n_heads", "n_kv_heads",
            "head_dim", "ffn_hidden_dim", "max_seq_len", "dropout", "norm_eps", "rope_theta",
            "use_qk_norm", "partial_rotary_factor", "tie_word_embeddings", "use_time_conditioning",
            "block_time_mode", "block_size", "mask_sampling", "loss_weighting", "init_scheme")
    if getattr(cfg, "use_time_conditioning", False):
        keys = (*keys, "time_hidden_dim")
    return {key: getattr(cfg, key) for key in keys}


def qwentk_v6_model_config(cfg):
    """Architecture and MoE fields shared by the Qwen3 V6 checkpoint writer and evaluator."""
    values = qwentk_v5_model_config(cfg)
    moe_keys = (
        "use_moe", "first_k_dense_replace", "moe_layer_freq", "n_routed_experts",
        "num_experts_per_tok", "n_shared_experts", "moe_intermediate_size",
        "shared_expert_intermediate_size", "scoring_func", "norm_topk_prob",
        "routed_scaling_factor", "router_bias", "router_dtype", "aux_loss_alpha",
        "seq_aux", "drop_tokens",
    )
    for key in moe_keys:
        values[key] = getattr(cfg, key)
    return values
