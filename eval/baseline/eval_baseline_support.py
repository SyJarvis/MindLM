"""Checkpoint-local loading and frozen training-identity verification."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

INPUT_TOKENS = 9_999_220_736
PACKED_ROWS = 4_882_432
SEQ_LEN = 2048
BLOCK_SIZE = 16


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_training_state(path):
    import torch
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(state, dict) or "global_update" not in state:
        raise ValueError("MindLM train_state.pt does not contain a committed training state")
    return state


def canonical_sha(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def extract_mindlm_state(ckpt_path):
    """Allow only a pure tensor mapping or a conventional model checkpoint."""
    import torch
    saved = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=True)
    if isinstance(saved, dict) and isinstance(saved.get("model"), dict):
        state = saved["model"]
        if state and all(key.startswith("module.") for key in state):
            state = {key.removeprefix("module."): value for key, value in state.items()}
        if not state or not all(isinstance(value, torch.Tensor) for value in state.values()):
            raise ValueError("MindLM model checkpoint does not contain only tensor weights")
        return (state, saved.get("config"),
                {"step": saved.get("step"), "epoch": saved.get("epoch"),
                 "training_stage": saved.get("training_stage")}, "checkpoint.config")
    if (isinstance(saved, dict) and saved
            and all(isinstance(value, torch.Tensor) for value in saved.values())):
        return dict(saved), None, {"step": None, "epoch": None, "training_stage": None}, None
    raise ValueError("unsupported MindLM checkpoint format")


def check_mindlm_contract_syntax(contract):
    """Check actual pipeline.v1 fields, not legacy eval checkpoint fields."""
    if not isinstance(contract, dict) or contract.get("task") != "pretrain":
        raise ValueError("MindLM training contract is not pretrain")
    if contract.get("pipeline_version") != "1.0.0":
        raise ValueError("unsupported MindLM pipeline contract")
    training = contract.get("training", {})
    if training.get("dtype") != "bfloat16" or training.get("max_seq_len") != SEQ_LEN:
        raise ValueError("MindLM training contract is not BF16 at sequence length 2048")
    cfg = contract.get("model_config", {})
    if cfg.get("model_type") != "mindlm" or cfg.get("vocab_size") != 151669:
        raise ValueError("MindLM architecture is not the frozen Qwen3 model")
    if cfg.get("use_linear_attn") is not False or cfg.get("layer_types") != ["attention"] * 32:
        raise ValueError("MindLM must use the dense AR+GQA attention path")


def check_mindlm_training_budget(state, contract, permutation):
    """Verify all rank cursors and the same raw-array hash used by MiniDLLM."""
    if contract.get("world_size") != 8:
        raise ValueError("frozen MindLM contract requires eight training ranks")
    ranks = state.get("rank_states")
    if not isinstance(ranks, list) or len(ranks) != contract["world_size"]:
        raise ValueError("committed checkpoint lacks all rank training cursors")
    summaries = []
    for index, rank_state in enumerate(ranks):
        if not isinstance(rank_state, dict) or rank_state.get("rank") != index:
            raise ValueError("rank checkpoint identity or ordering mismatch")
        for key in ("global_update", "epoch", "epoch_complete"):
            if rank_state.get(key) != state.get(key):
                raise ValueError(f"rank {index} {key} differs from committed checkpoint")
        stream = rank_state.get("stream_state", {})
        if stream.get("kind") != "pretrain" or stream.get("flushed_tail") is not False:
            raise ValueError("unexpected pretrain stream at the fixed mid-epoch checkpoint")
        packer = stream.get("packer", {})
        if packer.get("seq_len") != SEQ_LEN or packer.get("boundary_token_id") != 151643:
            raise ValueError("pretrain stream sequence/boundary contract mismatch")
        stats = packer.get("stats", {})
        emitted = packer.get("emitted_records")
        if type(emitted) is not int or emitted < 1:
            raise ValueError("rank emitted-record cursor is absent")
        if stats.get("full_records") != emitted or stats.get("supervised_tokens") != emitted * SEQ_LEN:
            raise ValueError(f"rank {index} supervision cursor is inconsistent")
        summaries.append({"rank": index, "emitted_records": emitted,
                          "supervised_tokens": stats.get("supervised_tokens"),
                          "next_logical_pos": stream.get("next_logical_pos")})
    tokens = sum(item["supervised_tokens"] for item in summaries)
    records = sum(item["emitted_records"] for item in summaries)
    if tokens != INPUT_TOKENS or records != PACKED_ROWS:
        raise ValueError(f"all-rank training input is {tokens}, not frozen {INPUT_TOKENS} tokens")
    if permutation.get("sequence_sha256") != "ebd9af5887f3c20d04f5dd524223d76699e45808daa37e6d800e2cf72d2507c5":
        raise ValueError("MindLM raw permutation array differs from the MiniDLLM data contract")
    actual = verify_permutation(permutation["path"])
    if actual != permutation:
        raise ValueError("permutation on-disk state differs from its preflight digest")
    return {"permutation": actual, "ranks": summaries, "supervised_tokens": tokens,
            "packed_rows": records}


def verify_permutation(path):
    """Hash the NPY payload independently of NPY header/metadata formatting."""
    import numpy as np
    path = Path(path)
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    expected_name = "perm_global_seed1337_epoch0_6e157c76dea13704.npy"
    if path.name != expected_name or array.dtype != np.uint64 or array.shape != (96788658,):
        raise ValueError("unexpected global epoch-zero permutation asset")
    return {"path": str(path), "size_bytes": path.stat().st_size,
            "shape": list(array.shape), "dtype": str(array.dtype),
            "sequence_sha256": hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest(),
            "file_sha256": file_sha256(path)}


def verify_tokenizer(path, contract):
    expected = contract.get("tokenizer", {}).get("files", {})
    path = Path(path)
    actual = {str(item.relative_to(path)): item for item in path.rglob("*") if item.is_file()}
    if set(actual) != set(expected) or not expected:
        raise ValueError("tokenizer files differ from the MindLM contract")
    hashes = {name: file_sha256(item) for name, item in actual.items()}
    if hashes != expected:
        raise ValueError("tokenizer files fail their MindLM contract SHA-256")
    return hashes


def load_mindlm_training_state(checkpoint_path, atomic_dir):
    """Verify committed weights, training contract, and rank-zero load identity."""
    if not atomic_dir:
        train_path = checkpoint_path.parent / "train_state.pt"
        checksums_path = checkpoint_path.parent / "checksums.json"
        weights_path = checkpoint_path
        manifest_path = checkpoint_path.parent / "COMMIT_MANIFEST.json"
        if not train_path.is_file() or not manifest_path.is_file():
            return None, None
    else:
        train_path = checkpoint_path / "train_state.pt"
        checksums_path = checkpoint_path / "checksums.json"
        weights_path = checkpoint_path / "weights.pt"
        manifest_path = checkpoint_path / "COMMIT_MANIFEST.json"
    for path in (train_path, checksums_path, weights_path, manifest_path):
        if not path.is_file():
            raise ValueError(f"missing complete MindLM checkpoint file: {path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("committed") is not True or manifest.get("global_update") != 4768:
        raise ValueError("MindLM must use committed global update 4768")
    state = load_training_state(train_path)
    if state.get("global_update") != 4768 or state.get("training_stage") != "pretrain":
        raise ValueError("train_state identity is not pretrain step 4768")
    if state.get("epoch_complete") is not False:
        raise ValueError("step 4768 is a mid-epoch checkpoint, not a completed epoch")
    if state.get("format_version") != manifest.get("format_version"):
        raise ValueError("checkpoint state/manifest format mismatch")
    contract = state.get("contract")
    if not isinstance(contract, dict) or manifest.get("contract_sha256") != canonical_sha(contract):
        raise ValueError("training contract is absent or fails its manifest SHA-256")
    check_mindlm_contract_syntax(contract)
    checksums = json.loads(checksums_path.read_text())
    trained_hash = file_sha256(train_path)
    if checksums.get("train_state.pt") != trained_hash or checksums.get("weights.pt") != file_sha256(weights_path):
        raise ValueError("weights/train_state hashes differ from checksums.json")
    if manifest.get("checksums_sha256") != file_sha256(checksums_path):
        raise ValueError("checksums.json fails manifest verification")
    return state.get("model_config"), {
        "manifest": manifest, "contract": contract,
        "weights_sha256": checksums["weights.pt"],
        "train_state_sha256": trained_hash,
        "contract_sha256": manifest.get("contract_sha256"),
        "train_state": state,
    }
