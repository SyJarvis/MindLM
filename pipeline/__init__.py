"""MindLM indexed training pipeline (proposal implementation, phase 1).

Provides immutable multi-shard JSONL indexing, deterministic global permutation
sampling, ordered concurrent prefetch, overlap pretrain packing, audited SFT
supervision rendering, token-normalized distributed training, and atomic
checkpoint commit/resume.
"""

from __future__ import annotations

from pipeline.contracts import (
    CHECKPOINT_FORMAT_VERSION,
    DEDUP_VERSION,
    DocumentBackend,
    INDEX_SCHEMA_VERSION,
    NORMALIZER_VERSION,
    PERMUTATION_ALGORITHM,
    PIPELINE_VERSION,
    SPLIT_VERSION,
    fingerprint_tokenizer,
    validate_contract,
)
from pipeline.token_store import (
    CorpusInputSpec,
    MegatronIndexedBackend,
    TOKEN_STORE_SCHEMA_VERSION,
    TokenIndexedBackend,
    TokenPrepConfig,
    open_indexed_backend,
    prepare_token_index,
)

__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "CorpusInputSpec",
    "DEDUP_VERSION",
    "DocumentBackend",
    "INDEX_SCHEMA_VERSION",
    "MegatronIndexedBackend",
    "NORMALIZER_VERSION",
    "PERMUTATION_ALGORITHM",
    "PIPELINE_VERSION",
    "SPLIT_VERSION",
    "TOKEN_STORE_SCHEMA_VERSION",
    "TokenIndexedBackend",
    "TokenPrepConfig",
    "fingerprint_tokenizer",
    "open_indexed_backend",
    "prepare_token_index",
    "validate_contract",
]
