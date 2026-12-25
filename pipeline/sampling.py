"""Deterministic global epoch permutation, multi-source mixing, and rank sharding."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from pipeline.contracts import (
    PERMUTATION_ALGORITHM,
    derive_seed_uint64,
    sha256_bytes,
    sha256_file,
)


@dataclass(frozen=True)
class EpochPlan:
    """Immutable global sequence plan for one epoch and its audit metadata."""

    epoch: int
    mode: str
    algorithm: str
    seed: int
    derived_seed: int
    sequence: np.ndarray  # uint64 logical index IDs (may be memmap)
    memmap_path: Optional[Path]
    sequence_sha256: str
    source_stats: dict[str, Any]
    next_source_cursors: dict[int, int]


@dataclass(frozen=True)
class RankShard:
    """Rank-local slice of a global epoch sequence plus explicit tail accounting."""

    rank: int
    world_size: int
    tail_policy: str
    rank_ids: np.ndarray  # uint64 logical index IDs owned by this rank
    global_usable_length: int
    dropped_ids: np.ndarray
    padded_ids: np.ndarray


def _hash_uint64_array(arr: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(arr, dtype=np.uint64)
    return sha256_bytes(contiguous.tobytes())


def _write_or_load_memmap(path: Path, array: np.ndarray) -> tuple[np.ndarray, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        with tmp.open("wb") as stream:
            np.save(stream, np.ascontiguousarray(array, dtype=np.uint64), allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    file_hash = sha256_file(path)
    mm = np.load(path, mmap_mode="r")
    return mm, file_hash


def generate_epoch_permutation(
    train_ids: Sequence[int] | np.ndarray,
    seed: int,
    epoch: int,
    cache_dir: Optional[os.PathLike[str] | str] = None,
    tag: str = "global",
) -> EpochPlan:
    """Generate a deterministic bijection over ``train_ids`` and optionally mmap it."""
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
        raise ValueError("epoch must be a non-negative integer")
    base_ids = np.ascontiguousarray(train_ids, dtype=np.uint64)
    n = int(base_ids.shape[0])
    base_hash = _hash_uint64_array(base_ids)
    derived_seed = derive_seed_uint64(PERMUTATION_ALGORITHM, tag, seed, epoch, n, base_hash)
    rng = np.random.Generator(np.random.PCG64(derived_seed))
    order = rng.permutation(n)
    permuted = base_ids[order]

    memmap_path: Optional[Path] = None
    if cache_dir is not None:
        memmap_path = Path(cache_dir) / f"perm_{tag}_seed{seed}_epoch{epoch}_{derived_seed:016x}.npy"
        permuted_view, seq_sha = _write_or_load_memmap(memmap_path, permuted)
    else:
        permuted_view = permuted
        seq_sha = _hash_uint64_array(permuted)

    return EpochPlan(
        epoch=epoch,
        mode="natural",
        algorithm=PERMUTATION_ALGORITHM,
        seed=seed,
        derived_seed=derived_seed,
        sequence=permuted_view,
        memmap_path=memmap_path,
        sequence_sha256=seq_sha,
        source_stats={
            "total_draws": n,
            "unique_covered": n,
            "coverage_ratio": 1.0 if n > 0 else 0.0,
            "duplicate_draws": 0,
            "exhausted_sources": [],
        },
        next_source_cursors={},
    )


def build_epoch_source_schedule(
    train_ids: Sequence[int] | np.ndarray,
    source_id_column: np.ndarray,
    seed: int,
    epoch: int,
    mode: str = "natural",
    source_weights: Optional[Mapping[int, float]] = None,
    total_draws: Optional[int] = None,
    source_cursors: Optional[Mapping[int, int]] = None,
    exhaustion_policy: str = "stop",
    weight_unit: str = "rows",
    token_length_column: Optional[np.ndarray] = None,
    cache_dir: Optional[os.PathLike[str] | str] = None,
) -> EpochPlan:
    """Build an epoch-level global ID sequence under natural, quota, or replacement mixing.

    Modes:
      - ``natural``: global permutation without replacement over ``train_ids``.
      - ``quota_without_replacement``: per-source deterministic permutation +
        smooth weighted deficit scheduling without replacement; tracks source
        cursors for cross-epoch rotation and reports exhausted sources.
        Supports ``weight_unit="rows"`` or ``weight_unit="tokens"`` (using
        frozen per-document ``token_length_column`` for exact token-ratio mixing).
      - ``weighted_with_replacement``: draws ``total_draws`` samples with
        replacement according to ``source_weights``, reporting coverage and
        duplication explicitly.
    """
    if mode == "natural":
        return generate_epoch_permutation(train_ids, seed=seed, epoch=epoch, cache_dir=cache_dir)
    if mode not in ("quota_without_replacement", "weighted_with_replacement"):
        raise ValueError(f"unsupported mixing mode: {mode!r}")
    if weight_unit not in ("rows", "tokens"):
        raise ValueError("weight_unit must be 'rows' or 'tokens'")
    if weight_unit == "tokens" and token_length_column is None:
        raise ValueError("weight_unit='tokens' requires token_length_column")
    if not source_weights:
        raise ValueError(f"mode={mode!r} requires non-empty source_weights")
    if any(w <= 0 for w in source_weights.values()):
        raise ValueError("all source_weights must be positive")

    ids = np.ascontiguousarray(train_ids, dtype=np.uint64)
    by_source: dict[int, list[int]] = defaultdict(list)
    for pos in ids.tolist():
        by_source[int(source_id_column[pos])].append(pos)

    declared_sources = sorted(int(s) for s in source_weights.keys())
    for src in declared_sources:
        if src not in by_source or not by_source[src]:
            raise ValueError(f"source_id {src} has no available train records")

    norm_total = float(sum(source_weights[s] for s in declared_sources))
    probs = {s: float(source_weights[s]) / norm_total for s in declared_sources}
    derived_seed = derive_seed_uint64(
        PERMUTATION_ALGORITHM,
        mode,
        weight_unit,
        seed,
        epoch,
        declared_sources,
        [probs[s] for s in declared_sources],
        total_draws,
    )

    if mode == "quota_without_replacement":
        if exhaustion_policy not in ("stop", "redistribute"):
            raise ValueError("exhaustion_policy must be 'stop' or 'redistribute'")
        # Build per-source deterministic permutations rotated by any carried cursor.
        pools: dict[int, np.ndarray] = {}
        cursors: dict[int, int] = {}
        for src in declared_sources:
            src_arr = np.asarray(by_source[src], dtype=np.uint64)
            src_seed = derive_seed_uint64(PERMUTATION_ALGORITHM, "source_pool", seed, epoch, src, len(src_arr))
            src_rng = np.random.Generator(np.random.PCG64(src_seed))
            perm = src_arr[src_rng.permutation(len(src_arr))]
            start_cur = int((source_cursors or {}).get(src, 0)) % len(perm)
            pools[src] = np.concatenate([perm[start_cur:], perm[:start_cur]]) if start_cur else perm
            cursors[src] = 0

        max_possible = sum(len(pools[s]) for s in declared_sources)
        target_draws = max_possible if total_draws is None else min(total_draws, max_possible)
        chosen: list[int] = []
        credits: dict[int, float] = {s: 0.0 for s in declared_sources}
        exhausted: list[int] = []
        active = list(declared_sources)
        per_source_draws: Counter[int] = Counter()
        per_source_tokens: Counter[int] = Counter()

        for _ in range(target_draws):
            if not active:
                break
            if weight_unit == "rows":
                active_weight_sum = sum(probs[s] for s in active)
                for s in active:
                    credits[s] += probs[s] / active_weight_sum
                best = max(active, key=lambda s: (credits[s], -s))
                credits[best] -= 1.0
                picked_idx = int(pools[best][cursors[best]])
                if token_length_column is not None:
                    per_source_tokens[best] += int(token_length_column[picked_idx])
            else:
                assert token_length_column is not None
                # Token-proportional deficit scheduling: pick the active source most
                # behind its target token share (minimum consumed_tokens / target_weight).
                active_weight_sum = sum(probs[s] for s in active)
                best = min(
                    active,
                    key=lambda s: (per_source_tokens[s] / (probs[s] / active_weight_sum), s),
                )
                picked_idx = int(pools[best][cursors[best]])
                per_source_tokens[best] += max(1, int(token_length_column[picked_idx]))

            chosen.append(picked_idx)
            cursors[best] += 1
            per_source_draws[best] += 1
            if cursors[best] >= len(pools[best]):
                exhausted.append(best)
                active.remove(best)
                if exhaustion_policy == "stop":
                    break

        seq = np.asarray(chosen, dtype=np.uint64)
        next_cursors = {
            s: ((int((source_cursors or {}).get(s, 0)) + cursors[s]) % len(pools[s]))
            for s in declared_sources
        }
        memmap_path: Optional[Path] = None
        if cache_dir is not None:
            memmap_path = Path(cache_dir) / f"schedule_quota_seed{seed}_epoch{epoch}_{derived_seed:016x}.npy"
            seq_view, seq_sha = _write_or_load_memmap(memmap_path, seq)
        else:
            seq_view = seq
            seq_sha = _hash_uint64_array(seq)

        stats: dict[str, Any] = {
            "total_draws": int(len(seq)),
            "unique_covered": int(len(seq)),
            "duplicate_draws": 0,
            "weight_unit": weight_unit,
            "exhaustion_policy": exhaustion_policy,
            "exhausted_sources": exhausted,
            "per_source_draws": {str(s): int(per_source_draws[s]) for s in declared_sources},
            "per_source_pool_size": {str(s): int(len(pools[s])) for s in declared_sources},
        }
        if token_length_column is not None:
            stats["per_source_tokens"] = {str(s): int(per_source_tokens[s]) for s in declared_sources}
            stats["total_tokens"] = int(sum(per_source_tokens.values()))

        return EpochPlan(
            epoch=epoch,
            mode=mode,
            algorithm=PERMUTATION_ALGORITHM,
            seed=seed,
            derived_seed=derived_seed,
            sequence=seq_view,
            memmap_path=memmap_path,
            sequence_sha256=seq_sha,
            source_stats=stats,
            next_source_cursors=next_cursors,
        )

    # weighted_with_replacement
    if total_draws is None or total_draws < 1:
        raise ValueError("weighted_with_replacement requires positive total_draws")
    rng = np.random.Generator(np.random.PCG64(derived_seed))
    src_prob_vec = np.asarray([probs[s] for s in declared_sources], dtype=np.float64)
    src_prob_vec = src_prob_vec / src_prob_vec.sum()
    drawn_src_indices = rng.choice(len(declared_sources), size=total_draws, replace=True, p=src_prob_vec)

    pools_arr = {s: np.asarray(by_source[s], dtype=np.uint64) for s in declared_sources}
    seq = np.empty(total_draws, dtype=np.uint64)
    per_source_draws = Counter()
    for pos_idx, src_idx in enumerate(drawn_src_indices.tolist()):
        src = declared_sources[src_idx]
        pool = pools_arr[src]
        pick = int(rng.integers(0, len(pool)))
        seq[pos_idx] = pool[pick]
        per_source_draws[src] += 1

    unique_count = int(np.unique(seq).size)
    duplicate_draws = int(total_draws - unique_count)
    total_pool = sum(len(pools_arr[s]) for s in declared_sources)
    memmap_path = None
    if cache_dir is not None:
        memmap_path = Path(cache_dir) / f"schedule_repl_seed{seed}_epoch{epoch}_{derived_seed:016x}.npy"
        seq_view, seq_sha = _write_or_load_memmap(memmap_path, seq)
    else:
        seq_view = seq
        seq_sha = _hash_uint64_array(seq)

    return EpochPlan(
        epoch=epoch,
        mode=mode,
        algorithm=PERMUTATION_ALGORITHM,
        seed=seed,
        derived_seed=derived_seed,
        sequence=seq_view,
        memmap_path=memmap_path,
        sequence_sha256=seq_sha,
        source_stats={
            "total_draws": int(total_draws),
            "unique_covered": unique_count,
            "coverage_ratio": float(unique_count / total_pool) if total_pool > 0 else 0.0,
            "duplicate_draws": duplicate_draws,
            "duplication_ratio": float(duplicate_draws / total_draws),
            "per_source_draws": {str(s): int(per_source_draws[s]) for s in declared_sources},
            "per_source_pool_size": {str(s): int(len(pools_arr[s])) for s in declared_sources},
        },
        next_source_cursors={},
    )


def shard_epoch_sequence(
    global_sequence: np.ndarray,
    rank: int,
    world_size: int,
    tail_policy: str = "drop",
) -> RankShard:
    """Partition an already-permuted global sequence across DDP ranks via ``P[r::W]``."""
    if not isinstance(world_size, int) or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    if not isinstance(rank, int) or not 0 <= rank < world_size:
        raise ValueError("rank must satisfy 0 <= rank < world_size")
    if tail_policy not in ("drop", "pad"):
        raise ValueError("tail_policy must be 'drop' or 'pad'")

    n = int(len(global_sequence))
    remainder = n % world_size
    if remainder == 0 or n == 0:
        effective = np.asarray(global_sequence, dtype=np.uint64)
        dropped = np.zeros(0, dtype=np.uint64)
        padded = np.zeros(0, dtype=np.uint64)
    elif tail_policy == "drop":
        usable = n - remainder
        effective = np.asarray(global_sequence[:usable], dtype=np.uint64)
        dropped = np.asarray(global_sequence[usable:], dtype=np.uint64)
        padded = np.zeros(0, dtype=np.uint64)
    else:
        pad_count = world_size - remainder
        pad_indices = [int(global_sequence[i % n]) for i in range(pad_count)]
        padded = np.asarray(pad_indices, dtype=np.uint64)
        effective = np.concatenate([np.asarray(global_sequence, dtype=np.uint64), padded])
        dropped = np.zeros(0, dtype=np.uint64)

    rank_ids = np.ascontiguousarray(effective[rank::world_size], dtype=np.uint64)
    return RankShard(
        rank=rank,
        world_size=world_size,
        tail_policy=tail_policy,
        rank_ids=rank_ids,
        global_usable_length=int(len(effective)),
        dropped_ids=dropped,
        padded_ids=padded,
    )


def measure_domain_mixing(
    domain_sequence: Sequence[int] | np.ndarray,
    window_size: int = 100,
) -> dict[str, Any]:
    """Audit domain mixing: longest homogeneous run and per-window domain counts."""
    seq = [int(x) for x in domain_sequence]
    if not seq:
        return {"length": 0, "max_same_domain_run": 0, "windows": []}
    max_run = 1
    current_run = 1
    for idx in range(1, len(seq)):
        if seq[idx] == seq[idx - 1]:
            current_run += 1
            if current_run > max_run:
                max_run = current_run
        else:
            current_run = 1
    windows = []
    for start in range(0, len(seq), max(window_size, 1)):
        chunk = seq[start : start + window_size]
        counts = Counter(chunk)
        windows.append({str(k): int(v) for k, v in sorted(counts.items())})
    return {
        "length": len(seq),
        "max_same_domain_run": max_run,
        "windows": windows,
    }
