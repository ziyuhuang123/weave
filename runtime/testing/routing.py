"""Deterministic routing distributions shared by the oracle, the cost model and ABBA."""
from __future__ import annotations

import numpy as np

SPECS = ("uniform", "zipf:1.1", "empty_experts", "odd_tail_m", "hot_expert_512")


def _zipf_weights(experts: int, exponent: float) -> np.ndarray:
    ranks = np.arange(1, experts + 1, dtype=np.float64)
    weights = 1.0 / np.power(ranks, exponent)
    return weights / weights.sum()


def generate_routing(n_tokens: int, n_experts: int, spec: str = "uniform",
                     seed: int = 0) -> np.ndarray:
    if n_tokens <= 0 or n_experts <= 0:
        raise ValueError("n_tokens and n_experts must be positive")
    rng = np.random.default_rng(seed)
    if spec == "uniform":
        return rng.integers(0, n_experts, size=n_tokens, dtype=np.int32)
    if spec.startswith("zipf:"):
        try:
            exponent = float(spec.split(":", 1)[1])
        except ValueError:
            raise ValueError(f"bad zipf exponent in {spec!r}") from None
        if exponent <= 0:
            raise ValueError("zipf exponent must be positive")
        return rng.choice(n_experts, size=n_tokens,
                          p=_zipf_weights(n_experts, exponent)).astype(np.int32)
    if spec == "empty_experts":
        active = max(1, n_experts // 2)
        if n_experts > 1:
            active = min(active, n_experts - 1)
        return (np.arange(n_tokens, dtype=np.int32) % active).astype(np.int32)
    if spec == "odd_tail_m":
        if n_experts < 2:
            raise ValueError("odd_tail_m needs at least two experts")
        ids = np.empty(n_tokens, dtype=np.int32)
        ids[:-1] = np.arange(n_tokens - 1, dtype=np.int32) % (n_experts - 1)
        ids[-1] = n_experts - 1
        return ids
    if spec == "hot_expert_512":
        if n_tokens < 512 or n_experts < 2:
            raise ValueError("hot_expert_512 needs >=512 tokens and >=2 experts")
        ids = rng.integers(1, n_experts, size=n_tokens, dtype=np.int32)
        ids[:512] = 0
        return ids
    raise ValueError(f"unknown routing spec {spec!r}; expected one of {SPECS} or zipf:<s>")


def expert_histogram(expert_ids: np.ndarray, n_experts: int) -> np.ndarray:
    ids = np.asarray(expert_ids)
    if ids.ndim != 1 or (ids.size and (ids.min() < 0 or ids.max() >= n_experts)):
        raise ValueError("expert_ids out of range")
    return np.bincount(ids, minlength=n_experts).astype(np.int64)