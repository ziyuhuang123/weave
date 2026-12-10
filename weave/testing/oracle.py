"""NumPy MoE numerical Oracle: Dispatch -> GEMM1+SwiGLU -> GEMM2 -> Scatter+Combine."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


@dataclass(frozen=True)
class MoEStages:
    dispatched: tuple[np.ndarray, ...]
    gemm1: tuple[np.ndarray, ...]
    gemm2: tuple[np.ndarray, ...]
    combined: np.ndarray


def dispatch(x: np.ndarray, expert_ids: np.ndarray, n_experts: int) -> tuple[np.ndarray, ...]:
    ids = np.asarray(expert_ids)
    if x.ndim != 2 or ids.shape != (x.shape[0],):
        raise ValueError("expected x[S,H] and expert_ids[S]")
    return tuple(x[ids == expert] for expert in range(n_experts))


def gemm1_swiglu(tokens: np.ndarray, w1: np.ndarray, w3: np.ndarray) -> np.ndarray:
    return silu(tokens @ w1) * (tokens @ w3)


def gemm2(hidden: np.ndarray, w2: np.ndarray) -> np.ndarray:
    return hidden @ w2


def scatter_combine(outputs: tuple[np.ndarray, ...], expert_ids: np.ndarray,
                    n_tokens: int, gates: np.ndarray | None = None) -> np.ndarray:
    ids = np.asarray(expert_ids)
    width = outputs[0].shape[1] if outputs else 0
    out = np.zeros((n_tokens, width), dtype=np.float64)
    for expert, rows in enumerate(outputs):
        mask = ids == expert
        out[mask] = rows
    if gates is not None:
        out *= np.asarray(gates, dtype=np.float64).reshape(-1, 1)
    return out


def moe_forward_staged(x: np.ndarray, expert_ids: np.ndarray, w1: np.ndarray,
                       w3: np.ndarray, w2: np.ndarray, gates: np.ndarray | None = None) -> MoEStages:
    n_experts = w1.shape[0]
    dispatched = dispatch(np.asarray(x, dtype=np.float64), expert_ids, n_experts)
    stage1 = tuple(gemm1_swiglu(rows, w1[e], w3[e]) for e, rows in enumerate(dispatched))
    stage2 = tuple(gemm2(rows, w2[e]) for e, rows in enumerate(stage1))
    combined = scatter_combine(stage2, expert_ids, len(expert_ids), gates)
    return MoEStages(dispatched, stage1, stage2, combined)


def moe_forward(x: np.ndarray, expert_ids: np.ndarray, w1: np.ndarray, w3: np.ndarray,
                w2: np.ndarray, gates: np.ndarray | None = None) -> np.ndarray:
    return moe_forward_staged(x, expert_ids, w1, w3, w2, gates).combined


def fake_quantize(x: np.ndarray, kind: str = "fp8") -> np.ndarray:
    array = np.asarray(x, dtype=np.float64)
    if kind == "fp8":
        levels, clip = 448.0, 448.0
    elif kind == "fp4":
        levels, clip = 6.0, 6.0
    else:
        raise ValueError(f"unsupported quantization kind {kind!r}")
    max_abs = float(np.max(np.abs(array))) if array.size else 0.0
    if max_abs == 0.0:
        return array.copy()
    scale = max_abs / levels
    return np.clip(np.round(array / scale), -clip, clip) * scale


def quantization_error(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    ref = np.asarray(reference, dtype=np.float64)
    got = np.asarray(candidate, dtype=np.float64)
    denom = max(1e-12, float(np.max(np.abs(ref))))
    diff = np.abs(ref - got)
    return {"max_abs": float(diff.max()) if diff.size else 0.0,
            "max_rel": float(diff.max() / denom) if diff.size else 0.0,
            "mean_abs": float(diff.mean()) if diff.size else 0.0}


def moe_forward_quantized(x: np.ndarray, expert_ids: np.ndarray, w1: np.ndarray,
                          w3: np.ndarray, w2: np.ndarray, kind: str = "fp8",
                          gates: np.ndarray | None = None) -> np.ndarray:
    return moe_forward(fake_quantize(x, kind), expert_ids, fake_quantize(w1, kind),
                       fake_quantize(w3, kind), fake_quantize(w2, kind), gates)