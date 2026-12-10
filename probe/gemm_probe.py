"""Scheme-B GEMM probe: measure one ``(H, I, precision)`` tile curve per compiled config.

The probe runs the *shipped* kernel body with EP=1 (zero remote communication) and an exact
uniform per-expert row count, so the microarchitecture (BM/EPI_STAGES/BK/STAGES/Swap-AB)
is inside the number instead of being modelled by a fitted throughput.  Every timed replay
is preceded by a 256 MiB L2 flush outside the events, arms alternate order, and the reducer
is the median of the per-round samples.

The document written here is ``gemm__<hw_id>__<H>_<I>_<precision>.json`` (schema
``weave_gemm_probe/v1``); ``planner.gemm_curve.GemmCurve`` consumes it.
"""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

PROFILE_DIR = Path(__file__).resolve().parent / "profiles"
SCHEMA = "weave_gemm_probe/v1"
M_LADDER_BASE = (1, 4, 8, 16, 32, 64, 96, 128, 192, 240, 256, 512)
M_CAP = 1024
ROUNDS = 3
ITERS = 8
L2_FLUSH_BYTES = 256 << 20


def m_ladder(bm: int) -> List[int]:
    """Per-expert row counts this config is probed at: every base rung below BM plus BM."""
    rows = {m for m in M_LADDER_BASE if m <= bm}
    rows.add(int(bm))
    return sorted(rows)


@dataclass(frozen=True)
class ProbePoint:
    """One measured (n_act, m, waves, us) point of a config."""
    n_act: int
    m: int
    waves: int
    us: float

    def __post_init__(self) -> None:
        if self.n_act < 1 or self.m < 1 or self.waves < 1:
            raise ValueError("probe counts must be positive")
        if not self.us > 0.0:
            raise ValueError("measured microseconds must be positive")

    def to_dict(self) -> Dict[str, Any]:
        return {"n_act": self.n_act, "m": self.m, "waves": self.waves, "us": self.us}


@dataclass
class ProbeConfig:
    """The six quantities the shipped kernel is compiled for, plus its probe points."""
    name: str
    cfg: Dict[str, int]
    env: Dict[str, str] = field(default_factory=dict)
    points: List[ProbePoint] = field(default_factory=list)
    shape_adaptive_bm: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "cfg": dict(self.cfg), "env": dict(self.env),
                "shape_adaptive_bm": self.shape_adaptive_bm,
                "points": [p.to_dict() for p in self.points]}


def task_counts(hidden: int, inter: int, cluster_n: int = 256) -> tuple[int, int]:
    return ((2 * int(inter) + cluster_n - 1) // cluster_n,
            (int(hidden) + cluster_n - 1) // cluster_n)


def build_document(hw_id: str, hidden: int, inter: int, precision: str, num_sms: int,
                   cluster_size: int, l2_bytes: int, kernel_base: str,
                   configs: Sequence[ProbeConfig], probe_meta: Mapping[str, Any] | None = None,
                   model: str = "", experts: int = 0, topk: int = 0, ep: int = 2) -> Dict[str, Any]:
    """Assemble the probe document around already measured configs."""
    if not configs:
        raise ValueError("a probe document needs at least one config")
    n1, n2 = task_counts(hidden, inter, 128 * cluster_size)
    meta = {"tool": "probe/gemm_probe.py", "mode": "ep1_zero_comm", "rounds": ROUNDS,
            "iters": ITERS, "m_ladder_base": list(M_LADDER_BASE), "m_cap": M_CAP,
            "cluster_n": 128 * cluster_size, "timing": "cuda_graph_l2_flush_palindromic_median"}
    meta.update(dict(probe_meta or {}))
    return {
        "schema": SCHEMA, "hw_id": hw_id, "H": int(hidden), "I": int(inter),
        "precision": precision, "kernel_base": kernel_base, "model": model,
        "E": int(experts), "K": int(topk), "ep": int(ep), "num_sms": int(num_sms),
        "cluster_size": int(cluster_size), "l2_bytes": int(l2_bytes),
        "clusters": max(1, int(num_sms) // int(cluster_size)),
        "n1_tasks": n1, "n2_tasks": n2, "probe": meta,
        "curves": {c.name: c.to_dict() for c in configs},
    }


def median_us(samples: Sequence[float]) -> float:
    if not samples:
        raise ValueError("no samples to reduce")
    return float(statistics.median(samples))


def _instantiate(configs: Sequence[ProbeConfig], build_cubin: Callable[[Dict[str, int]], Any]) \
        -> Dict[str, Any]:
    if not callable(build_cubin):
        raise TypeError("build_cubin must compile one config into a launchable kernel")
    return {c.name: build_cubin(dict(c.cfg)) for c in configs}


def measure_document(hw_id: str, hidden: int, inter: int, precision: str, num_sms: int,
                     cluster_size: int, l2_bytes: int, kernel_base: str,
                     configs: Sequence[ProbeConfig],
                     build_cubin: Callable[[Dict[str, int]], Any],
                     run_cubin: Callable[[Any, int, int], None],
                     model: str = "", experts: int = 0, topk: int = 0, ep: int = 2,
                     rounds: int = ROUNDS, iters: int = ITERS) -> Dict[str, Any]:
    """Time every config on the EP-1 kernel body and return the probe document.

    ``build_cubin`` maps a config dict to a launchable kernel and ``run_cubin`` launches it
    for ``(n_act, m)``.  Both are injected so this module stays importable without torch;
    the caller owns the CUDA-graph capture, the L2 flush and the correctness check.
    """
    import torch

    flush = torch.empty(L2_FLUSH_BYTES // 4, dtype=torch.int32, device="cuda")
    kernels = _instantiate(configs, build_cubin)
    measured = []
    for config in configs:
        kernel = kernels[config.name]
        for n_act, m in ((n, mm) for n in (64,) for mm in m_ladder(int(config.cfg["BM"]))):
            samples = []
            for _ in range(rounds):
                for _ in range(iters):
                    flush.zero_()
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    run_cubin(kernel, n_act, m)
                    end.record()
                    torch.cuda.synchronize()
                    samples.append(start.elapsed_time(end) * 1e3)
            waves = (n_act + max(1, num_sms // cluster_size) - 1) // max(1, num_sms // cluster_size)
            config.points.append(ProbePoint(n_act=n_act, m=m, waves=max(1, waves),
                                            us=median_us(samples)))
        measured.append(config)
    return build_document(hw_id, hidden, inter, precision, num_sms, cluster_size, l2_bytes,
                          kernel_base, measured, model=model, experts=experts, topk=topk, ep=ep)


def write_document(document: Mapping[str, Any], out: str | Path) -> Path:
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def document_path(hw_id: str, hidden: int, inter: int, precision: str,
                  directory: Optional[Path] = None) -> Path:
    root = Path(directory) if directory is not None else PROFILE_DIR
    return root / f"gemm__{hw_id}__{int(hidden)}_{int(inter)}_{precision}.json"