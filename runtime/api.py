"""Stable, CPU-only facade for offline planning and bundled build resources."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from planner.amd_model import AmdCostModel
from planner.costmodel import PhysicalCostModel, Workload
from planner.cpp_bridge import CostModelBridge
from planner.plan import WeavePlan, derive_gemm_config
from probe.hwprobe import available_profiles, load_profile_by_hw

__version__ = "1.0.0"
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
PLATFORM_ALIASES = {
    "b300": "sm103", "sm103": "sm103",
    "h20": "sm90", "sm90": "sm90",
    "mi308x": "gfx942", "gfx942": "gfx942",
}
__all__ = (
    "__version__", "WeavePlan", "derive_gemm_config", "select_plan",
    "available_profiles", "kernel_include_dir", "build_cpp_engine",
)


def _platform(name: str) -> str:
    key = str(name).strip().lower().replace("_", "").replace("-", "")
    if key not in PLATFORM_ALIASES:
        raise ValueError(f"unknown platform {name!r}; expected B300, H20, or MI308X")
    return PLATFORM_ALIASES[key]


def kernel_include_dir(platform: str) -> Path:
    """Return the installed include root for a platform's complete kernel closure."""
    root = PACKAGE_ROOT / "kernels" / _platform(platform) / "include"
    if not root.is_dir():
        raise FileNotFoundError(f"bundled kernel include directory is missing: {root}")
    return root


def build_cpp_engine(out_dir: str | Path | None = None) -> CostModelBridge:
    """Build and load the bundled CPU C++17 timeline engine with the system g++."""
    return CostModelBridge.build(out_dir=out_dir)


def _model_shape(model: str) -> tuple[int, int]:
    text = str(model).strip().lower().replace("×", "x")
    if text in {"default", "moe64"}:
        text = "6144x3072"
    parts = text.split("x")
    if len(parts) != 2:
        raise ValueError("model must be 'default' or HIDDENxINTER, for example 6144x3072")
    try:
        hidden, inter = (int(part, 10) for part in parts)
    except ValueError:
        raise ValueError("model dimensions must be decimal integers") from None
    if hidden <= 0 or inter <= 0:
        raise ValueError("model dimensions must be positive")
    return hidden, inter


def _zipf_rows(total: int, experts: int, exponent: float) -> tuple[int, ...]:
    weights = [1.0 / (index + 1) ** exponent for index in range(experts)]
    scale = total / sum(weights)
    raw = [weight * scale for weight in weights]
    counts = [int(value) for value in raw]
    order = sorted(range(experts), key=lambda i: raw[i] - counts[i], reverse=True)
    for index in order[:total - sum(counts)]:
        counts[index] += 1
    return tuple(counts)


def select_plan(
    platform: str = "B300", model: str = "default", S: int = 4096,
    zipf: float = 1.1, *, experts: int = 64, ep: int | None = None,
) -> tuple[WeavePlan, dict[str, Any]]:
    """Select the lowest-predicted-time plan for model geometry, S rows, and Zipf skew.

    S is the total number of expert-routed rows, already including top-k and EP.
    The returned mapping always contains ``predicted_us``; the plan exposes exactly
    five knobs and seven closed-form GEMM parameters.
    """
    arch = _platform(platform)
    if isinstance(S, bool) or not isinstance(S, int) or S <= 0:
        raise ValueError("S must be a positive integer")
    if isinstance(experts, bool) or not 1 <= experts <= 512:
        raise ValueError("experts must be an integer in [1, 512]")
    zipf = float(zipf)
    if not math.isfinite(zipf) or zipf < 0.0:
        raise ValueError("zipf must be a finite non-negative exponent")
    hidden, inter = _model_shape(model)
    profiles = available_profiles()
    hw_id = profiles[arch]
    if ep is not None:
        if isinstance(ep, bool) or ep <= 0:
            raise ValueError("ep must be a positive integer")
        hw_id = f"{hw_id.rsplit('_ep', 1)[0]}_ep{ep}"
    profile = load_profile_by_hw(hw_id)
    workload = Workload(
        hidden, inter, _zipf_rows(S, experts, zipf), ep=profile.ep,
        mma_type="fp8xfp4" if arch == "sm103" else "fp8xfp8",
    )
    if arch == "gfx942":
        return AmdCostModel(profile).recommend(workload)
    plan, prediction = PhysicalCostModel(profile).recommend(workload)
    terms = prediction.as_dict()
    terms["predicted_us"] = prediction.total_us
    return plan, terms
