"""H20 (sm90) launcher: plan knobs become the ported WGMMA body's compile-time defines.

The sm90 port carries the V0 knobs as preprocessor state (``WEAVE_DISPATCH_WARPS``,
``WEAVE_DISPATCH_ACTIVE_SMS``, ``BLOCK_M_L1``...).  ``compile`` checks that this
repository's ported headers still build for ``sm_90a``; the launch itself belongs to the
host driver, exactly like the SM103 launcher.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from planner.plan import WeavePlan

KERNELS = Path(__file__).resolve().parents[1] / "kernels"
DEFAULT_INCLUDE = KERNELS / "sm90" / "include"
IMPL_INCLUDE = "<weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe_kernel_body.cuh>"
ARCH = "sm_90a"
EXTRA_FLAGS = ("-O3", "-std=c++20", "-Wno-deprecated-declarations",
               "--expt-relaxed-constexpr", "--expt-extended-lambda")


def knob_flags(plan: WeavePlan) -> List[str]:
    if plan.platform != "sm90":
        raise ValueError("Sm90Launcher needs an sm90 plan")
    if int(plan.v_head):
        raise ValueError("WEAVE_V_HEAD has no gear in the ported sm90 body")
    flags = [f"-DWEAVE_DISPATCH_WARPS={int(plan.comm_ratio)}",
             f"-DWEAVE_DISPATCH_ACTIVE_SMS={int(plan.dispatch_active_sms)}"]
    return flags


@dataclass
class Sm90Launcher:
    include_dir: Path = field(default_factory=lambda: DEFAULT_INCLUDE)
    cache_dir: Path = field(default_factory=lambda: Path.cwd() / ".weave_cache" / "sm90")
    nvcc: str = "nvcc"
    arch: str = ARCH

    def source_path(self, plan: WeavePlan) -> Path:
        source = Path(self.cache_dir) / f"sm90_bm{plan.bm}.cu"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("#include " + IMPL_INCLUDE + "\n", encoding="utf-8")
        return source

    def command(self, plan: WeavePlan) -> List[str]:
        return [self.nvcc, f"-arch={self.arch}", *EXTRA_FLAGS, *knob_flags(plan),
                "-I", str(self.include_dir), "-c", str(self.source_path(plan)), "-o",
                str(Path(self.cache_dir) / f"sm90_bm{plan.bm}.o")]

    def compile(self, plan: WeavePlan) -> Dict[str, Any]:
        proc = subprocess.run(self.command(plan), text=True, encoding="utf-8",
                              errors="replace", capture_output=True)
        if proc.returncode != 0:
            return {"status": "fail", "reason": (proc.stdout + proc.stderr)[-2000:],
                    "flags": knob_flags(plan)}
        return {"status": "pass", "flags": knob_flags(plan), "object": str(
            Path(self.cache_dir) / f"sm90_bm{plan.bm}.o")}

    def launch(self, shape: Dict[str, Any], driver: Callable[..., Any], *args: Any,
               **kwargs: Any) -> Any:
        if not callable(driver):
            raise TypeError("launch needs a host driver callable")
        return driver(shape, *args, **kwargs)

    def register_plugin(self, registry: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        out: Dict[str, Any] = {} if registry is None else registry
        out["sm90"] = {"arch": self.arch, "entry": IMPL_INCLUDE,
                       "include_dir": str(self.include_dir), "ported": True,
                       "manifest": ".ci/ported_manifest.json"}
        return out