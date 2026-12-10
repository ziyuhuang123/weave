"""MI308X (gfx942) launcher: plan knobs become the EP8 kernel's compile-time defines.

The ported EP8 body is driven by ``WEAVE_DISPATCH_ACTIVE_SMS`` and ``WEAVE_CU_WAVE_SPLIT``
(and the tier BLOCK_M), exactly as the V0 provenance headers document.  ``compile`` builds a
translation unit that includes only this repository's ported headers, so a green object is
evidence the tree's device code still compiles for gfx942.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from planner.plan import WeavePlan

KERNELS = Path(__file__).resolve().parents[1] / "kernels"
DEFAULT_INCLUDE = KERNELS / "gfx942" / "include"
IMPL_INCLUDE = "<weave/gfx942/ported/ep8/megamoe_amd_ep8_kernel_body.cuh>"
WAVE_SPLIT_CODES = {"0-8": 1, "4-4": 2}
EXTRA_FLAGS = ("-O3", "-std=c++17", "--offload-arch=gfx942", "-Wno-unused-command-line-argument")


def knob_flags(plan: WeavePlan) -> List[str]:
    """The compile-time defines the ported EP8 body consumes."""
    if plan.platform != "gfx942":
        raise ValueError("Gfx942Launcher needs a gfx942 plan")
    if int(plan.v_head):
        raise ValueError("WEAVE_V_HEAD has no gear in the ported gfx942 EP8 body")
    flags = [f"-DWEAVE_DISPATCH_ACTIVE_SMS={int(plan.dispatch_active_sms)}"]
    if plan.comm_ratio in WAVE_SPLIT_CODES:
        flags.append(f"-DWEAVE_CU_WAVE_SPLIT={WAVE_SPLIT_CODES[plan.comm_ratio]}")
    return flags


@dataclass
class Gfx942Launcher:
    include_dir: Path = field(default_factory=lambda: DEFAULT_INCLUDE)
    cache_dir: Path = field(default_factory=lambda: Path.cwd() / ".weave_cache" / "gfx942")
    hipcc: str = "hipcc"

    def source_path(self, plan: WeavePlan) -> Path:
        source = Path(self.cache_dir) / f"ep8_bm{plan.bm}.hip"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("#include " + IMPL_INCLUDE + "\n", encoding="utf-8")
        return source

    def command(self, plan: WeavePlan) -> List[str]:
        return [self.hipcc, *EXTRA_FLAGS, *knob_flags(plan), "-I", str(self.include_dir),
                "-c", str(self.source_path(plan)), "-o",
                str(Path(self.cache_dir) / f"ep8_bm{plan.bm}.o")]

    def compile(self, plan: WeavePlan) -> Dict[str, Any]:
        proc = subprocess.run(self.command(plan), text=True, encoding="utf-8",
                              errors="replace", capture_output=True)
        if proc.returncode != 0:
            return {"status": "fail", "reason": (proc.stdout + proc.stderr)[-2000:],
                    "flags": knob_flags(plan)}
        return {"status": "pass", "flags": knob_flags(plan), "object": str(
            Path(self.cache_dir) / f"ep8_bm{plan.bm}.o")}

    def register_plugin(self, registry: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        out: Dict[str, Any] = {} if registry is None else registry
        out["gfx942"] = {"arch": "gfx942", "entry": IMPL_INCLUDE,
                         "include_dir": str(self.include_dir), "ported": True,
                         "manifest": ".ci/ported_manifest.json"}
        return out