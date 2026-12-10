"""SM103 launcher: the five-knob plan -> V0 template arguments -> a compiled V0 cubin.

The device code is the verbatim V0 kernel under ``kernels/sm103/include/weave/sm103/ported``
(pinned by ``.ci/ported_manifest.json``).  This module owns only the host half: it derives
the seven GEMM parameters from the plan, instantiates the same 30-argument template V0's
own host emits, compiles it with the V0 flag set, and refuses any knob whose gear the body
does not carry.  CUTLASS/CuTe stay external and are passed in explicitly -- no environment
variable is read here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from planner.plan import WeavePlan, derive_gemm_config

from .jit import JitCompiler, JitResult
from . import sm103_v0_plan as v0_plan

ARCH = "sm_103f"
ENTRY = "sm100_fp8_fp4_mega_moe_inference_impl"
IMPL_INCLUDE = "<weave/sm103/ported/impls/mega_moe_kernel_body.cuh>"
V0_EXTRA_FLAGS = (
    "-std=c++20",
    "--diag-suppress=39,161,174,177,186,940",
    "--ptxas-options=--register-usage-level=10",
    "--compiler-options=-fPIC,-O3,-fconcepts,-Wno-deprecated-declarations,-Wno-abi",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
)
KERNELS = Path(__file__).resolve().parents[1] / "kernels"
DEFAULT_INCLUDE = KERNELS / "sm103" / "include"
V0_TREE = Path("/root/wvrace/J0/J0_q4/weave")


def instance_source(shape: Dict[str, Any]) -> str:
    """The instantiation TU: V0's own JIT source shape, 30 explicit arguments."""
    args = list(shape["args"])
    if len(args) != len(v0_plan.TEMPLATE_ARG_NAMES):
        raise ValueError(f"expected {len(v0_plan.TEMPLATE_ARG_NAMES)} template arguments, "
                         f"got {len(args)}")
    groups = [(0, 1), (1, 2), (3, 2), (5, 1), (6, 3), (9, 1), (10, 2), (12, 1), (13, 1),
              (14, 1), (15, 2), (17, 3), (20, 2), (22, 1), (23, 2), (25, 2), (27, 3)]
    body = ["#include " + IMPL_INCLUDE, "", "using namespace deep_gemm;", "",
            "static void __instantiate_kernel() {",
            "    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_mega_moe_inference_impl<"]
    for index, (start, count) in enumerate(groups):
        line = "        " + ", ".join(args[start:start + count])
        body.append(line + ("" if index == len(groups) - 1 else ","))
    body += ["    >);", "};"]
    return "\n".join(body) + "\n"


def launch_shape(plan: WeavePlan, geometry: v0_plan.Geometry, *, num_tokens: int,
                 num_max_tokens_per_rank: Optional[int] = None,
                 activation_clamp: float = 10.0, fast_math: bool = True) -> Dict[str, Any]:
    """The full V0 launch descriptor for one call (no tensors, no pointer binding)."""
    if num_max_tokens_per_rank is None:
        num_max_tokens_per_rank = v0_plan.token_capacity(num_tokens, geometry.num_ranks)
    derived = derive_gemm_config("sm103", plan.bm)
    result = v0_plan.weave_plan_to_v0(
        plan, geometry, num_max_tokens_per_rank=num_max_tokens_per_rank,
        activation_clamp=activation_clamp, fast_math=fast_math, derived=derived)
    values = result["values"]
    result["num_threads"] = (values["num_dispatch_threads"] + values["num_non_epilogue_threads"]
                             + values["num_epilogue_threads"])
    result.update(num_max_tokens_per_rank=num_max_tokens_per_rank,
                  num_sms=geometry.num_sms, num_ranks=geometry.num_ranks,
                  entry=ENTRY, arch=ARCH)
    return result


@dataclass
class Sm103Launcher:
    include_dir: Path = field(default_factory=lambda: DEFAULT_INCLUDE)
    cache_dir: Path = field(
        default_factory=lambda: Path.cwd() / ".weave_cache" / "sm103")
    cutlass_include: Optional[Path] = None
    arch: str = ARCH

    def cutlass(self) -> Path:
        """CUTLASS/CuTe stay external: the port never copies them into the tree."""
        candidate = Path(self.cutlass_include or V0_TREE / "third-party" / "cutlass" / "include")
        if not (candidate / "cutlass" / "arch" / "barrier.h").is_file():
            raise RuntimeError(f"{candidate} is not a CUTLASS 4.x include root")
        return candidate

    def source_path(self, shape: Dict[str, Any]) -> Path:
        source = Path(self.cache_dir) / "instance.cu"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(instance_source(shape), encoding="utf-8")
        return source

    def compile(self, shape: Dict[str, Any]) -> JitResult:
        compiler = JitCompiler(cache_dir=self.cache_dir, arch=self.arch)
        result = compiler.compile_cubin(self.source_path(shape),
                                        [self.include_dir, self.cutlass()],
                                        extra_flags=V0_EXTRA_FLAGS)
        if result.spill_bytes != 0 or not compiler.verify(result):
            raise RuntimeError("sm103 V0 kernel failed the zero-spill/freshness gate")
        return result

    def launch(self, shape: Dict[str, Any], driver: Callable[..., Any], *args: Any,
               **kwargs: Any) -> Any:
        """Run the compiled instantiation through the caller's host driver.

        The host driver owns tensors, the symmetric buffer and the launch itself; this
        launcher owns the plan -> template contract.  Passing no driver is an error rather
        than a silent no-op, so a launcher can never pretend a kernel ran.
        """
        if not callable(driver):
            raise TypeError("launch needs a host driver callable")
        return driver(shape, *args, **kwargs)

    def register_plugin(self, registry: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        out: Dict[str, Any] = {} if registry is None else registry
        out["sm103"] = {"arch": self.arch, "entry": ENTRY,
                        "include_dir": str(self.include_dir),
                        "cache_dir": str(self.cache_dir), "ported": True,
                        "manifest": ".ci/ported_manifest.json"}
        return out