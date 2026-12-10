"""Console entry points for inspecting an installation and planning offline."""
from __future__ import annotations

import argparse
from pathlib import Path

from planner.plan import GEMM_PARAM_NAMES
from .api import PACKAGE_ROOT, __version__, available_profiles, select_plan

HEADER_SUFFIXES = {".cuh", ".hpp", ".h", ".hip"}
DYNAMIC_KNOBS = (
    "WEAVE_BM",
    "WEAVE_DISPATCH_ACTIVE_SMS",
    "WEAVE_DISPATCH_WARPS | WEAVE_CU_WAVE_SPLIT",
    "WEAVE_V_HEAD",
    "WEAVE_SCATTER_OWNER",
)


def cmd_info() -> int:
    """Print version, the four package directories, assets, and dynamic knobs."""
    print(f"version: {__version__}")
    print(f"package root (probe, planner, kernels, runtime): {PACKAGE_ROOT}")
    profiles = sorted((PACKAGE_ROOT / "probe" / "profiles").glob("*.json"))
    print(f"bundled profiles: {len(profiles)}")
    for arch, hw_id in available_profiles().items():
        print(f"profile[{arch}]: {hw_id}")
    for platform in ("sm103", "sm90", "gfx942"):
        include = PACKAGE_ROOT / "kernels" / platform / "include"
        count = sum(1 for path in include.rglob("*")
                    if path.is_file() and path.suffix in HEADER_SUFFIXES)
        print(f"kernel headers[{platform}]: {count}")
    print("dynamic knobs (5):")
    for knob in DYNAMIC_KNOBS:
        print(f"  {knob}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="weave-plan",
        description="Run the two-stage physical planner without a GPU or torch.",
    )
    parser.add_argument("--platform", default="B300", help="B300, H20, or MI308X")
    parser.add_argument("--model", default="default",
                        help="model geometry HIDDENxINTER (default: 6144x3072)")
    parser.add_argument("--S", "--tokens", dest="S", type=int, default=4096,
                        help="total expert-routed rows, including top-k and EP")
    parser.add_argument("--zipf", type=float, default=1.1,
                        help="Zipf routing exponent; 0 is uniform")
    parser.add_argument("--experts", type=int, default=64)
    parser.add_argument("--ep", type=int, help="EP profile rank (default: canonical profile)")
    return parser


def cmd_plan(argv: list[str] | None = None) -> int:
    """Print the selected five knobs, seven derived GEMM values, and prediction."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        plan, terms = select_plan(
            args.platform, args.model, args.S, args.zipf,
            experts=args.experts, ep=args.ep,
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(f"platform: {plan.platform}")
    print(f"model: {args.model}  S: {args.S}  zipf: {args.zipf}")
    print("knobs (5):")
    for name, value in plan.knobs().items():
        print(f"  {name}={value}")
    print("derived GEMM parameters (7):")
    gemm = plan.gemm.as_dict()
    for name in GEMM_PARAM_NAMES:
        print(f"  {name}={gemm[name]}")
    print(f"predicted_us={terms['predicted_us']:.3f}")
    return 0
