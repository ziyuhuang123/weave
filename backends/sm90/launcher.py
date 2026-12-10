"""Host-side WeavePlan packing for the SM90 FP8 plugin and its nvcc 13.2 entry."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from weave.costmodel.physical import CostBreakdown, PhysicalCostModel, Workload
from weave.jit.compiler import JitCompiler, JitResult
from weave.plan import SCATTER_OWNER_CODES, WARP_SPLIT_CODES, WeavePlan
from weave.profiles.loader import load_profiles
from weave.profiles.schema import HardwareProfile

ARCH = "sm_90"
ENTRY = "weave_sm90_megakernel"
HEADER = "#include <weave/sm90/megakernel_sm90.cuh>\n"
MMA_CODES = {"fp8xfp8": 0, "fp8xfp4": 1}


def load_profile(arch: str = "sm90") -> HardwareProfile:
    """The one mainline profile whose arch is `arch` (h20_sm90.json, 78 SM EP8)."""
    hits = [p for p in load_profiles().values() if p.arch == arch]
    if len(hits) != 1:
        raise ValueError(f"expected exactly one {arch} profile, found {len(hits)}")
    return hits[0]


def cost_model(arch: str = "sm90") -> PhysicalCostModel:
    return PhysicalCostModel(load_profile(arch))


def predict(workload: Workload, plan: WeavePlan, block_m: int | None = None) -> CostBreakdown:
    """H20 prediction; only block_m buckets with a fitted curve are legal."""
    model = cost_model()
    fitted = sorted(model.profile.tau_lut_by_bm)
    block_m = fitted[-1] if block_m is None else int(block_m)
    if block_m not in fitted:
        raise ValueError(f"sm90 has no block_m={block_m} curve; fitted {fitted}")
    return model.predict(workload, plan, block_m=block_m)


def plan_header(plan: WeavePlan, *, n_experts: int, n_tokens: int, hidden: int,
                inter: int, ring_slots: int, ready_group: int = 32,
                scheduler_mode: int = 0, mma: str = "fp8xfp8") -> dict[str, int]:
    """Pack the integer prefix of HostWeavePlan; pointers are bound at launch."""
    if n_experts <= 0 or n_tokens < 0 or hidden <= 0 or inter <= 0:
        raise ValueError("invalid layer geometry")
    if not 1 <= ring_slots <= 64:
        raise ValueError("ring_slots must be in [1, 64]")
    if ready_group <= 0:
        raise ValueError("ready_group (the G-token block) must be positive")
    if scheduler_mode not in (0, 1):
        raise ValueError("scheduler_mode must be 0 (formula) or 1 (sm0_fifo)")
    if MMA_CODES.get(mma) != 0:
        raise ValueError(f"sm90 rejects mma={mma!r}; fp8xfp8 is the only accepted pairing")
    if ring_slots > cost_model().parallel_units:
        raise ValueError("ring_slots exceeds the physical unit count")
    return {
        "n_experts": n_experts, "n_tokens": n_tokens, "hidden": hidden, "inter": inter,
        "ring_slots": ring_slots, "dedup_mode": plan.dedup_mode,
        "reg_pull_bytes": plan.reg_pull_bytes,
        "warp_split_code": WARP_SPLIT_CODES[plan.warp_split], "comm_sms": plan.comm_sms,
        "v_head": plan.v_head, "scatter_owner_code": SCATTER_OWNER_CODES[plan.scatter_owner],
        "scheduler_mode": scheduler_mode, "ready_group": ready_group,
        "mma_code": MMA_CODES[mma],
    }


@dataclass
class Sm90Launcher:
    include_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent / "include")
    trunk_include_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[1] / "sm103" / "include")
    cache_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[2] / ".weave_cache" / "sm90")
    arch: str = ARCH

    @property
    def include_dirs(self) -> list[Path]:
        return [Path(self.include_dir), Path(self.trunk_include_dir)]

    def source_path(self) -> Path:
        source = Path(self.cache_dir) / "megakernel_sm90.cu"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(HEADER, encoding="utf-8")
        return source

    def compile(self) -> JitResult:
        compiler = JitCompiler(cache_dir=self.cache_dir, arch=self.arch)
        result = compiler.compile_cubin(self.source_path(), self.include_dirs)
        if result.spill_bytes != 0 or not compiler.verify(result):
            raise RuntimeError("sm90 megakernel failed the zero-spill/freshness gate")
        return result

    def register_plugin(self, registry: dict[str, object] | None = None) -> dict[str, object]:
        out = {} if registry is None else registry
        out["sm90"] = {"arch": self.arch, "entry": ENTRY,
                       "include_dirs": [str(p) for p in self.include_dirs],
                       "cache_dir": str(self.cache_dir)}
        return out
