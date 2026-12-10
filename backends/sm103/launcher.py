"""Host-side WeavePlan -> DeviceWeaveArgs packing and SM103 JIT entry."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from weave.jit.compiler import JitCompiler, JitResult
from weave.plan import SCATTER_OWNER_CODES, WARP_SPLIT_CODES, WeavePlan

ARCH = "sm_103a"
ENTRY = "weave_sm103_megakernel"
HEADER = "#include <weave/sm103/megakernel_entry.cuh>\n"


def plan_header(plan: WeavePlan, *, n_experts: int, n_tokens: int, hidden: int,
                inter: int, ring_slots: int, ready_group: int = 4,
                scheduler_mode: int = 0, cost_model: object | None = None) -> dict[str, int]:
    """Pack the integer prefix of HostWeavePlan. Pointers are bound later."""
    if n_experts <= 0 or n_tokens < 0 or hidden <= 0 or inter <= 0:
        raise ValueError("invalid layer geometry")
    if not 1 <= ring_slots <= 64:
        raise ValueError("ring_slots must be in [1, 64]")
    if ready_group <= 0:
        raise ValueError("ready_group must be positive")
    if scheduler_mode not in (0, 1):
        raise ValueError("scheduler_mode must be 0 (formula) or 1 (sm0_fifo)")
    units = getattr(cost_model, "parallel_units", None)
    if units is not None and ring_slots > int(units):
        raise ValueError("ring_slots exceeds the physical unit count")
    return {
        "n_experts": n_experts,
        "n_tokens": n_tokens,
        "hidden": hidden,
        "inter": inter,
        "ring_slots": ring_slots,
        "dedup_mode": plan.dedup_mode,
        "reg_pull_bytes": plan.reg_pull_bytes,
        "warp_split_code": WARP_SPLIT_CODES[plan.warp_split],
        "comm_sms": plan.comm_sms,
        "v_head": plan.v_head,
        "scatter_owner_code": SCATTER_OWNER_CODES[plan.scatter_owner],
        "scheduler_mode": scheduler_mode,
        "ready_group": ready_group,
    }


@dataclass
class Sm103Launcher:
    include_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent / "include")
    cache_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[2] / ".weave_cache" / "sm103")
    arch: str = ARCH

    def source_path(self) -> Path:
        source = Path(self.cache_dir) / "megakernel_entry.cu"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(HEADER, encoding="utf-8")
        return source

    def compile(self) -> JitResult:
        compiler = JitCompiler(cache_dir=self.cache_dir, arch=self.arch)
        result = compiler.compile_cubin(self.source_path(), [self.include_dir])
        if result.spill_bytes != 0 or not compiler.verify(result):
            raise RuntimeError("sm103 megakernel failed the zero-spill/freshness gate")
        return result

    def register_plugin(self, registry: dict[str, object] | None = None) -> dict[str, object]:
        out = {} if registry is None else registry
        out["sm103"] = {
            "arch": self.arch,
            "entry": ENTRY,
            "include_dir": str(self.include_dir),
            "cache_dir": str(self.cache_dir),
        }
        return out