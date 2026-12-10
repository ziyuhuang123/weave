"""Host-side WeavePlan -> DeviceWeaveArgs packing and SM103 JIT entry."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from weave.jit.compiler import JitCompiler, JitResult
from weave.plan import SCATTER_OWNER_CODES, WARP_SPLIT_CODES, WeavePlan

ARCH = "sm_103a"
ENTRY = "weave_sm103_megakernel"
HEADER = "#include <weave/sm103/megakernel_entry.cuh>\n"
RECIPES = {"4d4n8e": (4, 4, 8, 96, 72, 168), "8d4n8e": (8, 4, 8, 64, 56, 192)}
REGS_PER_SM = 65536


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


def warp_recipe(warp_split: str, max_regs: int = REGS_PER_SM) -> dict[str, int]:
    """Resolve a warp recipe and clamp the epilogue cap into the SM budget."""
    if warp_split == "auto":
        warp_split = "4d4n8e"
    if warp_split not in RECIPES:
        raise ValueError(f"unsupported warp split {warp_split!r}")
    dw, nw, ew, dr, nr, er = RECIPES[warp_split]
    total = (dw * dr + nw * nr + ew * er) * 32
    tuned = False
    if total > max_regs:
        er = (max_regs // 32 - dw * dr - nw * nr) // ew
        total = (dw * dr + nw * nr + ew * er) * 32
        tuned = True
    if er <= 0 or total > max_regs:
        raise ValueError("warp recipe cannot fit the register budget")
    return {"dispatch_warps": dw, "norm_warps": nw, "epilogue_warps": ew,
            "dispatch_regs": dr, "norm_regs": nr, "epilogue_regs": er,
            "register_total": total, "tuned": tuned}


def spatial_plan(plan: WeavePlan, total_sms: int = 148, dispatch_sms: int | None = None,
                 scatter_sms: int | None = None) -> dict[str, object]:
    """Split SMs between Dispatch (D) and async Scatter (K); D != K is legal."""
    owner = plan.scatter_owner
    if owner == "auto":
        owner = "comm_only" if plan.comm_sms > 0 else "epilogue_only"
    if owner not in ("epilogue_only", "comm_only"):
        raise ValueError(f"invalid scatter owner {owner!r}")
    if scatter_sms is None:
        scatter_sms = plan.comm_sms if owner == "comm_only" else 0
    if owner == "comm_only" and scatter_sms <= 0:
        scatter_sms = 4
    if dispatch_sms is None:
        dispatch_sms = total_sms - scatter_sms
    if dispatch_sms < 0 or scatter_sms < 0 or dispatch_sms + scatter_sms <= 0:
        raise ValueError("spatial split must allocate at least one SM")
    if dispatch_sms + scatter_sms > total_sms:
        raise ValueError("spatial split exceeds the SM budget")
    return {"dispatch_sms": dispatch_sms, "scatter_sms": scatter_sms, "owner": owner,
            "total_sms": total_sms, "asymmetric": dispatch_sms != scatter_sms,
            "recipe": warp_recipe(plan.warp_split)}


def block_m_for(m: int) -> int:
    """Mirror of gemm1_profile_for_m's block_m table for host-side planning."""
    if m <= 16:
        return 16
    if m <= 32:
        return 32
    if m <= 64:
        return 64
    if m <= 80:
        return 80
    if m <= 128:
        return 128
    if m <= 192:
        return 192
    return 256


def formula_task_count(m_e: list[int]) -> int:
    if any(m < 0 for m in m_e):
        raise ValueError("expert row counts must be non-negative")
    return sum(0 if m == 0 else (m + block_m_for(m) - 1) // block_m_for(m) for m in m_e)


def temporal_plan(plan: WeavePlan, m_e: list[int], ready_group: int = 4) -> dict[str, object]:
    """V_head prefix plus the SM0 FIFO payload (exactly the post-head tasks)."""
    if ready_group <= 0:
        raise ValueError("ready_group must be positive")
    total = formula_task_count(m_e)
    head = min(max(plan.v_head, 0), total)
    return {"total_tasks": total, "head_tasks": head, "head_exit": head,
            "queue": list(range(head, total)), "ready_group": ready_group,
            "scheduler_mode": 1}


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