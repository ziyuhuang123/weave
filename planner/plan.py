"""The one WeavePlan contract: five dynamic knobs and seven closed-form GEMM parameters.

Five dynamic knobs (the only runtime choices a user may make)::

    WEAVE_BM                     Stage 1 implementation: tile height BM
    WEAVE_DISPATCH_ACTIVE_SMS    Stage 2 spatial N_c: SMs that take part in dispatch
    WEAVE_DISPATCH_WARPS         NVIDIA comm ratio: 4 or 8 dispatch warps
    WEAVE_CU_WAVE_SPLIT          AMD comm ratio: "0-8" or "4-4" CU wave split
    WEAVE_V_HEAD                 Stage 2 temporal: V-head pull rounds (0 disables)
    WEAVE_SCATTER_OWNER          Stage 2 temporal: epilogue_only | comm_only

``WEAVE_DEBUG_OVERRIDE`` is the optional ablation escape hatch.  ``WEAVE_DEDUP_MODE`` is
accepted for cost-model provenance only (``m_out = r_in``); it never reaches the kernel.

Everything else about a GEMM tile is *derived*, never searched:

    derive_gemm_config(platform, bm) -> (bn, bk, main_stages, epi_stages, epi_m, epi_n, epi_k)

The derivation follows the hardware MMA atom (``bn``/``epi_n``/``epi_k``), the Blackwell
TMEM 512-column budget (two 240-column accumulator stages fit; two 256-column stages would
leave no room for the MMA operand staging, hence ``epi_stages=1`` at ``bm=256``), the
``bk=256`` small-tile rule on B300, and the SMEM that remains after dispatch/epilogue
buffers, which funds the mainloop stage ring.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from typing import Any, Dict, Mapping

NVIDIA_COMM_KNOB = "WEAVE_DISPATCH_WARPS"
AMD_COMM_KNOB = "WEAVE_CU_WAVE_SPLIT"
PUBLIC_KNOBS = (
    "WEAVE_BM",
    "WEAVE_DISPATCH_ACTIVE_SMS",
    NVIDIA_COMM_KNOB,
    AMD_COMM_KNOB,
    "WEAVE_V_HEAD",
    "WEAVE_SCATTER_OWNER",
    "WEAVE_DEBUG_OVERRIDE",
)
COSTMODEL_KNOBS = ("WEAVE_DEDUP_MODE",)
COMM_RATIOS = {"sm103": ("4", "8"), "sm90": ("4", "8"), "gfx942": ("0-8", "4-4")}
SCATTER_OWNERS = ("epilogue_only", "comm_only")
GEMM_PARAM_NAMES = ("bn", "bk", "main_stages", "epi_stages", "epi_m", "epi_n", "epi_k")
BM_CHOICES = {
    "sm103": (16, 32, 64, 80, 96, 128, 160, 192, 240, 256),
    "sm90": (16, 32, 64, 80, 96, 128, 160, 192, 240, 256),
    "gfx942": (16, 32, 64, 128, 192, 256),
}
#: SMEM capacity of one CTA, bytes (B300/SM103 and H100/SM90 both expose 227 KiB usable).
SMEM_CAPACITY = {"sm103": 232448, "sm90": 232448, "gfx942": 65536}
TMEM_COLUMNS = 512
DEFAULT_BM = 128
DEFAULT_V_HEAD = 0


def _bad(name: str, raw: Any, expected: str) -> ValueError:
    return ValueError(f"invalid {name}={raw!r}: expected {expected}")


@dataclass(frozen=True)
class GemmConfig:
    """The seven derived micro-architecture parameters of one Stage-1 tile."""
    bn: int
    bk: int
    main_stages: int
    epi_stages: int
    epi_m: int
    epi_n: int
    epi_k: int

    def as_dict(self) -> Dict[str, int]:
        return {name: int(getattr(self, name)) for name in GEMM_PARAM_NAMES}


def store_block_m(bm: int, is_l2: bool = False) -> int:
    """V0 ``default_store_block_m_v2``: the epilogue store height is a pure function of BM."""
    if bm <= 16:
        return 8
    if bm <= 64:
        return 16
    if bm == 80:
        return 8
    if bm in (96, 160):
        return 16
    if bm <= 128:
        return 32
    if bm <= 192:
        return 48
    if bm == 256:
        return 8 if is_l2 else 32
    return 8 if is_l2 else 24


def _align(value: int, unit: int = 1024) -> int:
    return (value + unit - 1) // unit * unit


def _main_stages(platform: str, bm: int, bn: int, bk: int, epi_stages: int,
                 experts: int = 64, dispatch_warps: int = 4, reg_pull_bytes: int = 2048) -> int:
    """V0 ``get_pipeline_config_v2``: what remains after the fixed buffers funds stages.

    The fixed part is dispatch counters plus the epilogue accumulation buffers, amax,
    barriers and the scheduler task info; each mainloop stage is one activation tile and
    one weight tile plus their scale factors and two barriers.
    """
    elem = 1
    load_block_m = max(1, bm // 2)
    store_l1 = store_block_m(bm)
    store_l2 = store_block_m(bm, is_l2=True)
    expert_count = _align(experts * 4)
    send_buffers = 0 if reg_pull_bytes > 0 else _align(dispatch_warps * 2048)
    dispatch_smem = max(expert_count, send_buffers)
    groups = 2
    cd_l1 = groups * store_l1 * (bn // 2) * 2 * elem + groups * store_l1 * 2
    cd_l2 = groups * store_l2 * bn * 2
    cd_smem = _align(max(cd_l1, cd_l2))
    task_info = 2 * 32
    barriers = (dispatch_warps + epi_stages * 2 + 8 * 2 + 2 * 2) * 8
    amax = store_l1 * 8 * 4
    sf = _align(bm, 128) * (bk // 32) + bn * (bk // 32)
    per_stage = load_block_m * bk * elem + bn * bk * elem + sf + 2 * 8
    fixed = dispatch_smem + cd_smem + amax + barriers + task_info + 4
    stages = (SMEM_CAPACITY[platform] - fixed) // per_stage
    cap = 4 if platform == "gfx942" else 12
    return max(2, min(cap, int(stages)))


def derive_gemm_config(platform: str, bm: int) -> GemmConfig:
    """The seven closed-form GEMM parameters of ``(platform, bm)``; no search anywhere."""
    if platform not in BM_CHOICES:
        raise _bad("platform", platform, "|".join(BM_CHOICES))
    if bm not in BM_CHOICES[platform]:
        raise _bad("WEAVE_BM", bm, "|".join(str(x) for x in BM_CHOICES[platform]))
    bn = 128                                   # one 2-SM cluster covers 2 x 128 columns
    epi_n = bn
    epi_k = 32 if platform in ("sm103", "gfx942") else 16   # fp8 K atom / WGMMA K atom
    if platform == "sm103":
        bk = 256 if bm <= 32 else 128          # B300 small-tile rule
        epi_stages = 2 if bm <= 240 else 1     # TMEM 512-column budget
    elif platform == "sm90":
        bk = 128
        epi_stages = 2
    else:
        bk = 128
        epi_stages = 2
    epi_m = store_block_m(bm)
    main_stages = _main_stages(platform, bm, bn, bk, epi_stages)
    return GemmConfig(bn=bn, bk=bk, main_stages=main_stages, epi_stages=epi_stages,
                      epi_m=epi_m, epi_n=epi_n, epi_k=epi_k)


@dataclass(frozen=True)
class WeavePlan:
    """The resolved plan: five knobs, the debug hatch and cost-model provenance."""
    platform: str = "sm103"
    bm: int = DEFAULT_BM
    dispatch_active_sms: int = 0
    comm_ratio: str = ""            # "" -> the platform default (4 on NVIDIA, 4-4 on AMD)
    v_head: int = DEFAULT_V_HEAD
    scatter_owner: str = ""         # "" -> epilogue_only on NVIDIA, comm_only on AMD
    debug_override: str = ""
    dedup_mode: int = 0
    source: str = "hwmodel"

    def __post_init__(self) -> None:
        if self.platform not in BM_CHOICES:
            raise _bad("platform", self.platform, "|".join(BM_CHOICES))
        if self.bm not in BM_CHOICES[self.platform]:
            raise _bad("WEAVE_BM", self.bm, "|".join(str(x) for x in BM_CHOICES[self.platform]))
        ratio = self.comm_ratio or default_comm_ratio(self.platform)
        owner = self.scatter_owner or default_scatter_owner(self.platform)
        if ratio not in COMM_RATIOS[self.platform]:
            raise _bad("comm ratio", ratio, "|".join(COMM_RATIOS[self.platform]))
        if owner not in SCATTER_OWNERS:
            raise _bad("WEAVE_SCATTER_OWNER", owner, "|".join(SCATTER_OWNERS))
        object.__setattr__(self, "comm_ratio", ratio)
        object.__setattr__(self, "scatter_owner", owner)
        if not 0 <= int(self.dispatch_active_sms) <= 1024:
            raise _bad("WEAVE_DISPATCH_ACTIVE_SMS", self.dispatch_active_sms, "an SM count")
        if not 0 <= int(self.v_head) <= 64:
            raise _bad("WEAVE_V_HEAD", self.v_head, "an integer in [0, 64]")
        if int(self.dedup_mode) not in (0, 1):
            raise _bad("WEAVE_DEDUP_MODE", self.dedup_mode, "0|1")

    def evolve(self, **changes: Any) -> "WeavePlan":
        return replace(self, **changes)

    @property
    def gemm(self) -> GemmConfig:
        return derive_gemm_config(self.platform, self.bm)

    def knobs(self) -> Dict[str, Any]:
        """The five dynamic knob values, named by their environment keys."""
        return {
            "WEAVE_BM": self.bm,
            "WEAVE_DISPATCH_ACTIVE_SMS": self.dispatch_active_sms,
            (AMD_COMM_KNOB if self.platform == "gfx942" else NVIDIA_COMM_KNOB): self.comm_ratio,
            "WEAVE_V_HEAD": self.v_head,
            "WEAVE_SCATTER_OWNER": self.scatter_owner,
        }

    def env(self) -> Dict[str, str]:
        """Exactly the WEAVE_* variables this plan resolves to (for launch and tests)."""
        out = {key: str(value) for key, value in self.knobs().items() if value != 0}
        if self.debug_override:
            out["WEAVE_DEBUG_OVERRIDE"] = self.debug_override
        return out


def default_comm_ratio(platform: str) -> str:
    return "4" if platform in ("sm103", "sm90") else "4-4"


def default_scatter_owner(platform: str) -> str:
    """V0 provenance: Blackwell's epilogue owns the NVLink stores; Hopper/CDNA3 use comm."""
    return "epilogue_only" if platform == "sm103" else "comm_only"


def _parse_int(name: str, raw: str, lo: int, hi: int,
               allowed: tuple[int, ...] | None = None) -> int:
    try:
        value = int(raw, 10)
    except ValueError:
        raise _bad(name, raw, f"an integer in [{lo}, {hi}]") from None
    if not lo <= value <= hi or (allowed is not None and value not in allowed):
        expect = "|".join(str(x) for x in allowed) if allowed else f"an integer in [{lo}, {hi}]"
        raise _bad(name, raw, expect)
    return value


def _parse_debug(raw: str) -> str:
    if not raw.strip():
        return ""
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise _bad("WEAVE_DEBUG_OVERRIDE", raw, f"a JSON object ({exc.msg})") from None
    if not isinstance(value, dict):
        raise _bad("WEAVE_DEBUG_OVERRIDE", raw, "a JSON object")
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def parse_plan_from_env(platform: str = "sm103",
                        environ: Mapping[str, str] | None = None) -> WeavePlan:
    """Parse the five knobs for ``platform``; any other WEAVE_* variable is refused."""
    if platform not in BM_CHOICES:
        raise _bad("platform", platform, "|".join(BM_CHOICES))
    env = os.environ if environ is None else environ
    allowed = set(PUBLIC_KNOBS) | set(COSTMODEL_KNOBS)
    unknown = sorted(k for k in env if k.startswith("WEAVE_") and k not in allowed)
    if unknown:
        raise ValueError(f"unregistered WEAVE_* environment variable(s): {', '.join(unknown)}")
    own_knob = AMD_COMM_KNOB if platform == "gfx942" else NVIDIA_COMM_KNOB
    other_knob = NVIDIA_COMM_KNOB if platform == "gfx942" else AMD_COMM_KNOB
    if other_knob in env:
        raise ValueError(f"{other_knob} does not apply to platform {platform}")
    bm = _parse_int("WEAVE_BM", env.get("WEAVE_BM", str(DEFAULT_BM)), 16, 1024,
                    BM_CHOICES[platform])
    active = _parse_int("WEAVE_DISPATCH_ACTIVE_SMS",
                        env.get("WEAVE_DISPATCH_ACTIVE_SMS", "0"), 0, 1024)
    ratio = env.get(own_knob, default_comm_ratio(platform))
    if ratio not in COMM_RATIOS[platform]:
        raise _bad(own_knob, ratio, "|".join(COMM_RATIOS[platform]))
    v_head = _parse_int("WEAVE_V_HEAD", env.get("WEAVE_V_HEAD", "0"), 0, 64)
    owner = env.get("WEAVE_SCATTER_OWNER", default_scatter_owner(platform))
    if owner not in SCATTER_OWNERS:
        raise _bad("WEAVE_SCATTER_OWNER", owner, "|".join(SCATTER_OWNERS))
    dedup = _parse_int("WEAVE_DEDUP_MODE", env.get("WEAVE_DEDUP_MODE", "0"), 0, 1)
    used = [k for k in env if k in allowed]
    return WeavePlan(platform=platform, bm=bm, dispatch_active_sms=active,
                     comm_ratio=ratio, v_head=v_head, scatter_owner=owner,
                     debug_override=_parse_debug(env.get("WEAVE_DEBUG_OVERRIDE", "")),
                     dedup_mode=dedup, source="env" if used else "hwmodel")


def comm_warps(plan: WeavePlan) -> int:
    """Dispatch warps implied by the comm ratio (AMD wave splits fold to 4 or 8)."""
    if plan.platform == "gfx942":
        return 8 if plan.comm_ratio == "0-8" else 4
    return int(plan.comm_ratio)


def resolved_active_sms(plan: WeavePlan, num_sms: int) -> int:
    """N_c as the kernel sees it: 0 means "all SMs", and the value is capped physically."""
    if plan.dispatch_active_sms <= 0:
        return int(num_sms)
    return min(int(plan.dispatch_active_sms), int(num_sms))