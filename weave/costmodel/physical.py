"""Two-level physical MoE cost model: exact per-expert GEMM + explicit memory stages."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from ..plan import WeavePlan
from ..profiles.schema import HardwareProfile
from .cpp_bridge import python_reference

CLUSTER_N = 256


@dataclass(frozen=True)
class Workload:
    hidden: int
    inter: int
    num_experts: int
    rows_per_expert: tuple[int, ...]
    unique_rows: int
    token_bytes_in: float = 1.0
    token_bytes_out: float = 1.0

    def __post_init__(self) -> None:
        if self.hidden <= 0 or self.inter <= 0:
            raise ValueError("hidden and inter must be positive")
        if self.num_experts <= 0:
            raise ValueError("num_experts must be positive")
        if len(self.rows_per_expert) != self.num_experts:
            raise ValueError("rows_per_expert length must equal num_experts")
        if any(isinstance(m, bool) or not isinstance(m, int) or m < 0
               for m in self.rows_per_expert):
            raise ValueError("rows_per_expert entries must be non-negative integers")
        if not 0 <= self.unique_rows <= sum(self.rows_per_expert):
            raise ValueError("unique_rows must be within [0, sum(rows_per_expert)]")
        if self.token_bytes_in <= 0 or self.token_bytes_out <= 0:
            raise ValueError("token byte widths must be positive")

    @property
    def rows_total(self) -> int:
        return sum(self.rows_per_expert)


@dataclass(frozen=True)
class CostBreakdown:
    total_us: float
    dispatch_us: float
    gemm_us: float
    scatter_us: float
    combine_us: float
    t0_us: float = 0.0
    comp_eff: float = 1.0
    wave_factor: float = 1.0
    total_tiles: int = 0


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def task_geometry(hidden: int, inter: int) -> tuple[int, int]:
    return _ceil_div(2 * inter, CLUSTER_N), _ceil_div(hidden, CLUSTER_N)


def amd_wave_efficiency(profile: HardwareProfile, waves: int) -> float:
    if profile.arch != "gfx942":
        return 1.0
    keys = sorted(profile.amd_wave_buckets)
    chosen = keys[-1]
    for key in keys:
        if waves <= key:
            chosen = key
            break
    return profile.amd_wave_buckets[chosen]


class PhysicalCostModel:
    """Exact sum_e ceil(m_e/BM) * tau_BM(m_e); no bar-m mean-field shortcut anywhere."""

    def __init__(self, profile: HardwareProfile):
        self.profile = profile

    @property
    def parallel_units(self) -> int:
        cluster = 2 if self.profile.arch.startswith("sm") else 1
        return max(1, self.profile.num_sms_or_cus // cluster)

    def wave_factor(self, total_tiles: int) -> float:
        if total_tiles <= 0:
            return 1.0
        parallel = self.parallel_units
        waves = _ceil_div(total_tiles, parallel)
        quant = parallel * waves / total_tiles
        return 1.0 + self.profile.alpha_wave * (quant - 1.0)

    def gemm_exact_us(self, workload: Workload, block_m: int) -> tuple[float, int]:
        if block_m not in self.profile.tau_lut_by_bm:
            raise KeyError(f"{self.profile.hw_id} has no block_m={block_m} curve")
        total = 0.0
        tiles = 0
        for rows in workload.rows_per_expert:
            if rows <= 0:
                continue
            k = _ceil_div(rows, block_m)
            tiles += k
            total += k * self.profile.tau(block_m, rows)
        return total, tiles

    def predict(self, workload: Workload, plan: WeavePlan,
                block_m: int | None = None) -> CostBreakdown:
        profile = self.profile
        block_m = self._block_m_for(plan) if block_m is None else int(block_m)
        _, tiles = self.gemm_exact_us(workload, block_m)
        n1, n2 = task_geometry(workload.hidden, workload.inter)
        shape_scale = (n1 + n2) / self.parallel_units
        wave = self.wave_factor(tiles)
        waves = _ceil_div(tiles, self.parallel_units) if tiles else 0
        comp_eff = amd_wave_efficiency(profile, waves)
        in_rows = workload.unique_rows if plan.dedup_mode == 1 else workload.rows_total
        values = python_reference(
            hist=list(workload.rows_per_expert), block_m=block_m,
            tau_lut=list(profile.tau_lut(block_m)), shape_scale=shape_scale,
            alpha_wave=profile.alpha_wave, parallel_units=self.parallel_units,
            b_mem_gbps=profile.b_mem_gbps, b_combine_gbps=profile.b_combine_gbps,
            t0_us=profile.t0_us, dispatch_rows=in_rows, hidden=float(workload.hidden),
            token_bytes_in=workload.token_bytes_in, token_bytes_out=workload.token_bytes_out,
            comp_eff=comp_eff, ep=profile.ep, inter=float(workload.inter),
            l2_bytes=float(profile.l2_bytes), rho0=profile.rho0, kappa_l2=profile.kappa_l2)
        return CostBreakdown(total_us=values["total_us"], dispatch_us=values["dispatch_us"],
                             gemm_us=values["gemm_us"], scatter_us=values["scatter_us"],
                             combine_us=values["combine_us"], t0_us=profile.t0_us,
                             comp_eff=comp_eff, wave_factor=wave, total_tiles=tiles)

    def _block_m_for(self, plan: WeavePlan) -> int:
        if plan.debug_override:
            try:
                override = json.loads(plan.debug_override).get("block_m")
            except json.JSONDecodeError:
                override = None
            if override in self.profile.tau_lut_by_bm:
                return int(override)
        return self.profile.block_ms[0]

    def recommend(self, workload: Workload,
                  block_ms: Iterable[int] | None = None) -> tuple[WeavePlan, CostBreakdown]:
        candidates = tuple(block_ms) if block_ms is not None else self.profile.block_ms
        best: tuple[float, int, int, WeavePlan, CostBreakdown] | None = None
        for block_m in candidates:
            for dedup in (0, 1):
                plan = WeavePlan(dedup_mode=dedup, debug_override=f'{{"block_m":{block_m}}}',
                                 source="costmodel")
                breakdown = self.predict(workload, plan, block_m)
                if best is None or (breakdown.total_us, block_m, dedup) < best[:3]:
                    best = (breakdown.total_us, block_m, dedup, plan, breakdown)
        assert best is not None
        return best[3], best[4]