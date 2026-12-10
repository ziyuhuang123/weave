"""Two-stage physical MoE cost model, ported from the V0 ``fc06e8fc`` Scheme-B timeline.

Stage 1 -- GEMM (depends on ``WEAVE_BM`` only)
    ``K = sum_e ceil(m_e / BM)``                       exact per-expert tile count
    ``J = K * (N1 + N2)``, ``f_wave = 1 + alpha*(C*ceil(J/C)/J - 1)``
    ``T_wave = sum_e ceil(m_e/BM)*tau(min(m_e,512)) * (N1+N2)/C * f_wave``
    ``rho_L2 = rho0 * W_act / (W_act + kappa_L2 * C_L2)``
    ``T_GEMM = max(T_wave + (K-N_act)*rho*wpass, N_act*wpass + rows*act_row)``
    The additive reload is the V0 ``HW_FLAG_ADDITIVE_RELOAD`` form: the extra tiles add
    their HBM weight re-read to the wave time, while the mandatory first-tile weight pass
    and activation stream stay a memory floor.

Stage 2 -- spatial/temporal communication (the other four knobs)
    ``T_head = t0 + M_first * head_row``               V-head quota M_first = v*num_sms
    ``comp = T_GEMM*phi + rows*epi_row (+ hoff | + T_scat)``
    ``comm = (D_in - M_first)*pull_row (+ T_scat when comm owns scatter)``
    ``T_mid = max(comp, comm) + c_cont*min(comp, comm)``
    ``T_tail = rows*combine_row + hot_straggler*hot``

``D_in`` is ``u_in`` under ``WEAVE_DEDUP_MODE=1`` and ``r_in`` otherwise, while ``m_out``
stays ``r_in`` so the egress scatter always emits every expert-output row.  The public
``stage1_*`` helpers accept no Stage-2 knob, which is what "Stage 1 decoupled from Stage 2"
means operationally: changing ``N_c``, the comm ratio, ``V_HEAD`` or the scatter owner can
never move a Stage-1 number, and changing ``BM`` can never move a Stage-2 coefficient.

V0's ``tc_dw_eff`` warp co-residency factor is deliberately not applied to ``tau``: the
5-knob contract keeps Stage 1 a function of ``BM`` alone.  The parity tests feed both
implementations the same coefficient vector, which is the arithmetic contract.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from probe.hwprobe import HardwareProfile
from .gemm_curve import GemmCurve, route_a_tau_us, task_counts
from .plan import BM_CHOICES, GEMM_PARAM_NAMES, WeavePlan, comm_warps, derive_gemm_config

CLUSTER_N = 256
MAX_ROWS = 512
GEMM_KEYS = ("BM", "BN", "BK", "MAIN_STAGES", "EPI_M", "EPI_STAGES")


def byte_widths(mma_type: str) -> Tuple[float, float, float]:
    """(b_w, b_a, b_o) bytes per weight / activation / output element."""
    mma = str(mma_type or "").strip().lower()
    if mma in ("fp4xfp4", "nvfp4", "1"):
        return (0.5 + 1.0 / 16.0, 0.5 + 1.0 / 16.0, 2.0)
    if mma in ("bf16", "bf16xbf16", "3"):
        return (2.0, 2.0, 2.0)
    if mma in ("fp8xfp4", "0"):
        return (0.5 + 1.0 / 32.0, 1.0 + 1.0 / 32.0, 2.0)
    return (1.0 + 4.0 / 128.0 / 128.0, 1.0 + 1.0 / 32.0, 2.0)


def gemm_cfg(platform: str, bm: int) -> Dict[str, int]:
    """The six-field compiled config identity derived from ``bm`` (no search)."""
    config = derive_gemm_config(platform, bm)
    return {"BM": int(bm), "BN": config.bn, "BK": config.bk,
            "MAIN_STAGES": config.main_stages, "EPI_M": config.epi_m,
            "EPI_STAGES": config.epi_stages}


def _ceil_div(a: float, b: float) -> float:
    return math.ceil(a / b) if b > 0 else 0.0


@dataclass(frozen=True)
class Workload:
    """One MoE layer and its all-reduced per-expert routing counts."""
    hidden: int
    inter: int
    rows_per_expert: Tuple[int, ...]
    ep: int = 2
    mma_type: str = "fp8xfp4"
    dedup_ratio: float = 1.0          # u_in / r_in when dedup is on (1.0 = no duplicate slots)

    def __post_init__(self) -> None:
        if self.hidden <= 0 or self.inter <= 0:
            raise ValueError("hidden and inter must be positive")
        if not 1 <= self.ep <= 1024:
            raise ValueError("ep must be in [1, 1024]")
        if any(isinstance(m, bool) or not isinstance(m, int) or m < 0
               for m in self.rows_per_expert):
            raise ValueError("rows_per_expert entries must be non-negative integers")
        if not 0.0 < self.dedup_ratio <= 1.0:
            raise ValueError("dedup_ratio must be in (0, 1]")

    @property
    def num_experts(self) -> int:
        return len(self.rows_per_expert)

    @property
    def rows_total(self) -> int:
        return sum(self.rows_per_expert)

    @property
    def n_active(self) -> int:
        return sum(1 for m in self.rows_per_expert if m > 0)

    @property
    def hot_rows(self) -> int:
        return max(self.rows_per_expert) if self.rows_per_expert else 0


@dataclass(frozen=True)
class Routing:
    hist: Tuple[int, ...]
    r_in: int
    u_in: int
    n_act: int
    rows: int
    hot: int

    @classmethod
    def from_workload(cls, workload: Workload, dedup: int = 0) -> "Routing":
        rows = workload.rows_total
        u_in = int(round(rows * workload.dedup_ratio)) if dedup else rows
        return cls(hist=tuple(workload.rows_per_expert), r_in=rows,
                   u_in=max(0, min(rows, u_in)), n_act=workload.n_active,
                   rows=rows, hot=workload.hot_rows)


@dataclass(frozen=True)
class CostBreakdown:
    total_us: float
    stage1_us: float
    stage2_us: float
    t_mma: float
    t_mma_tc: float
    t_mma_mem: float
    t_wpass: float
    t_act: float
    t_reload: float
    t_epi: float
    t_scat: float
    t_pull: float
    t_hoff: float
    t_head: float
    t_mid: float
    t_tail: float
    t0_us: float
    q_wave: float
    f_wave: float
    rho_l2: float
    tau_us: float
    tau_source: str
    block_m_eff: int
    tiles: int

    def as_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


def _curve_for(profile: HardwareProfile, workload: Workload,
               directory: Optional[Path] = None,
               cache: Optional[Dict[Tuple[int, int, str], Optional[GemmCurve]]] = None) -> Optional[GemmCurve]:
    key = (workload.hidden, workload.inter, workload.mma_type)
    if cache is not None and key in cache:
        return cache[key]
    curve = GemmCurve.load(profile.hw.hw_id, workload.hidden, workload.inter,
                           workload.mma_type, directory)
    if cache is not None:
        cache[key] = curve
    return curve


def stage1_coeffs(profile: HardwareProfile, workload: Workload, bm: int,
                  curve: Optional[GemmCurve] = None) -> Dict[str, Any]:
    """Every Stage-1 coefficient: a pure function of (profile, routing, BM)."""
    if bm not in BM_CHOICES[profile.arch]:
        raise ValueError(f"BM={bm} is not legal on {profile.arch}")
    b_w, b_a, _b_o = byte_widths(workload.mma_type)
    config = gemm_cfg(profile.arch, bm)
    lut: Optional[List[float]] = None
    source = "route_a_first_principles"
    if curve is not None:
        lut = curve.tau_lut(config)
        if lut is not None:
            source = "scheme_b_measured"
    detail: Dict[str, float] = {}
    if lut is None:
        detail = route_a_tau_us(workload.hidden, workload.inter, config, profile.hw.num_sms,
                                profile.model.p_peak, profile.model.b_mem, profile.model.b_epi,
                                b_w, b_a, 2.0)
        lut = [detail["tau_us"]] * MAX_ROWS
    n1, n2 = task_counts(workload.hidden, workload.inter)
    b_mem_us = profile.model.b_mem * 1e3
    wbytes = 3.0 * workload.hidden * workload.inter * b_w
    return dict(
        bm=int(bm), lut=[float(x) for x in lut], tau_source=source,
        b_w=b_w, b_a=b_a, wbytes=wbytes, wpass_us=wbytes / b_mem_us,
        act_per_row=b_a * (workload.hidden + workload.inter) / b_mem_us,
        n1=n1, n2=n2, clusters=max(1, profile.hw.num_sms // profile.model.cluster_size),
        alpha_wave=profile.model.alpha_wave,
        rho0=profile.model.rho0,
        kappa_l2_bytes=profile.model.kappa_l2 * profile.l2_bytes,
        per_expert=profile.model.per_expert_tau,
        additive_reload=profile.model.additive_reload,
        route_a=detail,
    )


def stage1_terms(coeffs: Mapping[str, Any], routing: Routing) -> Dict[str, Any]:
    """Exact per-expert ``sum_e ceil(m_e/BM)*tau(m_e)`` plus wave and L2 reload."""
    bm = int(coeffs["bm"])
    lut = coeffs["lut"]
    n1, n2 = int(coeffs["n1"]), int(coeffs["n2"])
    clusters = int(coeffs["clusters"])
    k_total = 0
    k_tau = 0.0
    for m_e in routing.hist:
        if m_e <= 0:
            continue
        tiles = (m_e + bm - 1) // bm
        k_total += tiles
        if coeffs["per_expert"]:
            k_tau += float(tiles) * float(lut[min(m_e, len(lut)) - 1])
    tau = 0.0
    t_wave = 0.0
    q_wave = f_wave = 1.0
    if coeffs["per_expert"]:
        tau = k_tau / k_total if k_total else 0.0
        j = float(k_total) * float(n1 + n2)
        if j > 0.0:
            waves = math.ceil(j / clusters)
            q_wave = clusters * waves / j
            f_wave = 1.0 + float(coeffs["alpha_wave"]) * (q_wave - 1.0)
            t_wave = (k_tau * float(n1 + n2) / float(clusters)) * f_wave
    else:
        m_eff = int(round(float(routing.rows) / float(k_total))) if k_total else 1
        tau = float(lut[max(1, min(m_eff, len(lut))) - 1])
        j = float(k_total) * float(n1 + n2)
        if j > 0.0:
            waves = math.ceil(j / clusters)
            q_wave = clusters * waves / j
            f_wave = 1.0 + float(coeffs["alpha_wave"]) * (q_wave - 1.0)
            t_wave = (j / float(clusters)) * tau * f_wave
    w_act = float(routing.n_act) * float(coeffs["wbytes"])
    denom = w_act + float(coeffs["kappa_l2_bytes"])
    rho = float(coeffs["rho0"]) * w_act / denom if denom > 0.0 else 0.0
    extra = float(max(0, k_total - int(routing.n_act)))
    t_wpass = float(routing.n_act) * float(coeffs["wpass_us"])
    t_reload = extra * rho * float(coeffs["wpass_us"])
    t_act = float(routing.rows) * float(coeffs["act_per_row"])
    if coeffs["additive_reload"]:
        t_gemm = max(t_wave + t_reload, t_wpass + t_act)
    else:
        t_gemm = max(t_wave, t_wpass + t_reload + t_act)
    if routing.hot > 0:
        j_hot = ((int(routing.hot) + bm - 1) // bm) * (n1 + n2)
        tau_hot = float(lut[min(int(routing.hot), len(lut)) - 1])
        t_strag = math.ceil(j_hot / clusters) * tau_hot
        if t_strag > t_gemm:
            t_gemm = t_strag
    return dict(tiles=k_total, tau_us=tau, t_wave=t_wave, q_wave=q_wave, f_wave=f_wave,
                rho_l2=rho, t_wpass=t_wpass, t_reload=t_reload, t_act=t_act,
                t_gemm=t_gemm, bm_eff=bm)


def stage2_coeffs(profile: HardwareProfile, workload: Workload, plan: WeavePlan) -> Dict[str, Any]:
    """Every Stage-2 coefficient; no BM and no tau enters this function."""
    hw, model = profile.hw, profile.model
    b_w, b_a, b_o = byte_widths(workload.mma_type)
    warps = comm_warps(plan)
    if plan.dispatch_active_sms > 0:
        d_sms = min(int(plan.dispatch_active_sms), hw.num_sms)
    else:
        # 0 is "auto": the measured 95%-ingress knee (V0 _active_sms), or every SM.
        knee = hw.dispatch_active_sms(warps)
        d_sms = hw.num_sms if knee <= 0 else min(knee, hw.num_sms)
    row_bytes = int(round(workload.hidden * b_a))
    q = hw.reg_pull_bytes(warps, row_bytes=row_bytes)
    if q <= 0:
        legal = [k for k in (1024, 2048, 4096) if k <= row_bytes]
        q = max(legal) if legal else 2048
    b_in = min(hw.b_in(d_sms, warps), d_sms * warps * hw.b_w(q)) * model.in_eff(warps)
    b_out = hw.b_out(d_sms, warps) * model.out_eff(warps)
    n_head = hw.num_sms if plan.v_head > 0 else d_sms
    b_in_head = (min(hw.b_in(n_head, warps), n_head * warps * hw.b_w(q))
                 * model.in_eff(warps)) if plan.v_head > 0 else b_in
    m_first_cap = float(plan.v_head * hw.num_sms) if plan.v_head > 0 else 0.0
    epi_per_row = 0.0 if model.epi_hidden else (b_a * workload.inter + b_o * workload.hidden) \
        / (model.b_epi * 1e3)
    b_comb = model.b_combine if model.b_combine > 0 else model.b_mem
    return dict(
        t0=model.t0, c_cont=model.c_cont, s_sm=model.s_sm,
        phi=1.0 - model.s_sm * (1.0 - d_sms / hw.num_sms),
        epi_per_row=epi_per_row,
        scat_per_row=(workload.hidden * b_o) / (b_out * 1e3) if b_out > 0 else 0.0,
        pull_per_row=(workload.hidden * b_a) / (b_in * 1e3) if b_in > 0 else 0.0,
        head_per_row=(workload.hidden * b_a) / (b_in_head * 1e3) if b_in_head > 0 else 0.0,
        tail_per_row=(workload.hidden * b_o) / (b_comb * 1e3),
        tail_hot=model.hot_straggler,
        hoff=model.t_hoff if plan.scatter_owner == "comm_only" else 0.0,
        owner_comm=1.0 if plan.scatter_owner == "comm_only" else 0.0,
        dedup=float(plan.dedup_mode),
        m_first_cap=m_first_cap, d_sms=d_sms, warps=warps, reg_pull_bytes=q,
        b_in_gbs=b_in, b_out_gbs=b_out, v_head=int(plan.v_head),
    )


def stage2_terms(coeffs: Mapping[str, Any], routing: Routing, t_gemm: float) -> Dict[str, Any]:
    """Head / body / tail of the communication side."""
    d_in = float(routing.u_in if coeffs["dedup"] else routing.r_in)
    m_out = float(routing.r_in)          # dedup changes ingress, never egress
    m_first = min(d_in, float(coeffs["m_first_cap"]))
    t_head = float(coeffs["t0"]) + m_first * float(coeffs["head_per_row"])
    t_pull = (d_in - m_first) * float(coeffs["pull_per_row"])
    t_epi = float(routing.rows) * float(coeffs["epi_per_row"])
    t_scat = m_out * float(coeffs["scat_per_row"])
    comp = t_gemm * float(coeffs["phi"]) + t_epi
    if coeffs["owner_comm"] > 0:
        comp += float(coeffs["hoff"])
        comm = t_pull + t_scat
    else:
        comp += t_scat
        comm = t_pull
    t_mid = max(comp, comm) + float(coeffs["c_cont"]) * min(comp, comm)
    t_tail = float(routing.rows) * float(coeffs["tail_per_row"]) \
        + float(coeffs["tail_hot"]) * float(routing.hot)
    return dict(t_head=t_head, t_pull=t_pull, t_epi=t_epi, t_scat=t_scat,
                t_comp=comp, t_comm=comm, t_hoff=float(coeffs["hoff"])
                if coeffs["owner_comm"] > 0 else 0.0,
                t_mid=t_mid, t_tail=t_tail)


def eval_timeline(coeffs: Mapping[str, Any], routing: Routing) -> Dict[str, Any]:
    """The full V0 three-stage timeline from one coefficient dict (parity entry point)."""
    one = stage1_terms(coeffs, routing)
    two = stage2_terms(coeffs, routing, one["t_gemm"])
    total = two["t_head"] + two["t_mid"] + two["t_tail"]
    return {**one, **two, "predicted_us": total, "stage1_us": one["t_gemm"],
            "stage2_us": total - one["t_gemm"]}


class PhysicalCostModel:
    """Predict, explain and recommend over the five-knob plan."""

    def __init__(self, profile: HardwareProfile, directory: Optional[Path] = None):
        self.profile = profile
        self.directory = directory
        self._curves: Dict[Tuple[int, int, str], Optional[GemmCurve]] = {}

    def curve(self, workload: Workload) -> Optional[GemmCurve]:
        return _curve_for(self.profile, workload, self.directory, self._curves)

    def coeffs(self, workload: Workload, plan: WeavePlan) -> Dict[str, Any]:
        if plan.platform != self.profile.arch:
            raise ValueError(f"plan platform {plan.platform} does not match {self.profile.arch}")
        out = stage1_coeffs(self.profile, workload, plan.bm, self.curve(workload))
        out.update(stage2_coeffs(self.profile, workload, plan))
        return out

    def predict_terms(self, workload: Workload, plan: WeavePlan) -> Dict[str, Any]:
        return eval_timeline(self.coeffs(workload, plan),
                             Routing.from_workload(workload, plan.dedup_mode))

    def predict(self, workload: Workload, plan: WeavePlan) -> CostBreakdown:
        coeffs = self.coeffs(workload, plan)
        terms = eval_timeline(coeffs, Routing.from_workload(workload, plan.dedup_mode))
        return CostBreakdown(
            total_us=terms["predicted_us"], stage1_us=terms["t_gemm"],
            stage2_us=terms["predicted_us"] - terms["t_gemm"],
            t_mma=terms["t_gemm"], t_mma_tc=terms["t_wave"],
            t_mma_mem=terms["t_wpass"] + terms["t_act"], t_wpass=terms["t_wpass"],
            t_act=terms["t_act"], t_reload=terms["t_reload"], t_epi=terms["t_epi"],
            t_scat=terms["t_scat"], t_pull=terms["t_pull"], t_hoff=terms["t_hoff"],
            t_head=terms["t_head"], t_mid=terms["t_mid"], t_tail=terms["t_tail"],
            t0_us=self.profile.model.t0, q_wave=terms["q_wave"], f_wave=terms["f_wave"],
            rho_l2=terms["rho_l2"], tau_us=terms["tau_us"],
            tau_source=coeffs["tau_source"],
            block_m_eff=terms["bm_eff"], tiles=int(terms["tiles"]))

    def recommend(self, workload: Workload, plans: Optional[Iterable[WeavePlan]] = None
                  ) -> Tuple[WeavePlan, CostBreakdown]:
        """Pick the cheapest legal plan; Stage 1 (``bm``) is the only searched dimension."""
        if plans is None:
            base = WeavePlan(platform=self.profile.arch)
            plans = [base.evolve(bm=bm) for bm in BM_CHOICES[self.profile.arch]]
        best: Optional[Tuple[float, int, WeavePlan, CostBreakdown]] = None
        for index, plan in enumerate(plans):
            breakdown = self.predict(workload, plan)
            key = (breakdown.total_us, index)
            if best is None or key < (best[0], best[1]):
                best = (breakdown.total_us, index, plan, breakdown)
        assert best is not None
        return best[2], best[3]