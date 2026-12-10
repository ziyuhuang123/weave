"""MI308X (gfx942, CDNA3) tier model: five monotone tile tiers, one physical timeline.

The V0 ``sb_amd.py`` AMD path prices a grouped GEMM as ``first tile + extra tiles`` per
expert at a fixed BM, with the real HBM weight pass, an L2 reload roofline, a CUDA-wave
quantisation and a head/body/tail communication timeline.  This module keeps that physical
arithmetic but organises the tile choice as five *tiers* (16, 32, 64, 128, 256 rows), which
is exactly the ladder a CDNA3 kernel can compile::

    T1 = max( S1*(N1/C)*f_wave1*factor + n_act*t_wp1,
              (n_act + rho*(K1-n_act))*t_wp1 + rows*act1_row )
    T2 = max( S2*(N2/C)*f_wave2*factor + n_act*t_wp2,
              (n_act + rho*(K2-n_act))*t_wp2 + rows*act2_row )
    T_GEMM = T1 + T2 (+ hottest-expert straggler floor)

with ``S_g = n_act*tf_g + (K_g-n_act)*te_g``.  ``tf``/``te`` are the measured first/extra
tile times of the ``a16``/``a32``/``a64`` probe variants; the two coarser tiers are
extrapolated on the last measured per-row slope and the whole ladder is PAVA-monotone, so a
wider tier can never be predicted cheaper per tile than a narrower one.  The hardware
constants are the measured MI308X ones: ``b_mem = 4392.34 GB/s``, ``b_combine = 289.21``
GB/s and a 256 MiB Infinity-Cache L2.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from probe.hwprobe import HardwareProfile
from .costmodel import Routing, Workload, byte_widths
from .gemm_curve import CLUSTER_N, pava, task_counts
from .plan import BM_CHOICES, WeavePlan

TIERS = (16, 32, 64, 128, 256)
GEMM_DOC = "gemm__gfx942_amd_instinct_mi308x_80cu_ep8__6144_3072_fp8xfp8.json"


def _align(value: int, unit: int = 1024) -> int:
    return (value + unit - 1) // unit * unit


@dataclass(frozen=True)
class AmdTier:
    """First/extra tile times of both grouped GEMMs at one tile height."""
    bm: int
    tf1: float
    te1: float
    tf2: float
    te2: float
    measured: bool

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return (self.tf1, self.te1, self.tf2, self.te2)


def _monotone(values: Sequence[float]) -> Tuple[float, ...]:
    return tuple(pava(values))


def load_tiers(directory: Optional[Path] = None,
               doc_name: str = GEMM_DOC) -> Dict[int, AmdTier]:
    """Read the measured a16/a32/a64 tiles and complete the five-tier ladder."""
    root = Path(directory) if directory is not None else Path(__file__).resolve().parents[1] / "probe" / "profiles"
    path = root / doc_name
    if not path.is_file():
        raise FileNotFoundError(f"no AMD gemm probe document at {path}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    curves = doc.get("curves") or {}
    measured: Dict[int, Tuple[float, float, float, float]] = {}
    for name, entry in curves.items():
        bm = int(entry.get("bm") or entry.get("cfg", {}).get("BM", 0) or 0)
        if "+" in name or bm not in TIERS:
            continue
        if not entry.get("adaptive") and all(k in entry for k in ("tf1", "te1", "tf2", "te2")):
            measured.setdefault(bm, (float(entry["tf1"]), float(entry["te1"]),
                                     float(entry["tf2"]), float(entry["te2"])))
    if not measured:
        raise ValueError(f"{path} carries no fixed-tier tf/te curve")
    known = sorted(measured)
    top = known[-1]
    bm_top, tf1, te1, tf2, te2 = top, *measured[top]
    per1 = te1 / max(1.0, float(bm_top - 1))
    per2 = te2 / max(1.0, float(bm_top - 1))
    raw: Dict[int, Tuple[float, float, float, float]] = dict(measured)
    for bm in TIERS:
        if bm in raw:
            continue
        if bm > bm_top:
            raw[bm] = (tf1 * (1.0 + 0.001 * (bm - bm_top)), te1 + per1 * (bm - bm_top),
                       tf2 * (1.0 + 0.001 * (bm - bm_top)), te2 + per2 * (bm - bm_top))
        else:
            raw[bm] = (tf1, te1 * bm / bm_top, tf2, te2 * bm / bm_top)
    te1s = _monotone([raw[bm][1] for bm in TIERS])
    te2s = _monotone([raw[bm][3] for bm in TIERS])
    tf1s = _monotone([raw[bm][0] for bm in TIERS])
    tf2s = _monotone([raw[bm][2] for bm in TIERS])
    return {bm: AmdTier(bm, tf1s[i], te1s[i], tf2s[i], te2s[i], bm in measured)
            for i, bm in enumerate(TIERS)}


def amd_coeffs(profile: HardwareProfile, workload: Workload) -> Dict[str, Any]:
    """Routing-independent AMD coefficients (V0 ``_variant_constants``, fixed-BM path)."""
    model, hw = profile.model, profile.hw
    if profile.arch != "gfx942":
        raise ValueError("amd_model only describes gfx942")
    b_w, b_a, b_o = byte_widths(workload.mma_type)
    b_mem_us = model.b_mem * 1e3
    n1, n2 = task_counts(workload.hidden, workload.inter)
    b_comb_us = (model.b_combine if model.b_combine > 0 else model.b_mem) * 1e3
    return dict(
        b_mem_us=b_mem_us, b_w=b_w, b_a=b_a, b_o=b_o,
        t_wp1=(2.0 * workload.hidden * workload.inter * b_w) / b_mem_us,
        t_wp2=(1.0 * workload.hidden * workload.inter * b_w) / b_mem_us,
        act1_row=(b_a * workload.hidden) / b_mem_us,
        act2_row=(b_a * workload.inter) / b_mem_us,
        n1=float(n1), n2=float(n2), clusters=float(hw.num_sms),
        kappa_norm=model.kappa_l2 * profile.l2_bytes
        / (3.0 * workload.hidden * workload.inter * b_w),
        rho0=model.rho0, alpha_wave=model.alpha_wave,
        factor=1.0 - model.s_sm * (1.0 - hw.num_sms / hw.num_sms),
        t0=model.t0, c_cont=model.c_cont, t_hoff=model.t_hoff,
        combine_row=(workload.hidden * b_o) / b_comb_us,
    )


def stage_coeffs(profile: HardwareProfile, workload: Workload, plan: WeavePlan) -> Dict[str, Any]:
    """Stage-2 AMD coefficients; the tile tier never enters this function."""
    model, hw = profile.model, profile.hw
    b_w, b_a, b_o = byte_widths(workload.mma_type)
    warps = 8 if plan.comm_ratio == "0-8" else 4
    if plan.dispatch_active_sms > 0:
        d_sms = min(int(plan.dispatch_active_sms), hw.num_sms)
    else:
        knee = hw.dispatch_active_sms(warps)
        d_sms = hw.num_sms if knee <= 0 else min(knee, hw.num_sms)
    row_bytes = int(round(workload.hidden * b_a))
    q = hw.reg_pull_bytes(warps, row_bytes=row_bytes) or 2048
    b_in = min(hw.b_in(d_sms, warps), d_sms * warps * hw.b_w(q)) * model.in_eff(warps)
    b_out = hw.b_out(d_sms, warps) * model.out_eff(warps)
    n_head = hw.num_sms if plan.v_head > 0 else d_sms
    b_in_head = (min(hw.b_in(n_head, warps), n_head * warps * hw.b_w(q))
                 * model.in_eff(warps)) if plan.v_head > 0 else b_in
    b_comb_us = (model.b_combine if model.b_combine > 0 else model.b_mem) * 1e3
    return dict(
        psi=(workload.hidden * b_a) / (b_in * 1e3) if b_in > 0 else 0.0,
        head_row=(workload.hidden * b_a) / (b_in_head * 1e3) if b_in_head > 0 else 0.0,
        scat_row=(workload.hidden * b_o) / (b_out * 1e3) if b_out > 0 else 0.0,
        epi_row=0.0 if model.epi_hidden else (b_a * workload.inter + b_o * workload.hidden)
        / (model.b_epi * 1e3),
        combine_row=(workload.hidden * b_o) / b_comb_us,
        phi=1.0 - model.s_sm * (1.0 - d_sms / hw.num_sms),
        owner_comm=1.0 if plan.scatter_owner == "comm_only" else 0.0,
        dedup=float(plan.dedup_mode),
        m_first_cap=float(plan.v_head * hw.num_sms) if plan.v_head > 0 else 0.0,
        d_sms=d_sms, warps=warps, reg_pull_bytes=q,
    )


def eval_timeline(coeffs: Mapping[str, Any], routing: Routing, tier: AmdTier,
                  factor: float) -> Dict[str, Any]:
    """The AMD per-rank timeline; ``factor`` is the SM-release/comp efficiency product."""
    bm = int(tier.bm)
    k1 = k2 = 0
    for m_e in routing.hist:
        if m_e > 0:
            k1 += (m_e + bm - 1) // bm
            k2 += (m_e + bm - 1) // bm
    n_act = float(routing.n_act)
    ex1 = max(0.0, k1 - n_act)
    ex2 = max(0.0, k2 - n_act)
    s1 = n_act * tier.tf1 + ex1 * tier.te1
    s2 = n_act * tier.tf2 + ex2 * tier.te2
    c = float(coeffs["clusters"])
    n1, n2 = float(coeffs["n1"]), float(coeffs["n2"])
    j1, j2 = float(k1) * n1, float(k2) * n2
    fw1 = 1.0 + float(coeffs["alpha_wave"]) * (
        (c * math.ceil(j1 / c) / j1) - 1.0) if j1 > 0 else 1.0
    fw2 = 1.0 + float(coeffs["alpha_wave"]) * (
        (c * math.ceil(j2 / c) / j2) - 1.0) if j2 > 0 else 1.0
    tc1 = s1 * (n1 / c) * fw1 * factor + n_act * float(coeffs["t_wp1"])
    tc2 = s2 * (n2 / c) * fw2 * factor + n_act * float(coeffs["t_wp2"])
    rho = (float(coeffs["rho0"]) * n_act / (n_act + float(coeffs["kappa_norm"]))
           if n_act > 0 else 0.0)
    tw1 = (n_act + rho * ex1) * float(coeffs["t_wp1"]) + routing.rows * float(coeffs["act1_row"])
    tw2 = (n_act + rho * ex2) * float(coeffs["t_wp2"]) + routing.rows * float(coeffs["act2_row"])
    t1, t2 = max(tc1, tw1), max(tc2, tw2)
    if routing.hot > 0:
        kh = (int(routing.hot) + bm - 1) // bm
        t1 = max(t1, tier.tf1 * math.ceil(kh * n1 / c) * factor)
        t2 = max(t2, tier.tf2 * math.ceil(kh * n2 / c) * factor)
    t_gemm = t1 + t2
    d_in = float(routing.u_in if coeffs["dedup"] else routing.r_in)
    m_first = min(d_in, float(coeffs["m_first_cap"]))
    head = float(coeffs["t0"]) + m_first * float(coeffs["head_row"])
    comm = (d_in - m_first) * float(coeffs["psi"])
    comp = t_gemm * float(coeffs["phi"]) + routing.rows * float(coeffs["epi_row"])
    if coeffs["owner_comm"] > 0:
        comp += float(coeffs["t_hoff"])
        comm += routing.rows * float(coeffs["scat_row"])
    else:
        comp += routing.rows * float(coeffs["scat_row"])
    mid = max(comp, comm) + float(coeffs["c_cont"]) * min(comp, comm)
    tail = routing.rows * float(coeffs["combine_row"])
    return dict(tiles=k1, t_gemm=t_gemm, t1=t1, t2=t2, t_head=head, t_mid=mid,
                t_tail=tail, t_comp=comp, t_comm=comm, t_epi=routing.rows * float(coeffs["epi_row"]),
                t_scat=routing.rows * float(coeffs["scat_row"]),
                t_pull=(d_in - m_first) * float(coeffs["psi"]), rho_l2=rho,
                f_wave1=fw1, f_wave2=fw2, tau1=tier.tf1, tau2=tier.tf2,
                predicted_us=head + mid + tail)


class AmdCostModel:
    """MI308X predictor over the five-knob plan."""

    def __init__(self, profile: HardwareProfile, tiers: Optional[Dict[int, AmdTier]] = None):
        if profile.arch != "gfx942":
            raise ValueError("AmdCostModel expects the MI308X gfx942 profile")
        self.profile = profile
        self.tiers = tiers or load_tiers()

    def predict_terms(self, workload: Workload, plan: WeavePlan) -> Dict[str, Any]:
        bm = plan.bm if plan.bm in self.tiers else max(t for t in self.tiers if t <= plan.bm)
        coeffs = amd_coeffs(self.profile, workload)
        coeffs.update(stage_coeffs(self.profile, workload, plan))
        return eval_timeline(coeffs, Routing.from_workload(workload, plan.dedup_mode),
                             self.tiers[bm], float(coeffs["factor"]))

    def predict(self, workload: Workload, plan: WeavePlan) -> Dict[str, Any]:
        return self.predict_terms(workload, plan)

    def recommend(self, workload: Workload) -> Tuple[WeavePlan, Dict[str, Any]]:
        best = None
        for index, bm in enumerate([t for t in TIERS if t in BM_CHOICES["gfx942"]]):
            plan = WeavePlan(platform="gfx942", bm=bm)
            terms = self.predict_terms(workload, plan)
            key = (terms["predicted_us"], index)
            if best is None or key < (best[0], best[1]):
                best = (terms["predicted_us"], index, plan, terms)
        assert best is not None
        return best[2], best[3]