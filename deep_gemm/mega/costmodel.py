"""Weave measured cost model (v2): hardware constants + per-variant operator costs + per-step routing.

Three inputs, each with a physical meaning and its own measurement:

L0  hardware profile  (once per GPU model; ``deep_gemm/mega/hwprobe.py`` runs ``hwprobe/mb.cu``)
      B_hbm, per-warp pull bandwidth b_w(q) vs bytes in flight, all-to-all ingress B_in(D SMs, w warps),
      posted-store egress B_out(K SMs, w warps), cross-GPU flag latency, peer load latency.
    It fixes the *hardware-determined* knobs directly (no search, no routing):
      WEAVE_DISPATCH_ACTIVE_SMS  smallest D whose B_in reaches 95 % of the all-SM value (0 = all)
      WEAVE_REG_PULL_BYTES       smallest q whose N*w*b_w(q) reaches B_in(N, w)
      WEAVE_SCATTER_OWNER        SM100: epilogue warps are not the MMA issuer -> epilogue_only;
                                 SM90: the WGMMA math warpgroups run the epilogue scatter -> comm_only

L1  operator profile  (once per kernel build x MoE shape; ``deep_gemm/mega/costmodel_calibrate.py``)
    For every compiled GEMM-tuple variant v with tile height BM_v the kernel never sub-tiles an
    expert (csrc/jit_kernels/heuristics/mega_moe.hpp), so one expert with m rows costs
        g_v(m) = ceil(m / BM_v) * tau_v + m * gamma_v
      tau_v    us per M tile: one pass over the expert's weights + the BM_v-row MMA (>= W_e / B_hbm)
      gamma_v  us per routed row: pull + activation traffic + epilogue + scatter of one row
      T0_v     us per step that does not scale with the work (launch, barriers, tail combine floor)
    measured on synthetic routings where every active expert gets exactly r rows.

L2  routing  (every step, from the top-k table / the all-reduced expert histogram)
      per rank j: k_tiles_j(BM) = sum_e ceil(m_e / BM), rows_j = sum_e m_e
    predicted step time  T_v = T0_v + max_j ( tau_v * k_tiles_j(BM_v) + gamma_v * rows_j )
    selected variant     argmin_v T_v   (only variants that were compiled + accuracy-checked).

Pure Python, no torch import: usable from the runtime selector, tests and offline analysis.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

HW_SCHEMA = "weave_costmodel_hw/v1"
OP_SCHEMA = "weave_costmodel_op/v1"


# =============================================================================
# L0: hardware profile
# =============================================================================

@dataclass
class HwProfile:
    hw_id: str
    family: str                      # blackwell | hopper | cdna3
    num_sms: int
    b_hbm_gbps: float                # streaming read, all SMs
    b_copy_gbps: float               # local HBM->HBM copy, read+write bytes
    l_peer_us: float                 # dependent peer load (L2-resident source)
    l_flag_us: float                 # cross-GPU flag one-way (st.release.sys -> ld.acquire.sys)
    b_w_gbps: Dict[str, float]       # per-warp pull bandwidth keyed by bytes in flight per warp
    b_in_gbps: Dict[str, List[List[float]]]   # warps/SM -> [[num_sms, GB/s], ...] all-to-all ingress
    b_out_gbps: Dict[str, List[List[float]]]  # warps/SM -> [[num_sms, GB/s], ...] all-to-all egress
    source: Dict[str, Any] = field(default_factory=dict)

    # -- curve helpers ----------------------------------------------------------
    @staticmethod
    def _interp(curve: Sequence[Sequence[float]], x: float) -> float:
        pts = sorted((float(a), float(b)) for a, b in curve)
        if x <= pts[0][0]:
            return pts[0][1] * x / pts[0][0]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x <= x1:
                return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        return pts[-1][1]

    def b_in(self, num_sms: int, warps: int) -> float:
        return self._interp(self.b_in_gbps[str(warps)], num_sms)

    def b_out(self, num_sms: int, warps: int) -> float:
        return self._interp(self.b_out_gbps[str(warps)], num_sms)

    def b_w(self, inflight_bytes: int) -> float:
        keys = sorted(int(k) for k in self.b_w_gbps)
        best = self.b_w_gbps[str(keys[0])]
        for k in keys:
            if k <= inflight_bytes:
                best = self.b_w_gbps[str(k)]
        return best

    # -- hardware-determined knobs -------------------------------------------------
    def dispatch_active_sms(self, warps: int, frac: float = 0.95) -> int:
        """Smallest D whose all-to-all ingress reaches `frac` of the all-SM value; 0 means all SMs."""
        full = self.b_in(self.num_sms, warps)
        pts = sorted(int(a) for a, _ in self.b_in_gbps[str(warps)] if int(a) <= self.num_sms)
        for d in pts:
            if self.b_in(d, warps) >= frac * full:
                return 0 if d >= self.num_sms else d
        return 0

    def reg_pull_bytes(self, warps: int, legal: Sequence[int] = (1024, 2048, 4096),
                       row_bytes: int = 0) -> int:
        """Smallest register-pull chunk q with N * w * b_w(q) >= B_in(N, w) (q = bytes in flight / warp).

        ``row_bytes`` (hidden x activation bytes per element) restricts q to chunks that divide one
        token row, as the kernel requires (csrc/jit_kernels/heuristics/mega_moe.hpp:737); 0 = no
        restriction.  Returns 0 (SMEM pull path) when no legal chunk divides the row."""
        cands = sorted(q for q in legal if row_bytes <= 0 or row_bytes % q == 0)
        if not cands:
            return 0
        need = self.b_in(self.num_sms, warps)
        for q in cands:
            if self.num_sms * warps * self.b_w(q) >= need:
                return q
        return 0

    def scatter_owner(self) -> str:
        return "epilogue_only" if self.family == "blackwell" else "comm_only"

    def hardware_env(self, dispatch_warps: int = 4, ep: int = 0, row_bytes: int = 0) -> Dict[str, str]:
        """WEAVE_* values fixed by L0 alone (applied to every variant).

        The pull/scatter rules need the peer curves; a single-GPU profile (or ep == 1, where the
        kernel has no remote traffic) returns {} so the compiled defaults stay in place."""
        env: Dict[str, str] = {}
        if ep == 1 or not self.b_in_gbps.get(str(dispatch_warps)):
            return env
        d = self.dispatch_active_sms(dispatch_warps)
        if d:
            env["WEAVE_DISPATCH_ACTIVE_SMS"] = str(d)
        if self.family == "blackwell" and self.b_w_gbps:
            q = self.reg_pull_bytes(dispatch_warps, row_bytes=row_bytes)
            if q:
                env["WEAVE_REG_PULL_BYTES"] = str(q)
        if self.scatter_owner() == "comm_only":
            env["WEAVE_SCATTER_OWNER"] = "comm_only"
            env["WEAVE_SCATTER_STAGING"] = "smem"
        return env

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["schema"] = HW_SCHEMA
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "HwProfile":
        if d.get("schema") != HW_SCHEMA:
            raise ValueError(f"not a {HW_SCHEMA} document")
        keys = HwProfile.__dataclass_fields__.keys()
        return HwProfile(**{k: d[k] for k in keys if k in d})


# =============================================================================
# L1: operator profile
# =============================================================================

def tuple_block_m(cfg: str) -> int:
    """BM of a WEAVE_GEMM*_CONFIG tuple 'BM[:STORE[:BK[:STAGES[:EPI]]]]'."""
    return int(str(cfg).split(":")[0])


@dataclass
class Variant:
    name: str
    env: Dict[str, str]              # WEAVE_* deltas of this variant (GEMM tuples)
    block_m: int
    t0_us: float = 0.0
    tau_us: float = 0.0              # first M tile of an expert: one weight pass from HBM + BM-row MMA
    gamma_us: float = 0.0
    fit: Dict[str, Any] = field(default_factory=dict)   # residual statistics of the calibration fit
    tau_extra_us: Optional[float] = None  # every further M tile of the same expert (weights partly L2-resident)
    # v3: GEMM2 may use its own tuple (decoupled envelope) and communication configs are variants too
    block_m2: Optional[int] = None        # GEMM2 BM (None = same as GEMM1)
    tau_extra2_us: Optional[float] = None # further GEMM2 tiles when BM2 != BM1 (else folded into tau_extra)
    pi_us: float = 0.0                    # exposed cost per remote slot received (pull + FC2 write-back)
    psi_us: float = 0.0                   # exposed cost per unique remote (src rank, token)
    dup_us: float = 0.0                   # exposed cost per duplicate remote slot max(0, r_in - u_in)
    overlap_inv_p: float = 1.0            # 1/p in (0, 1]; 1.0 = additive comp+comm, <=0.02 = max(comp, comm)
    hot_us: float = 0.0                   # exposed per-row penalty on the hottest local expert (max_e m_e)

    def tau2(self) -> float:
        return self.tau_us if self.tau_extra_us is None else self.tau_extra_us

    def bm2(self) -> int:
        return int(self.block_m2 or self.block_m)

    def gemm2_separate(self) -> bool:
        return self.bm2() != int(self.block_m) and self.tau_extra2_us is not None

    def expert_cost_us(self, m: int) -> float:
        if m <= 0:
            return 0.0
        t = math.ceil(m / self.block_m)
        return self.tau_us + (t - 1) * self.tau2() + m * self.gamma_us


@dataclass
class OpProfile:
    hw_id: str
    model: Dict[str, Any]            # E, K, H, I, shared, mma_type, ep
    base_env: Dict[str, str]         # L0-determined env shared by every variant
    variants: List[Variant]
    method: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dict(schema=OP_SCHEMA, hw_id=self.hw_id, model=self.model, base_env=self.base_env,
                    variants=[asdict(v) for v in self.variants], method=self.method)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "OpProfile":
        if d.get("schema") != OP_SCHEMA:
            raise ValueError(f"not a {OP_SCHEMA} document")
        vs = [Variant(**v) for v in d["variants"]]
        return OpProfile(d["hw_id"], dict(d["model"]), dict(d["base_env"]), vs, dict(d.get("method", {})))

    def variant(self, name: str) -> Variant:
        for v in self.variants:
            if v.name == name:
                return v
        raise KeyError(name)

    def block_ms(self) -> List[int]:
        return sorted({int(v.block_m) for v in self.variants} | {v.bm2() for v in self.variants})


# =============================================================================
# L2: routing -> prediction -> selection
# =============================================================================

def rank_histograms_from_global(hist: Sequence[int], world: int) -> List[List[int]]:
    """Split a global expert histogram (length E) into per-rank local-expert histograms."""
    e = len(hist)
    epr = e // world
    return [list(map(int, hist[j * epr:(j + 1) * epr])) for j in range(world)]


def rank_histograms_from_topk(topk: Sequence[Sequence[int]], num_experts: int, world: int) -> List[List[int]]:
    hist = [0] * num_experts
    for row in topk:
        for x in row:
            if x >= 0:
                hist[int(x)] += 1
    return rank_histograms_from_global(hist, world)


@dataclass
class Prediction:
    variant: str
    us: float
    bottleneck_rank: int
    k_tiles: int
    rows: int
    per_rank_us: List[float]


def features_from_hists(rank_hists: Sequence[Sequence[int]], bms: Iterable[int]) -> List[Dict[str, Any]]:
    bm_list = [int(bm) for bm in bms]
    features = []
    for h in rank_hists:
        features.append({
            "experts": sum(1 for m in h if m > 0),
            "rows": sum(int(m) for m in h if m > 0),
            "k_tiles": {bm: sum(math.ceil(m / bm) for m in h if m > 0) for bm in bm_list},
            "hot_rows": max((int(m) for m in h if m > 0), default=0),
        })
    return features


def features_from_topk(topk: Sequence[Sequence[int]], num_experts: int, world: int,
                       bms: Iterable[int]) -> List[Dict[str, Any]]:
    """Exact per-rank features of one step from the global (S, K) top-k table: the histogram terms
    of `features_from_hists` plus r_in (remote slots received) and u_in (unique remote (src, token))."""
    epr = num_experts // world
    s = len(topk)
    tokens = max(1, s // world)
    hist = [0] * num_experts
    r_in = [0] * world
    u_in = [0] * world
    for t, row in enumerate(topk):
        src = min(t // tokens, world - 1)
        hit = set()
        for x in row:
            x = int(x)
            if x < 0:
                continue
            hist[x] += 1
            d = x // epr
            if d != src:
                r_in[d] += 1
                hit.add(d)
        for d in hit:
            u_in[d] += 1
    feats = features_from_hists(rank_histograms_from_global(hist, world), bms)
    for j, f in enumerate(feats):
        f["r_in"], f["u_in"] = r_in[j], u_in[j]
    return feats


def _kt(f: Dict[str, Any], bm: int) -> int:
    k = f["k_tiles"]
    return int(k[bm] if bm in k else k[str(bm)])     # JSON round trips turn int keys into str


def _cost_terms(v: Variant, f: Dict[str, Any]) -> Tuple[float, int, int]:
    n_act = int(f["experts"])
    k1 = _kt(f, int(v.block_m))
    rows = int(f["rows"])
    comp = v.tau_us * n_act + v.tau2() * (k1 - n_act)
    if v.gemm2_separate():
        comp += v.tau_extra2_us * (_kt(f, v.bm2()) - n_act)
    r_in = int(f.get("r_in", 0))
    u_in = int(f.get("u_in", 0))
    dup_in = max(0, r_in - u_in)
    comm = v.gamma_us * rows + v.pi_us * r_in + v.psi_us * u_in + v.dup_us * dup_in
    inv_p = float(getattr(v, "overlap_inv_p", 1.0))
    if inv_p >= 0.999 or comp <= 0.0 or comm <= 0.0:
        c = comp + comm
    elif inv_p <= 0.02:
        c = max(comp, comm)
    else:
        p = 1.0 / inv_p
        mx = max(comp, comm)
        c = mx * ((comp / mx) ** p + (comm / mx) ** p) ** inv_p
    hot_us = float(getattr(v, "hot_us", 0.0))
    if hot_us > 0.0:
        c += hot_us * int(f.get("hot_rows", 0))
    return c, k1, rows


def predict_features(v: Variant, feats: Sequence[Dict[str, Any]]) -> Prediction:
    per = [_cost_terms(v, f) for f in feats]
    j = max(range(len(per)), key=lambda i: per[i][0])
    return Prediction(v.name, v.t0_us + per[j][0], j, per[j][1], per[j][2],
                      [round(v.t0_us + p[0], 3) for p in per])


def predict(v: Variant, rank_hists: Sequence[Sequence[int]]) -> Prediction:
    return predict_features(v, features_from_hists(rank_hists, sorted({int(v.block_m), v.bm2()})))


def cta0_jit_env(hw: Optional[HwProfile], variant: Optional[Variant] = None,
                 dispatch_warps: int = 4, active_sms: int = 0) -> Dict[str, str]:
    """Build JIT-injected WEAVE_CTA0_* coefficients solely from measured L0/L1 profiles."""
    if hw is None:
        return {}
    w_full = max(1, int(dispatch_warps or 4))
    d_sms = int(active_sms) if int(active_sms or 0) > 0 else int(hw.num_sms)
    d_sms = max(1, min(d_sms, int(hw.num_sms)))

    in_keys = sorted(int(k) for k, pts in hw.b_in_gbps.items() if pts)
    if not in_keys:
        return {}
    full_key = w_full if w_full in in_keys else min(in_keys, key=lambda k: abs(k - w_full))
    smaller = [k for k in in_keys if k < full_key]
    mid_key = smaller[-1] if smaller else full_key

    b_in_full = hw.b_in(d_sms, full_key)
    b_in_mid = hw.b_in(d_sms, mid_key)
    env: Dict[str, str] = {
        "WEAVE_CTA0_B_HBM_GBPS": f"{float(hw.b_hbm_gbps):.6g}",
        "WEAVE_CTA0_B_COPY_GBPS": f"{float(hw.b_copy_gbps):.6g}",
        "WEAVE_CTA0_B_IN_FULL_GBPS": f"{float(b_in_full):.6g}",
        "WEAVE_CTA0_B_IN_MID_GBPS": f"{float(b_in_mid):.6g}",
        "WEAVE_CTA0_MID_WARPS": str(int(mid_key)),
        "WEAVE_CTA0_L_PEER_US": f"{float(hw.l_peer_us):.6g}",
        "WEAVE_CTA0_L_FLAG_US": f"{float(hw.l_flag_us):.6g}",
    }
    if variant is not None:
        env.update({
            "WEAVE_CTA0_TAU_US": f"{float(variant.tau_us):.6g}",
            "WEAVE_CTA0_TAU_EXTRA_US": f"{float(variant.tau2()):.6g}",
            "WEAVE_CTA0_GAMMA_US": f"{float(variant.gamma_us):.6g}",
            "WEAVE_CTA0_T0_US": f"{float(variant.t0_us):.6g}",
        })
    return env


def _load_cached_hw_for_op(profile: OpProfile) -> Optional[HwProfile]:
    path = hw_profile_path(profile.hw_id)
    path_str = str(path)
    cached = getattr(profile, "_cached_hw_entry", None)
    if cached is not None and cached[0] == path_str:
        return cached[1]
    hw: Optional[HwProfile] = None
    if path.is_file():
        try:
            loaded = load_hw_profile(path)
            if loaded.hw_id == profile.hw_id:
                hw = loaded
        except Exception:
            hw = None
    try:
        profile._cached_hw_entry = (path_str, hw)
    except Exception:
        pass
    return hw


def cta0_env_for_profile(profile: OpProfile, variant: Variant,
                         hw: Optional[HwProfile] = None) -> Dict[str, str]:
    """Resolve L0 HwProfile + L1 Variant into WEAVE_CTA0_* JIT env entries."""
    resolved_hw = hw if hw is not None else _load_cached_hw_for_op(profile)
    if resolved_hw is None:
        return {}
    merged = dict(profile.base_env)
    merged.update(variant.env)
    try:
        dispatch_warps = int(merged.get("WEAVE_DISPATCH_WARPS") or os.environ.get("WEAVE_DISPATCH_WARPS") or 4)
    except (TypeError, ValueError):
        dispatch_warps = 4
    try:
        active_sms = int(merged.get("WEAVE_DISPATCH_ACTIVE_SMS") or os.environ.get("WEAVE_DISPATCH_ACTIVE_SMS") or 0)
    except (TypeError, ValueError):
        active_sms = 0
    return cta0_jit_env(resolved_hw, variant, dispatch_warps=dispatch_warps, active_sms=active_sms)


def select_features(profile: OpProfile, feats: Sequence[Dict[str, Any]],
                    allowed: Optional[Iterable[str]] = None,
                    hw: Optional[HwProfile] = None) -> Tuple[Dict[str, str], List[Prediction]]:
    """Returns (env to launch with, predictions sorted fastest first)."""
    allow = set(allowed) if allowed is not None else None
    preds = [predict_features(v, feats) for v in profile.variants if allow is None or v.name in allow]
    if not preds:
        raise ValueError("no candidate variant")
    preds.sort(key=lambda p: p.us)
    win = profile.variant(preds[0].variant)
    env = dict(profile.base_env)
    env.update(win.env)
    cta0_env = cta0_env_for_profile(profile, win, hw=hw)
    if cta0_env:
        env.update(cta0_env)
    return env, preds


def select(profile: OpProfile, rank_hists: Sequence[Sequence[int]],
           allowed: Optional[Iterable[str]] = None,
           hw: Optional[HwProfile] = None) -> Tuple[Dict[str, str], List[Prediction]]:
    return select_features(profile, features_from_hists(rank_hists, profile.block_ms()), allowed, hw=hw)


# =============================================================================
# L1 fitting (pure Python least squares, used by the calibrator and tests)
# =============================================================================

def _solve3(a: List[List[float]], b: List[float]) -> List[float]:
    """Solve the n x n normal equations by Gaussian elimination with partial pivoting."""
    m = [row[:] + [bb] for row, bb in zip(a, b)]
    n = len(m)
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        if abs(m[c][c]) < 1e-30:
            raise ValueError("singular calibration design")
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                for k in range(c, n + 1):
                    m[r][k] -= f * m[c][k]
    return [m[i][n] / m[i][i] for i in range(n)]


def _wls(rows_x: List[List[float]], ys: List[float]) -> List[float]:
    n = len(rows_x[0])
    ata = [[0.0] * n for _ in range(n)]
    atb = [0.0] * n
    for x, y in zip(rows_x, ys):
        w = 1.0 / max(float(y), 1e-6) ** 2          # relative-error weighting
        for i in range(n):
            atb[i] += w * x[i] * y
            for j in range(n):
                ata[i][j] += w * x[i] * x[j]
    return _solve3(ata, atb)


def fit_variant(points: Sequence[Dict[str, float]]):
    """Least-squares fit of one variant from calibration points (bottleneck rank).

    Points carry {k_tiles, rows, us} and optionally {experts} (= active experts).  With `experts`
    the 4-term form T0 + tau*experts + tau_extra*(k_tiles-experts) + gamma*rows is fitted
    (first tile of an expert streams its weights from HBM, further tiles of the same expert find
    them partly in L2); without it the 3-term form T0 + tau*k_tiles + gamma*rows.
    Relative-error weighting so small-S points count as much as large-S points.
    Returns (t0, tau, gamma, stats) or, for the 4-term form, (t0, tau, gamma, stats, tau_extra).
    """
    ys = [float(p["us"]) for p in points]
    four = all("experts" in p for p in points)
    if four:
        xs = [[1.0, float(p["experts"]), float(p["k_tiles"] - p["experts"]), float(p["rows"])] for p in points]
        t0, tau, tau_x, gamma = _wls(xs, ys)
        pred = [t0 + tau * x[1] + tau_x * x[2] + gamma * x[3] for x in xs]
    else:
        xs = [[1.0, float(p["k_tiles"]), float(p["rows"])] for p in points]
        t0, tau, gamma = _wls(xs, ys)
        pred = [t0 + tau * x[1] + gamma * x[2] for x in xs]
    rel = [(a - b) / b for a, b in zip(pred, ys)]
    stats = dict(n=len(points), rms_rel=math.sqrt(sum(r * r for r in rel) / len(rel)),
                 max_abs_rel=max(abs(r) for r in rel), form="4term" if four else "3term")
    return (t0, tau, gamma, stats, tau_x) if four else (t0, tau, gamma, stats)


def refit_profile(profile: "OpProfile", four_term: bool = True) -> "OpProfile":
    """Refit every variant from the calibration points stored in profile.method['points']."""
    pts = profile.method.get("points") or []
    for v in profile.variants:
        fpts = []
        for m in pts:
            if v.name not in m["us"]:
                continue
            kt = m["a"] * -(-m["r"] // v.block_m)
            p = dict(k_tiles=kt, rows=m["a"] * m["r"], us=m["us"][v.name])
            if four_term:
                p["experts"] = m["a"]
            fpts.append(p)
        res = fit_variant(fpts)
        v.t0_us, v.tau_us, v.gamma_us, v.fit = round(res[0], 3), round(res[1], 5), round(res[2], 6), res[3]
        v.tau_extra_us = round(res[4], 5) if len(res) > 4 else None
    return profile


# =============================================================================
# Calibration routings: every active expert receives exactly r rows
# =============================================================================

def grid_topk(num_experts: int, num_topk: int, world: int, active_per_rank: int, rows_per_expert: int):
    """Deterministic (S, K) top-k table: `active_per_rank` experts on every rank, each hit exactly
    `rows_per_expert` times; each token's K experts are distinct and spread over all ranks.

    Returns (topk rows as Python lists, S).  Requires active_per_rank*world*rows % (K*world) == 0.
    """
    epr = num_experts // world
    assert 0 < active_per_rank <= epr
    order = [j * epr + i for i in range(active_per_rank) for j in range(world)]  # rank-interleaved
    a = len(order)
    assert a >= num_topk, "need at least K active experts"
    slots = a * rows_per_expert
    assert slots % (num_topk * world) == 0, "rows/active choice does not give S % world == 0"
    s = slots // num_topk
    seq = [order[i % a] for i in range(slots)]
    topk = [seq[t * num_topk:(t + 1) * num_topk] for t in range(s)]
    for row in topk:
        assert len(set(row)) == num_topk
    return topk, s


def grid_topk_comm(num_experts: int, num_topk: int, world: int, active_per_rank: int,
                   tokens_per_rank: int, k_remote: int):
    """Calibration routing with controlled communication: every token sends exactly `k_remote` of its
    K slots to other ranks (round-robin over them) and the rest to its own rank; every rank's
    `active_per_rank` experts receive (almost) equal row counts.  Per rank: rows = T*K,
    r_in = T*k_remote, u_in = T * #distinct remote ranks hit.  Returns (topk rows, S)."""
    epr = num_experts // world
    a, k, kr, t_r = int(active_per_rank), int(num_topk), int(k_remote), int(tokens_per_rank)
    assert 0 < a <= epr and 0 <= kr <= k and (world > 1 or kr == 0)
    assert k - kr <= a and (kr == 0 or -(-kr // max(1, world - 1)) <= a), "too few active experts"
    act = [[j * epr + i for i in range(a)] for j in range(world)]
    cur_local = [0] * world
    cur_remote = [0] * world
    topk = []
    for src in range(world):
        others = [d for d in range(world) if d != src]
        for t in range(t_r):
            row = []
            for _ in range(k - kr):
                row.append(act[src][cur_local[src] % a]); cur_local[src] += 1
            for i in range(kr):
                d = others[(t + i) % len(others)]
                row.append(act[d][cur_remote[d] % a]); cur_remote[d] += 1
            assert len(set(row)) == k, "duplicate expert in a row"
            topk.append(row)
    return topk, world * t_r


def fit_variant_features(points: Sequence[Dict[str, Any]], block_m: int, block_m2: Optional[int] = None,
                         tol: float = 1e-6) -> Dict[str, Any]:
    """Weighted least squares of the v3 cost form from calibration points {feat: <bottleneck-rank
    features>, us: float}.  Columns that are all zero or numerically collinear with earlier ones are
    dropped (their coefficient is 0 and they are reported in `dropped`)."""
    bm1 = int(block_m)
    bm2 = int(block_m2 or block_m)
    names = ["t0", "tau", "tau_x1", "tau_x2", "gamma", "pi", "psi"]

    def cols(f):
        e = float(f["experts"])
        return [1.0, e, _kt(f, bm1) - e, (_kt(f, bm2) - e) if bm2 != bm1 else 0.0, float(f["rows"]),
                float(f.get("r_in", 0)), float(f.get("u_in", 0))]

    xs = [cols(p["feat"]) for p in points]
    ys = [float(p["us"]) for p in points]
    w = [1.0 / max(y, 1e-6) for y in ys]
    # greedy Gram-Schmidt in the weighted space to keep a well-conditioned column subset
    keep, basis = [], []
    for c in range(len(names)):
        v = [xs[i][c] * w[i] for i in range(len(xs))]
        nv = math.sqrt(sum(x * x for x in v))
        if nv == 0.0:
            continue
        r = v[:]
        for b in basis:
            d = sum(x * y for x, y in zip(r, b))
            r = [x - d * y for x, y in zip(r, b)]
        nr = math.sqrt(sum(x * x for x in r))
        if nr <= tol * nv:
            continue
        keep.append(c)
        basis.append([x / nr for x in r])
    coef = dict.fromkeys(names, 0.0)
    sol = _wls([[x[c] for c in keep] for x in xs], ys)
    for c, s in zip(keep, sol):
        coef[names[c]] = s
    pred = [sum(coef[names[c]] * x[c] for c in range(len(names))) for x in xs]
    rel = [(a - b) / b for a, b in zip(pred, ys)]
    coef["dropped"] = [names[c] for c in range(len(names)) if c not in keep]
    coef["stats"] = dict(n=len(points), rms_rel=math.sqrt(sum(r * r for r in rel) / len(rel)),
                         max_abs_rel=max(abs(r) for r in rel), form="v3")
    return coef


def apply_fit(v: Variant, coef: Dict[str, Any]) -> Variant:
    v.t0_us, v.tau_us, v.gamma_us = round(coef["t0"], 3), round(coef["tau"], 5), round(coef["gamma"], 6)
    v.tau_extra_us = round(coef["tau_x1"], 5)
    v.tau_extra2_us = round(coef["tau_x2"], 5) if v.bm2() != int(v.block_m) else None
    v.pi_us, v.psi_us = round(coef["pi"], 7), round(coef["psi"], 7)
    v.fit = dict(coef["stats"], dropped=coef["dropped"])
    return v


def grid_topk_concentrated(num_experts: int, num_topk: int, world: int,
                           active_per_rank: int, tokens_per_rank: int):
    """Concentrated calibration routing: each token draws all K slots from 2 ranks
    (high duplicate remote slots dup_in = r_in - u_in)."""
    epr = num_experts // world
    a, k, t_r = int(active_per_rank), int(num_topk), int(tokens_per_rank)
    assert 0 < a <= epr
    if world == 1:
        return grid_topk_comm(num_experts, num_topk, world, a, t_r, 0)
    n0 = min(a, (k + 1) // 2)
    n1 = k - n0
    assert n1 <= a, "too few active experts for concentrated routing"
    act = [[j * epr + i for i in range(a)] for j in range(world)]
    cur = [0] * world
    topk = []
    for src in range(world):
        for t in range(t_r):
            r0 = (src + 1 + (t % (world - 1))) % world
            r1 = (r0 + 1) % world
            if r1 == src and world > 2:
                r1 = (r0 + 2) % world
            row = [act[r0][(cur[r0] + i) % a] for i in range(n0)]
            cur[r0] += n0
            row.extend(act[r1][(cur[r1] + i) % a] for i in range(n1))
            cur[r1] += n1
            assert len(set(row)) == k, "duplicate expert in a row"
            topk.append(row)
    return topk, world * t_r


def fit_variant_roofline(points: Sequence[Dict[str, Any]], block_m: int,
                         block_m2: Optional[int] = None, inv_p_min: float = 0.20,
                         gam_max: Optional[float] = None,
                         fixed_comm: Optional[Tuple[float, float, float]] = None) -> Dict[str, Any]:
    """Non-negative p-norm roofline fit on calibration points {feat, us}:
        T = t0 + (comp^p + comm^p)^(1/p) + hot * hot_rows,  inv_p = 1/p in [inv_p_min, 1.0]
        comp = tau * experts + tau_x1 * (k1 - experts) + tau_x2 * (k2 - experts)
        comm = gamma * rows + psi * u_in + dup * max(0, r_in - u_in)
    Uses multi-start coordinate search plus joint (tau_x1, gamma) moves to avoid local minima.
    """
    bm1 = int(block_m)
    bm2 = int(block_m2 or block_m)
    asym = bm2 != bm1
    xs = []
    for pt in points:
        f = pt["feat"]
        e = float(f["experts"])
        kx1 = float(max(0, _kt(f, bm1) - int(f["experts"])))
        kx2 = float(max(0, _kt(f, bm2) - int(f["experts"]))) if asym else 0.0
        rows = float(f["rows"])
        r_in = float(f.get("r_in", 0))
        u_in = float(f.get("u_in", 0))
        dup_in = max(0.0, r_in - u_in)
        hot = float(f.get("hot_rows", 0))
        xs.append((e, kx1, kx2, rows, u_in, dup_in, hot, float(pt["us"])))

    has_kx1 = any(x[1] > 0.0 for x in xs)
    has_kx2 = asym and any(x[2] > 0.0 for x in xs)
    has_u = any(x[4] > 0.0 for x in xs)
    has_dup = any(x[5] > 0.0 for x in xs)
    max_hot = max((x[6] for x in xs), default=0.0)
    conc_hi = max((x[6] / max(x[3], 1.0) for x in xs if x[3] >= 1024.0), default=0.0)
    conc_lo = min((x[6] / max(x[3], 1.0) for x in xs if x[3] >= 1024.0), default=1.0)
    has_hot = max_hot >= 2048.0 and (conc_hi - conc_lo) >= 0.25

    def pred_one(p, x):
        t0, tau, tx1, tx2, gam, psi, dup, inv_p, hot_c = p
        comp = tau * x[0] + tx1 * x[1] + tx2 * x[2]
        comm = gam * x[3] + psi * x[4] + dup * x[5]
        if inv_p >= 0.999 or comp <= 0.0 or comm <= 0.0:
            base = t0 + comp + comm
        elif inv_p <= 0.02:
            base = t0 + max(comp, comm)
        else:
            pwr = 1.0 / inv_p
            mx = max(comp, comm)
            base = t0 + mx * ((comp / mx) ** pwr + (comm / mx) ** pwr) ** inv_p
        return base + hot_c * x[6]

    def loss(p):
        s = 0.0
        for x in xs:
            err = (pred_one(p, x) - x[7]) / max(x[7], 1e-6)
            s += err * err
        return s

    min_y = min(x[7] for x in xs)
    max_e = max(1.0, max(x[0] for x in xs))
    max_rows_x = max(xs, key=lambda x: x[3])
    max_kx_x = max(xs, key=lambda x: x[1])
    gam_hi = max(1e-4, (max_rows_x[7] - min_y * 0.4) / max(1.0, max_rows_x[3]))
    if gam_max is not None:
        gam_hi = min(gam_hi, float(gam_max))
    tau0 = (min_y * 0.5) / max_e
    tx_hi = max(1e-3, (max_kx_x[7] - tau0 * max_kx_x[0] - min_y * 0.4) / max(1.0, max_kx_x[1]))

    active = [0, 1]
    if has_kx1:
        active.append(2)
    if has_kx2:
        active.append(3)
    if fixed_comm is None:
        active.append(4)
        if has_u:
            active.append(5)
        if has_dup:
            active.append(6)
    active.append(7)
    if has_hot:
        active.append(8)

    hot_init = min(0.005, gam_hi * 0.3) if has_hot else 0.0
    inits = []
    for inv_p0 in (1.0, 0.7, 0.45, max(inv_p_min, 0.25)):
        if fixed_comm is not None:
            g0, ps0, d0 = fixed_comm
            inits.append([min_y * 0.4, tau0, min(tau0, tx_hi) if has_kx1 else 0.0,
                          0.3 * tau0 if has_kx2 else 0.0, float(g0), float(ps0), float(d0), inv_p0, 0.0])
            if has_hot:
                inits.append([min_y * 0.4, tau0, min(tau0, tx_hi) if has_kx1 else 0.0,
                              0.3 * tau0 if has_kx2 else 0.0, float(g0), float(ps0), float(d0), inv_p0, hot_init])
        else:
            inits.append([min_y * 0.4, tau0, min(tau0, tx_hi) if has_kx1 else 0.0,
                          0.3 * tau0 if has_kx2 else 0.0, min(0.015, gam_hi * 0.3), 0.0, 0.0, inv_p0, 0.0])
            inits.append([min_y * 0.4, tau0, 0.5 * tau0 if has_kx1 else 0.0,
                          0.3 * tau0 if has_kx2 else 0.0, gam_hi * 0.7, 0.0, 0.0, inv_p0, 0.0])
            if has_hot:
                inits.append([min_y * 0.4, tau0, min(tau0, tx_hi) if has_kx1 else 0.0,
                              0.3 * tau0 if has_kx2 else 0.0, min(0.015, gam_hi * 0.3), 0.0, 0.0, inv_p0, hot_init])

    best_loss, best_p = 1e30, None
    for p0 in inits:
        p = p0[:]
        cur_loss = loss(p)
        for frac in (0.35, 0.14, 0.05, 0.018, 0.005):
            for _ in range(30):
                improved = False
                for idx in active:
                    floor_step = 1e-5 if idx in (4, 5, 6, 8) else (0.02 if idx == 7 else 1e-3)
                    delta = max(abs(p[idx]) * frac, floor_step)
                    for sgn in (-1.0, 1.0):
                        cand = p[:]
                        cand[idx] = max(0.0, cand[idx] + sgn * delta)
                        if idx == 4 and gam_max is not None:
                            cand[4] = min(float(gam_max), cand[4])
                        if idx == 7:
                            cand[7] = min(1.0, max(inv_p_min, cand[7]))
                        if idx == 2 and cand[2] > cand[1]:
                            continue
                        if idx == 1 and has_kx1 and cand[2] > cand[1]:
                            cand[2] = cand[1]
                        l = loss(cand)
                        if l < cur_loss:
                            cur_loss = l
                            p = cand
                            improved = True
                if has_kx1 and fixed_comm is None:
                    d_tx = max(p[2] * frac, 0.02)
                    d_gam = d_tx / bm1
                    for sgn in (-1.0, 1.0):
                        cand = p[:]
                        cand[2] = cand[2] + sgn * d_tx
                        cand[4] = cand[4] - sgn * d_gam
                        if 0.0 <= cand[2] <= cand[1] and cand[4] >= 0.0 and (gam_max is None or cand[4] <= float(gam_max)):
                            l = loss(cand)
                            if l < cur_loss:
                                cur_loss = l
                                p = cand
                                improved = True
                if has_hot and fixed_comm is None:
                    d_hot = max(p[8] * frac, 1e-4)
                    for sgn in (-1.0, 1.0):
                        cand = p[:]
                        cand[8] = cand[8] + sgn * d_hot
                        cand[4] = cand[4] - sgn * d_hot
                        if cand[8] >= 0.0 and cand[4] >= 0.0 and (gam_max is None or cand[4] <= float(gam_max)):
                            l = loss(cand)
                            if l < cur_loss:
                                cur_loss = l
                                p = cand
                                improved = True
                if not improved:
                    break
        if cur_loss < best_loss:
            best_loss = cur_loss
            best_p = p

    names = ["t0", "tau", "tau_x1", "tau_x2", "gamma", "psi", "dup", "inv_p", "hot"]
    dropped = [names[i] for i in range(len(names)) if i not in active]
    pred = [pred_one(best_p, x) for x in xs]
    rel = [(a - x[7]) / max(x[7], 1e-6) for a, x in zip(pred, xs)]
    return dict(
        t0=best_p[0], tau=best_p[1], tau_x1=best_p[2], tau_x2=best_p[3],
        gamma=best_p[4], pi=0.0, psi=best_p[5], dup=best_p[6], inv_p=best_p[7],
        hot=best_p[8],
        dropped=dropped,
        stats=dict(n=len(xs), rms_rel=math.sqrt(sum(r * r for r in rel) / len(rel)),
                   max_abs_rel=max(abs(r) for r in rel), form="roofline_pnorm"),
    )


def fit_roofline_group(variants: Sequence[Variant], meas: Sequence[Dict[str, Any]],
                       inv_p_min: float = 0.20) -> None:
    """Fit all variants jointly: derive a physical gamma cap from large-BM variants, then pool
    (gamma, psi, dup) across bm >= 128 variants sharing the same comm config and refit bm >= 64."""
    def comm_key(env: Dict[str, str]) -> Tuple[Tuple[str, str], ...]:
        return tuple(sorted((k, v) for k, v in env.items() if not k.startswith("WEAVE_GEMM")))

    def pts_for(name: str) -> List[Dict[str, Any]]:
        return [dict(feat=m["feat"], us=m["us"][name]) for m in meas]

    large_gams = []
    for v in variants:
        if int(v.block_m) >= 192:
            large_gams.append(fit_variant_roofline(pts_for(v.name), v.block_m, v.bm2(),
                                                   inv_p_min=inv_p_min)["gamma"])
    gam_cap = 1.35 * max(large_gams) if large_gams else None

    def has_gemm_cfg(env: Dict[str, str]) -> bool:
        return any(k.startswith("WEAVE_GEMM") for k in env)

    first: Dict[str, Dict[str, Any]] = {}
    by_ck: Dict[Tuple[Tuple[str, str], ...], List[Dict[str, Any]]] = {}
    for v in variants:
        coef = fit_variant_roofline(pts_for(v.name), v.block_m, v.bm2(),
                                    inv_p_min=inv_p_min, gam_max=gam_cap)
        first[v.name] = coef
        if int(v.block_m) >= 128 and has_gemm_cfg(v.env):
            by_ck.setdefault(comm_key(v.env), []).append(coef)

    shared_comm: Dict[Tuple[Tuple[str, str], ...], Tuple[float, float, float]] = {}
    for ck, lst in by_ck.items():
        if len(lst) < 2:
            continue
        mid = len(lst) // 2
        shared_comm[ck] = (
            sorted(c["gamma"] for c in lst)[mid],
            sorted(c["psi"] for c in lst)[mid],
            sorted(c["dup"] for c in lst)[mid],
        )

    for v in variants:
        ck = comm_key(v.env)
        if ck in shared_comm and int(v.block_m) >= 64 and has_gemm_cfg(v.env):
            coef = fit_variant_roofline(pts_for(v.name), v.block_m, v.bm2(),
                                        inv_p_min=inv_p_min, fixed_comm=shared_comm[ck])
        else:
            coef = first[v.name]
        apply_fit_roofline(v, coef)


def apply_fit_roofline(v: Variant, coef: Dict[str, Any]) -> Variant:
    v.t0_us = round(coef["t0"], 3)
    v.tau_us = round(coef["tau"], 5)
    v.tau_extra_us = round(coef["tau_x1"], 5)
    v.tau_extra2_us = round(coef["tau_x2"], 5) if v.bm2() != int(v.block_m) else None
    v.gamma_us = round(coef["gamma"], 6)
    v.pi_us = round(coef.get("pi", 0.0), 7)
    v.psi_us = round(coef.get("psi", 0.0), 7)
    v.dup_us = round(coef.get("dup", 0.0), 7)
    v.overlap_inv_p = round(coef.get("inv_p", 1.0), 4)
    v.hot_us = round(coef.get("hot", 0.0), 7)
    v.fit = dict(coef["stats"], dropped=coef.get("dropped", []))
    return v


# =============================================================================
# Profile files
# =============================================================================

def default_dir() -> Path:
    d = os.environ.get("WEAVE_COSTMODEL_DIR")
    return Path(d).expanduser() if d else Path.home() / ".deep_gemm" / "weave_costmodel"


def model_key(e: int, k: int, h: int, i: int, shared: int, mma: str) -> str:
    return f"E{int(e)}_K{int(k)}_H{int(h)}_I{int(i)}_S{int(shared)}_{mma}"


def op_profile_path(hw_id: str, e: int, k: int, h: int, i: int, shared: int, mma: str) -> Path:
    f = os.environ.get("WEAVE_COSTMODEL_FILE")
    if f:
        return Path(f).expanduser()
    return default_dir() / f"op__{hw_id}__{model_key(e, k, h, i, shared, mma)}.json"


def hw_profile_path(hw_id: str) -> Path:
    return default_dir() / f"hw__{hw_id}.json"


def save_json(doc: Dict[str, Any], path: os.PathLike) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return p


def load_op_profile(path: os.PathLike) -> OpProfile:
    return OpProfile.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def load_hw_profile(path: os.PathLike) -> HwProfile:
    return HwProfile.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
