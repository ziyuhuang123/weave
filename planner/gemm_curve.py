"""Scheme-B GEMM time curve plus the Route-A first-principles fallback.

Two -- and only two -- sources for the per-task-wave GEMM time ``tau`` of a config:

* **Scheme B** (``scheme_b_measured``): the elapsed microseconds measured by
  ``probe/gemm_probe.py`` on this platform for this ``(H, I, precision)`` and this exact
  ``cfg = (BM, BN, BK, MAIN_STAGES, EPI_M, EPI_STAGES)``, shipped as
  ``probe/profiles/gemm__<hw_id>__<H>_<I>_<precision>.json``.
* **Route A** (``route_a_first_principles``): ONE hardware peak, the measured ``B_mem``,
  Little's Law on the mainloop stage ring, the UMMA M-atom fill fraction and the
  ``EPI_STAGES`` serialization.  There is deliberately no third source and no fitted
  per-``BLOCK_M`` throughput table.

The per-m LUT is extracted with the Theil-Sen median pairwise slope over distinct wave
counts (immune to a shared probe launch floor) followed by Pool-Adjacent-Violators
isotonicity inside the single-tile region.  Unlike the V0 256-entry LUT this one is
supported to ``m=512``, so a B300 expert with more than 256 rows is priced exactly instead
of being truncated at the 256-row bucket.
"""
from __future__ import annotations

import bisect
import json
import math
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCHEMA = "weave_gemm_probe/v1"
PROFILE_DIR = Path(__file__).resolve().parents[1] / "probe" / "profiles"
M_CAP = 512
BLOCK_N = 128
CLUSTER_SIZE = 2
CLUSTER_N = BLOCK_N * CLUSTER_SIZE
UMMA_M_PER_SM = 128
L_HBM_NS = 600.0
_EP_SUFFIX = re.compile(r"_ep\d+$")


def task_counts(hidden: int, inter: int) -> Tuple[int, int]:
    """(N1, N2): scheduler tasks per BM-row pool block for GEMM1 (N=2I) and GEMM2 (N=H)."""
    return ((2 * int(inter) + CLUSTER_N - 1) // CLUSTER_N,
            (int(hidden) + CLUSTER_N - 1) // CLUSTER_N)


def wave_penalty(j: float, clusters: int, alpha_wave: float) -> Tuple[float, float]:
    """``Q_wave = C*ceil(J/C)/J`` and ``f_wave = 1 + alpha_wave*(Q_wave - 1)``."""
    if j <= 0.0 or clusters <= 0:
        return 1.0, 1.0
    waves = math.ceil(j / clusters)
    q = clusters * waves / j
    return q, 1.0 + alpha_wave * (q - 1.0)


def cfg_key(cfg: Mapping[str, Any]) -> str:
    return ":".join(str(int(cfg[k])) for k in
                    ("BM", "BN", "BK", "MAIN_STAGES", "EPI_M", "EPI_STAGES"))


def cfg_key_partial(cfg: Mapping[str, Any]) -> str:
    return ":".join(str(int(cfg[k])) for k in ("BM", "BN", "BK", "EPI_M", "EPI_STAGES"))


def route_a_tau_us(hidden: int, inter: int, cfg: Mapping[str, Any], num_sms: int,
                   p_peak_tflops: float, b_mem_gbps: float, b_epi_gbps: float,
                   b_w: float, b_a: float, b_o: float,
                   l_hbm_ns: float = L_HBM_NS) -> Dict[str, float]:
    """One P_peak + measured B_mem + Little's Law + the UMMA M-atom fill fraction."""
    bm = max(1, int(cfg["BM"]))
    bk = max(1, int(cfg["BK"]))
    stages = max(1, int(cfg["MAIN_STAGES"]))
    epi_stages = max(1, int(cfg.get("EPI_STAGES", 2)))
    atom = UMMA_M_PER_SM * CLUSTER_SIZE
    util = bm / (math.ceil(bm / atom) * atom)
    clusters = max(1, num_sms // CLUSTER_SIZE)
    p_cluster = p_peak_tflops * 1e12 * CLUSTER_SIZE / max(1, num_sms)
    n1, n2 = task_counts(hidden, inter)
    k_avg = (n1 * float(int(hidden)) + n2 * float(int(inter))) / max(1, n1 + n2)
    f_task = bm * CLUSTER_N * 2.0 * k_avg
    t_tc = f_task / max(1e-9, p_cluster * util) * 1e6
    s_stage = CLUSTER_N * bk * b_w + bm * bk * b_a
    b_little = num_sms * stages * s_stage / (l_hbm_ns * 1e-9) / 1e9
    b_eff = min(b_mem_gbps, b_little) if b_little > 0 else b_mem_gbps
    bytes_task = CLUSTER_N * k_avg * b_w + bm * k_avg * b_a
    t_mem = bytes_task / max(1e-9, b_eff * 1e9) * 1e6
    tau = max(t_tc, t_mem)
    epi_serial = 0.0
    if epi_stages == 1:
        epi_serial = bm * CLUSTER_N * b_o / max(1e-9, b_epi_gbps * 1e9) * 1e6
        tau += epi_serial
    return dict(tau_us=tau, t_tc_us=t_tc, t_mem_us=t_mem, util=util,
                b_eff_gbps=b_eff, epi_serial_us=epi_serial, clusters=clusters)


def _interp_lut(points: Sequence[Tuple[int, float]], cap: int = M_CAP) -> List[float]:
    """Piecewise-linear LUT 1..cap, held flat outside the measured range."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    out: List[float] = []
    for m in range(1, cap + 1):
        if m <= xs[0]:
            out.append(ys[0])
        elif m >= xs[-1]:
            out.append(ys[-1])
        else:
            hi = bisect.bisect_left(xs, m)
            if xs[hi] == m:
                out.append(ys[hi])
            else:
                lo = hi - 1
                span = xs[hi] - xs[lo]
                w = (m - xs[lo]) / span if span > 0 else 0.0
                out.append(ys[lo] + w * (ys[hi] - ys[lo]))
    return out


def pava(values: Sequence[float]) -> List[float]:
    """Pool adjacent violators: least-squares non-decreasing fit, equal weights."""
    blocks: List[List[float]] = []
    for value in values:
        blocks.append([float(value), 1.0])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            total, weight = blocks.pop()
            blocks[-1][0] += total
            blocks[-1][1] += weight
    out: List[float] = []
    for total, weight in blocks:
        out.extend([total / weight] * int(weight))
    return out


def theil_sen_slope(points: Sequence[Tuple[float, float]]) -> float:
    """Median of all pairwise slopes; immune to one drifting intercept."""
    pts = [(float(x), float(y)) for x, y in points]
    if any(not (math.isfinite(x) and math.isfinite(y)) or x <= 0 for x, y in pts):
        raise ValueError("Theil-Sen points need finite x>0 and finite y")
    slopes = [(pts[j][1] - pts[i][1]) / (pts[j][0] - pts[i][0])
              for i in range(len(pts)) for j in range(i + 1, len(pts))
              if pts[j][0] > pts[i][0]]
    if not slopes:
        raise ValueError("Theil-Sen needs at least two distinct x values")
    return float(statistics.median(slopes))


@dataclass(frozen=True)
class CurveFit:
    """One blockM's robust curve, usable up to ``M_CAP`` rows per expert."""
    block_m: int
    tau_lut_us: Tuple[float, ...]
    slope_us_per_row: float
    intercept_us: float
    n_samples: int

    def tau(self, rows: int) -> float:
        return self.tau_lut_us[max(1, min(M_CAP, int(rows))) - 1]

    def tiles(self, rows: int) -> int:
        return (max(1, int(rows)) + self.block_m - 1) // self.block_m


def fit_curve(samples: Sequence[Tuple[int, float]], block_m: int) -> CurveFit:
    """Fit one blockM on its own; no other tile height can shadow it."""
    if block_m <= 0:
        raise ValueError(f"block_m must be positive, got {block_m}")
    groups: Dict[int, List[float]] = {}
    for rows, us in samples:
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
            raise ValueError(f"sample rows must be positive integers, got {rows!r}")
        if not math.isfinite(us):
            raise ValueError(f"non-finite sample time for m={rows}")
        groups.setdefault(rows, []).append(float(us))
    if not groups:
        raise ValueError("no samples to fit")
    points = sorted((m, statistics.median(v)) for m, v in groups.items())
    if len(points) < 2:
        lut = (max(0.0, points[0][1]),) * M_CAP
        return CurveFit(block_m, lut, 0.0, points[0][1], 1)
    slope = theil_sen_slope(points)
    intercept = statistics.median(y - slope * x for x, y in points)
    raw = [max(0.0, intercept + slope * m) for m in range(1, M_CAP + 1)]
    fitted = pava(raw)
    return CurveFit(block_m, tuple(fitted), slope, intercept, len(points))


@dataclass
class TauEntry:
    tau_us: float
    source: str
    cfg: Dict[str, Any] = field(default_factory=dict)
    detail: Dict[str, Any] = field(default_factory=dict)


def curve_path(hw_id: str, hidden: int, inter: int, precision: str,
               directory: Optional[Path] = None) -> Path:
    root = Path(directory) if directory is not None else PROFILE_DIR
    exact = root / f"gemm__{hw_id}__{int(hidden)}_{int(inter)}_{precision}.json"
    if exact.is_file():
        return exact
    base = _EP_SUFFIX.sub("", str(hw_id))
    if base != hw_id:
        free = root / f"gemm__{base}__{int(hidden)}_{int(inter)}_{precision}.json"
        if free.is_file():
            return free
        hits = sorted(root.glob(f"gemm__{base}_ep*__{int(hidden)}_{int(inter)}_{precision}.json"))
        if hits:
            return hits[0]
    return exact


class GemmCurve:
    """The measured Scheme-B curve of one ``(hw_id, H, I, precision)``."""

    def __init__(self, doc: Mapping[str, Any]):
        if doc.get("schema") != SCHEMA:
            raise ValueError(f"not a {SCHEMA} document")
        self.doc = dict(doc)
        self.hw_id = str(doc["hw_id"])
        self.H = int(doc["H"])
        self.I = int(doc["I"])
        self.precision = str(doc["precision"])
        self.num_sms = int(doc["num_sms"])
        self.clusters = int(doc.get("clusters", self.num_sms // CLUSTER_SIZE))
        self.l2_bytes = int(doc.get("l2_bytes", 0))
        self.by_name: Dict[str, Dict[str, Any]] = dict(doc.get("curves") or {})
        self.by_cfg: Dict[str, Dict[str, Any]] = {}
        self.by_partial: Dict[str, Dict[str, Any]] = {}
        fixed = [(name, entry) for name, entry in self.by_name.items()
                 if not entry.get("shape_adaptive_bm") and name != "compiled_default"]
        adaptive = [(name, entry) for name, entry in self.by_name.items()
                    if entry.get("shape_adaptive_bm") or name == "compiled_default"]
        for group in (fixed, adaptive):
            for name, entry in group:
                cfg = entry.get("cfg") or {}
                if not cfg:
                    continue
                self.by_cfg.setdefault(cfg_key(cfg), entry)
                if group is fixed:
                    self.by_partial.setdefault(cfg_key_partial(cfg), entry)

    @staticmethod
    def load(hw_id: str, hidden: int, inter: int, precision: str,
             directory: Optional[Path] = None) -> Optional["GemmCurve"]:
        path = curve_path(hw_id, hidden, inter, precision, directory)
        if not path.is_file():
            return None
        try:
            return GemmCurve(json.loads(path.read_text(encoding="utf-8")))
        except (ValueError, KeyError, json.JSONDecodeError):
            return None

    @staticmethod
    def route_a(hw_id: str, hidden: int, inter: int, precision: str,
                num_sms: int, l2_bytes: int) -> "GemmCurve":
        return GemmCurve(dict(schema=SCHEMA, hw_id=hw_id, H=int(hidden), I=int(inter),
                              precision=precision, num_sms=int(num_sms),
                              clusters=int(num_sms) // CLUSTER_SIZE, l2_bytes=int(l2_bytes),
                              curves={}))

    @staticmethod
    def _lut_from_points(pts: Sequence[Mapping[str, Any]], bm: int) -> Optional[List[float]]:
        """Theil-Sen slope per m + PAVA in the single-tile region, extended to m=512."""
        by_m: Dict[int, List[Tuple[float, float]]] = {}
        for point in pts:
            waves = float(point.get("waves", 0.0) or 0.0)
            us = float(point.get("us", 0.0) or 0.0)
            if waves > 0.0 and us > 0.0:
                by_m.setdefault(int(point["m"]), []).append((waves, us))
        if not by_m:
            return None
        t0s: List[float] = []
        slopes: Dict[int, float] = {}
        for m, wu in sorted(by_m.items()):
            by_w: Dict[float, List[float]] = {}
            for waves, us in wu:
                by_w.setdefault(waves, []).append(us)
            wus = sorted((w, statistics.median(us)) for w, us in by_w.items())
            pairs = [(wus[j][1] - wus[i][1]) / (wus[j][0] - wus[i][0])
                     for i in range(len(wus)) for j in range(i + 1, len(wus))
                     if (wus[j][0] - wus[i][0]) >= 4.0 and wus[j][1] > wus[i][1]]
            if pairs:
                slope = statistics.median(pairs)
                slopes[m] = slope
                t0s.append(statistics.median([u - slope * w for w, u in wus]))
        t0 = max(15.0, min(65.0, statistics.median(t0s) if t0s else 40.0))
        for m, wu in sorted(by_m.items()):
            if m not in slopes:
                vals = [(u - t0) / w for w, u in wu if u > t0]
                if vals:
                    slopes[m] = statistics.median(vals)
        if not slopes:
            return None
        small = sorted(m for m in slopes if m <= bm)
        if len(small) >= 2:
            blocks = [[slopes[m], 1] for m in small]
            i = 0
            while i < len(blocks) - 1:
                if blocks[i][0] > blocks[i + 1][0]:
                    weight = blocks[i][1] + blocks[i + 1][1]
                    avg = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / weight
                    blocks[i] = [avg, weight]
                    blocks.pop(i + 1)
                    if i > 0:
                        i -= 1
                else:
                    i += 1
            idx = 0
            for value, count in blocks:
                for _ in range(count):
                    slopes[small[idx]] = value
                    idx += 1
        ms = sorted(slopes)
        return _interp_lut([(m, slopes[m]) for m in ms])

    def tau_lut(self, cfg: Mapping[str, Any]) -> Optional[List[float]]:
        """Measured per-task-wave time indexed by per-expert valid rows, m = 1..512."""
        entry = self.by_cfg.get(cfg_key(cfg)) or self.by_partial.get(cfg_key_partial(cfg))
        if entry is None:
            return None
        bm = int(cfg["BM"])
        pts = entry.get("points")
        if pts:
            lut = self._lut_from_points(pts, bm)
            if lut is not None:
                return lut
        by_m = entry.get("tau_by_m") or {}
        if not by_m:
            return None
        full = float(entry.get("tau_task_us") or 0.0)
        ms = sorted(int(k) for k in by_m)
        vals = [float(by_m[str(m)]) for m in ms]
        lut: List[float] = []
        for m in range(1, M_CAP + 1):
            if m > bm and full > 0.0:
                lut.append(full)
            elif m <= ms[0]:
                lut.append(vals[0])
            elif m >= ms[-1]:
                lut.append(vals[-1])
            else:
                hi = bisect.bisect_left(ms, m)
                if ms[hi] == m:
                    lut.append(vals[hi])
                else:
                    lo = hi - 1
                    span = ms[hi] - ms[lo]
                    w = (m - ms[lo]) / span if span > 0 else 0.0
                    lut.append(vals[lo] + w * (vals[hi] - vals[lo]))
        return lut

    def fixed_bm_tau_lut(self, bm: int) -> Optional[List[float]]:
        """Measured LUT of the matching fixed-BM body; the adaptive default never shadows it."""
        for name, entry in self.by_name.items():
            if entry.get("shape_adaptive_bm") or name == "compiled_default":
                continue
            cfg = entry.get("cfg") or {}
            if (int(cfg.get("BM", -1)) == int(bm) and int(cfg.get("BK", 128)) == 128
                    and int(cfg.get("EPI_STAGES", 2)) == 2):
                return self.tau_lut(cfg)
        return None

    def host_bm_tau(self, bm: int) -> Optional[float]:
        """Measured tau of the host's own adaptive default at tile height ``bm``."""
        entry = self.by_name.get("compiled_default")
        if not entry:
            return None
        row = (entry.get("tau_by_bm") or {}).get(str(int(bm)))
        if row and float(row.get("tau_task_us") or 0.0) > 0.0:
            return float(row["tau_task_us"])
        return None

    def tau(self, cfg: Mapping[str, Any], *, p_peak_tflops: float, b_mem_gbps: float,
            b_epi_gbps: float, b_w: float, b_a: float, b_o: float) -> TauEntry:
        entry = self.by_cfg.get(cfg_key(cfg)) or self.by_partial.get(cfg_key_partial(cfg))
        if entry is not None and float(entry.get("tau_task_us") or 0.0) > 0.0:
            return TauEntry(float(entry["tau_task_us"]), "scheme_b_measured", dict(cfg),
                            dict(floor_us=entry.get("floor_us", 0.0),
                                 rms_rel=entry.get("rms_rel", 0.0),
                                 n_points=entry.get("n_points", 0)))
        detail = route_a_tau_us(self.H, self.I, cfg, self.num_sms, p_peak_tflops,
                                b_mem_gbps, b_epi_gbps, b_w, b_a, b_o)
        return TauEntry(detail["tau_us"], "route_a_first_principles", dict(cfg), detail)

    def coverage(self, cfgs: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
        hit = [name for name, cfg in cfgs.items() if cfg_key(cfg) in self.by_cfg]
        return dict(n_configs=len(cfgs), n_measured=len(hit),
                    measured=sorted(hit), route_a=sorted(set(cfgs) - set(hit)))