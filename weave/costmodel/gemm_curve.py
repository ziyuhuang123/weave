"""Robust per-expert GEMM curves: Theil-Sen slope + PAVA monotone LUT to m=512."""
from __future__ import annotations

import bisect
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

M_CAP = 512


@dataclass(frozen=True)
class CurveFit:
    block_m: int
    tau_lut_us: tuple[float, ...]
    slope_us_per_row: float
    intercept_us: float
    n_samples: int

    def tau(self, rows: int) -> float:
        return self.tau_lut_us[max(1, min(M_CAP, int(rows)))]

    def tiles(self, rows: int) -> int:
        return (max(1, int(rows)) + self.block_m - 1) // self.block_m


def theil_sen_slope(points: Iterable[tuple[float, float]]) -> float:
    """Median of all pairwise slopes; immune to one drifting intercept."""
    pts = [(float(x), float(y)) for x, y in points]
    if any(not (math.isfinite(x) and math.isfinite(y)) or x <= 0 for x, y in pts):
        raise ValueError("Theil-Sen points need finite x>0 and finite y")
    slopes = [(pts[j][1] - pts[i][1]) / (pts[j][0] - pts[i][0])
              for i in range(len(pts)) for j in range(i + 1, len(pts))
              if pts[j][0] > pts[i][0]]
    if not slopes:
        raise ValueError("Theil-Sen needs at least two distinct m values")
    return float(statistics.median(slopes))


def pava(values: Sequence[float]) -> list[float]:
    """Pool adjacent violators: least-squares non-decreasing fit, equal weights."""
    blocks: list[list[float]] = []
    for value in values:
        blocks.append([float(value), 1.0])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            last_sum, last_w = blocks.pop()
            blocks[-1][0] += last_sum
            blocks[-1][1] += last_w
    out: list[float] = []
    for total, weight in blocks:
        out.extend([total / weight] * int(weight))
    return out


def _median_by_rows(samples: Iterable[tuple[int, float]]) -> list[tuple[int, float]]:
    groups: dict[int, list[float]] = defaultdict(list)
    for rows, us in samples:
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
            raise ValueError(f"sample rows must be positive integers, got {rows!r}")
        if not math.isfinite(us):
            raise ValueError(f"non-finite sample time for m={rows}")
        groups[rows].append(float(us))
    if not groups:
        raise ValueError("no samples to fit")
    return sorted((m, statistics.median(vals)) for m, vals in groups.items())


def _interp(xs: Sequence[int], ys: Sequence[float], x: int) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    hi = bisect.bisect_left(xs, x)
    if xs[hi] == x:
        return ys[hi]
    lo = hi - 1
    span = xs[hi] - xs[lo]
    weight = (x - xs[lo]) / span
    return ys[lo] + weight * (ys[hi] - ys[lo])


def fit_curve(samples: Iterable[tuple[int, float]], block_m: int) -> CurveFit:
    """Fit one blockM independently; no global bucket ever shadows another blockM."""
    if block_m <= 0:
        raise ValueError(f"block_m must be positive, got {block_m}")
    points = _median_by_rows(samples)
    if len(points) < 2:
        constant = max(0.0, points[0][1])
        lut = (constant,) * (M_CAP + 1)
        return CurveFit(block_m, lut, 0.0, constant, 1)
    slope = theil_sen_slope(points)
    intercept = statistics.median(y - slope * x for x, y in points)
    residuals = [y - (intercept + slope * x) for x, y in points]
    center = statistics.median(residuals)
    mad = statistics.median(abs(r - center) for r in residuals)
    scale = mad if mad > 0.0 else max(1e-3, 1e-3 * abs(intercept))
    limit = 5.0 * scale
    residuals = [max(center - limit, min(center + limit, r)) for r in residuals]
    xs = [x for x, _ in points]
    raw = [max(0.0, intercept + slope * m + _interp(xs, residuals, m))
           for m in range(M_CAP + 1)]
    raw[0] = raw[1]
    fitted = pava(raw[1:])
    lut = (fitted[0], *fitted)
    return CurveFit(block_m, lut, slope, intercept, len(points))


def fit_curves(samples_by_bm: Mapping[int, Sequence[tuple[int, float]]]) -> dict[int, CurveFit]:
    """Fit every legal blockM on its own; never mask one height with another."""
    if not samples_by_bm:
        raise ValueError("fit_curves needs at least one blockM")
    return {int(bm): fit_curve(samples, int(bm)) for bm, samples in samples_by_bm.items()}