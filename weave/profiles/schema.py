"""Strict, platform-neutral hardware profile schema for Weave V1."""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from typing import Any, Mapping

from ..costmodel.gemm_curve import pava

ARCHES = {"sm103", "sm90", "gfx942"}
M_CAP = 512


def _fail(message: str) -> None:
    raise ValueError(message)


def _number(value: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{name} must be a number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or not lo <= out <= hi:
        _fail(f"{name}={out!r} outside physical range [{lo}, {hi}]")
    return out


def _expand_anchors(bm: int, anchors: Any) -> tuple[float, ...]:
    if not isinstance(anchors, list) or len(anchors) < 2:
        _fail(f"tau[{bm}].anchors need at least two [m, us] pairs")
    if any(not isinstance(pair, (list, tuple)) or len(pair) != 2 for pair in anchors):
        _fail(f"tau[{bm}].anchors must contain [m, us] pairs")
    xs = [pair[0] for pair in anchors]
    if any(not isinstance(pair[0], int) or isinstance(pair[0], bool) or pair[0] < 1
           for pair in anchors) or any(b <= a for a, b in zip(xs, xs[1:])):
        _fail(f"tau[{bm}].anchors m values must be strictly increasing positive integers")
    ys = [_number(pair[1], f"tau[{bm}].anchors[{i}]", 0.0, 1e6)
          for i, pair in enumerate(anchors)]
    raw = []
    for m in range(1, M_CAP + 1):
        if m <= xs[0]: value = ys[0]
        elif m >= xs[-1]: value = ys[-1]
        else:
            hi = bisect.bisect_left(xs, m); lo = hi - 1
            value = ys[lo] + (m - xs[lo]) / (xs[hi] - xs[lo]) * (ys[hi] - ys[lo])
        raw.append(value)
    fitted = [round(v, 6) for v in pava(raw)]
    return (fitted[0], *fitted)


def _expand_curve(bm: int, spec: Any) -> tuple[float, ...]:
    if isinstance(spec, Mapping) and "anchors" in spec:
        lut = _expand_anchors(bm, spec["anchors"])
    elif isinstance(spec, Mapping):
        base = _number(spec.get("base_us"), f"tau[{bm}].base_us", 0.0, 1e6)
        per_row = _number(spec.get("per_row_us"), f"tau[{bm}].per_row_us", 0.0, 1e3)
        cap = int(spec.get("cap_m", bm))
        if not 1 <= cap <= M_CAP:
            _fail(f"tau[{bm}].cap_m={cap} outside [1, {M_CAP}]")
        lut = tuple(base + per_row * min(m, cap) for m in range(M_CAP + 1))
    elif isinstance(spec, (list, tuple)):
        if len(spec) != M_CAP + 1:
            _fail(f"tau[{bm}] explicit LUT must have {M_CAP + 1} entries, got {len(spec)}")
        lut = tuple(_number(v, f"tau[{bm}][{i}]", 0.0, 1e6) for i, v in enumerate(spec))
    else:
        _fail(f"tau[{bm}] must be a curve object or a {M_CAP + 1}-entry list")
    if any(b < a for a, b in zip(lut, lut[1:])):
        _fail(f"tau[{bm}] LUT is not monotone non-decreasing")
    return lut


@dataclass(frozen=True)
class HardwareProfile:
    hw_id: str
    arch: str
    num_sms_or_cus: int
    ep: int
    mma: str
    b_mem_gbps: float
    b_combine_gbps: float
    t0_us: float
    alpha_wave: float
    rho0: float
    kappa_l2: float
    s_sm: float
    l2_bytes: int
    tau_lut_by_bm: dict[int, tuple[float, ...]]
    amd_wave_buckets: dict[int, float] = field(default_factory=dict)
    cu_out_eff: float = 1.0
    source_path: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.hw_id, str) or not self.hw_id:
            _fail("hw_id must be a non-empty string")
        if self.arch not in ARCHES:
            _fail(f"arch={self.arch!r} not in {sorted(ARCHES)}")
        if not isinstance(self.num_sms_or_cus, int) or self.num_sms_or_cus <= 0:
            _fail("num_sms_or_cus must be a positive integer")
        if not isinstance(self.ep, int) or self.ep < 1:
            _fail("ep must be a positive integer")
        if not isinstance(self.mma, str) or not self.mma:
            _fail("mma must be a non-empty string")
        _number(self.b_mem_gbps, "b_mem_gbps", 1e-9, 1e6)
        _number(self.b_combine_gbps, "b_combine_gbps", 1e-9, 1e6)
        _number(self.t0_us, "t0_us", 0.0, 1e6)
        _number(self.alpha_wave, "alpha_wave", 0.0, 1.0)
        _number(self.rho0, "rho0", 0.0, 1.0)
        _number(self.kappa_l2, "kappa_l2", 0.0, 1e12)
        _number(self.s_sm, "s_sm", 0.0, 1.0)
        if not isinstance(self.l2_bytes, int) or self.l2_bytes < 0:
            _fail("l2_bytes must be a non-negative integer")
        _number(self.cu_out_eff, "cu_out_eff", 1e-9, 1.0)
        if not self.tau_lut_by_bm:
            _fail("tau_lut_by_bm must not be empty")
        for bm, lut in self.tau_lut_by_bm.items():
            if not isinstance(bm, int) or bm <= 0:
                _fail(f"invalid block_m key {bm!r}")
            if len(lut) != M_CAP + 1:
                _fail(f"tau_lut_by_bm[{bm}] must have {M_CAP + 1} entries")
        if self.arch == "gfx942":
            keys = sorted(self.amd_wave_buckets)
            if keys != [16, 32, 64, 128, 256]:
                _fail(f"gfx942 amd_wave_buckets keys must be 16/32/64/128/256, got {keys}")
            vals = [self.amd_wave_buckets[k] for k in keys]
            if any(not 0.0 < v <= 1.0 for v in vals) or any(b <= a for a, b in zip(vals, vals[1:])):
                _fail("amd_wave_buckets must be strictly increasing in (0, 1]")
        elif self.amd_wave_buckets:
            _fail("amd_wave_buckets only apply to gfx942")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], source_path: str = "") -> "HardwareProfile":
        required = ("hw_id", "arch", "num_sms_or_cus", "ep", "mma", "b_mem_gbps",
                    "b_combine_gbps", "t0_us", "alpha_wave", "rho0", "kappa_l2",
                    "s_sm", "l2_bytes", "tau_lut_by_bm")
        missing = [k for k in required if k not in raw]
        if missing:
            _fail(f"missing required field(s): {', '.join(missing)}")
        curves = {int(bm): _expand_curve(int(bm), spec)
                  for bm, spec in raw["tau_lut_by_bm"].items()}
        buckets = {int(k): float(v) for k, v in (raw.get("amd_wave_buckets") or {}).items()}
        return cls(
            hw_id=str(raw["hw_id"]), arch=str(raw["arch"]),
            num_sms_or_cus=int(raw["num_sms_or_cus"]), ep=int(raw["ep"]),
            mma=str(raw["mma"]), b_mem_gbps=float(raw["b_mem_gbps"]),
            b_combine_gbps=float(raw["b_combine_gbps"]), t0_us=float(raw["t0_us"]),
            alpha_wave=float(raw["alpha_wave"]), rho0=float(raw["rho0"]),
            kappa_l2=float(raw["kappa_l2"]), s_sm=float(raw["s_sm"]),
            l2_bytes=int(raw["l2_bytes"]), tau_lut_by_bm=curves,
            amd_wave_buckets=buckets, cu_out_eff=float(raw.get("cu_out_eff", 1.0)),
            source_path=source_path,
        )

    def tau_lut(self, block_m: int) -> tuple[float, ...]:
        if block_m not in self.tau_lut_by_bm:
            raise KeyError(f"{self.hw_id} has no tau curve for block_m={block_m}")
        return self.tau_lut_by_bm[block_m]

    def tau(self, block_m: int, rows: int) -> float:
        return self.tau_lut(block_m)[max(1, min(M_CAP, int(rows)))]

    @property
    def block_ms(self) -> tuple[int, ...]:
        return tuple(sorted(self.tau_lut_by_bm))