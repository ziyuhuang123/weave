"""ctypes bridge to the zero-heap C++ cost model, plus its exact Python twin."""
from __future__ import annotations

import ctypes
import subprocess
import tempfile
from pathlib import Path

CSRC = Path(__file__).resolve().parents[2] / "csrc"
MAX_ROWS = 512
FIELDS = ("total_us", "dispatch_us", "gemm_us", "scatter_us", "combine_us")


class WeaveCostC(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in FIELDS]


class CostModelBridge:
    def __init__(self, library: str | Path):
        self.library = str(library)
        self.lib = ctypes.CDLL(self.library)
        int_p = ctypes.POINTER(ctypes.c_int)
        double_p = ctypes.POINTER(ctypes.c_double)
        self.lib.weave_compute_costs.argtypes = [
            int_p, ctypes.c_int, ctypes.c_int, double_p, ctypes.c_double,
            ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_longlong, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]
        self.lib.weave_compute_costs.restype = WeaveCostC
        self.lib.weave_extract_hist.argtypes = [int_p, ctypes.c_int, ctypes.c_int, int_p]
        self.lib.weave_extract_hist.restype = ctypes.c_int

    @classmethod
    def build(cls, csrc: str | Path | None = None, out_dir: str | Path | None = None) -> "CostModelBridge":
        root = Path(csrc) if csrc is not None else CSRC
        out = Path(out_dir or tempfile.mkdtemp(prefix="weave_capi_")) / "libweave_costmodel.so"
        cmd = ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I", str(root),
               str(root / "weave" / "costmodel_capi.cpp"), "-o", str(out)]
        proc = subprocess.run(cmd, text=True, encoding="utf-8", errors="replace", capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(f"g++ shared library build failed:\n{proc.stderr}")
        return cls(out)

    def compute(self, hist: list[int], block_m: int, tau_lut: list[float],
                shape_scale: float, alpha_wave: float, parallel_units: int,
                b_mem_gbps: float, b_combine_gbps: float, t0_us: float,
                dispatch_rows: int, hidden: float, token_bytes_in: float,
                token_bytes_out: float, comp_eff: float, ep: int = 2,
                inter: float = 0.0, l2_bytes: float = 0.0,
                rho0: float = 0.0, kappa_l2: float = 0.0) -> dict[str, float]:
        if len(tau_lut) != MAX_ROWS + 1:
            raise ValueError("tau_lut must have 513 entries")
        if not 0 < len(hist) <= MAX_ROWS:
            raise ValueError("hist must have 1..512 entries")
        hist_c = (ctypes.c_int * len(hist))(*hist)
        tau_c = (ctypes.c_double * len(tau_lut))(*tau_lut)
        result = self.lib.weave_compute_costs(
            hist_c, len(hist), int(block_m), tau_c, float(shape_scale), float(alpha_wave),
            int(parallel_units), float(b_mem_gbps), float(b_combine_gbps), float(t0_us),
            int(dispatch_rows), float(hidden), float(token_bytes_in), float(token_bytes_out),
            float(comp_eff), int(ep), float(inter), float(l2_bytes), float(rho0), float(kappa_l2))
        return {name: getattr(result, name) for name in FIELDS}

    def extract_hist(self, expert_ids: list[int], n_experts: int) -> tuple[list[int], int]:
        ids = (ctypes.c_int * len(expert_ids))(*expert_ids)
        hist = (ctypes.c_int * n_experts)()
        total = self.lib.weave_extract_hist(ids, len(expert_ids), n_experts, hist)
        if total < 0:
            raise ValueError("invalid expert ids or expert count")
        return [hist[i] for i in range(n_experts)], total


def python_extract_hist(expert_ids: list[int], n_experts: int) -> tuple[list[int], int]:
    if not 0 < n_experts <= MAX_ROWS:
        raise ValueError("invalid expert count")
    hist = [0] * n_experts
    for expert in expert_ids:
        if not 0 <= expert < n_experts:
            raise ValueError("invalid expert id")
        hist[expert] += 1
    return hist, len(expert_ids)


def python_reference(hist: list[int], block_m: int, tau_lut: list[float],
                     shape_scale: float, alpha_wave: float, parallel_units: int,
                     b_mem_gbps: float, b_combine_gbps: float, t0_us: float,
                     dispatch_rows: int, hidden: float, token_bytes_in: float,
                     token_bytes_out: float, comp_eff: float, ep: int = 2,
                     inter: float = 0.0, l2_bytes: float = 0.0,
                     rho0: float = 0.0, kappa_l2: float = 0.0) -> dict[str, float]:
    """The exact Python twin: same operation order and IEEE double arithmetic as C++."""
    gemm_raw = 0.0
    tiles = 0
    rows_total = 0
    for rows in hist:
        if rows <= 0:
            continue
        rows_total += rows
        k = (rows + block_m - 1) // block_m
        tiles += k
        gemm_raw += float(k) * tau_lut[min(rows, MAX_ROWS)]
    wave = 1.0
    if tiles > 0:
        waves = (tiles + parallel_units - 1) // parallel_units
        wave = 1.0 + alpha_wave * ((parallel_units * waves) / tiles - 1.0)
    dispatch_bw = b_combine_gbps if ep > 1 else b_mem_gbps
    dispatch_us = (float(dispatch_rows) * hidden * token_bytes_in) / (dispatch_bw * 1e9) * 1e6
    out_bytes = float(rows_total) * hidden * token_bytes_out
    gemm_us = gemm_raw * shape_scale * wave / comp_eff
    if inter > 0.0:
        active = sum(1 for rows in hist if rows > 0)
        weight_bytes = 3.0 * hidden * inter * token_bytes_in
        wpass_us = weight_bytes / (b_mem_gbps * 1e9) * 1e6
        w_act = float(active) * weight_bytes
        denom = w_act + kappa_l2 * l2_bytes
        rho = rho0 * w_act / denom if l2_bytes > 0.0 and denom > 0.0 else 0.0
        extra = float(max(0, tiles - active))
        base_mem_us = (float(active) * wpass_us + float(rows_total) * (hidden + inter) *
                       token_bytes_in / (b_mem_gbps * 1e9) * 1e6)
        gemm_us = max(gemm_us + extra * rho * wpass_us, base_mem_us)
    scatter_us = out_bytes / (b_mem_gbps * 1e9) * 1e6
    combine_us = out_bytes / (b_combine_gbps * 1e9) * 1e6
    total_us = t0_us + dispatch_us + gemm_us + scatter_us + combine_us
    return {"total_us": total_us, "dispatch_us": dispatch_us, "gemm_us": gemm_us,
            "scatter_us": scatter_us, "combine_us": combine_us}