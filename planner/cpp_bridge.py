"""ctypes bridge to the zero-heap C++ timeline engine, plus its Python reference.

``python_reference`` is the production Python path (``costmodel.stage1_terms`` +
``stage2_terms``), so the 448-case parity test compares the compiled engine against the
model the planner actually ships rather than against a second, drifting copy.
"""
from __future__ import annotations

import ctypes
import dataclasses
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from .costmodel import Routing, eval_timeline

CSRC = Path(__file__).resolve().parent / "csrc"
ABI_VERSION = 1
FLAG_PER_EXPERT = 1 << 0
FLAG_ADDITIVE_RELOAD = 1 << 1
MAX_ROWS = 512
TIMELINE_FIELDS = ("predicted_us", "t_gemm", "t_wave", "t_reload", "t_wpass", "t_act",
                   "t_epi", "t_scat", "t_pull", "t_head", "t_mid", "t_tail",
                   "q_wave", "f_wave", "rho_l2", "tau_us")
TAIL_FIELDS = ("tiles", "bm_eff")


@dataclass(frozen=True)
class TimelineParams:
    """Python mirror of ``WeaveTimelineParamsC`` (same field order, same types)."""
    hist: Tuple[int, ...]
    bm: int
    tau_lut: Tuple[float, ...]
    n1: int
    n2: int
    clusters: int
    alpha_wave: float
    rho0: float
    kappa_l2_bytes: float
    wbytes: float
    wpass_us: float
    act_per_row: float
    flags: int
    t0: float
    c_cont: float
    phi: float
    epi_per_row: float
    scat_per_row: float
    pull_per_row: float
    head_per_row: float
    tail_per_row: float
    tail_hot: float
    hoff: float
    m_first_cap: float
    owner_comm: int
    dedup: int
    r_in: int
    u_in: int

    def __post_init__(self) -> None:
        if not 1 <= len(self.hist) <= 512:
            raise ValueError("hist must have 1..512 experts")
        if self.bm <= 0 or self.clusters <= 0:
            raise ValueError("bm and clusters must be positive")
        if not self.tau_lut:
            raise ValueError("tau_lut must not be empty")
        if any(m < 0 for m in self.hist):
            raise ValueError("hist entries must be non-negative")

    @property
    def rows_total(self) -> int:
        return sum(self.hist)

    @property
    def n_active(self) -> int:
        return sum(1 for m in self.hist if m > 0)

    @property
    def hot_rows(self) -> int:
        return max(self.hist) if self.hist else 0

    def coeffs(self) -> Dict[str, Any]:
        """The coefficient dict the production Stage-1/Stage-2 functions consume."""
        return dict(bm=int(self.bm), lut=[float(x) for x in self.tau_lut],
                    n1=int(self.n1), n2=int(self.n2), clusters=int(self.clusters),
                    alpha_wave=float(self.alpha_wave), rho0=float(self.rho0),
                    kappa_l2_bytes=float(self.kappa_l2_bytes), wbytes=float(self.wbytes),
                    wpass_us=float(self.wpass_us), act_per_row=float(self.act_per_row),
                    per_expert=bool(self.flags & FLAG_PER_EXPERT),
                    additive_reload=bool(self.flags & FLAG_ADDITIVE_RELOAD),
                    t0=float(self.t0), c_cont=float(self.c_cont), phi=float(self.phi),
                    epi_per_row=float(self.epi_per_row), scat_per_row=float(self.scat_per_row),
                    pull_per_row=float(self.pull_per_row),
                    head_per_row=float(self.head_per_row),
                    tail_per_row=float(self.tail_per_row), tail_hot=float(self.tail_hot),
                    hoff=float(self.hoff), m_first_cap=float(self.m_first_cap),
                    owner_comm=float(self.owner_comm), dedup=float(self.dedup))

    def routing(self) -> Routing:
        return Routing(hist=tuple(int(m) for m in self.hist), r_in=int(self.r_in),
                       u_in=int(self.u_in), n_act=self.n_active,
                       rows=self.rows_total, hot=self.hot_rows)


def python_reference(params: TimelineParams) -> Dict[str, Any]:
    """The exact Python twin: production Stage 1 + Stage 2 with the same coefficients."""
    terms = eval_timeline(params.coeffs(), params.routing())
    out = {name: float(terms[name]) for name in TIMELINE_FIELDS}
    out["tiles"] = int(terms["tiles"])
    out["bm_eff"] = int(terms["bm_eff"])
    return out


class _ParamsC(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_int),
        ("hist", ctypes.c_void_p),
        ("n_experts", ctypes.c_int),
        ("rows_total", ctypes.c_int),
        ("n_active", ctypes.c_int),
        ("hot_rows", ctypes.c_int),
        ("bm", ctypes.c_int),
        ("tau_lut", ctypes.c_void_p),
        ("tau_len", ctypes.c_int),
        ("n1", ctypes.c_int),
        ("n2", ctypes.c_int),
        ("clusters", ctypes.c_int),
        ("alpha_wave", ctypes.c_double),
        ("rho0", ctypes.c_double),
        ("kappa_l2_bytes", ctypes.c_double),
        ("wbytes", ctypes.c_double),
        ("wpass_us", ctypes.c_double),
        ("act_per_row", ctypes.c_double),
        ("flags", ctypes.c_uint),
        ("t0", ctypes.c_double),
        ("c_cont", ctypes.c_double),
        ("phi", ctypes.c_double),
        ("epi_per_row", ctypes.c_double),
        ("scat_per_row", ctypes.c_double),
        ("pull_per_row", ctypes.c_double),
        ("head_per_row", ctypes.c_double),
        ("tail_per_row", ctypes.c_double),
        ("tail_hot", ctypes.c_double),
        ("hoff", ctypes.c_double),
        ("m_first_cap", ctypes.c_double),
        ("owner_comm", ctypes.c_int),
        ("dedup", ctypes.c_int),
        ("r_in", ctypes.c_longlong),
        ("u_in", ctypes.c_longlong),
    ]


class _TimelineC(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in TIMELINE_FIELDS] + [
        ("tiles", ctypes.c_longlong),
        ("bm_eff", ctypes.c_int),
    ]


class CostModelBridge:
    """Compiled C++ engine.  ``build`` is cached by g++'s own output file."""

    def __init__(self, library: str | Path):
        self.library = str(library)
        self.lib = ctypes.CDLL(self.library)
        self.lib.weave_eval_timeline_c.argtypes = [ctypes.POINTER(_ParamsC)]
        self.lib.weave_eval_timeline_c.restype = _TimelineC
        self.lib.weave_extract_hist.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                                                ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        self.lib.weave_extract_hist.restype = ctypes.c_int

    @classmethod
    def build(cls, csrc: str | Path | None = None,
              out_dir: str | Path | None = None) -> "CostModelBridge":
        root = Path(csrc) if csrc is not None else CSRC
        out = Path(out_dir or tempfile.mkdtemp(prefix="weave_capi_")) / "libweave_costmodel.so"
        command = ["g++", "-O2", "-ffp-contract=off", "-std=c++17", "-shared", "-fPIC",
                   "-I", str(root), str(root / "costmodel_capi.cpp"), "-o", str(out)]
        proc = subprocess.run(command, text=True, encoding="utf-8", errors="replace",
                              capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(f"C++ engine build failed:\n{proc.stdout}{proc.stderr}")
        return cls(out)

    def eval(self, params: TimelineParams) -> Dict[str, Any]:
        hist = (ctypes.c_int * len(params.hist))(*params.hist)
        lut = (ctypes.c_double * len(params.tau_lut))(*params.tau_lut)
        native = _ParamsC(
            abi_version=ABI_VERSION, hist=ctypes.cast(hist, ctypes.c_void_p),
            n_experts=len(params.hist), rows_total=params.rows_total,
            n_active=params.n_active, hot_rows=params.hot_rows, bm=int(params.bm),
            tau_lut=ctypes.cast(lut, ctypes.c_void_p), tau_len=len(params.tau_lut),
            n1=int(params.n1), n2=int(params.n2), clusters=int(params.clusters),
            alpha_wave=params.alpha_wave, rho0=params.rho0,
            kappa_l2_bytes=params.kappa_l2_bytes, wbytes=params.wbytes,
            wpass_us=params.wpass_us, act_per_row=params.act_per_row,
            flags=int(params.flags), t0=params.t0, c_cont=params.c_cont, phi=params.phi,
            epi_per_row=params.epi_per_row, scat_per_row=params.scat_per_row,
            pull_per_row=params.pull_per_row, head_per_row=params.head_per_row,
            tail_per_row=params.tail_per_row, tail_hot=params.tail_hot, hoff=params.hoff,
            m_first_cap=params.m_first_cap, owner_comm=int(params.owner_comm),
            dedup=int(params.dedup), r_in=int(params.r_in), u_in=int(params.u_in))
        out = self.lib.weave_eval_timeline_c(ctypes.byref(native))
        return {name: float(getattr(out, name)) for name in TIMELINE_FIELDS} | {
            "tiles": int(out.tiles), "bm_eff": int(out.bm_eff)}

    def extract_hist(self, expert_ids: Sequence[int], n_experts: int) -> Tuple[List[int], int]:
        ids = (ctypes.c_int * len(expert_ids))(*expert_ids)
        hist = (ctypes.c_int * n_experts)()
        total = self.lib.weave_extract_hist(ids, len(expert_ids), n_experts, hist)
        if total < 0:
            raise ValueError("invalid expert ids or expert count")
        return [hist[i] for i in range(n_experts)], total


def python_extract_hist(expert_ids: Sequence[int], n_experts: int) -> Tuple[List[int], int]:
    if not 0 < n_experts <= MAX_ROWS:
        raise ValueError("invalid expert count")
    hist = [0] * n_experts
    for expert in expert_ids:
        if not 0 <= expert < n_experts:
            raise ValueError("invalid expert id")
        hist[expert] += 1
    return hist, len(expert_ids)