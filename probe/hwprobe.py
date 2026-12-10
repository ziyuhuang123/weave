"""L0 hardware probing and the measured Weave hardware-profile schema.

Two documents, both produced by the read-only V0 asset ``fc06e8fc`` and shipped under
``probe/profiles/``:

``hw__<hw_id>.json``
    Microbenchmark facts: streaming bandwidth, per-warp register-pull curve, the
    all-to-all ingress/egress curves versus (SMs, warps), peer/flag latency and the real
    L2 capacity.  Everything here is a direct measurement, never a fit.

``hwmodel__<hw_id>__<precision>__<ver>.json``
    The fitted Scheme-B constants (``b_mem``, ``t0``, ``alpha_wave``, ``rho0``,
    ``kappa_l2``, ``s_sm``, ``t_hoff``, ``b_combine``, comm/tc efficiency tables) plus the
    provenance flags ``per_expert_tau`` / ``additive_reload``.

``reduce()`` is the offline half of the V0 probe (``weave_moe/mega/hwprobe.py``): it turns
the raw JSONL rows of ``hwprobe/mb.cu`` into the ``hw__*`` document.  ``probe_hardware()``
runs that binary when one is supplied; with no binary it fails closed instead of inventing
numbers.
"""
from __future__ import annotations

import json
import math
import re
import statistics
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

PROFILE_DIR = Path(__file__).resolve().parent / "profiles"
HW_SCHEMA = "weave_costmodel_hw/v1"
HW_MODEL_SCHEMA = "weave_costmodel_hwmodel/v1"
ARCH_BY_PREFIX = {"sm103": "sm103", "sm90": "sm90", "gfx942": "gfx942"}
FAMILY_BY_ARCH = {"sm103": "blackwell", "sm90": "hopper", "gfx942": "cdna3"}
# V0 sb_amd.L2_BYTES fallback for machines whose L0 document predates l2_bytes.
L2_BYTES_BY_FAMILY = {"cdna3": 256 << 20, "blackwell": 126 << 20, "hopper": 50 << 20}
TESTS = ("hbm", "stream", "hbm_write", "launch", "gridsync", "copy",
         "lat", "flag", "p2p_read", "p2p_write", "a2a_read", "a2a_write", "xsync")


def _fail(message: str) -> None:
    raise ValueError(message)


def _num(value: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{name} must be a number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or not lo <= out <= hi:
        _fail(f"{name}={out!r} outside physical range [{lo}, {hi}]")
    return out


def _arch_of(hw_id: str) -> str:
    prefix = str(hw_id).split("_", 1)[0]
    if prefix not in ARCH_BY_PREFIX:
        _fail(f"cannot derive arch from hw_id={hw_id!r}")
    return ARCH_BY_PREFIX[prefix]


def _ep_of(hw_id: str) -> int:
    match = re.search(r"_ep(\d+)$", str(hw_id))
    return int(match.group(1)) if match else 1


@dataclass(frozen=True)
class HwProfile:
    """The direct-measurement half of one machine (schema ``weave_costmodel_hw/v1``)."""
    hw_id: str
    family: str
    num_sms: int
    b_hbm_gbps: float
    b_copy_gbps: float
    l_peer_us: float
    l_flag_us: float
    b_w_gbps: Dict[str, float]
    b_in_gbps: Dict[str, List[List[float]]]
    b_out_gbps: Dict[str, List[List[float]]]
    source: Dict[str, Any] = field(default_factory=dict)
    b_stream_gbps: float = 0.0
    b_write_gbps: float = 0.0
    t_launch_us: float = 0.0
    t_gridsync_us: float = 0.0
    t_xsync_us: float = 0.0
    l2_bytes: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.hw_id, str) or not self.hw_id:
            _fail("hw_id must be a non-empty string")
        if not isinstance(self.num_sms, int) or self.num_sms <= 0:
            _fail("num_sms must be a positive integer")
        _num(self.b_hbm_gbps, "b_hbm_gbps", 1e-9, 1e6)
        for name, curve in (("b_in_gbps", self.b_in_gbps), ("b_out_gbps", self.b_out_gbps)):
            if not isinstance(curve, Mapping) or not curve:
                _fail(f"{name} must map warps -> [[sms, GB/s], ...]")
            for warps, points in curve.items():
                if not str(warps).isdigit():
                    _fail(f"{name} key {warps!r} is not a warp count")
                if not isinstance(points, Sequence) or len(points) < 2:
                    _fail(f"{name}[{warps}] needs at least two [sms, GB/s] points")
                xs = [float(p[0]) for p in points]
                if any(b <= a for a, b in zip(xs, xs[1:])):
                    _fail(f"{name}[{warps}] SMs must be strictly increasing")
        if not isinstance(self.l2_bytes, int) or self.l2_bytes < 0:
            _fail("l2_bytes must be a non-negative integer")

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
        for key in keys:
            if key <= inflight_bytes:
                best = self.b_w_gbps[str(key)]
        return best

    def dispatch_active_sms(self, warps: int, frac: float = 0.95) -> int:
        """Smallest D whose all-to-all ingress reaches ``frac`` of its peak (0 = all SMs)."""
        pts = sorted(int(a) for a, _ in self.b_in_gbps[str(warps)] if int(a) <= self.num_sms)
        peak = max((self.b_in(d, warps) for d in pts), default=self.b_in(self.num_sms, warps))
        for d in pts:
            if self.b_in(d, warps) >= frac * peak:
                return 0 if d >= self.num_sms else d
        return 0

    def reg_pull_bytes(self, warps: int, row_bytes: int = 0,
                       legal: Sequence[int] = (512, 1024, 1536, 2048, 2560, 3072, 3584, 4096)) -> int:
        """Smallest pull chunk q with SMs * warps * b_w(q) >= B_in(SMs, warps)."""
        cands = sorted(q for q in legal if row_bytes <= 0 or row_bytes % q == 0)
        if not cands:
            return 0
        need = self.b_in(self.num_sms, warps)
        for q in cands:
            if self.num_sms * warps * self.b_w(q) >= need:
                return q
        return 0

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "HwProfile":
        if raw.get("schema") != HW_SCHEMA:
            _fail(f"not a {HW_SCHEMA} document")
        required = ("hw_id", "family", "num_sms", "b_hbm_gbps", "b_copy_gbps",
                    "l_peer_us", "l_flag_us", "b_w_gbps", "b_in_gbps", "b_out_gbps")
        missing = [k for k in required if k not in raw]
        if missing:
            _fail("missing hardware field(s): " + ", ".join(missing))
        return cls(
            hw_id=str(raw["hw_id"]), family=str(raw["family"]),
            num_sms=int(raw["num_sms"]), b_hbm_gbps=float(raw["b_hbm_gbps"]),
            b_copy_gbps=float(raw["b_copy_gbps"]), l_peer_us=float(raw["l_peer_us"]),
            l_flag_us=float(raw["l_flag_us"]),
            b_w_gbps={str(k): float(v) for k, v in raw["b_w_gbps"].items()},
            b_in_gbps={str(k): [[float(p[0]), float(p[1])] for p in v]
                       for k, v in raw["b_in_gbps"].items()},
            b_out_gbps={str(k): [[float(p[0]), float(p[1])] for p in v]
                        for k, v in raw["b_out_gbps"].items()},
            source=dict(raw.get("source") or {}),
            b_stream_gbps=float(raw.get("b_stream_gbps", 0.0)),
            b_write_gbps=float(raw.get("b_write_gbps", 0.0)),
            t_launch_us=float(raw.get("t_launch_us", 0.0)),
            t_gridsync_us=float(raw.get("t_gridsync_us", 0.0)),
            t_xsync_us=float(raw.get("t_xsync_us", 0.0)),
            l2_bytes=int(raw.get("l2_bytes", 0)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": HW_SCHEMA, "hw_id": self.hw_id, "family": self.family,
            "num_sms": self.num_sms, "b_hbm_gbps": self.b_hbm_gbps,
            "b_copy_gbps": self.b_copy_gbps, "l_peer_us": self.l_peer_us,
            "l_flag_us": self.l_flag_us, "b_w_gbps": self.b_w_gbps,
            "b_in_gbps": self.b_in_gbps, "b_out_gbps": self.b_out_gbps,
            "source": self.source, "b_stream_gbps": self.b_stream_gbps,
            "b_write_gbps": self.b_write_gbps, "t_launch_us": self.t_launch_us,
            "t_gridsync_us": self.t_gridsync_us, "t_xsync_us": self.t_xsync_us,
            "l2_bytes": self.l2_bytes,
        }


@dataclass(frozen=True)
class HwModelParams:
    """The fitted Scheme-B constants of one (machine, precision)."""
    hw_id: str
    precision: str
    family: str
    num_sms: int
    b_mem: float
    b_epi: float
    t_hoff: float
    t0: float
    p_peak: float
    cluster_size: int
    alpha_wave: float
    l2_bytes: int
    rho0: float
    kappa_l2: float
    s_sm: float
    c_cont: float
    b_combine: float
    comm_in_eff: Dict[str, float]
    comm_out_eff: Dict[str, float]
    tc_dw_eff: Dict[str, float]
    hot_straggler: float
    epi_hidden: bool
    per_expert_tau: bool
    additive_reload: bool
    v_head_tokens_per_round: int = 0
    variants: Tuple[Dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.num_sms, int) or self.num_sms <= 0:
            _fail("num_sms must be a positive integer")
        for name in ("b_mem", "b_epi", "t0", "p_peak"):
            _num(getattr(self, name), name, 1e-9, 1e7)
        _num(self.alpha_wave, "alpha_wave", 0.0, 1.0)
        _num(self.rho0, "rho0", 0.0, 1.0)
        _num(self.kappa_l2, "kappa_l2", 0.0, 1e12)
        _num(self.s_sm, "s_sm", 0.0, 1.0)
        _num(self.c_cont, "c_cont", 0.0, 0.5)
        if self.cluster_size < 1:
            _fail("cluster_size must be >= 1")
        if not self.comm_in_eff or not self.comm_out_eff or not self.tc_dw_eff:
            _fail("efficiency tables must not be empty")

    @staticmethod
    def _eff_for(table: Mapping[str, float], warps: int) -> float:
        if str(warps) in table:
            return float(table[str(warps)])
        key = min(table, key=lambda s: abs(int(s) - int(warps)))
        return float(table[key])

    def in_eff(self, warps: int) -> float:
        return self._eff_for(self.comm_in_eff, warps)

    def out_eff(self, warps: int) -> float:
        return self._eff_for(self.comm_out_eff, warps)

    def tc_eff(self, warps: int) -> float:
        return self._eff_for(self.tc_dw_eff, warps)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "HwModelParams":
        if raw.get("schema") != HW_MODEL_SCHEMA:
            _fail(f"not a {HW_MODEL_SCHEMA} document")
        required = ("hw_id", "precision", "family", "num_sms", "b_mem", "b_epi", "t_hoff")
        missing = [k for k in required if k not in raw]
        if missing:
            _fail("missing hwmodel field(s): " + ", ".join(missing))
        sb = dict(raw.get("sb_params") or {})
        family = str(raw["family"])

        def pick(name: str, default: Any, *aliases: str) -> Any:
            for key in (name, *aliases):
                for source in (raw, sb):
                    if source.get(key) is not None:
                        return source[key]
            return default

        def table(name: str, sb_key: str) -> Dict[str, float]:
            value = raw.get(name)
            if isinstance(value, Mapping) and value:
                return {str(k): float(v) for k, v in value.items()}
            return {"4": float(sb.get(sb_key, 1.0))}

        return cls(
            hw_id=str(raw["hw_id"]), precision=str(raw["precision"]),
            family=family, num_sms=int(raw["num_sms"]),
            b_mem=float(raw["b_mem"]), b_epi=float(raw["b_epi"]),
            t_hoff=float(raw["t_hoff"]), t0=float(pick("t0", 0.0, "t0_us")),
            p_peak=float(raw.get("p_peak", 1500.0)),
            cluster_size=int(pick("cluster_size", 1 if family == "cdna3" else 2)),
            alpha_wave=float(pick("alpha_wave", 1.0)),
            l2_bytes=int(raw.get("l2_bytes", 0)),
            rho0=float(pick("rho0", 1.0, "rho_0")),
            kappa_l2=float(pick("kappa_l2", 1.0)),
            s_sm=float(pick("s_sm", 0.0)),
            c_cont=float(pick("c_cont", 0.25)),
            b_combine=float(pick("b_combine", 0.0)),
            comm_in_eff=table("comm_in_eff", "b_in_eff"),
            comm_out_eff=table("comm_out_eff", "b_out_eff"),
            tc_dw_eff=table("tc_dw_eff", "tc_dw_eff"),
            hot_straggler=float(pick("hot_straggler", 0.0)),
            epi_hidden=bool(raw.get("epi_hidden", False)),
            per_expert_tau=bool(raw.get("per_expert_tau", False)),
            additive_reload=bool(raw.get("additive_reload", False)),
            v_head_tokens_per_round=int(raw.get("v_head_tokens_per_round", 0)),
            variants=tuple(raw.get("variants") or ()),
        )


@dataclass(frozen=True)
class HardwareProfile:
    """One machine: measurement (hw) + fitted constants (hwmodel)."""
    hw: HwProfile
    model: HwModelParams

    def __post_init__(self) -> None:
        if self.hw.hw_id != self.model.hw_id:
            _fail(f"hw_id mismatch: {self.hw.hw_id!r} vs {self.model.hw_id!r}")
        if self.hw.num_sms != self.model.num_sms:
            _fail("num_sms mismatch between hw and hwmodel documents")
        if self.model.l2_bytes and self.hw.l2_bytes and self.model.l2_bytes != self.hw.l2_bytes:
            _fail("l2_bytes mismatch between hw and hwmodel documents")

    @property
    def arch(self) -> str:
        return _arch_of(self.hw.hw_id)

    @property
    def ep(self) -> int:
        return _ep_of(self.hw.hw_id)

    @property
    def l2_bytes(self) -> int:
        return (self.model.l2_bytes or self.hw.l2_bytes
                or L2_BYTES_BY_FAMILY[self.model.family])

    @property
    def b_combine(self) -> float:
        return self.model.b_combine if self.model.b_combine > 0 else self.model.b_mem


def discover_profiles(directory: Optional[Path] = None) -> Tuple[Path, ...]:
    root = Path(directory) if directory is not None else PROFILE_DIR
    files = tuple(sorted(root.glob("hw__*.json")))
    if not files:
        raise FileNotFoundError(f"no hw__*.json profiles under {root}")
    return files


def _model_for(hw_path: Path) -> Path:
    hw_id = hw_path.stem[len("hw__"):]
    hits = sorted(hw_path.parent.glob(f"hwmodel__{hw_id}__*.json"))
    if not hits:
        raise FileNotFoundError(f"no hwmodel profile beside {hw_path}")
    return hits[0]


def load_profile(path: str | Path, model_path: str | Path | None = None) -> HardwareProfile:
    hw_path = Path(path)
    hw = HwProfile.from_dict(json.loads(hw_path.read_text(encoding="utf-8")))
    model = HwModelParams.from_dict(
        json.loads(Path(model_path or _model_for(hw_path)).read_text(encoding="utf-8")))
    return HardwareProfile(hw, model)


def load_profile_by_hw(hw_id: str, directory: Optional[Path] = None) -> HardwareProfile:
    root = Path(directory) if directory is not None else PROFILE_DIR
    path = root / f"hw__{hw_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"no hardware profile {path}")
    return load_profile(path)


def available_profiles(directory: Optional[Path] = None) -> Dict[str, str]:
    """arch -> canonical hw_id (lowest EP rank, which is the V0 default) on disk."""
    grouped: Dict[str, List[str]] = {}
    for path in discover_profiles(directory):
        hw_id = path.stem[len("hw__"):]
        if not sorted(path.parent.glob(f"hwmodel__{hw_id}__*.json")):
            continue
        grouped.setdefault(_arch_of(hw_id), []).append(hw_id)
    return {arch: min(ids, key=lambda x: (_ep_of(x), x))
            for arch, ids in sorted(grouped.items())}


def _measurement(row: Mapping[str, Any]) -> bool:
    return "skipped" not in row


def reduce_rows(rows: Sequence[Mapping[str, Any]], hw_id: str, family: str) -> HwProfile:
    """Reduce raw ``hwprobe/mb.cu`` JSONL rows into the ``hw__*`` document."""
    info = next(r for r in rows if r.get("test") == "info")
    nsm = int(info["nsm"])
    hbm = max(r["GBps"] for r in rows
              if r.get("test") == "hbm_read" and r["nsm"] <= nsm and _measurement(r))
    copies = [r["GBps_rd_plus_wr"] for r in rows
              if r.get("test") == "copy" and r.get("fan") == 1 and _measurement(r)]
    lat = [r["ns_per_hop_second_pass"] for r in rows
           if r.get("test") == "lat" and r.get("target") == "peer"
           and r.get("chain") == "l2_warm" and _measurement(r)]
    flags = [r["one_way_ns"] for r in rows
             if r.get("test") == "flag" and _measurement(r)]
    bw_acc: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        if (r.get("test") == "p2p_read" and r.get("nsm") == 32 and r.get("wps") == 1
                and r.get("footprint_MB", 1e9) < 100 and _measurement(r)):
            bw_acc[str(r["inflight_B_per_warp"])].append(r["GBps"] / 32.0)
    b_w = {k: round(statistics.mean(v), 4) for k, v in bw_acc.items()}

    def curve(test: str) -> Dict[str, List[List[float]]]:
        acc: Dict[Tuple[int, int, int], List[float]] = defaultdict(list)
        for r in rows:
            if r.get("test") == test and r.get("nsm", nsm + 1) <= nsm and _measurement(r):
                acc[(r["wps"], r["nsm"], r.get("U", 0))].append(r["GBps"])
        best: Dict[int, Dict[int, float]] = defaultdict(dict)
        for (w, n, _u), values in acc.items():
            best[w][n] = max(best[w].get(n, 0.0), statistics.mean(values))
        return {str(w): [[n, round(g, 2)] for n, g in sorted(d.items())]
                for w, d in sorted(best.items())}

    def max_bw(test: str) -> float:
        vals = [r["GBps"] for r in rows
                if r.get("test") == test and r.get("nsm", nsm + 1) <= nsm and _measurement(r)]
        return round(max(vals), 2) if vals else 0.0

    def med(key: str, test: str) -> float:
        vals = [r[key] for r in rows if r.get("test") == test and _measurement(r)]
        return round(statistics.median(vals), 4) if vals else 0.0

    return HwProfile(
        hw_id=hw_id, family=family, num_sms=nsm, b_hbm_gbps=round(hbm, 2),
        b_copy_gbps=round(max(copies), 2) if copies else 0.0,
        l_peer_us=round(statistics.median(lat) / 1e3, 4) if lat else 0.0,
        l_flag_us=round(statistics.median(flags) / 1e3, 4) if flags else 0.0,
        b_w_gbps=b_w, b_in_gbps=curve("a2a_read"), b_out_gbps=curve("a2a_write"),
        source={"device": str(info.get("name", "")), "cc": info.get("cc", ""),
                "ndev": int(info.get("ndev", 1)),
                "tool": str(info.get("tool", "hwprobe/mb.cu"))},
        b_stream_gbps=max_bw("stream"), b_write_gbps=max_bw("hbm_write"),
        t_launch_us=med("back_to_back_us", "launch"),
        t_gridsync_us=med("us_per_round", "gridsync"),
        t_xsync_us=med("us_per_round", "xsync"),
        l2_bytes=int(info.get("l2_bytes", 0)),
    )


def probe_hardware(binary: str | Path, hw_id: str, family: str,
                   tests: Sequence[str] = TESTS, timeout: int = 600) -> HwProfile:
    """Run an ``hwprobe/mb.cu`` build through every test and reduce its raw rows."""
    exe = Path(binary)
    if not exe.is_file():
        raise FileNotFoundError(f"no hwprobe microbenchmark at {exe}")
    rows: List[Dict[str, Any]] = []
    for test in tests:
        proc = subprocess.run([str(exe), test], capture_output=True, text=True,
                              timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError(f"mb {test} failed: {proc.stderr[-2000:]}")
        rows.extend(json.loads(line) for line in proc.stdout.splitlines()
                    if line.startswith("{"))
    return reduce_rows(rows, hw_id, family)