"""gfx942 host contract: WeavePlan packing, cost-model anchors, and hipcc fingerprint."""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from weave.costmodel.physical import PhysicalCostModel
from weave.jit.include_parser import parse_closure
from weave.plan import SCATTER_OWNER_CODES, WeavePlan
from weave.profiles.loader import load_profile

ROOT = Path(__file__).resolve().parents[2]
PROFILE_PATH = ROOT / "weave" / "profiles" / "data" / "mi308x_gfx942.json"
INCLUDE_DIR = Path(__file__).resolve().parent / "include"
ARCH = "gfx942"
ENTRY = "weave_gfx942_megakernel"
HEADER = "#include <weave/gfx942/megakernel_gfx942.hpp>\n"
WAVE_SPLIT_CODES = {"0-8": 0, "4-4": 1, "8-0": 2}
BLOCK_MS = (16, 32, 64, 128, 256)
HBM_ANCHOR = 4392.34
XGMI_ANCHOR = 289.2099573821204


def cost_model() -> PhysicalCostModel:
    profile = load_profile(PROFILE_PATH)
    if (profile.arch, profile.num_sms_or_cus, profile.mma) != (ARCH, 80, "fp8xfp8"):
        raise ValueError("gfx942 profile drifted from the unified EP8/EP16 contract")
    if (abs(profile.b_mem_gbps - HBM_ANCHOR) > 1e-9
            or abs(profile.b_combine_gbps - XGMI_ANCHOR) > 1e-6):
        raise ValueError("gfx942 HBM3/xGMI anchors drifted")
    return PhysicalCostModel(profile)

def wave_split(plan: WeavePlan) -> dict[str, int]:
    split = "4-4" if plan.warp_split == "auto" else plan.warp_split
    if split not in WAVE_SPLIT_CODES:
        raise ValueError(f"gfx942 supports 0-8/4-4/8-0, got {plan.warp_split!r}")
    code = WAVE_SPLIT_CODES[split]
    comm = (0, 4, 8)[code]
    return {"code": code, "comm_waves": comm, "compute_waves": 8 - comm,
            "comm_cus": 10 * comm, "compute_cus": 10 * (8 - comm)}

def block_m_for(m: int) -> int:
    for limit in BLOCK_MS:
        if m <= limit: return limit
    return BLOCK_MS[-1]

def formula_task_count(m_e: list[int]) -> int:
    if any(m < 0 for m in m_e):
        raise ValueError("expert row counts must be non-negative")
    return sum(0 if m == 0 else (m + block_m_for(m) - 1) // block_m_for(m) for m in m_e)

def plan_header(plan: WeavePlan, *, ep: int, n_experts: int, n_tokens: int, hidden: int,
                inter: int, ring_slots: int, g: int = 16, v_head: int = 0,
                scheduler_mode: int = 0) -> dict[str, int]:
    if (ep not in (8, 16) or n_experts <= 0 or n_tokens < 0 or hidden <= 0
            or inter <= 0 or not 1 <= ring_slots <= 64 or g <= 0 or v_head < 0
            or scheduler_mode not in (0, 1)):
        raise ValueError("invalid gfx942 plan header")
    split = wave_split(plan)
    if plan.scatter_owner == "auto":
        owner = "comm_only" if split["comm_waves"] > 0 else "epilogue_only"
    else:
        owner = plan.scatter_owner
    if owner not in ("epilogue_only", "comm_only"):
        raise ValueError(f"invalid scatter owner {owner!r}")
    return {"ep": ep, "mma_code": 0, "wave_split_code": split["code"],
            "n_experts": n_experts, "n_tokens": n_tokens, "hidden": hidden,
            "inter": inter, "ring_slots": ring_slots, "dedup_mode": plan.dedup_mode,
            "reg_pull_bytes": plan.reg_pull_bytes, "g": g, "v_head": v_head,
            "scheduler_mode": scheduler_mode,
            "scatter_owner_code": SCATTER_OWNER_CODES[owner]}

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""): digest.update(block)
    return digest.hexdigest()


@dataclass
class Gfx942Launcher:
    include_dir: Path = INCLUDE_DIR
    cache_dir: Path = ROOT / ".weave_cache" / "gfx942"
    arch: str = ARCH
    hipcc: str = "hipcc"

    @property
    def header(self) -> Path:
        return Path(self.include_dir) / "weave" / "gfx942" / "megakernel_gfx942.hpp"

    def closure(self):
        return parse_closure(self.header, [self.include_dir])

    def source_path(self) -> Path:
        source = Path(self.cache_dir) / "megakernel_gfx942.cpp"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(HEADER, encoding="utf-8")
        return source

    def compile(self) -> dict[str, object]:
        closure = self.closure()
        source = self.source_path()
        artifact = Path(self.cache_dir) / f"{closure.sha256[:16]}.o"
        manifest = artifact.with_suffix(".json")
        if artifact.is_file() and manifest.is_file():
            meta = json.loads(manifest.read_text(encoding="utf-8"))
            if (meta.get("closure_sha256") == closure.sha256
                    and meta.get("artifact_sha256") == _sha256(artifact)):
                return {**meta, "cached": True}
        command = [self.hipcc, "-x", "hip", "-c", f"--offload-arch={self.arch}", "-O3",
                   "-include", "hip/hip_runtime.h", "-I", str(self.include_dir),
                   "-o", str(artifact), str(source)]
        proc = subprocess.run(command, text=True, encoding="utf-8", errors="replace",
                              capture_output=True)
        log = proc.stdout + proc.stderr
        if proc.returncode != 0:
            raise RuntimeError(f"gfx942 hipcc build failed:\n{log}")
        meta = {"arch": self.arch, "entry": ENTRY, "closure_sha256": closure.sha256,
                "artifact": str(artifact), "artifact_sha256": _sha256(artifact)}
        manifest.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        return {**meta, "cached": False, "log": log}

    def verify(self, meta: dict[str, object]) -> bool:
        artifact = Path(str(meta["artifact"]))
        return (artifact.is_file() and _sha256(artifact) == meta["artifact_sha256"]
                and self.closure().sha256 == meta["closure_sha256"])