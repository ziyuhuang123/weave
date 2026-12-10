import hashlib
import json
import runpy
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from weave.costmodel.cpp_bridge import CostModelBridge, python_reference
from weave.costmodel.physical import PhysicalCostModel, Workload, task_geometry
from weave.jit.compiler import JitCompiler
from weave.plan import WeavePlan
from weave.profiles.loader import load_profile_by_hw

ROOT = Path(__file__).resolve().parents[1]
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
SPILL_SRC = runpy.run_path(str(ROOT / "tools/ci/check_ptxas.py"))["SPILL_SRC"]
B300 = load_profile_by_hw("sm103_nvidia_b300_148sm_ep2")


def test_current_guard_replays_root_commit():
    root = subprocess.run(["git", "rev-list", "--max-parents=0", "HEAD"], cwd=ROOT,
                          text=True, encoding="utf-8", errors="replace",
                          capture_output=True, check=True).stdout.strip()
    proc = subprocess.run([sys.executable, str(ROOT / "tools/ci/guard.py"),
                           "--mode", "ci-ratchet", "--base", EMPTY_TREE,
                           "--head", root, "--root", str(ROOT)],
                          text=True, encoding="utf-8", errors="replace", capture_output=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_sealed_448_contract_bytes_are_unchanged():
    seals = json.loads((ROOT / ".ci/sealed_contracts.json").read_text(
        encoding="utf-8", errors="replace"))
    for rel, expected in seals.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == expected


def test_ep1_dispatch_uses_hbm_not_combine_bandwidth():
    profile = replace(B300, ep=1)
    workload = Workload(8192, 2048, 2, (17, 31), 48)
    result = PhysicalCostModel(profile).predict(workload, WeavePlan(), block_m=16)
    expected = 48 * 8192 / (profile.b_mem_gbps * 1e3)
    assert result.dispatch_us == pytest.approx(expected)


def test_full_cold_read_cpp_python_parity(tmp_path):
    bridge = CostModelBridge.build(out_dir=tmp_path)
    hist = [512, 1, 0, 300]
    lut = list(B300.tau_lut(16))
    n1, n2 = task_geometry(8192, 2048)
    kwargs = dict(hist=hist, block_m=16, tau_lut=lut, shape_scale=(n1 + n2) / 74,
                  alpha_wave=B300.alpha_wave, parallel_units=74,
                  b_mem_gbps=B300.b_mem_gbps, b_combine_gbps=B300.b_combine_gbps,
                  t0_us=B300.t0_us, dispatch_rows=600, hidden=8192.0,
                  token_bytes_in=1.0, token_bytes_out=2.0, comp_eff=0.57,
                  ep=1, inter=2048.0, l2_bytes=float(B300.l2_bytes),
                  rho0=B300.rho0, kappa_l2=B300.kappa_l2)
    expected = python_reference(**kwargs)
    actual = bridge.compute(**kwargs)
    assert actual == expected


def test_jit_rejects_real_spilling_cubin(tmp_path):
    source = tmp_path / "spill.cu"
    source.write_text(SPILL_SRC, encoding="utf-8", errors="replace")
    compiler = JitCompiler(cache_dir=tmp_path / "cache", arch="sm_90")
    with pytest.raises(RuntimeError, match="spill bytes"):
        compiler.compile_cubin(source)
