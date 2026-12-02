#!/usr/bin/env python3
"""Pure-Python regression tests for W8 cleanup contracts (no torch/CUDA needed)."""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_legacy_unmeasured_modules_removed():
    for rel in (
        "deep_gemm/mega/cost_model.py",
        "weave_cost_model.py",
        "deep_gemm/mega/calibrate.py",
        "results/hardware_calibration_3hw.json",
        "results/gemm_profiles_3hw.json",
    ):
        assert not (ROOT / rel).exists(), f"legacy file must be deleted: {rel}"


def test_mega_init_exports_measured_costmodel():
    txt = (ROOT / "deep_gemm" / "mega" / "__init__.py").read_text(encoding="utf-8")
    assert "from .cost_model import" not in txt
    assert "from .costmodel import" in txt
    for sym in ("WeaveHwProfile", "WeaveOpProfile", "load_weave_hw_profile", "load_weave_op_profile"):
        assert sym in txt


def test_autotune_legacy_rules_removed_and_presets_complete():
    at = _load("weave_autotune_cleanup_check", "deep_gemm/mega/autotune.py")
    assert not hasattr(at, "RULE_ORDER")
    assert not hasattr(at, "rule_flips")
    assert not hasattr(at, "compose_env")
    assert "WEAVE_AUTOTUNE_VERBOSE" not in at._NON_TUNING_ENV
    env, fired = at.apply_rules({"env": {"WEAVE_GEMM1_CONFIG": "64"}}, {}, None)
    assert env == {"WEAVE_GEMM1_CONFIG": "64"} and fired == []

    # Verify every model from bound_utilization_90cells_3hw.json has a matching preset.
    ledger = json.loads((ROOT / "results" / "bound_utilization_90cells_3hw.json").read_text(encoding="utf-8"))
    seen = {}
    for c in ledger["cells"]:
        seen[c["model"]] = (int(c["E"]), int(c["K"]), int(c["H"]), int(c["I"]))
    assert len(seen) == 6
    for model_name, dims in seen.items():
        assert at.resolve_model_preset(model_name) == dims


def test_tunable_params_doc_matches_code_1_to_1():
    doc_text = (ROOT / "docs" / "TUNABLE_PARAMETERS.md").read_text(encoding="utf-8")
    assert "Effective precedence order" in doc_text
    assert "costmodel.py" in doc_text
    doc_vars = set(re.findall(r"`(WEAVE_[A-Z0-9_]+)`", doc_text))

    doc_excluded_compat = {
        "WEAVE_BLOCK_M_L1", "WEAVE_BLOCK_M_L2",
        "WEAVE_ADAPT_GEMM_CONFIG", "WEAVE_ADAPT_BM",
        "WEAVE_SCATTER_MODE",
    }
    lit_dq = re.compile(r'"(WEAVE_[A-Z0-9_]+)"')
    lit_sq = re.compile(r"'(WEAVE_[A-Z0-9_]+)'")
    sh_var = re.compile(r"\b(WEAVE_[A-Z0-9_]+)\b")
    files = [
        "csrc/apis/mega_moe.hpp",
        "csrc/jit_kernels/heuristics/weave_knob_config.hpp",
        "csrc/jit_kernels/heuristics/mega_moe.hpp",
        "csrc/jit_kernels/heuristics/nvfp4_mega_moe.hpp",
        "csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe.hpp",
        "csrc/jit_kernels/impls/sm100_fp4_fp4_mega_moe.hpp",
        "csrc/jit_kernels/impls/sm100_bf16_mega_moe.hpp",
        "csrc/jit_kernels/heuristics/sm90_mega_moe.hpp",
        "csrc/jit_kernels/impls/sm90_fp8_mega_moe.hpp",
        "csrc/jit_kernels/impls/sm90_agy_profiler_host.hpp",
        "deep_gemm/include/deep_gemm/impls/amd/ep8/build_one.sh",
        "deep_gemm/include/deep_gemm/impls/amd/ep16/build_port.py",
        "deep_gemm/include/deep_gemm/impls/amd/ep16/v70/build_v70.py",
        "deep_gemm/include/deep_gemm/impls/amd/ep16/host/run_turbo512_vs_rccl.py",
        "deep_gemm/mega/precision.py",
        "deep_gemm/mega/autotune.py",
        "deep_gemm/mega/costmodel.py",
        "deep_gemm/mega/costmodel_calibrate.py",
        "deep_gemm/mega/hwprobe.py",
        "ablation/run_progressive_ablation.py",
        "tests/bench_mi308x_ep8_ep16.py",
    ]
    code_vars = set()
    for rel in files:
        lines = [ln for ln in (ROOT / rel).read_text(encoding="utf-8", errors="replace").splitlines()
                 if not ln.lstrip().startswith("#define") and not ln.strip().startswith("//")]
        clean = "\n".join(lines)
        code_vars.update(lit_dq.findall(clean))
        if rel.endswith(".py"):
            code_vars.update(lit_sq.findall(clean))
        if rel.endswith(".sh"):
            code_vars.update(sh_var.findall(clean))
    # "WEAVE_GEMM" in costmodel.py is a prefix check (`startswith("WEAVE_GEMM")`), not a variable.
    code_vars.discard("WEAVE_GEMM")

    assert sorted(code_vars - doc_vars - doc_excluded_compat) == []
    assert sorted(doc_vars - code_vars) == []


def test_eval_cost_model_vs_oracle_selftest():
    rc = subprocess.run(
        [sys.executable, str(ROOT / "ablation" / "eval_cost_model_vs_oracle.py"), "--selftest"],
        capture_output=True, text=True, timeout=30,
    ).returncode
    assert rc == 0
