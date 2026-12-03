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
        "weave_moe/mega/cost_model.py",
        "weave_cost_model.py",
        "deep_gemm/mega/calibrate.py",
        "weave_moe/mega/calibrate.py",
        "deep_gemm/mega/autotune.py",
        "weave_moe/mega/autotune.py",
        "tests/bench_autotune_e2e.py",
        "results/hardware_calibration_3hw.json",
        "results/gemm_profiles_3hw.json",
    ):
        assert not (ROOT / rel).exists(), f"legacy file must be deleted: {rel}"


def test_mega_init_exports_measured_costmodel():
    txt = (ROOT / "weave_moe" / "mega" / "__init__.py").read_text(encoding="utf-8")
    assert "from .cost_model import" not in txt
    assert "from .costmodel import" in txt
    for sym in ("WeaveHwProfile", "WeaveOpProfile", "load_weave_hw_profile", "load_weave_op_profile"):
        assert sym in txt


def test_runtime_selection_is_costmodel_only_and_presets_complete():
    sys.path.insert(0, str(ROOT / "tests"))
    from weave_test_doubles import load_mega

    mods = load_mega()
    cm, sel, cfg, fp = mods["costmodel"], mods["selector"], mods["config"], mods["fingerprint"]
    for dead in ("RULE_ORDER", "rule_flips", "compose_env", "apply_rules", "select_bucket",
                 "cold_start_env", "precompile", "Calibrator", "scoped_env",
                 "skew_ratio", "comm_heavy_candidates", "comp_heavy_candidates", "_gpu_routing_stats"):
        assert not hasattr(sel, dead), dead
        assert not hasattr(cfg, dead), dead
    for dead in ("fit_variant", "fit_variant_features", "select_raw_features", "pi_us"):
        assert not hasattr(cm, dead), dead
    assert "WEAVE_AUTOTUNE_VERBOSE" not in cfg.NON_TUNING_ENV
    assert "WEAVE_AUTOTUNE_ROUTING" not in cfg.NON_TUNING_ENV
    assert not (ROOT / "tests" / "bench_autotune_e2e.py").exists()

    # Verify every model from bound_utilization_90cells_3hw.json has a matching preset.
    ledger = json.loads((ROOT / "results" / "bound_utilization_90cells_3hw.json").read_text(encoding="utf-8"))
    seen = {}
    for c in ledger["cells"]:
        seen[c["model"]] = (int(c["E"]), int(c["K"]), int(c["H"]), int(c["I"]))
    assert len(seen) == 6
    for model_name, dims in seen.items():
        assert fp.resolve_model_preset(model_name) == dims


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
    # JIT / diagnostic / toolchain-path environment variables, not tuning knobs:
    # they select compiler behaviour or locate a toolchain, never a schedule.
    doc_excluded_diagnostics = {
        "WEAVE_JIT_CACHE_DIR", "WEAVE_JIT_DEBUG", "WEAVE_JIT_COMPILE_ONLY",
        "WEAVE_JIT_PTXAS_CHECK", "WEAVE_PRINT_CONFIGS", "WEAVE_COMM_KERNEL_DEBUG",
        "WEAVE_PY_INC",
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
        "csrc/jit_kernels/impls/sm90_weave_profiler_host.hpp",
        "weave_moe/include/deep_gemm/impls/amd/ep8/build_one.sh",
        "weave_moe/include/deep_gemm/impls/amd/ep16/build_port.py",
        "weave_moe/include/deep_gemm/impls/amd/ep16/dual_cta/build_dual_cta.py",
        "weave_moe/include/deep_gemm/impls/amd/ep16/host/run_turbo512_vs_rccl.py",
        "weave_moe/mega/precision.py",
        "weave_moe/mega/config.py",
        "weave_moe/mega/periodic.py",
        "weave_moe/mega/selector.py",
        "weave_moe/mega/features.py",
        "weave_moe/mega/fingerprint.py",
        "weave_moe/mega/workload.py",
        "weave_moe/mega/costmodel.py",
        "weave_moe/mega/costmodel_calibrate.py",
        "weave_moe/mega/hwprobe.py",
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

    assert sorted(code_vars - doc_vars - doc_excluded_compat - doc_excluded_diagnostics) == []
    assert sorted(doc_vars - code_vars) == []


def test_eval_cost_model_vs_oracle_selftest():
    rc = subprocess.run(
        [sys.executable, str(ROOT / "ablation" / "eval_cost_model_vs_oracle.py"), "--selftest"],
        capture_output=True, text=True, timeout=30,
    ).returncode
    assert rc == 0
