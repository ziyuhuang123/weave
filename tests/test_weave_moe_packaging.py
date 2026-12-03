"""CPU-only unit tests for weave_moe packaging, public API, sanitization, and CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from unittest import mock

import pytest


REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def test_cpu_safe_import_and_oss_api_surface():
    import weave_moe

    assert weave_moe.__version__ == "0.1.0"
    assert hasattr(weave_moe, "supports_moe_config")
    assert hasattr(weave_moe, "allocate_symm_buffer")
    assert hasattr(weave_moe, "transform_moe_weights")
    assert hasattr(weave_moe, "weave_mega_moe")
    assert hasattr(weave_moe, "CapabilityReport")
    assert hasattr(weave_moe, "BaseSymmBuffer")
    assert hasattr(weave_moe, "TransformedMoEWeights")
    assert hasattr(weave_moe, "WeaveConfig")
    assert hasattr(weave_moe, "RuntimeSelector")
    assert hasattr(weave_moe, "exceptions")
    assert hasattr(weave_moe.exceptions, "WeaveError")
    assert hasattr(weave_moe.exceptions, "WeaveUnsupportedConfigError")
    assert hasattr(weave_moe.exceptions, "WeaveCalibrationWarning")
    assert "weave_moe" in os.environ.get("WEAVE_JIT_CACHE_DIR", "")

    # Public costmodel aliases resolve cleanly without any legacy autotune dependency.
    import weave_moe.costmodel as cm_pub
    import weave_moe.costmodel.calibrate as cm_cal
    import weave_moe.costmodel.hwprobe as cm_hw
    import weave_moe.costmodel.model as cm_mod
    import weave_moe.costmodel.selector as cm_sel

    assert cm_pub.OpProfile is cm_mod.OpProfile
    assert cm_pub.RuntimeSelector is cm_sel.RuntimeSelector
    assert callable(cm_cal.resolve_hf_moe_shape)
    assert callable(cm_hw.main)


def test_extension_load_failure_emits_warning_not_swallowed():
    import weave_moe

    fake_spec = object()
    with mock.patch("importlib.util.find_spec", return_value=fake_spec), \
         mock.patch("importlib.import_module", side_effect=OSError("libcudart.so.12: cannot open")):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ext, ok = weave_moe._load_cuda_extension("weave_moe", str(REPO / "weave_moe"))
    assert ext is None and ok is False
    assert any(
        issubclass(w.category, RuntimeWarning) and "Failed to load weave_moe._C" in str(w.message)
        for w in caught
    ), f"expected RuntimeWarning on _C load failure, got {caught}"


def test_repo_tests_generators_imports_cleanly_after_rename():
    # Regression guard for the 48-file deep_gemm import break in the legacy rename branch.
    import importlib.util
    import re

    # Load by path: an unrelated installed `tests` package (site-packages) is a regular
    # package and shadows this repo's namespace `tests/`, so `import tests.generators`
    # resolves to the wrong tree on such hosts.
    spec = importlib.util.spec_from_file_location(
        "_weave_repo_generators", REPO / "tests" / "generators.py")
    gens = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gens)

    assert hasattr(gens, "generate_normal")
    pat = re.compile(r"^\s*(?:import|from)\s+deep_gemm\b", re.MULTILINE)
    stale = [
        p.name for p in sorted((REPO / "tests").glob("*.py"))
        if pat.search(p.read_text(encoding="utf-8", errors="ignore"))
    ]
    assert stale == [], f"stale deep_gemm imports remain in tests/: {stale}"


def test_no_unbound_legacy_deep_gemm_names_in_package():
    # Regression guard for the rename leftover in mega/workload.py: `self.dg = deep_gemm`
    # with only `import weave_moe` in scope raised NameError on every MoEWorkload build.
    import ast

    offenders = []
    for p in sorted((REPO / "weave_moe").rglob("*.py")):
        if "include" in p.parts:
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        bound = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                bound.update((a.asname or a.name).split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                bound.update(a.asname or a.name for a in node.names)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                bound.add(node.id)
            elif isinstance(node, ast.arg):
                bound.add(node.arg)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(node.name)
        for node in ast.walk(tree):
            if (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                    and node.id == "deep_gemm" and node.id not in bound):
                offenders.append(f"{p.relative_to(REPO)}:{node.lineno}")
    assert offenders == [], f"unbound legacy deep_gemm references: {offenders}"


def test_supports_moe_config_matrix():
    import weave_moe

    # SM100 FP8xFP4 / BF16 / NVFP4
    r = weave_moe.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=2048, intermediate_size=1024,
        ep_size=4, precision_mode="fp8xfp4", backend_override="sm100",
    )
    assert r.supported and r.backend == "sm100" and r.canonical_precision == "fp8xfp4"

    # Per-32 UE8M0 scale rows must be 16B aligned, so I=768 cannot be staged.
    r_bad_i = weave_moe.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=2048, intermediate_size=768,
        ep_size=4, precision_mode="fp8xfp4", backend_override="sm100",
    )
    assert not r_bad_i.supported and "512" in r_bad_i.reason

    # SM10x has no fp8xfp8 mega MoE kernel (that one is SM90/gfx942 only).
    r_fp8 = weave_moe.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=2048, intermediate_size=1024,
        ep_size=4, precision_mode="fp8xfp8", backend_override="sm100",
    )
    assert not r_fp8.supported and "SM10x" in r_fp8.reason

    # CORR-07.1: situ activation is fail-closed everywhere.
    r_situ = weave_moe.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=2048, intermediate_size=1024,
        ep_size=4, precision_mode="fp8xfp4", activation="situ", backend_override="sm100",
    )
    assert not r_situ.supported and "swiglu" in r_situ.reason

    r_bf16 = weave_moe.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=2048, intermediate_size=768,
        ep_size=4, precision_mode="bf16", backend_override="sm100",
    )
    assert r_bf16.supported and r_bf16.canonical_precision == "bf16"

    r_nvfp4_ok = weave_moe.supports_moe_config(
        num_experts=256, top_k=8, hidden_size=4096, intermediate_size=2048,
        ep_size=4, precision_mode="fp4xfp4", backend_override="sm100",
    )
    assert r_nvfp4_ok.supported and r_nvfp4_ok.canonical_precision == "fp4xfp4"

    r_nvfp4_bad = weave_moe.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=2048, intermediate_size=768,
        ep_size=4, precision_mode="fp4xfp4", backend_override="sm100",
    )
    assert not r_nvfp4_bad.supported and "512" in r_nvfp4_bad.reason

    # SM90 H20
    r_sm90 = weave_moe.supports_moe_config(
        num_experts=256, top_k=8, hidden_size=2048, intermediate_size=512,
        ep_size=8, precision_mode="fp8xfp8", backend_override="sm90",
    )
    assert r_sm90.supported and r_sm90.backend == "sm90"

    r_sm90_bad_h = weave_moe.supports_moe_config(
        num_experts=256, top_k=8, hidden_size=128, intermediate_size=512,
        ep_size=8, precision_mode="fp8xfp8", backend_override="sm90",
    )
    assert not r_sm90_bad_h.supported and "256" in r_sm90_bad_h.reason

    # MI308X gfx942
    r_amd_ok = weave_moe.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=2048, intermediate_size=768,
        ep_size=8, precision_mode="fp8xfp8", backend_override="gfx942",
    )
    assert r_amd_ok.supported and r_amd_ok.backend == "gfx942"

    r_amd_bad_ep = weave_moe.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=2048, intermediate_size=768,
        ep_size=4, precision_mode="fp8xfp8", backend_override="gfx942",
    )
    assert not r_amd_bad_ep.supported and "ep_size==8" in r_amd_bad_ep.reason


def test_device_name_sanitization_and_missing_profile_warning():
    import weave_moe
    from weave_moe.mega import config as cfgmod
    from weave_moe.mega import fingerprint as fpmod
    from weave_moe.mega import selector as selmod

    fp_b300 = fpmod.HardwareFingerprint(10, 3, "NVIDIA Engineering Sample", 148, 0, 0, 4)
    assert fp_b300.device_name == "NVIDIA B300"
    assert fp_b300.hw_id == "sm103_nvidia_b300_148sm_ep4"

    fp_h20 = fpmod.HardwareFingerprint(9, 0, "NVIDIA Custom Sample", 78, 0, 0, 8)
    assert fp_h20.device_name == "NVIDIA H20"
    assert fp_h20.hw_id == "sm90_nvidia_h20_78sm_ep8"

    fp_amd = fpmod.HardwareFingerprint(9, 4, "AMD Custom Sample", 80, 0, 0, 8, gcn_arch="gfx942:sramecc+:xnack-")
    assert fp_amd.gcn_arch == "gfx942"
    assert fp_amd.device_name == "AMD Instinct MI308X"
    assert fp_amd.hw_id == "gfx942_amd_instinct_mi308x_80cu_ep8"

    sys.path.insert(0, str(REPO / "tests"))
    from weave_test_doubles import FakeBuffer, install

    with tempfile.TemporaryDirectory() as tmp:
        uncalibrated = fpmod.HardwareFingerprint(10, 0, "NVIDIA B200", 148, 0, 0, 16)
        startup = cfgmod.StartupEnv(costmodel_dir=tmp, costmodel_lag=0)
        sel = selmod.RuntimeSelector(startup_env=startup, hw_querier=lambda ep, dev=None: uncalibrated)
        selmod._WARNED.clear()
        buf = FakeBuffer([[0, 1, 2, 3, 4, 5, 6, 7]] * 16, 128, 16, 0, hidden=2048, intermediate_hidden=768)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with install(all_reduce=lambda v, op=None, group=None: None):
                res = sel.select(buf, 16, "fp8xfp4")
        assert res.source == "compiled_default"
        cal_warns = [w for w in caught if issubclass(w.category, weave_moe.WeaveCalibrationWarning)]
        assert len(cal_warns) == 1
        assert "weave-moe calibrate" in str(cal_warns[0].message)


def test_hf_config_shape_parsing_and_cli_commands():
    from weave_moe.mega.costmodel_calibrate import resolve_hf_moe_shape

    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = Path(tmp) / "config.json"
        cfg_path.write_text(json.dumps({
            "model_type": "qwen3_moe",
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "hidden_size": 2048,
            "moe_intermediate_size": 768,
        }), encoding="utf-8")
        assert resolve_hf_moe_shape(tmp) == (128, 8, 2048, 768, "qwen3_moe")

    out = subprocess.check_output(
        [sys.executable, "-m", "weave_moe", "--version"],
        cwd=str(REPO), text=True,
    ).strip()
    assert out == "weave-moe 0.1.0"

    # CLI info and offline select using bundled profiles must succeed without a GPU.
    info_raw = subprocess.check_output(
        [sys.executable, "-m", "weave_moe", "info"],
        cwd=str(REPO), text=True,
    )
    info = json.loads(info_raw)
    assert info["package"] == "weave-moe"
    assert len(info["profiles"]["op"]) >= 24

    sel_raw = subprocess.check_output(
        [
            sys.executable, "-m", "weave_moe", "select",
            "--model", "qwen3.5-35b", "--ep", "4",
            "--hw-id", "sm103_nvidia_b300_148sm_ep4",
            "--precision", "fp8xfp4", "--tokens", "4096",
        ],
        cwd=str(REPO), text=True,
    )
    sel = json.loads(sel_raw)
    assert sel["hw_id"] == "sm103_nvidia_b300_148sm_ep4"
    assert sel["selected_variant"]
    assert sel["predicted_us"] > 0
