from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EP8 = ROOT / "weave_moe" / "include" / "deep_gemm" / "impls" / "amd" / "ep8"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_runtime_sources_are_built_from_repo() -> None:
    assert (EP8 / "runtime" / "frozen_host_launcher.cpp").is_file()
    assert (EP8 / "support" / "ep8_ipc_driver.cpp").is_file()
    build = (EP8 / "build_one.sh").read_text(encoding="utf-8")
    assert 'bash "$WORK/build_runtime.sh"' in build
    bench = (EP8 / "bench_ep8.py").read_text(encoding="utf-8")
    assert 'str(here / "support")' in bench
    assert not re.search(r'["\']/(?:home|root)/', bench)


def test_balanced_route_and_cosine_gate(tmp_path: Path) -> None:
    if os.name == "nt":
        pytest.skip("the Windows host torch/MKL installation aborts during import")
    torch = pytest.importorskip("torch")
    sys.path.insert(0, str(EP8))
    sys.path.insert(0, str(EP8 / "support"))
    bench = _load("bench_ep8", EP8 / "bench_ep8.py")
    routes = _load("make_route", EP8 / "make_route.py")

    first = routes.make_balanced_route("qwen38max", 1024, tmp_path / "a")
    second = routes.make_balanced_route("qwen38max", 1024, tmp_path / "b")
    assert bench.file_sha256(first) == bench.file_sha256(second)
    payload = torch.load(first, map_location="cpu", weights_only=True)
    ids = payload["topk_idx"]
    assert ids.shape == (1024, 10)
    assert ids.dtype == torch.int32
    assert int(ids.min()) == 0 and int(ids.max()) == 511
    assert bool((ids.sort(dim=1).values[:, 1:] != ids.sort(dim=1).values[:, :-1]).all())
    assert torch.allclose(payload["topk_weights"].sum(dim=1), torch.ones(1024))

    expected = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    result = bench.full_compare_f64(expected.clone(), expected, 0, None, None)
    assert result["correct"] is True
    assert result["cosine"] == pytest.approx(1.0)
    wrong = bench.full_compare_f64(-expected, expected, 0, None, None)
    assert wrong["correct"] is False
    assert wrong["cosine"] == pytest.approx(-1.0)


def test_cpu_generation_with_cuda_default_device() -> None:
    if os.name == "nt":
        pytest.skip("the Windows host torch/MKL installation aborts during import")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a ROCm device to reproduce init_dist's default CUDA device")
    bench = _load("bench_ep8", EP8 / "bench_ep8.py")
    spec = bench.ModelSpec(name="cpu_generation_test", hidden=128, intermediate=128,
                           experts=8, topk=1, route_file="unused.pt")
    torch.set_default_device("cuda")
    try:
        activation = bench.make_activation_cpu(2, 0, 128, 20261126, torch)
        generated = bench.generate_model_weights(spec, 0, 8, 20261126, torch, weight_device="cpu")
    finally:
        torch.set_default_device(None)
    assert activation.device.type == "cpu"
    assert all(value.device.type == "cpu" for value in generated.values() if torch.is_tensor(value))
