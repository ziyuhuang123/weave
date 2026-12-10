"""Five-knob -> V0 template mapping, strict include parsing, and kernel layout.

Nothing here needs nvcc: the CPU gate checks the host contract and the device-source
layout; the real compile/run proof is the L2 gate on a leased B300.
"""
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from planner.plan import BM_CHOICES, WeavePlan, derive_gemm_config
from runtime import gfx942, sm90, sm103
from runtime.include_parser import parse_closure
from runtime.jit import JitCompiler
from runtime.sm103 import launch_shape
from runtime.sm103_v0_plan import Geometry, TEMPLATE_ARG_NAMES
from runtime.testing import abba, oracle, routing

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / ".ci" / "ported_manifest.json").read_text(encoding="utf-8"))["files"]
GEOMETRY = Geometry(num_ranks=1, num_experts=64, num_topk=4, hidden=6144,
                    intermediate_hidden=3072, num_sms=148)


def test_launch_shape_carries_exactly_v0_template_arguments():
    shape = launch_shape(WeavePlan(platform="sm103", bm=128), GEOMETRY, num_tokens=4,
                         num_max_tokens_per_rank=1920)
    assert len(shape["args"]) == len(TEMPLATE_ARG_NAMES) == 30
    values = shape["values"]
    assert values["block_m"] == 128 and values["block_k"] == 128
    assert values["num_stages"] == derive_gemm_config("sm103", 128).main_stages
    assert values["store_block_m"] == 32 and values["store_block_m_l2"] == 32
    assert values["num_dispatch_threads"] == 128
    assert values["dispatch_active_sms"] == 0
    assert shape["num_threads"] == 128 + 128 + 256


def test_every_bm_maps_to_its_derived_seven_parameters():
    for bm in BM_CHOICES["sm103"]:
        shape = launch_shape(WeavePlan(platform="sm103", bm=bm), GEOMETRY, num_tokens=4,
                             num_max_tokens_per_rank=1920 if bm <= 240 else 2048)
        config = derive_gemm_config("sm103", bm)
        values = shape["values"]
        assert values["block_m"] == bm
        assert values["block_k"] == config.bk
        assert values["num_stages"] == config.main_stages
        assert values["store_block_m"] == config.epi_m
        assert shape["gemm"] == config.as_dict()


def test_spatial_and_temporal_knobs_reach_the_template_arguments():
    shape = launch_shape(WeavePlan(platform="sm103", bm=64, dispatch_active_sms=96,
                                   comm_ratio="8"), GEOMETRY, num_tokens=4,
                         num_max_tokens_per_rank=1920)
    assert shape["values"]["dispatch_active_sms"] == 96
    assert shape["values"]["num_dispatch_threads"] == 256
    with pytest.raises(ValueError, match="WEAVE_V_HEAD"):
        launch_shape(WeavePlan(platform="sm103", bm=64, v_head=2), GEOMETRY,
                     num_tokens=4, num_max_tokens_per_rank=1920)
    with pytest.raises(ValueError, match="comm_only"):
        launch_shape(WeavePlan(platform="sm103", bm=64, scatter_owner="comm_only"),
                     GEOMETRY, num_tokens=4, num_max_tokens_per_rank=1920)
    with pytest.raises(ValueError, match="DEDUP"):
        launch_shape(WeavePlan(platform="sm103", bm=64, dedup_mode=1), GEOMETRY,
                     num_tokens=4, num_max_tokens_per_rank=1920)


def test_launch_shape_rejects_inconsistent_geometry():
    with pytest.raises(ValueError, match="multiple of BLOCK_M"):
        launch_shape(WeavePlan(platform="sm103", bm=256), GEOMETRY, num_tokens=4,
                     num_max_tokens_per_rank=1920)
    with pytest.raises(ValueError, match="WEAVE_DISPATCH_ACTIVE_SMS"):
        launch_shape(WeavePlan(platform="sm103", bm=64, dispatch_active_sms=148),
                     GEOMETRY, num_tokens=4, num_max_tokens_per_rank=1920)


def test_amd_and_sm90_knobs_are_compile_time_defines():
    amd = gfx942.knob_flags(WeavePlan(platform="gfx942", bm=64, dispatch_active_sms=64,
                                      comm_ratio="0-8"))
    assert "-DWEAVE_DISPATCH_ACTIVE_SMS=64" in amd
    assert "-DWEAVE_CU_WAVE_SPLIT=1" in amd
    h20 = sm90.knob_flags(WeavePlan(platform="sm90", bm=64, dispatch_active_sms=64,
                                    comm_ratio="8"))
    assert "-DWEAVE_DISPATCH_WARPS=8" in h20
    assert "-DWEAVE_DISPATCH_ACTIVE_SMS=64" in h20
    with pytest.raises(ValueError, match="V_HEAD"):
        gfx942.knob_flags(WeavePlan(platform="gfx942", bm=64, v_head=1))
    with pytest.raises(ValueError, match="gfx942"):
        gfx942.knob_flags(WeavePlan(platform="sm103"))


def test_include_parser_resolves_the_whole_ported_closure():
    include = sm103.DEFAULT_INCLUDE
    closure = parse_closure(include / "weave/sm103/ported/impls/mega_moe_kernel_body.cuh",
                            [include])
    assert len(closure.files) == 29
    assert len(closure.headers) == 28
    assert "cuda.h" in closure.external
    assert "cutlass/arch/barrier.h" in closure.external
    assert all(p.suffix == ".cuh" for p in closure.files)


def test_include_parser_is_strict(tmp_path):
    root = tmp_path / "inc"
    (root / "weave" / "pkg").mkdir(parents=True)
    (root / "weave" / "pkg" / "a.cuh").write_text("#include <weave/pkg/b.cuh>\n", encoding="utf-8")
    (root / "weave" / "pkg" / "b.cuh").write_text("#pragma once\n", encoding="utf-8")
    source = tmp_path / "tu.cu"
    source.write_text("#include <weave/pkg/a.cuh>\n#include <cstdint>\n", encoding="utf-8")
    closure = parse_closure(source, [root])
    assert [p.name for p in closure.files] == ["tu.cu", "a.cuh", "b.cuh"]
    assert closure.external == ("cstdint",)

    source.write_text("#include <weave/pkg/missing.cuh>\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="dangling"):
        parse_closure(source, [root])
    source.write_text('#include "local.cuh"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="quoted"):
        parse_closure(source, [root])
    (root / "weave" / "pkg" / "b.cuh").write_text("#include <weave/pkg/a.cuh>\n", encoding="utf-8")
    source.write_text("#include <weave/pkg/a.cuh>\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cycle"):
        parse_closure(source, [root])


def test_jit_cache_key_tracks_the_header_closure(tmp_path):
    root = tmp_path / "inc"
    (root / "weave" / "pkg").mkdir(parents=True)
    (root / "weave" / "pkg" / "k.cuh").write_text("#define K 1\n", encoding="utf-8")
    source = tmp_path / "tu.cpp"
    source.write_text("#include <weave/pkg/k.cuh>\nextern \"C\" int k() { return K; }\n",
                      encoding="utf-8")
    compiler = JitCompiler(cache_dir=tmp_path / "cache")
    first = compiler.compile_shared(source, [root])
    assert compiler.verify(first) and first.spill_bytes == 0
    second = compiler.compile_shared(source, [root])
    assert second.cached and second.key == first.key
    (root / "weave" / "pkg" / "k.cuh").write_text("#define K 2\n", encoding="utf-8")
    third = compiler.compile_shared(source, [root])
    assert third.key != first.key and not third.cached


def test_kernel_tree_is_real_ported_code_without_fake_scalars():
    tokens = {"sm103": ("tcgen05", "tma"), "sm90": ("wgmma", "WGMMA"),
              "gfx942": ("mfma", "v_mfma")}
    for platform, needles in tokens.items():
        body = "\n".join(path.read_text(encoding="utf-8", errors="replace")
                         for path in (ROOT / "kernels" / platform).rglob("*")
                         if path.is_file())
        lowered = body.lower()
        assert any(needle.lower() in lowered for needle in needles), platform
    assert not list((ROOT / "kernels").rglob("*scalar*"))
    entries = {"sm103": sm103.IMPL_INCLUDE, "sm90": sm90.IMPL_INCLUDE,
               "gfx942": gfx942.IMPL_INCLUDE}
    for platform, include in entries.items():
        rel = include.strip("<>").replace("weave/", f"kernels/{platform}/include/weave/", 1)
        assert (ROOT / rel).is_file(), rel


def test_every_ported_file_is_pinned_and_within_its_ratchet():
    for rel, meta in MANIFEST.items():
        path = ROOT / rel
        assert path.is_file(), rel
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == meta["sha256"], rel
        assert len(data.decode("utf-8", "replace").splitlines()) <= meta["limit"], rel


def test_cpp_plan_header_derives_the_same_seven_parameters(tmp_path):
    source = tmp_path / "mirror.cpp"
    source.write_text(
        '#include "plan.hpp"\n#include <cstdio>\nint main() {\n'
        '  for (int bm : {16, 32, 64, 128, 240, 256}) {\n'
        '    auto c = weave::derive_gemm_config(weave::Platform::Sm103, bm);\n'
        '    std::printf("%d %d %d %d %d %d %d %d\\n", bm, c.bn, c.bk, c.main_stages,\n'
        '                c.epi_stages, c.epi_m, c.epi_n, c.epi_k);\n'
        '  }\n  return 0;\n}\n', encoding="utf-8")
    binary = tmp_path / "mirror"
    subprocess.run(["g++", "-O0", "-std=c++17", "-I", str(ROOT / "planner" / "csrc"),
                    str(source), "-o", str(binary)], check=True, capture_output=True)
    rows = subprocess.run([str(binary)], check=True, text=True,
                          capture_output=True).stdout.splitlines()
    assert len(rows) == 6
    for row in rows:
        values = [int(x) for x in row.split()]
        config = derive_gemm_config("sm103", values[0])
        assert values[1:] == [config.bn, config.bk, config.main_stages,
                              config.epi_stages, config.epi_m, config.epi_n, config.epi_k]


def test_runtime_testing_helpers_agree_with_their_contracts():
    ids = routing.generate_routing(256, 8, "zipf:1.1", seed=3)
    hist = routing.expert_histogram(ids, 8)
    assert int(hist.sum()) == 256 and hist.shape == (8,)
    import numpy as np
    weights = np.stack([np.eye(4), np.eye(4)])
    x = np.arange(8, dtype=float).reshape(2, 4)
    staged = oracle.moe_forward_staged(x, np.array([0, 1]), weights, weights, weights)
    assert staged.combined.shape == (2, 4)
    result = abba.analyze_abba([10.0, 10.1, 9.9], [10.0, 10.0, 10.0], threshold_pct=2.0,
                               bootstrap=50)
    assert result.rounds == 3 and not result.regressed