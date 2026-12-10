import math
import re
from pathlib import Path

import pytest

from weave.costmodel.cpp_bridge import (CostModelBridge, python_extract_hist,
                                        python_reference)
from weave.costmodel.physical import amd_wave_efficiency
from weave.profiles.loader import load_profile_by_hw

ROOT = Path(__file__).resolve().parents[1]
PROFILES = [load_profile_by_hw("sm103_nvidia_b300_148sm_ep2"),
            load_profile_by_hw("gfx942_amd_instinct_mi308x_80cu_ep8")]
DISTRIBUTIONS = ("uniform", "zipf1.1", "empty", "odd_tail", "hot512", "hot300", "sparse_hot")
BLOCK_MS = (16, 32, 64, 80, 128, 192, 240, 256)
DTYPES = ((1.0, 1.0), (2.0, 1.0))
EXPERTS = 512


def zipf_counts(total: int, experts: int, s: float = 1.1) -> list[int]:
    weights = [1.0 / (i + 1) ** s for i in range(experts)]
    scale = total / sum(weights)
    raw = [w * scale for w in weights]
    counts = [int(x) for x in raw]
    order = sorted(range(experts), key=lambda i: raw[i] - counts[i], reverse=True)
    for i in order[:total - sum(counts)]:
        counts[i] += 1
    return counts


def distribution(name: str) -> list[int]:
    total = 4096
    if name == "uniform":
        return [total // EXPERTS] * EXPERTS
    if name == "zipf1.1":
        return zipf_counts(total, EXPERTS)
    if name == "empty":
        out = [0] * EXPERTS
        for i in range(0, EXPERTS, 2):
            out[i] = total // (EXPERTS // 2)
        return out
    if name == "odd_tail":
        out = [8] * EXPERTS
        out[-1] = 1
        return out
    if name == "hot512":
        out = [7] * EXPERTS
        out[0] = 512
        return out
    if name == "hot300":
        out = [7] * EXPERTS
        out[0] = 300
        return out
    if name == "sparse_hot":
        out = [0] * EXPERTS
        for i in range(8):
            out[i] = 512
        return out
    raise AssertionError(name)


def tau_lut(block_m: int, amd: bool) -> list[float]:
    base = 3.0 + 0.05 * block_m + (1.0 if amd else 0.0)
    return [base + 0.01 * min(m, block_m) for m in range(513)]


def waves_for(hist: list[int], block_m: int, parallel: int) -> int:
    tiles = sum((m + block_m - 1) // block_m for m in hist if m > 0)
    return (tiles + parallel - 1) // parallel if tiles else 0


@pytest.fixture(scope="module")
def bridge(tmp_path_factory) -> CostModelBridge:
    return CostModelBridge.build(out_dir=tmp_path_factory.mktemp("capi"))


def test_cpp_histogram_matches_python_for_all_distributions(bridge):
    for name in DISTRIBUTIONS:
        hist = distribution(name)
        ids = [e for e, count in enumerate(hist) for _ in range(count)]
        cpp_hist, cpp_total = bridge.extract_hist(ids, EXPERTS)
        py_hist, py_total = python_extract_hist(ids, EXPERTS)
        assert cpp_total == py_total == len(ids)
        assert cpp_hist == py_hist == hist


def test_448_cases_have_exactly_zero_bit_difference(bridge):
    cases = 0
    max_diff = 0.0
    dedup_dispatch_deltas = 0
    seen_bm = set()
    seen_arch = set()
    for name in DISTRIBUTIONS:
        hist = distribution(name)
        rows_total = sum(hist)
        for dedup in (0, 1):
            dispatch_rows = rows_total // 3 if dedup else rows_total
            for block_m in BLOCK_MS:
                for profile in PROFILES:
                    for token_bytes_in, token_bytes_out in DTYPES:
                        cases += 1
                        seen_bm.add(block_m)
                        seen_arch.add(profile.arch)
                        parallel = max(1, profile.num_sms_or_cus // (2 if profile.arch.startswith("sm") else 1))
                        n1 = math.ceil(2 * 2048 / 256)
                        n2 = math.ceil(8192 / 256)
                        shape_scale = (n1 + n2) / parallel
                        waves = waves_for(hist, block_m, parallel)
                        comp_eff = amd_wave_efficiency(profile, waves)
                        lut = tau_lut(block_m, profile.arch == "gfx942")
                        kwargs = dict(hist=hist, block_m=block_m, tau_lut=lut,
                                      shape_scale=shape_scale, alpha_wave=profile.alpha_wave,
                                      parallel_units=parallel, b_mem_gbps=profile.b_mem_gbps,
                                      b_combine_gbps=profile.b_combine_gbps,
                                      t0_us=profile.t0_us, dispatch_rows=dispatch_rows,
                                      hidden=8192.0, token_bytes_in=token_bytes_in,
                                      token_bytes_out=token_bytes_out, comp_eff=comp_eff)
                        expected = python_reference(**kwargs)
                        actual = bridge.compute(**kwargs)
                        diff = max(abs(expected[key] - actual[key]) for key in expected)
                        max_diff = max(max_diff, diff)
                        if dedup == 1:
                            dedup_dispatch_deltas += 1
    print(f"[parity] cases={cases} max_abs_diff={max_diff}")
    assert cases == 448
    assert seen_bm == set(BLOCK_MS)
    assert seen_arch == {"sm103", "gfx942"}
    assert dedup_dispatch_deltas == 224
    assert max_diff == 0.0


def test_448_cases_cover_empty_and_hot_experts():
    assert distribution("empty").count(0) == 256
    assert max(distribution("hot512")) == 512
    assert max(distribution("hot300")) == 300
    assert distribution("sparse_hot")[:8] == [512] * 8
    assert len(distribution("zipf1.1")) == EXPERTS


def test_zero_heap_source_contract():
    source = (ROOT / "csrc" / "weave" / "routing_features.hpp").read_text(encoding="utf-8")
    assert "std::array<int, kMaxExperts>" in source
    assert not re.search(r"\bnew\b|\bmalloc\b|\bcalloc\b|std::vector|push_back", source)


def test_capi_symbols_are_exported(bridge):
    assert hasattr(bridge.lib, "weave_compute_costs")
    assert hasattr(bridge.lib, "weave_extract_hist")


def test_invalid_histogram_is_rejected(bridge):
    with pytest.raises(ValueError):
        bridge.extract_hist([0, 1, 2], 2)
    with pytest.raises(ValueError):
        bridge.compute([1, 2], 16, [1.0] * 10, 1.0, 0.05, 1, 1.0, 1.0, 0.0,
                       1, 1.0, 1.0, 1.0, 1.0)