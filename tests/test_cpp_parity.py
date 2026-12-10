"""448-case zero-bit parity between the C++ timeline engine and the Python model.

The matrix is the V0 parity contract: 2 platforms x 7 routing distributions x 8 tile
heights x dedup on/off x two activation widths = 448 cases.  Every one of the sixteen
reported terms must compare equal (``==`` on IEEE doubles), not merely close.
"""
import math

import pytest

from planner.cpp_bridge import (CostModelBridge, FLAG_ADDITIVE_RELOAD, FLAG_PER_EXPERT,
                                TimelineParams, python_extract_hist, python_reference)
from planner.costmodel import byte_widths, task_counts
from planner.plan import store_block_m
from probe.hwprobe import load_profile_by_hw

PLATFORMS = ("sm103_nvidia_b300_148sm_ep2", "gfx942_amd_instinct_mi308x_80cu_ep8")
SHAPES = {"sm103_nvidia_b300_148sm_ep2": (8192, 2048, "fp8xfp4"),
          "gfx942_amd_instinct_mi308x_80cu_ep8": (6144, 3072, "fp8xfp8")}
DISTRIBUTIONS = ("uniform", "zipf1.1", "empty", "odd_tail", "hot512", "hot300", "sparse_hot")
BLOCK_MS = (16, 32, 64, 80, 128, 192, 240, 256)
WIDTHS = ((1.0, 1.0), (2.0, 1.0))
EXPERTS = 512
TERMS = 16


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


def tau_lut(bm: int, amd: bool) -> list[float]:
    base = 2.0 + 0.02 * bm + (1.0 if amd else 0.0)
    return [base + 0.01 * min(m, bm) for m in range(1, 513)]


def params_for(profile, name: str, bm: int, dedup: int, widths) -> TimelineParams:
    hidden, inter, mma = SHAPES[profile.hw.hw_id]
    amd = profile.arch == "gfx942"
    b_w, b_a, _b_o = byte_widths(mma)
    b_mem_us = profile.model.b_mem * 1e3
    wbytes = 3.0 * hidden * inter * b_w * widths[0]
    n1, n2 = task_counts(hidden, inter)
    flags = 0
    if profile.model.per_expert_tau:
        flags |= FLAG_PER_EXPERT
    if profile.model.additive_reload:
        flags |= FLAG_ADDITIVE_RELOAD
    hist = distribution(name)
    rows = sum(hist)
    u_in = int(round(rows * widths[1]))
    return TimelineParams(
        hist=tuple(hist), bm=bm, tau_lut=tuple(tau_lut(bm, amd)), n1=n1, n2=n2,
        clusters=max(1, profile.hw.num_sms // profile.model.cluster_size),
        alpha_wave=profile.model.alpha_wave, rho0=profile.model.rho0,
        kappa_l2_bytes=profile.model.kappa_l2 * profile.l2_bytes, wbytes=wbytes,
        wpass_us=wbytes / b_mem_us,
        act_per_row=b_a * (hidden + inter) / b_mem_us, flags=flags,
        t0=profile.model.t0, c_cont=profile.model.c_cont,
        phi=1.0 - profile.model.s_sm * (1.0 - 1.0),
        epi_per_row=0.0 if profile.model.epi_hidden else
        (b_a * inter + 2.0 * hidden) / (profile.model.b_epi * 1e3),
        scat_per_row=(hidden * 2.0) / (profile.model.b_combine * 1e3),
        pull_per_row=(hidden * b_a) / (profile.model.b_mem * 1e3),
        head_per_row=(hidden * b_a) / (profile.model.b_mem * 1e3),
        tail_per_row=(hidden * 2.0) / (profile.model.b_combine * 1e3),
        tail_hot=profile.model.hot_straggler, hoff=profile.model.t_hoff,
        m_first_cap=float(store_block_m(bm)), owner_comm=1 if amd else 0, dedup=dedup,
        r_in=rows, u_in=min(rows, u_in))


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
    seen = set()
    for hw_id in PLATFORMS:
        profile = load_profile_by_hw(hw_id)
        for name in DISTRIBUTIONS:
            for dedup in (0, 1):
                for bm in BLOCK_MS:
                    for widths in WIDTHS:
                        params = params_for(profile, name, bm, dedup, widths)
                        expected = python_reference(params)
                        actual = bridge.eval(params)
                        for term, value in expected.items():
                            assert actual[term] == value, (
                                hw_id, name, dedup, bm, widths, term, actual[term], value)
                        seen.add(profile.arch)
                        seen.add(bm)
                        cases += 1
    assert cases == 448
    assert len(seen) >= 10
    assert TERMS == len(expected) - 2