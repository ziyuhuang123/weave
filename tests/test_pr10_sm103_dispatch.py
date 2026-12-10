from pathlib import Path

import numpy as np
import pytest

from sm103_support import (INCLUDE, assert_zero_spill, build_host, fptr, iptr,
                           ptxas)
from weave.jit.include_parser import parse_closure
from weave.testing import oracle
from weave.testing.routing import generate_routing

ROOT = Path(__file__).resolve().parents[1]
DISPATCH = ROOT / "backends" / "sm103" / "include" / "weave" / "sm103" / "dispatch_stage.cuh"


def test_dispatch_header_is_angle_bracket_clean():
    closure = parse_closure(DISPATCH, [INCLUDE])
    assert "weave/sm103/abi_types.cuh" in closure.digests
    assert '#include "' not in DISPATCH.read_text(encoding="utf-8")


def test_real_nvcc_dispatch_three_pull_sizes_zero_spill():
    result = ptxas("#include <weave/sm103/dispatch_stage.cuh>\n")
    assert_zero_spill(result, "dispatch")
    assert "dispatch_stage_kernel" in result["log"]
    assert "Used 32 registers" in result["log"]


HOST = r"""
#include <weave/sm103/dispatch_stage.cuh>
using namespace weave::sm103;
extern "C" int sm103_regs(int bytes) { return dispatch_regs_for(bytes); }
extern "C" int sm103_outer_rows(const int* offsets, int expert) {
    return dispatch_output_rows(offsets, expert);
}
extern "C" int sm103_dispatch(const float* x, int hidden, const int* route,
                              const int* offsets, int n_experts, int dedup,
                              float* out, int* unique_tokens, int* expand,
                              int* unique_counts) {
    for (int e = 0; e < n_experts; ++e) {
        int off = offsets[e];
        int count = offsets[e + 1] - off;
        if (count < 0) return -1;
        int u = dispatch_plan(route, off, count, dedup, unique_tokens + off, expand + off);
        unique_counts[e] = u;
        for (int j = 0; j < count; ++j) {
            const float* src = x + static_cast<long long>(
                unique_tokens[off + expand[off + j]]) * hidden;
            float* dst = out + static_cast<long long>(off + j) * hidden;
            for (int k = 0; k < hidden; ++k) dst[k] = src[k];
        }
    }
    return offsets[n_experts];
}
"""


@pytest.fixture(scope="module")
def host_lib(tmp_path_factory):
    return build_host(tmp_path_factory.mktemp("pr10"), "pr10_host", HOST)


def route_of(ids, n_experts):
    offsets = [0]
    route = []
    for expert in range(n_experts):
        route.extend(int(i) for i in np.flatnonzero(ids == expert))
        offsets.append(len(route))
    return np.asarray(route, dtype=np.int32), np.asarray(offsets, dtype=np.int32)


def run_dispatch(host_lib, x, ids, n_experts, dedup):
    tokens, hidden = x.shape
    route, offsets = route_of(ids, n_experts)
    out = np.full_like(x, np.nan)
    unique_tokens = np.full(tokens, -1, dtype=np.int32)
    expand = np.full(tokens, -1, dtype=np.int32)
    unique_counts = np.zeros(n_experts, dtype=np.int32)
    rows = host_lib.sm103_dispatch(fptr(x), hidden, iptr(route), iptr(offsets),
                                   n_experts, dedup, fptr(out), iptr(unique_tokens),
                                   iptr(expand), iptr(unique_counts))
    assert rows == tokens
    return out, offsets, unique_tokens, unique_counts


@pytest.mark.parametrize("spec", ["uniform", "zipf:1.1", "empty_experts", "odd_tail_m"])
@pytest.mark.parametrize("dedup", [0, 1])
def test_dispatch_bit_exact_against_oracle(host_lib, spec, dedup):
    ids = generate_routing(256, 8, spec, seed=3)
    rng = np.random.default_rng(11)
    x = rng.normal(size=(256, 24)).astype(np.float32)
    got, offsets, _unique, _counts = run_dispatch(host_lib, x, ids, 8, dedup)
    expected = oracle.dispatch(x, ids, 8)
    for expert, reference in enumerate(expected):
        assert np.array_equal(got[offsets[expert]:offsets[expert + 1]], reference)
    assert np.array_equal(got, np.concatenate(expected))


def test_dedup_keeps_m_out_equal_to_r_in(host_lib):
    x = np.arange(5 * 4, dtype=np.float32).reshape(5, 4)
    route = np.array([0, 0, 2, 1, 0], dtype=np.int32)
    offsets = np.array([0, 5], dtype=np.int32)
    out0 = np.full_like(x, np.nan)
    out1 = np.full_like(x, np.nan)
    uniq0 = np.full(5, -1, dtype=np.int32)
    uniq1 = np.full(5, -1, dtype=np.int32)
    exp0 = np.full(5, -1, dtype=np.int32)
    exp1 = np.full(5, -1, dtype=np.int32)
    counts0 = np.zeros(1, dtype=np.int32)
    counts1 = np.zeros(1, dtype=np.int32)
    for dedup, out, uniq, exp, counts in ((0, out0, uniq0, exp0, counts0),
                                          (1, out1, uniq1, exp1, counts1)):
        rows = host_lib.sm103_dispatch(fptr(x), 4, iptr(route), iptr(offsets), 1,
                                       dedup, fptr(out), iptr(uniq), iptr(exp),
                                       iptr(counts))
        assert rows == 5
        assert host_lib.sm103_outer_rows(iptr(offsets), 0) == 5
    assert counts0[0] == 5 and counts1[0] == 3
    assert np.array_equal(out0, out1)
    assert np.array_equal(out0, x[route])


def test_empty_and_zero_token_experts(host_lib):
    x = np.ones((6, 8), dtype=np.float32)
    ids = np.array([0, 0, 3, 3, 3, 0], dtype=np.int32)
    got, offsets, unique_tokens, counts = run_dispatch(host_lib, x, ids, 5, 1)
    assert list(offsets) == [0, 3, 3, 3, 6, 6]
    assert list(counts) == [3, 0, 0, 3, 0]
    assert np.all(got[:3] == 1.0) and np.all(got[3:6] == 1.0)
    assert unique_tokens[0] == 0 and unique_tokens[3] == 2


def test_pull_config_is_closed(host_lib):
    assert host_lib.sm103_regs(1024) == 8
    assert host_lib.sm103_regs(2048) == 16
    assert host_lib.sm103_regs(4096) == 32
    for bad in (0, 512, 1536, 3072, 8192):
        assert host_lib.sm103_regs(bad) == 0