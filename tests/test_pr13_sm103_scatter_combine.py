from pathlib import Path

import numpy as np
import pytest

from sm103_support import (INCLUDE, assert_zero_spill, build_host, fptr, iptr,
                           ptxas)
from weave.jit.include_parser import parse_closure
from weave.testing import oracle
from weave.testing.routing import generate_routing

ROOT = Path(__file__).resolve().parents[1]
SCATTER = ROOT / "backends" / "sm103" / "include" / "weave" / "sm103" / "scatter_combine.cuh"


def test_scatter_header_closure_and_real_nvcc_zero_spill():
    closure = parse_closure(SCATTER, [INCLUDE])
    assert "weave/sm103/abi_types.cuh" in closure.digests
    result = ptxas("#include <weave/sm103/scatter_combine.cuh>\n")
    assert_zero_spill(result, "scatter")
    assert "scatter_combine_kernel" in result["log"]


HOST = r"""
#include <weave/sm103/scatter_combine.cuh>
using namespace weave::sm103;
extern "C" int sm103_scatter_chunks(int n_tokens, int g) {
    return scatter_chunk_count(n_tokens, g);
}
extern "C" int sm103_scatter_signals(int n_tokens, int g, int* counter) {
    *counter = 0;
    int signals = 0;
    for (int t = 0; t < n_tokens; ++t) {
        signals += scatter_signal_chunk(counter, t, g) ? 1 : 0;
    }
    return signals;
}
extern "C" int sm103_staging_ok(int code) { return scatter_staging_valid(code) ? 1 : 0; }
extern "C" int sm103_staging_class(int code) {
    if (scatter_staging_uses_regs(code)) return 0;
    if (scatter_staging_uses_smem(code)) return 1;
    if (scatter_staging_uses_hbm(code)) return 2;
    return -1;
}
extern "C" int sm103_epilogue_rows(int rows, int owner) {
    return scatter_epilogue_rows(rows, owner);
}
extern "C" void sm103_scatter_tail(const float* routed, const int* route,
                                   const float* weights, int rows, int width,
                                   float* out) {
    scatter_combine_tail(routed, route, weights, rows, width, out);
}
"""


@pytest.fixture(scope="module")
def host_lib(tmp_path_factory):
    return build_host(tmp_path_factory.mktemp("pr13"), "pr13_host", HOST)


def test_g_token_chunks_emit_exactly_one_signal(host_lib):
    for tokens, g in ((4096, 128), (1000, 64), (129, 64), (1, 128), (4096, 4096)):
        chunks = (tokens + g - 1) // g
        counter = np.zeros(1, dtype=np.int32)
        signals = host_lib.sm103_scatter_signals(tokens, g, iptr(counter))
        assert host_lib.sm103_scatter_chunks(tokens, g) == chunks
        assert signals == chunks
        assert int(counter[0]) == chunks
    assert host_lib.sm103_scatter_chunks(129, 64) == 3
    counter = np.zeros(1, dtype=np.int32)
    assert host_lib.sm103_scatter_signals(1000, 0, iptr(counter)) == 0
    assert int(counter[0]) == 0


def test_three_staging_modes_and_binary_epilogue_owner(host_lib):
    assert [host_lib.sm103_staging_ok(c) for c in (0, 1, 2)] == [1, 1, 1]
    assert [host_lib.sm103_staging_class(c) for c in (0, 1, 2)] == [0, 1, 2]
    assert host_lib.sm103_staging_ok(3) == 0
    assert host_lib.sm103_staging_ok(-1) == 0
    assert host_lib.sm103_epilogue_rows(100, 1) == 100
    assert host_lib.sm103_epilogue_rows(100, 2) == 0
    assert host_lib.sm103_epilogue_rows(100, 0) == 0


def problem(spec, seed=7, experts=6, tokens=100, hidden=8, inter=6):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(tokens, hidden))
    ids = generate_routing(tokens, experts, spec, seed=seed)
    w1 = rng.normal(scale=0.1, size=(experts, hidden, inter))
    w3 = rng.normal(scale=0.1, size=(experts, hidden, inter))
    w2 = rng.normal(scale=0.1, size=(experts, inter, hidden))
    gates = rng.uniform(0.5, 1.0, size=tokens)
    return x, ids, w1, w3, w2, gates


@pytest.mark.parametrize("spec", ["uniform", "zipf:1.1", "empty_experts", "odd_tail_m"])
def test_tail_combine_matches_oracle_end_to_end(host_lib, spec):
    x, ids, w1, w3, w2, gates = problem(spec)
    stages = oracle.moe_forward_staged(x, ids, w1, w3, w2, gates)
    experts = w1.shape[0]
    routed = np.concatenate([rows for rows in stages.gemm2]).astype(np.float32)
    route = np.concatenate([np.flatnonzero(ids == expert) for expert in range(experts)])
    assert routed.shape[0] == route.shape[0] == len(ids)
    weights = gates[route].astype(np.float32)
    out = np.zeros((len(ids), x.shape[1]), dtype=np.float32)
    host_lib.sm103_scatter_tail(fptr(routed), iptr(route.astype(np.int32)),
                                fptr(weights), len(route), x.shape[1], fptr(out))
    reference = oracle.moe_forward(x, ids, w1, w3, w2, gates)
    error = oracle.quantization_error(reference, out)
    assert error["max_rel"] < 1e-5
    assert error["mean_abs"] < 1e-7


def test_tail_supports_topk_weighted_sum(host_lib):
    rng = np.random.default_rng(3)
    rows, width = 6, 5
    routed = rng.normal(size=(rows, width)).astype(np.float32)
    route = np.array([0, 1, 0, 2, 1, 0], dtype=np.int32)
    weights = np.array([0.2, 0.3, 0.5, 0.7, 0.1, 0.4], dtype=np.float32)
    out = np.zeros((3, width), dtype=np.float32)
    host_lib.sm103_scatter_tail(fptr(routed), iptr(route), fptr(weights), rows, width,
                                fptr(out))
    expected = np.zeros((3, width), dtype=np.float64)
    for j in range(rows):
        expected[route[j]] += np.float64(weights[j]) * routed[j].astype(np.float64)
    assert np.allclose(out, expected, atol=1e-7, rtol=0.0)