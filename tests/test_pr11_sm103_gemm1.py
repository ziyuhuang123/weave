from pathlib import Path

import numpy as np
import pytest

from sm103_support import (INCLUDE, assert_zero_spill, build_host, fptr, iptr,
                           ptxas)
from weave.jit.include_parser import parse_closure
from weave.testing import oracle

ROOT = Path(__file__).resolve().parents[1]
GEMM1 = ROOT / "backends" / "sm103" / "include" / "weave" / "sm103" / "gemm1_swiglu_stage.cuh"


def test_gemm1_header_closure_and_real_nvcc_zero_spill():
    closure = parse_closure(GEMM1, [INCLUDE])
    assert "weave/sm103/ring_buffer.cuh" in closure.digests
    result = ptxas("#include <weave/sm103/gemm1_swiglu_stage.cuh>\n")
    assert_zero_spill(result, "gemm1")
    assert "gemm1_swiglu_kernel" in result["log"]


HOST = r"""
#include <weave/sm103/gemm1_swiglu_stage.cuh>
using namespace weave::sm103;
extern "C" int sm103_g1_profile(int m, int* out8) {
    GemmTileProfile p = gemm1_profile_for_m(m);
    int v[8] = {p.block_m, p.block_n, p.block_k, p.mainloop_stages,
                p.epi_m, p.epi_n, p.epi_k, p.epi_stages};
    for (int i = 0; i < 8; ++i) out8[i] = v[i];
    return profile_is_legal(p) ? 1 : 0;
}
extern "C" int sm103_g1_tiles(int m) { return gemm1_tiles_for(m); }
extern "C" void sm103_g1(int m, int hidden, int inter, const float* tokens,
                         const float* w1, const float* w3, float* out) {
    gemm1_swiglu_tile(tokens, m, hidden, inter, w1, w3, out);
}
extern "C" int sm103_g1_ring(int m, int hidden, int inter, const float* tokens,
                             const float* w1, const float* w3, float* data,
                             int stride, int* state, int slots, int tile) {
    BoundedRingBuffer ring{data, stride, slots, L2KBlockDependency{state, slots}};
    return gemm1_swiglu_into_ring(ring, tile, tokens, m, hidden, inter, w1, w3) ? 1 : 0;
}
extern "C" int sm103_g1_release(int* state, int slots, int tile) {
    L2KBlockDependency dep{state, slots};
    return dep.release(tile) ? 1 : 0;
}
"""


@pytest.fixture(scope="module")
def host_lib(tmp_path_factory):
    return build_host(tmp_path_factory.mktemp("pr11"), "pr11_host", HOST)


def profile(host_lib, m):
    out = np.zeros(8, dtype=np.int32)
    assert host_lib.sm103_g1_profile(m, iptr(out)) == 1
    return tuple(int(v) for v in out)


def test_m_to_blockm_profiles_cover_1_to_512_without_truncation(host_lib):
    seen = set()
    for m in range(1, 513):
        p = profile(host_lib, m)
        assert all(v > 0 for v in p)
        assert p[0] >= min(m, 256)
        assert host_lib.sm103_g1_tiles(m) * p[0] >= m
        seen.add(p)
    assert len(seen) == 7
    assert profile(host_lib, 64)[0] == 64
    assert profile(host_lib, 65)[0] == 80
    assert profile(host_lib, 128)[0] == 128
    assert profile(host_lib, 129)[0] == 192
    assert profile(host_lib, 192)[0] == 192
    assert profile(host_lib, 193)[0] == 256
    assert host_lib.sm103_g1_tiles(512) == 2


@pytest.mark.parametrize("tokens,hidden,inter", [(1, 8, 4), (5, 16, 8), (9, 32, 12)])
def test_gemm1_swiglu_matches_oracle(host_lib, tokens, hidden, inter):
    rng = np.random.default_rng(tokens + hidden)
    x = rng.normal(size=(tokens, hidden)).astype(np.float32)
    w1 = rng.normal(scale=0.1, size=(hidden, inter)).astype(np.float32)
    w3 = rng.normal(scale=0.1, size=(hidden, inter)).astype(np.float32)
    got = np.full((tokens, inter), np.nan, dtype=np.float32)
    host_lib.sm103_g1(tokens, hidden, inter, fptr(x), fptr(w1), fptr(w3), fptr(got))
    reference = oracle.gemm1_swiglu(x.astype(np.float64), w1.astype(np.float64),
                                    w3.astype(np.float64))
    error = oracle.quantization_error(reference, got)
    assert error["max_rel"] < 1e-5
    assert error["max_abs"] < 1e-4
    assert error["mean_abs"] < 1e-6


def test_gemm1_advances_ring_writer_and_rejects_full_slot(host_lib):
    tokens, hidden, inter = 5, 6, 4
    rng = np.random.default_rng(21)
    x = rng.normal(size=(tokens, hidden)).astype(np.float32)
    w1 = rng.normal(scale=0.1, size=(hidden, inter)).astype(np.float32)
    w3 = rng.normal(scale=0.1, size=(hidden, inter)).astype(np.float32)
    slots, stride = 4, 24
    ring = np.zeros((slots, stride), dtype=np.float32)
    state = np.zeros(slots, dtype=np.int32)
    expected = np.full((tokens, inter), np.nan, dtype=np.float32)
    host_lib.sm103_g1(tokens, hidden, inter, fptr(x), fptr(w1), fptr(w3), fptr(expected))
    assert host_lib.sm103_g1_ring(tokens, hidden, inter, fptr(x), fptr(w1), fptr(w3),
                                  fptr(ring), stride, iptr(state), slots, 0) == 1
    assert host_lib.sm103_g1_ring(tokens, hidden, inter, fptr(x), fptr(w1), fptr(w3),
                                  fptr(ring), stride, iptr(state), slots, 1) == 1
    assert list(state) == [1, 1, 0, 0]
    assert np.array_equal(ring[0, :tokens * inter].reshape(tokens, inter), expected)
    assert np.array_equal(ring[1, :tokens * inter].reshape(tokens, inter), expected)
    assert host_lib.sm103_g1_ring(tokens, hidden, inter, fptr(x), fptr(w1), fptr(w3),
                                  fptr(ring), stride, iptr(state), slots, 0) == 0
    assert host_lib.sm103_g1_release(iptr(state), slots, 0) == 1
    assert state[0] == 2 and state[1] == 1
    assert host_lib.sm103_g1_ring(tokens, hidden, inter, fptr(x), fptr(w1), fptr(w3),
                                  fptr(ring), stride, iptr(state), slots, 4) == 1
    assert state[0] == 3