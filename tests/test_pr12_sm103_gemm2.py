from pathlib import Path

import numpy as np
import pytest

from sm103_support import (INCLUDE, assert_zero_spill, build_host, fptr, iptr,
                           ptxas)
from weave.jit.include_parser import parse_closure
from weave.testing import oracle
from weave.testing.routing import generate_routing

ROOT = Path(__file__).resolve().parents[1]
GEMM2 = ROOT / "backends" / "sm103" / "include" / "weave" / "sm103" / "gemm2_stage.cuh"


def test_gemm2_header_closure_and_real_nvcc_zero_spill():
    closure = parse_closure(GEMM2, [INCLUDE])
    assert "weave/sm103/ring_buffer.cuh" in closure.digests
    result = ptxas("#include <weave/sm103/gemm2_stage.cuh>\n")
    assert_zero_spill(result, "gemm2")
    assert "gemm2_stage_kernel" in result["log"]


HOST = r"""
#include <weave/sm103/gemm1_swiglu_stage.cuh>
#include <weave/sm103/gemm2_stage.cuh>
using namespace weave::sm103;
extern "C" int sm103_g2_profile(int m, int* out8) {
    Gemm2TileProfile p = gemm2_profile_for_m(m);
    int v[8] = {p.block_m, p.block_n, p.block_k, p.mainloop_stages,
                p.epi_m, p.epi_n, p.epi_k, p.epi_stages};
    for (int i = 0; i < 8; ++i) out8[i] = v[i];
    return gemm2_profile_is_legal(p) ? 1 : 0;
}
extern "C" int sm103_g1_profile_copy(int m, int* out8) {
    GemmTileProfile p = gemm1_profile_for_m(m);
    int v[8] = {p.block_m, p.block_n, p.block_k, p.mainloop_stages,
                p.epi_m, p.epi_n, p.epi_k, p.epi_stages};
    for (int i = 0; i < 8; ++i) out8[i] = v[i];
    return 1;
}
extern "C" int sm103_g2_tiles(int m) { return gemm2_tiles_for(m); }
extern "C" int sm103_pipe_produce(int m, int hidden, int inter, const float* x,
                                  const float* w1, const float* w3, float* ring,
                                  int stride, int* state, int slots, int tile) {
    BoundedRingBuffer rb{ring, stride, slots, L2KBlockDependency{state, slots}};
    return gemm1_swiglu_into_ring(rb, tile, x, m, hidden, inter, w1, w3) ? 1 : 0;
}
extern "C" int sm103_pipe_consume(int m, int inter, int hidden, const float* w2,
                                  float* ring, int stride, int* state, int slots,
                                  int tile, float* out) {
    BoundedRingBuffer rb{ring, stride, slots, L2KBlockDependency{state, slots}};
    if (!rb.read(tile)) return 0;
    gemm2_tile(rb.slot_ptr(tile), m, inter, hidden, w2, out);
    return rb.finish(tile) ? 1 : -1;
}
"""


@pytest.fixture(scope="module")
def host_lib(tmp_path_factory):
    return build_host(tmp_path_factory.mktemp("pr12"), "pr12_host", HOST)


def test_gemm2_profile_is_independent_and_legal(host_lib):
    for m in range(1, 513):
        g2 = np.zeros(8, dtype=np.int32)
        g1 = np.zeros(8, dtype=np.int32)
        assert host_lib.sm103_g2_profile(m, iptr(g2)) == 1
        assert host_lib.sm103_g1_profile_copy(m, iptr(g1)) == 1
        assert tuple(g2) != tuple(g1)
        assert host_lib.sm103_g2_tiles(m) * int(g2[0]) >= m
    assert host_lib.sm103_g2_tiles(512) == 2


def make_problem(seed=5):
    rng = np.random.default_rng(seed)
    hidden, inter, experts, tokens = 12, 8, 4, 24
    x = rng.normal(size=(tokens, hidden)).astype(np.float32)
    ids = generate_routing(tokens, experts, "uniform", seed=seed)
    w1 = rng.normal(scale=0.1, size=(experts, hidden, inter)).astype(np.float32)
    w3 = rng.normal(scale=0.1, size=(experts, hidden, inter)).astype(np.float32)
    w2 = rng.normal(scale=0.1, size=(experts, inter, hidden)).astype(np.float32)
    return x, ids, w1, w3, w2, hidden, inter


def test_ring_consume_release_loop_matches_oracle(host_lib):
    x, ids, w1, w3, w2, hidden, inter = make_problem()
    stages = oracle.moe_forward_staged(x.astype(np.float64), ids,
                                       w1.astype(np.float64), w3.astype(np.float64),
                                       w2.astype(np.float64))
    experts = w1.shape[0]
    slots, stride = 8, 32
    ring = np.zeros((slots, stride), dtype=np.float32)
    state = np.zeros(slots, dtype=np.int32)
    produced = 0
    for expert in range(experts):
        rows = stages.dispatched[expert].astype(np.float32)
        m = len(rows)
        if m == 0:
            continue
        out = np.full((m, hidden), np.nan, dtype=np.float32)
        assert host_lib.sm103_pipe_consume(m, inter, hidden, fptr(w2[expert]),
                                           fptr(ring), stride, iptr(state), slots,
                                           produced, fptr(out)) == 0
        assert host_lib.sm103_pipe_produce(m, hidden, inter, fptr(rows),
                                           fptr(w1[expert]), fptr(w3[expert]),
                                           fptr(ring), stride, iptr(state), slots,
                                           produced) == 1
        assert state[produced] == 1
        assert host_lib.sm103_pipe_consume(m, inter, hidden, fptr(w2[expert]),
                                           fptr(ring), stride, iptr(state), slots,
                                           produced, fptr(out)) == 1
        assert state[produced] == 2
        assert host_lib.sm103_pipe_consume(m, inter, hidden, fptr(w2[expert]),
                                           fptr(ring), stride, iptr(state), slots,
                                           produced, fptr(out)) == 0
        reference = stages.gemm2[expert]
        error = oracle.quantization_error(reference, out)
        assert error["max_rel"] < 1e-5 and error["mean_abs"] < 1e-6
        produced += 1


def test_zero_row_consumer_still_releases_slot(host_lib):
    hidden, inter, slots, stride = 4, 3, 2, 4
    ring = np.zeros((slots, stride), dtype=np.float32)
    state = np.zeros(slots, dtype=np.int32)
    w2 = np.ones((inter, hidden), dtype=np.float32)
    out = np.full((1, hidden), 7.0, dtype=np.float32)
    x = np.zeros((1, hidden), dtype=np.float32)
    w1 = np.zeros((hidden, inter), dtype=np.float32)
    w3 = np.zeros((hidden, inter), dtype=np.float32)
    assert host_lib.sm103_pipe_produce(0, hidden, inter, fptr(x), fptr(w1), fptr(w3),
                                       fptr(ring), stride, iptr(state), slots, 0) == 1
    assert host_lib.sm103_pipe_consume(0, inter, hidden, fptr(w2), fptr(ring), stride,
                                       iptr(state), slots, 0, fptr(out)) == 1
    assert state[0] == 2
    assert np.all(out == 7.0)