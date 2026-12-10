from pathlib import Path

import numpy as np
import pytest

from backends.sm103.launcher import Sm103Launcher, plan_header
from sm103_support import (INCLUDE, assert_zero_spill, build_host, fptr, iptr,
                           ptxas)
from weave.jit.include_parser import parse_closure
from weave.plan import WeavePlan
from weave.profiles.loader import load_profile_by_hw
from weave.testing import oracle
from weave.testing.routing import expert_histogram, generate_routing

ROOT = Path(__file__).resolve().parents[1]
MEGAKERNEL = ROOT / "backends" / "sm103" / "include" / "weave" / "sm103" / "megakernel_entry.cuh"
STAGES = ("abi_types", "dispatch_stage", "gemm1_swiglu_stage", "gemm2_stage",
          "ring_buffer", "scatter_combine", "scheduler_formula", "spatial_scatter",
          "temporal_sm0_fifo")


def test_megakernel_closure_is_complete_and_angle_bracket_clean():
    closure = parse_closure(MEGAKERNEL, [INCLUDE])
    assert len(closure.files) == len(STAGES) + 1
    for stage in STAGES:
        assert f"weave/sm103/{stage}.cuh" in closure.digests
    text = MEGAKERNEL.read_text(encoding="utf-8")
    assert '#include "' not in text
    assert "\t" not in text


def test_real_nvcc_full_megakernel_zero_spill():
    result = ptxas("#include <weave/sm103/megakernel_entry.cuh>\n")
    assert_zero_spill(result, "megakernel")
    assert "weave_sm103_megakernel" in result["log"]


HOST = r"""
#include <weave/sm103/megakernel_entry.cuh>
using namespace weave::sm103;
extern "C" int sm103_block_m(int m) { return gemm1_profile_for_m(m).block_m; }
extern "C" int sm103_formula_count(const int* m_e, int n) {
    return formula_task_count(m_e, n);
}
extern "C" int sm103_formula_at(const int* m_e, int n, int index, int* expert, int* tile) {
    return formula_task_at(m_e, n, index, expert, tile) ? 1 : 0;
}
extern "C" int sm103_formula_index(const int* m_e, int n, int expert, int tile) {
    return formula_index_of(m_e, n, expert, tile);
}
extern "C" int sm103_pipeline(const float* x, int n_tokens, int hidden,
                              const int* route, const int* offsets, const int* m_e,
                              int n_experts, const float* w1, const float* w3,
                              const float* w2, const float* gates, int inter,
                              int dedup, int reg_bytes, int ring_slots, int g,
                              float* dispatch_out, int* unique, int* expand,
                              int* uniq_counts, float* routed, float* ring_data,
                              int* ring_state, int* signal, float* out) {
    int stride = 0;
    for (int e = 0; e < n_experts; ++e) {
        int need = gemm1_profile_for_m(m_e[e]).block_m * inter;
        if (need > stride) stride = need;
    }
    int total = formula_task_count(m_e, n_experts);
    for (int task = 0; task < total; ++task) {
        int e = 0, tile = 0;
        if (!formula_task_at(m_e, n_experts, task, &e, &tile)) return -3;
        int m = m_e[e];
        int bm = gemm1_profile_for_m(m).block_m;
        int row0 = tile * bm;
        int rows = m - row0;
        if (rows > bm) rows = bm;
        int off = offsets[e];
        uniq_counts[e] = dispatch_plan(route, off, m, dedup, unique + off, expand + off);
        for (int j = 0; j < m; ++j) {
            const float* src = x + static_cast<long long>(
                unique[off + expand[off + j]]) * hidden;
            float* dst = dispatch_out + static_cast<long long>(off + j) * hidden;
            for (int k = 0; k < hidden; ++k) dst[k] = src[k];
        }
        BoundedRingBuffer ring{ring_data, stride, ring_slots,
                               L2KBlockDependency{ring_state, ring_slots}};
        const float* w1e = w1 + static_cast<long long>(e) * hidden * inter;
        const float* w3e = w3 + static_cast<long long>(e) * hidden * inter;
        const float* w2e = w2 + static_cast<long long>(e) * inter * hidden;
        const float* tok = dispatch_out + static_cast<long long>(off + row0) * hidden;
        if (!gemm1_swiglu_into_ring(ring, task, tok, rows, hidden, inter, w1e, w3e)) {
            return -1;
        }
        float* row_out = routed + static_cast<long long>(off + row0) * hidden;
        if (!gemm2_consume_ring(ring, task, rows, inter, hidden, w2e, row_out)) {
            return -2;
        }
        for (int r = 0; r < rows; ++r) {
            int token = route[off + row0 + r];
            float weight = gates ? gates[token] : 1.0f;
            combine_accumulate(row_out + static_cast<long long>(r) * hidden,
                               out + static_cast<long long>(token) * hidden,
                               hidden, weight);
        }
    }
    for (int t = 0; t < n_tokens; t += g) scatter_signal_chunk(signal, t, g);
    return total;
}
"""


@pytest.fixture(scope="module")
def host_lib(tmp_path_factory):
    return build_host(tmp_path_factory.mktemp("pr14"), "pr14_host", HOST)


def test_formula_scheduler_is_a_complete_bijection(host_lib):
    rng = np.random.default_rng(13)
    for trial in range(12):
        experts = 1 + trial % 7
        m_e = rng.integers(0, 300, size=experts, dtype=np.int32)
        m_e[0] = 512 if trial % 3 == 0 else m_e[0]
        m_e[-1] = 0 if trial % 4 == 0 else m_e[-1]
        expected = 0
        for e, m in enumerate(m_e):
            expected += max(1, (int(m) + host_lib.sm103_block_m(int(m)) - 1)
                            // host_lib.sm103_block_m(int(m))) if m else 0
        count = host_lib.sm103_formula_count(iptr(m_e), experts)
        assert count == expected
        seen = set()
        for index in range(count):
            expert = np.zeros(1, dtype=np.int32)
            tile = np.zeros(1, dtype=np.int32)
            assert host_lib.sm103_formula_at(iptr(m_e), experts, index,
                                             iptr(expert), iptr(tile)) == 1
            seen.add((int(expert[0]), int(tile[0])))
            assert host_lib.sm103_formula_index(
                iptr(m_e), experts, int(expert[0]), int(tile[0])) == index
        assert len(seen) == count
        for e, m in enumerate(m_e):
            tiles = 0 if m == 0 else (int(m) + host_lib.sm103_block_m(int(m)) - 1) // host_lib.sm103_block_m(int(m))
            assert {(e, t) for t in range(tiles)} <= seen
        expert = np.zeros(1, dtype=np.int32)
        tile = np.zeros(1, dtype=np.int32)
        assert host_lib.sm103_formula_at(iptr(m_e), experts, count,
                                         iptr(expert), iptr(tile)) == 0


def geometry(ids, n_experts):
    offsets = [0]
    route = []
    for expert in range(n_experts):
        route.extend(int(i) for i in np.flatnonzero(ids == expert))
        offsets.append(len(route))
    return (np.asarray(route, dtype=np.int32), np.asarray(offsets, dtype=np.int32),
            expert_histogram(ids, n_experts).astype(np.int32))


@pytest.mark.parametrize("spec", ["uniform", "zipf:1.1", "empty_experts", "odd_tail_m"])
def test_end_to_end_vertical_slice_matches_oracle(host_lib, spec):
    tokens, experts, hidden, inter = 100, 6, 16, 12
    rng = np.random.default_rng(17)
    x = rng.normal(size=(tokens, hidden)).astype(np.float32)
    ids = generate_routing(tokens, experts, spec, seed=17)
    w1 = rng.normal(scale=0.1, size=(experts, hidden, inter)).astype(np.float32)
    w3 = rng.normal(scale=0.1, size=(experts, hidden, inter)).astype(np.float32)
    w2 = rng.normal(scale=0.1, size=(experts, inter, hidden)).astype(np.float32)
    gates = rng.uniform(0.5, 1.0, size=tokens).astype(np.float32)
    route, offsets, m_e = geometry(ids, experts)
    slots, g = 8, 16
    stride = max(host_lib.sm103_block_m(int(m)) for m in m_e) * inter
    dispatch_out = np.zeros((tokens, hidden), dtype=np.float32)
    unique = np.full(tokens, -1, dtype=np.int32)
    expand = np.full(tokens, -1, dtype=np.int32)
    uniq_counts = np.zeros(experts, dtype=np.int32)
    routed = np.full((tokens, hidden), np.nan, dtype=np.float32)
    ring = np.zeros((slots, stride), dtype=np.float32)
    state = np.zeros(slots, dtype=np.int32)
    signal = np.zeros(1, dtype=np.int32)
    out = np.zeros((tokens, hidden), dtype=np.float32)
    total = host_lib.sm103_pipeline(
        fptr(x), tokens, hidden, iptr(route), iptr(offsets), iptr(m_e), experts,
        fptr(w1), fptr(w3), fptr(w2), fptr(gates), inter, 0, 2048, slots, g,
        fptr(dispatch_out), iptr(unique), iptr(expand), iptr(uniq_counts),
        fptr(routed), fptr(ring), iptr(state), iptr(signal), fptr(out))
    expected_total = sum(0 if int(m) == 0 else (int(m) + host_lib.sm103_block_m(int(m)) - 1) // host_lib.sm103_block_m(int(m)) for m in m_e)
    assert total == expected_total
    assert int(signal[0]) == (tokens + g - 1) // g
    reference = oracle.moe_forward(x.astype(np.float64), ids, w1.astype(np.float64),
                                   w3.astype(np.float64), w2.astype(np.float64),
                                   gates.astype(np.float64))
    error = oracle.quantization_error(reference, out)
    assert error["max_rel"] < 2e-5
    assert error["mean_abs"] < 1e-6


def test_launcher_packs_plan_and_compiles_zero_spill(tmp_path):
    plan = WeavePlan(dedup_mode=1, reg_pull_bytes=4096, warp_split="8d4n8e",
                     comm_sms=16, v_head=8, scatter_owner="comm_only")
    header = plan_header(plan, n_experts=8, n_tokens=64, hidden=32, inter=16,
                         ring_slots=8, ready_group=4, scheduler_mode=0)
    assert header["dedup_mode"] == 1 and header["reg_pull_bytes"] == 4096
    assert header["warp_split_code"] == 2 and header["scatter_owner_code"] == 2
    assert header["scheduler_mode"] == 0 and header["ready_group"] == 4
    model = type("Model", (), {"parallel_units": 148})()
    assert plan_header(plan, n_experts=8, n_tokens=64, hidden=32, inter=16,
                       ring_slots=8, cost_model=model)["ring_slots"] == 8
    with pytest.raises(ValueError):
        plan_header(plan, n_experts=8, n_tokens=64, hidden=32, inter=16,
                    ring_slots=8, cost_model=type("Model", (), {"parallel_units": 2})())
    for bad in ({"ring_slots": 0}, {"ready_group": 0}, {"scheduler_mode": 2}):
        kwargs = {"n_experts": 8, "n_tokens": 64, "hidden": 32, "inter": 16,
                  "ring_slots": 8}
        kwargs.update(bad)
        with pytest.raises(ValueError):
            plan_header(plan, **kwargs)
    b300 = load_profile_by_hw("sm103_nvidia_b300_148sm_ep2")
    assert b300.hw_id == "sm103_nvidia_b300_148sm_ep2"
    launcher = Sm103Launcher(cache_dir=tmp_path)
    first = launcher.compile()
    assert first.spill_bytes == 0 and first.artifact.suffix == ".cubin"
    assert launcher.compile().cached is True
    registry = launcher.register_plugin()
    assert registry["sm103"]["entry"] == "weave_sm103_megakernel"
    assert registry["sm103"]["arch"] == "sm_103a"