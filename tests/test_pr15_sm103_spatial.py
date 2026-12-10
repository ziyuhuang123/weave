from pathlib import Path

import numpy as np
import pytest

from backends.sm103.launcher import REGS_PER_SM, spatial_plan, warp_recipe
from sm103_support import (INCLUDE, assert_zero_spill, build_host, fptr, iptr,
                           ptxas)
from weave.jit.include_parser import parse_closure
from weave.plan import WeavePlan
from weave.testing import oracle
from weave.testing.routing import expert_histogram, generate_routing

ROOT = Path(__file__).resolve().parents[1]
SPATIAL = ROOT / "backends" / "sm103" / "include" / "weave" / "sm103" / "spatial_scatter.cuh"


def test_spatial_header_closure_and_both_recipes_zero_spill():
    closure = parse_closure(SPATIAL, [INCLUDE])
    assert "weave/sm103/scatter_combine.cuh" in closure.digests
    result = ptxas("#include <weave/sm103/spatial_scatter.cuh>\n")
    assert_zero_spill(result, "spatial")
    assert "spatial_probe_4d4n8e" in result["log"]
    assert "spatial_probe_8d4n8e" in result["log"]
    assert result["log"].count("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads") >= 2


HOST = r"""
#include <weave/sm103/megakernel_entry.cuh>
using namespace weave::sm103;
extern "C" int sm103_recipe_total(int dw, int nw, int ew, int dr, int nr, int er) {
    WarpRecipe r{dw, nw, ew, dr, nr, er};
    return static_cast<int>(recipe_register_total(r));
}
extern "C" int sm103_recipe_fits(int dw, int nw, int ew, int dr, int nr, int er) {
    WarpRecipe r{dw, nw, ew, dr, nr, er};
    return recipe_fits_sm(r) ? 1 : 0;
}
extern "C" int sm103_recipe_threads(int dw, int nw, int ew, int dr, int nr, int er) {
    WarpRecipe r{dw, nw, ew, dr, nr, er};
    return recipe_threads(r);
}
extern "C" int sm103_split_ok(int dispatch_sms, int scatter_sms, int total_sms) {
    SpatialSplit s{dispatch_sms, scatter_sms};
    return spatial_split_valid(s, total_sms) ? 1 : 0;
}
extern "C" int sm103_split_asym(int dispatch_sms, int scatter_sms) {
    SpatialSplit s{dispatch_sms, scatter_sms};
    return spatial_is_asymmetric(s) ? 1 : 0;
}
extern "C" int sm103_owner_binary(int code) { return scatter_owner_binary(code) ? 1 : 0; }
extern "C" int sm103_owner_epilogue(int code) { return scatter_owner_uses_epilogue(code) ? 1 : 0; }
extern "C" int sm103_owner_comm(int code) { return scatter_owner_uses_comm(code) ? 1 : 0; }
extern "C" int sm103_owner_resolve(int code, int comm_sms) {
    return resolve_spatial_owner(code, comm_sms);
}
extern "C" int sm103_queue_roundtrip(int capacity, int items) {
    if (capacity <= 0 || capacity > 128 || items <= 0 || items > 512) return -1;
    int slots[128];
    for (int i = 0; i < 128; ++i) slots[i] = -1;
    int head = 0, tail = 0;
    ScatterQueue q{slots, &head, &tail, capacity};
    for (int i = 0; i < items; ++i) {
        if (!q.push(i)) return -2;
        int value = -1;
        if (!q.pop(&value)) return -3;
        if (value != i) return -4;
    }
    for (int i = 0; i < capacity; ++i) {
        if (!q.push(i + 100)) return -5;
    }
    int value = -1;
    if (q.push(999)) return -6;
    for (int i = 0; i < capacity; ++i) {
        if (!q.pop(&value) || value != i + 100) return -7;
    }
    return q.pop(&value) ? -8 : 1;
}
static void scatter_rows(const float* routed, int hidden, int row_base,
                         const int* route, const float* gates, int rows, int owner,
                         int* qslots, int* qhead, int* qtail, int qcap, float* out) {
    if (owner == kScatterOwnerEpilogueOnly) {
        for (int r = 0; r < rows; ++r) {
            int index = row_base + r;
            int token = route[index];
            float weight = gates ? gates[token] : 1.0f;
            combine_accumulate(routed + static_cast<long long>(index) * hidden,
                               out + static_cast<long long>(token) * hidden, hidden,
                               weight);
        }
    } else {
        *qhead = 0;
        *qtail = 0;
        ScatterQueue q{qslots, qhead, qtail, qcap};
        for (int r = 0; r < rows; ++r) q.push(row_base + r);
        int index = 0;
        while (q.pop(&index)) {
            int token = route[index];
            float weight = gates ? gates[token] : 1.0f;
            combine_accumulate(routed + static_cast<long long>(index) * hidden,
                               out + static_cast<long long>(token) * hidden, hidden,
                               weight);
        }
    }
}
extern "C" int sm103_pipeline_owner(const float* x, int n_tokens, int hidden,
                                    const int* route, const int* offsets,
                                    const int* m_e, int n_experts, const float* w1,
                                    const float* w3, const float* w2, const float* gates,
                                    int inter, int owner, int ring_slots, int g,
                                    float* dispatch_out, float* routed, float* ring_data,
                                    int* ring_state, float* out, int* qslots,
                                    int* qhead, int* qtail, int qcap) {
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
        for (int j = 0; j < m; ++j) {
            const float* src = x + static_cast<long long>(route[off + j]) * hidden;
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
        scatter_rows(routed, hidden, off + row0, route, gates, rows, owner, qslots,
                     qhead, qtail, qcap, out);
    }
    for (int t = 0; t < n_tokens; t += g) scatter_signal_chunk(&qslots[0], t, g);
    return total;
}
"""


@pytest.fixture(scope="module")
def host_lib(tmp_path_factory):
    return build_host(tmp_path_factory.mktemp("pr15"), "pr15_host", HOST)


def test_spatial_split_accepts_asymmetric_d_and_k(host_lib):
    assert host_lib.sm103_split_ok(8, 4, 148) == 1
    assert host_lib.sm103_split_ok(4, 8, 148) == 1
    assert host_lib.sm103_split_ok(8, 8, 148) == 1
    assert host_lib.sm103_split_ok(0, 4, 148) == 1
    assert host_lib.sm103_split_ok(8, 0, 148) == 1
    assert host_lib.sm103_split_asym(8, 4) == 1
    assert host_lib.sm103_split_asym(8, 8) == 0
    assert host_lib.sm103_split_ok(148, 1, 148) == 0
    assert host_lib.sm103_split_ok(-1, 4, 148) == 0
    assert host_lib.sm103_split_ok(0, 0, 148) == 0


def test_register_budget_check_is_active(host_lib):
    total_4d = host_lib.sm103_recipe_total(4, 4, 8, 96, 72, 168)
    total_8d = host_lib.sm103_recipe_total(8, 4, 8, 64, 56, 192)
    total_tuned = host_lib.sm103_recipe_total(8, 4, 8, 64, 56, 160)
    assert total_4d == 64512 and total_4d <= REGS_PER_SM
    assert total_8d == 72704 and total_8d > REGS_PER_SM
    assert total_tuned == 64512 and total_tuned <= REGS_PER_SM
    assert host_lib.sm103_recipe_fits(4, 4, 8, 96, 72, 168) == 1
    assert host_lib.sm103_recipe_fits(8, 4, 8, 64, 56, 192) == 0
    assert host_lib.sm103_recipe_fits(8, 4, 8, 64, 56, 160) == 1
    assert host_lib.sm103_recipe_threads(4, 4, 8, 96, 72, 168) == 512
    assert host_lib.sm103_recipe_threads(8, 4, 8, 64, 56, 192) == 640


def test_binary_scatter_ownership_has_no_mixed_path(host_lib):
    assert host_lib.sm103_owner_binary(1) == 1
    assert host_lib.sm103_owner_binary(2) == 1
    assert host_lib.sm103_owner_binary(0) == 0
    assert host_lib.sm103_owner_binary(3) == 0
    for owner in (1, 2):
        assert host_lib.sm103_owner_epilogue(owner) + host_lib.sm103_owner_comm(owner) == 1
    assert host_lib.sm103_owner_epilogue(1) == 1 and host_lib.sm103_owner_comm(1) == 0
    assert host_lib.sm103_owner_comm(2) == 1 and host_lib.sm103_owner_epilogue(2) == 0
    assert host_lib.sm103_owner_resolve(0, 0) == 1
    assert host_lib.sm103_owner_resolve(0, 8) == 2
    assert host_lib.sm103_owner_resolve(3, 8) == 0


def test_lock_free_queue_roundtrips_and_wraps(host_lib):
    assert host_lib.sm103_queue_roundtrip(3, 50) == 1
    assert host_lib.sm103_queue_roundtrip(1, 7) == 1
    assert host_lib.sm103_queue_roundtrip(64, 64) == 1


def test_launcher_spatial_plan_and_warp_recipes():
    comm = WeavePlan(comm_sms=4, scatter_owner="comm_only", warp_split="8d4n8e")
    split = spatial_plan(comm)
    assert split["dispatch_sms"] == 144 and split["scatter_sms"] == 4
    assert split["owner"] == "comm_only" and split["asymmetric"] is True
    assert split["recipe"]["tuned"] is True
    assert split["recipe"]["register_total"] <= REGS_PER_SM
    plain = spatial_plan(WeavePlan())
    assert plain["dispatch_sms"] == 148 and plain["scatter_sms"] == 0
    assert plain["owner"] == "epilogue_only"
    explicit = spatial_plan(WeavePlan(scatter_owner="comm_only"), dispatch_sms=8,
                            scatter_sms=4)
    assert explicit["dispatch_sms"] == 8 and explicit["scatter_sms"] == 4
    assert warp_recipe("4d4n8e")["register_total"] == 64512
    assert warp_recipe("8d4n8e")["epilogue_regs"] == 164
    assert warp_recipe("8d4n8e")["register_total"] == 65536
    with pytest.raises(ValueError):
        spatial_plan(WeavePlan(), scatter_sms=200)
    assert warp_recipe("auto")["register_total"] == 64512
    with pytest.raises(ValueError):
        warp_recipe("16d4n8e")


def test_comm_only_and_epilogue_only_outputs_are_identical(host_lib):
    tokens, experts, hidden, inter = 80, 5, 12, 8
    rng = np.random.default_rng(31)
    x = rng.normal(size=(tokens, hidden)).astype(np.float32)
    ids = generate_routing(tokens, experts, "zipf:1.1", seed=31)
    w1 = rng.normal(scale=0.1, size=(experts, hidden, inter)).astype(np.float32)
    w3 = rng.normal(scale=0.1, size=(experts, hidden, inter)).astype(np.float32)
    w2 = rng.normal(scale=0.1, size=(experts, inter, hidden)).astype(np.float32)
    gates = rng.uniform(0.5, 1.0, size=tokens).astype(np.float32)
    offsets = [0]
    route = []
    for expert in range(experts):
        route.extend(int(i) for i in np.flatnonzero(ids == expert))
        offsets.append(len(route))
    route = np.asarray(route, dtype=np.int32)
    offsets = np.asarray(offsets, dtype=np.int32)
    m_e = expert_histogram(ids, experts).astype(np.int32)
    slots, g = 8, 16
    stride = max(host_lib_block_m(host_lib, int(m)) for m in m_e) * inter
    outputs = []
    for owner in (1, 2):
        dispatch_out = np.zeros((tokens, hidden), dtype=np.float32)
        routed = np.zeros((tokens, hidden), dtype=np.float32)
        ring = np.zeros((slots, stride), dtype=np.float32)
        state = np.zeros(slots, dtype=np.int32)
        out = np.zeros((tokens, hidden), dtype=np.float32)
        queue = np.zeros(tokens + 1, dtype=np.int32)
        head = np.zeros(17, dtype=np.int32)
        tail = np.zeros(17, dtype=np.int32)
        total = host_lib.sm103_pipeline_owner(
            fptr(x), tokens, hidden, iptr(route), iptr(offsets), iptr(m_e), experts,
            fptr(w1), fptr(w3), fptr(w2), fptr(gates), inter, owner, slots, g,
            fptr(dispatch_out), fptr(routed), fptr(ring), iptr(state), fptr(out),
            iptr(queue), iptr(head), iptr(tail), tokens + 1)
        assert total == sum(0 if int(m) == 0 else (int(m) + host_lib_block_m(host_lib, int(m)) - 1) // host_lib_block_m(host_lib, int(m)) for m in m_e)
        outputs.append(out)
    assert np.array_equal(outputs[0], outputs[1])
    reference = oracle.moe_forward(x.astype(np.float64), ids, w1.astype(np.float64),
                                   w3.astype(np.float64), w2.astype(np.float64),
                                   gates.astype(np.float64))
    error = oracle.quantization_error(reference, outputs[0])
    assert error["max_rel"] < 2e-5 and error["mean_abs"] < 1e-6


def host_lib_block_m(host_lib, m):
    return 256 if m > 256 else _block_m_table(m)


def _block_m_table(m):
    if m <= 16:
        return 16
    if m <= 32:
        return 32
    if m <= 64:
        return 64
    if m <= 80:
        return 80
    if m <= 128:
        return 128
    if m <= 192:
        return 192
    return 256