import ctypes
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from backends.sm90.launcher import (ARCH, ENTRY, Sm90Launcher, cost_model,
                                    load_profile, plan_header, predict)
from weave.costmodel.physical import Workload
from weave.jit.compiler import JitCompiler
from weave.jit.include_parser import parse_closure
from weave.plan import WeavePlan
from weave.testing import oracle
from weave.testing.routing import expert_histogram, generate_routing

ROOT = Path(__file__).resolve().parents[1]
SM90_INCLUDE = ROOT / "backends" / "sm90" / "include"
SM103_INCLUDE = ROOT / "backends" / "sm103" / "include"
INCLUDES = (SM90_INCLUDE, SM103_INCLUDE)
MEGAKERNEL = SM90_INCLUDE / "weave" / "sm90" / "megakernel_sm90.cuh"
SCATTER = SM90_INCLUDE / "weave" / "sm90" / "scatter_combine_fp8.cuh"


def _ptxas_module():
    spec = importlib.util.spec_from_file_location(
        "weave_check_ptxas", ROOT / "tools" / "ci" / "check_ptxas.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ptxas(source):
    return _ptxas_module().inspect(source, "sm_90", INCLUDES)


def build_host(tmp_path, name, body):
    source = tmp_path / f"{name}.cpp"
    source.write_text(body, encoding="utf-8")
    compiler = JitCompiler(cache_dir=tmp_path / "host_cache")
    result = compiler.compile_shared(source, list(INCLUDES))
    assert compiler.verify(result)
    return ctypes.CDLL(str(result.artifact))


def fptr(array):
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def iptr(array):
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def test_megakernel_is_a_short_angle_bracket_only_assembly():
    text = MEGAKERNEL.read_text(encoding="utf-8")
    assert len(text.splitlines()) <= 160
    assert '#include "' not in text and "\t" not in text
    own = [line for line in text.splitlines() if line.startswith("#include")]
    assert own and all(line.startswith("#include <weave/sm90/") for line in own)
    closure = parse_closure(MEGAKERNEL, INCLUDES)
    for name in ("fp8_types", "dispatch_gemm_fp8", "scatter_combine_fp8"):
        assert f"weave/sm90/{name}.cuh" in closure.digests
    for name in ("scheduler_formula", "temporal_sm0_fifo"):
        assert f"weave/sm103/{name}.cuh" in closure.digests
    assert "formula_task_at" in text and "Sm0FifoScheduler" in text


def test_scatter_header_is_angle_bracket_only():
    text = SCATTER.read_text(encoding="utf-8")
    assert '#include "' not in text and "\t" not in text
    closure = parse_closure(SCATTER, INCLUDES)
    assert "weave/sm90/fp8_types.cuh" in closure.digests
    assert "red.release.sys.global.add.u32" in text


def test_real_nvcc_full_megakernel_zero_spill():
    result = ptxas("#include <weave/sm90/megakernel_sm90.cuh>\n")
    assert result["fresh_compile"] is True
    assert result["spill_bytes"] == 0 and result["stack_bytes"] == 0
    assert "Compiling entry function" in result["log"]
    assert "weave_sm90_megakernel" in result["log"]
    assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in result["log"]


HOST = r"""
#include <weave/sm90/megakernel_sm90.cuh>
using namespace weave::sm90;

extern "C" int sm90_resolve_owner(int code, int comm) { return resolve_owner(code, comm); }
extern "C" int sm90_owner_binary(int owner) { return owner_binary(owner) ? 1 : 0; }
extern "C" int sm90_owner_epilogue(int owner) { return owner_epilogue_only(owner) ? 1 : 0; }
extern "C" int sm90_lanes() { return kCombineLanes; }
extern "C" int sm90_tile(int m, int* out6) {
    WgmmaTile t = wgmma_tile_for_m(m);
    int v[6] = {t.block_m, t.block_n, t.block_k, t.warps_m, t.warps_n, t.stages};
    for (int i = 0; i < 6; ++i) out6[i] = v[i];
    return wgmma_tile_legal(t) ? 1 : 0;
}
extern "C" void sm90_quantize(const float* src, float* dst, long long n, float scale) {
    for (long long i = 0; i < n; ++i) dst[i] = fp8_quant(src[i], scale);
}
extern "C" int sm90_signal(int* counter, int token, int g) {
    return signal_chunk(counter, token, g) ? 1 : 0;
}
extern "C" int sm90_chunks(int n_tokens, int g) { return scatter_chunk_count(n_tokens, g); }
extern "C" int sm90_combine_all_lanes(float* dst, const float* src, int width,
                                      float weight) {
    int lanes = 0;
    for (int lane = 0; lane < kCombineLanes; ++lane, ++lanes) {
        combine_row_coop(dst, src, width, weight, lane);
    }
    return lanes;
}
extern "C" int sm90_formula_count(const int* m_e, int n) {
    return formula_task_count(m_e, n);
}
extern "C" int sm90_fifo_ids(const int* m_e, int n, int start, int cap, int* ids,
                             int* headp, int* tailp) {
    int slots[64];
    if (cap <= 0 || cap > 64) return -1;
    weave::sm103::sm0_fill_from_formula(m_e, n, start, slots, headp, tailp, cap);
    weave::sm103::Sm0FifoScheduler fifo{slots, headp, tailp, cap};
    int popped = 0, task = 0;
    while (fifo.pop(&task)) ids[popped++] = task;
    return popped;
}
extern "C" int sm90_pipeline(const float* x, int n_tokens, int hidden, int inter,
                             const int* route, const int* offsets, const int* m_e,
                             int n_experts, const float* w1, const float* w3,
                             const float* w2, const float* gates, int dedup,
                             float x_scale, int slots, int stride, int g,
                             int owner_code, int comm_sms, int scheduler,
                             int* unique, int* expand, float* dispatch_out,
                             float* ring_data, int* ring_state, int* signal,
                             float* expert_out, float* out, int* tile_rows,
                             int* tile_row0) {
    int total = formula_task_count(m_e, n_experts);
    if (total > 64) return -3;
    int head = v_head_exit_task(0, total);
    int order[64];
    int count = 0;
    if (scheduler == 1) {
        int slots_q[64], qh = 0, qt = 0;
        weave::sm103::sm0_fill_from_formula(m_e, n_experts, head, slots_q, &qh, &qt, 64);
        weave::sm103::Sm0FifoScheduler fifo{slots_q, &qh, &qt, 64};
        int task = 0;
        while (fifo.pop(&task)) order[count++] = task;
    } else {
        for (int task = head; task < total; ++task) order[count++] = task;
    }
    int owner = resolve_owner(owner_code, comm_sms);
    for (int i = 0; i < count; ++i) {
        int task = order[i];
        int expert = 0, tile = 0;
        if (!formula_task_at(m_e, n_experts, task, &expert, &tile)) return -4;
        int off = offsets[expert], m = m_e[expert];
        int block_m = wgmma_tile_for_m(m).block_m;
        int row0 = tile * block_m;
        int rows = m - row0;
        if (rows > block_m) rows = block_m;
        tile_rows[i] = rows;
        tile_row0[i] = row0;
        dispatch_expert_rows(x, hidden, route, off + row0, rows, dedup, x_scale,
                             dispatch_out + static_cast<long long>(off + row0) * hidden,
                             unique + off + row0, expand + off + row0);
        BoundedRingBuffer ring{ring_data, stride, slots, L2KBlockDependency{ring_state, slots}};
        const float* tok = dispatch_out + static_cast<long long>(off + row0) * hidden;
        const float* w1e = w1 + static_cast<long long>(expert) * hidden * inter;
        const float* w3e = w3 + static_cast<long long>(expert) * hidden * inter;
        const float* w2e = w2 + static_cast<long long>(expert) * inter * hidden;
        if (!gemm1_fp8_into_ring(ring, task, tok, rows, hidden, inter, w1e, w3e)) return -1;
        float* row_out = expert_out + static_cast<long long>(off + row0) * hidden;
        if (!gemm2_fp8_from_ring(ring, task, rows, inter, hidden, w2e, row_out)) return -2;
        if (owner_epilogue_only(owner)) {
            for (int r = 0; r < rows; ++r) {
                int token = route[off + row0 + r];
                float weight = gates ? gates[token] : 1.0f;
                for (int lane = 0; lane < kCombineLanes; ++lane) {
                    weave::sm90::combine_row_coop(out + static_cast<long long>(token) * hidden,
                                           row_out + static_cast<long long>(r) * hidden,
                                           hidden, weight, lane);
                }
            }
        } else {
            int qslots[64], qh = 0, qt = 0;
            weave::sm103::ScatterQueue queue{qslots, &qh, &qt, 64};
            for (int r = 0; r < rows; ++r) queue.push(off + row0 + r);
            int routed_row = 0;
            while (queue.pop(&routed_row)) {
                int token = route[routed_row];
                float weight = gates ? gates[token] : 1.0f;
                weave::sm103::combine_accumulate(
                    expert_out + static_cast<long long>(routed_row) * hidden,
                    out + static_cast<long long>(token) * hidden, hidden, weight);
            }
        }
    }
    for (int t = 0; t < n_tokens; t += g) signal_chunk(signal, t, g);
    return total;
}
"""


SIGNATURES = {
    "sm90_resolve_owner": ([ctypes.c_int, ctypes.c_int], ctypes.c_int),
    "sm90_owner_binary": ([ctypes.c_int], ctypes.c_int),
    "sm90_owner_epilogue": ([ctypes.c_int], ctypes.c_int),
    "sm90_lanes": ([], ctypes.c_int),
    "sm90_tile": ([ctypes.c_int, ctypes.POINTER(ctypes.c_int)], ctypes.c_int),
    "sm90_quantize": ([ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                       ctypes.c_longlong, ctypes.c_float], None),
    "sm90_signal": ([ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int],
                    ctypes.c_int),
    "sm90_chunks": ([ctypes.c_int, ctypes.c_int], ctypes.c_int),
    "sm90_combine_all_lanes": ([ctypes.POINTER(ctypes.c_float),
                                ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                                ctypes.c_float], ctypes.c_int),
    "sm90_formula_count": ([ctypes.POINTER(ctypes.c_int), ctypes.c_int], ctypes.c_int),
    "sm90_fifo_ids": ([ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                       ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                       ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)],
                      ctypes.c_int),
    "sm90_pipeline": ([ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
                       ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                       ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                       ctypes.c_int, ctypes.POINTER(ctypes.c_float),
                       ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                       ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_float,
                       ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                       ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                       ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float),
                       ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
                       ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float),
                       ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
                       ctypes.POINTER(ctypes.c_int)], ctypes.c_int),
}


@pytest.fixture(scope="module")
def host_lib(tmp_path_factory):
    lib = build_host(tmp_path_factory.mktemp("pr17b"), "pr17b_host", HOST)
    for name, (args, restype) in SIGNATURES.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = restype
    return lib


def geometry(ids, n_experts):
    offsets = [0]
    route = []
    for expert in range(n_experts):
        route.extend(int(i) for i in np.flatnonzero(ids == expert))
        offsets.append(len(route))
    return (np.asarray(route, dtype=np.int32), np.asarray(offsets, dtype=np.int32),
            expert_histogram(ids, n_experts).astype(np.int32))


def test_launcher_binds_the_h20_profile_and_cost_model():
    profile = load_profile("sm90")
    assert profile.hw_id == "sm90_nvidia_h20_78sm_ep8"
    assert (profile.arch, profile.num_sms_or_cus, profile.ep, profile.mma) == (
        "sm90", 78, 8, "fp8xfp8")
    model = cost_model()
    assert model.parallel_units == 39
    workload = Workload(hidden=64, inter=32, num_experts=8, rows_per_expert=(9,) * 8,
                        unique_rows=72)
    breakdown = predict(workload, WeavePlan(dedup_mode=1))
    assert breakdown.total_us > 0
    assert breakdown.total_tiles == 8
    with pytest.raises(ValueError, match="no block_m=96"):
        predict(workload, WeavePlan(), block_m=96)


def test_plan_header_packs_the_sm90_contract():
    plan = WeavePlan(dedup_mode=1, reg_pull_bytes=4096, warp_split="8d4n8e",
                     comm_sms=8, v_head=4, scatter_owner="comm_only")
    header = plan_header(plan, n_experts=8, n_tokens=64, hidden=32, inter=16,
                         ring_slots=8, ready_group=16, scheduler_mode=1)
    assert header["dedup_mode"] == 1 and header["reg_pull_bytes"] == 4096
    assert header["warp_split_code"] == 2 and header["scatter_owner_code"] == 2
    assert header["scheduler_mode"] == 1 and header["ready_group"] == 16
    assert header["mma_code"] == 0 and header["v_head"] == 4
    with pytest.raises(ValueError, match="fp8xfp4"):
        plan_header(plan, n_experts=8, n_tokens=64, hidden=32, inter=16, ring_slots=8,
                    mma="fp8xfp4")
    with pytest.raises(ValueError, match="mma="):
        plan_header(plan, n_experts=8, n_tokens=64, hidden=32, inter=16, ring_slots=8,
                    mma="bf16xbf16")
    for bad in ({"ring_slots": 0}, {"ring_slots": 65}, {"ready_group": 0},
                {"scheduler_mode": 2}, {"ring_slots": 40}):
        kwargs = {"n_experts": 8, "n_tokens": 64, "hidden": 32, "inter": 16,
                  "ring_slots": 8}
        kwargs.update(bad)
        with pytest.raises(ValueError):
            plan_header(plan, **kwargs)


def test_launcher_compiles_the_full_megakernel_zero_spill(tmp_path):
    launcher = Sm90Launcher(cache_dir=tmp_path)
    assert launcher.arch == "sm_90"
    assert [Path(p).name for p in launcher.include_dirs] == ["include", "include"]
    first = launcher.compile()
    assert first.spill_bytes == 0 and first.artifact.suffix == ".cubin"
    assert launcher.compile().cached is True
    registry = launcher.register_plugin()
    assert registry["sm90"]["entry"] == ENTRY == "weave_sm90_megakernel"
    assert registry["sm90"]["arch"] == ARCH == "sm_90"
    assert len(registry["sm90"]["include_dirs"]) == 2


def test_binary_owner_and_single_chunk_signal(host_lib):
    assert host_lib.sm90_resolve_owner(1, 0) == 1
    assert host_lib.sm90_resolve_owner(2, 0) == 2
    assert host_lib.sm90_resolve_owner(0, 0) == 1
    assert host_lib.sm90_resolve_owner(0, 4) == 2
    assert host_lib.sm90_owner_binary(1) == 1 and host_lib.sm90_owner_binary(2) == 1
    assert host_lib.sm90_owner_binary(0) == 0 and host_lib.sm90_owner_binary(3) == 0
    assert host_lib.sm90_owner_epilogue(1) == 1 and host_lib.sm90_owner_epilogue(2) == 0
    counter = np.zeros(1, dtype=np.int32)
    assert host_lib.sm90_signal(iptr(counter), 0, 16) == 1
    assert host_lib.sm90_signal(iptr(counter), 15, 16) == 0
    assert host_lib.sm90_signal(iptr(counter), 17, 16) == 0
    assert int(counter[0]) == 1
    assert [host_lib.sm90_signal(iptr(counter), t, 16) for t in range(16, 32)] == (
        [1] + [0] * 15)
    assert int(counter[0]) == 2
    assert host_lib.sm90_chunks(100, 16) == 7


def test_zero_knob_tail_reduction_covers_every_lane(host_lib):
    assert host_lib.sm90_lanes() == 32
    width = 37
    src = np.arange(1, width + 1, dtype=np.float32)
    dst = np.zeros(width, dtype=np.float32)
    assert host_lib.sm90_combine_all_lanes(fptr(dst), fptr(src), width,
                                           ctypes.c_float(0.5)) == 32
    assert np.allclose(dst, 0.5 * src, rtol=0.0, atol=0.0)


def test_fifo_payload_is_exactly_the_post_head_formula_ids(host_lib):
    rng = np.random.default_rng(41)
    for trial in range(6):
        experts = 1 + trial % 6
        m_e = rng.integers(0, 300, size=experts, dtype=np.int32).astype(np.int32)
        m_e[0] = 512 if trial % 2 == 0 else m_e[0]
        total = host_lib.sm90_formula_count(iptr(m_e), experts)
        assert total <= 64
        for head in (0, 1, total // 2):
            ids = np.full(64, -1, dtype=np.int32)
            qh = np.zeros(1, dtype=np.int32)
            qt = np.zeros(1, dtype=np.int32)
            popped = host_lib.sm90_fifo_ids(iptr(m_e), experts, head, total, iptr(ids),
                                            iptr(qh), iptr(qt))
            assert popped == total - head
            assert list(ids[:popped]) == list(range(head, total))
            assert int(qh[0]) == total - head and int(qt[0]) == total - head


@pytest.mark.parametrize("spec,owner,scheduler",
                         [("uniform", 1, 0), ("zipf:1.1", 2, 1),
                          ("empty_experts", 1, 1), ("odd_tail_m", 2, 0)])
def test_end_to_end_plugin_matches_oracle(host_lib, spec, owner, scheduler):
    tokens, experts, hidden, inter = 100, 6, 16, 12
    rng = np.random.default_rng(43)
    x = rng.normal(size=(tokens, hidden)).astype(np.float32)
    ids = generate_routing(tokens, experts, spec, seed=43)
    w1 = rng.normal(scale=0.1, size=(experts, hidden, inter)).astype(np.float32)
    w3 = rng.normal(scale=0.1, size=(experts, hidden, inter)).astype(np.float32)
    w2 = rng.normal(scale=0.1, size=(experts, inter, hidden)).astype(np.float32)
    gates = rng.uniform(0.5, 1.0, size=tokens).astype(np.float32)
    route, offsets, m_e = geometry(ids, experts)
    slots, g, dedup = 3, 16, 1
    qw = []
    for src in (w1, w3, w2):
        dst = np.zeros_like(src)
        scale = float(np.max(np.abs(src))) / 448.0
        host_lib.sm90_quantize(fptr(src), fptr(dst), src.size, ctypes.c_float(scale))
        qw.append(dst)
    stride = 256 * inter
    dispatch_out = np.zeros((tokens, hidden), dtype=np.float32)
    unique = np.full(tokens, -1, dtype=np.int32)
    expand = np.full(tokens, -1, dtype=np.int32)
    ring = np.zeros((slots, stride), dtype=np.float32)
    state = np.zeros(slots, dtype=np.int32)
    expert_out = np.full((tokens, hidden), np.nan, dtype=np.float32)
    signal = np.zeros(1, dtype=np.int32)
    out = np.zeros((tokens, hidden), dtype=np.float32)
    tile_rows = np.zeros(64, dtype=np.int32)
    tile_row0 = np.zeros(64, dtype=np.int32)
    total = host_lib.sm90_pipeline(
        fptr(x), tokens, hidden, inter, iptr(route), iptr(offsets), iptr(m_e), experts,
        fptr(qw[0]), fptr(qw[1]), fptr(qw[2]), fptr(gates), dedup,
        ctypes.c_float(float(np.max(np.abs(x))) / 448.0), slots, stride, g, owner, 8,
        scheduler, iptr(unique), iptr(expand), fptr(dispatch_out), fptr(ring), iptr(state),
        iptr(signal), fptr(expert_out), fptr(out), iptr(tile_rows), iptr(tile_row0))
    assert total == int(sum(0 if m == 0 else
                            (int(m) + block_m(host_lib, int(m)) - 1) // block_m(host_lib, int(m))
                            for m in m_e))
    assert int(state.sum()) == 2 * total
    assert int(signal[0]) == (tokens + g - 1) // g
    reference = oracle.moe_forward_quantized(x.astype(np.float64), ids,
                                             w1.astype(np.float64), w3.astype(np.float64),
                                             w2.astype(np.float64), kind="fp8",
                                             gates=gates.astype(np.float64))
    error = oracle.quantization_error(reference, out)
    assert error["max_rel"] < 2e-5
    assert error["mean_abs"] < 1e-6
    assert np.all(tile_rows[:total] > 0)


def block_m(host_lib, m):
    out = np.zeros(6, dtype=np.int32)
    assert host_lib.sm90_tile(int(m), iptr(out)) == 1
    return int(out[0])


def test_tail_block_tile_is_a_partial_second_bucket(host_lib):
    tokens, experts, hidden, inter = 340, 3, 8, 6
    ids = np.concatenate([np.zeros(300, dtype=np.int32), np.ones(40, dtype=np.int32)])
    ids = np.concatenate([ids, np.full(tokens - ids.size, 2, dtype=np.int32)])
    assert ids.size == tokens
    rng = np.random.default_rng(47)
    x = rng.normal(size=(tokens, hidden)).astype(np.float32)
    w1 = rng.normal(scale=0.1, size=(experts, hidden, inter)).astype(np.float32)
    w3 = rng.normal(scale=0.1, size=(experts, hidden, inter)).astype(np.float32)
    w2 = rng.normal(scale=0.1, size=(experts, inter, hidden)).astype(np.float32)
    route, offsets, m_e = geometry(ids, experts)
    assert list(m_e) == [300, 40, 0]
    qw = []
    for src in (w1, w3, w2):
        dst = np.zeros_like(src)
        scale = float(np.max(np.abs(src))) / 448.0
        host_lib.sm90_quantize(fptr(src), fptr(dst), src.size, ctypes.c_float(scale))
        qw.append(dst)
    assert block_m(host_lib, 300) == 256 and block_m(host_lib, 40) == 64
    slots, g = 2, 32
    stride = 256 * inter
    dispatch_out = np.zeros((tokens, hidden), dtype=np.float32)
    unique = np.full(tokens, -1, dtype=np.int32)
    expand = np.full(tokens, -1, dtype=np.int32)
    ring = np.zeros((slots, stride), dtype=np.float32)
    state = np.zeros(slots, dtype=np.int32)
    expert_out = np.full((tokens, hidden), np.nan, dtype=np.float32)
    signal = np.zeros(1, dtype=np.int32)
    out = np.zeros((tokens, hidden), dtype=np.float32)
    tile_rows = np.zeros(64, dtype=np.int32)
    tile_row0 = np.zeros(64, dtype=np.int32)
    total = host_lib.sm90_pipeline(
        fptr(x), tokens, hidden, inter, iptr(route), iptr(offsets), iptr(m_e), experts,
        fptr(qw[0]), fptr(qw[1]), fptr(qw[2]), None, 1,
        ctypes.c_float(float(np.max(np.abs(x))) / 448.0), slots, stride, g, 1, 0, 0,
        iptr(unique), iptr(expand), fptr(dispatch_out), fptr(ring), iptr(state),
        iptr(signal), fptr(expert_out), fptr(out), iptr(tile_rows), iptr(tile_row0))
    assert total == 3
    assert list(tile_rows[:3]) == [256, 44, 40]
    assert list(tile_row0[:3]) == [0, 256, 0]
    assert np.all(np.isfinite(expert_out[route]))
    reference = oracle.moe_forward_quantized(x.astype(np.float64), ids,
                                             w1.astype(np.float64), w3.astype(np.float64),
                                             w2.astype(np.float64), kind="fp8")
    error = oracle.quantization_error(reference, out)
    assert error["max_rel"] < 2e-5
