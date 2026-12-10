"""PR-18b: unified gfx942 megakernel plugin, launcher anchors, host end-to-end parity."""
import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from backends.gfx942.launcher import (ENTRY, Gfx942Launcher, HEADER, INCLUDE_DIR,
                                      block_m_for, cost_model, formula_task_count,
                                      plan_header, wave_split)
from weave.costmodel.physical import Workload
from weave.jit.compiler import JitCompiler
from weave.jit.include_parser import parse_closure
from weave.plan import WeavePlan
from weave.testing import oracle
from weave.testing.routing import expert_histogram, generate_routing

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ROOT / "backends" / "gfx942" / "include"
MEGAKERNEL = INCLUDE / "weave" / "gfx942" / "megakernel_gfx942.hpp"
HIPCC = shutil.which("hipcc")
NM = shutil.which("nm")

HOST = r"""
#include <weave/gfx942/megakernel_gfx942.hpp>
using namespace weave::gfx942;

extern "C" int gx_task_count(const int* m_e, int n) { return formula_task_count(m_e, n); }
extern "C" int gx_block_m(int m) { return block_m_for(m); }
extern "C" int gx_task_at(const int* m_e, int n, int index, int* expert, int* tile) {
    return formula_task_at(m_e, n, index, expert, tile) ? 1 : 0;
}

extern "C" int gx_run(const float* x, int n_tokens, int hidden, const int* route,
                      const int* offsets, const int* m_e, int n_experts,
                      const float* w1, const float* w3, const float* w2, const float* gates,
                      int inter, int ep, int wave_code, int owner_code, int scheduler_mode,
                      int ring_slots, int v_head, int g, int dedup, int reg_bytes,
                      float* dispatch_out, float* routed, float* comm_out,
                      float* ring_data, int* ring_state, int* unique, int* expand,
                      int* chunk_signal, int* queue_slots, int* queue_head, int* queue_tail,
                      int queue_capacity, float* out) {
    HostGfx942Plan p{};
    p.ep = ep; p.mma_code = kMmaFp8xFp8; p.wave_split_code = wave_code;
    p.n_experts = n_experts; p.n_tokens = n_tokens; p.hidden = hidden; p.inter = inter;
    p.ring_slots = ring_slots; p.dedup_mode = dedup; p.reg_pull_bytes = reg_bytes;
    p.g = g; p.v_head = v_head; p.scheduler_mode = scheduler_mode;
    p.scatter_owner_code = owner_code;
    DeviceGfx942Args a = pack_device_args(p);
    a.x = {const_cast<float*>(x), (unsigned long long)n_tokens, (unsigned long long)hidden};
    a.gates = {const_cast<float*>(gates), (unsigned long long)n_tokens, 1};
    a.w1 = {const_cast<float*>(w1), (unsigned long long)n_experts,
            (unsigned long long)(hidden * inter)};
    a.w3 = {const_cast<float*>(w3), (unsigned long long)n_experts,
            (unsigned long long)(hidden * inter)};
    a.w2 = {const_cast<float*>(w2), (unsigned long long)n_experts,
            (unsigned long long)(inter * hidden)};
    a.out = {out, (unsigned long long)n_tokens, (unsigned long long)hidden};
    a.ring_state = ring_state;
    a.ring_data = ring_data;
    MegakernelContext ctx{a, m_e, route, offsets, unique, expand, dispatch_out, routed,
                          comm_out, chunk_signal, queue_slots, queue_head, queue_tail,
                          queue_capacity, 0};
    for (int e = 0; e < n_experts; ++e) {
        int need = block_m_for(m_e[e]) * inter;
        if (need > ctx.ring_stride) ctx.ring_stride = need;
    }
    int total = formula_task_count(m_e, n_experts);
    int head = v_head < total ? v_head : total;
    if (head < 0) head = 0;
    if (scheduler_mode == 1) {
        queue_head[0] = 0; queue_tail[0] = 0;
        ScatterFifo fifo{queue_slots, queue_head, queue_tail, queue_capacity};
        for (int task = head; task < total; ++task) fifo.push(task);
    }
    int failures = 0;
    for (int task = 0; task < head; ++task) {
        if (execute_tile(ctx, task) < 0) ++failures;
    }
    if (scheduler_mode == 1) {
        ScatterFifo fifo{queue_slots, queue_head, queue_tail, queue_capacity};
        int task = 0;
        while (fifo.pop(&task)) {
            if (execute_tile(ctx, task) < 0) ++failures;
        }
    } else {
        for (int task = head; task < total; ++task) {
            if (execute_tile(ctx, task) < 0) ++failures;
        }
    }
    for (int t = 0; t < n_tokens; t += g) fp8_signal_chunk(chunk_signal, t, g);
    return failures == 0 ? total : -1;
}
"""


def fptr(array):
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def iptr(array):
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


@pytest.fixture(scope="module")
def host_lib(tmp_path_factory):
    work = tmp_path_factory.mktemp("pr18b")
    source = work / "pr18b_host.cpp"
    source.write_text(HOST, encoding="utf-8")
    compiler = JitCompiler(cache_dir=work / "cache")
    result = compiler.compile_shared(source, [INCLUDE])
    assert compiler.verify(result)
    return ctypes.CDLL(str(result.artifact))


def test_megakernel_closure_is_angle_bracket_only():
    closure = parse_closure(MEGAKERNEL, [INCLUDE])
    assert set(closure.digests) == {
        "weave/gfx942/megakernel_gfx942.hpp", "weave/gfx942/fp8_stages.hpp",
        "weave/gfx942/hip_types.hpp"}
    assert len(MEGAKERNEL.read_text(encoding="utf-8").splitlines()) <= 160
    assert HEADER.count("#include") == 1 and "hip/" not in HEADER
    for path in INCLUDE.rglob("*.hpp"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("#include"):
                assert line.startswith("#include <weave/")


def test_real_hipcc_compiles_full_gfx942_megakernel(tmp_path):
    assert HIPCC is not None and NM is not None
    source = tmp_path / "gfx942_megakernel.hip"
    source.write_text("#include <hip/hip_runtime.h>\n" + HEADER, encoding="utf-8")
    obj = tmp_path / "gfx942_megakernel.o"
    proc = subprocess.run(
        [HIPCC, "-x", "hip", "-c", "--offload-arch=gfx942", "-O3",
         "-I", str(INCLUDE), "-o", str(obj), str(source)],
        text=True, encoding="utf-8", errors="replace", capture_output=True, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    symbols = subprocess.run([NM, "-C", str(obj)], text=True, encoding="utf-8",
                             errors="replace", capture_output=True, check=True).stdout
    assert ENTRY in symbols
    assert "__device_stub__" + ENTRY in symbols


def test_cost_model_is_anchored_to_measured_mi308x_hbm_and_xgmi():
    model = cost_model()
    profile = model.profile
    assert profile.hw_id == "gfx942_amd_instinct_mi308x_80cu_ep8"
    assert (profile.arch, profile.num_sms_or_cus, profile.mma) == ("gfx942", 80, "fp8xfp8")
    assert profile.b_mem_gbps == pytest.approx(4392.34)
    assert profile.b_combine_gbps == pytest.approx(289.2099573821204)
    assert model.parallel_units == 80
    workload = Workload(hidden=24, inter=32, num_experts=8,
                        rows_per_expert=(0, 3, 17, 64, 9, 1, 128, 5), unique_rows=227)
    breakdown = model.predict(workload, WeavePlan(dedup_mode=1, warp_split="4-4"),
                              block_m=64)
    assert breakdown.total_us > 0 and breakdown.total_tiles == 8
    assert breakdown.comp_eff == pytest.approx(0.40)
    big = Workload(hidden=8, inter=8, num_experts=256,
                   rows_per_expert=(512,) * 256, unique_rows=512 * 256)
    heavy = model.predict(big, WeavePlan(dedup_mode=1), block_m=16)
    assert heavy.total_tiles == 8192 and heavy.comp_eff == pytest.approx(0.53)


def test_wave_splits_are_the_unified_three_point_contract():
    expected = {"0-8": (0, 0, 8), "4-4": (1, 4, 4), "8-0": (2, 8, 0)}
    for name, (code, comm, compute) in expected.items():
        split = wave_split(WeavePlan(warp_split=name))
        assert split == {"code": code, "comm_waves": comm, "compute_waves": compute,
                         "comm_cus": 10 * comm, "compute_cus": 10 * compute}
    assert wave_split(WeavePlan())["code"] == 1
    with pytest.raises(ValueError):
        wave_split(WeavePlan(warp_split="8d4n8e"))


def test_plan_header_covers_ep8_ep16_and_binary_owners():
    for ep in (8, 16):
        header = plan_header(WeavePlan(warp_split="0-8"), ep=ep, n_experts=ep,
                             n_tokens=64, hidden=24, inter=32, ring_slots=8)
        assert header["ep"] == ep and header["mma_code"] == 0
        assert header["wave_split_code"] == 0 and header["scatter_owner_code"] == 1
    comm = plan_header(WeavePlan(warp_split="4-4"), ep=8, n_experts=8, n_tokens=64,
                       hidden=24, inter=32, ring_slots=8)
    assert comm["scatter_owner_code"] == 2
    explicit = plan_header(WeavePlan(warp_split="8-0", scatter_owner="epilogue_only"),
                           ep=16, n_experts=16, n_tokens=64, hidden=24, inter=32,
                           ring_slots=8, scheduler_mode=1)
    assert explicit["scatter_owner_code"] == 1 and explicit["scheduler_mode"] == 1
    with pytest.raises(ValueError):
        plan_header(WeavePlan(), ep=12, n_experts=12, n_tokens=8, hidden=24, inter=32,
                    ring_slots=8)
    with pytest.raises(ValueError):
        plan_header(WeavePlan(), ep=8, n_experts=8, n_tokens=8, hidden=24, inter=32,
                    ring_slots=0)
    with pytest.raises(ValueError):
        plan_header(WeavePlan(warp_split="8d4n8e"), ep=8, n_experts=8, n_tokens=8,
                    hidden=24, inter=32, ring_slots=8)
    assert block_m_for(1) == 16 and block_m_for(16) == 16 and block_m_for(17) == 32
    assert block_m_for(129) == 256 and block_m_for(4096) == 256
    assert formula_task_count([0, 1, 16, 17, 128, 129]) == 5
    with pytest.raises(ValueError):
        formula_task_count([1, -1])


def test_launcher_hipcc_compile_and_fingerprint(tmp_path):
    launcher = Gfx942Launcher(cache_dir=tmp_path / "cache")
    closure = launcher.closure()
    assert closure.sha256 == parse_closure(MEGAKERNEL, [INCLUDE]).sha256
    source = launcher.source_path()
    assert source.read_text(encoding="utf-8") == HEADER
    first = launcher.compile()
    assert first["cached"] is False
    assert Path(first["artifact"]).is_file() and launcher.verify(first)
    second = launcher.compile()
    assert second["cached"] is True
    assert second["artifact_sha256"] == first["artifact_sha256"]
    assert launcher.verify({**first, "artifact_sha256": "0" * 64}) is False


def _run_case(host_lib, x, ids, w1, w3, w2, gates, ep, wave, owner, scheduler,
              v_head, dedup=0, g=8):
    tokens, hidden = x.shape
    inter = w1.shape[2]
    m_e = expert_histogram(ids, ep).astype(np.int32)
    route = np.concatenate([np.flatnonzero(ids == expert) for expert in range(ep)])
    route = route.astype(np.int32)
    offsets = np.zeros(ep + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(m_e)
    total = formula_task_count([int(m) for m in m_e])
    head = min(max(v_head, 0), total)
    slots = 8
    stride = max(block_m_for(int(m)) for m in m_e) * inter
    ring = np.zeros((slots, stride), dtype=np.float32)
    state = np.zeros(slots, dtype=np.int32)
    dispatch_out = np.zeros((tokens, hidden), dtype=np.float32)
    routed = np.zeros((tokens, hidden), dtype=np.float32)
    comm_out = np.zeros((tokens, hidden), dtype=np.float32)
    unique = np.full(tokens, -1, dtype=np.int32)
    expand = np.full(tokens, -1, dtype=np.int32)
    out = np.zeros((tokens, hidden), dtype=np.float32)
    signal = np.zeros((tokens + g - 1) // g + 2, dtype=np.int32)
    queue_capacity = tokens + 2
    queue_slots = np.full(queue_capacity, -1, dtype=np.int32)
    queue_head = np.zeros(1, dtype=np.int32)
    queue_tail = np.zeros(1, dtype=np.int32)
    result = host_lib.gx_run(
        fptr(x), tokens, hidden, iptr(route), iptr(offsets), iptr(m_e), ep,
        fptr(w1), fptr(w3), fptr(w2), fptr(gates), inter, ep, wave, owner, scheduler,
        slots, v_head, g, dedup, 2048, fptr(dispatch_out), fptr(routed), fptr(comm_out),
        fptr(ring), iptr(state), iptr(unique), iptr(expand), iptr(signal),
        iptr(queue_slots), iptr(queue_head), iptr(queue_tail), queue_capacity, fptr(out))
    assert result == total
    assert int(signal[0]) == (tokens + g - 1) // g
    return dispatch_out, out


def test_host_end_to_end_parity_ep8_ep16_all_waves_and_schedulers(host_lib):
    hidden, inter, g = 24, 32, 8
    cases = ((8, 64, "uniform", 51), (16, 96, "zipf:1.1", 52),
             (8, 70, "empty_experts", 53), (16, 65, "odd_tail_m", 54))
    for ep, tokens, spec, seed in cases:
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(tokens, hidden)).astype(np.float32)
        ids = generate_routing(tokens, ep, spec, seed=seed)
        w1 = rng.normal(scale=0.1, size=(ep, hidden, inter)).astype(np.float32)
        w3 = rng.normal(scale=0.1, size=(ep, hidden, inter)).astype(np.float32)
        w2 = rng.normal(scale=0.1, size=(ep, inter, hidden)).astype(np.float32)
        gates = rng.uniform(0.5, 1.0, size=tokens).astype(np.float32)
        xq = oracle.fake_quantize(x).astype(np.float32)
        w1q = oracle.fake_quantize(w1).astype(np.float32)
        w3q = oracle.fake_quantize(w3).astype(np.float32)
        w2q = oracle.fake_quantize(w2).astype(np.float32)
        reference = oracle.moe_forward(xq.astype(np.float64), ids,
                                       w1q.astype(np.float64), w3q.astype(np.float64),
                                       w2q.astype(np.float64), gates.astype(np.float64))
        expected_dispatch = np.concatenate([xq[ids == expert] for expert in range(ep)])
        outputs = []
        for wave in (0, 1, 2):
            for owner in (1, 2):
                for scheduler in (0, 1):
                    dispatch_out, out = _run_case(host_lib, xq, ids, w1q, w3q, w2q,
                                                  gates, ep, wave, owner, scheduler, 2,
                                                  g=g)
                    assert np.array_equal(dispatch_out, expected_dispatch)
                    error = oracle.quantization_error(reference, out)
                    assert error["max_rel"] < 2e-5
                    assert error["mean_abs"] < 1e-6
                    outputs.append(out)
        for candidate in outputs[1:]:
            assert np.array_equal(candidate, outputs[0])


def test_sm0_fifo_queue_is_the_exact_post_head_task_set(host_lib):
    ids = generate_routing(256, 8, "zipf:1.1", seed=55)
    m_e = expert_histogram(ids, 8).astype(np.int32)
    m_e[0] = 0
    total = host_lib.gx_task_count(iptr(m_e), 8)
    assert total == formula_task_count([int(m) for m in m_e])
    seen = set()
    expert = np.zeros(1, dtype=np.int32)
    tile = np.zeros(1, dtype=np.int32)
    for task in range(total):
        assert host_lib.gx_task_at(iptr(m_e), 8, task, iptr(expert), iptr(tile)) == 1
        seen.add((int(expert[0]), int(tile[0])))
    assert len(seen) == total
    assert host_lib.gx_task_at(iptr(m_e), 8, total, iptr(expert), iptr(tile)) == 0
    for m in range(1, 513):
        assert host_lib.gx_block_m(m) == block_m_for(m)