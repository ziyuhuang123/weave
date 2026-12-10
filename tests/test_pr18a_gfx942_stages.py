"""PR-18a: unified EP8/EP16 gfx942 FP8 stages, real hipcc gfx942 objects, host parity."""
import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from weave.jit.compiler import JitCompiler
from weave.jit.include_parser import parse_closure
from weave.testing import oracle
from weave.testing.routing import expert_histogram, generate_routing

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ROOT / "backends" / "gfx942" / "include"
GRAPH = INCLUDE / "weave" / "gfx942"
HIP_TYPES = GRAPH / "hip_types.hpp"
STAGES = GRAPH / "fp8_stages.hpp"
HIPCC = shutil.which("hipcc")
NM = shutil.which("nm")

HIP_KERNEL = r"""
#include <weave/gfx942/fp8_stages.hpp>
using namespace weave::gfx942;

__global__ void gfx942_stage_probe(const float* x, const int* route, float* out,
                                   int* unique, int* expand, float* ring_data,
                                   int* ring_state, const float* w1, const float* w3,
                                   const float* w2, float* routed, int* signal) {
    fp8_xgmi_pull(x, 64, route, 0, 2, 1, 1024, out, unique, expand);
    Fp8Ring ring{ring_data, 256, 4, ring_state};
    fp8_gemm1_into_ring(ring, 0, out, 2, 64, 128, w1, w3);
    fp8_gemm2_consume_ring(ring, 0, 2, 128, 64, w2, routed);
    __syncthreads();
    if (threadIdx.x == 0) fp8_signal_chunk(signal, 0, 16);
    fp8_combine_row(routed, out, 64, 1.0f, threadIdx.x);
}

__global__ void gfx942_signal_probe(int* signal) {
    if (threadIdx.x == 0) fp8_signal_chunk(signal, 0, 8);
}
"""

HOST = r"""
#include <weave/gfx942/fp8_stages.hpp>
using namespace weave::gfx942;

extern "C" int gx_config(int ep, int mma) { return config_supported(ep, mma) ? 1 : 0; }
extern "C" int gx_comm_waves(int code) { return comm_waves(code); }
extern "C" int gx_compute_cus(int code) { return compute_cus(code); }
extern "C" int gx_comm_cus(int code) { return comm_cus(code); }
extern "C" int gx_wave_split(int code) { return wave_split_valid(code) ? 1 : 0; }
extern "C" float gx_wave_eff(int waves) { return wave_efficiency(waves); }
extern "C" int gx_reg_lane(int bytes) { return reg_pull_per_lane(bytes); }
extern "C" int gx_owner(int code, int comm) { return resolve_scatter_owner(code, comm); }
extern "C" int gx_args_size() { return static_cast<int>(sizeof(DeviceGfx942Args)); }
extern "C" int gx_pack_scatter(int ep, int wave_code, int owner_code) {
    HostGfx942Plan p{};
    p.ep = ep; p.mma_code = kMmaFp8xFp8; p.wave_split_code = wave_code;
    p.n_experts = 8; p.n_tokens = 64; p.hidden = 24; p.inter = 40;
    p.ring_slots = 8; p.dedup_mode = 1; p.reg_pull_bytes = 2048; p.g = 16;
    p.v_head = 0; p.scheduler_mode = 0; p.scatter_owner_code = owner_code;
    DeviceGfx942Args a = pack_device_args(p);
    return a.magic == kAbiMagic ? static_cast<int>(a.scatter_owner_code) : -1;
}
extern "C" int gx_dispatch(const int* route, int count, int dedup, int* unique, int* expand) {
    return fp8_dispatch_plan(route, 0, count, dedup, unique, expand);
}
extern "C" int gx_pull(const float* x, int hidden, const int* route, int off, int count,
                       int dedup, int reg_bytes, float* out, int* unique, int* expand) {
    fp8_xgmi_pull(x, hidden, route, off, count, dedup, reg_bytes,
                  out + static_cast<long long>(off) * hidden, unique + off, expand + off);
    return count;
}
extern "C" int gx_gemm1(float* data, int stride, int slots, int tile, int* state,
                        const float* tokens, int m, int hidden, int inter,
                        const float* w1, const float* w3) {
    Fp8Ring ring{data, stride, slots, state};
    return fp8_gemm1_into_ring(ring, tile, tokens, m, hidden, inter, w1, w3) ? 1 : 0;
}
extern "C" int gx_gemm2(float* data, int stride, int slots, int tile, int* state,
                        int m, int inter, int out_dim, const float* w2, float* out) {
    Fp8Ring ring{data, stride, slots, state};
    return fp8_gemm2_consume_ring(ring, tile, m, inter, out_dim, w2, out) ? 1 : 0;
}
extern "C" int gx_ring_state(int* state, int tile, int slots) { return state[tile % slots]; }
extern "C" int gx_signal(int* counter, int token, int g) {
    return fp8_signal_chunk(counter, token, g) ? 1 : 0;
}
extern "C" int gx_chunks(int n_tokens, int g) { return fp8_chunk_count(n_tokens, g); }
extern "C" int gx_combine(float* out, const float* routed, const int* route,
                          const float* gates, int rows, int width) {
    for (int lane = 0; lane < kWaveLanes; ++lane) {
        for (int j = 0; j < rows; ++j) {
            int token = route[j];
            fp8_combine_row(out + static_cast<long long>(token) * width,
                            routed + static_cast<long long>(j) * width, width,
                            gates[token], lane);
        }
    }
    return rows;
}
"""


def fptr(array):
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def iptr(array):
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def hip_compile(tmp_path, name, body):
    assert HIPCC is not None, "gfx942 plugin requires a real hipcc"
    source = tmp_path / f"{name}.hip"
    source.write_text("#include <hip/hip_runtime.h>\n" + body, encoding="utf-8")
    obj = tmp_path / f"{name}.o"
    proc = subprocess.run(
        [HIPCC, "-x", "hip", "-c", "--offload-arch=gfx942", "-O3",
         "-I", str(INCLUDE), "-o", str(obj), str(source)],
        text=True, encoding="utf-8", errors="replace", capture_output=True, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert obj.is_file() and obj.stat().st_size > 0
    return obj


@pytest.fixture(scope="module")
def host_lib(tmp_path_factory):
    work = tmp_path_factory.mktemp("pr18a")
    source = work / "pr18a_host.cpp"
    source.write_text(HOST, encoding="utf-8")
    compiler = JitCompiler(cache_dir=work / "cache")
    result = compiler.compile_shared(source, [INCLUDE])
    assert compiler.verify(result)
    lib = ctypes.CDLL(str(result.artifact))
    lib.gx_wave_eff.restype = ctypes.c_float
    return lib


def test_gfx942_headers_are_angle_bracket_only():
    closure = parse_closure(STAGES, [INCLUDE])
    assert set(closure.digests) == {"weave/gfx942/fp8_stages.hpp",
                                    "weave/gfx942/hip_types.hpp"}
    types = parse_closure(HIP_TYPES, [INCLUDE])
    assert set(types.digests) == {"weave/gfx942/hip_types.hpp"}
    for path in INCLUDE.rglob("*.hpp"):
        text = path.read_text(encoding="utf-8")
        assert '#include "' not in text
        for line in text.splitlines():
            if line.startswith("#include"):
                assert line.startswith("#include <weave/"), f"{path}: {line}"


def test_real_hipcc_compiles_stages_for_gfx942(tmp_path):
    obj = hip_compile(tmp_path, "gfx942_stages", HIP_KERNEL)
    assert NM is not None
    symbols = subprocess.run([NM, "-C", str(obj)], text=True, encoding="utf-8",
                             errors="replace", capture_output=True, check=True).stdout
    assert "gfx942_stage_probe" in symbols
    assert "gfx942_signal_probe" in symbols


def test_ep8_ep16_are_one_parameterised_contract(host_lib):
    assert host_lib.gx_config(8, 0) == 1
    assert host_lib.gx_config(16, 0) == 1
    for ep in (0, 1, 2, 4, 12, 32, -8):
        assert host_lib.gx_config(ep, 0) == 0
    assert host_lib.gx_config(8, 1) == 0
    assert host_lib.gx_args_size() == 224
    assert host_lib.gx_pack_scatter(8, 0, 0) == 1
    assert host_lib.gx_pack_scatter(16, 1, 0) == 2
    assert host_lib.gx_pack_scatter(8, 2, 0) == 2
    assert host_lib.gx_pack_scatter(16, 1, 1) == 1
    assert host_lib.gx_pack_scatter(8, 0, 2) == 2


def test_wavefront_splits_and_five_level_lut(host_lib):
    assert [host_lib.gx_comm_waves(c) for c in (0, 1, 2)] == [0, 4, 8]
    assert [host_lib.gx_compute_cus(c) for c in (0, 1, 2)] == [80, 40, 0]
    assert [host_lib.gx_comm_cus(c) for c in (0, 1, 2)] == [0, 40, 80]
    assert [host_lib.gx_wave_split(c) for c in (0, 1, 2)] == [1, 1, 1]
    assert host_lib.gx_wave_split(3) == 0
    assert host_lib.gx_comm_waves(9) == -1
    expected = [(1, 0.40), (16, 0.40), (17, 0.44), (32, 0.44), (33, 0.49),
                (64, 0.49), (65, 0.53), (128, 0.53), (129, 0.57), (256, 0.57),
                (4096, 0.57)]
    for waves, value in expected:
        assert host_lib.gx_wave_eff(waves) == pytest.approx(value)
    values = [host_lib.gx_wave_eff(w) for w in range(1, 512)]
    assert all(b >= a for a, b in zip(values, values[1:]))
    assert [host_lib.gx_reg_lane(b) for b in (1024, 2048, 4096, 512)] == [4, 8, 16, 0]
    assert host_lib.gx_owner(0, 0) == 1
    assert host_lib.gx_owner(0, 4) == 2
    assert host_lib.gx_owner(1, 4) == 1
    assert host_lib.gx_owner(2, 0) == 2
    assert host_lib.gx_owner(3, 4) == 0


def test_xgmi_pull_dedup_and_register_chunks(host_lib):
    hidden = 150
    rng = np.random.default_rng(18)
    x = rng.normal(size=(8, hidden)).astype(np.float32)
    route = np.array([3, 1, 3, 7, 1, 3], dtype=np.int32)
    unique = np.full(6, -1, dtype=np.int32)
    expand = np.full(6, -1, dtype=np.int32)
    assert host_lib.gx_dispatch(iptr(route), 6, 1, iptr(unique), iptr(expand)) == 3
    assert list(unique[:3]) == [3, 1, 7]
    assert list(expand) == [0, 1, 0, 2, 1, 0]
    unique.fill(-1)
    expand.fill(-1)
    assert host_lib.gx_dispatch(iptr(route), 6, 0, iptr(unique), iptr(expand)) == 6
    assert list(unique) == [3, 1, 3, 7, 1, 3]
    assert list(expand) == [0, 1, 2, 3, 4, 5]
    for reg_bytes in (1024, 2048, 4096):
        for dedup in (0, 1):
            out = np.zeros((6, hidden), dtype=np.float32)
            unique.fill(-1)
            expand.fill(-1)
            assert host_lib.gx_pull(fptr(x), hidden, iptr(route), 0, 6, dedup, reg_bytes,
                                    fptr(out), iptr(unique), iptr(expand)) == 6
            assert np.array_equal(out, x[route])
    tail = np.zeros((8, hidden), dtype=np.float32)
    unique8 = np.full(8, -1, dtype=np.int32)
    expand8 = np.full(8, -1, dtype=np.int32)
    tail_route = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int32)
    host_lib.gx_pull(fptr(x), hidden, iptr(tail_route), 2, 3, 0, 1024,
                     fptr(tail), iptr(unique8), iptr(expand8))
    assert np.array_equal(tail[2:5], x[2:5])
    assert np.array_equal(tail[:2], np.zeros((2, hidden), dtype=np.float32))


def test_gemm1_ring_then_independent_gemm2(host_lib):
    m, hidden, inter, slots = 16, 6, 5, 4
    rng = np.random.default_rng(19)
    tokens = rng.normal(size=(m, hidden)).astype(np.float32)
    w1 = rng.normal(scale=0.1, size=(hidden, inter)).astype(np.float32)
    w3 = rng.normal(scale=0.1, size=(hidden, inter)).astype(np.float32)
    w2 = rng.normal(scale=0.1, size=(inter, hidden)).astype(np.float32)
    stride = m * inter
    data = np.zeros((slots, stride), dtype=np.float32)
    state = np.zeros(slots, dtype=np.int32)
    routed = np.zeros((m, hidden), dtype=np.float32)
    tile = 1
    assert host_lib.gx_gemm2(fptr(data), stride, slots, tile, iptr(state), m, inter,
                             hidden, fptr(w2), fptr(routed)) == 0
    assert host_lib.gx_ring_state(iptr(state), tile, slots) == 0
    assert host_lib.gx_gemm1(fptr(data), stride, slots, tile, iptr(state), fptr(tokens),
                             m, hidden, inter, fptr(w1), fptr(w3)) == 1
    assert host_lib.gx_ring_state(iptr(state), tile, slots) == 1
    assert host_lib.gx_gemm1(fptr(data), stride, slots, tile, iptr(state), fptr(tokens),
                             m, hidden, inter, fptr(w1), fptr(w3)) == 0
    assert host_lib.gx_gemm2(fptr(data), stride, slots, tile, iptr(state), m, inter,
                             hidden, fptr(w2), fptr(routed)) == 1
    assert host_lib.gx_ring_state(iptr(state), tile, slots) == 0
    expected = oracle.silu(tokens @ w1) * (tokens @ w3) @ w2
    assert np.allclose(routed, expected, atol=1e-5, rtol=1e-6)


def test_g_token_chunk_readiness_is_per_block(host_lib):
    assert host_lib.gx_chunks(100, 16) == 7
    assert host_lib.gx_chunks(0, 16) == 0
    assert host_lib.gx_chunks(10, 0) == 0
    counter = np.zeros(1, dtype=np.int32)
    fired = [host_lib.gx_signal(iptr(counter), token, 16) for token in range(64)]
    assert sum(fired) == 4
    assert int(counter[0]) == 4


def _run_pipeline(host_lib, x, ids, w1, w3, w2, gates, ep, wave, dedup, reg_bytes):
    tokens, hidden = x.shape
    inter = w1.shape[2]
    m_e = expert_histogram(ids, ep).astype(np.int32)
    route = np.concatenate([np.flatnonzero(ids == expert) for expert in range(ep)])
    route = route.astype(np.int32)
    offsets = np.zeros(ep + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(m_e)
    slots, round_to = 8, 16
    stride = round_to * inter
    ring = np.zeros((slots, stride), dtype=np.float32)
    state = np.zeros(slots, dtype=np.int32)
    dispatch_out = np.zeros((tokens, hidden), dtype=np.float32)
    routed = np.zeros((tokens, hidden), dtype=np.float32)
    unique = np.full(tokens, -1, dtype=np.int32)
    expand = np.full(tokens, -1, dtype=np.int32)
    out = np.zeros((tokens, hidden), dtype=np.float32)
    for expert in range(ep):
        m = int(m_e[expert])
        off = int(offsets[expert])
        if m == 0:
            continue
        assert host_lib.gx_pull(fptr(x), hidden, iptr(route), off, m, dedup, reg_bytes,
                                fptr(dispatch_out), iptr(unique), iptr(expand)) == m
        for step, row0 in enumerate(range(0, m, round_to)):
            rows = min(round_to, m - row0)
            tile = (off + step) % slots
            assert host_lib.gx_gemm1(fptr(ring), stride, slots, tile, iptr(state),
                                     fptr(dispatch_out[off + row0:]), rows, hidden, inter,
                                     fptr(w1[expert]), fptr(w3[expert])) == 1
            assert host_lib.gx_gemm2(fptr(ring), stride, slots, tile, iptr(state), rows,
                                     inter, hidden, fptr(w2[expert]),
                                     fptr(routed[off + row0:])) == 1
    assert host_lib.gx_combine(fptr(out), fptr(routed), iptr(route), fptr(gates),
                               tokens, hidden) == tokens
    for token in range(0, tokens, 8):
        host_lib.gx_signal(iptr(state), token, 8)
    return dispatch_out, out


def test_four_stage_pipeline_matches_oracle_ep8_ep16(host_lib):
    hidden, inter = 24, 32
    cases = ((8, 64, "uniform", 41), (16, 96, "zipf:1.1", 42),
             (8, 70, "empty_experts", 43), (16, 65, "odd_tail_m", 44))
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
        expected_dispatch = np.concatenate([xq[ids == e] for e in range(ep)])
        outputs = []
        for wave in (0, 1, 2):
            for dedup in (0, 1):
                dispatch_out, out = _run_pipeline(host_lib, xq, ids, w1q, w3q, w2q,
                                                  gates, ep, wave, dedup, 2048)
                assert np.array_equal(dispatch_out, expected_dispatch)
                error = oracle.quantization_error(reference, out)
                assert error["max_rel"] < 2e-5
                assert error["mean_abs"] < 1e-6
                outputs.append(out)
        for candidate in outputs[1:]:
            assert np.array_equal(candidate, outputs[0])