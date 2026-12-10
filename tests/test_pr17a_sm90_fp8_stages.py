import ctypes
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from weave.jit.compiler import JitCompiler
from weave.jit.include_parser import parse_closure
from weave.profiles.loader import load_profile_by_hw
from weave.testing import oracle
from weave.testing.routing import expert_histogram, generate_routing

ROOT = Path(__file__).resolve().parents[1]
SM90_INCLUDE = ROOT / "backends" / "sm90" / "include"
SM103_INCLUDE = ROOT / "backends" / "sm103" / "include"
INCLUDES = (SM90_INCLUDE, SM103_INCLUDE)
TYPES = ROOT / "backends" / "sm90" / "include" / "weave" / "sm90" / "fp8_types.cuh"
STAGES = ROOT / "backends" / "sm90" / "include" / "weave" / "sm90" / "dispatch_gemm_fp8.cuh"
ARCH = "sm_90"


def _ptxas_module():
    spec = importlib.util.spec_from_file_location(
        "weave_check_ptxas", ROOT / "tools" / "ci" / "check_ptxas.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ptxas(source):
    return _ptxas_module().inspect(source, ARCH, INCLUDES)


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


def test_stage_headers_are_angle_bracket_closed():
    closure = parse_closure(STAGES, INCLUDES)
    assert "weave/sm90/fp8_types.cuh" in closure.digests
    assert "weave/sm103/ring_buffer.cuh" in closure.digests
    for name in ("fp8_types.cuh", "dispatch_gemm_fp8.cuh"):
        text = (STAGES.parent / name).read_text(encoding="utf-8")
        assert '#include "' not in text
        assert "\t" not in text


@pytest.mark.parametrize("header", ["fp8_types.cuh", "dispatch_gemm_fp8.cuh"])
def test_real_nvcc_sm90_zero_spill(header):
    result = ptxas(f"#include <weave/sm90/{header}>\n")
    assert result["fresh_compile"] is True
    assert result["stack_bytes"] == 0, header
    assert result["spill_bytes"] == 0, header
    assert "sm_90" in result["nvcc_version"] or "release 13.2" in result["nvcc_version"]


def test_real_nvcc_compiles_three_fp8_stage_kernels_zero_spill():
    result = ptxas("#include <weave/sm90/dispatch_gemm_fp8.cuh>\n")
    for kernel in ("dispatch_stage_kernel", "gemm1_stage_kernel", "gemm2_stage_kernel"):
        assert kernel in result["log"]
    clean = "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
    assert result["log"].count(clean) >= 3
    assert result["spill_bytes"] == 0 and result["stack_bytes"] == 0


HOST = r"""
#include <weave/sm90/dispatch_gemm_fp8.cuh>
using namespace weave::sm90;
extern "C" int sm90_mma_code(const char* name) { return mma_code_for(name); }
extern "C" int sm90_mma_ok(int code) { return mma_supported(code) ? 1 : 0; }
extern "C" int sm90_abi_ok(unsigned int tag, int mma) {
    return fp8_abi_valid(tag, mma) ? 1 : 0;
}
extern "C" int sm90_tile(int m, int* out6) {
    WgmmaTile t = wgmma_tile_for_m(m);
    int v[6] = {t.block_m, t.block_n, t.block_k, t.warps_m, t.warps_n, t.stages};
    for (int i = 0; i < 6; ++i) out6[i] = v[i];
    return wgmma_tile_legal(t) ? 1 : 0;
}
extern "C" int sm90_tiles(int m) { return wgmma_tiles_for_m(m); }
extern "C" int sm90_recipe(int code, int* out6) {
    WarpRecipe r = code == 1 ? kSm90_4D4N8E : kSm90_8D4N8E;
    int v[6] = {r.dispatch_warps, r.norm_warps, r.epilogue_warps, r.dispatch_regs,
                r.norm_regs, r.epilogue_regs};
    for (int i = 0; i < 6; ++i) out6[i] = v[i];
    return partition_fits(r) ? 1 : 0;
}
extern "C" int sm90_recipe_legal(int code, int* out6) {
    WarpRecipe r = legalize_partition(code == 1 ? kSm90_4D4N8E : kSm90_8D4N8E);
    int v[6] = {r.dispatch_warps, r.norm_warps, r.epilogue_warps, r.dispatch_regs,
                r.norm_regs, r.epilogue_regs};
    for (int i = 0; i < 6; ++i) out6[i] = v[i];
    return partition_fits(r) ? 1 : 0;
}
extern "C" long long sm90_recipe_regs(int code) {
    return weave::sm103::recipe_register_total(code == 1 ? kSm90_4D4N8E : kSm90_8D4N8E);
}
extern "C" int sm90_recipe_threads(int code) {
    return weave::sm103::recipe_threads(code == 1 ? kSm90_4D4N8E : kSm90_8D4N8E);
}
extern "C" int sm90_split_ok(int d, int k) {
    return split_valid(SpatialSplit{d, k}) ? 1 : 0;
}
extern "C" int sm90_split_asym(int d, int k) {
    return split_asymmetric(SpatialSplit{d, k}) ? 1 : 0;
}
extern "C" int sm90_regs(int bytes) { return reg_pull_per_lane(bytes); }
extern "C" int sm90_pull_ok(int bytes) { return reg_pull_supported(bytes) ? 1 : 0; }
extern "C" float sm90_quant(float v, float scale) { return fp8_quant(v, scale); }
extern "C" void sm90_quantize(const float* src, float* dst, long long n, float scale) {
    for (long long i = 0; i < n; ++i) dst[i] = fp8_quant(src[i], scale);
}
extern "C" int sm90_dispatch(const float* x, int hidden, const int* route,
                             const int* offsets, int n_experts, int dedup,
                             float scale, float* out, int* unique, int* expand,
                             int* counts) {
    int rows = 0;
    for (int e = 0; e < n_experts; ++e) {
        int off = offsets[e];
        int count = offsets[e + 1] - off;
        counts[e] = dispatch_expert_rows(x, hidden, route, off, count, dedup, scale,
                                         out + static_cast<long long>(off) * hidden,
                                         unique + off, expand + off);
        rows += count;
    }
    return rows;
}
extern "C" int sm90_pipeline(const float* x, int n_tokens, int hidden, int inter,
                             const int* route, const int* offsets, const int* m_e,
                             int n_experts, const float* w1, const float* w3,
                             const float* w2, const float* gates, int dedup,
                             float x_scale, int slots, int* unique, int* expand,
                             float* dispatch_out, float* ring_data, int* ring_state,
                             float* expert_out, float* out) {
    int stride = 0, total = 0;
    for (int e = 0; e < n_experts; ++e) {
        int need = wgmma_tile_for_m(m_e[e]).block_m * inter;
        if (need > stride) stride = need;
        total += wgmma_tiles_for_m(m_e[e]);
    }
    int task = 0;
    for (int e = 0; e < n_experts; ++e) {
        int off = offsets[e], m = m_e[e];
        int bm = wgmma_tile_for_m(m).block_m;
        const float* w1e = w1 + static_cast<long long>(e) * hidden * inter;
        const float* w3e = w3 + static_cast<long long>(e) * hidden * inter;
        const float* w2e = w2 + static_cast<long long>(e) * inter * hidden;
        for (int tile = 0; tile < wgmma_tiles_for_m(m); ++tile, ++task) {
            int row0 = tile * bm;
            int rows = m - row0;
            if (rows > bm) rows = bm;
            dispatch_expert_rows(x, hidden, route, off + row0, rows, dedup, x_scale,
                                 dispatch_out + static_cast<long long>(off + row0) * hidden,
                                 unique + off + row0, expand + off + row0);
            BoundedRingBuffer ring{ring_data, stride, slots,
                                   L2KBlockDependency{ring_state, slots}};
            const float* tok = dispatch_out + static_cast<long long>(off + row0) * hidden;
            if (!gemm1_fp8_into_ring(ring, task, tok, rows, hidden, inter, w1e, w3e)) {
                return -1;
            }
            float* row_out = expert_out + static_cast<long long>(off + row0) * hidden;
            if (!gemm2_fp8_from_ring(ring, task, rows, inter, hidden, w2e, row_out)) {
                return -2;
            }
            for (int r = 0; r < rows; ++r) {
                int token = route[off + row0 + r];
                float weight = gates ? gates[token] : 1.0f;
                weave::sm103::combine_accumulate(row_out + static_cast<long long>(r) * hidden,
                                   out + static_cast<long long>(token) * hidden,
                                   hidden, weight);
            }
        }
    }
    (void)n_tokens;
    return total;
}
"""


SIGNATURES = {
    "sm90_mma_code": ([ctypes.c_char_p], ctypes.c_int),
    "sm90_mma_ok": ([ctypes.c_int], ctypes.c_int),
    "sm90_abi_ok": ([ctypes.c_uint, ctypes.c_int], ctypes.c_int),
    "sm90_tile": ([ctypes.c_int, ctypes.POINTER(ctypes.c_int)], ctypes.c_int),
    "sm90_tiles": ([ctypes.c_int], ctypes.c_int),
    "sm90_recipe": ([ctypes.c_int, ctypes.POINTER(ctypes.c_int)], ctypes.c_int),
    "sm90_recipe_legal": ([ctypes.c_int, ctypes.POINTER(ctypes.c_int)], ctypes.c_int),
    "sm90_recipe_regs": ([ctypes.c_int], ctypes.c_longlong),
    "sm90_recipe_threads": ([ctypes.c_int], ctypes.c_int),
    "sm90_split_ok": ([ctypes.c_int, ctypes.c_int], ctypes.c_int),
    "sm90_split_asym": ([ctypes.c_int, ctypes.c_int], ctypes.c_int),
    "sm90_regs": ([ctypes.c_int], ctypes.c_int),
    "sm90_pull_ok": ([ctypes.c_int], ctypes.c_int),
    "sm90_quant": ([ctypes.c_float, ctypes.c_float], ctypes.c_float),
    "sm90_quantize": ([ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                       ctypes.c_longlong, ctypes.c_float], None),
    "sm90_dispatch": ([ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                       ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                       ctypes.c_int, ctypes.c_int, ctypes.c_float,
                       ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
                       ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)],
                      ctypes.c_int),
    "sm90_pipeline": ([ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
                       ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                       ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                       ctypes.c_int, ctypes.POINTER(ctypes.c_float),
                       ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                       ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_float,
                       ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                       ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float),
                       ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
                       ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)],
                      ctypes.c_int),
}


@pytest.fixture(scope="module")
def host_lib(tmp_path_factory):
    lib = build_host(tmp_path_factory.mktemp("pr17a"), "pr17a_host", HOST)
    for name, (args, restype) in SIGNATURES.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = restype
    return lib


def recipe_of(host_lib, code):
    out = np.zeros(6, dtype=np.int32)
    fits = host_lib.sm90_recipe(code, iptr(out))
    return fits, tuple(int(v) for v in out)


def legal_of(host_lib, code):
    out = np.zeros(6, dtype=np.int32)
    fits = host_lib.sm90_recipe_legal(code, iptr(out))
    return fits, tuple(int(v) for v in out)


def tile_of(host_lib, m):
    out = np.zeros(6, dtype=np.int32)
    assert host_lib.sm90_tile(int(m), iptr(out)) == 1
    return tuple(int(v) for v in out)


def block_m_of(host_lib, m):
    return tile_of(host_lib, m)[0]


def tiles_expected(host_lib, m_e):
    return sum(0 if int(m) == 0 else
               (int(m) + block_m_of(host_lib, m) - 1) // block_m_of(host_lib, m)
               for m in m_e)


def test_wgmma_m_to_blockm_table_covers_one_to_512(host_lib):
    seen = set()
    for m in range(1, 513):
        out = np.zeros(6, dtype=np.int32)
        assert host_lib.sm90_tile(m, iptr(out)) == 1, m
        tile = tuple(int(v) for v in out)
        assert all(v > 0 for v in tile)
        assert tile[0] >= min(m, 256)
        assert tile[0] % 8 == 0 and tile[1] % 8 == 0 and tile[2] % 32 == 0
        assert host_lib.sm90_tiles(m) * tile[0] >= m
        seen.add(tile)
    assert len(seen) == 7
    assert len({tile[0] for tile in seen}) == 7


def test_wgmma_buckets_couple_m_every_other_field(host_lib):
    def tile(m):
        out = np.zeros(6, dtype=np.int32)
        host_lib.sm90_tile(m, iptr(out))
        return tuple(int(v) for v in out)

    assert tile(1) == (16, 128, 128, 1, 4, 4)
    assert tile(16) == tile(1) and tile(17) == (32, 128, 128, 1, 4, 4)
    assert tile(64) == (64, 128, 128, 1, 4, 4)
    assert tile(65) == (96, 128, 64, 2, 4, 3)
    assert tile(96) == tile(65) and tile(97) == (128, 128, 64, 2, 4, 3)
    assert tile(129) == (192, 128, 64, 3, 4, 3)
    assert tile(193) == (256, 128, 64, 4, 4, 3)
    assert tile(512) == tile(193) and host_lib.sm90_tiles(512) == 2
    assert host_lib.sm90_tiles(0) == 0


def test_eight_d_by_four_n_by_eight_e_recipe_needs_legalizing(host_lib):
    fits4, r4 = recipe_of(host_lib, 1)
    fits8, r8 = recipe_of(host_lib, 2)
    assert fits4 == 1 and r4 == (4, 4, 8, 96, 72, 168)
    assert fits8 == 0 and r8 == (8, 4, 8, 64, 56, 192)
    assert host_lib.sm90_recipe_threads(2) == 640
    assert host_lib.sm90_recipe_regs(2) > 65536
    assert host_lib.sm90_recipe_regs(1) == 64512
    ok8, tuned8 = legal_of(host_lib, 2)
    assert ok8 == 1 and tuned8 == (8, 4, 8, 64, 56, 160)
    ok4, same4 = legal_of(host_lib, 1)
    assert ok4 == 1 and same4 == r4
    assert host_lib.sm90_recipe_regs(2) == 72704


def test_different_d_and_k_splits_are_legal_over_78_sms(host_lib):
    assert host_lib.sm90_split_ok(39, 39) == 1
    assert host_lib.sm90_split_asym(39, 39) == 0
    assert host_lib.sm90_split_ok(39, 38) == 1
    assert host_lib.sm90_split_asym(39, 38) == 1
    assert host_lib.sm90_split_ok(78, 0) == 1
    assert host_lib.sm90_split_ok(4, 74) == 1
    assert host_lib.sm90_split_ok(40, 40) == 0
    assert host_lib.sm90_split_ok(78, 1) == 0
    assert host_lib.sm90_split_ok(0, 0) == 0
    assert host_lib.sm90_split_ok(-1, 8) == 0


def test_only_fp8xfp8_is_accepted_by_the_sm90_contract(host_lib):
    assert host_lib.sm90_mma_code(b"fp8xfp8") == 0
    assert host_lib.sm90_mma_code(b"fp8xfp4") == 1
    assert host_lib.sm90_mma_code(b"fp16") == -1
    assert host_lib.sm90_mma_ok(0) == 1
    assert host_lib.sm90_mma_ok(1) == 0
    assert host_lib.sm90_abi_ok(0x46503853, 0) == 1
    assert host_lib.sm90_abi_ok(0x46503853, 1) == 0
    assert host_lib.sm90_abi_ok(0, 0) == 0
    h20 = load_profile_by_hw("sm90_nvidia_h20_78sm_ep8")
    assert (h20.arch, h20.num_sms_or_cus, h20.ep, h20.mma) == ("sm90", 78, 8, "fp8xfp8")


def test_dispatch_pulls_exactly_one_of_three_register_widths(host_lib):
    assert host_lib.sm90_pull_ok(1024) == 1
    assert host_lib.sm90_pull_ok(2048) == 1
    assert host_lib.sm90_pull_ok(4096) == 1
    assert host_lib.sm90_pull_ok(512) == 0
    assert [host_lib.sm90_regs(b) for b in (1024, 2048, 4096, 512)] == [8, 16, 32, 0]


def test_fp8_quant_matches_oracle_fake_quantize(host_lib):
    rng = np.random.default_rng(29)
    values = rng.normal(scale=2.0, size=257).astype(np.float32)
    scale = float(np.max(np.abs(values))) / 448.0
    got = np.full(values.shape, np.nan, dtype=np.float32)
    host_lib.sm90_quantize(fptr(values), fptr(got), values.size, ctypes.c_float(scale))
    reference = oracle.fake_quantize(values.astype(np.float64), "fp8")
    error = oracle.quantization_error(reference, got)
    assert error["max_rel"] < 1e-6
    assert float(np.abs(got).max()) == pytest.approx(float(np.abs(values).max()), rel=1e-6)
    assert host_lib.sm90_quant(ctypes.c_float(values[0]),
                               ctypes.c_float(scale)) == pytest.approx(
        float(reference[0]), rel=1e-6, abs=0.0)


def geometry(ids, n_experts):
    offsets = [0]
    route = []
    for expert in range(n_experts):
        route.extend(int(i) for i in np.flatnonzero(ids == expert))
        offsets.append(len(route))
    return (np.asarray(route, dtype=np.int32), np.asarray(offsets, dtype=np.int32),
            expert_histogram(ids, n_experts).astype(np.int32))


@pytest.mark.parametrize("spec", ["uniform", "zipf:1.1", "empty_experts", "odd_tail_m"])
def test_fp8_dispatch_keeps_m_out_equal_to_r_in(host_lib, spec):
    tokens, experts, hidden = 100, 6, 16
    ids = generate_routing(tokens, experts, spec, seed=31)
    route, offsets, _ = geometry(ids, experts)
    rng = np.random.default_rng(31)
    x = rng.normal(size=(tokens, hidden)).astype(np.float32)
    scale = float(np.max(np.abs(x))) / 448.0
    for dedup in (0, 1):
        out = np.full((tokens, hidden), np.nan, dtype=np.float32)
        unique = np.full(tokens, -1, dtype=np.int32)
        expand = np.full(tokens, -1, dtype=np.int32)
        counts = np.zeros(experts, dtype=np.int32)
        rows = host_lib.sm90_dispatch(fptr(x), hidden, iptr(route), iptr(offsets), experts,
                                      dedup, ctypes.c_float(scale), fptr(out), iptr(unique),
                                      iptr(expand), iptr(counts))
        assert rows == tokens
        assert np.all(np.isfinite(out))
        expected = oracle.fake_quantize(x.astype(np.float64), "fp8")[route]
        error = oracle.quantization_error(expected, out)
        assert error["max_rel"] < 1e-6
        if dedup == 0:
            hist = np.bincount(ids, minlength=experts)
            assert list(counts) == [int(m) for m in hist]
            starts = [int(o) for o, m in zip(offsets[:-1], hist) if m > 0]
            assert all(int(expand[o]) == 0 for o in starts)
        else:
            assert all(0 <= int(c) <= int(m) for c, m in
                       zip(counts, np.bincount(ids, minlength=experts)))


@pytest.mark.parametrize("spec", ["uniform", "zipf:1.1", "empty_experts", "odd_tail_m"])
def test_end_to_end_fp8_stages_match_oracle(host_lib, spec):
    tokens, experts, hidden, inter = 100, 6, 16, 12
    rng = np.random.default_rng(37)
    x = rng.normal(size=(tokens, hidden)).astype(np.float32)
    ids = generate_routing(tokens, experts, spec, seed=37)
    w1 = rng.normal(scale=0.1, size=(experts, hidden, inter)).astype(np.float32)
    w3 = rng.normal(scale=0.1, size=(experts, hidden, inter)).astype(np.float32)
    w2 = rng.normal(scale=0.1, size=(experts, inter, hidden)).astype(np.float32)
    gates = rng.uniform(0.5, 1.0, size=tokens).astype(np.float32)
    route, offsets, m_e = geometry(ids, experts)
    slots, dedup = 4, 1
    qw1, qw3, qw2 = (np.zeros_like(w) for w in (w1, w3, w2))
    for src, dst in ((w1, qw1), (w3, qw3), (w2, qw2)):
        scale = float(np.max(np.abs(src))) / 448.0
        host_lib.sm90_quantize(fptr(src), fptr(dst), src.size, ctypes.c_float(scale))
    stride = max(block_m_of(host_lib, m) for m in m_e) * inter
    dispatch_out = np.zeros((tokens, hidden), dtype=np.float32)
    unique = np.full(tokens, -1, dtype=np.int32)
    expand = np.full(tokens, -1, dtype=np.int32)
    ring = np.zeros((slots, stride), dtype=np.float32)
    state = np.zeros(slots, dtype=np.int32)
    expert_out = np.full((tokens, hidden), np.nan, dtype=np.float32)
    out = np.zeros((tokens, hidden), dtype=np.float32)
    total = host_lib.sm90_pipeline(
        fptr(x), tokens, hidden, inter, iptr(route), iptr(offsets), iptr(m_e), experts,
        fptr(qw1), fptr(qw3), fptr(qw2), fptr(gates), dedup,
        ctypes.c_float(float(np.max(np.abs(x))) / 448.0), slots, iptr(unique), iptr(expand),
        fptr(dispatch_out), fptr(ring), iptr(state), fptr(expert_out), fptr(out))
    expected_total = tiles_expected(host_lib, m_e)
    assert total > 0
    assert total == expected_total
    assert int(np.count_nonzero(state)) >= 1
    assert int(state.sum()) == 2 * total
    reference = oracle.moe_forward_quantized(x.astype(np.float64), ids,
                                             w1.astype(np.float64), w3.astype(np.float64),
                                             w2.astype(np.float64), kind="fp8",
                                             gates=gates.astype(np.float64))
    error = oracle.quantization_error(reference, out)
    assert error["max_rel"] < 2e-5
    assert error["mean_abs"] < 1e-6
    assert expected_total == total
