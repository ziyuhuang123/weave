// Host heuristics, symmetric-buffer layout/slicer, TMA descriptor builder, and
// JIT launcher for the v2 MegaMoE fp8xfp4 inference path.
//
// Adapted from deepseek-ai/DeepGEMM commit 09e7d8e (Public release 26/11/26, #525),
// MIT License:
//   - csrc/jit_kernels/heuristics/mega_moe.hpp
//   - csrc/jit_kernels/heuristics/mega_moe_inference.hpp
//   - csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe_inference.hpp
//   - csrc/jit_kernels/impls/runtime_utils.hpp
// Compiled in its own translation unit so <deep_gemm/v2_inference/...> headers
// stay completely isolated from Weave v1's <deep_gemm/...> headers.

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include "../utils/format.hpp"
#include <iostream>
#include <limits>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include <cuda.h>
#include <torch/python.h>

#include <deep_jit/backend/cuda/driver.hpp>
#include <deep_jit/utils/env.hpp>

#include "../utils/exception.hpp"
#include "../utils/math.hpp"
#include "../utils/weave_launch_config.hpp"
#include "../jit/compile_only.hpp"
#include "../runtime/runtime.hpp"
#include "locality_domain.hpp"

#include <deep_gemm/v2_inference/common/types.cuh>
#include <deep_gemm/v2_inference/layout/sym_buffer.cuh>
#include <deep_gemm/v2_inference/layout/mega_moe_inference.cuh>
#include <deep_gemm/v2_inference/scheduler/mega_moe/inference.cuh>

#include "mega_moe_v2.hpp"

namespace deep_gemm::mega_v2 {
namespace {

constexpr int kSM100SmemCapacity = 232448;

inline torch::Tensor make_buffer_view_v2(
    const torch::Tensor& buffer,
    const int64_t offset_bytes,
    const torch::IntArrayRef sizes,
    const torch::TensorOptions& options) {
    return torch::from_blob(
        static_cast<uint8_t*>(buffer.data_ptr()) + offset_bytes,
        sizes,
        [keep = buffer](void*) {},
        options);
}

inline torch::Tensor make_buffer_view_v2(
    const torch::Tensor& buffer,
    const int64_t offset_bytes,
    const torch::IntArrayRef sizes,
    const torch::IntArrayRef strides,
    const torch::TensorOptions& options) {
    return torch::from_blob(
        static_cast<uint8_t*>(buffer.data_ptr()) + offset_bytes,
        sizes,
        strides,
        [keep = buffer](void*) {},
        options);
}

inline MmaKind parse_mma_kind_v2(const std::string& mma_type_str) {
    if (mma_type_str == "bf16xbf16")
        return MmaKind::BF16;
    DG_HOST_ASSERT(mma_type_str == "fp8xfp4" or mma_type_str == "fp8xfp8");
    return MmaKind::MXFP8FP4;
}

inline int get_num_mma_elem_bytes_v2(const MmaKind& mma_kind) {
    return mma_kind == MmaKind::BF16 ? 2 : 1;
}

inline bool is_mma_with_sf_v2(const MmaKind& mma_kind) {
    return mma_kind == MmaKind::MXFP8FP4;
}

// Adapted verbatim from deepseek-ai/DeepGEMM 09e7d8e csrc/jit_kernels/heuristics/mega_moe.hpp (MIT)
inline std::tuple<int, int> get_pull_config_v2(const int& num_hidden_bytes) {
    DG_HOST_ASSERT(num_hidden_bytes > 0 and num_hidden_bytes <= 16384 and num_hidden_bytes % 128 == 0);
    if (num_hidden_bytes == 512) return std::make_tuple(512, 8);
    if (num_hidden_bytes == 768) return std::make_tuple(768, 5);
    if (num_hidden_bytes == 1024) return std::make_tuple(1024, 4);
    if (num_hidden_bytes == 1536) return std::make_tuple(1536, 3);
    if (num_hidden_bytes == 2048) return std::make_tuple(2048, 2);
    if (num_hidden_bytes == 2304) return std::make_tuple(2304, 2);
    if (num_hidden_bytes == 3072) return std::make_tuple(3072, 1);
    if (num_hidden_bytes == 3584) return std::make_tuple(3584, 1);
    if (num_hidden_bytes == 4096) return std::make_tuple(4096, 1);
    if (num_hidden_bytes == 4608) return std::make_tuple(4608, 1);
    if (num_hidden_bytes == 5120) return std::make_tuple(5120, 1);
    if (num_hidden_bytes == 6144) return std::make_tuple(3072, 1);
    if (num_hidden_bytes == 7168) return std::make_tuple(3584, 1);
    if (num_hidden_bytes == 8192) return std::make_tuple(4096, 1);
    if (num_hidden_bytes == 10240) return std::make_tuple(2560, 1);
    if (num_hidden_bytes == 14336) return std::make_tuple(3584, 1);

    if (num_hidden_bytes <= 4096)
        return std::make_tuple(num_hidden_bytes, 4096 / num_hidden_bytes);
    int num_bytes_per_pull = num_hidden_bytes;
    while (num_bytes_per_pull > 4096 and num_bytes_per_pull % 32 == 0)
        num_bytes_per_pull /= 2;
    return std::make_tuple(num_bytes_per_pull, 1);
}

struct GemmTupleV2 {
    int bm = 0;
    int store_bm = 0;
    int bk = 0;
    int stages = 0;
    int epi = 0;
};

inline GemmTupleV2 parse_gemm_tuple_v2(const char* raw_c, const char* knob_name) {
    GemmTupleV2 out;
    if (raw_c == nullptr)
        return out;
    const std::string raw(raw_c);
    if (raw.empty() or raw == "0" or raw == "auto")
        return out;
    int* fields[5] = {&out.bm, &out.store_bm, &out.bk, &out.stages, &out.epi};
    size_t start = 0;
    int idx = 0;
    while (start <= raw.size() and idx < 5) {
        size_t pos = raw.find(':', start);
        const std::string tok = (pos == std::string::npos) ? raw.substr(start) : raw.substr(start, pos - start);
        if (not tok.empty()) {
            int value = 0;
            const auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), value);
            if (ec != std::errc() or ptr != tok.data() + tok.size())
                DG_HOST_UNREACHABLE(std::string(knob_name) + ": field " + std::to_string(idx) +
                                    " must be an integer in bm:store_bm:bk:stages:epi, got '" + tok + "'");
            *fields[idx] = value;
        }
        if (pos == std::string::npos)
            break;
        start = pos + 1;
        ++ idx;
    }
    return out;
}

inline int default_store_block_m_v2(const int& block_m) {
    if (block_m <= 16) return 8;
    if (block_m <= 64) return 16;
    if (block_m == 80) return 8;
    if (block_m == 96) return 16;
    if (block_m == 160) return 16;
    if (block_m <= 192) return 32;
    return 40;
}

struct MegaMoEInferenceConfigV2 {
    int block_m, block_n, block_k;
    int load_block_m, load_block_n;
    int store_block_m;
    int store_block_m_l2;
    int sf_block_m, sf_block_n;
    int num_ring_tokens;
    int num_sf_ring_tokens;
    int swizzle_acts_mode, swizzle_weights_mode;
    int num_stages, smem_size;
    int num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads;
    int num_bytes_per_pull;
    int num_pull_tokens;
    int reg_pull_bytes;
    int dispatch_active_sms;
};

// Adapted from deepseek-ai/DeepGEMM 09e7d8e csrc/jit_kernels/heuristics/mega_moe_inference.hpp (MIT)
// with WEAVE_GEMM1_CONFIG / WEAVE_GEMM2_CONFIG overrides.
inline std::tuple<int, int, int, int, int, int> get_block_config_v2(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& num_tokens,
    const MmaKind& mma_kind,
    const WeaveLaunchConfig& cfg = WeaveLaunchConfig::startup_env()) {
    (void) num_max_tokens_per_rank;
    const float num_expected_tokens = static_cast<float>(num_tokens) * num_ranks * num_topk / num_experts;
    const float num_covered_tokens = num_expected_tokens + std::sqrt(num_expected_tokens);

    int block_m = num_expected_tokens <= 10 ? 16 : 32;
    if (num_expected_tokens > 24) {
        int num_blocks = static_cast<int>(std::ceil(num_covered_tokens / 240));
        if (num_blocks == 1 and num_covered_tokens > 192 and num_experts / num_ranks < 14)
            num_blocks = 2;
        for (const int& candidate : {64, 128, 192, 240}) {
            block_m = candidate;
            if (num_blocks * candidate >= num_covered_tokens)
                break;
        }
    }

    const auto g1 = parse_gemm_tuple_v2(cfg.raw("WEAVE_GEMM1_CONFIG"), "WEAVE_GEMM1_CONFIG");
    const auto g2 = parse_gemm_tuple_v2(cfg.raw("WEAVE_GEMM2_CONFIG"), "WEAVE_GEMM2_CONFIG");
    if (g1.bm > 0)
        block_m = g1.bm;
    else if (g2.bm > 0)
        block_m = g2.bm;
    if (g1.bm > 0 and g2.bm > 0)
        DG_HOST_ASSERT(g1.bm == g2.bm);

    const int def_store = default_store_block_m_v2(block_m);
    const int store_block_m_l1 = g1.store_bm > 0 ? g1.store_bm : def_store;
    const int store_block_m_l2 = g2.store_bm > 0 ? g2.store_bm : (g1.store_bm > 0 ? g1.store_bm : def_store);
    int block_k = 128 / get_num_mma_elem_bytes_v2(mma_kind);
    if (g1.bk > 0)
        block_k = g1.bk;
    else if (g2.bk > 0)
        block_k = g2.bk;
    DG_HOST_ASSERT(block_k == 128 or block_k == 256);

    DG_HOST_ASSERT(std::any_of(
        layout::inference::kCandidateBlockM,
        layout::inference::kCandidateBlockM + layout::inference::kNumCandidateBlockMs,
        [=](const auto& candidate) { return candidate == block_m; }));
    const int wg_block_m = block_m / 2;
    DG_HOST_ASSERT(store_block_m_l1 > 0 and store_block_m_l1 % 8 == 0 and wg_block_m % store_block_m_l1 == 0);
    DG_HOST_ASSERT(store_block_m_l2 > 0 and store_block_m_l2 % 8 == 0 and wg_block_m % store_block_m_l2 == 0);

    return {2, block_m, store_block_m_l1, store_block_m_l2, block_k, 2 * 128};
}

inline std::pair<int, int> get_pipeline_config_v2(
    const int& smem_capacity,
    const int& num_experts, const int& hidden,
    const int& block_m, const int& block_n, const int& block_k,
    const int& num_bytes_per_pull, const int& num_pull_tokens,
    const int& store_block_m_l1, const int& store_block_m_l2,
    const int& sf_block_m, const int& sf_block_n, const int& gran_k,
    const int& num_dispatch_warps, const int& num_epilogue_warps,
    const MmaKind& mma_kind,
    const int& reg_pull_bytes = 0,
    const int& stages_override = 0) {
    (void) hidden;
    constexpr int kSmemAlignment = 1024;
    constexpr int kNumEpilogueStages = 2;
    constexpr int kNumTMAStoreStages = 2;
    const int num_mma_elem_bytes = get_num_mma_elem_bytes_v2(mma_kind);

    const int load_block_m = block_m / 2;

    const int smem_expert_count_size = align(
        num_experts * static_cast<int>(sizeof(uint32_t)), kSmemAlignment);
    const int smem_send_buffers_size = reg_pull_bytes > 0
        ? 0
        : align(num_dispatch_warps * (num_bytes_per_pull * num_pull_tokens), kSmemAlignment);
    const int smem_dispatch_size = smem_expert_count_size + smem_send_buffers_size;

    const auto num_epilogue_warpgroups = num_epilogue_warps / 4;
    const int smem_cd_l1 = num_epilogue_warpgroups * store_block_m_l1 * (block_n / 2) * kNumTMAStoreStages * num_mma_elem_bytes
        + (is_mma_with_sf_v2(mma_kind) ? num_epilogue_warpgroups * store_block_m_l1 * static_cast<int>(sizeof(uint16_t)) : 0);
    const int smem_cd_l2 = num_epilogue_warpgroups * store_block_m_l2 * block_n * static_cast<int>(sizeof(uint16_t));
    const int smem_cd = align(std::max(smem_cd_l1, smem_cd_l2), kSmemAlignment);

    constexpr int kNumScheduleStages = 2;
    const int smem_task_info = kNumScheduleStages * static_cast<int>(sizeof(mega_moe::inference::TaskInfo<true>));
    const int smem_barriers = (num_dispatch_warps + kNumEpilogueStages * 2 + num_epilogue_warps * 2 + kNumScheduleStages * 2) * 8;
    const int smem_amax_reduction = is_mma_with_sf_v2(mma_kind) ?
        store_block_m_l1 * num_epilogue_warps * static_cast<int>(sizeof(float)) : 0;
    const int smem_tmem_ptr = 4;

    const int smem_sfa_per_stage = is_mma_with_sf_v2(mma_kind) ? sf_block_m * (block_k / gran_k) : 0;
    const int smem_sfb_per_stage = is_mma_with_sf_v2(mma_kind) ? sf_block_n * (block_k / gran_k) : 0;
    const int smem_a_size_per_stage = load_block_m * block_k * num_mma_elem_bytes;
    const int smem_b_size_per_stage = block_n * block_k * num_mma_elem_bytes;
    DG_HOST_ASSERT(smem_a_size_per_stage % kSmemAlignment == 0);
    DG_HOST_ASSERT(smem_b_size_per_stage % kSmemAlignment == 0);
    const int smem_stage_barriers = 2 * 8;
    const int smem_size_per_stage = smem_a_size_per_stage + smem_b_size_per_stage +
        smem_sfa_per_stage + smem_sfb_per_stage + smem_stage_barriers;

    const int smem_fixed = smem_dispatch_size + smem_cd + smem_amax_reduction +
        smem_barriers + smem_task_info + smem_tmem_ptr;
    const int max_stages = (smem_capacity - smem_fixed) / smem_size_per_stage;
    DG_HOST_ASSERT(max_stages >= 2);
    int num_stages = max_stages;
    if (stages_override > 0) {
        DG_HOST_ASSERT(stages_override >= 2 and stages_override <= max_stages);
        num_stages = stages_override;
    }
    return {num_stages, smem_fixed + num_stages * smem_size_per_stage};
}

inline MegaMoEInferenceConfigV2 get_config_v2(
    const int& num_ranks, const int& num_experts, const int& num_experts_per_rank,
    const int& num_max_tokens_per_rank, const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const int& num_ring_tokens, const int& num_sf_ring_tokens,
    const MmaKind& mma_kind,
    const int& num_sms,
    const WeaveLaunchConfig& cfg) {
    const auto [cluster_size, block_m, store_block_m, store_block_m_l2, block_k, num_epilogue_threads] =
        get_block_config_v2(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, num_tokens, mma_kind, cfg);
    (void) cluster_size;
    DG_HOST_ASSERT(num_ring_tokens % block_m == 0);
    DG_HOST_ASSERT(hidden % block_k == 0 and intermediate_hidden % block_k == 0);
    const auto g1 = parse_gemm_tuple_v2(cfg.raw("WEAVE_GEMM1_CONFIG"), "WEAVE_GEMM1_CONFIG");
    const auto g2 = parse_gemm_tuple_v2(cfg.raw("WEAVE_GEMM2_CONFIG"), "WEAVE_GEMM2_CONFIG");
    const int stages_override = g1.stages > 0 ? g1.stages : g2.stages;
    const int block_n = 128;
    const int load_block_m = block_m / 2;
    const int load_block_n = block_n;
    const int sf_block_m = is_mma_with_sf_v2(mma_kind) ? align(block_m, 128) : 0;
    const int sf_block_n = is_mma_with_sf_v2(mma_kind) ? align(block_n, 128) : 0;
    const int swizzle_acts_mode = 128;
    const int swizzle_weights_mode = 128;
    const int gran_k = 32;

    const int raw_dispatch_warps = cfg.get<int>("WEAVE_DISPATCH_WARPS", nullptr, nullptr, 0);
    DG_HOST_ASSERT(raw_dispatch_warps == 0 or raw_dispatch_warps == 4 or raw_dispatch_warps == 8);
    const int num_dispatch_warps = raw_dispatch_warps == 0 ? 4 : raw_dispatch_warps;
    const int num_dispatch_threads = num_dispatch_warps * 32;
    const int num_non_epilogue_threads = 128;
    const int num_hidden_bytes = hidden * get_num_mma_elem_bytes_v2(mma_kind);
    int reg_pull_bytes = cfg.get<int>(
        "WEAVE_REG_PULL_BYTES", "DG_TUNE_D2_REG_PULL_BYTES", "DG_ISOLATED_D2_REG_PULL_BYTES", 0);
    DG_HOST_ASSERT(reg_pull_bytes == 0 or reg_pull_bytes == 1024 or reg_pull_bytes == 2048 or reg_pull_bytes == 4096);
    // 20-warp CTA caps register pull wave at 2048B to stay within the 60416-register pool with 0 spills
    if (num_dispatch_warps == 8 and reg_pull_bytes > 2048)
        reg_pull_bytes = 2048;
    if (reg_pull_bytes > 0)
        DG_HOST_ASSERT(num_hidden_bytes % reg_pull_bytes == 0);

    const int raw_dispatch_active_sms = cfg.get<int>("WEAVE_DISPATCH_ACTIVE_SMS", nullptr, nullptr, 0);
    DG_HOST_ASSERT(raw_dispatch_active_sms >= 0);
    const int dispatch_active_sms =
        (raw_dispatch_active_sms == 0 or raw_dispatch_active_sms >= num_sms) ? 0 : raw_dispatch_active_sms;

    auto [num_bytes_per_pull, num_pull_tokens] = get_pull_config_v2(num_hidden_bytes);
    if (reg_pull_bytes > 0) {
        num_bytes_per_pull = reg_pull_bytes;
        num_pull_tokens = 1;
    }

    const auto [num_stages, smem_size] = get_pipeline_config_v2(
        kSM100SmemCapacity,
        num_experts, hidden,
        block_m, block_n, block_k,
        num_bytes_per_pull, num_pull_tokens, store_block_m, store_block_m_l2,
        sf_block_m, sf_block_n, gran_k,
        num_dispatch_threads / 32, num_epilogue_threads / 32,
        mma_kind,
        reg_pull_bytes,
        stages_override);

    return MegaMoEInferenceConfigV2{
        block_m, block_n, block_k,
        load_block_m, load_block_n, store_block_m, store_block_m_l2,
        sf_block_m, sf_block_n,
        num_ring_tokens, is_mma_with_sf_v2(mma_kind) ? num_sf_ring_tokens : 0,
        swizzle_acts_mode, swizzle_weights_mode,
        num_stages, smem_size,
        num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads,
        num_bytes_per_pull, num_pull_tokens,
        reg_pull_bytes, dispatch_active_sms
    };
}

inline std::string to_string_dtype_v2(const at::ScalarType& dtype, const bool& fp4_unpacked_smem = true) {
    switch (dtype) {
        case torch::kInt:           return "int";
        case torch::kFloat:         return "float";
        case torch::kBFloat16:      return "cutlass::bfloat16_t";
        case torch::kFloat8_e4m3fn: return "cutlass::float_e4m3_t";
        case kPackedFP4:            return fp4_unpacked_smem ? "cutlass::detail::float_e2m1_unpacksmem_t"
                                                             : "cutlass::float_e2m1_t";
        default: DG_HOST_UNREACHABLE("Unsupported dtype");
    }
}

inline std::string to_string_float_v2(const float& v) {
    if (std::isfinite(v))
        return std::format("{}0x{:a}f", std::signbit(v) ? "-" : "", std::abs(v));
    if (std::isinf(v))
        return v > 0 ? "cute::numeric_limits<float>::infinity()"
                     : "-cute::numeric_limits<float>::infinity()";
    DG_HOST_UNREACHABLE("NaN input is not supported");
}

inline CUtensorMapDataType aten_dtype_to_tma_dtype_v2(
    const at::ScalarType& dtype, const bool& fp4_unpacked_smem = true) {
    switch (dtype) {
        case torch::kInt:           return CU_TENSOR_MAP_DATA_TYPE_INT32;
        case torch::kFloat:         return CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
        case torch::kBFloat16:      return CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
        case torch::kFloat8_e4m3fn: return CU_TENSOR_MAP_DATA_TYPE_UINT8;
        case kPackedFP4:            return fp4_unpacked_smem ? CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B
                                                             : CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B;
        default: DG_HOST_UNREACHABLE("Unsupported dtype");
    }
}

inline CUtensorMapSwizzle mode_to_tma_swizzle_v2(const int& mode) {
    switch (mode) {
        case   0:
        case  16: return CU_TENSOR_MAP_SWIZZLE_NONE;
        case  32: return CU_TENSOR_MAP_SWIZZLE_32B;
        case  64: return CU_TENSOR_MAP_SWIZZLE_64B;
        case 128: return CU_TENSOR_MAP_SWIZZLE_128B;
        default: DG_HOST_UNREACHABLE("Unsupported swizzling mode");
    }
}

inline CUtensorMap make_tma_2d_desc_v2(
    const torch::Tensor& t,
    int gmem_inner_dim, int gmem_outer_dim,
    int smem_inner_dim, int smem_outer_dim,
    const int& gmem_outer_stride,
    const int& swizzle_mode) {
    const auto elem_size = static_cast<int>(t.element_size());
    const auto num_stride_bytes = static_cast<uint32_t>(gmem_outer_stride) * static_cast<uint32_t>(elem_size);
    DG_HOST_ASSERT(reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16u == 0u);
    DG_HOST_ASSERT(num_stride_bytes % 16u == 0u);
    if (swizzle_mode != 0)
        smem_inner_dim = swizzle_mode / elem_size;
    if (t.scalar_type() == kPackedFP4)
        DG_HOST_ASSERT(gmem_inner_dim % 128 == 0);

    CUtensorMap tensor_map;
    const cuuint64_t gmem_dims[2] = {static_cast<cuuint64_t>(gmem_inner_dim), static_cast<cuuint64_t>(gmem_outer_dim)};
    const cuuint32_t smem_dims[2] = {static_cast<cuuint32_t>(smem_inner_dim), static_cast<cuuint32_t>(smem_outer_dim)};
    const cuuint64_t gmem_strides[1] = {static_cast<cuuint64_t>(gmem_outer_stride) * static_cast<cuuint64_t>(elem_size)};
    const cuuint32_t elem_strides[2] = {1, 1};
    DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuTensorMapEncodeTiled(
        &tensor_map, aten_dtype_to_tma_dtype_v2(t.scalar_type()),
        2, t.data_ptr(), gmem_dims, gmem_strides, smem_dims, elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE, mode_to_tma_swizzle_v2(swizzle_mode),
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return tensor_map;
}

inline CUtensorMap make_tma_4d_desc_v2(
    const torch::Tensor& t,
    int gmem_dim_0, int gmem_dim_1, int gmem_dim_2, int gmem_dim_3,
    int smem_dim_0, int smem_dim_1, int smem_dim_2, int smem_dim_3,
    const int64_t& gmem_stride_0, const int64_t& gmem_stride_1, const int64_t& gmem_stride_2,
    const int& swizzle_mode) {
    const auto elem_size = static_cast<int>(t.element_size());
    const auto s0 = static_cast<cuuint64_t>(gmem_stride_0) * elem_size;
    const auto s1 = static_cast<cuuint64_t>(gmem_stride_1) * elem_size;
    const auto s2 = static_cast<cuuint64_t>(gmem_stride_2) * elem_size;
    DG_HOST_ASSERT(reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16u == 0u);
    DG_HOST_ASSERT(s0 % 16u == 0u and s1 % 16u == 0u and s2 % 16u == 0u);
    if (swizzle_mode != 0)
        smem_dim_0 = swizzle_mode / elem_size;
    if (t.scalar_type() == kPackedFP4)
        DG_HOST_ASSERT(gmem_dim_0 % 128 == 0);

    CUtensorMap tensor_map;
    const cuuint64_t gmem_dims[4] = {
        static_cast<cuuint64_t>(gmem_dim_0), static_cast<cuuint64_t>(gmem_dim_1),
        static_cast<cuuint64_t>(gmem_dim_2), static_cast<cuuint64_t>(gmem_dim_3)};
    const cuuint32_t smem_dims[4] = {
        static_cast<cuuint32_t>(smem_dim_0), static_cast<cuuint32_t>(smem_dim_1),
        static_cast<cuuint32_t>(smem_dim_2), static_cast<cuuint32_t>(smem_dim_3)};
    const cuuint64_t gmem_strides[3] = {s0, s1, s2};
    const cuuint32_t elem_strides[4] = {1, 1, 1, 1};
    DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuTensorMapEncodeTiled(
        &tensor_map, aten_dtype_to_tma_dtype_v2(t.scalar_type()),
        4, t.data_ptr(), gmem_dims, gmem_strides, smem_dims, elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE, mode_to_tma_swizzle_v2(swizzle_mode),
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return tensor_map;
}

inline CUtensorMap make_tma_weights_2d_desc_v2(
    const torch::Tensor& t, const int& block_k, const int& load_block_n, const int& swizzle_mode) {
    const auto num_domains = locality_domain::get_num_locality_domains();
    const bool localized = t.dim() == 3;
    const auto n_per_domain = static_cast<int>(localized ? t.size(1) : t.size(0) / num_domains);
    const auto k = static_cast<int>(t.size(-1)) * (t.scalar_type() == kPackedFP4 ? 2 : 1);
    const int64_t slice_stride = localized ? t.stride(0) : n_per_domain * t.stride(-2);
    return make_tma_4d_desc_v2(
        t,
        k, n_per_domain, num_domains, 1,
        block_k, load_block_n, 1, 1,
        t.stride(-2), slice_stride, slice_stride * num_domains,
        swizzle_mode);
}

inline CUtensorMap make_tma_weights_3d_desc_v2(
    const torch::Tensor& t, const int& block_k, const int& load_block_n, const int& swizzle_mode) {
    const auto num_domains = locality_domain::get_num_locality_domains();
    const bool localized = t.dim() == 4;
    const auto num_batches = static_cast<int>(t.size(localized ? 1 : 0));
    const auto n_per_domain = static_cast<int>(localized ? t.size(2) : t.size(1) / num_domains);
    const auto k = static_cast<int>(t.size(-1)) * (t.scalar_type() == kPackedFP4 ? 2 : 1);
    const int64_t slice_stride = localized ? t.stride(0) : n_per_domain * t.stride(-2);
    return make_tma_4d_desc_v2(
        t,
        k, n_per_domain, num_domains, num_batches,
        block_k, load_block_n, 1, 1,
        t.stride(-2), slice_stride, t.stride(localized ? 1 : 0),
        swizzle_mode);
}

inline CUtensorMap make_tma_sf_desc_v2(
    const torch::Tensor& t,
    int shape_mn, int shape_k,
    const int& block_mn, const int& gran_k,
    const int& num_groups,
    const int& smem_outer_dim,
    const int& sf_k_stride) {
    shape_mn = get_tma_aligned_size(shape_mn, static_cast<int>(t.element_size()));
    const auto gmem_outer_stride = sf_k_stride == 0 ? shape_mn : sf_k_stride;
    DG_HOST_ASSERT(gmem_outer_stride >= shape_mn);
    return make_tma_2d_desc_v2(
        t,
        shape_mn, ceil_div(shape_k, gran_k * (t.scalar_type() == torch::kFloat ? 1 : 4)) * num_groups,
        block_mn, smem_outer_dim,
        gmem_outer_stride,
        0);
}

} // namespace

int get_token_alignment(const WeaveLaunchConfig& cfg) {
    (void) cfg;
    return layout::inference::kLCMCandidateBlockM;
}

int get_block_m(
    int num_ranks, int num_experts,
    int num_max_tokens_per_rank, int num_tokens, int num_topk,
    const std::string& mma_type,
    const WeaveLaunchConfig& cfg) {
    DG_HOST_ASSERT(num_tokens >= 0);
    const auto mma_kind = parse_mma_kind_v2(mma_type);
    const auto [cluster_size, block_m, store_block_m, store_block_m_l2, block_k, num_epilogue_threads] =
        get_block_config_v2(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, num_tokens, mma_kind, cfg);
    (void) cluster_size; (void) store_block_m; (void) store_block_m_l2; (void) block_k; (void) num_epilogue_threads;
    return block_m;
}

std::tuple<int64_t, SlicerFn> build_buffer_and_slicer(
    int num_ranks, int num_experts,
    int num_max_tokens_per_rank, int num_topk,
    int hidden, int intermediate_hidden,
    const std::string& mma_type, const std::string& activation,
    int num_shared_experts,
    int num_ring_tokens, int num_sf_ring_tokens) {
    DG_HOST_ASSERT(num_ranks > 0 and static_cast<uint32_t>(num_ranks) <= layout::kNumMaxRanks);
    DG_HOST_ASSERT(num_experts > 0 and num_experts % num_ranks == 0);
    DG_HOST_ASSERT(num_max_tokens_per_rank > 0 and num_topk > 0 and num_topk <= 32);
    DG_HOST_ASSERT(hidden > 0 and intermediate_hidden > 0);
    DG_HOST_ASSERT(activation == "swiglu");
    DG_HOST_ASSERT(num_shared_experts >= 0);
    DG_HOST_ASSERT(num_ring_tokens > 0);

    const int shared_intermediate_hidden = intermediate_hidden * num_shared_experts;
    const auto mma_kind = parse_mma_kind_v2(mma_type);
    const auto with_sf = is_mma_with_sf_v2(mma_kind);

    const auto mega_buffer = layout::inference::MegaMoEBuffer(
        nullptr, hidden, intermediate_hidden,
        num_ranks, num_experts, num_max_tokens_per_rank,
        num_topk, num_ring_tokens, with_sf ? num_sf_ring_tokens : 0, with_sf,
        num_shared_experts);

    if (with_sf) {
        DG_HOST_ASSERT(hidden % 128 == 0 and intermediate_hidden % 128 == 0);
        DG_HOST_ASSERT(shared_intermediate_hidden % 128 == 0);
        DG_HOST_ASSERT(num_sf_ring_tokens > 0 and num_sf_ring_tokens % 4 == 0);
    }

    auto slice_input_buffers = [=](const torch::Tensor& buffer) {
        DG_HOST_ASSERT(buffer.is_contiguous());
        DG_HOST_ASSERT(buffer.nbytes() >= static_cast<size_t>(mega_buffer.get_num_bytes()));
        auto x = make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.input_token_buffer.base),
            {num_max_tokens_per_rank, hidden},
            torch::TensorOptions().dtype(with_sf ? torch::kFloat8_e4m3fn : torch::kBFloat16).device(buffer.device()));
        auto x_sf = with_sf ? make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.input_sf_buffer.base),
            {num_max_tokens_per_rank, hidden / 128},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();
        auto topk_idx = make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.input_topk_idx_buffer.base),
            {num_max_tokens_per_rank, num_topk},
            torch::TensorOptions().dtype(torch::kInt64).device(buffer.device()));
        auto topk_weights = make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.input_topk_weights_buffer.base),
            {num_max_tokens_per_rank, num_topk},
            torch::TensorOptions().dtype(torch::kFloat32).device(buffer.device()));

        const auto shared_sf_rows = layout::inference::get_num_max_shared_sf_tokens(num_max_tokens_per_rank);
        auto shared_l1_acts = x;
        auto shared_l1_acts_sf = (with_sf and num_shared_experts > 0) ? make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.shared_l1_sf_buffer.base),
            {shared_sf_rows, hidden / 128},
            {1, shared_sf_rows},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();
        auto shared_l2_acts = num_shared_experts > 0 ? make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.shared_l2_token_buffer.base),
            {num_max_tokens_per_rank, shared_intermediate_hidden},
            torch::TensorOptions().dtype(with_sf ? torch::kFloat8_e4m3fn : torch::kBFloat16).device(buffer.device())) : torch::Tensor();
        auto shared_l2_acts_sf = (with_sf and num_shared_experts > 0) ? make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.shared_l2_sf_buffer.base),
            {shared_sf_rows, shared_intermediate_hidden / 128},
            {1, shared_sf_rows},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();

        auto l1_acts = make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.l1_token_buffer.base),
            {num_ring_tokens, hidden},
            torch::TensorOptions().dtype(with_sf ? torch::kFloat8_e4m3fn : torch::kBFloat16).device(buffer.device()));
        auto l1_acts_sf = with_sf ? make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.l1_sf_buffer.base),
            {num_sf_ring_tokens, hidden / 128},
            {1, num_sf_ring_tokens},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();
        auto l2_acts = make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.l2_token_buffer.base),
            {num_ring_tokens, intermediate_hidden},
            torch::TensorOptions().dtype(with_sf ? torch::kFloat8_e4m3fn : torch::kBFloat16).device(buffer.device()));
        auto l2_acts_sf = with_sf ? make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.l2_sf_buffer.base),
            {num_sf_ring_tokens, intermediate_hidden / 128},
            {1, num_sf_ring_tokens},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();
        return std::make_tuple(x, x_sf, topk_idx, topk_weights,
                               shared_l1_acts, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                               l1_acts, l1_acts_sf, l2_acts, l2_acts_sf);
    };
    return {mega_buffer.get_num_bytes(), slice_input_buffers};
}

std::tuple<int64_t, SlicerFn> get_symm_buffer_size(
    int num_ranks, int num_experts,
    int num_max_tokens_per_rank, int num_topk,
    int hidden, int intermediate_hidden,
    const std::string& mma_type, const std::string& activation,
    int num_shared_experts,
    const WeaveLaunchConfig& cfg) {
    (void) cfg;
    DG_HOST_ASSERT(num_ranks > 0 and static_cast<uint32_t>(num_ranks) <= layout::kNumMaxRanks);
    DG_HOST_ASSERT(num_experts > 0 and num_experts % num_ranks == 0);
    DG_HOST_ASSERT(num_max_tokens_per_rank > 0 and num_topk > 0 and num_topk <= 32);
    DG_HOST_ASSERT(hidden > 0 and intermediate_hidden > 0);
    DG_HOST_ASSERT(activation == "swiglu");
    DG_HOST_ASSERT(num_shared_experts >= 0);

    const auto num_sms = runtime->get_num_sms();
    const auto num_experts_per_rank = num_experts / num_ranks;
    const auto num_active_topk = std::min(num_topk, num_experts_per_rank);
    const auto num_max_routed_tokens =
        static_cast<int64_t>(num_max_tokens_per_rank) * num_ranks * num_active_topk;
    DG_HOST_ASSERT(num_max_routed_tokens <= std::numeric_limits<int>::max());

    int num_ring_tokens = 0;
    for (const auto& block_m : layout::inference::kCandidateBlockM) {
        const auto num_pool_blocks =
            ceil_div(num_max_routed_tokens, static_cast<int64_t>(block_m)) + num_experts_per_rank;
        DG_HOST_ASSERT(num_pool_blocks <= std::numeric_limits<int>::max());
        const auto num_live_pool_blocks = mega_moe::inference::get_num_max_live_pool_blocks(
            static_cast<int>(num_pool_blocks), num_sms, hidden, intermediate_hidden);
        num_ring_tokens = std::max(num_ring_tokens, num_live_pool_blocks * block_m);
    }
    num_ring_tokens = align(num_ring_tokens, layout::inference::kLCMCandidateBlockM);

    const auto mma_kind = parse_mma_kind_v2(mma_type);
    const auto with_sf = is_mma_with_sf_v2(mma_kind);
    int num_sf_ring_tokens = 0;
    if (with_sf) {
        for (const auto& block_m : layout::inference::kCandidateBlockM) {
            num_sf_ring_tokens = std::max(
                num_sf_ring_tokens,
                layout::inference::get_num_sf_ring_tokens(num_ring_tokens, block_m));
        }
    }

    return build_buffer_and_slicer(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden, mma_type, activation, num_shared_experts,
        num_ring_tokens, num_sf_ring_tokens);
}

void fp8_fp4_mega_moe(
    const torch::Tensor& y,
    const torch::Tensor& l1_weights, const torch::Tensor& l1_weights_sf,
    const torch::Tensor& l2_weights, const torch::Tensor& l2_weights_sf,
    const torch::Tensor& shared_l1_weights, const torch::Tensor& shared_l1_weights_sf,
    const torch::Tensor& shared_l2_weights, const torch::Tensor& shared_l2_weights_sf,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const torch::Tensor& sm_locality_domains,
    int rank_idx, int num_max_tokens_per_rank,
    int num_experts, int num_experts_per_rank,
    int num_shared_experts,
    int num_tokens, int num_topk,
    int hidden, int intermediate_hidden,
    float activation_clamp, bool fast_math,
    const std::optional<int>& num_ring_tokens_opt,
    const std::optional<int>& num_sf_ring_tokens_opt,
    const WeaveLaunchConfig& cfg) {
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    DG_HOST_ASSERT(num_experts == num_experts_per_rank * num_ranks);
    const std::string mma_type = l1_weights.scalar_type() == torch::kFloat8_e4m3fn ? "fp8xfp8" : "fp8xfp4";

    const auto [num_required_bytes, slice] = num_ring_tokens_opt.has_value()
        ? build_buffer_and_slicer(
              num_ranks, num_experts,
              num_max_tokens_per_rank, num_topk,
              hidden, intermediate_hidden,
              mma_type, "swiglu", num_shared_experts,
              num_ring_tokens_opt.value(),
              num_sf_ring_tokens_opt.value_or(0))
        : get_symm_buffer_size(
              num_ranks, num_experts,
              num_max_tokens_per_rank, num_topk,
              hidden, intermediate_hidden,
              mma_type, "swiglu", num_shared_experts, cfg);
    DG_HOST_ASSERT(sym_buffer.nbytes() >= static_cast<size_t>(num_required_bytes));

    const auto [x, x_sf, topk_idx, topk_weights,
                shared_l1_acts, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                l1_acts, l1_acts_sf, l2_acts, l2_acts_sf] = slice(sym_buffer);
    (void) x; (void) x_sf; (void) topk_idx; (void) topk_weights;

    const auto num_ring_tokens = static_cast<int>(l1_acts.size(0));
    const auto num_sf_ring_tokens = static_cast<int>(l1_acts_sf.size(0));
    const auto shared_intermediate_hidden = intermediate_hidden * num_shared_experts;

    const auto num_sms = runtime->get_num_sms();

    const auto config = get_config_v2(
        num_ranks, num_experts, num_experts_per_rank,
        num_max_tokens_per_rank, num_tokens, num_topk,
        hidden, intermediate_hidden,
        num_ring_tokens, num_sf_ring_tokens,
        MmaKind::MXFP8FP4,
        num_sms,
        cfg);

    constexpr int kGranK = 32;
    const int sf_smem_outer_dim = config.block_k / (kGranK * 4);
    const auto tensor_map_l1_acts = make_tma_2d_desc_v2(
        l1_acts,
        hidden, config.num_ring_tokens,
        config.block_k, config.load_block_m,
        static_cast<int>(l1_acts.stride(-2)),
        config.swizzle_acts_mode);
    const auto tensor_map_l1_acts_sf = make_tma_sf_desc_v2(
        l1_acts_sf,
        config.num_sf_ring_tokens, hidden,
        config.sf_block_m, kGranK,
        1, sf_smem_outer_dim, static_cast<int>(l1_acts_sf.stride(-1)));
    const auto tensor_map_l1_weights = make_tma_weights_3d_desc_v2(
        l1_weights, config.block_k, config.load_block_n, config.swizzle_weights_mode);
    const auto tensor_map_l1_weights_sf = make_tma_sf_desc_v2(
        l1_weights_sf,
        intermediate_hidden * 2, hidden,
        config.block_n, kGranK,
        num_experts_per_rank, sf_smem_outer_dim, static_cast<int>(l1_weights_sf.stride(-1)));
    const auto tensor_map_l1_output = make_tma_2d_desc_v2(
        l2_acts,
        intermediate_hidden, config.num_ring_tokens,
        config.block_n / 2, config.store_block_m,
        static_cast<int>(l2_acts.stride(-2)),
        config.swizzle_acts_mode / 2);
    const auto tensor_map_l2_acts = make_tma_2d_desc_v2(
        l2_acts,
        intermediate_hidden, config.num_ring_tokens,
        config.block_k, config.load_block_m,
        static_cast<int>(l2_acts.stride(-2)),
        config.swizzle_acts_mode);
    const auto tensor_map_l2_acts_sf = make_tma_sf_desc_v2(
        l2_acts_sf,
        config.num_sf_ring_tokens, intermediate_hidden,
        config.sf_block_m, kGranK,
        1, sf_smem_outer_dim, static_cast<int>(l2_acts_sf.stride(-1)));
    const auto tensor_map_l2_weights = make_tma_weights_3d_desc_v2(
        l2_weights, config.block_k, config.load_block_n, config.swizzle_weights_mode);
    const auto tensor_map_l2_weights_sf = make_tma_sf_desc_v2(
        l2_weights_sf,
        hidden, intermediate_hidden,
        config.block_n, kGranK,
        num_experts_per_rank, sf_smem_outer_dim, static_cast<int>(l2_weights_sf.stride(-1)));

    const auto tensor_map_shared_l1_acts = num_shared_experts > 0 ? make_tma_2d_desc_v2(
        shared_l1_acts,
        hidden, num_max_tokens_per_rank,
        config.block_k, config.load_block_m,
        static_cast<int>(shared_l1_acts.stride(-2)),
        config.swizzle_acts_mode) : tensor_map_l1_acts;
    const auto tensor_map_shared_l1_acts_sf = num_shared_experts > 0 ? make_tma_sf_desc_v2(
        shared_l1_acts_sf,
        static_cast<int>(shared_l1_acts_sf.size(0)), hidden,
        config.sf_block_m, kGranK,
        1, sf_smem_outer_dim, static_cast<int>(shared_l1_acts_sf.stride(-1))) : tensor_map_l1_acts_sf;
    const auto tensor_map_shared_l1_weights = num_shared_experts > 0 ?
        make_tma_weights_2d_desc_v2(shared_l1_weights, config.block_k, config.load_block_n, config.swizzle_weights_mode)
        : tensor_map_l1_weights;
    const auto tensor_map_shared_l1_weights_sf = num_shared_experts > 0 ? make_tma_sf_desc_v2(
        shared_l1_weights_sf,
        shared_intermediate_hidden * 2, hidden,
        config.block_n, kGranK,
        1, sf_smem_outer_dim, static_cast<int>(shared_l1_weights_sf.stride(-1))) : tensor_map_l1_weights_sf;
    const auto tensor_map_shared_l1_output = num_shared_experts > 0 ? make_tma_2d_desc_v2(
        shared_l2_acts,
        shared_intermediate_hidden, num_max_tokens_per_rank,
        config.block_n / 2, config.store_block_m,
        static_cast<int>(shared_l2_acts.stride(-2)),
        config.swizzle_acts_mode / 2) : tensor_map_l1_output;
    const auto tensor_map_shared_l2_acts = num_shared_experts > 0 ? make_tma_2d_desc_v2(
        shared_l2_acts,
        shared_intermediate_hidden, num_max_tokens_per_rank,
        config.block_k, config.load_block_m,
        static_cast<int>(shared_l2_acts.stride(-2)),
        config.swizzle_acts_mode) : tensor_map_l2_acts;
    const auto tensor_map_shared_l2_acts_sf = num_shared_experts > 0 ? make_tma_sf_desc_v2(
        shared_l2_acts_sf,
        static_cast<int>(shared_l2_acts_sf.size(0)), shared_intermediate_hidden,
        config.sf_block_m, kGranK,
        1, sf_smem_outer_dim, static_cast<int>(shared_l2_acts_sf.stride(-1))) : tensor_map_l2_acts_sf;
    const auto tensor_map_shared_l2_weights = num_shared_experts > 0 ?
        make_tma_weights_2d_desc_v2(shared_l2_weights, config.block_k, config.load_block_n, config.swizzle_weights_mode)
        : tensor_map_l2_weights;
    const auto tensor_map_shared_l2_weights_sf = num_shared_experts > 0 ? make_tma_sf_desc_v2(
        shared_l2_weights_sf,
        hidden, shared_intermediate_hidden,
        config.block_n, kGranK,
        1, sf_smem_outer_dim, static_cast<int>(shared_l2_weights_sf.stride(-1))) : tensor_map_l2_weights_sf;

    const torch::Tensor* act_tensors[] = {&l1_acts, &l2_acts, &shared_l1_acts, &shared_l2_acts};
    auto partial_act_maps = layout::inference::MegaMoEPartialActMaps();
    constexpr auto kRowStep = layout::inference::MegaMoEPartialActMaps::kRowStep;
    for (int phase_idx = 0; phase_idx < (num_shared_experts > 0 ? 4 : 2); ++ phase_idx) {
        const auto& tensor = *act_tensors[phase_idx];
        for (int row_idx = 1; row_idx * static_cast<int>(kRowStep) < config.load_block_m; ++ row_idx) {
            partial_act_maps.maps[phase_idx][row_idx - 1] = make_tma_2d_desc_v2(
                tensor, static_cast<int>(tensor.size(1)), static_cast<int>(tensor.size(0)),
                config.block_k, row_idx * kRowStep,
                static_cast<int>(tensor.stride(0)), config.swizzle_acts_mode);
        }
    }

    int* cumulative_local_expert_recv_stats_ptr = nullptr;
    if (cumulative_local_expert_recv_stats.has_value())
        cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->data_ptr<int>();

    const auto kernel_source = std::format(R"(
#include <deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_mega_moe_inference_impl<
        {},
        {}, {},
        {}, {},
        {},
        {}, {}, {},
        {},
        {}, {},
        {},
        {},
        {},
        {}, {},
        {}, {}, {},
        {}, {},
        {},
        {}, {},
        {}, {},
        {}, {}, {}
    >);
}};
)",
        num_max_tokens_per_rank,
        hidden, intermediate_hidden,
        num_experts, num_shared_experts,
        num_topk,
        config.block_m, config.block_n, config.block_k,
        config.store_block_m,
        config.sf_block_m, config.sf_block_n,
        config.num_ring_tokens,
        config.num_sf_ring_tokens,
        config.num_stages,
        config.num_bytes_per_pull, config.num_pull_tokens,
        config.num_dispatch_threads, config.num_non_epilogue_threads, config.num_epilogue_threads,
        num_sms, num_ranks,
        to_string_float_v2(activation_clamp),
        fast_math ? "true" : "false",
        "false",
        to_string_dtype_v2(l1_weights.scalar_type()),
        y.scalar_type() == torch::kFloat ? "float" : "nv_bfloat16",
        config.reg_pull_bytes,
        config.dispatch_active_sms,
        config.store_block_m_l2);

    if (compile_only_enabled()) {
        jit->compile_without_load("sm100_fp8_fp4_mega_moe_v2", kernel_source);
        return;
    }

    const auto kernel = jit->compile("sm100_fp8_fp4_mega_moe_v2", kernel_source);
    jit->launch(
        kernel, {
            .num_smem_bytes = config.smem_size,
            .grid_dim = dim3(num_sms, 1, 1),
            .block_dim = dim3(config.num_dispatch_threads + config.num_non_epilogue_threads + config.num_epilogue_threads, 1, 1),
            .cluster_dim = dim3(2, 1, 1),
        },
        y.data_ptr(),
        cumulative_local_expert_recv_stats_ptr,
        static_cast<uint32_t>(num_tokens),
        layout::SymBuffer<>(sym_buffer_ptrs, rank_idx),
        tensor_map_l1_acts,
        tensor_map_l1_acts_sf,
        tensor_map_l1_weights,
        tensor_map_l1_weights_sf,
        tensor_map_l1_output,
        tensor_map_l2_acts,
        tensor_map_l2_acts_sf,
        tensor_map_l2_weights,
        tensor_map_l2_weights_sf,
        tensor_map_shared_l1_acts,
        tensor_map_shared_l1_acts_sf,
        tensor_map_shared_l1_weights,
        tensor_map_shared_l1_weights_sf,
        tensor_map_shared_l1_output,
        tensor_map_shared_l2_acts,
        tensor_map_shared_l2_acts_sf,
        tensor_map_shared_l2_weights,
        tensor_map_shared_l2_weights_sf,
        partial_act_maps,
        sm_locality_domains.data_ptr<uint8_t>(),
        static_cast<void*>(nullptr),
        0.0f);
}

} // namespace deep_gemm::mega_v2
