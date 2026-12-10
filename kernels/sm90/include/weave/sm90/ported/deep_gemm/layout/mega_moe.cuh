#pragma once

#include <cute/numeric/math.hpp>

#include <weave/sm90/ported/deep_gemm/common/math.cuh>
#include <weave/sm90/ported/deep_gemm/common/exception.cuh>
#include <weave/sm90/ported/deep_gemm/scheduler/weave_policy_runtime.cuh>

namespace deep_gemm::layout {

static constexpr int kNumCandidateBlockMs = 10;
// BM=80/96 unlock 8-stage asymmetric SM103 pipelines; BM=240 fits 24/8 @ 6 stages;
// BM=256 is legal with the fractional 1.75-stage or single-stage TMEM pipeline.
static constexpr int kCandidateBlockM[kNumCandidateBlockMs] = {8, 16, 32, 64, 80, 96, 128, 192, 240, 256};
static constexpr int kMaxCandidateBlockM = 256;
static constexpr int kMinCandidateBlockM = 8;
// Upstream ring alignment: lcm(8,16,32,64,80,96,128,192,240) = 1920.  Keeping the
// symmetric ring at the reference size matters: the alignment multiplies into
// kNumMaxTokensPerRank and therefore into the ring (38400 rows at EP4/S=256
// instead of 122880), and a 3.2x larger ring loses the reference producer's L2
// reuse.  BLOCK_M=256 is the only candidate that does not divide 1920, so a
// forced 256 bumps the alignment to lcm(1920, 256) = 3840 at buffer creation.
static constexpr int kLCMCandidateBlockM = 1920;
static constexpr int kWeaveMinCombineSyncChunk = 16;

// Pool capacity for shared expert token pool: worst-case total tokens + per-expert BLOCK_M alignment padding, among all possible BLOCK_M
template <typename T>
CUTLASS_HOST_DEVICE constexpr T get_num_max_pool_tokens(T num_ranks, T num_max_tokens_per_rank, T num_topk,
                                                        T num_experts_per_rank) {
    const auto num_max_recv_tokens = num_ranks * num_max_tokens_per_rank;
    const auto num_max_experts_per_token = math::constexpr_min(num_topk, num_experts_per_rank);
    return math::constexpr_align(
        num_max_recv_tokens * num_max_experts_per_token + num_experts_per_rank * (static_cast<T>(kMaxCandidateBlockM) - 1),
        static_cast<T>(kLCMCandidateBlockM));
}

// SF pool capacity: all experts share a contiguous SF region, sized by pool blocks x SF_BLOCK_M
template <typename T>
CUTLASS_HOST_DEVICE constexpr T get_num_sf_ring_tokens(T num_ring_tokens, T block_m) {
    return (num_ring_tokens / block_m) * math::constexpr_align(block_m, static_cast<T>(128));
}

// Shared L2 input SF capacity: worst-case aligned SF pages over all candidate BLOCK_M.
template <typename T>
CUTLASS_HOST_DEVICE constexpr T get_num_max_shared_sf_tokens(const T& num_max_tokens_per_rank) {
    return math::constexpr_ceil_div<T>(num_max_tokens_per_rank, kMinCandidateBlockM) * 128;
}

// Per-token source metadata for combine write-back
struct TokenSrcMetadata {
    uint32_t rank_idx;
    uint32_t token_idx;
    uint32_t topk_idx;
};

#include <weave/sm90/ported/deep_gemm/layout/mega_moe/buffers.cuh>
#include <weave/sm90/ported/deep_gemm/layout/mega_moe/mega_moe_buffer.cuh>

} // namespace deep_gemm::layout

