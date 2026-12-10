#pragma once

#include <weave/sm103/ported/scheduler/mega_moe.cuh>

namespace deep_gemm::detail {

template <
    uint32_t kNumMaxTokensPerRank_,
    uint32_t kHidden_, uint32_t kIntermediateHidden_,
    uint32_t kNumExperts_, uint32_t kNumSharedExperts_,
    uint32_t kNumTopk_,
    uint32_t BLOCK_M_, uint32_t BLOCK_N_, uint32_t BLOCK_K_,
    uint32_t STORE_BLOCK_M_,
    uint32_t SF_BLOCK_M_, uint32_t SF_BLOCK_N_,
    uint32_t kNumRingTokens_, uint32_t kNumSFRingTokens_, uint32_t kNumStages_,
    uint32_t kNumBytesPerPull_, uint32_t kNumPullTokens_,
    uint32_t kNumDispatchThreads_, uint32_t kNumNonEpilogueThreads_,
    uint32_t kNumEpilogueThreads_, uint32_t kNumSMs_, uint32_t kNumRanks_,
    float kActivationClamp_, bool kFastMath_, bool kWithRMSNorm_,
    typename weight_dtype_t_, typename output_dtype_t_,
    uint32_t kRegPullBytes_, uint32_t kDispatchActiveSMs_, uint32_t STORE_BLOCK_M_L2_
>
struct MegaMoEConfig {
    static constexpr uint32_t kNumMaxTokensPerRank = kNumMaxTokensPerRank_;
    static constexpr uint32_t kHidden = kHidden_;
    static constexpr uint32_t kIntermediateHidden = kIntermediateHidden_;
    static constexpr uint32_t kNumExperts = kNumExperts_;
    static constexpr uint32_t kNumSharedExperts = kNumSharedExperts_;
    static constexpr uint32_t kNumTopk = kNumTopk_;
    static constexpr uint32_t BLOCK_M = BLOCK_M_;
    static constexpr uint32_t BLOCK_N = BLOCK_N_;
    static constexpr uint32_t BLOCK_K = BLOCK_K_;
    static constexpr uint32_t STORE_BLOCK_M = STORE_BLOCK_M_;
    static constexpr uint32_t SF_BLOCK_M = SF_BLOCK_M_;
    static constexpr uint32_t SF_BLOCK_N = SF_BLOCK_N_;
    static constexpr uint32_t kNumRingTokens = kNumRingTokens_;
    static constexpr uint32_t kNumSFRingTokens = kNumSFRingTokens_;
    static constexpr uint32_t kNumStages = kNumStages_;
    static constexpr uint32_t kNumBytesPerPull = kNumBytesPerPull_;
    static constexpr uint32_t kNumPullTokens = kNumPullTokens_;
    static constexpr uint32_t kNumDispatchThreads = kNumDispatchThreads_;
    static constexpr uint32_t kNumNonEpilogueThreads = kNumNonEpilogueThreads_;
    static constexpr uint32_t kNumEpilogueThreads = kNumEpilogueThreads_;
    static constexpr uint32_t kNumSMs = kNumSMs_;
    static constexpr uint32_t kNumRanks = kNumRanks_;
    static constexpr float kActivationClamp = kActivationClamp_;
    static constexpr bool kFastMath = kFastMath_;
    static constexpr bool kWithRMSNorm = kWithRMSNorm_;
    using weight_dtype_t = weight_dtype_t_;
    using output_dtype_t = output_dtype_t_;
    static constexpr uint32_t kRegPullBytes = kRegPullBytes_;
    static constexpr uint32_t kDispatchActiveSMs = kDispatchActiveSMs_;
    static constexpr uint32_t STORE_BLOCK_M_L2 = STORE_BLOCK_M_L2_;
    static constexpr bool kHasShared = kNumSharedExperts > 0;
    static constexpr uint32_t L1_SHAPE_N = kIntermediateHidden * 2;
    static constexpr uint32_t L1_SHAPE_K = kHidden;
    static constexpr uint32_t L2_SHAPE_N = kHidden;
    static constexpr uint32_t L2_SHAPE_K = kIntermediateHidden;
    static constexpr uint32_t SHARED_L2_SHAPE_K = L2_SHAPE_K * kNumSharedExperts;
    static constexpr uint32_t kNumDispatchWarps = kNumDispatchThreads / 32;
    static constexpr uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32;
    static constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    static constexpr uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4;
    static constexpr uint32_t kNumThreads = kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads;
    static constexpr uint32_t kNumPullTokensPerWarp = 32 / kNumTopk;
    static constexpr uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks;
    static constexpr uint32_t kNumRingBlocks = kNumRingTokens / BLOCK_M;
    static constexpr uint32_t kNumSharedSFTokens = layout::inference::get_num_max_shared_sf_tokens(kNumMaxTokensPerRank);
    using task_info_t = mega_moe::inference::TaskInfo<kHasShared>;
    using a_dtype_t = cutlass::float_e4m3_t;
    using shared_b_dtype_t = cutlass::float_e4m3_t;
    static constexpr bool kIsWeightFP8 = cute::is_same_v<weight_dtype_t, cutlass::float_e4m3_t>;
};

} // namespace deep_gemm::detail
