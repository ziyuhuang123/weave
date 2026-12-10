// ---------------------------------------------------------------------------
// Adapted from deepseek-ai/DeepGEMM commit 09e7d8e (Public release 26/11/26, #525),
// deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh, MIT License,
// with Weave v2 extensions and optimizations absorbed from sgl-project/DeepGEMM (MIT License):
//   - commit 5121415 (#163) + a96d065 (#160): dispatch SF loads before __stcg stores
//   - commit a96d065 (#160) + 75cfbcd (#147): combine ready-rank caching, per-slot wait, skip unused UTCCP SFA
//   - commit 6697ec1 (#179) + 11f9132 (#178): dispatch SMEM union (expert_token_count /
//     dispatch_send_buffer share storage).  The centralized single-arrival-counter publish
//     was measured to regress decode and is NOT used: dispatch keeps the 09e7d8e per-expert
//     distributed publish, so MegaMoESignals::dispatch_arrival_count is retained but unused.
//   - commit 81651f7 (#174) + 5a5cbd9 (#135): SM103 register-direct pull async-proxy fences & 512B-aligned widths
//   - commit ca17027 (#162): unconditional TMA A EVICT_LAST cache hint
//   - commit ca17027 (#162) + bb94f52 (#170): N-outer L2 weight reuse & EVICT_LAST, BM240 24/8
//     stores.  Bucketed LPT ordering is compiled out (kEnableLPT = false) after a measured
//     decode regression; see the scheduler header.
// Copied by tools/import_upstream_v2.py --profile fp8; include root rewritten to
// <weave/sm103/ported/...> so this kernel compiles in isolation from v1/v2.
// ---------------------------------------------------------------------------
#pragma once

#include <cstdint>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <weave/sm103/ported/common/math.cuh>
#include <weave/sm103/ported/common/tma_copy.cuh>
#include <weave/sm103/ported/common/utils.cuh>
#include <weave/sm103/ported/comm/barrier.cuh>
#include <weave/sm103/ported/layout/sym_buffer.cuh>
#include <weave/sm103/ported/layout/mega_moe_inference.cuh>
#include <weave/sm103/ported/mma/sm100.cuh>
#include <weave/sm103/ported/scheduler/mega_moe.cuh>
#include <weave/sm103/ported/ptx/tcgen05.cuh>
#include <weave/sm103/ported/ptx/tma.cuh>
#include <weave/sm103/ported/ptx/math.cuh>
#include <weave/sm103/ported/ptx/utils.cuh>
#include <weave/sm103/ported/impls/kernel_config.cuh>
#include <weave/sm103/ported/phases/dispatch.cuh>
#include <weave/sm103/ported/phases/tma_acts.cuh>
#include <weave/sm103/ported/phases/tma_weights.cuh>
#include <weave/sm103/ported/phases/mma_issue.cuh>
#include <weave/sm103/ported/phases/gemm_epilogue.cuh>
#include <weave/sm103/ported/phases/combine.cuh>

namespace deep_gemm {

namespace detail {
// `expert_token_count` and `dispatch_send_buffer` have strictly disjoint lifetimes
// (separated by the dispatch/epilogue sync before pulling), so they share a union
// (sgl-project/DeepGEMM #178 11f9132 / #179 6697ec1).
template <uint32_t kNumExperts_, uint32_t kSendBytes_, uint32_t kAlign_>
union DispatchSmemStorage {
    alignas(kAlign_) uint32_t expert_token_count[kNumExperts_];
    alignas(kAlign_) uint8_t dispatch_send_buffer[kSendBytes_];
    CUTLASS_DEVICE void* send_ptr() { return static_cast<void*>(dispatch_send_buffer); }
};

template <uint32_t kNumExperts_, uint32_t kAlign_>
union DispatchSmemStorage<kNumExperts_, 0u, kAlign_> {
    alignas(kAlign_) uint32_t expert_token_count[kNumExperts_];
    CUTLASS_DEVICE void* send_ptr() { return nullptr; }
};
} // namespace detail

template <
    uint32_t kNumMaxTokensPerRank,
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumExperts, uint32_t kNumSharedExperts,
    uint32_t kNumTopk,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t STORE_BLOCK_M,
    uint32_t SF_BLOCK_M, uint32_t SF_BLOCK_N,
    uint32_t kNumRingTokens,
    uint32_t kNumSFRingTokens,
    uint32_t kNumStages,
    uint32_t kNumBytesPerPull, uint32_t kNumPullTokens,
    uint32_t kNumDispatchThreads, uint32_t kNumNonEpilogueThreads,
    uint32_t kNumEpilogueThreads,
    uint32_t kNumSMs, uint32_t kNumRanks,
    float kActivationClamp,
    bool kFastMath, bool kWithRMSNorm,
    typename weight_dtype_t, typename output_dtype_t,
    uint32_t kRegPullBytes = 0,
    uint32_t kDispatchActiveSMs = 0,
    uint32_t STORE_BLOCK_M_L2 = STORE_BLOCK_M,
    bool kHasShared = (kNumSharedExperts > 0),
    uint32_t L1_SHAPE_N = kIntermediateHidden * 2,
    uint32_t L1_SHAPE_K = kHidden,
    uint32_t L2_SHAPE_N = kHidden,
    uint32_t L2_SHAPE_K = kIntermediateHidden,
    uint32_t SHARED_L2_SHAPE_K = L2_SHAPE_K * kNumSharedExperts,
    uint32_t kNumDispatchWarps = kNumDispatchThreads / 32,
    uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32,
    uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32,
    uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4,
    uint32_t kNumThreads = kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads,
    uint32_t kNumPullTokensPerWarp = 32 / kNumTopk,
    uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks,
    uint32_t kNumRingBlocks = kNumRingTokens / BLOCK_M,
    uint32_t kNumSharedSFTokens = layout::inference::get_num_max_shared_sf_tokens(kNumMaxTokensPerRank),
    typename task_info_t = mega_moe::inference::TaskInfo<kHasShared>
>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void
sm100_fp8_fp4_mega_moe_inference_impl(
    void* y,
    int* cumulative_local_expert_recv_stats,
    const uint32_t num_tokens,
    const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_output,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_weights_sf,
    const __grid_constant__ layout::inference::MegaMoEPartialActMaps partial_act_maps,
    const uint8_t* sm_locality_domains,
    const output_dtype_t* rms_weights,
    const float rms_eps
) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using Allocator = cute::TMEM::Allocator2Sm;
    constexpr bool kIsOutputFP32 = cute::is_same_v<output_dtype_t, float>;
    DG_STATIC_ASSERT(kIsOutputFP32 or cute::is_same_v<output_dtype_t, nv_bfloat16>, "Invalid output dtype");

    // Use one domain when clusters cannot split evenly across device locality domains
    constexpr uint32_t kNumLocalityDomains =
        L1_SHAPE_N % (BLOCK_N * 2 * kNumDeviceLocalityDomains) == 0 and
        L2_SHAPE_N % (BLOCK_N * 2 * kNumDeviceLocalityDomains) == 0 ? kNumDeviceLocalityDomains : 1;

    // Template checks
    DG_STATIC_ASSERT(kNumDispatchThreads % 128 == 0, "Invalid number of dispatch threads");
    DG_STATIC_ASSERT(kNumNonEpilogueThreads == 128, "Invalid number of MMA non-epilogue threads");
    DG_STATIC_ASSERT(kNumEpilogueThreads % 128 == 0, "Invalid number of MMA epilogue and combine threads");
    DG_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");

    // Thread indices
    const bool is_leader_cta = cute::block_rank_in_cluster() == 0;
    const uint32_t sm_idx = blockIdx.x;
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx = ptx::get_lane_idx();

    // Prefetch TMA descriptors at the very beginning
    if (warp_idx == 0) {
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_output);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_weights);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_output);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_weights);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_weights_sf);
    }

    // Workspaces and Buffer
    const auto buffer = layout::inference::MegaMoEBuffer(
        sym_buffer.get_base_ptr(),
        kHidden, kIntermediateHidden,
        kNumRanks, kNumExperts,
        kNumMaxTokensPerRank, kNumTopk,
        kNumRingTokens, kNumSFRingTokens,
        /*with_sf=*/ true,
        kNumSharedExperts
    );
    const auto workspace = buffer.workspace;

    using L2KBlockDependency = mega_moe::inference::L2KBlockDependency<L1_SHAPE_N, BLOCK_N, BLOCK_K>;

    // SF and its buffer configs
    constexpr uint32_t kGranK = 32;
    constexpr uint32_t kNumUTCCPAlignedElems = 128;
    DG_STATIC_ASSERT(SF_BLOCK_M == math::constexpr_align(BLOCK_M, kNumUTCCPAlignedElems), "Invalid SF_BLOCK_M");
    DG_STATIC_ASSERT(SF_BLOCK_N == BLOCK_N, "No padding is needed for SFB");

    // Map a token index within a block to the UTCCP 4x32 SF layout
    const auto transform_sf_token_idx_in_block = [](const uint32_t& token_idx_in_block) {
        return (token_idx_in_block & ~127u) + (token_idx_in_block & 31u) * 4 + ((token_idx_in_block >> 5) & 3u);
    };

    // Data types
    // NOTES: activations and shared weights are FP8 (e4m3); routed weights may be FP8 or FP4 (e2m1)
    using a_dtype_t = cutlass::float_e4m3_t;
    using shared_b_dtype_t = cutlass::float_e4m3_t;
    constexpr bool kIsWeightFP8 = cute::is_same_v<weight_dtype_t, cutlass::float_e4m3_t>;
    DG_STATIC_ASSERT(kIsWeightFP8 or cute::is_same_v<weight_dtype_t, cutlass::detail::float_e2m1_unpacksmem_t>, "Invalid routed weight type");

    // MMA configs
    // NOTES: always swap A/B, 2-CTA MMA, and matrices are K-major
    constexpr uint32_t LAYOUT_AD_M = 128;
    constexpr uint32_t UMMA_M = LAYOUT_AD_M * 2;
    constexpr uint32_t UMMA_N = BLOCK_M;  // Swap AB
    constexpr uint32_t UMMA_BLOCK_K = 128;
    constexpr uint32_t UMMA_K = 32;
    constexpr uint32_t LOAD_BLOCK_M = BLOCK_M / 2;  // Multicast on A
    constexpr uint32_t LOAD_BLOCK_N = BLOCK_N;
    DG_STATIC_ASSERT(BLOCK_M % 16 == 0, "Invalid block M");
    DG_STATIC_ASSERT(BLOCK_N == LAYOUT_AD_M, "Invalid block N");

    // Swizzle configs
    constexpr uint32_t kSwizzleAMode = 128;
    constexpr uint32_t kSwizzleBMode = 128;
    constexpr uint32_t kSwizzleCDMode = 128;
    DG_STATIC_ASSERT(BLOCK_N % kSwizzleCDMode == 0, "Invalid block N");

    // Epilogue configs
    constexpr uint32_t kNumEpilogueStages = 2;
    constexpr uint32_t kNumTMAStoreStages = 2;
    // Prefetch so the TMEM stage is released earlier, keeping the epilogue off the critical path
    constexpr uint32_t ATOM_M = 8;

    // Shared memory
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

    // Scheduler configs
    constexpr uint32_t kNumScheduleStages = 2;
    constexpr uint32_t kNumScheduleConsumerThreads = 2 * kNumEpilogueThreads;

    // Shared memory sizes
    // NOTES: FP8 CD output for L1 (2 TMA stages, BLOCK_N/2 post-SwiGLU), BF16 output for L2 (no TMA, a single stage)
    constexpr uint32_t L1_OUT_BLOCK_N = BLOCK_N / 2;
    constexpr uint32_t AMAX_REDUCTION_WARP_BUFFER_SIZE = STORE_BLOCK_M / 2; // float2

    constexpr uint32_t kDispatchSendSmemBytes =
        kRegPullBytes > 0u ? 0u : (kNumDispatchWarps * kNumPullTokens * kNumBytesPerPull);
    struct SharedStorage {
        detail::DispatchSmemStorage<kNumExperts, kDispatchSendSmemBytes, kSharedMemoryAlignment> dispatch;
        union {
            struct {
                alignas(kSharedMemoryAlignment) cutlass::float_e4m3_t data[kNumEpilogueWarpgroups][kNumTMAStoreStages][STORE_BLOCK_M * L1_OUT_BLOCK_N];
                uint16_t packed_sf[kNumEpilogueWarpgroups][STORE_BLOCK_M];
            } l1;
            alignas(kSharedMemoryAlignment) nv_bfloat16 l2[kNumEpilogueWarpgroups][STORE_BLOCK_M_L2 * BLOCK_N];
        } smem_d;
        alignas(kSharedMemoryAlignment) a_dtype_t smem_a[kNumStages][LOAD_BLOCK_M * BLOCK_K];
        alignas(kSharedMemoryAlignment) weight_dtype_t smem_b[kNumStages][LOAD_BLOCK_N * BLOCK_K];
        uint32_t smem_sfa[kNumStages][SF_BLOCK_M * (BLOCK_K / 128)];
        uint32_t smem_sfb[kNumStages][SF_BLOCK_N * (BLOCK_K / 128)];
        union {
            float2 amax[kNumEpilogueWarps][AMAX_REDUCTION_WARP_BUFFER_SIZE];
            float sum_sq[2][kNumEpilogueWarps];
        } reduction;
        task_info_t task_infos[kNumScheduleStages];
        Barrier dispatch_barriers[kNumDispatchWarps];
        Barrier full_barriers[kNumStages];
        Barrier empty_barriers[kNumStages];
        Barrier tmem_full_barriers[kNumEpilogueStages];
        Barrier tmem_empty_barriers[kNumEpilogueStages];
        Barrier combine_barriers[kNumEpilogueWarps * 2];
        Barrier task_info_full_barriers[kNumScheduleStages];
        Barrier task_info_empty_barriers[kNumScheduleStages];
        uint32_t tmem_ptr_in_smem;
    };
    constexpr uint32_t kNumReusableSmemBytes = offsetof(SharedStorage, reduction);
    SharedStorage &shared_storage = *reinterpret_cast<SharedStorage*>(smem_buffer);

    // Send buffers (unused when kRegPullBytes > 0)
    constexpr auto pull_layout = layout::inference::Data(kNumBytesPerPull);
    const auto smem_send_buffers = layout::inference::Buffer(
        pull_layout, kNumDispatchWarps, kNumPullTokens,
        shared_storage.dispatch.send_ptr());

    // Tensor memory size
    constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumEpilogueStages;
    constexpr uint32_t kNumSFATmemCols = SF_BLOCK_M / 32;
    constexpr uint32_t kNumSFBTmemCols = SF_BLOCK_N / 32;
    constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols + kNumSFATmemCols + kNumSFBTmemCols>();
    constexpr uint32_t kTmemStartColOfSFA = kNumAccumTmemCols;
    constexpr uint32_t kTmemStartColOfSFB = kNumAccumTmemCols + kNumSFATmemCols;
    DG_STATIC_ASSERT(32 <= kNumTmemCols and kNumTmemCols <= 512, "Invalid tensor memory columns");

    // A cluster sync is essential for 2CTA tensor memory allocation
    comm::cluster_sync_with_relaxed_arrive();

    // Initialization
    if (warp_idx == 0) {
        // Clean shared memory
        if (cute::elect_one_sync()) {
            // The bytes must be 8 bytes aligned
            ptx::st_shared_bulk(
                shared_storage.dispatch.expert_token_count,
                math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment)
            );
        }
    } else if (warp_idx == 1) {
        // Init m-barriers for dispatch
        #pragma unroll
        for (uint32_t i = lane_idx; i < kNumDispatchWarps; i += 32)
            shared_storage.dispatch_barriers[i].init(1);
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 2) {
        // Init GEMM barriers
        if (cute::elect_one_sync()) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumStages; ++ i) {
                // Arrive at 2 CTAs, A + B
                shared_storage.full_barriers[i].init(2 * 2);
                shared_storage.empty_barriers[i].init(1);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueStages; ++ i) {
                // Arrive at all CTAs
                shared_storage.tmem_full_barriers[i].init(1);
                // Arrive only at the leader CTA
                shared_storage.tmem_empty_barriers[i].init(2 * kNumEpilogueThreads);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueWarps * 2; ++ i)
                shared_storage.combine_barriers[i].init(1);
            #pragma unroll
            for (uint32_t i = 0; i < kNumScheduleStages; ++ i) {
                shared_storage.task_info_full_barriers[i].init(1);
                shared_storage.task_info_empty_barriers[i].init(kNumScheduleConsumerThreads);
            }
        }
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 3) {
        // Allocate tensor memory
        Allocator().allocate(kNumTmemCols, &shared_storage.tmem_ptr_in_smem);
    }
    cute::cluster_sync();

    // Wait for primary kernel completion
    cudaGridDependencySynchronize();

    // Task scheduler
    auto scheduler = mega_moe::inference::MegaMoEScheduler<
        BLOCK_M, BLOCK_N, BLOCK_K,
        L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K,
        kNumExpertsPerRank,
        kNumSMs, kNumRanks,
        kNumRingBlocks, kNumLocalityDomains,
        kNumSharedExperts,
        /*kEnableLPTSwizzle=*/not kHasShared>(
            workspace,
            shared_storage.task_info_full_barriers,
            shared_storage.task_info_empty_barriers,
            shared_storage.task_infos
    );

    // MMA pipeline and TMA phases
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;

        // Flip phases only if reach the next first stage
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    // Intra-SM Barrier indices
    constexpr uint32_t kDispatchBarrierIdx = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx = 1;
    constexpr uint32_t kEpilogueFullBarrierIdx = 2;
    constexpr uint32_t kEpilogueWGBarrierStartIdx = 3;
    constexpr uint32_t kRMSNormBarrierStartIdx = kEpilogueWGBarrierStartIdx + kNumEpilogueWarpgroups;
    DG_STATIC_ASSERT(kRMSNormBarrierStartIdx + kNumEpilogueWarps / 2 <= 16, "Too many RMSNorm barriers");

    // NVLink barrier tags
    constexpr uint32_t kAfterWorkspaceCleanBarrierTag = 1;

    // Adjust registers
    // SM100 CTA register pool: floor(65536 / kNumThreads / 8) * 8 * kNumThreads - 1024.
    // 16 warps (512t) -> 64512; 20 warps (640t) -> 60416 (exceeding this deadlocks setmaxnreg.inc).
    constexpr uint32_t kLaunchMaxRegsPerThread = ((65536u / kNumThreads) / 8u) * 8u;
    constexpr uint32_t kMaxCtaRegisters = kNumThreads * kLaunchMaxRegsPerThread - 1024u;
    constexpr bool kIs20Warp = (kNumDispatchWarps == 8u and kNumEpilogueWarps == 8u);
    constexpr bool kUseMoreEpilogueRegisters = kNumExpertsPerRank <= 64u;
    // Above 256 experts per rank a scheduler lane holds more than 8 experts, and its create_task
    // scan no longer fits the narrow-table budget (Kimi-K3 E=896 at EP1/EP2 spilled 132/140 B).
    // Fund the scheduler warp from the epilogue share; the CTA pool total is unchanged.
    constexpr bool kWideExpertTable = kNumExpertsPerRank > 256u;
    constexpr uint32_t kWideNonEpilogueRegisters = 104u;
    constexpr uint32_t kNumNonEpilogueRegisters =
        kUseMoreEpilogueRegisters ? 40u
            : (kIs20Warp ? (kWideExpertTable ? kWideNonEpilogueRegisters : 72u)
                         : (kWideExpertTable ? kWideNonEpilogueRegisters : 88u));
    constexpr uint32_t kNumDispatchRegisters =
        kIs20Warp
            ? (kRegPullBytes >= 1536u ? 72u : (kUseMoreEpilogueRegisters ? 56u : 64u))
            : (kUseMoreEpilogueRegisters
                ? (kRegPullBytes >= 3072u ? 96u : (kRegPullBytes >= 1536u ? 72u : (kRegPullBytes > 0u ? 56u : 48u)))
                : 96u);
    constexpr uint32_t kNumEpilogueRegisters =
        (((kMaxCtaRegisters - kNumDispatchRegisters * kNumDispatchThreads - kNumNonEpilogueRegisters * kNumNonEpilogueThreads) / kNumEpilogueThreads) & ~7u);
    DG_STATIC_ASSERT(kNumDispatchRegisters * kNumDispatchThreads +
                     kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
                     kNumEpilogueRegisters * kNumEpilogueThreads <= kMaxCtaRegisters,
                     "Too many registers");

    // Grid sync index assignments (dispatch and epilogue use separate counters to avoid conflicts)
    constexpr uint32_t kDispatchGridSyncIndex = 0;
    constexpr uint32_t kEpilogueGridSyncIndex = 1;

    using PortedConfig = detail::MegaMoEConfig<
        kNumMaxTokensPerRank, kHidden, kIntermediateHidden,
        kNumExperts, kNumSharedExperts, kNumTopk,
        BLOCK_M, BLOCK_N, BLOCK_K, STORE_BLOCK_M,
        SF_BLOCK_M, SF_BLOCK_N, kNumRingTokens, kNumSFRingTokens, kNumStages,
        kNumBytesPerPull, kNumPullTokens,
        kNumDispatchThreads, kNumNonEpilogueThreads, kNumEpilogueThreads,
        kNumSMs, kNumRanks, kActivationClamp, kFastMath, kWithRMSNorm,
        weight_dtype_t, output_dtype_t, kRegPullBytes, kDispatchActiveSMs, STORE_BLOCK_M_L2>;

    // Different warp roles
    if (warp_idx < kNumDispatchWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();

        detail::dispatch<PortedConfig>(
            sm_idx, warp_idx, thread_idx, lane_idx, num_tokens,
            cumulative_local_expert_recv_stats, sym_buffer, buffer, workspace,
            scheduler, shared_storage, smem_send_buffers, transform_sf_token_idx_in_block);
    } else if (warp_idx == kNumDispatchWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        detail::tma_load_acts<PortedConfig>(
            scheduler, workspace, shared_storage, partial_act_maps,
            tensor_map_l1_acts, tensor_map_l2_acts,
            tensor_map_shared_l1_acts, tensor_map_shared_l2_acts,
            tensor_map_l1_acts_sf, tensor_map_l2_acts_sf,
            tensor_map_shared_l1_acts_sf, tensor_map_shared_l2_acts_sf,
            is_leader_cta, stage_idx, phase, advance_pipeline);
    } else if (warp_idx == kNumDispatchWarps + 1) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        detail::tma_load_weights<PortedConfig>(
            scheduler, shared_storage,
            tensor_map_l1_weights, tensor_map_l2_weights,
            tensor_map_shared_l1_weights, tensor_map_shared_l2_weights,
            tensor_map_l1_weights_sf, tensor_map_l2_weights_sf,
            tensor_map_shared_l1_weights_sf, tensor_map_shared_l2_weights_sf,
            is_leader_cta, stage_idx, phase, advance_pipeline);
    } else if (warp_idx == kNumDispatchWarps + 2) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        detail::mma_issue<PortedConfig>(
            scheduler, shared_storage, is_leader_cta, stage_idx, phase, advance_pipeline);
    } else if (warp_idx == kNumDispatchWarps + 3) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // Do mainloop by the leader CTA
        if (is_leader_cta)
            scheduler.mainloop(num_tokens, sm_locality_domains);
    } else if (warp_idx >= kNumDispatchWarps + kNumMMANonEpilogueWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();

        // NOTES: tensor memory addresses are simplified, as the hardware will ignore the warp index bits,
        // i.e., no need for `tmem_ptr |= (epilogue_warp_idx * 32) << 16`.
        // NOTES: we also forbid two CTAs to share the same SM and its tensor memory
        DG_TRAP_ONLY_DEVICE_ASSERT(ptx::ld_shared(&shared_storage.tmem_ptr_in_smem) == 0);

        // GEMM epilogue warps
        const auto epilogue_warp_idx = warp_idx - (kNumDispatchWarps + kNumMMANonEpilogueWarps);
        const auto epilogue_wg_idx = epilogue_warp_idx / 4;
        const auto epilogue_thread_idx = epilogue_warp_idx * 32 + lane_idx;
        const auto warp_idx_in_wg = epilogue_warp_idx % 4;
        DG_STATIC_ASSERT((kNumDispatchWarps + kNumMMANonEpilogueWarps) % 4 == 0 and
                         kNumEpilogueWarps % 4 == 0, "Invalid epilogue warps");

        // TODO: support effective block M
        // NOTES:
        //  - 2 warpgroups divide the whole BM into BM / 2
        //  - 4 warps divide the whole BN into BN / 4
        //  - BM / 2 is further divided into stored blocks, i.e. with `STORE_BLOCK_M` size
        //  - Store blocks are further divided into `ATOM_M`
        constexpr uint32_t WG_BLOCK_M = BLOCK_M / kNumEpilogueWarpgroups;
        constexpr uint32_t kNumBankGroupBytes = 16u;
        constexpr uint32_t kNumAtomsPerStore = STORE_BLOCK_M / ATOM_M;
        constexpr uint32_t kNumAtomsPerStoreL2 = STORE_BLOCK_M_L2 / ATOM_M;
        DG_STATIC_ASSERT(BLOCK_M % kNumEpilogueWarpgroups == 0, "Invalid block M");
        DG_STATIC_ASSERT(WG_BLOCK_M % STORE_BLOCK_M == 0, "Invalid warpgroup block M");
        DG_STATIC_ASSERT(STORE_BLOCK_M % ATOM_M == 0, "Invalid store block M");
        DG_STATIC_ASSERT(WG_BLOCK_M % STORE_BLOCK_M_L2 == 0, "Invalid warpgroup L2 block M");
        DG_STATIC_ASSERT(STORE_BLOCK_M_L2 % ATOM_M == 0, "Invalid L2 store block M");
        DG_STATIC_ASSERT(BLOCK_N == 128, "Invalid block N");

        // Subtract one per peer; its completion notification adds one back
        if (sm_idx == 0 and epilogue_thread_idx < kNumRanks)
            ptx::red_add_rel_sys(workspace.get_combine_ready_count_ptr(epilogue_thread_idx), uint64_t(-1));

        // Wait for dispatch warps to cache expert counts before starting the epilogue
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        detail::gemm_epilogue<PortedConfig>(
            scheduler, shared_storage, buffer, workspace, sym_buffer,
            tensor_map_l1_output, tensor_map_shared_l1_output,
            transform_sf_token_idx_in_block, epilogue_warp_idx, epilogue_wg_idx,
            warp_idx_in_wg, lane_idx, is_leader_cta);
        // Deallocate tensor memory
        // NOTES: must be called by the same logical warp ID on both CTAs
        if (epilogue_warp_idx == 0)
            Allocator().free(0, kNumTmemCols);

        // Combine: reduce top-k results and write back
        // NOTES: reuse shared memory from start up to the reduction storage
        constexpr uint32_t kNumHiddenBytes = kHidden * sizeof(nv_bfloat16);
        constexpr uint32_t kNumElemsPerUint4 = sizeof(uint4) / sizeof(nv_bfloat162);
        constexpr uint32_t kNumMaxRegistersForBuffer = (kIs20Warp or kNumEpilogueRegisters < 160u) ? 64u : 128u;

        // 2 load stages per warp + shared FP32 RMSNorm weights (output written directly via coalesced global stores)
        constexpr uint32_t kNumRMSWeightsSmemBytes = kWithRMSNorm ? kHidden * sizeof(float) : 0;
        constexpr uint32_t kNumChunks =
            (2 * kNumEpilogueWarps * kNumHiddenBytes + kNumRMSWeightsSmemBytes <= kNumReusableSmemBytes and
             kHidden <= 32 * kNumMaxRegistersForBuffer) ? 1u :
            ((not kWithRMSNorm) and kIs20Warp and (kHidden > 64 * kNumMaxRegistersForBuffer) and (kHidden % 1024u == 0u)) ? 4u : 2u;
        constexpr uint32_t kNumChunkBytes = kNumHiddenBytes / kNumChunks;
        constexpr uint32_t kNumChunkUint4 = kNumChunkBytes / sizeof(uint4);
        constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / 32;
        DG_STATIC_ASSERT(kHidden % kNumChunks == 0, "Hidden must be divisible by number of chunks");
        DG_STATIC_ASSERT(kNumChunkBytes % 16 == 0, "Combine chunk must be TMA-aligned (16 bytes)");
        DG_STATIC_ASSERT(kNumChunkUint4 % 32 == 0, "Combine chunk must be a multiple of 32 16-byte elements (one per lane)");
        DG_STATIC_ASSERT(kNumTopk + (kNumSharedExperts > 0 ? 1u : 0u) <= 32u, "Top-k + shared must fit in a single warp");
        DG_STATIC_ASSERT(2 * kNumEpilogueWarps * kNumChunkBytes + kNumRMSWeightsSmemBytes <= kNumReusableSmemBytes,
                         "Combine buffers exceed reusable shared memory");

        // Per-warp 2-stage load buffers, followed by shared FP32 RMSNorm weights
        const auto combine_load_buffer = utils::PatternVisitor([&](const uint32_t& i) {
            return math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + i * kNumEpilogueWarps) * kNumChunkBytes);
        });
        const auto smem_rms_weights = math::advance_ptr<float>(
            smem_buffer, kNumEpilogueWarps * 2 * kNumChunkBytes);
        uint32_t rms_stage_idx = 0;

        // Per-warp barriers
        auto combine_load_barriers = utils::PatternVisitor([&](const uint32_t& i) {
            return &shared_storage.combine_barriers[i + epilogue_warp_idx * 2];
        });

        uint32_t combine_phase = 0;
        uint32_t load_stage_idx = 0;

        DG_STATIC_ASSERT(kNumRanks <= kNumEpilogueThreads, "Insufficient threads for combine readiness");

        // All local L2 writes are done after this grid sync
        comm::grid_sync<kNumSMs, kEpilogueGridSyncIndex>(
            workspace, sm_idx, epilogue_thread_idx,
            [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); }
        );

        // Notify remote ranks; ordered before the cleanup barrier by the dispatch/epilogue sync below
        if (sm_idx == 0 and epilogue_thread_idx < kNumRanks)
            ptx::red_add_rel_sys(sym_buffer.map(workspace.get_combine_ready_count_ptr(sym_buffer.rank_idx), epilogue_thread_idx), uint64_t(1));

        // Barrier with dispatch warps, so that they can do clean workspace
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        detail::combine_reduce<PortedConfig, kNumEpilogueRegisters, kNumChunks>(
            y, num_tokens, rms_weights, rms_eps, sm_idx, lane_idx,
            epilogue_warp_idx, epilogue_thread_idx, sym_buffer, buffer, workspace,
            shared_storage, combine_load_buffer, combine_load_barriers, smem_rms_weights,
            rms_stage_idx, combine_phase, load_stage_idx);
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only support sm_100f");
#endif
}

} // namespace deep_gemm
