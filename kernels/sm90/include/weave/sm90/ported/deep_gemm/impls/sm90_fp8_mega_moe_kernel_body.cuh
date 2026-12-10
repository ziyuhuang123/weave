#pragma once
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/dispatch_workspace_cleanup.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/dispatch_l2_scatter_loop.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/populate_smem_expert_cache.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/default_gemm_loop.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/l1_swiglu_epilogue.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/l2_scatter_epilogue.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/fp32_piped_gemm_loop.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/bf16_scaled_accum_gemm_loop.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/run_flattened_combine.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/head_pull.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/policy_ring.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/block_role.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/scatter_helpers.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/stream_combine.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/stream_smem_engine.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/all_idle_reg_combine.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/interleaved_tiles.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/interleave_wave_modes.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/interleaved_blocks.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/dispatch_notify.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/dispatch_policy.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/dispatch_fast_pull.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/dispatch_scat_tail.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/dispatch_tma_a.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/gemm_barriers.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/gemm_wgmma_promote.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/gemm_bk256_swap.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/gemm_hybrid_tail_steps.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/gemm_hybrid_tail_epilogue.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/gemm_bk256_loop.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/gemm_hybrid_tail_path.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/gemm_combine_tail.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/gemm_tile.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/dispatch_dedup_fifo.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/dispatch_role.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/core_traits_base.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/core_traits.cuh>
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS>
struct SM90MegaMoECoreRunner
    : WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS> {
    template <int kRoleMode>
    __device__ __noinline__ static void
    role3_noinline(DG_SM90_FP8_MOE_CORE_ARGS_DECL) {
        run<kRoleMode>(DG_SM90_FP8_MOE_KERNEL_ARGS);
    }
    template <int kRoleMode>
    CUTLASS_DEVICE static void
    run(DG_SM90_FP8_MOE_CORE_ARGS_DECL) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900) and (__CUDA_ARCH__ < 1000)) or defined(__CLION_IDE__)
    // Compile-time prologue constants (see stages/core_traits*.cuh).
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    constexpr uint32_t L1_SHAPE_N = kIntermediateHidden * 2;
    constexpr uint32_t L1_SHAPE_K = kHidden;
    constexpr uint32_t L2_SHAPE_N = kHidden;
    constexpr uint32_t L2_SHAPE_K = kIntermediateHidden;
    constexpr uint32_t kNumDispatchWarps = kNumDispatchThreads / 32;
    constexpr uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4;
    constexpr uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks;
    constexpr auto fp8_token_layout              = layout::Data(kHidden);
    constexpr auto fp8_intermediate_token_layout = layout::Data(kIntermediateHidden);
    constexpr auto fp8_sf_layout = layout::Data(kHidden / 32, false);
    constexpr auto fp8_intermediate_sf_layout = layout::Data(kIntermediateHidden / 16, false);
    constexpr auto input_topk_idx_layout         = layout::Data(kNumTopk * sizeof(int64_t), false);
    constexpr auto input_topk_weights_layout     = layout::Data(kNumTopk * sizeof(float), false);
    constexpr auto l1_topk_weights_layout        = layout::Data(sizeof(float), false);
    constexpr uint32_t kCombineElementBytes = sizeof(nv_bfloat16);
    constexpr auto combine_token_layout = layout::Data(kHidden * kCombineElementBytes);
    using a_dtype_t = cutlass::float_e4m3_t;
    using b_dtype_t = cutlass::float_e4m3_t;
    constexpr auto kWarpgroupLayout = layout::get_sm90_moe_warpgroup_layout(
        BLOCK_M, BLOCK_N, kNumEpilogueWarpgroups);
    constexpr bool kSplitNWarpgroups = kWarpgroupLayout.split_n;
    constexpr uint32_t kWarpgroupSplitM = kWarpgroupLayout.split_m;
    constexpr uint32_t kWarpgroupSplitN = kWarpgroupLayout.split_n_count;
    constexpr uint32_t WG_BLOCK_M = kWarpgroupLayout.block_m;
    constexpr uint32_t WG_BLOCK_N = kWarpgroupLayout.block_n;
    constexpr uint32_t L1_OUT_BLOCK_N = BLOCK_N / 2;       // post-SwiGLU tile N
    constexpr uint32_t WG_L1_OUT_BLOCK_N = WG_BLOCK_N / 2; // post-SwiGLU per-WG N
    constexpr bool kSwapABActive =
        kFP8SwapAB and kSplitNWarpgroups and (BLOCK_M == 64 or BLOCK_M == 32 or BLOCK_M == 16) and
        WG_BLOCK_N == 64 and
        (kNumEpilogueWarpgroups == 2 or kNumEpilogueWarpgroups == 4);
#if defined(SM90_MOE_INTERLEAVE_L1_L2) && (SM90_MOE_INTERLEAVE_L1_L2 > 0)
    constexpr int kWeaveSm90InterleaveMode = SM90_MOE_INTERLEAVE_L1_L2;
#elif WEAVE_L2_KBLOCK_DEP
    // Mode 5 is the 64-bit XOR L2KBlockDependency schedule with a tight
    // 1 L2 <-> 1 L1 alternating wave order.
    constexpr int kWeaveSm90InterleaveMode = 5;
#else
    constexpr int kWeaveSm90InterleaveMode = 0;
#endif
    constexpr bool kWeaveSm90KbDepInterleave =
        (kWeaveSm90InterleaveMode == 5 or kWeaveSm90InterleaveMode == 6 or kWeaveSm90InterleaveMode == 7);
#if defined(SM90_MOE_SCATTER_ROLE_DISP) && SM90_MOE_SCATTER_ROLE_DISP
    constexpr bool kWeaveSm90ScatterRoleDispReq = true;
#else
    constexpr bool kWeaveSm90ScatterRoleDispReq = false;
#endif
    using ScatterPol = Sm90ScatterPolicy<
        static_cast<uint32_t>(WEAVE_SCATTER_OWNER),
        static_cast<uint32_t>(WEAVE_SCATTER_STAGING),
        kWeaveSm90ScatterRoleDispReq,
        (WEAVE_HBM_SCATTER_QUEUE != 0),
        (WEAVE_LOCAL_SCATTER_DEDUP != 0),
        static_cast<uint32_t>(WEAVE_SCATTER_ACTIVE_SMS),
        MegaMoEPhase::runs_linear2,
        MegaMoEPhase::is_fused>;
    using DispatchSmPol = Sm90PartialSmPolicy<
        static_cast<uint32_t>(WEAVE_DISPATCH_ACTIVE_SMS), kNumSMs>;
    using CombineSyncPol = Sm90CombineSyncPolicy<
        static_cast<uint32_t>(WEAVE_COMBINE_SYNC_CHUNK),
        ScatterPol::kHbmQueueActive,
        MegaMoEPhase::is_fused>;
    constexpr bool kHbmScatQueueReq = ScatterPol::kHbmRequested;
    constexpr bool kScatterOwnerComm = ScatterPol::kCommOwned;
    constexpr bool kWeaveSm90ScatterRoleDisp = ScatterPol::kCommOwned;
    constexpr bool kScatDispActive = ScatterPol::kScatDispActive;
    constexpr bool kHbmScatQueueActive = ScatterPol::kHbmQueueActive;
    constexpr bool kCombineSyncChunkActive = CombineSyncPol::kActive;
    constexpr bool kSmemStreamCombineActive =
        MegaMoEPhase::is_fused and kScatDispActive and (not kHbmScatQueueActive) and
        (not kCombineSyncChunkActive);
    constexpr bool kScatStagingInDispatch =
        MegaMoEPhase::is_fused and kScatDispActive and (not kHbmScatQueueActive);
    constexpr uint32_t kNumReduceWarps =
        (MegaMoEPhase::is_fused and
         ((kCombineSyncChunkActive and kHbmScatQueueActive) or kSmemStreamCombineActive))
            ? static_cast<uint32_t>(WEAVE_REDUCE_WARPS) : 0u;
    constexpr uint32_t kReqScatWarps =
        (WEAVE_SCATTER_WARPS == 0u or WEAVE_SCATTER_WARPS > kNumDispatchWarps)
            ? kNumDispatchWarps : static_cast<uint32_t>(WEAVE_SCATTER_WARPS);
    constexpr bool kStreamGapReduce =
        kSmemStreamCombineActive and (kReqScatWarps == kNumDispatchWarps) and (kNumReduceWarps > 0u);
    constexpr uint32_t kNumScatWarps = kStreamGapReduce ? kReqScatWarps :
        ((kReqScatWarps + kNumReduceWarps > kNumDispatchWarps) ? (kNumDispatchWarps - kNumReduceWarps) : kReqScatWarps);
    constexpr uint32_t kScatHandoffSyncThreads = (kSmemStreamCombineActive and not kStreamGapReduce)
        ? (kNumDispatchWarps - kNumReduceWarps) * 32u + kNumEpilogueThreads
        : kNumDispatchThreads + kNumEpilogueThreads;
    constexpr uint32_t kDispatchActiveSms = DispatchSmPol::kActiveSms;
    constexpr bool kDirectL2Scatter =
        (!kSwapABActive) && (!kScatterOwnerComm) && MegaMoEPhase::direct_l2_scatter && WG_BLOCK_N == 128;
    using L1WGMMA = typename mma::sm90::FP8MMASelector<WG_BLOCK_N>::type;
    constexpr uint32_t LOAD_BLOCK_M    = BLOCK_M;
    constexpr uint32_t LOAD_BLOCK_N    = BLOCK_N;
    constexpr uint32_t kSwizzleBMode   = 128;
    constexpr uint32_t kL2ActsSFGranK  = 64;           // L2 acts SF (per-64 K, SM90 only)
    constexpr uint32_t kTMATileK       = 128;
    constexpr uint32_t kNumTMATilesPerStage = BLOCK_K / kTMATileK;
    constexpr uint32_t kTMATileN = BLOCK_N > 256 ? 256 : BLOCK_N;
    constexpr uint32_t kNumTMANTilesPerStage = BLOCK_N / kTMATileN;
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    constexpr uint32_t SMEM_EXPERT_COUNT_SIZE =
        math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment);
    constexpr uint32_t SMEM_SEND_BUFFER_SIZE =
        math::constexpr_align(fp8_token_layout.get_num_bytes() * kNumDispatchWarps, kSharedMemoryAlignment);
    constexpr uint32_t SMEM_A_SIZE_PER_STAGE = LOAD_BLOCK_M * BLOCK_K * sizeof(a_dtype_t);
    constexpr uint32_t SMEM_B_SIZE_PER_STAGE = LOAD_BLOCK_N * BLOCK_K * sizeof(b_dtype_t);
    constexpr uint32_t kL2SFAHalfStride =
        math::constexpr_align<uint32_t>(BLOCK_M * sizeof(float), 128u) / sizeof(float);
    constexpr uint32_t kNumL2SFAKGroups = BLOCK_K / kL2ActsSFGranK;
    constexpr uint32_t SMEM_SFA_SIZE_PER_STAGE =
        kNumL2SFAKGroups * kL2SFAHalfStride * sizeof(float);
#if defined(SM90_MOE_FAST_SWAP_L2) && SM90_MOE_FAST_SWAP_L2
    constexpr bool kWeaveSm90FastSwapL2 = true;
#else
    constexpr bool kWeaveSm90FastSwapL2 = false;
#endif
#if defined(SM90_MOE_L2_OMIT_DISPATCH_SMEM) && SM90_MOE_L2_OMIT_DISPATCH_SMEM
    constexpr uint32_t SMEM_DISPATCH_BASE_SIZE =
        MegaMoEPhase::runs_linear1
            ? (SMEM_EXPERT_COUNT_SIZE > SMEM_SEND_BUFFER_SIZE ? SMEM_EXPERT_COUNT_SIZE : SMEM_SEND_BUFFER_SIZE)
            : 0u;
#elif defined(SM90_MOE_ALIAS_DISPATCH_SMEM) && SM90_MOE_ALIAS_DISPATCH_SMEM
    constexpr uint32_t SMEM_DISPATCH_BASE_SIZE =
        SMEM_EXPERT_COUNT_SIZE > SMEM_SEND_BUFFER_SIZE ? SMEM_EXPERT_COUNT_SIZE : SMEM_SEND_BUFFER_SIZE;
#else
    constexpr uint32_t SMEM_DISPATCH_BASE_SIZE =
        SMEM_EXPERT_COUNT_SIZE + SMEM_SEND_BUFFER_SIZE;
#endif
    constexpr uint32_t kL2SmemStrideN =
        (kWeaveSm90FastSwapL2 and kSwapABActive and not kWeaveSm90ScatterRoleDisp) ? (WG_BLOCK_N + 8u) : WG_BLOCK_N;
    constexpr uint32_t SMEM_CD_L1_SIZE = MegaMoEPhase::runs_linear1 ?
        kNumEpilogueWarpgroups * WG_BLOCK_M * WG_L1_OUT_BLOCK_N * sizeof(cutlass::float_e4m3_t) : 0u;
    constexpr uint32_t kScatL2RawBytes =
        kNumEpilogueWarpgroups * WG_BLOCK_M * kL2SmemStrideN * kCombineElementBytes;
    constexpr uint32_t SMEM_DISPATCH_TOTAL_SIZE = kScatStagingInDispatch
        ? cute::max(SMEM_DISPATCH_BASE_SIZE,
                    math::constexpr_align<uint32_t>(kScatL2RawBytes, kSharedMemoryAlignment))
        : SMEM_DISPATCH_BASE_SIZE;
    constexpr bool kFullL2SmemStaging =
        (not kWeaveSm90ScatterRoleDisp) or (kHbmScatQueueReq and MegaMoEPhase::is_fused);
    constexpr uint32_t SMEM_CD_L2_SIZE = (!MegaMoEPhase::runs_linear2 || kDirectL2Scatter) ? 0u :
        (kFullL2SmemStaging
            ? kScatL2RawBytes
            : (kScatL2RawBytes > SMEM_DISPATCH_TOTAL_SIZE ? (kScatL2RawBytes - SMEM_DISPATCH_TOTAL_SIZE) : 0u));
    constexpr uint32_t SMEM_CD_SWAP_L1_FP32_SIZE =
        kSwapABActive ? BLOCK_M * L1_OUT_BLOCK_N * sizeof(float) : 0u;
    constexpr uint32_t SMEM_CD_SWAP_L1_FP8_SIZE =
        kSwapABActive ? BLOCK_M * L1_OUT_BLOCK_N * sizeof(cutlass::float_e4m3_t) : 0u;
    constexpr uint32_t SMEM_CD_SWAP_L1_SIZE =
        kSwapABActive ? (SMEM_CD_SWAP_L1_FP32_SIZE + SMEM_CD_SWAP_L1_FP8_SIZE) : 0u;
    constexpr uint32_t SMEM_CD_OUTPUT_BASE_SIZE =
        SMEM_CD_L1_SIZE > SMEM_CD_L2_SIZE ? SMEM_CD_L1_SIZE : SMEM_CD_L2_SIZE;
    constexpr uint32_t SMEM_CD_OUTPUT_WITH_SWAP_SIZE =
        SMEM_CD_OUTPUT_BASE_SIZE > SMEM_CD_SWAP_L1_SIZE ?
            SMEM_CD_OUTPUT_BASE_SIZE : SMEM_CD_SWAP_L1_SIZE;
    constexpr uint32_t SMEM_CD_OUTPUT_SIZE = math::constexpr_align(
        SMEM_CD_OUTPUT_WITH_SWAP_SIZE, kSharedMemoryAlignment);
    constexpr uint32_t SMEM_CD_SIZE = SMEM_CD_OUTPUT_SIZE;
#if defined(SM90_MOE_COMPACT_NOTIFY) && SM90_MOE_COMPACT_NOTIFY
    constexpr bool kWeaveSm90CompactNotify = true;
#else
    constexpr bool kWeaveSm90CompactNotify = false;
#endif
#if defined(SM90_MOE_ALL_IDLE_COMB) && SM90_MOE_ALL_IDLE_COMB
    constexpr bool kWeaveSm90AllIdleCombReq = true;
#else
    constexpr bool kWeaveSm90AllIdleCombReq = false;
#endif
#if (defined(SM90_MOE_DYN_SCHED) && SM90_MOE_DYN_SCHED) || (defined(SM90_MOE_INTERLEAVE_L1_L2) && (SM90_MOE_INTERLEAVE_L1_L2 > 0)) || (defined(SM90_MOE_HOT_COLD_L1) && (SM90_MOE_HOT_COLD_L1 > 0))
    constexpr bool kWeaveSm90DynSched = true;
#else
    constexpr bool kWeaveSm90DynSched = false;
#endif
#if defined(SM90_MOE_CACHE_RANK_COUNTS) && SM90_MOE_CACHE_RANK_COUNTS
    constexpr bool kWeaveSm90CacheRankCountsReq = true;
#else
    constexpr bool kWeaveSm90CacheRankCountsReq = false;
#endif
    constexpr bool kWeaveSm90CacheRankCountsSmem =
        kWeaveSm90CacheRankCountsReq and MegaMoEPhase::runs_linear1;
    constexpr bool kWeaveSm90CacheRankCounts =
        kWeaveSm90CacheRankCountsSmem and (kNumMaxTokensPerRank <= 65535u);
    constexpr bool kWeaveSm90UseExpertCache =
        kWeaveSm90CompactNotify or kWeaveSm90DynSched or kWeaveSm90CacheRankCountsSmem;
#if defined(SM90_MOE_FAST_CLEAN) && SM90_MOE_FAST_CLEAN
    constexpr bool kWeaveSm90FastClean = true;
#else
    constexpr bool kWeaveSm90FastClean = false;
#endif
#if defined(SM90_MOE_MCAST) && (SM90_MOE_MCAST == 2)
    constexpr uint32_t kWeaveSm90Mcast =
        (MegaMoEPhase::is_fused and kWeaveSm90DynSched and (kNumSMs % 2u == 0u) and
         ((L1_SHAPE_N / BLOCK_N) % 2u == 0u) and ((L2_SHAPE_N / BLOCK_N) % 2u == 0u)) ? 2u : 1u;
#else
    constexpr uint32_t kWeaveSm90Mcast = 1u;
#endif
    constexpr bool kHybridTailEligible =
        (not kSwapABActive) and (BLOCK_M == 64u) and (BLOCK_K == 128u) and
        (WG_BLOCK_M == 64u) and (WG_BLOCK_N == 128u) and kSplitNWarpgroups;
#if defined(SM90_MOE_TAIL_FUSE_MAX) && (SM90_MOE_TAIL_FUSE_MAX > 0)
    constexpr uint32_t kTailFuseMax =
        (kHybridTailEligible and kWeaveSm90UseExpertCache and (kWeaveSm90Mcast == 1u))
            ? static_cast<uint32_t>(SM90_MOE_TAIL_FUSE_MAX) : 0u;
#else
    constexpr uint32_t kTailFuseMax = 0u;
#endif
#if defined(SM90_MOE_DEFER_L1_TMA) && SM90_MOE_DEFER_L1_TMA
    constexpr bool kWeaveSm90DeferL1Tma =
        (not MegaMoEPhase::is_fused) and MegaMoEPhase::runs_linear1 and kSplitNWarpgroups and not kSwapABActive;
#else
    constexpr bool kWeaveSm90DeferL1Tma = false;
#endif
    constexpr uint32_t SMEM_TAIL_A_SIZE =
        (kTailFuseMax > 0u) ? (2u * SMEM_A_SIZE_PER_STAGE) : 0u;
    constexpr uint32_t kTailSFAHalfStride = kL2SFAHalfStride;
    constexpr uint32_t SMEM_TAIL_SFA_SIZE =
        (kTailFuseMax > 0u) ? (2u * SMEM_SFA_SIZE_PER_STAGE) : 0u;
#if defined(SM90_MOE_DEDUP_DISP) && SM90_MOE_DEDUP_DISP
    constexpr bool kWeaveSm90DedupDispReq = true;
#else
    constexpr bool kWeaveSm90DedupDispReq = false;
#endif
    constexpr bool kWeaveSm90DedupDisp =
        kWeaveSm90DedupDispReq and ((3u * (kNumMaxPoolTokens / 8u)) >= kNumRanks * kNumMaxTokensPerRank);
#if (defined(SM90_MOE_FAST_PULL) && SM90_MOE_FAST_PULL) || (defined(SM90_MOE_DEDUP_DISP) && SM90_MOE_DEDUP_DISP)
    constexpr bool kWeaveSm90FastPull = (kNumRanks >= 2u);
#else
    constexpr bool kWeaveSm90FastPull = false;
#endif
#if defined(SM90_MOE_D_MASK_MODE) && SM90_MOE_D_MASK_MODE
    constexpr int kWeaveSm90DMaskMode = SM90_MOE_D_MASK_MODE;
#else
    constexpr int kWeaveSm90DMaskMode = 0;
#endif
    constexpr bool kWeaveSm90HeteroD8D4 =
        (kWeaveSm90DMaskMode > 0) and
        (kNumDispatchWarps == 2u or kNumDispatchWarps == 6u or kNumDispatchWarps == 8u) and
        MegaMoEPhase::runs_linear1;
    constexpr bool kGridFreeNotify =
        MegaMoEPhase::is_fused and kWeaveSm90CompactNotify and kWeaveSm90UseExpertCache and
        (not kWeaveSm90HeteroD8D4) and (not kCombineSyncChunkActive);
    constexpr uint32_t kHeadEPL = (kNumExpertsPerRank + 31u) / 32u;
    constexpr bool kAllWarpHead =
        MegaMoEPhase::is_fused and MegaMoEPhase::runs_linear1 and kWeaveSm90UseExpertCache and
        (kNumNonEpilogueThreads == 64u) and (kNumEpilogueThreads % 128u == 0u) and kWeaveSm90FastPull and kWeaveSm90CacheRankCounts and
        (not kWeaveSm90HeteroD8D4) and (WEAVE_SM0_STREAM_SCHED == 0) and
        (kDispatchActiveSms > 0u and kDispatchActiveSms <= kNumSMs) and
        (WEAVE_HEAD_PULL_CHUNK == 0) and (kHeadEPL <= 8u) and (kNumRanks <= 32u) and
        (kHidden % (32u * 16u) == 0u) and (kHidden / 128u) % 4u == 0u and (kHidden / 128u) / 4u <= 32u;
    constexpr bool kNeedCta0Policy =
        (not kAllWarpHead) or (kNumReduceWarps > 0u and not kSmemStreamCombineActive) or kCombineSyncChunkActive;
#if defined(SM90_MOE_REG_COMB) && SM90_MOE_REG_COMB
    constexpr int kWeaveSm90RegCombMode = SM90_MOE_REG_COMB;
#else
    constexpr int kWeaveSm90RegCombMode = 0;
#endif
    constexpr bool kWeaveSm90RegComb = kWeaveSm90RegCombMode > 0;
#if (defined(SM90_MOE_FAST_COMB) && SM90_MOE_FAST_COMB) || (defined(SM90_MOE_REG_COMB) && SM90_MOE_REG_COMB)
    constexpr bool kWeaveSm90FastComb = true;
#else
    constexpr bool kWeaveSm90FastComb = false;
#endif
#if defined(SM90_MOE_FAST_SWAP_EPI) && SM90_MOE_FAST_SWAP_EPI
    constexpr bool kWeaveSm90FastSwapEpi = true;
#else
    constexpr bool kWeaveSm90FastSwapEpi = false;
#endif
    constexpr bool kWeaveSm90AllIdleCombActive =
        kWeaveSm90AllIdleCombReq and MegaMoEPhase::is_fused and kWeaveSm90FastComb and kWeaveSm90RegComb and
        (not kCombineSyncChunkActive) and (not kSmemStreamCombineActive) and
        (not kHbmScatQueueActive) and ((kHidden % 512u) == 0u);
    constexpr uint32_t kExpertCacheBaseBytes =
        (7u * kNumExpertsPerRank + 19u) * static_cast<uint32_t>(sizeof(uint32_t));
    constexpr uint32_t kNumExpertWaves =
        math::constexpr_ceil_div(kNumExpertsPerRank, kNumExpertsPerWave);
    constexpr uint32_t kInterleaveDoneCapWords =
        (kWeaveSm90InterleaveMode == 3 or (kWeaveSm90KbDepInterleave and (2u * L1_OUT_BLOCK_N == BLOCK_K)))
            ? (kNumMaxPoolTokens / BLOCK_M)
            : (kWeaveSm90KbDepInterleave ? 0u : (kNumExpertsPerRank + kNumExpertWaves));
    constexpr uint32_t kExpertCacheRankBytes = kWeaveSm90CacheRankCountsSmem
        ? (kNumExpertsPerRank * kNumRanks * static_cast<uint32_t>(sizeof(uint16_t)))
        : 0u;
    constexpr uint32_t SMEM_EXPERT_CACHE_SIZE = kWeaveSm90UseExpertCache
        ? math::constexpr_align<uint32_t>(kExpertCacheBaseBytes + kExpertCacheRankBytes, 128u)
        : 0u;
    constexpr uint32_t kDedupFifoCap = 16u;
    constexpr uint32_t SMEM_DEDUP_FIFO_SIZE = (kWeaveSm90DedupDispReq and MegaMoEPhase::runs_linear1)
        ? kNumDispatchWarps * kDedupFifoCap * static_cast<uint32_t>(sizeof(WeaveSm90DedupDeferredEntry))
        : 0u;
    using ExpertCacheT = WeaveSm90ExpertCache<kNumExpertsPerRank, kNumRanks, kWeaveSm90CacheRankCountsSmem>;
    constexpr uint32_t kDynBarrierOffset = kNumDispatchWarps + kNumStages * 2 + kNumEpilogueWarps * 2;
    constexpr uint32_t kTailBarrierOffset = kDynBarrierOffset + (kWeaveSm90DynSched ? 16u : 0u);
    constexpr uint32_t kScatBarrierOffset = kTailBarrierOffset + (kTailFuseMax > 0u ? 2u : 0u);
    const uint32_t sm_idx     = blockIdx.x;
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t warp_idx   = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx   = ptx::get_lane_idx();
    if constexpr (kRoleMode <= 1) {
        SM90_MOE_PROF_CTA_ENTRY(MegaMoEPhase, sm_idx, thread_idx, num_tokens);
        // Prefetch the TMA descriptors used by this split phase.
        if (warp_idx == 0 and cute::elect_one_sync()) {
            if constexpr (MegaMoEPhase::runs_linear1) {
                cute::prefetch_tma_descriptor(&tensor_map_l1_acts);
                cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf);
                cute::prefetch_tma_descriptor(&tensor_map_l1_weights);
                cute::prefetch_tma_descriptor(&tensor_map_l1_output);
            }
            if constexpr (MegaMoEPhase::runs_linear2) {
                cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
                cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf);
                cute::prefetch_tma_descriptor(&tensor_map_l2_weights);
            }
        }
    }
    const auto workspace = layout::nv_moe::Workspace(
        sym_buffer.get_base_ptr(), kNumRanks, kNumExperts, kNumMaxTokensPerRank,
        kNumTopk, kNumMaxPoolTokens, kHidden);
    auto* const weave_control = workspace.get_weave_policy_control_ptr();
    const auto input_token_buffer        = layout::Buffer(fp8_token_layout, 1, kNumMaxTokensPerRank, workspace.get_end_ptr());
    const auto input_sf_buffer           = layout::Buffer(fp8_sf_layout, 1, kNumMaxTokensPerRank, input_token_buffer.get_end_ptr());
    const auto input_topk_idx_buffer     = layout::Buffer(input_topk_idx_layout, 1, kNumMaxTokensPerRank, input_sf_buffer.get_end_ptr());
    const auto input_topk_weights_buffer = layout::Buffer(input_topk_weights_layout, 1, kNumMaxTokensPerRank, input_topk_idx_buffer.get_end_ptr());
    const auto l1_token_buffer        = layout::Buffer(fp8_token_layout, 1, kNumMaxPoolTokens, input_topk_weights_buffer.get_end_ptr());
    const auto l1_sf_buffer           = layout::Buffer(fp8_sf_layout, 1, kNumPaddedSFPoolTokens, l1_token_buffer.get_end_ptr());
    const auto l1_topk_weights_buffer = layout::Buffer(l1_topk_weights_layout, 1, kNumMaxPoolTokens, l1_sf_buffer.get_end_ptr());
    const auto l2_token_buffer = layout::Buffer(fp8_intermediate_token_layout, 1, kNumMaxPoolTokens, l1_topk_weights_buffer.get_end_ptr());
    const auto l2_sf_buffer    = layout::Buffer(fp8_intermediate_sf_layout, 1, kNumPaddedSFPoolTokens, l2_token_buffer.get_end_ptr());
    const auto combine_token_buffer = layout::Buffer(
        combine_token_layout, kNumTopk, kNumMaxTokensPerRank, l2_sf_buffer.get_end_ptr());
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];
    const uint32_t weave_epoch_base = kNeedCta0Policy
        ? *reinterpret_cast<volatile uint32_t*>(&weave_control->published_epoch) : 0u;
    const auto await_policy_epoch = [&]() -> bool {
        return weave_sm90_await_policy_epoch<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(lane_idx), decltype(weave_control), decltype(weave_epoch_base)>(lane_idx, weave_control, weave_epoch_base);
    };
    auto smem_expert_count = reinterpret_cast<uint32_t*>(smem_buffer);
#if (defined(SM90_MOE_ALIAS_DISPATCH_SMEM) && SM90_MOE_ALIAS_DISPATCH_SMEM) || (defined(SM90_MOE_L2_OMIT_DISPATCH_SMEM) && SM90_MOE_L2_OMIT_DISPATCH_SMEM)
    const auto smem_send_buffers = layout::Buffer(
        fp8_token_layout, kNumDispatchWarps, 1, smem_buffer);
#else
    const auto smem_send_buffers = layout::Buffer(
        fp8_token_layout, kNumDispatchWarps, 1,
        math::advance_ptr(smem_buffer, SMEM_EXPERT_COUNT_SIZE));
#endif
    auto smem_gemm_base = math::advance_ptr(
        smem_buffer, SMEM_DISPATCH_TOTAL_SIZE);
    auto smem_cd_base = smem_gemm_base;
    auto smem_cd_l1 = reinterpret_cast<cutlass::float_e4m3_t*>(smem_cd_base);
    auto smem_cd_l2 = reinterpret_cast<nv_bfloat16*>(smem_cd_base);
    auto smem_cd_swap_l1_fp32 = reinterpret_cast<float*>(smem_cd_base);
    auto smem_cd_swap_l1_fp8 = reinterpret_cast<cutlass::float_e4m3_t*>(
        math::advance_ptr(smem_cd_base, SMEM_CD_SWAP_L1_FP32_SIZE));

    auto smem_a = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<a_dtype_t>(smem_gemm_base, SMEM_CD_SIZE + i * SMEM_A_SIZE_PER_STAGE);
    });
    auto smem_b = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<b_dtype_t>(smem_gemm_base, SMEM_CD_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE);
    });
    auto smem_a_tail = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<a_dtype_t>(smem_gemm_base,
            SMEM_CD_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE) +
            i * SMEM_A_SIZE_PER_STAGE);
    });
    auto sf_start_ptr = math::advance_ptr<uint8_t>(smem_gemm_base,
        SMEM_CD_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE) + SMEM_TAIL_A_SIZE);
    auto smem_sfa = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<float*>(sf_start_ptr + i * SMEM_SFA_SIZE_PER_STAGE);
    });
    auto smem_sfa_tail = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<float*>(sf_start_ptr + kNumStages * SMEM_SFA_SIZE_PER_STAGE +
            i * kNumL2SFAKGroups * kTailSFAHalfStride * sizeof(float));
    });
    auto smem_expert_cache = reinterpret_cast<ExpertCacheT*>(
        sf_start_ptr + kNumStages * SMEM_SFA_SIZE_PER_STAGE + SMEM_TAIL_SFA_SIZE);
    auto smem_dedup_fifo_base = reinterpret_cast<WeaveSm90DedupDeferredEntry*>(
        sf_start_ptr + kNumStages * SMEM_SFA_SIZE_PER_STAGE + SMEM_TAIL_SFA_SIZE + SMEM_EXPERT_CACHE_SIZE);
    auto barrier_start_ptr = reinterpret_cast<Barrier*>(
        sf_start_ptr + kNumStages * SMEM_SFA_SIZE_PER_STAGE + SMEM_TAIL_SFA_SIZE +
        SMEM_EXPERT_CACHE_SIZE + SMEM_DEDUP_FIFO_SIZE);
    auto dispatch_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + i; });
    auto full_barriers     = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kNumDispatchWarps + i; });
    auto empty_barriers    = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kNumDispatchWarps + kNumStages + i; });
    auto combine_barriers  = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kNumDispatchWarps + kNumStages * 2 + i; });
    auto dyn_ready_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kDynBarrierOffset + i; });
    auto dyn_free_barriers  = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kDynBarrierOffset + 8 + i; });
    auto tail_empty_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kTailBarrierOffset + i; });
    Barrier* scat_ready_bar = barrier_start_ptr + kScatBarrierOffset;
    Barrier* scat_free_bar  = barrier_start_ptr + kScatBarrierOffset + 1;
    auto* scat_meta_ptr     = reinterpret_cast<uint4*>(barrier_start_ptr + kScatBarrierOffset + 2);
    auto* smem_scat_l2      = reinterpret_cast<nv_bfloat16*>(smem_buffer);
    if constexpr (kRoleMode <= 1) {
    if (warp_idx == 0) {
        if constexpr (MegaMoEPhase::runs_linear1) {
            // Clean expert-count shared memory
            #pragma unroll
            for (uint32_t i = lane_idx; i < kNumExperts; i += 32)
                ptx::st_shared(smem_expert_count + i, 0u);
        }
    } else if (warp_idx == 1) {
        // Init dispatch m-barriers
        #pragma unroll
        for (uint32_t i = lane_idx; i < kNumDispatchWarps; i += 32)
            dispatch_barriers[i]->init(1);
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 2) {
        // Init GEMM full/empty barriers and combine barriers
        if (cute::elect_one_sync()) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumStages; ++ i) {
                // Producer arrivals: A(+SFA) + B.
                full_barriers[i]->init(2);
                empty_barriers[i]->init(kWeaveSm90Mcast * kNumEpilogueWarps);
            }
            if constexpr (MegaMoEPhase::runs_linear2) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumEpilogueWarps * 2; ++ i)
                    combine_barriers[i]->init(1);
            }
            if constexpr (kWeaveSm90DynSched) {
                #pragma unroll
                for (uint32_t i = 0; i < 8; ++ i) {
                    dyn_ready_barriers[i]->init(1);
                    dyn_free_barriers[i]->init(
                        kWeaveSm90Mcast == 2u ? (3u + 2u * kNumEpilogueWarps) : (1u + kNumEpilogueWarps));
                }
            }
            if constexpr (kTailFuseMax > 0u) {
                tail_empty_barriers[0]->init(kNumEpilogueWarps);
                tail_empty_barriers[1]->init(kNumEpilogueWarps);
            }
            if constexpr (kScatDispActive) {
                scat_ready_bar->init(kNumEpilogueWarps);
                scat_free_bar->init(kNumScatWarps);
                // The streaming Reduce warps read the terminate flag without
                // joining the scatter barrier, so it must start defined.
                if constexpr (kSmemStreamCombineActive) {
                    ptx::st_shared(scat_meta_ptr, 0u, 0u, 0u, 0u);
                }
            }
        }
        cutlass::arch::fence_barrier_init();
    }
    if constexpr (kWeaveSm90Mcast == 2u) {
        comm::cluster_sync_with_relaxed_arrive();
    } else {
        __syncthreads();
    }
    SM90_MOE_PROF_AFTER_CTA_INIT(MegaMoEPhase, sm_idx, thread_idx);
    if constexpr (kNeedCta0Policy and kGridFreeNotify) {
        // Policy-epoch entry handshake (replaces the ordering the removed Notify
        // grid_sync used to give): every thread of this CTA has read
        // weave_epoch_base before the CTA barrier above, so one release
        // increment per CTA tells CTA 0 that this SM can no longer observe this
        // launch's publish as its base.  CTA 0 waits for kNumSMs increments
        // before publishing (sole consumer, single counter, no grid barrier).
        if (threadIdx.x == 0u)
            asm volatile("red.release.gpu.global.add.u32 [%0], 1;"
                         :: "l"(workspace.get_weave_entry_count_ptr()) : "memory");
    }
    }
    auto scheduler = sched::SM90MegaMoESchedulerAdapter<
        BLOCK_M, BLOCK_N, BLOCK_K,
        L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K,
        kNumExpertsPerRank, kNumExpertsPerWave, kNumSMs, kNumRanks,
        MegaMoEPhase::l2_nmajor_schedule,
        MegaMoEPhase::l1_nmajor_schedule>(workspace);
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    // Intra-SM barrier indices (mirroring SM100)
    constexpr uint32_t kDispatchBarrierIdx              = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx  = 1;
    constexpr uint32_t kEpilogueFullBarrierIdx          = 2;
    constexpr uint32_t kEpilogueWGBarrierStartIdx       = 3;
    // All-warp tail Combine rendezvous (indices 3..6 are the per-WG epilogue
    // barriers, 7 is unused). CTA-local only: on the SMEM streaming engine every
    // warp meets here at the tail entry and exit (no grid / NVLink barrier
    // precedes it), so the ready-gated Combine runs on Dispatch + TMA-A/B + idle
    // frontend + all WGs.
    constexpr uint32_t kAllWarpCombineBarrierIdx        = 8;

    // Cross-rank NVLink barrier tags
    constexpr uint32_t kBeforeDispatchPullBarrierTag    = 1;
    constexpr uint32_t kBeforeCombineReduceBarrierTag   = 2;
    constexpr uint32_t kAfterWorkspaceCleanBarrierTag   = 3;

    // Register allocations keep each launch within Hopper's quantized CTA launch grant.
    constexpr uint32_t kNumCTAThreads =
        kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads;
    // Every CTA warp joins the all-idle tail Combine: Dispatch warps first,
    // then the GEMM TMA / idle frontend warps, then all Math/Epilogue warps.
    constexpr uint32_t kAllCombWarpsPerSM = kNumCTAThreads / 32u;
    // Streaming-Combine item space on the SMEM engine: one item = one BLOCK_N
    // hidden-column block of one token, i.e. exactly the unit the comm warps
    // scatter.  Readiness is therefore per (token, column block) -- a top-k row
    // unlocks its slice of y as soon as that slice lands, without waiting for the
    // row's other column blocks -- and a claimer keeps kStreamVecsPerLane uint4
    // loads plus 4*kStreamVecsPerLane FP32x2 accumulators live.  Items are claimed
    // through a per-token bitmask, so the mid-kernel Reduce warps, the epilogue
    // warps and the whole-CTA tail pass share one partition without ever writing
    // the same y element twice.
    // v12: an item is kStreamItemCols = max(BLOCK_N, 256) hidden columns.  With the
    // non-swap BLOCK_N = 128 tile (BLOCK_M = 128) one item spans two scatter column
    // blocks, so a top-k row lands an item in kStreamTilesPerItem = 2 arrivals and
    // the Reduce keeps whole-warp 256-column uint4 vectors (one per lane).
    constexpr uint32_t kStreamItemCols = BLOCK_N >= 256u ? BLOCK_N : 256u;
    constexpr uint32_t kStreamTilesPerItem = kStreamItemCols / BLOCK_N;
    constexpr uint32_t kStreamRowBlocks = kHidden / kStreamItemCols;
    constexpr uint32_t kStreamSubChunks = kStreamRowBlocks;
    constexpr uint32_t kStreamVecsPerLane = kStreamItemCols / 256u;
    constexpr uint32_t kStreamParticipants = kNumSMs * kAllCombWarpsPerSM;
    constexpr uint32_t kSmemCombChunk = static_cast<uint32_t>(WEAVE_SMEM_COMB_CHUNK);
    // COMBINE_SYNC_CHUNK=0: the documented "global barrier" form -- no middle
    // streaming Reduce; the ready-gated tail reduces every item.
    constexpr bool kStreamMidOff = kSmemCombChunk == 0u;
    constexpr bool kStreamColMajor = (kSmemCombChunk != 0u) and (kSmemCombChunk != 0xFFFFFFFFu);
    DG_STATIC_ASSERT((not kStreamColMajor) or kSmemCombChunk <= 128u,
                     "WEAVE_COMBINE_SYNC_CHUNK on the SMEM engine must be <= 128 tokens");
    DG_STATIC_ASSERT((not kSmemStreamCombineActive) or
                     (kHidden % kStreamItemCols == 0u and (BLOCK_N % 256u == 0u or BLOCK_N == 128u) and
                      kStreamRowBlocks > 0u and kStreamRowBlocks <= 32u),
                     "Streaming Combine needs BLOCK_N of 128 or a 256-multiple and <= 32 items per token");
    constexpr uint32_t kLaunchRegisterGrantUpperBound =
        (65536u / kNumCTAThreads / 8u) * 8u * kNumCTAThreads;
    constexpr bool kCompactFrontendWarpgroup = (kNumMMANonEpilogueWarps == 2);
    constexpr bool kSingleFrontendWarpgroup =
        (kNumDispatchThreads == 64 and kNumNonEpilogueThreads == 64);
    constexpr bool kWeaveSm90BoostFrontendRegs =
        kWeaveSm90UseExpertCache or kWeaveSm90FastPull or kWeaveSm90DedupDisp or
        kWeaveSm90FastSwapEpi or kWeaveSm90FastSwapL2 or kWeaveSm90FastClean or kWeaveSm90RegComb;
    constexpr bool kWeaveSm90Boost2Wg4W =
        (kNumEpilogueThreads == 256u) and (kNumDispatchWarps == 4u) and
        (kNumNonEpilogueThreads == 128u) and kWeaveSm90BoostFrontendRegs;
    constexpr bool kWeaveSm90TailFuse24Regs = kWeaveSm90Boost2Wg4W and (kTailFuseMax > 0u) and (kTailFuseMax <= 24u);
    constexpr bool kWeaveSm90TailFuse32Regs = kWeaveSm90Boost2Wg4W and (kTailFuseMax > 24u);
    constexpr uint32_t kDefaultDispatchRegisters =
        kNumEpilogueThreads == 512
            ? (kNumCTAThreads > 640u ? 24u : 32u)
            : ((kNumDispatchThreads == 192)
                   ? 56u
                   : ((kNumDispatchWarps >= 8u)
                          ? (kWeaveSm90DedupDispReq ? 56u : 48u)
                          : ((kWeaveSm90BoostFrontendRegs and kSingleFrontendWarpgroup) ? 72u :
                             (kWeaveSm90TailFuse32Regs ? 40u :
                              (kWeaveSm90TailFuse24Regs ? 56u :
                               (kWeaveSm90Boost2Wg4W ? 64u :
                                (kWeaveSm90BoostFrontendRegs ? 56u : 48u)))))));
#if defined(SM90_MOE_FRONT_REGS) && (SM90_MOE_FRONT_REGS > 0)
    constexpr uint32_t kNumDispatchRegisters = static_cast<uint32_t>(SM90_MOE_FRONT_REGS);
#else
    constexpr uint32_t kNumDispatchRegisters = kDefaultDispatchRegisters;
#endif
    constexpr uint32_t kDefaultNonEpilogueRegisters = kCompactFrontendWarpgroup
        ? kNumDispatchRegisters
        : (kNumEpilogueThreads == 512 ? 24u :
           ((kNumDispatchWarps >= 8u) ? 32u :
            ((kWeaveSm90TailFuse24Regs or kWeaveSm90TailFuse32Regs) ? 40u :
             (kWeaveSm90BoostFrontendRegs ? 32u : 40u))));
#if defined(SM90_MOE_NON_EPI_REGS) && (SM90_MOE_NON_EPI_REGS > 0)
    constexpr uint32_t kNumNonEpilogueRegisters = kCompactFrontendWarpgroup
        ? kNumDispatchRegisters
        : static_cast<uint32_t>(SM90_MOE_NON_EPI_REGS);
#else
    constexpr uint32_t kNumNonEpilogueRegisters = kDefaultNonEpilogueRegisters;
#endif
    // v10: WEAVE_REG_BALANCE=1 raises the front-end warps to 40 registers; on the
    // 4-WG (512 math threads) layout 112 math registers would then overflow the
    // launch grant (512*112 + 128*40 > 640*96), so the math WGs step down to the
    // already-supported 104.  Configurations that fit at 112 are unchanged.
    constexpr bool kMath112Overflows =
        kNumDispatchRegisters * kNumDispatchThreads + kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
        112u * kNumEpilogueThreads > kLaunchRegisterGrantUpperBound;
    constexpr uint32_t kDefaultEpilogueRegisters =
        kNumEpilogueThreads == 512
            ? ((kNumCTAThreads > 640u or kMath112Overflows) ? 104u : 112u)
            : ((kNumDispatchThreads == 192) ? 192u :
               ((kNumDispatchWarps >= 8u) ? (kWeaveSm90DedupDispReq ? 168u : 176u) :
                (kWeaveSm90TailFuse32Regs ? 216u : 208u)));
#if defined(SM90_MOE_MATH_REGS) && (SM90_MOE_MATH_REGS > 0)
    constexpr uint32_t kNumEpilogueRegisters = static_cast<uint32_t>(SM90_MOE_MATH_REGS);
#else
    constexpr uint32_t kNumEpilogueRegisters = kDefaultEpilogueRegisters;
#endif
    DG_STATIC_ASSERT(kNumDispatchRegisters * kNumDispatchThreads +
                     kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
                     kNumEpilogueRegisters * kNumEpilogueThreads <= kLaunchRegisterGrantUpperBound,
                     "Too many registers");

    constexpr uint32_t kDispatchGridSyncIndex = 0;
    constexpr uint32_t kEpilogueGridSyncIndex = 1;
    constexpr uint32_t kPreGemmSyncThreads    = kWeaveSm90UseExpertCache
        ? (kNumDispatchThreads + 64u + kNumEpilogueThreads)
        : (kNumDispatchThreads + kNumEpilogueThreads);

    uint32_t dyn_slot = 0, dyn_phase = 0;
    const auto advance_dyn_ring = [&]() {
        dyn_slot = (dyn_slot + 1u) & 7u;
        dyn_phase ^= (dyn_slot == 0u);
    };
    const auto dsmem_publish_peer_ring = [&](const uint32_t& slot, const uint32_t& peer_val) {
        weave_sm90_dsmem_publish_peer_ring<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(dyn_ready_barriers), decltype(smem_expert_cache)>(slot, peer_val, dyn_ready_barriers, smem_expert_cache);
    };

    const auto load_scheduler_from_expert_cache = [&]() {
        weave_sm90_load_scheduler_from_expert_cache<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(lane_idx), decltype(scheduler), decltype(smem_expert_cache)>(lane_idx, scheduler, smem_expert_cache);
    };


    // =========================================================================
    // v10 all-warp Head Dispatch (WEAVE_V_HEAD) role-interleaved slot mapping.
    // =========================================================================

    // Role-interleaved head slot order.  The CTA warps are [Dispatch x kHD][TMA-A,
    // TMA-B][WG0 x4][WG1 x4]...; rank r enumerates them round-robin over the role
    // groups (D0, TMA-A, WG0.w0, WG1.w0, WG2.w0, WG3.w0, D1, TMA-B, WG0.w1, ...), and
    // L = r * kNumSMs + sm_idx.  With a quota below the slot count (auto = N/2) every
    // role -- both Dispatch warps, both TMA warps and all four Math WGs -- still owns
    // head tokens on every SM, instead of only the lowest-numbered CTA warps.
    const auto head_warp_rank = [&](const uint32_t w) -> uint32_t {
        return weave_sm90_head_warp_rank<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>(w);
    };

    // Per-warp inclusive token prefix of the local experts (kHeadEPL experts per
    // lane, contiguous), from the SMEM expert cache.  Returns the received total.
    const auto head_token_prefix = [&](uint32_t (&pfx)[kHeadEPL]) -> uint32_t {
        return weave_sm90_head_token_prefix<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kHeadEPL, decltype(lane_idx), decltype(smem_expert_cache)>(pfx, lane_idx, smem_expert_cache);
    };

    // One head token, register-direct (kVecs uint4 per lane in flight per round).
    // Identical pool slot, SF layout, metadata and dedup leader protocol as the
    // dispatch-warp fast pull; a dedup follower whose leader is still in flight
    // re-pulls the (bit-identical) row instead of waiting, so no helper ever
    // blocks on another warp.
    constexpr uint32_t kVecs = 4u;   // uint4 loads in flight per lane per round (register-direct, 16 regs)
    const auto head_pull_one = [&](const uint32_t token_idx, const uint32_t (&pfx)[kHeadEPL]) {
        weave_sm90_head_pull_one<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kHeadEPL, decltype(input_sf_buffer), decltype(input_token_buffer), decltype(l1_sf_buffer), decltype(l1_token_buffer), decltype(l1_topk_weights_buffer), decltype(lane_idx), decltype(smem_expert_cache), decltype(sym_buffer), decltype(workspace)>(token_idx, pfx, input_sf_buffer, input_token_buffer, l1_sf_buffer, l1_token_buffer, l1_topk_weights_buffer, lane_idx, smem_expert_cache, sym_buffer, workspace);
    };

    // Head loop of one NON-dispatch warp (TMA-A/B, Math+Epi).  prof_track is the
    // WeaveProfiler role track this warp reports on (emitted only when prof_emit).
    const auto run_all_warp_head = [&](const uint32_t prof_track, const bool prof_emit) {
        weave_sm90_run_all_warp_head<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(head_pull_one), decltype(head_token_prefix), decltype(head_warp_rank), decltype(sm_idx), decltype(warp_idx)>(prof_track, prof_emit, head_pull_one, head_token_prefix, head_warp_rank, sm_idx, warp_idx);
    };

    const auto run_single_phase_blocks = [&](const bool is_l1, const int role_id, auto&& func) {
        weave_sm90_run_single_phase_blocks<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(advance_dyn_ring), decltype(dsmem_publish_peer_ring), decltype(dyn_free_barriers), decltype(dyn_phase), decltype(dyn_ready_barriers), decltype(dyn_slot), decltype(lane_idx), decltype(load_scheduler_from_expert_cache), decltype(scheduler), decltype(sm_idx), decltype(smem_expert_cache), decltype(workspace)>(is_l1, role_id, func, advance_dyn_ring, dsmem_publish_peer_ring, dyn_free_barriers, dyn_phase, dyn_ready_barriers, dyn_slot, lane_idx, load_scheduler_from_expert_cache, scheduler, sm_idx, smem_expert_cache, workspace);
    };

    uint32_t* const interleave_l1_done_base =
        workspace.get_l1_empty_count_ptr(0) + (kWeaveSm90DedupDisp ? (kNumRanks * kNumMaxTokensPerRank) : 0u);
    uint32_t* const interleave_wave_cursor_base =
        interleave_l1_done_base + kNumExpertsPerRank;
    uint32_t* const interleave_ready_mb_queue =
        interleave_l1_done_base + kInterleaveDoneCapWords;

    const auto run_interleaved_l1_l2_blocks = [&](const int role_id, const uint32_t& fused_tid, auto&& func) {
        weave_sm90_run_interleaved_l1_l2_blocks<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(advance_dyn_ring), decltype(dsmem_publish_peer_ring), decltype(dyn_free_barriers), decltype(dyn_phase), decltype(dyn_ready_barriers), decltype(dyn_slot), decltype(interleave_ready_mb_queue), decltype(lane_idx), decltype(sm_idx), decltype(smem_expert_cache), decltype(workspace)>(role_id, fused_tid, func, advance_dyn_ring, dsmem_publish_peer_ring, dyn_free_barriers, dyn_phase, dyn_ready_barriers, dyn_slot, interleave_ready_mb_queue, lane_idx, sm_idx, smem_expert_cache, workspace);
    };

    const auto for_each_selected_block_role = [&](const int role_id, const uint32_t& fused_tid, auto&& func) {
        weave_sm90_for_each_selected_block_role<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(run_interleaved_l1_l2_blocks), decltype(run_single_phase_blocks), decltype(sm_idx)>(role_id, fused_tid, func, run_interleaved_l1_l2_blocks, run_single_phase_blocks, sm_idx);
    };

    // Converts a cleanup range (pool block offset in this phase's BLOCK_M units and
    // #m-blocks) into l1_full_count units (WEAVE_BLOCK_M_L1) for the split L2 kernel
    // of a decoupled-BLOCK_M launch.  Identity when both phases share BLOCK_M.
    const auto to_l1_count_units = [&](uint32_t& pool_off, uint32_t& num_mb, const uint32_t num_tokens_e) {
        weave_sm90_to_l1_count_units<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>(pool_off, num_mb, num_tokens_e);
    };


    constexpr bool kSwizzleScatL2 = ((WG_BLOCK_N % 64u) == 0u);
    const auto get_scat_l2_elem_idx = [](const uint32_t& wg_idx,
                                         const uint32_t& row_in_wg,
                                         const uint32_t& col_in_wg) -> uint32_t {
        return weave_sm90_get_scat_l2_elem_idx<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>(wg_idx, row_in_wg, col_in_wg);
    };

    // ---- Global HBM/L2 dedup scatter staging -------------------------------
    // Each logical (dst_rank, token) owns one full BF16 hidden vector in local
    // HBM.  FC2 epilogues merge duplicate local-expert hits per WG-sized column
    // chunk and the final chunk publishes one descriptor to a global FIFO.
    constexpr uint32_t kHbmScatterChunks = kHidden / WG_BLOCK_N;
    DG_STATIC_ASSERT(kHidden % WG_BLOCK_N == 0,
                     "Scatter staging expects whole WG column chunks");
    DG_STATIC_ASSERT((WG_BLOCK_N % 16u) == 0u,
                     "Scatter staging expects 16-lane row coverage");
    DG_STATIC_ASSERT(kHbmScatterChunks <= kHidden / 64u,
                     "Scatter chunk counter capacity must cover WG chunks");

    auto* const hbm_stage_base = reinterpret_cast<uint8_t*>(workspace.get_scatter_stage_ptr());
    auto* const hbm_queue_desc = workspace.get_scatter_queue_desc_ptr();
    auto* const hbm_queue_ready = workspace.get_scatter_queue_ready_ptr();
    auto* const hbm_chunk_count_base = workspace.get_scatter_chunk_count_ptr();
    auto* const hbm_chunks_done_base = workspace.get_scatter_chunks_done_ptr();
    auto* const hbm_queue_tail = workspace.get_scatter_queue_tail_ptr();
    auto* const hbm_queue_head = workspace.get_scatter_queue_head_ptr();
    auto* const hbm_queue_completed = workspace.get_scatter_queue_completed_ptr();
    auto* const hbm_epilogue_done = workspace.get_scatter_epilogue_done_ptr();
    const uint32_t hbm_max_chunks = workspace.get_max_scatter_chunks();

    // Per-token streaming-Combine counters for the comm_owned SMEM engine.  Both
    // arrays live in the HBM scatter-queue control region, which the workspace
    // allocates unconditionally and this path never otherwise touches:
    //   arrival[token * kStreamRowBlocks + col_block] -- on the DESTINATION rank,
    //       counts the top-k rows whose col_block slice has landed;
    //   claim[token] -- local bitmask of column blocks already reduced.
    // arrival needs num_tokens * kStreamRowBlocks words, so it must take the
    // per-slot x per-chunk counter array (num_scatter_slots * max_scatter_chunks);
    // the flat num_scatter_slots array is only wide enough for claim.
    auto* const stream_arrival = workspace.get_scatter_chunk_count_ptr();
    auto* const stream_claim = workspace.get_scatter_chunks_done_ptr();
    DG_STATIC_ASSERT((not kSmemStreamCombineActive) or
                     (kNumMaxTokensPerRank * kStreamRowBlocks <=
                          kNumRanks * kNumMaxTokensPerRank * (kHidden / 64u) and
                      kNumMaxTokensPerRank <= kNumRanks * kNumMaxTokensPerRank),
                     "Streaming Combine arrival/claim words must fit the scatter control region");

    const auto hbm_scatter_slot_idx = [](const uint32_t& dst_rank,
                                         const uint32_t& dst_token) -> uint32_t {
        return weave_sm90_hbm_scatter_slot_idx<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>(dst_rank, dst_token);
    };

    const auto hbm_enqueue_descriptor = [&](const uint32_t& slot,
                                            const uint32_t& dst_rank,
                                            const uint32_t& dst_token,
                                            const uint32_t& dst_topk) {
        weave_sm90_hbm_enqueue_descriptor<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(hbm_queue_desc), decltype(hbm_queue_ready), decltype(hbm_queue_tail)>(slot, dst_rank, dst_token, dst_topk, hbm_queue_desc, hbm_queue_ready, hbm_queue_tail);
    };

    // Non-blocking probe of a scatter-handoff mbarrier phase (7.2a gap Reduce):
    // try_wait with a short suspend hint returns true once the phase completed,
    // false after <= ~128 ns, so the caller can interleave Reduce work.  The
    // result is per lane; the caller makes it warp-uniform and flips the parity.
    const auto scat_bar_try_wait = [](cutlass::arch::ClusterTransactionBarrier* bar,
                                      const uint32_t parity) -> bool {
        return weave_sm90_scat_bar_try_wait<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>(bar, parity);
    };


    // One HBM scatter-queue row: stage -> remote combine buffer, then chunk accounting.
    const auto hbm_queue_process_entry = [&](const uint32_t queue_idx) {
        weave_sm90_hbm_queue_process_entry<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(combine_token_buffer), decltype(hbm_queue_completed), decltype(hbm_queue_desc), decltype(hbm_queue_ready), decltype(hbm_stage_base), decltype(lane_idx), decltype(sm_idx), decltype(sym_buffer), decltype(warp_idx), decltype(workspace)>(queue_idx, combine_token_buffer, hbm_queue_completed, hbm_queue_desc, hbm_queue_ready, hbm_stage_base, lane_idx, sm_idx, sym_buffer, warp_idx, workspace);
    };

    // Non-blocking HBM queue claim (warp-uniform result): a queue index, kQueueNone
    // when nothing is claimable right now, or kQueueDrained once every epilogue has
    // published and the queue is empty.
    constexpr uint32_t kQueueNone = 0xffffffffu, kQueueDrained = 0xfffffffeu;
    const auto hbm_queue_try_claim = [&]() -> uint32_t {
        return weave_sm90_hbm_queue_try_claim<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(hbm_epilogue_done), decltype(hbm_queue_head), decltype(hbm_queue_ready), decltype(hbm_queue_tail), decltype(lane_idx)>(hbm_epilogue_done, hbm_queue_head, hbm_queue_ready, hbm_queue_tail, lane_idx);
    };

    // ---- Chunked stream Combine Reduce, shared by the epilogue warps and the ----
    // ---- WEAVE_REDUCE_WARPS dedicated streaming Reduce warps                  ----
    // Global participant ids: epilogue warps [0, kNumSMs * kNumEpilogueWarps), reduce
    // warps after them.  Every (token, sub-chunk) item of a ready chunk is reduced by
    // exactly one participant (static stride kTotalStreamWarps), zero SMEM.
    const auto stream_combine_mask = [&](const uint32_t& token_idx) -> uint32_t {
        return weave_sm90_stream_combine_mask<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(input_topk_idx_buffer), decltype(lane_idx), decltype(sym_buffer)>(token_idx, input_topk_idx_buffer, lane_idx, sym_buffer);
    };
    // stream_stride is the live participant count: kTotalStreamWarps when the
    // Tier-3 gate keeps the dedicated Reduce lanes, kNumSMs*kNumEpilogueWarps
    // when it gates them off (the epilogue warps then cover every item).  The
    // chunk granularity kStreamChunks stays compile-time so all participants
    // agree on the item space regardless of the runtime stride.
    const auto stream_reduce_token_range = [&](const uint32_t my_warp_gid,
                                               const uint32_t tok_lo, const uint32_t tok_hi,
                                               const uint32_t stream_stride) {
        weave_sm90_stream_reduce_token_range<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(combine_token_buffer), decltype(lane_idx), decltype(stream_combine_mask), decltype(y)>(my_warp_gid, tok_lo, tok_hi, stream_stride, combine_token_buffer, lane_idx, stream_combine_mask, y);
    };

    // ---- Mid-kernel streaming Combine on the comm_owned SMEM engine ---------
    // One item = (token, BLOCK_N hidden-column block) -- exactly the slice the
    // comm warps scatter.  An item is ready once every valid top-k row has landed
    // that column block (arrival >= popc(mask)); the per-token claim bitmask then
    // hands it to exactly one participant, so the mid-kernel Reduce warps, the
    // epilogue warps and the whole-CTA tail pass all walk the same static
    // partition without double-writing y.
    // Ownership: every participant (epilogue warp, Reduce warp, tail warp) uses
    // gid = sm_idx * kAllCombWarpsPerSM + warp_in_cta with the same stride
    // kStreamParticipants, in the middle and in the tail.  Each item therefore
    // has exactly ONE visitor warp for the whole launch; the claim bit only
    // stops that warp from redoing its own item, so it is set with a no-return
    // red.or (the word's other bits belong to other warps) and read back in
    // program order -- no contended atomic, no claim race.
    constexpr uint32_t kStreamPairsPerVec = 4u;   // 8 bf16 lanes per uint4
    const auto stream_smem_reduce_rows = [&](const uint32_t token_idx, const uint32_t chunk,
                                             const uint32_t mask) {
        weave_sm90_stream_smem_reduce_rows<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(combine_token_buffer), decltype(lane_idx), decltype(y)>(token_idx, chunk, mask, combine_token_buffer, lane_idx, y);
    };

    // Work item -> (token, column block).  Default: token-major (v9).  With
    // COMBINE_SYNC_CHUNK = C > 0, tokens are grouped in C-token chunks and the
    // items of one chunk are column-major (all C tokens of column block 0, then
    // block 1, ...), so consecutive visitors poll the same L2 column block of a
    // token run, i.e. the order in which the scatter warps land them.  It is a
    // bijection on [0, num_tokens * kStreamSubChunks) (the last chunk may hold
    // fewer than C tokens), and the middle and the tail use the same map, so the
    // sole-visitor rule of the claim bits is unchanged.
    const auto stream_item_coords = [&](const uint32_t work_id, uint32_t& token_idx, uint32_t& chunk) {
        weave_sm90_stream_item_coords<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(num_tokens)>(work_id, token_idx, chunk, num_tokens);
    };

    // Middle-of-kernel step on one item: reduce it iff every valid top-k row
    // has landed its column block (arrival >= popc(mask)) and this visitor has
    // not reduced it yet.  Returns true iff it reduced the item.
    const auto stream_smem_try_item = [&](const uint32_t work_id) -> bool {
        return weave_sm90_stream_smem_try_item<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(lane_idx), decltype(stream_arrival), decltype(stream_claim), decltype(stream_combine_mask), decltype(stream_item_coords), decltype(stream_smem_reduce_rows)>(work_id, lane_idx, stream_arrival, stream_claim, stream_combine_mask, stream_item_coords, stream_smem_reduce_rows);
    };

    // v11 gap-Reduce form of the step above: the comm warps (W0/W1) are not tied
    // to their own 2-of-20 sole-visitor share of the item space.  They walk the
    // global gap partition (all kNumSMs * kNumReduceWarps gap warps, any owner's
    // items) and claim with a returning atom.or, so two gap warps never reduce the
    // same item.  The item's static owner (epilogue mid sweep / whole-CTA tail)
    // skips it once the claim bit is visible; if the owner raced past the claim
    // word before the bit landed, both visitors write bit-identical BF16 (all
    // top-k rows had landed and the FP32 summation order is fixed), so a race
    // only costs a redundant reduce, never a wrong value.
    const auto stream_smem_try_item_any = [&](const uint32_t work_id) -> bool {
        return weave_sm90_stream_smem_try_item_any<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(lane_idx), decltype(stream_arrival), decltype(stream_claim), decltype(stream_combine_mask), decltype(stream_item_coords), decltype(stream_smem_reduce_rows)>(work_id, lane_idx, stream_arrival, stream_claim, stream_combine_mask, stream_item_coords, stream_smem_reduce_rows);
    };
    constexpr uint32_t kGapReduceParticipants = kNumSMs * (kNumReduceWarps > 0u ? kNumReduceWarps : 1u);
    const uint32_t gap_reduce_gid = sm_idx * kNumReduceWarps +
        ((warp_idx >= kNumDispatchWarps - kNumReduceWarps) ? (warp_idx - (kNumDispatchWarps - kNumReduceWarps)) : 0u);

    // One full middle sweep over this visitor's items (epilogue warps, and the
    // Reduce warps' rank-skew loop).
    const auto stream_smem_reduce_items = [&](const uint32_t my_gid, const uint32_t stride) {
        weave_sm90_stream_smem_reduce_items<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(num_tokens), decltype(stream_smem_try_item)>(my_gid, stride, num_tokens, stream_smem_try_item);
    };

    // Ready-gated whole-CTA tail Combine (zero grid_sync, zero before-combine
    // NVLink barrier).  Every CTA warp (Dispatch, TMA-A/B, idle frontend, all
    // Math WGs) owns the static partition work_id = gid + k * kStreamParticipants
    // of the (token, item) space and reduces an item as soon as ALL of its
    // top-k rows have landed: the peers' scatter warps publish, per (warp, tile),
    // fence.acq_rel.sys + red.relaxed.sys.add on arrival[token, item] of the
    // token's home rank, and this warp acquires it with ld.acquire.sys
    // (arrival >= popc(topk mask) * kStreamTilesPerItem).  An SM that finishes
    // its last GEMM2 + Scatter tile early starts reducing ready items while the
    // straggler SMs / ranks are still scattering.
    //   Pass 1 visits the warp's items in order without blocking and records the
    //   not-yet-ready ones in a per-lane pending bitmask (item k -> lane k % 32,
    //   bit k / 32; items k >= 1024 are waited for in place); later passes
    //   revisit only pending items, sleeping briefly when a pass made no progress.
    //   Sole consumer (WEAVE_REDUCE_WARPS == 0): this warp is the only reader of
    //   arrival[item], and all `expected` red.adds of this launch have been
    //   acquired when it sees arrival >= expected, so it resets the word to 0
    //   right there: no end-of-kernel arrival clean (and no grid sync for it).
    //   The next launch's red.adds are ordered after this store by the
    //   end-of-kernel after-workspace-clean NVLink barrier (release on every rank).
    //   With WEAVE_REDUCE_WARPS > 0 the mid-kernel streaming Reduce may already
    //   have claimed an item (claim bit) and the end-of-kernel clean resets the
    //   arrival/claim words, so the tail only skips claimed items.
    const auto run_stream_smem_tail_combine = [&](const uint32_t warp_in_cta) {
        weave_sm90_run_stream_smem_tail_combine<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(lane_idx), decltype(num_tokens), decltype(sm_idx), decltype(stream_arrival), decltype(stream_claim), decltype(stream_combine_mask), decltype(stream_item_coords), decltype(stream_smem_reduce_rows)>(warp_in_cta, lane_idx, num_tokens, sm_idx, stream_arrival, stream_claim, stream_combine_mask, stream_item_coords, stream_smem_reduce_rows);
    };

    // WEAVE_REDUCE_WARPS: the last kNumReduceWarps dispatch warps leave Pull and
    // stream-reduce ready combine chunks during Middle, cooperatively draining the
    // HBM scatter queue (scatter SMs only) so no chunk can starve its senders.
    const auto run_stream_reduce_warp = [&](const uint32_t disp_warp_idx) {
        weave_sm90_run_stream_reduce_warp<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(gap_reduce_gid), decltype(hbm_queue_process_entry), decltype(hbm_queue_try_claim), decltype(lane_idx), decltype(num_tokens), decltype(scat_meta_ptr), decltype(sm_idx), decltype(stream_reduce_token_range), decltype(stream_smem_try_item), decltype(stream_smem_try_item_any), decltype(workspace)>(disp_warp_idx, gap_reduce_gid, hbm_queue_process_entry, hbm_queue_try_claim, lane_idx, num_tokens, scat_meta_ptr, sm_idx, stream_reduce_token_range, stream_smem_try_item, stream_smem_try_item_any, workspace);
    };

    const auto run_hbm_scatter_queue_drain = [&]() {
        weave_sm90_run_hbm_scatter_queue_drain<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(hbm_epilogue_done), decltype(hbm_queue_head), decltype(hbm_queue_process_entry), decltype(hbm_queue_ready), decltype(hbm_queue_tail), decltype(lane_idx), decltype(sm_idx), decltype(warp_idx)>(hbm_epilogue_done, hbm_queue_head, hbm_queue_process_entry, hbm_queue_ready, hbm_queue_tail, lane_idx, sm_idx, warp_idx);
    };

    const auto run_all_idle_reg_combine = [&](const uint32_t& comb_warp_global_id,
                                              const uint32_t& comb_warp_global_stride) {
        weave_sm90_run_all_idle_reg_combine<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(combine_token_buffer), decltype(input_topk_idx_buffer), decltype(lane_idx), decltype(num_tokens), decltype(y)>(comb_warp_global_id, comb_warp_global_stride, combine_token_buffer, input_topk_idx_buffer, lane_idx, num_tokens, y);
    };

    // ROLE 1: DISPATCH WARPS
    if constexpr (kRoleMode <= 1) {
    if (warp_idx < kNumDispatchWarps) {
        weave_sm90_dispatch_role<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kRoleMode, decltype(await_policy_epoch), decltype(combine_token_buffer), decltype(cumulative_local_expert_recv_stats), decltype(dispatch_barriers), decltype(gap_reduce_gid), decltype(get_scat_l2_elem_idx), decltype(hbm_epilogue_done), decltype(hbm_queue_completed), decltype(hbm_queue_head), decltype(hbm_queue_tail), decltype(head_warp_rank), decltype(input_sf_buffer), decltype(input_token_buffer), decltype(input_topk_idx_buffer), decltype(input_topk_weights_buffer), decltype(interleave_l1_done_base), decltype(interleave_ready_mb_queue), decltype(interleave_wave_cursor_base), decltype(l1_sf_buffer), decltype(l1_token_buffer), decltype(l1_topk_weights_buffer), decltype(lane_idx), decltype(load_scheduler_from_expert_cache), decltype(num_tokens), decltype(run_all_idle_reg_combine), decltype(run_hbm_scatter_queue_drain), decltype(run_stream_reduce_warp), decltype(run_stream_smem_tail_combine), decltype(scat_bar_try_wait), decltype(scat_free_bar), decltype(scat_meta_ptr), decltype(scat_ready_bar), decltype(scheduler), decltype(sm_idx), decltype(smem_dedup_fifo_base), decltype(smem_expert_cache), decltype(smem_expert_count), decltype(smem_scat_l2), decltype(smem_send_buffers), decltype(stream_arrival), decltype(stream_claim), decltype(stream_smem_try_item_any), decltype(sym_buffer), decltype(thread_idx), decltype(to_l1_count_units), decltype(warp_idx), decltype(weave_control), decltype(weave_epoch_base), decltype(workspace)>(await_policy_epoch, combine_token_buffer, cumulative_local_expert_recv_stats, dispatch_barriers, gap_reduce_gid, get_scat_l2_elem_idx, hbm_epilogue_done, hbm_queue_completed, hbm_queue_head, hbm_queue_tail, head_warp_rank, input_sf_buffer, input_token_buffer, input_topk_idx_buffer, input_topk_weights_buffer, interleave_l1_done_base, interleave_ready_mb_queue, interleave_wave_cursor_base, l1_sf_buffer, l1_token_buffer, l1_topk_weights_buffer, lane_idx, load_scheduler_from_expert_cache, num_tokens, run_all_idle_reg_combine, run_hbm_scatter_queue_drain, run_stream_reduce_warp, run_stream_smem_tail_combine, scat_bar_try_wait, scat_free_bar, scat_meta_ptr, scat_ready_bar, scheduler, sm_idx, smem_dedup_fifo_base, smem_expert_cache, smem_expert_count, smem_scat_l2, smem_send_buffers, stream_arrival, stream_claim, stream_smem_try_item_any, sym_buffer, thread_idx, to_l1_count_units, warp_idx, weave_control, weave_epoch_base, workspace);
        return;
    } else if (warp_idx == kNumDispatchWarps) {
        weave_sm90_tma_a_role<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(advance_pipeline), decltype(empty_barriers), decltype(for_each_selected_block_role), decltype(full_barriers), decltype(interleave_l1_done_base), decltype(interleave_ready_mb_queue), decltype(lane_idx), decltype(phase), decltype(run_all_idle_reg_combine), decltype(run_all_warp_head), decltype(run_stream_smem_tail_combine), decltype(sm_idx), decltype(smem_a), decltype(smem_a_tail), decltype(smem_expert_cache), decltype(smem_sfa), decltype(smem_sfa_tail), decltype(stage_idx), decltype(tail_empty_barriers), decltype(tensor_map_l1_acts), decltype(tensor_map_l1_acts_sf), decltype(tensor_map_l2_acts), decltype(tensor_map_l2_acts_sf), decltype(warp_idx), decltype(workspace)>(advance_pipeline, empty_barriers, for_each_selected_block_role, full_barriers, interleave_l1_done_base, interleave_ready_mb_queue, lane_idx, phase, run_all_idle_reg_combine, run_all_warp_head, run_stream_smem_tail_combine, sm_idx, smem_a, smem_a_tail, smem_expert_cache, smem_sfa, smem_sfa_tail, stage_idx, tail_empty_barriers, tensor_map_l1_acts, tensor_map_l1_acts_sf, tensor_map_l2_acts, tensor_map_l2_acts_sf, warp_idx, workspace);
    } else if (warp_idx == kNumDispatchWarps + 1) {
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();
        SM90_MOE_PROF_TMA_OPEN(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaB);
        if constexpr (kWeaveSm90UseExpertCache) {
            ptx::sync_unaligned(kPreGemmSyncThreads, kDispatchWithEpilogueBarrierIdx);
        }
        // v10 all-warp head: pull this warp's opening token(s), then load weights.
        run_all_warp_head(kWeaveSm90ProfTrackTmaB, lane_idx == 0u);

        for_each_selected_block_role(
            1, 32u + lane_idx,
            [&](const bool& is_linear1_phase,
                const uint32_t& local_expert_idx,
                const uint32_t& num_k_blocks,
                const uint32_t& m_block_idx, const uint32_t& n_block_idx,
                const uint32_t& pool_block_idx, const uint32_t& valid_m) {
            const auto tensor_map_b_ptr =
                !is_linear1_phase ? &tensor_map_l2_weights : &tensor_map_l1_weights;

            const uint32_t shape_n = !is_linear1_phase ? L2_SHAPE_N : L1_SHAPE_N;
            const uint32_t mcast_b =
                (kWeaveSm90Mcast == 2u and m_block_idx < (smem_expert_cache->m_blocks[local_expert_idx] & ~1u))
                    ? 2u : 1u;

            SM90_MOE_PROF_TMA_TILE_LOAD_BEGIN(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaB,
                                         is_linear1_phase, local_expert_idx, m_block_idx, n_block_idx);
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                empty_barriers[stage_idx]->wait(phase ^ 1);

                if (cute::elect_one_sync()) {
                    const uint32_t n_idx = local_expert_idx * shape_n + n_block_idx * BLOCK_N;
                    const uint32_t k_idx = k_block_idx * BLOCK_K;

                    // TMA load B in independent BK128 x BN<=256 planes. The
                    // tensor-map box limit requires two N planes for BN512.
                    #pragma unroll
                    for (uint32_t k_tile = 0; k_tile < kNumTMATilesPerStage; ++ k_tile) {
                        #pragma unroll
                        for (uint32_t n_tile = 0;
                             n_tile < kNumTMANTilesPerStage; ++ n_tile) {
                            tma::copy<kTMATileK, kTMATileN, kSwizzleBMode, b_dtype_t>(
                                tensor_map_b_ptr, full_barriers[stage_idx],
                                smem_b[stage_idx] +
                                    k_tile * LOAD_BLOCK_N * kTMATileK +
                                    n_tile * kTMATileN * kTMATileK,
                                k_idx + k_tile * kTMATileK,
                                n_idx + n_tile * kTMATileN,
                                mcast_b);
                        }
                    }

                    full_barriers[stage_idx]->arrive_and_expect_tx(SMEM_B_SIZE_PER_STAGE);
                }
                __syncwarp();
            }
            SM90_MOE_PROF_TMA_TILE_LOAD_END(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaB,
                                       is_linear1_phase, local_expert_idx, m_block_idx, n_block_idx);
        });
        if constexpr (kWeaveSm90Mcast == 2u) {
            for (uint32_t i = 0; i < kNumStages; advance_pipeline(i))
                empty_barriers[stage_idx]->wait(phase ^ 1);
        }
        if constexpr (kSmemStreamCombineActive) {
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            SM90_MOE_PROF_TMA_COMB_BEGIN(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaB);
            run_stream_smem_tail_combine(warp_idx);
            SM90_MOE_PROF_TMA_COMB_END(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaB);
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
        } else if constexpr (kWeaveSm90AllIdleCombActive) {
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            SM90_MOE_PROF_TMA_COMB_BEGIN(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaB);
            run_all_idle_reg_combine(sm_idx * kAllCombWarpsPerSM + warp_idx,
                                     kNumSMs * kAllCombWarpsPerSM);
            SM90_MOE_PROF_TMA_COMB_END(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaB);
        }
        SM90_MOE_PROF_TMA_CLOSE(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaB);

    } else if (warp_idx < kNumDispatchWarps + kNumMMANonEpilogueWarps) {
        // Idle non-epilogue warps (kNumDispatchWarps+2, +3). They must still
        // participate in the warpgroup-collective `setmaxnreg.dec.sync.aligned`
        // so that the math warpgroup's `warpgroup_reg_alloc` can succeed.
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();
        if constexpr (kSmemStreamCombineActive) {
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            run_stream_smem_tail_combine(warp_idx);
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
        } else if constexpr (kWeaveSm90AllIdleCombActive) {
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            run_all_idle_reg_combine(sm_idx * kAllCombWarpsPerSM + warp_idx,
                                     kNumSMs * kAllCombWarpsPerSM);
        }

    } else if (warp_idx >= kNumDispatchWarps + kNumMMANonEpilogueWarps) {
        if constexpr (kRoleMode == 1) {
            role3_noinline<2>(DG_SM90_FP8_MOE_KERNEL_ARGS);
            if constexpr (MegaMoEPhase::runs_linear2) {
                role3_noinline<3>(DG_SM90_FP8_MOE_KERNEL_ARGS);
            }
            return;
        }
    }
    } // end kRoleMode <= 1
    if constexpr (kRoleMode == 0 or kRoleMode == 2 or kRoleMode == 3) {
    if (kRoleMode >= 2 or warp_idx >= kNumDispatchWarps + kNumMMANonEpilogueWarps) {
    // ROLE 3: MATH WARPGROUPS (WGMMA + epilogue + combine)
        cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();

        const uint32_t epilogue_warp_idx  = warp_idx - (kNumDispatchWarps + kNumMMANonEpilogueWarps);
        const uint32_t epilogue_wg_idx    = epilogue_warp_idx / 4;
        const uint32_t epilogue_thread_idx = epilogue_warp_idx * 32 + lane_idx;
        const uint32_t warp_idx_in_wg     = epilogue_warp_idx % 4;

        const auto arrive_empty_barrier = [&](const uint32_t& s) {
            weave_sm90_arrive_empty_barrier<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(empty_barriers), decltype(lane_idx)>(s, empty_barriers, lane_idx);
        };

        // WGMMA-output register layout helpers
        const uint32_t row_idx = lane_idx / 4;
        const uint32_t col_idx = lane_idx % 4;
        const uint32_t r_0 = warp_idx_in_wg * 16 + row_idx;
        const uint32_t r_1 = r_0 + 8;
        constexpr uint32_t WG_SMEM_CD_L1_STRIDE_N = kSplitNWarpgroups ? L1_OUT_BLOCK_N : WG_L1_OUT_BLOCK_N;

        DG_STATIC_ASSERT(kWarpgroupSplitM * kWarpgroupSplitN == kNumEpilogueWarpgroups, "Invalid warpgroup split");
        if constexpr (kSplitNWarpgroups and not kSwapABActive) {
            DG_STATIC_ASSERT(WG_BLOCK_M == L1WGMMA::M and WG_BLOCK_N == L1WGMMA::N,
                             "Split WGs must each run one WGMMA tile per K-block");
        } else if constexpr (not kSwapABActive) {
            DG_STATIC_ASSERT(WG_BLOCK_M == L1WGMMA::M, "Each warpgroup must run exactly one WGMMA per K-block");
        }

        if constexpr (kRoleMode != 3) {
        SM90_MOE_PROF_MATH_OPEN(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
        // Sync with dispatch
        ptx::sync_unaligned(kPreGemmSyncThreads, kDispatchWithEpilogueBarrierIdx);
        // v10 all-warp head: every Math+Epi warp pulls its opening token(s)
        // register-direct (kVecs uint4 per lane in flight per round), then MMA.
        run_all_warp_head(
            kWeaveSm90ProfTrackMathWG0 + epilogue_wg_idx, warp_idx_in_wg == 0u and lane_idx == 0u);
        uint32_t math_scat_phase = 0u;
        bool scat_ever_used = false;
        bool scat_slot_free = false;
        uint32_t math_tail_pipe_idx = 0u;
        bool l1_tma_pending = false;
        const auto arrive_tail_empty_barrier = [&](const uint32_t& ts) {
            weave_sm90_arrive_tail_empty_barrier<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(lane_idx), decltype(tail_empty_barriers)>(ts, lane_idx, tail_empty_barriers);
        };

        for_each_selected_block_role(
            2, 64u + epilogue_thread_idx,
            [&](const bool& is_linear1_phase,
                const uint32_t& local_expert_idx,
                const uint32_t& num_k_blocks,
                const uint32_t& m_block_idx, const uint32_t& n_block_idx,
                const uint32_t& pool_block_idx, const uint32_t& valid_m) {
            weave_sm90_gemm_tile<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, WG_SMEM_CD_L1_STRIDE_N, decltype(advance_pipeline), decltype(arrive_empty_barrier), decltype(arrive_tail_empty_barrier), decltype(col_idx), decltype(combine_token_buffer), decltype(epilogue_thread_idx), decltype(epilogue_warp_idx), decltype(epilogue_wg_idx), decltype(full_barriers), decltype(get_scat_l2_elem_idx), decltype(hbm_chunk_count_base), decltype(hbm_chunks_done_base), decltype(hbm_enqueue_descriptor), decltype(hbm_max_chunks), decltype(hbm_scatter_slot_idx), decltype(hbm_stage_base), decltype(interleave_l1_done_base), decltype(interleave_ready_mb_queue), decltype(interleave_wave_cursor_base), decltype(is_linear1_phase), decltype(l1_tma_pending), decltype(l1_token_buffer), decltype(l1_topk_weights_buffer), decltype(l1_weights_sf), decltype(l2_sf_buffer), decltype(l2_weights_sf), decltype(lane_idx), decltype(local_expert_idx), decltype(m_block_idx), decltype(math_scat_phase), decltype(math_tail_pipe_idx), decltype(n_block_idx), decltype(num_k_blocks), decltype(phase), decltype(pool_block_idx), decltype(r_0), decltype(r_1), decltype(row_idx), decltype(scat_ever_used), decltype(scat_free_bar), decltype(scat_meta_ptr), decltype(scat_ready_bar), decltype(scat_slot_free), decltype(sm_idx), decltype(smem_a), decltype(smem_a_tail), decltype(smem_b), decltype(smem_cd_base), decltype(smem_cd_l1), decltype(smem_cd_l2), decltype(smem_cd_swap_l1_fp32), decltype(smem_cd_swap_l1_fp8), decltype(smem_expert_cache), decltype(smem_scat_l2), decltype(smem_sfa), decltype(smem_sfa_tail), decltype(stage_idx), decltype(sym_buffer), decltype(tensor_map_l1_output), decltype(valid_m), decltype(warp_idx_in_wg), decltype(workspace)>(advance_pipeline, arrive_empty_barrier, arrive_tail_empty_barrier, col_idx, combine_token_buffer, epilogue_thread_idx, epilogue_warp_idx, epilogue_wg_idx, full_barriers, get_scat_l2_elem_idx, hbm_chunk_count_base, hbm_chunks_done_base, hbm_enqueue_descriptor, hbm_max_chunks, hbm_scatter_slot_idx, hbm_stage_base, interleave_l1_done_base, interleave_ready_mb_queue, interleave_wave_cursor_base, is_linear1_phase, l1_tma_pending, l1_token_buffer, l1_topk_weights_buffer, l1_weights_sf, l2_sf_buffer, l2_weights_sf, lane_idx, local_expert_idx, m_block_idx, math_scat_phase, math_tail_pipe_idx, n_block_idx, num_k_blocks, phase, pool_block_idx, r_0, r_1, row_idx, scat_ever_used, scat_free_bar, scat_meta_ptr, scat_ready_bar, scat_slot_free, sm_idx, smem_a, smem_a_tail, smem_b, smem_cd_base, smem_cd_l1, smem_cd_l2, smem_cd_swap_l1_fp32, smem_cd_swap_l1_fp8, smem_expert_cache, smem_scat_l2, smem_sfa, smem_sfa_tail, stage_idx, sym_buffer, tensor_map_l1_output, valid_m, warp_idx_in_wg, workspace);
        });

        if constexpr (kWeaveSm90DeferL1Tma) {
            if (l1_tma_pending) {
                if (epilogue_warp_idx == 0 and cute::elect_one_sync())
                    ptx::tma_store_wait<0>();
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                l1_tma_pending = false;
            }
        }

        if constexpr (!MegaMoEPhase::runs_linear2) {
            SM90_MOE_PROF_MATH_CLOSE(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
            return;
        }

        if constexpr (kHbmScatQueueActive) {
            // Every epilogue warpgroup has published its staging chunks. Signal
            // the throttled drainer; under chunked combine sync we skip the
            // rendezvous and stream Combine concurrently with tail Scatter.
            ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
            if (epilogue_thread_idx == 0u) {
                asm volatile("fence.acq_rel.gpu;" ::: "memory");
                ptx::red_add_rel(hbm_epilogue_done, 1u);
            }
            if constexpr (not kCombineSyncChunkActive) {
                ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads,
                                    kDispatchWithEpilogueBarrierIdx);
            }
        } else if constexpr (kScatDispActive) {
            if (not scat_slot_free) {
                sm90_fp8_mega_moe_scat_bar_wait(scat_free_bar, math_scat_phase);
                scat_slot_free = true;
            }
            if (epilogue_warp_idx == 0 and lane_idx == 0) {
                ptx::st_shared(scat_meta_ptr, 0u, 0u, 0u, 1u);
            }
            __syncwarp();
            if (lane_idx == 0) {
                sm90_fp8_mega_moe_scat_bar_arrive(scat_ready_bar);
            }
            ptx::sync_unaligned(kScatHandoffSyncThreads, kDispatchWithEpilogueBarrierIdx);
        }
        } // end kRoleMode != 3 (GEMM + Epilogue/Scatter)
        if constexpr (!MegaMoEPhase::runs_linear2 or kRoleMode == 2) {
            return;
        }

        weave_sm90_gemm_combine_tail<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(await_policy_epoch), decltype(combine_barriers), decltype(combine_token_buffer), decltype(epilogue_thread_idx), decltype(epilogue_warp_idx), decltype(epilogue_wg_idx), decltype(input_topk_idx_buffer), decltype(lane_idx), decltype(num_tokens), decltype(run_all_idle_reg_combine), decltype(run_stream_smem_tail_combine), decltype(scat_meta_ptr), decltype(sm_idx), decltype(stream_reduce_token_range), decltype(sym_buffer), decltype(warp_idx_in_wg), decltype(weave_control), decltype(workspace), decltype(y)>(await_policy_epoch, combine_barriers, combine_token_buffer, epilogue_thread_idx, epilogue_warp_idx, epilogue_wg_idx, input_topk_idx_buffer, lane_idx, num_tokens, run_all_idle_reg_combine, run_stream_smem_tail_combine, scat_meta_ptr, sm_idx, stream_reduce_token_range, sym_buffer, warp_idx_in_wg, weave_control, workspace, y);
    }
    } // end kRoleMode == 0/2/3
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only supports sm_90");
#endif
    }
};
