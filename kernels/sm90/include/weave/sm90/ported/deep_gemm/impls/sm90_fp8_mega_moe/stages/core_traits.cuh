#pragma once
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/core_traits_base.cuh>

// SM90 MegaMoE compile-time prologue: shape constants, policy selection,
// SMEM budget and launchability checks.  Moved verbatim out of
// SM90MegaMoECoreRunner::run; every member is compile-time so the emitted
// SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS>
struct WeaveSM90CoreTraits
    : WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS> {
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::Barrier;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::L1_SHAPE_N;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::L1_SHAPE_K;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::L2_SHAPE_N;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::L2_SHAPE_K;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumDispatchWarps;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumMMANonEpilogueWarps;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumEpilogueWarps;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumEpilogueWarpgroups;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumTokensPerWarp;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumExpertsPerRank;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kPoolBlockM;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kL1CountBlockM;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::fp8_token_layout;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::fp8_intermediate_token_layout;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::fp8_sf_layout;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::fp8_intermediate_sf_layout;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::input_topk_idx_layout;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::input_topk_weights_layout;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::l1_topk_weights_layout;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kCombineElementBytes;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::combine_token_layout;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::a_dtype_t;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::b_dtype_t;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWarpgroupLayout;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kSplitNWarpgroups;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWarpgroupSplitM;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWarpgroupSplitN;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::WG_BLOCK_M;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::WG_BLOCK_N;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::L1_OUT_BLOCK_N;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::WG_L1_OUT_BLOCK_N;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kSwapABActive;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kSwapABTokenChunks;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90InterleaveMode;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90KbDepInterleave;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kInterleaveReq;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90ScatterRoleDispReq;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::ScatterPol;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::DispatchSmPol;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::ScatterSmPol;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::CombineSyncPol;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kHbmScatQueueReq;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kScatterOwnerComm;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90ScatterRoleDisp;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kScatDispActive;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kHbmScatQueueActive;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kCombineSyncChunkActive;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kSmemStreamCombineActive;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kScatStagingInDispatch;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumReduceWarps;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kReqScatWarps;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kStreamGapReduce;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumScatWarps;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kScatHandoffSyncThreads;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kTotalStreamWarps;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kCombineSyncChunk;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kScatterActiveSms;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kDispatchActiveSms;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kDirectL2Scatter;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kBF16ScaledAccum;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::L1WGMMA;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::LOAD_BLOCK_M;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::LOAD_BLOCK_N;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kSwizzleAMode;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kSwizzleBMode;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kGranK;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kL2ActsSFGranK;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kTMATileK;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumTMATilesPerStage;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kTMATileN;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumTMANTilesPerStage;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kSharedMemoryAlignment;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_EXPERT_COUNT_SIZE;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_SEND_BUFFER_SIZE;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_A_SIZE_PER_STAGE;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_B_SIZE_PER_STAGE;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kL2SFAHalfStride;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumL2SFAKGroups;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_SFA_SIZE_PER_STAGE;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90FastSwapL2;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_DISPATCH_BASE_SIZE;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kL2SmemStrideN;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_CD_L1_SIZE;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kScatL2RawBytes;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_DISPATCH_TOTAL_SIZE;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kFullL2SmemStaging;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_CD_L2_SIZE;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_CD_SWAP_L1_FP32_SIZE;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_CD_SWAP_L1_FP8_SIZE;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_CD_SWAP_L1_SIZE;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_CD_OUTPUT_BASE_SIZE;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_CD_OUTPUT_WITH_SWAP_SIZE;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_CD_OUTPUT_SIZE;
    using WeaveSM90CoreTraitsBase<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_CD_SIZE;
#if defined(SM90_MOE_COMPACT_NOTIFY) && SM90_MOE_COMPACT_NOTIFY
    static constexpr bool kWeaveSm90CompactNotify = true;
#else
    static constexpr bool kWeaveSm90CompactNotify = false;
#endif
#if defined(SM90_MOE_HOT_COLD_L1) && (SM90_MOE_HOT_COLD_L1 > 0)
    static constexpr int kWeaveSm90HotColdMode = SM90_MOE_HOT_COLD_L1;
#else
    static constexpr int kWeaveSm90HotColdMode = 0;
#endif
    // Warp-local bitonic permutation: one warp holds kNumExpertsPerRank keys in
    // registers, kWeaveSm90HotColdKeys of them per lane, laid out contiguously per lane
    // so a compare distance below kWeaveSm90HotColdKeys stays inside the lane.
    static constexpr uint32_t kWeaveSm90HotColdKeys =
        kNumExpertsPerRank >= 32u ? (kNumExpertsPerRank / 32u) : 1u;
    static constexpr bool kWeaveSm90HotColdSortable =
        (kNumExpertsPerRank == 32u * kWeaveSm90HotColdKeys) and
        (kWeaveSm90HotColdKeys == 1u or kWeaveSm90HotColdKeys == 2u or kWeaveSm90HotColdKeys == 4u) and
        ((kNumExpertsPerRank & (kNumExpertsPerRank - 1u)) == 0u);
    static constexpr bool kWeaveSm90HotColdActive = (kWeaveSm90HotColdMode > 0) and kWeaveSm90HotColdSortable;
#if defined(SM90_MOE_ALL_IDLE_COMB) && SM90_MOE_ALL_IDLE_COMB
    static constexpr bool kWeaveSm90AllIdleCombReq = true;
#else
    static constexpr bool kWeaveSm90AllIdleCombReq = false;
#endif
#if (defined(SM90_MOE_DYN_SCHED) && SM90_MOE_DYN_SCHED) || (defined(SM90_MOE_INTERLEAVE_L1_L2) && (SM90_MOE_INTERLEAVE_L1_L2 > 0)) || (defined(SM90_MOE_HOT_COLD_L1) && (SM90_MOE_HOT_COLD_L1 > 0))
    static constexpr bool kWeaveSm90DynSched = true;
#else
    static constexpr bool kWeaveSm90DynSched = false;
#endif
    static constexpr bool kWeaveSm90InterleaveActive =
        (kWeaveSm90InterleaveMode > 0) and MegaMoEPhase::is_fused and kWeaveSm90DynSched;
    // The fused kernel has exactly ONE L1/L2 execution path: the barrier-free
    // K-block-bitmap interleave (modes 5/6/7).  There is no "all L1 ->
    // all-SM grid barrier -> all L2" fallback; the host always emits
    // WEAVE_INTERLEAVE_L1_L2 for a fused launch.
    DG_STATIC_ASSERT(not MegaMoEPhase::is_fused or (kWeaveSm90InterleaveActive and kWeaveSm90KbDepInterleave),
                     "Fused SM90 MegaMoE requires the barrier-free L1<->L2 interleave "
                     "(WEAVE_INTERLEAVE_L1_L2 = 5/6/7 + WEAVE_DYN_SCHED)");
#if defined(SM90_MOE_CACHE_RANK_COUNTS) && SM90_MOE_CACHE_RANK_COUNTS
    static constexpr bool kWeaveSm90CacheRankCountsReq = true;
#else
    static constexpr bool kWeaveSm90CacheRankCountsReq = false;
#endif
    static constexpr bool kWeaveSm90CacheRankCountsSmem =
        kWeaveSm90CacheRankCountsReq and MegaMoEPhase::runs_linear1;
    static constexpr bool kWeaveSm90CacheRankCounts =
        kWeaveSm90CacheRankCountsSmem and (kNumMaxTokensPerRank <= 65535u);
    static constexpr bool kWeaveSm90UseExpertCache =
        kWeaveSm90CompactNotify or kWeaveSm90DynSched or kWeaveSm90CacheRankCountsSmem;
#if defined(SM90_MOE_ADAPT_BM) && SM90_MOE_ADAPT_BM
    static constexpr bool kWeaveSm90AdaptBmReq = true;
#else
    static constexpr bool kWeaveSm90AdaptBmReq = false;
#endif
    static constexpr bool kWeaveSm90AdaptBm =
        kWeaveSm90AdaptBmReq and kSwapABActive and (BLOCK_M == 64u) and kSplitNWarpgroups and kWeaveSm90UseExpertCache;
    // v10: under hot/cold the GEMM consumes experts in exec_expert[] order, so the
    // Dispatch pull (and the all-warp head) must walk the SAME order, otherwise the
    // first (hottest) GEMM tiles wait for tokens that are pulled last (measured
    // +300 us at S=1024 with the raw-order pull).  Pool slots are per expert
    // (pool_block_offset[e], adaptive BM), so only the visit order changes.
    static constexpr bool kPullExecOrder = kWeaveSm90HotColdActive and kWeaveSm90AdaptBm;
#if defined(SM90_MOE_FAST_CLEAN) && SM90_MOE_FAST_CLEAN
    static constexpr bool kWeaveSm90FastClean = true;
#else
    static constexpr bool kWeaveSm90FastClean = false;
#endif
#if defined(SM90_MOE_STATIC_STRIDE) && SM90_MOE_STATIC_STRIDE
    static constexpr bool kWeaveSm90StaticStride = true;
#else
    static constexpr bool kWeaveSm90StaticStride = false;
#endif
#if defined(SM90_MOE_MCAST) && (SM90_MOE_MCAST == 2)
    static constexpr uint32_t kWeaveSm90Mcast =
        (MegaMoEPhase::is_fused and kWeaveSm90DynSched and (kNumSMs % 2u == 0u) and
         ((L1_SHAPE_N / BLOCK_N) % 2u == 0u) and ((L2_SHAPE_N / BLOCK_N) % 2u == 0u)) ? 2u : 1u;
#else
    static constexpr uint32_t kWeaveSm90Mcast = 1u;
#endif

#if defined(SM90_MOE_PIPE_WGMMA) && SM90_MOE_PIPE_WGMMA
    static constexpr bool kWeaveSm90PipeWgmma = true;
#else
    static constexpr bool kWeaveSm90PipeWgmma = false;
#endif
    static constexpr bool kHybridTailEligible =
        (not kSwapABActive) and (BLOCK_M == 64u) and (BLOCK_K == 128u) and
        (WG_BLOCK_M == 64u) and (WG_BLOCK_N == 128u) and kSplitNWarpgroups;
#if defined(SM90_MOE_HYBRID_TAIL) && (SM90_MOE_HYBRID_TAIL > 0)
    static constexpr uint32_t kHybridTailMax =
        kHybridTailEligible ? static_cast<uint32_t>(SM90_MOE_HYBRID_TAIL) : 0u;
#else
    static constexpr uint32_t kHybridTailMax = 0u;
#endif
#if defined(SM90_MOE_TAIL_FUSE_MAX) && (SM90_MOE_TAIL_FUSE_MAX > 0)
    static constexpr uint32_t kTailFuseMax =
        (kHybridTailEligible and kWeaveSm90UseExpertCache and (kWeaveSm90Mcast == 1u))
            ? static_cast<uint32_t>(SM90_MOE_TAIL_FUSE_MAX) : 0u;
#else
    static constexpr uint32_t kTailFuseMax = 0u;
#endif
#if defined(SM90_MOE_FP32_PIPE) && (SM90_MOE_FP32_PIPE > 0)
    static constexpr int kWeaveSm90Fp32Pipe =
        (kHybridTailEligible and not kBF16ScaledAccum) ? SM90_MOE_FP32_PIPE : 0;
#else
    static constexpr int kWeaveSm90Fp32Pipe = 0;
#endif
#if defined(SM90_MOE_DEFER_L1_TMA) && SM90_MOE_DEFER_L1_TMA
    static constexpr bool kWeaveSm90DeferL1Tma =
        (not MegaMoEPhase::is_fused) and MegaMoEPhase::runs_linear1 and kSplitNWarpgroups and not kSwapABActive;
#else
    static constexpr bool kWeaveSm90DeferL1Tma = false;
#endif
    static constexpr uint32_t SMEM_TAIL_A_SIZE =
        (kTailFuseMax > 0u) ? (2u * SMEM_A_SIZE_PER_STAGE) : 0u;
    static constexpr uint32_t kTailSFAHalfStride = kL2SFAHalfStride;
    static constexpr uint32_t SMEM_TAIL_SFA_SIZE =
        (kTailFuseMax > 0u) ? (2u * SMEM_SFA_SIZE_PER_STAGE) : 0u;
#if defined(SM90_MOE_SWAP_PIPE) && SM90_MOE_SWAP_PIPE
    static constexpr bool kWeaveSm90SwapPipe = true;
#else
    static constexpr bool kWeaveSm90SwapPipe = false;
#endif
#if defined(SM90_MOE_DEDUP_DISP) && SM90_MOE_DEDUP_DISP
    static constexpr bool kWeaveSm90DedupDispReq = true;
#else
    static constexpr bool kWeaveSm90DedupDispReq = false;
#endif
    static constexpr bool kWeaveSm90DedupDisp =
        kWeaveSm90DedupDispReq and ((3u * (kNumMaxPoolTokens / 8u)) >= kNumRanks * kNumMaxTokensPerRank);
    static constexpr uint32_t kRegPullBytes = static_cast<uint32_t>(WEAVE_REG_PULL_BYTES);
    DG_STATIC_ASSERT(kRegPullBytes == 0u or kRegPullBytes == 1024u or kRegPullBytes == 2048u or kRegPullBytes == 4096u,
                     "WEAVE_REG_PULL_BYTES must be 0, 1024, 2048 or 4096");
    static constexpr uint32_t kRegPullVecsPerLane = kRegPullBytes == 0u ? 1u : kRegPullBytes / (32u * 16u);
    static constexpr uint32_t kRegPullChunkVecs = 32u * kRegPullVecsPerLane;
    static constexpr uint32_t kRegPullTokenVecs = kHidden / 16u;
    DG_STATIC_ASSERT(kHidden % 16u == 0u, "Register-direct pull moves whole uint4 vectors");
#if (defined(SM90_MOE_FAST_PULL) && SM90_MOE_FAST_PULL) || (defined(SM90_MOE_DEDUP_DISP) && SM90_MOE_DEDUP_DISP)
    static constexpr bool kWeaveSm90FastPull = (kNumRanks >= 2u);
#else
    static constexpr bool kWeaveSm90FastPull = false;
#endif
#if defined(SM90_MOE_DEDUP_SCAT) && SM90_MOE_DEDUP_SCAT
    static constexpr bool kWeaveSm90DedupScatReq = true;
#else
    static constexpr bool kWeaveSm90DedupScatReq = kHbmScatQueueReq;
#endif
    static constexpr bool kDedupScatActive =
        kHbmScatQueueActive or
        ((not kWeaveSm90InterleaveActive) and (not kWeaveSm90ScatterRoleDisp) and
         kWeaveSm90DedupScatReq and (not kDirectL2Scatter) and
         (kNumMaxPoolTokens >= 2u * kNumRanks * kNumMaxTokensPerRank) and
         ((L2_SHAPE_N / WG_BLOCK_N) <= kNumExpertsPerRank * 6u));
#if defined(SM90_MOE_D_MASK_MODE) && SM90_MOE_D_MASK_MODE
    static constexpr int kWeaveSm90DMaskMode = SM90_MOE_D_MASK_MODE;
#else
    static constexpr int kWeaveSm90DMaskMode = 0;
#endif
    DG_STATIC_ASSERT(kWeaveSm90DMaskMode >= 0 and kWeaveSm90DMaskMode <= 5,
                     "Invalid SM90_MOE_D_MASK_MODE (expected 0..5)");
    static constexpr bool kWeaveSm90HeteroD8D4 =
        (kWeaveSm90DMaskMode > 0) and
        (kNumDispatchWarps == 2u or kNumDispatchWarps == 6u or kNumDispatchWarps == 8u) and
        MegaMoEPhase::runs_linear1;
    // Zero-grid_sync Notify -> Pull handoff on the fused compact-notify engine:
    // per-expert local SM completion counters + per-expert cross-rank readiness
    // (high 32 bits of expert_recv_count_sum == kNumRanks) replace the Notify
    // grid_sync and the before-dispatch-pull NVLink barrier.
    static constexpr bool kGridFreeNotify =
        MegaMoEPhase::is_fused and kWeaveSm90CompactNotify and kWeaveSm90UseExpertCache and
        (not kWeaveSm90HeteroD8D4) and (not kCombineSyncChunkActive);
    static constexpr uint32_t kNumCTAWarpsHead =
        (kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads) / 32u;
    static constexpr uint32_t kHeadSlots = kDispatchActiveSms * kNumCTAWarpsHead - 1u;
    static constexpr uint32_t kHeadEPL = (kNumExpertsPerRank + 31u) / 32u;
    static constexpr uint32_t kVHeadKnob =
        (static_cast<uint32_t>(WEAVE_V_HEAD) == 0xffffffffu) ? 0u : static_cast<uint32_t>(WEAVE_V_HEAD);
    static constexpr bool kAllWarpHead =
        MegaMoEPhase::is_fused and MegaMoEPhase::runs_linear1 and kWeaveSm90UseExpertCache and
        (kNumNonEpilogueThreads == 64u) and (kNumEpilogueThreads % 128u == 0u) and kWeaveSm90FastPull and kWeaveSm90CacheRankCounts and
        (not kWeaveSm90HeteroD8D4) and (WEAVE_SM0_STREAM_SCHED == 0) and
        (kDispatchActiveSms > 0u and kDispatchActiveSms <= kNumSMs) and
        (WEAVE_HEAD_PULL_CHUNK == 0) and (kHeadEPL <= 8u) and (kNumRanks <= 32u) and
        (kHidden % (32u * 16u) == 0u) and (kHidden / 128u) % 4u == 0u and (kHidden / 128u) / 4u <= 32u;
    static constexpr uint32_t kHeadQuota = kVHeadKnob > 0u ? kVHeadKnob : (kHeadSlots + 1u) / 2u;
    static constexpr bool kNeedCta0Policy =
        (not kAllWarpHead) or (kNumReduceWarps > 0u and not kSmemStreamCombineActive) or kCombineSyncChunkActive;
#if defined(SM90_MOE_REG_COMB) && SM90_MOE_REG_COMB
    static constexpr int kWeaveSm90RegCombMode = SM90_MOE_REG_COMB;
#else
    static constexpr int kWeaveSm90RegCombMode = 0;
#endif
    static constexpr bool kWeaveSm90RegComb = kWeaveSm90RegCombMode > 0;
#if (defined(SM90_MOE_FAST_COMB) && SM90_MOE_FAST_COMB) || (defined(SM90_MOE_REG_COMB) && SM90_MOE_REG_COMB)
    static constexpr bool kWeaveSm90FastComb = true;
#else
    static constexpr bool kWeaveSm90FastComb = false;
#endif
#if defined(SM90_MOE_FAST_SWAP_EPI) && SM90_MOE_FAST_SWAP_EPI
    static constexpr bool kWeaveSm90FastSwapEpi = true;
#else
    static constexpr bool kWeaveSm90FastSwapEpi = false;
#endif
#if defined(SM90_MOE_SWIZZLE_TILES) && SM90_MOE_SWIZZLE_TILES
    static constexpr bool kWeaveSm90SwizzleTiles = true;
#else
    static constexpr bool kWeaveSm90SwizzleTiles = false;
#endif
#if defined(SM90_MOE_GROUP_M)
    static constexpr uint32_t kWeaveSm90GroupMDefault = static_cast<uint32_t>(SM90_MOE_GROUP_M);
#else
    static constexpr uint32_t kWeaveSm90GroupMDefault = 4u;
#endif
#if defined(SM90_MOE_L1_GROUP_M)
    static constexpr uint32_t kWeaveSm90L1GroupM = static_cast<uint32_t>(SM90_MOE_L1_GROUP_M);
#else
    static constexpr uint32_t kWeaveSm90L1GroupM = kWeaveSm90SwizzleTiles ? kWeaveSm90GroupMDefault : 0u;
#endif
#if defined(SM90_MOE_L2_GROUP_M)
    static constexpr uint32_t kWeaveSm90L2GroupM = static_cast<uint32_t>(SM90_MOE_L2_GROUP_M);
#else
    static constexpr uint32_t kWeaveSm90L2GroupM = kWeaveSm90SwizzleTiles ? kWeaveSm90GroupMDefault : 0u;
#endif

    static constexpr bool kWeaveSm90AllIdleCombActive =
        kWeaveSm90AllIdleCombReq and MegaMoEPhase::is_fused and kWeaveSm90FastComb and kWeaveSm90RegComb and
        (not kCombineSyncChunkActive) and (not kSmemStreamCombineActive) and
        (not kHbmScatQueueActive) and ((kHidden % 512u) == 0u);
    static constexpr uint32_t kExpertCacheBaseBytes =
        (7u * kNumExpertsPerRank + 19u) * static_cast<uint32_t>(sizeof(uint32_t));
    static constexpr uint32_t kNumExpertWaves =
        math::constexpr_ceil_div(kNumExpertsPerRank, kNumExpertsPerWave);
    // Verified ring-reuse knob: 0 keeps the pool-derived ring, N must match it.
    static constexpr uint32_t kNumRingBlocks = kNumMaxPoolTokens / BLOCK_M;
    DG_STATIC_ASSERT(WEAVE_RING_BLOCKS == 0 or WEAVE_RING_BLOCKS == kNumRingBlocks,
                     "WEAVE_RING_BLOCKS must match the allocated pool ring");
    static constexpr bool kEarlyStreamReduceActive = WEAVE_EARLY_STREAM_REDUCE != 0;

    static constexpr uint32_t kInterleaveDoneCapWords =
        (kWeaveSm90InterleaveMode == 3 or (kWeaveSm90KbDepInterleave and (2u * L1_OUT_BLOCK_N == BLOCK_K)))
            ? (kNumMaxPoolTokens / BLOCK_M)
            : (kWeaveSm90KbDepInterleave ? 0u : (kNumExpertsPerRank + kNumExpertWaves));
    DG_STATIC_ASSERT((not kWeaveSm90InterleaveActive) or
                     ((kWeaveSm90DedupDisp ? (kNumRanks * kNumMaxTokensPerRank) : 0u) +
                      kInterleaveDoneCapWords + (kNumMaxPoolTokens / BLOCK_M) <=
                      3u * (kNumMaxPoolTokens / 8u)),
                     "Interleave L1/L2 counters + ready queue must fit inside Workspace ring count buffers");
    static constexpr uint32_t kExpertCacheRankBytes = kWeaveSm90CacheRankCountsSmem
        ? (kNumExpertsPerRank * kNumRanks * static_cast<uint32_t>(sizeof(uint16_t)))
        : 0u;
    static constexpr uint32_t SMEM_EXPERT_CACHE_SIZE = kWeaveSm90UseExpertCache
        ? math::constexpr_align<uint32_t>(kExpertCacheBaseBytes + kExpertCacheRankBytes, 128u)
        : 0u;
    static constexpr uint32_t kDedupFifoCap = 16u;
    static constexpr uint32_t SMEM_DEDUP_FIFO_SIZE = (kWeaveSm90DedupDispReq and MegaMoEPhase::runs_linear1)
        ? kNumDispatchWarps * kDedupFifoCap * static_cast<uint32_t>(sizeof(WeaveSm90DedupDeferredEntry))
        : 0u;

    DG_STATIC_ASSERT(!kScatDispActive or (SMEM_DISPATCH_TOTAL_SIZE + SMEM_CD_SIZE >= kScatL2RawBytes),
                     "Dispatch scatter staging region must fit within pre-A shared memory");
    static constexpr uint32_t SMEM_BEFORE_BARRIER_SIZE =
        SMEM_DISPATCH_TOTAL_SIZE + SMEM_CD_SIZE +
        kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE);

    static constexpr uint32_t kCombineInputHiddenBytes = kHidden * kCombineElementBytes;
    static constexpr uint32_t kCombineOutputHiddenBytes = kHidden * sizeof(nv_bfloat16);
    static constexpr uint32_t kCombineNumChunks = layout::get_sm90_moe_combine_num_chunks(
        kHidden, kNumEpilogueWarps, SMEM_BEFORE_BARRIER_SIZE,
        kCombineElementBytes, sizeof(nv_bfloat16));
    static constexpr uint32_t kCombineChunkElems = kHidden / kCombineNumChunks;
    static constexpr uint32_t kCombineInputChunkBytes =
        kCombineInputHiddenBytes / kCombineNumChunks;
    static constexpr uint32_t kCombineOutputChunkBytes =
        kCombineOutputHiddenBytes / kCombineNumChunks;
    static constexpr uint32_t SMEM_COMBINE_ALIAS_SIZE = MegaMoEPhase::runs_linear2
        ? kNumEpilogueWarps *
            (2 * kCombineInputChunkBytes + kCombineOutputChunkBytes) : 0u;
    DG_STATIC_ASSERT(kHidden % kCombineNumChunks == 0, "Hidden must be divisible by number of combine chunks");
    DG_STATIC_ASSERT(layout::is_sm90_moe_combine_vectorization_legal(
                         kHidden, kNumEpilogueWarps, SMEM_BEFORE_BARRIER_SIZE,
                         kCombineElementBytes, sizeof(nv_bfloat16)),
                     "Hidden is incompatible with the combine vectorization");
    DG_STATIC_ASSERT(SMEM_COMBINE_ALIAS_SIZE <= SMEM_BEFORE_BARRIER_SIZE,
                     "Combine SMEM alias exceeds the pre-barrier scratch region");

    // SMEM pointers


    // CD output is shared by L1 and L2; reinterpret-cast as needed.

    using ExpertCacheT = WeaveSm90ExpertCache<kNumExpertsPerRank, kNumRanks, kWeaveSm90CacheRankCountsSmem>;
    DG_STATIC_ASSERT((not kWeaveSm90UseExpertCache) or (sizeof(ExpertCacheT) <= SMEM_EXPERT_CACHE_SIZE),
                     "SMEM_EXPERT_CACHE_SIZE must cover WeaveSm90ExpertCache");
    // Barriers live after the activation-SF stages (+ optional expert cache & dedup FIFO).
    static constexpr uint32_t kDynBarrierOffset = kNumDispatchWarps + kNumStages * 2 + kNumEpilogueWarps * 2;
    static constexpr uint32_t kTailBarrierOffset = kDynBarrierOffset + (kWeaveSm90DynSched ? 16u : 0u);
    static constexpr uint32_t kScatBarrierOffset = kTailBarrierOffset + (kTailFuseMax > 0u ? 2u : 0u);
    DG_STATIC_ASSERT(!kScatDispActive or ((kScatBarrierOffset + 2u) % 2u == 0u),
                     "scat_meta_ptr must be 16-byte aligned");
    // Launchability ceiling: the host picks num_stages against the same budget,
    // but the dispatch scratch grows with the dispatch warp count (the streaming
    // Reduce warps are carved out of it), so pin the total here as well.
    static constexpr uint32_t kNumSmemBarriers =
        kScatBarrierOffset + (kScatDispActive ? 2u : 0u);
    static constexpr uint32_t SMEM_TOTAL_SIZE =
        SMEM_DISPATCH_TOTAL_SIZE + SMEM_CD_SIZE +
        kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE + SMEM_SFA_SIZE_PER_STAGE) +
        SMEM_TAIL_A_SIZE + SMEM_TAIL_SFA_SIZE +
        SMEM_EXPERT_CACHE_SIZE + SMEM_DEDUP_FIFO_SIZE +
        kNumSmemBarriers * static_cast<uint32_t>(sizeof(Barrier)) +
        (kScatDispActive ? static_cast<uint32_t>(sizeof(uint4)) : 0u);
    DG_STATIC_ASSERT(SMEM_TOTAL_SIZE <= 232448u,
                     "SM90 fused MegaMoE shared memory exceeds the 227 KB per-CTA launch cap");
    // Comm-owned L2 scatter staging: always the CTA-private dispatch scratch at
    // smem_buffer[0] (disjoint from smem_cd_base on the fused engine).

    // Initialization

    // Scheduler (cluster=1)

    // Pipeline state shared by TMA loaders and math warpgroups
};

