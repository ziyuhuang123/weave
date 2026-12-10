#pragma once
#include <weave/sm90/ported/deep_gemm/impls/sm90_fp8_mega_moe/stages/core_traits.cuh>

// SM90 MegaMoE compile-time barrier indices, register budget, streaming
// Combine and scatter knobs.  Moved verbatim out of run(); compile-time only.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS>
struct WeaveSM90CoreTraitsExt
    : WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS> {
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::Barrier;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::L1_SHAPE_N;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::L1_SHAPE_K;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::L2_SHAPE_N;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::L2_SHAPE_K;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumDispatchWarps;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumMMANonEpilogueWarps;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumEpilogueWarps;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumEpilogueWarpgroups;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumTokensPerWarp;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumExpertsPerRank;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kPoolBlockM;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kL1CountBlockM;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::fp8_token_layout;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::fp8_intermediate_token_layout;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::fp8_sf_layout;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::fp8_intermediate_sf_layout;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::input_topk_idx_layout;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::input_topk_weights_layout;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::l1_topk_weights_layout;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kCombineElementBytes;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::combine_token_layout;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::a_dtype_t;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::b_dtype_t;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWarpgroupLayout;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kSplitNWarpgroups;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWarpgroupSplitM;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWarpgroupSplitN;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::WG_BLOCK_M;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::WG_BLOCK_N;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::L1_OUT_BLOCK_N;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::WG_L1_OUT_BLOCK_N;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kSwapABActive;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kSwapABTokenChunks;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90InterleaveMode;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90KbDepInterleave;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kInterleaveReq;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90ScatterRoleDispReq;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::ScatterPol;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::DispatchSmPol;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::ScatterSmPol;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::CombineSyncPol;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kHbmScatQueueReq;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kScatterOwnerComm;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90ScatterRoleDisp;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kScatDispActive;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kHbmScatQueueActive;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kCombineSyncChunkActive;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kSmemStreamCombineActive;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kScatStagingInDispatch;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumReduceWarps;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kReqScatWarps;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kStreamGapReduce;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumScatWarps;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kScatHandoffSyncThreads;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kTotalStreamWarps;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kCombineSyncChunk;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kScatterActiveSms;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kDispatchActiveSms;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kDirectL2Scatter;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kBF16ScaledAccum;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::L1WGMMA;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::LOAD_BLOCK_M;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::LOAD_BLOCK_N;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kSwizzleAMode;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kSwizzleBMode;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kGranK;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kL2ActsSFGranK;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kTMATileK;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumTMATilesPerStage;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kTMATileN;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumTMANTilesPerStage;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kSharedMemoryAlignment;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_EXPERT_COUNT_SIZE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_SEND_BUFFER_SIZE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_A_SIZE_PER_STAGE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_B_SIZE_PER_STAGE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kL2SFAHalfStride;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumL2SFAKGroups;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_SFA_SIZE_PER_STAGE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90FastSwapL2;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_DISPATCH_BASE_SIZE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kL2SmemStrideN;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_CD_L1_SIZE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kScatL2RawBytes;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_DISPATCH_TOTAL_SIZE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kFullL2SmemStaging;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_CD_L2_SIZE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_CD_SWAP_L1_FP32_SIZE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_CD_SWAP_L1_FP8_SIZE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_CD_SWAP_L1_SIZE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_CD_OUTPUT_BASE_SIZE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_CD_OUTPUT_WITH_SWAP_SIZE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_CD_OUTPUT_SIZE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_CD_SIZE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90CompactNotify;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90HotColdMode;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90HotColdKeys;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90HotColdSortable;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90HotColdActive;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90AllIdleCombReq;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90DynSched;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90InterleaveActive;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90CacheRankCountsReq;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90CacheRankCountsSmem;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90CacheRankCounts;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90UseExpertCache;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90AdaptBmReq;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90AdaptBm;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kPullExecOrder;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90FastClean;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90StaticStride;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90Mcast;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90PipeWgmma;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kHybridTailEligible;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kHybridTailMax;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kTailFuseMax;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90Fp32Pipe;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90DeferL1Tma;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_TAIL_A_SIZE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kTailSFAHalfStride;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_TAIL_SFA_SIZE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90SwapPipe;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90DedupDispReq;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90DedupDisp;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kRegPullBytes;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kRegPullVecsPerLane;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kRegPullChunkVecs;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kRegPullTokenVecs;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90FastPull;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90DedupScatReq;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kDedupScatActive;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90DMaskMode;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90HeteroD8D4;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kGridFreeNotify;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumCTAWarpsHead;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kHeadSlots;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kHeadEPL;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kVHeadKnob;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kAllWarpHead;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kHeadQuota;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNeedCta0Policy;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90RegCombMode;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90RegComb;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90FastComb;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90FastSwapEpi;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90SwizzleTiles;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90GroupMDefault;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90L1GroupM;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90L2GroupM;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kWeaveSm90AllIdleCombActive;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kExpertCacheBaseBytes;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumExpertWaves;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumRingBlocks;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kEarlyStreamReduceActive;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kInterleaveDoneCapWords;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kExpertCacheRankBytes;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_EXPERT_CACHE_SIZE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kDedupFifoCap;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_DEDUP_FIFO_SIZE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_BEFORE_BARRIER_SIZE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kCombineInputHiddenBytes;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kCombineOutputHiddenBytes;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kCombineNumChunks;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kCombineChunkElems;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kCombineInputChunkBytes;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kCombineOutputChunkBytes;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_COMBINE_ALIAS_SIZE;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::ExpertCacheT;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kDynBarrierOffset;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kTailBarrierOffset;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kScatBarrierOffset;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::kNumSmemBarriers;
    using WeaveSM90CoreTraits<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::SMEM_TOTAL_SIZE;

    // Intra-SM barrier indices (mirroring SM100)
    static constexpr uint32_t kDispatchBarrierIdx              = 0;
    static constexpr uint32_t kDispatchWithEpilogueBarrierIdx  = 1;
    static constexpr uint32_t kEpilogueFullBarrierIdx          = 2;
    static constexpr uint32_t kEpilogueWGBarrierStartIdx       = 3;
    // All-warp tail Combine rendezvous (indices 3..6 are the per-WG epilogue
    // barriers, 7 is unused). CTA-local only: on the SMEM streaming engine every
    // warp meets here at the tail entry and exit (no grid / NVLink barrier
    // precedes it), so the ready-gated Combine runs on Dispatch + TMA-A/B + idle
    // frontend + all WGs.
    static constexpr uint32_t kAllWarpCombineBarrierIdx        = 8;

    // Cross-rank NVLink barrier tags
    static constexpr uint32_t kBeforeDispatchPullBarrierTag    = 1;
    static constexpr uint32_t kBeforeCombineReduceBarrierTag   = 2;
    static constexpr uint32_t kAfterWorkspaceCleanBarrierTag   = 3;

    // Register allocations keep each launch within Hopper's quantized CTA launch grant.
    static constexpr uint32_t kNumCTAThreads =
        kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads;
    // Every CTA warp joins the all-idle tail Combine: Dispatch warps first,
    // then the GEMM TMA / idle frontend warps, then all Math/Epilogue warps.
    static constexpr uint32_t kAllCombWarpsPerSM = kNumCTAThreads / 32u;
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
    static constexpr uint32_t kStreamItemCols = BLOCK_N >= 256u ? BLOCK_N : 256u;
    static constexpr uint32_t kStreamTilesPerItem = kStreamItemCols / BLOCK_N;
    static constexpr uint32_t kStreamRowBlocks = kHidden / kStreamItemCols;
    static constexpr uint32_t kStreamSubChunks = kStreamRowBlocks;
    static constexpr uint32_t kStreamVecsPerLane = kStreamItemCols / 256u;
    static constexpr uint32_t kStreamParticipants = kNumSMs * kAllCombWarpsPerSM;
    static constexpr uint32_t kSmemCombChunk = static_cast<uint32_t>(WEAVE_SMEM_COMB_CHUNK);
    // COMBINE_SYNC_CHUNK=0: the documented "global barrier" form -- no middle
    // streaming Reduce; the ready-gated tail reduces every item.
    static constexpr bool kStreamMidOff = kSmemCombChunk == 0u;
    static constexpr bool kStreamColMajor = (kSmemCombChunk != 0u) and (kSmemCombChunk != 0xFFFFFFFFu);
    DG_STATIC_ASSERT((not kStreamColMajor) or kSmemCombChunk <= 128u,
                     "WEAVE_COMBINE_SYNC_CHUNK on the SMEM engine must be <= 128 tokens");
    DG_STATIC_ASSERT((not kSmemStreamCombineActive) or
                     (kHidden % kStreamItemCols == 0u and (BLOCK_N % 256u == 0u or BLOCK_N == 128u) and
                      kStreamRowBlocks > 0u and kStreamRowBlocks <= 32u),
                     "Streaming Combine needs BLOCK_N of 128 or a 256-multiple and <= 32 items per token");
    static constexpr uint32_t kLaunchRegisterGrantUpperBound =
        (65536u / kNumCTAThreads / 8u) * 8u * kNumCTAThreads;
    static constexpr bool kCompactFrontendWarpgroup = (kNumMMANonEpilogueWarps == 2);
    static constexpr bool kSingleFrontendWarpgroup =
        (kNumDispatchThreads == 64 and kNumNonEpilogueThreads == 64);
    static constexpr bool kWeaveSm90BoostFrontendRegs =
        kWeaveSm90UseExpertCache or kWeaveSm90FastPull or kWeaveSm90DedupDisp or
        kWeaveSm90FastSwapEpi or kWeaveSm90FastSwapL2 or kWeaveSm90FastClean or kWeaveSm90RegComb;
    static constexpr bool kWeaveSm90Boost2Wg4W =
        (kNumEpilogueThreads == 256u) and (kNumDispatchWarps == 4u) and
        (kNumNonEpilogueThreads == 128u) and kWeaveSm90BoostFrontendRegs;
    static constexpr bool kWeaveSm90TailFuse24Regs = kWeaveSm90Boost2Wg4W and (kTailFuseMax > 0u) and (kTailFuseMax <= 24u);
    static constexpr bool kWeaveSm90TailFuse32Regs = kWeaveSm90Boost2Wg4W and (kTailFuseMax > 24u);
    static constexpr uint32_t kDefaultDispatchRegisters =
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
    static constexpr uint32_t kNumDispatchRegisters = static_cast<uint32_t>(SM90_MOE_FRONT_REGS);
#else
    static constexpr uint32_t kNumDispatchRegisters = kDefaultDispatchRegisters;
#endif
    static constexpr uint32_t kDefaultNonEpilogueRegisters = kCompactFrontendWarpgroup
        ? kNumDispatchRegisters
        : (kNumEpilogueThreads == 512 ? 24u :
           ((kNumDispatchWarps >= 8u) ? 32u :
            ((kWeaveSm90TailFuse24Regs or kWeaveSm90TailFuse32Regs) ? 40u :
             (kWeaveSm90BoostFrontendRegs ? 32u : 40u))));
#if defined(SM90_MOE_NON_EPI_REGS) && (SM90_MOE_NON_EPI_REGS > 0)
    static constexpr uint32_t kNumNonEpilogueRegisters = kCompactFrontendWarpgroup
        ? kNumDispatchRegisters
        : static_cast<uint32_t>(SM90_MOE_NON_EPI_REGS);
#else
    static constexpr uint32_t kNumNonEpilogueRegisters = kDefaultNonEpilogueRegisters;
#endif
    // v10: WEAVE_REG_BALANCE=1 raises the front-end warps to 40 registers; on the
    // 4-WG (512 math threads) layout 112 math registers would then overflow the
    // launch grant (512*112 + 128*40 > 640*96), so the math WGs step down to the
    // already-supported 104.  Configurations that fit at 112 are unchanged.
    static constexpr bool kMath112Overflows =
        kNumDispatchRegisters * kNumDispatchThreads + kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
        112u * kNumEpilogueThreads > kLaunchRegisterGrantUpperBound;
    static constexpr uint32_t kDefaultEpilogueRegisters =
        kNumEpilogueThreads == 512
            ? ((kNumCTAThreads > 640u or kMath112Overflows) ? 104u : 112u)
            : ((kNumDispatchThreads == 192) ? 192u :
               ((kNumDispatchWarps >= 8u) ? (kWeaveSm90DedupDispReq ? 168u : 176u) :
                (kWeaveSm90TailFuse32Regs ? 216u : 208u)));
#if defined(SM90_MOE_MATH_REGS) && (SM90_MOE_MATH_REGS > 0)
    static constexpr uint32_t kNumEpilogueRegisters = static_cast<uint32_t>(SM90_MOE_MATH_REGS);
#else
    static constexpr uint32_t kNumEpilogueRegisters = kDefaultEpilogueRegisters;
#endif
    DG_STATIC_ASSERT(kNumDispatchRegisters * kNumDispatchThreads +
                     kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
                     kNumEpilogueRegisters * kNumEpilogueThreads <= kLaunchRegisterGrantUpperBound,
                     "Too many registers");

    static constexpr uint32_t kDispatchGridSyncIndex = 0;
    static constexpr uint32_t kEpilogueGridSyncIndex = 1;
    static constexpr uint32_t kPreGemmSyncThreads    = kWeaveSm90UseExpertCache
        ? (kNumDispatchThreads + 64u + kNumEpilogueThreads)
        : (kNumDispatchThreads + kNumEpilogueThreads);

    // One head token, register-direct (kVecs uint4 per lane in flight per round).
    // Identical pool slot, SF layout, metadata and dedup leader protocol as the
    // dispatch-warp fast pull; a dedup follower whose leader is still in flight
    // re-pulls the (bit-identical) row instead of waiting, so no helper ever
    // blocks on another warp.
    static constexpr uint32_t kVecs = 4u;   // uint4 loads in flight per lane per round (register-direct, 16 regs)


    static constexpr bool kSwizzleScatL2 = ((WG_BLOCK_N % 64u) == 0u);

    // ---- Global HBM/L2 dedup scatter staging -------------------------------
    // Each logical (dst_rank, token) owns one full BF16 hidden vector in local
    // HBM.  FC2 epilogues merge duplicate local-expert hits per WG-sized column
    // chunk and the final chunk publishes one descriptor to a global FIFO.
    static constexpr uint32_t kHbmScatterChunks = kHidden / WG_BLOCK_N;
    DG_STATIC_ASSERT(kHidden % WG_BLOCK_N == 0,
                     "Scatter staging expects whole WG column chunks");
    DG_STATIC_ASSERT((WG_BLOCK_N % 16u) == 0u,
                     "Scatter staging expects 16-lane row coverage");
    DG_STATIC_ASSERT(kHbmScatterChunks <= kHidden / 64u,
                     "Scatter chunk counter capacity must cover WG chunks");
    DG_STATIC_ASSERT((not kSmemStreamCombineActive) or
                     (kNumMaxTokensPerRank * kStreamRowBlocks <=
                          kNumRanks * kNumMaxTokensPerRank * (kHidden / 64u) and
                      kNumMaxTokensPerRank <= kNumRanks * kNumMaxTokensPerRank),
                     "Streaming Combine arrival/claim words must fit the scatter control region");

    // Non-blocking HBM queue claim (warp-uniform result): a queue index, kQueueNone
    // when nothing is claimable right now, or kQueueDrained once every epilogue has
    // published and the queue is empty.
    static constexpr uint32_t kQueueNone = 0xffffffffu, kQueueDrained = 0xfffffffeu;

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
    static constexpr uint32_t kStreamPairsPerVec = 4u;   // 8 bf16 lanes per uint4
    static constexpr uint32_t kGapReduceParticipants = kNumSMs * (kNumReduceWarps > 0u ? kNumReduceWarps : 1u);
};

