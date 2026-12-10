#pragma once

// SM90 MegaMoE semantic stage: Dispatch warp split-L2 prologue and per-expert Notify token count.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_combine_token_buffer, typename T_cumulative_local_expert_recv_stats, typename T_get_scat_l2_elem_idx, typename T_interleave_l1_done_base, typename T_interleave_ready_mb_queue, typename T_interleave_wave_cursor_base, typename T_lane_idx, typename T_load_scheduler_from_expert_cache, typename T_scat_bar_try_wait, typename T_scat_free_bar, typename T_scat_meta_ptr, typename T_scat_ready_bar, typename T_scheduler, typename T_sm_idx, typename T_smem_expert_cache, typename T_smem_scat_l2, typename T_stream_arrival, typename T_sym_buffer, typename T_thread_idx, typename T_to_l1_count_units, typename T_warp_idx, typename T_workspace>
__device__ __forceinline__ void weave_sm90_dispatch_split_l2_prologue(
    T_combine_token_buffer& combine_token_buffer, T_cumulative_local_expert_recv_stats& cumulative_local_expert_recv_stats, T_get_scat_l2_elem_idx& get_scat_l2_elem_idx, T_interleave_l1_done_base& interleave_l1_done_base, T_interleave_ready_mb_queue& interleave_ready_mb_queue, T_interleave_wave_cursor_base& interleave_wave_cursor_base, T_lane_idx& lane_idx, T_load_scheduler_from_expert_cache& load_scheduler_from_expert_cache, T_scat_bar_try_wait& scat_bar_try_wait, T_scat_free_bar& scat_free_bar, T_scat_meta_ptr& scat_meta_ptr, T_scat_ready_bar& scat_ready_bar, T_scheduler& scheduler, T_sm_idx& sm_idx, T_smem_expert_cache& smem_expert_cache, T_smem_scat_l2& smem_scat_l2, T_stream_arrival& stream_arrival, T_sym_buffer& sym_buffer, T_thread_idx& thread_idx, T_to_l1_count_units& to_l1_count_units, T_warp_idx& warp_idx, T_workspace& workspace) {
    constexpr uint32_t L1_SHAPE_N = kIntermediateHidden * 2;
    constexpr uint32_t L2_SHAPE_N = kHidden;
    constexpr uint32_t kNumDispatchWarps = kNumDispatchThreads / 32;
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4;
    constexpr uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks;
    constexpr uint32_t kPoolBlockM =
        (static_cast<uint32_t>(WEAVE_POOL_BLOCK_M) > BLOCK_M) ? static_cast<uint32_t>(WEAVE_POOL_BLOCK_M) : BLOCK_M;
    constexpr uint32_t kCombineElementBytes = sizeof(nv_bfloat16);
    constexpr auto kWarpgroupLayout = layout::get_sm90_moe_warpgroup_layout(
        BLOCK_M, BLOCK_N, kNumEpilogueWarpgroups);
    constexpr bool kSplitNWarpgroups = kWarpgroupLayout.split_n;
    constexpr uint32_t kWarpgroupSplitN = kWarpgroupLayout.split_n_count;
    constexpr uint32_t WG_BLOCK_M = kWarpgroupLayout.block_m;
    constexpr uint32_t WG_BLOCK_N = kWarpgroupLayout.block_n;
    constexpr uint32_t L1_OUT_BLOCK_N = BLOCK_N / 2;       // post-SwiGLU tile N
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
    using CombineSyncPol = Sm90CombineSyncPolicy<
        static_cast<uint32_t>(WEAVE_COMBINE_SYNC_CHUNK),
        ScatterPol::kHbmQueueActive,
        MegaMoEPhase::is_fused>;
    constexpr bool kHbmScatQueueReq = ScatterPol::kHbmRequested;
    constexpr bool kScatDispActive = ScatterPol::kScatDispActive;
    constexpr bool kHbmScatQueueActive = ScatterPol::kHbmQueueActive;
    constexpr bool kCombineSyncChunkActive = CombineSyncPol::kActive;
    constexpr bool kSmemStreamCombineActive =
        MegaMoEPhase::is_fused and kScatDispActive and (not kHbmScatQueueActive) and
        (not kCombineSyncChunkActive);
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
#if defined(SM90_MOE_FAST_SWAP_L2) && SM90_MOE_FAST_SWAP_L2
    constexpr bool kWeaveSm90FastSwapL2 = true;
#else
    constexpr bool kWeaveSm90FastSwapL2 = false;
#endif
#if defined(SM90_MOE_COMPACT_NOTIFY) && SM90_MOE_COMPACT_NOTIFY
    constexpr bool kWeaveSm90CompactNotify = true;
#else
    constexpr bool kWeaveSm90CompactNotify = false;
#endif
#if defined(SM90_MOE_HOT_COLD_L1) && (SM90_MOE_HOT_COLD_L1 > 0)
    constexpr int kWeaveSm90HotColdMode = SM90_MOE_HOT_COLD_L1;
#else
    constexpr int kWeaveSm90HotColdMode = 0;
#endif
    constexpr uint32_t kWeaveSm90HotColdKeys =
        kNumExpertsPerRank >= 32u ? (kNumExpertsPerRank / 32u) : 1u;
    constexpr bool kWeaveSm90HotColdSortable =
        (kNumExpertsPerRank == 32u * kWeaveSm90HotColdKeys) and
        (kWeaveSm90HotColdKeys == 1u or kWeaveSm90HotColdKeys == 2u or kWeaveSm90HotColdKeys == 4u) and
        ((kNumExpertsPerRank & (kNumExpertsPerRank - 1u)) == 0u);
    constexpr bool kWeaveSm90HotColdActive = (kWeaveSm90HotColdMode > 0) and kWeaveSm90HotColdSortable;
#if (defined(SM90_MOE_DYN_SCHED) && SM90_MOE_DYN_SCHED) || (defined(SM90_MOE_INTERLEAVE_L1_L2) && (SM90_MOE_INTERLEAVE_L1_L2 > 0)) || (defined(SM90_MOE_HOT_COLD_L1) && (SM90_MOE_HOT_COLD_L1 > 0))
    constexpr bool kWeaveSm90DynSched = true;
#else
    constexpr bool kWeaveSm90DynSched = false;
#endif
    constexpr bool kWeaveSm90InterleaveActive =
        (kWeaveSm90InterleaveMode > 0) and MegaMoEPhase::is_fused and kWeaveSm90DynSched;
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
#if defined(SM90_MOE_ADAPT_BM) && SM90_MOE_ADAPT_BM
    constexpr bool kWeaveSm90AdaptBmReq = true;
#else
    constexpr bool kWeaveSm90AdaptBmReq = false;
#endif
    constexpr bool kWeaveSm90AdaptBm =
        kWeaveSm90AdaptBmReq and kSwapABActive and (BLOCK_M == 64u) and kSplitNWarpgroups and kWeaveSm90UseExpertCache;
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
#if defined(SM90_MOE_DEDUP_SCAT) && SM90_MOE_DEDUP_SCAT
    constexpr bool kWeaveSm90DedupScatReq = true;
#else
    constexpr bool kWeaveSm90DedupScatReq = kHbmScatQueueReq;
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
#if defined(SM90_MOE_REG_COMB) && SM90_MOE_REG_COMB
    constexpr int kWeaveSm90RegCombMode = SM90_MOE_REG_COMB;
#else
    constexpr int kWeaveSm90RegCombMode = 0;
#endif
    constexpr bool kWeaveSm90RegComb = kWeaveSm90RegCombMode > 0;
#if defined(SM90_MOE_FAST_SWAP_EPI) && SM90_MOE_FAST_SWAP_EPI
    constexpr bool kWeaveSm90FastSwapEpi = true;
#else
    constexpr bool kWeaveSm90FastSwapEpi = false;
#endif
    constexpr uint32_t kNumExpertWaves =
        math::constexpr_ceil_div(kNumExpertsPerRank, kNumExpertsPerWave);
    constexpr uint32_t kDispatchBarrierIdx              = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx  = 1;
    constexpr uint32_t kAfterWorkspaceCleanBarrierTag   = 3;
    constexpr uint32_t kNumCTAThreads =
        kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads;
    constexpr uint32_t kStreamItemCols = BLOCK_N >= 256u ? BLOCK_N : 256u;
    constexpr uint32_t kStreamTilesPerItem = kStreamItemCols / BLOCK_N;
    constexpr uint32_t kStreamRowBlocks = kHidden / kStreamItemCols;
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
    constexpr uint32_t kDispatchGridSyncIndex = 0;
    constexpr uint32_t kPreGemmSyncThreads    = kWeaveSm90UseExpertCache
        ? (kNumDispatchThreads + 64u + kNumEpilogueThreads)
        : (kNumDispatchThreads + kNumEpilogueThreads);
            SM90_MOE_PROF_SPLIT_L2_PROLOGUE_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
            if constexpr (kScatDispActive) {
                if constexpr (kWeaveSm90UseExpertCache) {
                    weave_sm90_populate_smem_expert_cache<
                        MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS,
                                kGridFreeNotify, kWeaveSm90CacheRankCounts, kWeaveSm90HotColdActive,
                                kWeaveSm90HotColdKeys, kWeaveSm90HotColdMode, kWeaveSm90AdaptBm,
                                kPoolBlockM, kTailFuseMax, L1_SHAPE_N, L2_SHAPE_N, kNumExpertsPerRank,
                                kNumDispatchWarps>(
                        workspace, smem_expert_cache, warp_idx, lane_idx);

                    ptx::sync_unaligned(kPreGemmSyncThreads, kDispatchWithEpilogueBarrierIdx);
                } else {
                    ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
                }
                SM90_MOE_PROF_SPLIT_L2_PROLOGUE_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
                weave_sm90_run_dispatch_l2_scatter_loop<
                    MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS,
                    kScatDispActive, kStreamGapReduce, kSmemStreamCombineActive,
                    kWeaveSm90DedupScatReq, kNumDispatchWarps, kNumScatWarps, kNumReduceWarps,
                    kNumDispatchRegisters, kCombineElementBytes, WG_BLOCK_M, WG_BLOCK_N,
                    kWarpgroupSplitN, kStreamRowBlocks, kStreamTilesPerItem>(
                    []() { return false; },
                    get_scat_l2_elem_idx, scat_bar_try_wait, workspace, combine_token_buffer,
                    sym_buffer, scat_ready_bar, scat_free_bar, scat_meta_ptr, smem_scat_l2,
                    stream_arrival, sm_idx, warp_idx, lane_idx);
                if constexpr (kWeaveSm90UseExpertCache) {
                    load_scheduler_from_expert_cache();
                } else {
                    scheduler.fetch_expert_recv_count();
                }
                ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
            } else {
                if constexpr (kWeaveSm90UseExpertCache) {
                    weave_sm90_populate_smem_expert_cache<
                        MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS,
                                kGridFreeNotify, kWeaveSm90CacheRankCounts, kWeaveSm90HotColdActive,
                                kWeaveSm90HotColdKeys, kWeaveSm90HotColdMode, kWeaveSm90AdaptBm,
                                kPoolBlockM, kTailFuseMax, L1_SHAPE_N, L2_SHAPE_N, kNumExpertsPerRank,
                                kNumDispatchWarps>(
                        workspace, smem_expert_cache, warp_idx, lane_idx);

                    ptx::sync_unaligned(kPreGemmSyncThreads, kDispatchWithEpilogueBarrierIdx);
                    if constexpr (not kWeaveSm90FastClean) {
                        load_scheduler_from_expert_cache();
                    }
                } else {
                    scheduler.fetch_expert_recv_count();
                    ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
                }
                SM90_MOE_PROF_SPLIT_L2_PROLOGUE_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
            }
            ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
            SM90_MOE_PROF_DISP_CLEANUP_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx, true);
            weave_sm90_cleanup_workspace<
                    MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS,
                    kWeaveSm90DedupDisp, kWeaveSm90DynSched, kWeaveSm90FastClean,
                    kWeaveSm90InterleaveActive, kWeaveSm90InterleaveMode,
                    kWeaveSm90UseExpertCache, kNumExpertWaves, kTailFuseMax,
                    L1_OUT_BLOCK_N, kWeaveSm90KbDepInterleave,
                    kNumDispatchWarps, kNumExpertsPerRank, kDispatchBarrierIdx>(
                    workspace, scheduler, smem_expert_cache, interleave_wave_cursor_base,
                    interleave_l1_done_base, interleave_ready_mb_queue, to_l1_count_units,
                    cumulative_local_expert_recv_stats, sm_idx, thread_idx, warp_idx, lane_idx);
            SM90_MOE_PROF_DISP_CLEANUP_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
            comm::nvlink_barrier<
                kNumRanks, kNumSMs, kNumDispatchThreads,
                kDispatchGridSyncIndex, kAfterWorkspaceCleanBarrierTag,
                comm::BarrierTimeoutPolicy::TrapOnly>(
                workspace, sym_buffer, sm_idx, thread_idx,
                [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
                true, false);
            SM90_MOE_PROF_DISP_BAR3_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
            SM90_MOE_PROF_DISP_CLOSE(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kNumActivateLanes, typename T_active_disp_sms, typename T_input_topk_idx_buffer, typename T_input_topk_weights_buffer, typename T_lane_idx, typename T_num_tokens, typename T_sm_idx, typename T_smem_expert_count, typename T_sym_buffer, typename T_thread_idx, typename T_warp_idx, typename T_workspace>
__device__ __forceinline__ void weave_sm90_dispatch_notify_count(
    T_active_disp_sms& active_disp_sms, T_input_topk_idx_buffer& input_topk_idx_buffer, T_input_topk_weights_buffer& input_topk_weights_buffer, T_lane_idx& lane_idx, T_num_tokens& num_tokens, T_sm_idx& sm_idx, T_smem_expert_count& smem_expert_count, T_sym_buffer& sym_buffer, T_thread_idx& thread_idx, T_warp_idx& warp_idx, T_workspace& workspace) {
    constexpr uint32_t kNumDispatchWarps = kNumDispatchThreads / 32;
    constexpr uint32_t kNumTokensPerWarp = 32 / kNumTopk;
    constexpr uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks;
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
    using CombineSyncPol = Sm90CombineSyncPolicy<
        static_cast<uint32_t>(WEAVE_COMBINE_SYNC_CHUNK),
        ScatterPol::kHbmQueueActive,
        MegaMoEPhase::is_fused>;
    constexpr bool kHbmScatQueueReq = ScatterPol::kHbmRequested;
    constexpr bool kCombineSyncChunkActive = CombineSyncPol::kActive;
    constexpr uint32_t kCombineSyncChunk = CombineSyncPol::kChunkTokens > 0u ? CombineSyncPol::kChunkTokens : 32u;
#if defined(SM90_MOE_COMPACT_NOTIFY) && SM90_MOE_COMPACT_NOTIFY
    constexpr bool kWeaveSm90CompactNotify = true;
#else
    constexpr bool kWeaveSm90CompactNotify = false;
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
    constexpr bool kWeaveSm90UseExpertCache =
        kWeaveSm90CompactNotify or kWeaveSm90DynSched or kWeaveSm90CacheRankCountsSmem;
#if (defined(SM90_MOE_FAST_PULL) && SM90_MOE_FAST_PULL) || (defined(SM90_MOE_DEDUP_DISP) && SM90_MOE_DEDUP_DISP)
    constexpr bool kWeaveSm90FastPull = (kNumRanks >= 2u);
#else
    constexpr bool kWeaveSm90FastPull = false;
#endif
#if defined(SM90_MOE_DEDUP_SCAT) && SM90_MOE_DEDUP_SCAT
    constexpr bool kWeaveSm90DedupScatReq = true;
#else
    constexpr bool kWeaveSm90DedupScatReq = kHbmScatQueueReq;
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
    constexpr uint32_t kDispatchBarrierIdx              = 0;
            // Count tokens per expert
            #pragma unroll
            for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumTokensPerWarp;
                 i < num_tokens;
                 i += kNumSMs * kNumDispatchWarps * kNumTokensPerWarp) {
                if (i + (lane_idx / kNumTopk) < num_tokens and lane_idx < kNumActivateLanes) {
                    const int expert_idx = static_cast<int>(
                        __ldg(input_topk_idx_buffer.template get_base_ptr<int64_t>() + i * kNumTopk + lane_idx));
                    if (expert_idx >= 0)
                        atomicAdd_block(smem_expert_count + expert_idx, 1);
                }
                __syncwarp();
            }
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

            // Stake out per-expert SM offsets via global atomic
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
                if constexpr (kGridFreeNotify) {
                    // Low 32 bits: slot cursor.  The high 32 bits count the SMs
                    // that have FINISHED their remote sends (bumped below).
                    smem_expert_count[i] = atomicAdd(
                        reinterpret_cast<uint32_t*>(workspace.get_expert_send_count_ptr(i)),
                        smem_expert_count[i]);
                } else {
                    const uint64_t send_value = (1ull << 32) | static_cast<uint64_t>(smem_expert_count[i]);
                    smem_expert_count[i] = static_cast<uint32_t>(
                        ptx::atomic_add(workspace.get_expert_send_count_ptr(i), send_value));
                }
            }
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

            // Write source token-topk indices (and optional pushed weights / dedup_scat metadata) to remote ranks
            #pragma unroll
            for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumTokensPerWarp;
                 i < num_tokens;
                 i += kNumSMs * kNumDispatchWarps * kNumTokensPerWarp) {
                const bool in_range = (i + (lane_idx / kNumTopk) < num_tokens) and (lane_idx < kNumActivateLanes);
                const int expert_idx = in_range ? static_cast<int>(
                    __ldg(input_topk_idx_buffer.template get_base_ptr<int64_t>() + i * kNumTopk + lane_idx)) : -1;
                const bool valid_route = expert_idx >= 0;
                uint32_t active_mask = 0u;
                if constexpr (kWeaveSm90DedupScatReq) {
                    active_mask = __ballot_sync(0xffffffff, valid_route);
                }
                if (valid_route) {
                    const uint32_t token_topk_idx = i * kNumTopk + lane_idx;
                    const uint32_t dst_rank_idx = static_cast<uint32_t>(expert_idx) / kNumExpertsPerRank;
                    const auto dst_slot_idx = atomicAdd_block(smem_expert_count + expert_idx, 1);
                    const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                        static_cast<uint32_t>(expert_idx) % kNumExpertsPerRank, sym_buffer.rank_idx, dst_slot_idx);
                    uint32_t packed_send = token_topk_idx;
                    if constexpr (kWeaveSm90DedupScatReq) {
                        const uint32_t group_id = lane_idx / kNumTopk;
                        const uint32_t peer_mask = __match_any_sync(active_mask, (group_id << 8) | dst_rank_idx);
                        const uint32_t dup_count = static_cast<uint32_t>(__popc(peer_mask));
                        const uint32_t leader_topk = static_cast<uint32_t>(__ffs(peer_mask) - 1) - group_id * kNumTopk;
                        packed_send = (dup_count << 26) | (leader_topk << 21) | token_topk_idx;
                        if constexpr (kCombineSyncChunkActive) {
                            const uint32_t my_topk_in_group = lane_idx - group_id * kNumTopk;
                            if (my_topk_in_group == leader_topk) {
                                const uint32_t chunk_id = (i + group_id) / kCombineSyncChunk;
                                ptx::atomic_add(
                                    workspace.get_combine_chunk_send_cnt_ptr(dst_rank_idx, chunk_id), 1u);
                            }
                        }
                    }
                    *sym_buffer.map(dst_ptr, dst_rank_idx) = packed_send;
                    if constexpr (kWeaveSm90FastPull) {
                        const uint32_t weight_bits = __float_as_uint(
                            __ldg(input_topk_weights_buffer.template get_base_ptr<float>() + token_topk_idx));
                        *sym_buffer.map(dst_ptr + kNumMaxTokensPerRank, dst_rank_idx) = weight_bits;
                    }
                }
                __syncwarp();
            }

            if constexpr (kGridFreeNotify) {
                // Per-expert local SM completion counter (replaces the Notify
                // grid_sync + the before-dispatch-pull NVLink barrier).  After the
                // CTA bar.sync every dispatch thread fences its CTA's remote
                // packed_send / weight stores at sys scope (cumulative over the
                // bar.sync) and bumps the HIGH 32 bits of expert i's send word
                // with a gpu-scope release.  The SM that completes the count
                // (active_disp_sms) is the last local contributor of expert i: it
                // acquires, reads the final slot cursor (low 32 bits), writes the
                // per-(src rank, expert) count to the destination rank and
                // publishes (1 << 32) | count to the destination's per-expert sum
                // with red.release.sys.  The receiver waits until the high word
                // of its sum reaches kNumRanks (populate_smem_expert_cache).
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
                ptx::fence_acq_rel_sys();
                #pragma unroll 1
                for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
                    auto* const send_word = reinterpret_cast<uint32_t*>(workspace.get_expert_send_count_ptr(i));
                    const uint32_t prev_sms = ptx::atomic_add_rel(send_word + 1, 1u);
                    if (prev_sms + 1u == active_disp_sms) {
                        ptx::fence_acq_rel_sys();
                        const uint64_t local_cnt = ptx::ld_volatile(send_word);
                        const auto dst_rank_idx = i / kNumExpertsPerRank;
                        const auto dst_local_expert_idx = i % kNumExpertsPerRank;
                        *sym_buffer.map(
                            workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx),
                            dst_rank_idx) = local_cnt;
                        const uint64_t send_packet = (1ull << 32) | local_cnt;
                        auto* dst_sum_ptr = sym_buffer.map(
                            workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx);
                        asm volatile("red.release.sys.global.add.u64 [%0], %1;"
                                     :: "l"(dst_sum_ptr), "l"(send_packet) : "memory");
                    }
                }
            }
}

