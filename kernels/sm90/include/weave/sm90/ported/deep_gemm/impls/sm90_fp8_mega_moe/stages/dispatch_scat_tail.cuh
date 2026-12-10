#pragma once

// SM90 MegaMoE semantic stage: fused comm-side L2 scatter handoff, streaming Reduce and HBM queue drain tail.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_await_policy_epoch, typename T_combine_token_buffer, typename T_cumulative_local_expert_recv_stats, typename T_gap_reduce_gid, typename T_get_scat_l2_elem_idx, typename T_hbm_epilogue_done, typename T_hbm_queue_completed, typename T_hbm_queue_head, typename T_hbm_queue_tail, typename T_interleave_l1_done_base, typename T_interleave_ready_mb_queue, typename T_interleave_wave_cursor_base, typename T_lane_idx, typename T_load_scheduler_from_expert_cache, typename T_num_tokens, typename T_run_all_idle_reg_combine, typename T_run_hbm_scatter_queue_drain, typename T_run_stream_reduce_warp, typename T_run_stream_smem_tail_combine, typename T_scat_bar_try_wait, typename T_scat_free_bar, typename T_scat_meta_ptr, typename T_scat_ready_bar, typename T_scheduler, typename T_sm_idx, typename T_smem_expert_cache, typename T_smem_scat_l2, typename T_stream_arrival, typename T_stream_claim, typename T_stream_smem_try_item_any, typename T_sym_buffer, typename T_thread_idx, typename T_to_l1_count_units, typename T_warp_idx, typename T_weave_control, typename T_weave_policy_ok, typename T_workspace>
__device__ __forceinline__ void weave_sm90_dispatch_scat_tail(
    T_await_policy_epoch& await_policy_epoch, T_combine_token_buffer& combine_token_buffer, T_cumulative_local_expert_recv_stats& cumulative_local_expert_recv_stats, T_gap_reduce_gid& gap_reduce_gid, T_get_scat_l2_elem_idx& get_scat_l2_elem_idx, T_hbm_epilogue_done& hbm_epilogue_done, T_hbm_queue_completed& hbm_queue_completed, T_hbm_queue_head& hbm_queue_head, T_hbm_queue_tail& hbm_queue_tail, T_interleave_l1_done_base& interleave_l1_done_base, T_interleave_ready_mb_queue& interleave_ready_mb_queue, T_interleave_wave_cursor_base& interleave_wave_cursor_base, T_lane_idx& lane_idx, T_load_scheduler_from_expert_cache& load_scheduler_from_expert_cache, T_num_tokens& num_tokens, T_run_all_idle_reg_combine& run_all_idle_reg_combine, T_run_hbm_scatter_queue_drain& run_hbm_scatter_queue_drain, T_run_stream_reduce_warp& run_stream_reduce_warp, T_run_stream_smem_tail_combine& run_stream_smem_tail_combine, T_scat_bar_try_wait& scat_bar_try_wait, T_scat_free_bar& scat_free_bar, T_scat_meta_ptr& scat_meta_ptr, T_scat_ready_bar& scat_ready_bar, T_scheduler& scheduler, T_sm_idx& sm_idx, T_smem_expert_cache& smem_expert_cache, T_smem_scat_l2& smem_scat_l2, T_stream_arrival& stream_arrival, T_stream_claim& stream_claim, T_stream_smem_try_item_any& stream_smem_try_item_any, T_sym_buffer& sym_buffer, T_thread_idx& thread_idx, T_to_l1_count_units& to_l1_count_units, T_warp_idx& warp_idx, T_weave_control& weave_control, T_weave_policy_ok& weave_policy_ok, T_workspace& workspace) {
    constexpr uint32_t L1_SHAPE_N = kIntermediateHidden * 2;
    constexpr uint32_t L2_SHAPE_N = kHidden;
    constexpr uint32_t kNumDispatchWarps = kNumDispatchThreads / 32;
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4;
    constexpr uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks;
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
    using DispatchSmPol = Sm90PartialSmPolicy<
        static_cast<uint32_t>(WEAVE_DISPATCH_ACTIVE_SMS), kNumSMs>;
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
    constexpr uint32_t kCombineSyncChunk = CombineSyncPol::kChunkTokens > 0u ? CombineSyncPol::kChunkTokens : 32u;
    constexpr uint32_t kDispatchActiveSms = DispatchSmPol::kActiveSms;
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
    constexpr uint32_t kHeadEPL = (kNumExpertsPerRank + 31u) / 32u;
    constexpr bool kAllWarpHead =
        MegaMoEPhase::is_fused and MegaMoEPhase::runs_linear1 and kWeaveSm90UseExpertCache and
        (kNumNonEpilogueThreads == 64u) and (kNumEpilogueThreads % 128u == 0u) and kWeaveSm90FastPull and kWeaveSm90CacheRankCounts and
        (not kWeaveSm90HeteroD8D4) and (WEAVE_SM0_STREAM_SCHED == 0) and
        (kDispatchActiveSms > 0u and kDispatchActiveSms <= kNumSMs) and
        (WEAVE_HEAD_PULL_CHUNK == 0) and (kHeadEPL <= 8u) and (kNumRanks <= 32u) and
        (kHidden % (32u * 16u) == 0u) and (kHidden / 128u) % 4u == 0u and (kHidden / 128u) / 4u <= 32u;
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
    constexpr uint32_t kNumExpertWaves =
        math::constexpr_ceil_div(kNumExpertsPerRank, kNumExpertsPerWave);
    constexpr uint32_t kDispatchBarrierIdx              = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx  = 1;
    constexpr uint32_t kAllWarpCombineBarrierIdx        = 8;
    constexpr uint32_t kAfterWorkspaceCleanBarrierTag   = 3;
    constexpr uint32_t kNumCTAThreads =
        kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads;
    constexpr uint32_t kAllCombWarpsPerSM = kNumCTAThreads / 32u;
    constexpr uint32_t kStreamItemCols = BLOCK_N >= 256u ? BLOCK_N : 256u;
    constexpr uint32_t kStreamTilesPerItem = kStreamItemCols / BLOCK_N;
    constexpr uint32_t kStreamRowBlocks = kHidden / kStreamItemCols;
    constexpr uint32_t kStreamSubChunks = kStreamRowBlocks;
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
    constexpr uint32_t kGapReduceParticipants = kNumSMs * (kNumReduceWarps > 0u ? kNumReduceWarps : 1u);
            if constexpr (kScatStagingInDispatch) {
                // The L2 scatter staging tile aliases THIS CTA's dispatch scratch
                // (expert-count words + every dispatch warp's pull send buffer).
                // The first scat_free_bar phase (the scatter warps' initial
                // arrive) is what lets this CTA's L2 epilogue write it, so every
                // dispatch warp of this CTA -- scatter or Reduce -- must have
                // drained its pull (each token ends with tma_store_wait<0>) first.
                // CTA-local named barrier over the dispatch warps only.
                DG_STATIC_ASSERT(not kWeaveSm90HeteroD8D4,
                                 "Hetero D8/D4 dispatch masks retire warps early; incompatible with the "
                                 "dispatch-scratch L2 staging");
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
            }
            if constexpr (kNumReduceWarps > 0u) {
                // Tier-3 runtime gate: when CTA-0's live Eq.(1)-(3) verdict
                // disables the Reduce lanes, these warps skip the Middle
                // streaming reduce (and its HBM-queue drain help) and fall
                // through to the scatter barrier.  The scatter warps drain the
                // whole queue and the epilogue covers every reduce item with
                // the epi-only stride.  Invalid policy keeps the compiled pin.
                // The SMEM per-token protocol carries no HBM-queue assumption, so
                // it keeps the compiled warp pin instead of the Eq.(3) hbm gate.
                const bool weave_rw_policy_ok = kAllWarpHead
                    ? ((not kSmemStreamCombineActive) and await_policy_epoch()) : weave_policy_ok;
                const uint32_t weave_active_reduce_warps =
                    (kSmemStreamCombineActive or not weave_rw_policy_ok)
                        ? kNumReduceWarps
                        : weave::load_active_reduce_warps(weave_control);
                if (not kStreamGapReduce and warp_idx >= kNumDispatchWarps - kNumReduceWarps and
                    weave_active_reduce_warps > 0u) {
                    if constexpr (kSmemStreamCombineActive) {
                        SM90_MOE_PROF_DISP_COMB_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                    }
                    run_stream_reduce_warp(warp_idx);
                    if constexpr (kSmemStreamCombineActive) {
                        SM90_MOE_PROF_DISP_COMB_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                    }
                }
            }
            if constexpr (kScatDispActive) {
                if constexpr (kHbmScatQueueActive) {
                    // Throttled global HBM queue drainer.  Non-active SMs stay
                    // quiet and never issue NVLink stores.
                    run_hbm_scatter_queue_drain();
                } else {
                    // Strict comm_only SMEM handoff: Dispatch owns every remote store.
                    // Gap-Reduce warps walk their own item cursor (wrapping) one
                    // item per missed try_wait; nothing is reduced twice because
                    // every item keeps its single visitor (see stream_smem_try_item).
                    const uint32_t gap_gid = gap_reduce_gid;
                    uint32_t gap_cursor = gap_gid;
                    weave_sm90_run_dispatch_l2_scatter_loop<
                        MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS,
                        kScatDispActive, kStreamGapReduce, kSmemStreamCombineActive,
                        kWeaveSm90DedupScatReq, kNumDispatchWarps, kNumScatWarps, kNumReduceWarps,
                        kNumDispatchRegisters, kCombineElementBytes, WG_BLOCK_M, WG_BLOCK_N,
                        kWarpgroupSplitN, kStreamRowBlocks, kStreamTilesPerItem>(
                        [&]() -> bool {
                                if constexpr (kStreamGapReduce) {
                                    if (gap_cursor >= num_tokens * kStreamSubChunks) {
                                        gap_cursor = gap_gid;
                                        __nanosleep(128);
                                        return false;
                                    }
                                    const bool reduced = stream_smem_try_item_any(gap_cursor);
                                    gap_cursor += kGapReduceParticipants;
                                    return reduced;
                                }
                                return false;
                            },
                        get_scat_l2_elem_idx, scat_bar_try_wait, workspace, combine_token_buffer,
                        sym_buffer, scat_ready_bar, scat_free_bar, scat_meta_ptr, smem_scat_l2,
                        stream_arrival, sm_idx, warp_idx, lane_idx);
                }
                if constexpr (kWeaveSm90UseExpertCache) {
                    load_scheduler_from_expert_cache();
                } else {
                    scheduler.fetch_expert_recv_count();
                }
                if constexpr (not kCombineSyncChunkActive) {
                    if (kStreamGapReduce or not kSmemStreamCombineActive or
                        warp_idx < kNumDispatchWarps - kNumReduceWarps)
                        ptx::sync_unaligned(kScatHandoffSyncThreads, kDispatchWithEpilogueBarrierIdx);
                }
                if constexpr (kStreamGapReduce) {
                    // Rank-skew window: own scatter is done and ordered by the
                    // rendezvous above; keep reducing until the epilogue enters
                    // the tail (scat_meta.w == 2).
                    if (warp_idx >= kNumDispatchWarps - kNumReduceWarps) {
                        SM90_MOE_PROF_DISP_COMB_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                        run_stream_reduce_warp(warp_idx);
                        SM90_MOE_PROF_DISP_COMB_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                    }
                }
            }
            if constexpr (not kSmemStreamCombineActive) {
                ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
            }
            if constexpr (kSmemStreamCombineActive) {
                // Whole-CTA tail rendezvous (CTA-local): the epilogue arrives here
                // after handing off its last GEMM2 tile, the TMA / idle frontend
                // warps after their load loops.  Every warp
                // then finishes only the items the middle did not claim.
                ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
                SM90_MOE_PROF_DISP_COMB_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                run_stream_smem_tail_combine(warp_idx);
                SM90_MOE_PROF_DISP_COMB_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
                ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
                // End-of-kernel workspace-clean rendezvous (AFTER y is complete on
                // this SM; not an inter-operator barrier).  There is no
                // before-combine barrier any more, so this is the first point at
                // which every local SM is known to have left its GEMM task loop
                // (task cursors, K-block readiness bitmaps, l1_full counts are
                // dead) -- cleanup_workspace below resets exactly those words.
                comm::grid_sync<
                    kNumSMs, kDispatchGridSyncIndex,
                    comm::BarrierTimeoutPolicy::TrapOnly>(
                    workspace, sm_idx, thread_idx,
                    [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); }
                );
                if constexpr (kNumReduceWarps > 0u) {
                    // Mid-kernel Reduce on: items may have been claimed by a warp
                    // other than the tail owner, so the tail cannot reset the
                    // arrival words itself; the per-token arrival and claim words
                    // are dead until the next launch, so SM 0 clears them before
                    // the end-of-kernel workspace clean barrier releases the peers.
                    // (With WEAVE_REDUCE_WARPS == 0 the tail is the sole consumer
                    // and resets each arrival word itself.)
                    if (sm_idx == 0u) {
                        const uint32_t arrival_words = num_tokens * kStreamRowBlocks;
                        for (uint32_t i = thread_idx; i < arrival_words; i += kNumDispatchThreads)
                            stream_arrival[i] = 0u;
                        for (uint32_t t = thread_idx; t < num_tokens; t += kNumDispatchThreads)
                            stream_claim[t] = 0u;
                    }
                }
            }
            if constexpr (kCombineSyncChunkActive) {
                // Ensure every SM has finished both tail scatter drain and chunked
                // combine reduce before resetting chunk counters and workspace.
                comm::grid_sync<
                    kNumSMs, kDispatchGridSyncIndex,
                    comm::BarrierTimeoutPolicy::TrapOnly>(
                    workspace, sm_idx, thread_idx,
                    [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); }
                );
                if (sm_idx == 0u) {
                    const uint32_t num_chunks = math::ceil_div(num_tokens, kCombineSyncChunk);
                    for (uint32_t c = thread_idx; c < num_chunks; c += kNumDispatchThreads) {
                        *workspace.get_combine_chunk_ready_ptr(c) = 0u;
                        *workspace.get_combine_chunk_target_ptr(c) = 0u;
                    }
                    if (thread_idx == 0u) {
                        *hbm_queue_tail = 0u;
                        *hbm_queue_head = 0u;
                        *hbm_queue_completed = 0u;
                        *hbm_epilogue_done = 0u;
                    }
                }
            }
        if constexpr (kWeaveSm90AllIdleCombActive) {
                // Rendezvous with TMA-A/B, idle frontend warps and all Math WGs
                // (they wait on the same barrier right after their load loops /
                // the epilogue's post-NVLink-barrier sync), then reduce together.
                ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
                SM90_MOE_PROF_DISP_COMB_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                run_all_idle_reg_combine(sm_idx * kAllCombWarpsPerSM + warp_idx,
                                         kNumSMs * kAllCombWarpsPerSM);
                SM90_MOE_PROF_DISP_COMB_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
            }
            SM90_MOE_PROF_DISP_CLEANUP_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx,
                                        (not kScatDispActive and not kWeaveSm90AllIdleCombActive));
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
            if constexpr (kHbmScatQueueActive and not kCombineSyncChunkActive) {
                if (sm_idx == 0u and thread_idx == 0u) {
                    *hbm_queue_tail = 0u;
                    *hbm_queue_head = 0u;
                    *hbm_queue_completed = 0u;
                    *hbm_epilogue_done = 0u;
                }
            }
            SM90_MOE_PROF_DISP_CLEANUP_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
            comm::nvlink_barrier<
                kNumRanks, kNumSMs, kNumDispatchThreads,
                kDispatchGridSyncIndex, kAfterWorkspaceCleanBarrierTag,
                comm::BarrierTimeoutPolicy::TrapOnly>(
                workspace, sym_buffer, sm_idx, thread_idx,
                [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
                true, false);
            SM90_MOE_PROF_DISP_BAR3_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
}

