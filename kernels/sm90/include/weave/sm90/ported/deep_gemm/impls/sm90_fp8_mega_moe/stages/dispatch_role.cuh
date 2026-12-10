#pragma once

// SM90 MegaMoE semantic stage: Dispatch warp role: Notify, policy, expert cache and token/SF pull.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, int kRoleMode, typename T_await_policy_epoch, typename T_combine_token_buffer, typename T_cumulative_local_expert_recv_stats, typename T_dispatch_barriers, typename T_gap_reduce_gid, typename T_get_scat_l2_elem_idx, typename T_hbm_epilogue_done, typename T_hbm_queue_completed, typename T_hbm_queue_head, typename T_hbm_queue_tail, typename T_head_warp_rank, typename T_input_sf_buffer, typename T_input_token_buffer, typename T_input_topk_idx_buffer, typename T_input_topk_weights_buffer, typename T_interleave_l1_done_base, typename T_interleave_ready_mb_queue, typename T_interleave_wave_cursor_base, typename T_l1_sf_buffer, typename T_l1_token_buffer, typename T_l1_topk_weights_buffer, typename T_lane_idx, typename T_load_scheduler_from_expert_cache, typename T_num_tokens, typename T_run_all_idle_reg_combine, typename T_run_hbm_scatter_queue_drain, typename T_run_stream_reduce_warp, typename T_run_stream_smem_tail_combine, typename T_scat_bar_try_wait, typename T_scat_free_bar, typename T_scat_meta_ptr, typename T_scat_ready_bar, typename T_scheduler, typename T_sm_idx, typename T_smem_dedup_fifo_base, typename T_smem_expert_cache, typename T_smem_expert_count, typename T_smem_scat_l2, typename T_smem_send_buffers, typename T_stream_arrival, typename T_stream_claim, typename T_stream_smem_try_item_any, typename T_sym_buffer, typename T_thread_idx, typename T_to_l1_count_units, typename T_warp_idx, typename T_weave_control, typename T_weave_epoch_base, typename T_workspace>
__device__ __forceinline__ void weave_sm90_dispatch_role(
    T_await_policy_epoch& await_policy_epoch, T_combine_token_buffer& combine_token_buffer, T_cumulative_local_expert_recv_stats& cumulative_local_expert_recv_stats, T_dispatch_barriers& dispatch_barriers, T_gap_reduce_gid& gap_reduce_gid, T_get_scat_l2_elem_idx& get_scat_l2_elem_idx, T_hbm_epilogue_done& hbm_epilogue_done, T_hbm_queue_completed& hbm_queue_completed, T_hbm_queue_head& hbm_queue_head, T_hbm_queue_tail& hbm_queue_tail, T_head_warp_rank& head_warp_rank, T_input_sf_buffer& input_sf_buffer, T_input_token_buffer& input_token_buffer, T_input_topk_idx_buffer& input_topk_idx_buffer, T_input_topk_weights_buffer& input_topk_weights_buffer, T_interleave_l1_done_base& interleave_l1_done_base, T_interleave_ready_mb_queue& interleave_ready_mb_queue, T_interleave_wave_cursor_base& interleave_wave_cursor_base, T_l1_sf_buffer& l1_sf_buffer, T_l1_token_buffer& l1_token_buffer, T_l1_topk_weights_buffer& l1_topk_weights_buffer, T_lane_idx& lane_idx, T_load_scheduler_from_expert_cache& load_scheduler_from_expert_cache, T_num_tokens& num_tokens, T_run_all_idle_reg_combine& run_all_idle_reg_combine, T_run_hbm_scatter_queue_drain& run_hbm_scatter_queue_drain, T_run_stream_reduce_warp& run_stream_reduce_warp, T_run_stream_smem_tail_combine& run_stream_smem_tail_combine, T_scat_bar_try_wait& scat_bar_try_wait, T_scat_free_bar& scat_free_bar, T_scat_meta_ptr& scat_meta_ptr, T_scat_ready_bar& scat_ready_bar, T_scheduler& scheduler, T_sm_idx& sm_idx, T_smem_dedup_fifo_base& smem_dedup_fifo_base, T_smem_expert_cache& smem_expert_cache, T_smem_expert_count& smem_expert_count, T_smem_scat_l2& smem_scat_l2, T_smem_send_buffers& smem_send_buffers, T_stream_arrival& stream_arrival, T_stream_claim& stream_claim, T_stream_smem_try_item_any& stream_smem_try_item_any, T_sym_buffer& sym_buffer, T_thread_idx& thread_idx, T_to_l1_count_units& to_l1_count_units, T_warp_idx& warp_idx, T_weave_control& weave_control, T_weave_epoch_base& weave_epoch_base, T_workspace& workspace) {
    constexpr uint32_t L1_SHAPE_N = kIntermediateHidden * 2;
    constexpr uint32_t L2_SHAPE_N = kHidden;
    constexpr uint32_t kNumDispatchWarps = kNumDispatchThreads / 32;
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4;
    constexpr uint32_t kNumTokensPerWarp = 32 / kNumTopk;
    constexpr uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks;
    constexpr uint32_t kPoolBlockM =
        (static_cast<uint32_t>(WEAVE_POOL_BLOCK_M) > BLOCK_M) ? static_cast<uint32_t>(WEAVE_POOL_BLOCK_M) : BLOCK_M;
    constexpr auto kWarpgroupLayout = layout::get_sm90_moe_warpgroup_layout(
        BLOCK_M, BLOCK_N, kNumEpilogueWarpgroups);
    constexpr bool kSplitNWarpgroups = kWarpgroupLayout.split_n;
    constexpr uint32_t WG_BLOCK_M = kWarpgroupLayout.block_m;
    constexpr uint32_t WG_BLOCK_N = kWarpgroupLayout.block_n;
    constexpr bool kSwapABActive =
        kFP8SwapAB and kSplitNWarpgroups and (BLOCK_M == 64 or BLOCK_M == 32 or BLOCK_M == 16) and
        WG_BLOCK_N == 64 and
        (kNumEpilogueWarpgroups == 2 or kNumEpilogueWarpgroups == 4);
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
    constexpr uint32_t kNumReduceWarps =
        (MegaMoEPhase::is_fused and
         ((kCombineSyncChunkActive and kHbmScatQueueActive) or kSmemStreamCombineActive))
            ? static_cast<uint32_t>(WEAVE_REDUCE_WARPS) : 0u;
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
#if defined(SM90_MOE_ADAPT_BM) && SM90_MOE_ADAPT_BM
    constexpr bool kWeaveSm90AdaptBmReq = true;
#else
    constexpr bool kWeaveSm90AdaptBmReq = false;
#endif
    constexpr bool kWeaveSm90AdaptBm =
        kWeaveSm90AdaptBmReq and kSwapABActive and (BLOCK_M == 64u) and kSplitNWarpgroups and kWeaveSm90UseExpertCache;
    constexpr bool kPullExecOrder = kWeaveSm90HotColdActive and kWeaveSm90AdaptBm;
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
    constexpr uint32_t kNumCTAWarpsHead =
        (kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads) / 32u;
    constexpr uint32_t kHeadSlots = kDispatchActiveSms * kNumCTAWarpsHead - 1u;
    constexpr uint32_t kHeadEPL = (kNumExpertsPerRank + 31u) / 32u;
    constexpr uint32_t kVHeadKnob =
        (static_cast<uint32_t>(WEAVE_V_HEAD) == 0xffffffffu) ? 0u : static_cast<uint32_t>(WEAVE_V_HEAD);
    constexpr bool kAllWarpHead =
        MegaMoEPhase::is_fused and MegaMoEPhase::runs_linear1 and kWeaveSm90UseExpertCache and
        (kNumNonEpilogueThreads == 64u) and (kNumEpilogueThreads % 128u == 0u) and kWeaveSm90FastPull and kWeaveSm90CacheRankCounts and
        (not kWeaveSm90HeteroD8D4) and (WEAVE_SM0_STREAM_SCHED == 0) and
        (kDispatchActiveSms > 0u and kDispatchActiveSms <= kNumSMs) and
        (WEAVE_HEAD_PULL_CHUNK == 0) and (kHeadEPL <= 8u) and (kNumRanks <= 32u) and
        (kHidden % (32u * 16u) == 0u) and (kHidden / 128u) % 4u == 0u and (kHidden / 128u) / 4u <= 32u;
    constexpr uint32_t kHeadQuota = kVHeadKnob > 0u ? kVHeadKnob : (kHeadSlots + 1u) / 2u;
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
    constexpr uint32_t kDedupFifoCap = 16u;
    constexpr uint32_t kDispatchBarrierIdx              = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx  = 1;
    constexpr uint32_t kNumCTAThreads =
        kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads;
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
    constexpr uint32_t kPreGemmSyncThreads    = kWeaveSm90UseExpertCache
        ? (kNumDispatchThreads + 64u + kNumEpilogueThreads)
        : (kNumDispatchThreads + kNumEpilogueThreads);
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();
        SM90_MOE_PROF_DISP_OPEN(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);

        if constexpr (MegaMoEPhase::runs_linear2 and not MegaMoEPhase::runs_linear1) {
            weave_sm90_dispatch_split_l2_prologue<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(combine_token_buffer), decltype(cumulative_local_expert_recv_stats), decltype(get_scat_l2_elem_idx), decltype(interleave_l1_done_base), decltype(interleave_ready_mb_queue), decltype(interleave_wave_cursor_base), decltype(lane_idx), decltype(load_scheduler_from_expert_cache), decltype(scat_bar_try_wait), decltype(scat_free_bar), decltype(scat_meta_ptr), decltype(scat_ready_bar), decltype(scheduler), decltype(sm_idx), decltype(smem_expert_cache), decltype(smem_scat_l2), decltype(stream_arrival), decltype(sym_buffer), decltype(thread_idx), decltype(to_l1_count_units), decltype(warp_idx), decltype(workspace)>(combine_token_buffer, cumulative_local_expert_recv_stats, get_scat_l2_elem_idx, interleave_l1_done_base, interleave_ready_mb_queue, interleave_wave_cursor_base, lane_idx, load_scheduler_from_expert_cache, scat_bar_try_wait, scat_free_bar, scat_meta_ptr, scat_ready_bar, scheduler, sm_idx, smem_expert_cache, smem_scat_l2, stream_arrival, sym_buffer, thread_idx, to_l1_count_units, warp_idx, workspace);
            return;
        }
        SM90_MOE_PROF_NOTIFY_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx);

        DG_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");
        constexpr uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;
        const uint32_t active_disp_sms = kWeaveSm90CompactNotify
            ? cute::min(kNumSMs, cute::max(1u, math::ceil_div(num_tokens, kNumDispatchWarps * kNumTokensPerWarp)))
            : kNumSMs;

        if (not kWeaveSm90CompactNotify or sm_idx < active_disp_sms) {
            weave_sm90_dispatch_notify_count<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kNumActivateLanes, decltype(active_disp_sms), decltype(input_topk_idx_buffer), decltype(input_topk_weights_buffer), decltype(lane_idx), decltype(num_tokens), decltype(sm_idx), decltype(smem_expert_count), decltype(sym_buffer), decltype(thread_idx), decltype(warp_idx), decltype(workspace)>(active_disp_sms, input_topk_idx_buffer, input_topk_weights_buffer, lane_idx, num_tokens, sm_idx, smem_expert_count, sym_buffer, thread_idx, warp_idx, workspace);
        }

        uint32_t active_d_warps = kNumDispatchWarps;
        uint32_t hetero_pull_start = sm_idx * kNumDispatchWarps + warp_idx;
        uint32_t hetero_pull_stride = kNumSMs * kNumDispatchWarps;
        uint32_t* hetero_cnt_ptr = nullptr;
        if constexpr (kWeaveSm90HeteroD8D4) {
            weave_sm90_dispatch_hetero_notify<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(active_d_warps), decltype(hetero_cnt_ptr), decltype(lane_idx), decltype(sm_idx), decltype(smem_expert_count), decltype(warp_idx), decltype(workspace)>(active_d_warps, hetero_cnt_ptr, lane_idx, sm_idx, smem_expert_count, warp_idx, workspace);
        }

        if constexpr (not kGridFreeNotify) {
        weave_sm90_dispatch_grid_sync_notify<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(hetero_cnt_ptr), decltype(hetero_pull_start), decltype(hetero_pull_stride), decltype(lane_idx), decltype(num_tokens), decltype(sm_idx), decltype(smem_expert_count), decltype(sym_buffer), decltype(thread_idx), decltype(warp_idx), decltype(workspace)>(hetero_cnt_ptr, hetero_pull_start, hetero_pull_stride, lane_idx, num_tokens, sm_idx, smem_expert_count, sym_buffer, thread_idx, warp_idx, workspace);
        } // not kGridFreeNotify

        // CTA 0 evaluates Eq.(1)-(3) on the live post-dispatch histogram and
        // publishes one decision.  Populate SMEM expert cache first so all 78 SMs
        // overlap their cache loads, compute m_out in parallel across warp 0, and
        // avoid single-thread serial scans over 512 global counters.
        if constexpr (kWeaveSm90UseExpertCache) {
            weave_sm90_populate_smem_expert_cache<
                MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS,
                        kGridFreeNotify, kWeaveSm90CacheRankCounts, kWeaveSm90HotColdActive,
                        kWeaveSm90HotColdKeys, kWeaveSm90HotColdMode, kWeaveSm90AdaptBm,
                        kPoolBlockM, kTailFuseMax, L1_SHAPE_N, L2_SHAPE_N, kNumExpertsPerRank,
                        kNumDispatchWarps>(
                workspace, smem_expert_cache, warp_idx, lane_idx);

        }
        if constexpr (kAllWarpHead) {
            // v10 asynchronous policy: publish the SMEM expert cache to the other
            // dispatch warps, then release TMA + Math+Epi at once.  Only SM 0 /
            // warp 0 evaluates the CTA-0 policy below; nobody waits for it here.
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
            ptx::sync_unaligned(kPreGemmSyncThreads, kDispatchWithEpilogueBarrierIdx);
        }
        if constexpr (kNeedCta0Policy) {
            weave_sm90_dispatch_cta0_policy<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(lane_idx), decltype(sm_idx), decltype(smem_expert_cache), decltype(warp_idx), decltype(weave_control), decltype(weave_epoch_base), decltype(workspace)>(lane_idx, sm_idx, smem_expert_cache, warp_idx, weave_control, weave_epoch_base, workspace);
        }

        if constexpr (kWeaveSm90HeteroD8D4) {
            if (sm_idx == 0 and warp_idx == 0 and lane_idx == 0) {
                *hetero_cnt_ptr = 0u;
            }
        }

        // Sync with TMA & epilogue warps before pulling tokens (the v10
        // all-warp head already released them right after the expert cache).
        if constexpr (not kAllWarpHead) {
            ptx::sync_unaligned(kPreGemmSyncThreads, kDispatchWithEpilogueBarrierIdx);
        }

        if constexpr (kWeaveSm90HeteroD8D4 and not MegaMoEPhase::is_fused) {
            if (warp_idx >= active_d_warps) {
                SM90_MOE_PROF_DISP_CLOSE(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                return;
            }
        }

        // Token / SF pull loop
        uint32_t pull_mbarrier_phase = 0;
        const auto pull_buffer = smem_send_buffers.get_rank_buffer(warp_idx).get_data_buffer(0);
        const auto pull_mbarrier = dispatch_barriers[warp_idx];

        if constexpr (kWeaveSm90UseExpertCache) {
            load_scheduler_from_expert_cache();
        } else {
            scheduler.fetch_expert_recv_count();
        }

        WeaveSm90DedupDeferredEntry* my_dedup_fifo = smem_dedup_fifo_base + warp_idx * kDedupFifoCap;
        uint32_t fifo_head = 0u, fifo_tail = 0u, fifo_count = 0u;
        const auto copy_local_pool_token = [&](
            const uint32_t& dst_pool_idx, const uint32_t& src_pool_idx,
            const uint32_t& src_rank, const uint32_t& src_tok,
            const uint32_t& topk_meta, const uint32_t& w_bits,
            const uint32_t& m_blk_pool_idx) {
            weave_sm90_copy_local_pool_token<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(l1_sf_buffer), decltype(l1_token_buffer), decltype(l1_topk_weights_buffer), decltype(lane_idx), decltype(workspace)>(dst_pool_idx, src_pool_idx, src_rank, src_tok, topk_meta, w_bits, m_blk_pool_idx, l1_sf_buffer, l1_token_buffer, l1_topk_weights_buffer, lane_idx, workspace);
        };
        const auto drain_one_dedup_fifo = [&](const bool& block_until_ready) -> bool {
            return weave_sm90_drain_one_dedup_fifo<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(copy_local_pool_token), decltype(fifo_count), decltype(fifo_head), decltype(lane_idx), decltype(my_dedup_fifo), decltype(workspace)>(block_until_ready, copy_local_pool_token, fifo_count, fifo_head, lane_idx, my_dedup_fifo, workspace);
        };

        constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumRanks, 32u);
        int      current_expert_idx = -1;
        int      pull_exec_slot = -1;   // v10 kPullExecOrder: position in exec_expert[]
        uint32_t stored_rank_count[kNumRanksPerLane] = {};
        uint32_t expert_start_idx = 0, expert_end_idx = 0;
        uint32_t expert_pool_block_offset = 0;

        // Consume the CTA-0 decision: all warps pull the first V_head tasks,
        // then only the selected N_c communication warps per SM remain active.
        // v10: under the all-warp head the decision is NOT read here (CTA 0 may
        // still be evaluating it); the pull keeps its compiled defaults and the
        // later consumers wait for the published epoch themselves.
        weave::PolicyDecision weave_policy{};
        if constexpr (not kAllWarpHead)
            weave_policy = weave::load_published_policy(weave_control);
        const bool weave_policy_ok = weave::policy_is_valid(weave_policy);
        uint32_t total_recv_tokens = 0u;
        #pragma unroll
        for (uint32_t e = 0u; e < kNumExpertsPerRank; ++e) {
            total_recv_tokens += scheduler.get_num_tokens(e);
        }
        const uint32_t policy_comm_warps = weave_policy_ok
            ? weave::r_comm_units(weave_policy.selected_r_mask)
            : kNumDispatchWarps;
        const uint32_t active_pull_warps = policy_comm_warps == 0u ? 1u :
            (policy_comm_warps < active_d_warps ? policy_comm_warps : active_d_warps);
        const uint32_t selected_v_head = weave_policy_ok
            ? weave_policy.selected_v_head : 0u;
        const uint32_t head_pull_end = selected_v_head == 0u
            ? total_recv_tokens
            : (selected_v_head < total_recv_tokens ? selected_v_head : total_recv_tokens);

        constexpr bool kSm0StreamSchedActive = WEAVE_SM0_STREAM_SCHED != 0;
        const bool is_dispatch_pull_sm =
            kSm0StreamSchedActive ? (sm_idx != 0u) : DispatchSmPol::is_active(sm_idx);
        const uint32_t pull_sm_idx = kSm0StreamSchedActive
            ? (sm_idx == 0u ? kNumSMs : sm_idx - 1u)
            : DispatchSmPol::active_rank(sm_idx);
        const uint32_t pull_num_sms = kSm0StreamSchedActive
            ? (kNumSMs - 1u) : kDispatchActiveSms;
        uint32_t pull_token_start = kWeaveSm90HeteroD8D4
            ? hetero_pull_start
            : (pull_sm_idx * kNumDispatchWarps + warp_idx);
        if (not kWeaveSm90HeteroD8D4 and not is_dispatch_pull_sm) {
            pull_token_start = 0xffffffffu;
        }
        const uint32_t pull_token_stride = kWeaveSm90HeteroD8D4
            ? hetero_pull_stride
            : (pull_num_sms * kNumDispatchWarps);
        // v10 all-warp head: this dispatch warp first owns head slot L - 1 of the
        // global (warp, SM) slot space shared with the TMA / Math+Epi warps, then
        // the tail [head_end, total) on the ordinary dispatch-warp stride.
        // v13: compact (dispatch-active) slot space; non-dispatch SMs never pull
        // (warp_runs_pull below requires is_dispatch_pull_sm).
        const uint32_t awh_lin = head_warp_rank(warp_idx) * kDispatchActiveSms + pull_sm_idx;
        const uint32_t awh_head_end = cute::min(kHeadQuota, total_recv_tokens);
        const bool awh_in_head = kAllWarpHead and is_dispatch_pull_sm and
                                 awh_lin != 0u and (awh_lin - 1u) < awh_head_end;
        if constexpr (kAllWarpHead) {
            pull_token_start = awh_in_head
                ? (awh_lin - 1u)
                : (awh_head_end + pull_sm_idx * kNumDispatchWarps + warp_idx);
        }
        const bool warp_runs_pull =
            (not (kWeaveSm90HeteroD8D4 and MegaMoEPhase::is_fused) or warp_idx < active_d_warps) and
            (kWeaveSm90HeteroD8D4 or is_dispatch_pull_sm) and
            (pull_token_stride > 0u);
        if (warp_idx == 0u or warp_runs_pull) {
            SM90_MOE_PROF_BEFORE_PULL(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
        }
        if (warp_runs_pull) {
        constexpr uint32_t kHeadPullChunk = WEAVE_HEAD_PULL_CHUNK;
        const uint32_t effective_head_pull_end = kAllWarpHead ? awh_head_end : (kHeadPullChunk == 0u
            ? head_pull_end : cute::min(head_pull_end, kHeadPullChunk));
        // Two-phase V_head partition.  Head: tokens [0, V_head) are strided over all
        // kNumDispatchWarps warps of the pull SMs.  Tail: tokens [V_head, total) are
        // re-strided over only the first active_pull_warps (N_c) warps, so the helper
        // warps can leave without dropping the tokens of their old stride.
        const bool pull_two_phase = kAllWarpHead ? awh_in_head : ((not kWeaveSm90HeteroD8D4) and
            (active_pull_warps < kNumDispatchWarps) and (effective_head_pull_end < total_recv_tokens));
        bool pull_in_head = pull_two_phase;
        uint32_t cur_pull_stride = (kAllWarpHead and awh_in_head) ? kHeadSlots : pull_token_stride;
        for (uint32_t token_idx = pull_token_start; ; token_idx += cur_pull_stride) {
            if (pull_in_head and token_idx >= effective_head_pull_end) {
                pull_in_head = false;
                if (warp_idx >= active_pull_warps) break;
                token_idx = effective_head_pull_end + pull_sm_idx * active_pull_warps + warp_idx;
                cur_pull_stride = pull_num_sms * active_pull_warps;
            }
            if (kWeaveSm90HeteroD8D4 and token_idx >= effective_head_pull_end and warp_idx >= active_pull_warps) break;
            int old_expert_idx = current_expert_idx;
            while (token_idx >= expert_end_idx) {
                if constexpr (kPullExecOrder) {
                    if (++ pull_exec_slot >= static_cast<int>(kNumExpertsPerRank)) {
                        current_expert_idx = static_cast<int>(kNumExpertsPerRank);
                        break;
                    }
                    current_expert_idx = static_cast<int>(smem_expert_cache->exec_expert[pull_exec_slot]);
                } else {
                    if (++ current_expert_idx >= kNumExpertsPerRank)
                        break;
                }
                expert_pool_block_offset += (kPoolBlockM == BLOCK_M)
                    ? math::ceil_div(expert_end_idx - expert_start_idx, BLOCK_M)
                    : math::ceil_div(expert_end_idx - expert_start_idx, kPoolBlockM) * (kPoolBlockM / BLOCK_M);
                expert_start_idx = expert_end_idx;
                expert_end_idx += scheduler.get_num_tokens(current_expert_idx);
            }
            if (current_expert_idx >= kNumExpertsPerRank)
                break;

            if (old_expert_idx != current_expert_idx) {
                old_expert_idx = current_expert_idx;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    const uint32_t phys_r =
#if defined(SM90_MOE_DEDUP_TIER) && SM90_MOE_DEDUP_TIER
                        (j < kNumRanks) ? ((sym_buffer.rank_idx + j) % kNumRanks) : j;
#else
                        j;
#endif
                    if constexpr (kWeaveSm90CacheRankCounts) {
                        stored_rank_count[i] = j < kNumRanks ?
                            static_cast<uint32_t>(smem_expert_cache->get_rank_count(
                                static_cast<uint32_t>(current_expert_idx), phys_r)) : 0u;
                    } else {
                        stored_rank_count[i] = j < kNumRanks ?
                            static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(phys_r, current_expert_idx)) : 0;
                    }
                }
            }

            // Round-robin rank selection (identical to SM100)
            uint32_t current_rank_in_expert_idx;
            uint32_t remaining[kNumRanksPerLane];
            #pragma unroll
            for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                remaining[i] = stored_rank_count[i];
            uint32_t offset = 0;
            uint32_t token_idx_in_expert = token_idx - expert_start_idx;
            uint32_t slot_idx = token_idx_in_expert;
            uint32_t token_idx_in_rank;
            while (true) {
                uint32_t num_actives_in_lane = 0;
                uint32_t min_in_lane = 0xffffffff;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    num_actives_in_lane += remaining[i] > 0;
                    if (remaining[i] > 0)
                        min_in_lane = cute::min(min_in_lane, remaining[i]);
                }
                const uint32_t num_active_ranks = __reduce_add_sync(0xffffffff, num_actives_in_lane);
                const uint32_t length = __reduce_min_sync(0xffffffff, min_in_lane);

                const uint32_t num_round_tokens = length * num_active_ranks;
                if (slot_idx < num_round_tokens) {
                    const uint32_t slot_idx_in_round = slot_idx % num_active_ranks;
                    uint32_t num_seen_ranks = 0;
                    current_rank_in_expert_idx = 0;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                        const uint32_t mask = __ballot_sync(0xffffffff, remaining[i] > 0);
                        const uint32_t num_active_lanes = __popc(mask);
                        if (slot_idx_in_round >= num_seen_ranks and slot_idx_in_round < num_seen_ranks + num_active_lanes)
                            current_rank_in_expert_idx = i * 32 + __fns(mask, 0, slot_idx_in_round - num_seen_ranks + 1);
                        num_seen_ranks += num_active_lanes;
                    }
                    token_idx_in_rank = offset + (slot_idx / num_active_ranks);
#if defined(SM90_MOE_DEDUP_TIER) && SM90_MOE_DEDUP_TIER
                    current_rank_in_expert_idx = (sym_buffer.rank_idx + current_rank_in_expert_idx) % kNumRanks;
#endif
                    break;
                }
                slot_idx -= num_round_tokens;
                offset += length;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                    remaining[i] -= cute::min(remaining[i], length);
            }

            const auto* slot_meta_ptr = workspace.get_src_token_topk_idx_ptr(
                current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);
            const uint32_t raw_token_topk_idx = *slot_meta_ptr;
            const uint32_t src_token_topk_idx = kWeaveSm90DedupScatReq ? (raw_token_topk_idx & 0x1fffffu) : raw_token_topk_idx;
            const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
            const uint32_t src_topk_idx  = src_token_topk_idx % kNumTopk;
            const uint32_t packed_topk_meta = kWeaveSm90DedupScatReq
                ? (((raw_token_topk_idx >> 26) << 16) | (((raw_token_topk_idx >> 21) & 0x1fu) << 8) | src_topk_idx)
                : src_topk_idx;
            uint32_t pool_token_idx, m_block_pool_idx;
            if constexpr (kWeaveSm90AdaptBm) {
                const uint32_t cur_ebm = smem_expert_cache->expert_bm[current_expert_idx];
                const uint32_t cur_pool_base = smem_expert_cache->pool_block_offset[current_expert_idx];
                const uint32_t mb_in_exp = token_idx_in_expert / cur_ebm;
                const uint32_t in_mb = token_idx_in_expert - mb_in_exp * cur_ebm;
                m_block_pool_idx = cur_pool_base + mb_in_exp;
                pool_token_idx = m_block_pool_idx * BLOCK_M + in_mb;
            } else {
                pool_token_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert;
                m_block_pool_idx = expert_pool_block_offset + token_idx_in_expert / BLOCK_M;
            }
            constexpr uint32_t kNumSFFloats = kHidden / 128;
            DG_STATIC_ASSERT(kNumSFFloats > 0 and kHidden % 128 == 0, "Invalid SF");

            if constexpr (kWeaveSm90FastPull) {
                weave_sm90_dispatch_fast_pull_direct<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kNumSFFloats, decltype(copy_local_pool_token), decltype(current_rank_in_expert_idx), decltype(drain_one_dedup_fifo), decltype(fifo_count), decltype(fifo_tail), decltype(input_sf_buffer), decltype(input_token_buffer), decltype(l1_sf_buffer), decltype(l1_token_buffer), decltype(l1_topk_weights_buffer), decltype(lane_idx), decltype(m_block_pool_idx), decltype(my_dedup_fifo), decltype(packed_topk_meta), decltype(pool_token_idx), decltype(pull_buffer), decltype(pull_mbarrier), decltype(pull_mbarrier_phase), decltype(slot_meta_ptr), decltype(src_token_idx), decltype(sym_buffer), decltype(workspace)>(copy_local_pool_token, current_rank_in_expert_idx, drain_one_dedup_fifo, fifo_count, fifo_tail, input_sf_buffer, input_token_buffer, l1_sf_buffer, l1_token_buffer, l1_topk_weights_buffer, lane_idx, m_block_pool_idx, my_dedup_fifo, packed_topk_meta, pool_token_idx, pull_buffer, pull_mbarrier, pull_mbarrier_phase, slot_meta_ptr, src_token_idx, sym_buffer, workspace);
            } else {
                weave_sm90_dispatch_fast_pull_tma<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kNumSFFloats, decltype(current_rank_in_expert_idx), decltype(input_sf_buffer), decltype(input_token_buffer), decltype(input_topk_weights_buffer), decltype(l1_sf_buffer), decltype(l1_token_buffer), decltype(l1_topk_weights_buffer), decltype(lane_idx), decltype(m_block_pool_idx), decltype(packed_topk_meta), decltype(pool_token_idx), decltype(pull_buffer), decltype(pull_mbarrier), decltype(pull_mbarrier_phase), decltype(src_token_idx), decltype(src_token_topk_idx), decltype(sym_buffer), decltype(workspace)>(current_rank_in_expert_idx, input_sf_buffer, input_token_buffer, input_topk_weights_buffer, l1_sf_buffer, l1_token_buffer, l1_topk_weights_buffer, lane_idx, m_block_pool_idx, packed_topk_meta, pool_token_idx, pull_buffer, pull_mbarrier, pull_mbarrier_phase, src_token_idx, src_token_topk_idx, sym_buffer, workspace);
            }
        }

        if constexpr (kWeaveSm90DedupDisp) {
            while (fifo_count > 0u) {
                drain_one_dedup_fifo(true);
            }
        }
        SM90_MOE_PROF_AFTER_PULL(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps,
                            (MegaMoEPhase::is_fused and not kScatDispActive and not kWeaveSm90AllIdleCombActive));
        } else {
            if (warp_idx == 0u) {
                SM90_MOE_PROF_AFTER_PULL(MegaMoEPhase, sm_idx, 0u, lane_idx, 1u,
                                    (MegaMoEPhase::is_fused and not kScatDispActive and not kWeaveSm90AllIdleCombActive));
            }
        }

        if constexpr (MegaMoEPhase::is_fused) {
            weave_sm90_dispatch_scat_tail<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(await_policy_epoch), decltype(combine_token_buffer), decltype(cumulative_local_expert_recv_stats), decltype(gap_reduce_gid), decltype(get_scat_l2_elem_idx), decltype(hbm_epilogue_done), decltype(hbm_queue_completed), decltype(hbm_queue_head), decltype(hbm_queue_tail), decltype(interleave_l1_done_base), decltype(interleave_ready_mb_queue), decltype(interleave_wave_cursor_base), decltype(lane_idx), decltype(load_scheduler_from_expert_cache), decltype(num_tokens), decltype(run_all_idle_reg_combine), decltype(run_hbm_scatter_queue_drain), decltype(run_stream_reduce_warp), decltype(run_stream_smem_tail_combine), decltype(scat_bar_try_wait), decltype(scat_free_bar), decltype(scat_meta_ptr), decltype(scat_ready_bar), decltype(scheduler), decltype(sm_idx), decltype(smem_expert_cache), decltype(smem_scat_l2), decltype(stream_arrival), decltype(stream_claim), decltype(stream_smem_try_item_any), decltype(sym_buffer), decltype(thread_idx), decltype(to_l1_count_units), decltype(warp_idx), decltype(weave_control), decltype(weave_policy_ok), decltype(workspace)>(await_policy_epoch, combine_token_buffer, cumulative_local_expert_recv_stats, gap_reduce_gid, get_scat_l2_elem_idx, hbm_epilogue_done, hbm_queue_completed, hbm_queue_head, hbm_queue_tail, interleave_l1_done_base, interleave_ready_mb_queue, interleave_wave_cursor_base, lane_idx, load_scheduler_from_expert_cache, num_tokens, run_all_idle_reg_combine, run_hbm_scatter_queue_drain, run_stream_reduce_warp, run_stream_smem_tail_combine, scat_bar_try_wait, scat_free_bar, scat_meta_ptr, scat_ready_bar, scheduler, sm_idx, smem_expert_cache, smem_scat_l2, stream_arrival, stream_claim, stream_smem_try_item_any, sym_buffer, thread_idx, to_l1_count_units, warp_idx, weave_control, weave_policy_ok, workspace);
        }
        SM90_MOE_PROF_DISP_CLOSE(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
        return;

    // ROLE 2: GEMM TMA load warps (A+SFA and B)
    // The first two non-epilogue warps issue the TMA loads. Four-warp
    // configurations keep the remaining two warps idle for register handoff.
}

