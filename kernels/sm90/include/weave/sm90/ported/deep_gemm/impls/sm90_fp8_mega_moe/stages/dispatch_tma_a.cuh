#pragma once

// SM90 MegaMoE semantic stage: GEMM TMA-A producer warp (activations + SFA, optional tail-fused A).
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_advance_pipeline, typename T_empty_barriers, typename T_for_each_selected_block_role, typename T_full_barriers, typename T_interleave_l1_done_base, typename T_interleave_ready_mb_queue, typename T_lane_idx, typename T_phase, typename T_run_all_idle_reg_combine, typename T_run_all_warp_head, typename T_run_stream_smem_tail_combine, typename T_sm_idx, typename T_smem_a, typename T_smem_a_tail, typename T_smem_expert_cache, typename T_smem_sfa, typename T_smem_sfa_tail, typename T_stage_idx, typename T_tail_empty_barriers, typename T_tensor_map_l1_acts, typename T_tensor_map_l1_acts_sf, typename T_tensor_map_l2_acts, typename T_tensor_map_l2_acts_sf, typename T_warp_idx, typename T_workspace>
__device__ __forceinline__ void weave_sm90_tma_a_role(
    T_advance_pipeline& advance_pipeline, T_empty_barriers& empty_barriers, T_for_each_selected_block_role& for_each_selected_block_role, T_full_barriers& full_barriers, T_interleave_l1_done_base& interleave_l1_done_base, T_interleave_ready_mb_queue& interleave_ready_mb_queue, T_lane_idx& lane_idx, T_phase& phase, T_run_all_idle_reg_combine& run_all_idle_reg_combine, T_run_all_warp_head& run_all_warp_head, T_run_stream_smem_tail_combine& run_stream_smem_tail_combine, T_sm_idx& sm_idx, T_smem_a& smem_a, T_smem_a_tail& smem_a_tail, T_smem_expert_cache& smem_expert_cache, T_smem_sfa& smem_sfa, T_smem_sfa_tail& smem_sfa_tail, T_stage_idx& stage_idx, T_tail_empty_barriers& tail_empty_barriers, T_tensor_map_l1_acts& tensor_map_l1_acts, T_tensor_map_l1_acts_sf& tensor_map_l1_acts_sf, T_tensor_map_l2_acts& tensor_map_l2_acts, T_tensor_map_l2_acts_sf& tensor_map_l2_acts_sf, T_warp_idx& warp_idx, T_workspace& workspace) {
    constexpr uint32_t L1_SHAPE_N = kIntermediateHidden * 2;
    constexpr uint32_t L2_SHAPE_N = kHidden;
    constexpr uint32_t kNumDispatchWarps = kNumDispatchThreads / 32;
    constexpr uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4;
    constexpr uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks;
    using a_dtype_t = cutlass::float_e4m3_t;
    constexpr auto kWarpgroupLayout = layout::get_sm90_moe_warpgroup_layout(
        BLOCK_M, BLOCK_N, kNumEpilogueWarpgroups);
    constexpr bool kSplitNWarpgroups = kWarpgroupLayout.split_n;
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
    constexpr bool kScatDispActive = ScatterPol::kScatDispActive;
    constexpr bool kHbmScatQueueActive = ScatterPol::kHbmQueueActive;
    constexpr bool kCombineSyncChunkActive = CombineSyncPol::kActive;
    constexpr bool kSmemStreamCombineActive =
        MegaMoEPhase::is_fused and kScatDispActive and (not kHbmScatQueueActive) and
        (not kCombineSyncChunkActive);
    constexpr uint32_t LOAD_BLOCK_M    = BLOCK_M;
    constexpr uint32_t kSwizzleAMode   = 128;
    constexpr uint32_t kGranK          = 128;          // L1 acts SF, weights SF
    constexpr uint32_t kL2ActsSFGranK  = 64;           // L2 acts SF (per-64 K, SM90 only)
    constexpr uint32_t kTMATileK       = 128;
    constexpr uint32_t kNumTMATilesPerStage = BLOCK_K / kTMATileK;
    constexpr uint32_t SMEM_A_SIZE_PER_STAGE = LOAD_BLOCK_M * BLOCK_K * sizeof(a_dtype_t);
    constexpr uint32_t kL2SFAHalfStride =
        math::constexpr_align<uint32_t>(BLOCK_M * sizeof(float), 128u) / sizeof(float);
    constexpr uint32_t kNumL2SFAKGroups = BLOCK_K / kL2ActsSFGranK;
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
    constexpr uint32_t kTailSFAHalfStride = kL2SFAHalfStride;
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
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx  = 1;
    constexpr uint32_t kAllWarpCombineBarrierIdx        = 8;
    constexpr uint32_t kNumCTAThreads =
        kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads;
    constexpr uint32_t kAllCombWarpsPerSM = kNumCTAThreads / 32u;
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
    constexpr uint32_t kPreGemmSyncThreads    = kWeaveSm90UseExpertCache
        ? (kNumDispatchThreads + 64u + kNumEpilogueThreads)
        : (kNumDispatchThreads + kNumEpilogueThreads);
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();
        SM90_MOE_PROF_TMA_OPEN(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaA);
        if constexpr (kWeaveSm90UseExpertCache) {
            ptx::sync_unaligned(kPreGemmSyncThreads, kDispatchWithEpilogueBarrierIdx);
        }
        // v10 all-warp head: pull this warp's opening token(s), then load tiles.
        run_all_warp_head(kWeaveSm90ProfTrackTmaA, lane_idx == 0u);

        // L2 readiness fast path (elected lane only): once this producer has
        // acquired "every L1 tile of the launch has published its output"
        // (+ one proxy fence), every later L2 tile is known ready and skips the
        // per-tile K-block bitmap acquire + fence.proxy.async.
        bool l1_all_done = false;
        uint32_t tail_pipe_idx = 0u;
        for_each_selected_block_role(
            0, lane_idx,
            [&](const bool& is_linear1_phase,
                const uint32_t& local_expert_idx,
                const uint32_t& num_k_blocks,
                const uint32_t& m_block_idx, const uint32_t& n_block_idx,
                const uint32_t& pool_block_idx, const uint32_t& valid_m) {
            const auto tensor_map_a_ptr = !is_linear1_phase
                ? &tensor_map_l2_acts : &tensor_map_l1_acts;
            const auto tensor_map_sfa_ptr = !is_linear1_phase
                ? &tensor_map_l2_acts_sf : &tensor_map_l1_acts_sf;

            const bool has_valid_m = valid_m > 0;
            SM90_MOE_PROF_TMA_A_COUNT_TILE(MegaMoEPhase, sm_idx, lane_idx, is_linear1_phase);

            // Wait for the pool to be ready (L1) or establish TMA async proxy visibility (Interleaved L2).
            if (has_valid_m) {
                if (is_linear1_phase) {
#if defined(SM90_MOE_PROF) && (SM90_MOE_PROF > 0)
                    uint64_t _weave_tw0 = 0ull;
                    if (lane_idx == 0u && sm90_weave_prof_raw_ptr != nullptr && sm_idx < kWeaveSm90ProfMaxSMs) {
                        _weave_tw0 = sm90_weave_prof_globaltimer_ns();
#if SM90_MOE_PROF == 1
                        sm90_weave_prof_emit_rec(SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhase), sm_idx,
                                          kWeaveSm90ProfTrackTmaA, _weave_tw0, kWeaveSm90EvWait, pool_block_idx);
#endif
                    }
#endif
                    const auto ptr = workspace.get_l1_full_count_ptr(pool_block_idx);
                    const auto expected = (kTailFuseMax > 0u and valid_m > BLOCK_M) ? BLOCK_M : valid_m;
                    while (ptx::ld_acq(ptr) != expected);
                    if constexpr (kTailFuseMax > 0u) {
                        if (valid_m > BLOCK_M) {
                            const auto ptr1 = workspace.get_l1_full_count_ptr(pool_block_idx + 1u);
                            const auto expected1 = valid_m - BLOCK_M;
                            while (ptx::ld_acq(ptr1) != expected1);
                        }
                    }
                    if constexpr (kWeaveSm90FastPull) {
                        if (cute::elect_one_sync()) {
                            asm volatile("fence.proxy.async.global;" ::: "memory");
                        }
                        __syncwarp();
                    }
#if defined(SM90_MOE_PROF) && (SM90_MOE_PROF > 0)
                    if (lane_idx == 0u && sm90_weave_prof_raw_ptr != nullptr && sm_idx < kWeaveSm90ProfMaxSMs) {
                        const uint64_t _weave_tw1 = sm90_weave_prof_globaltimer_ns();
                        auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhase);
                        _sl->sm[sm_idx].l1_pool_wait_ns += (_weave_tw1 - _weave_tw0);
#if SM90_MOE_PROF == 1
                        sm90_weave_prof_emit_rec(_sl, sm_idx, kWeaveSm90ProfTrackTmaA, _weave_tw1,
                                          kWeaveSm90EvWait | kWeaveSm90FiTagEnd, pool_block_idx);
#endif
                    }
#endif
                } else if constexpr (kWeaveSm90InterleaveActive and not kWeaveSm90KbDepInterleave) {
                    if (cute::elect_one_sync()) {
                        asm volatile("fence.proxy.async.global;" ::: "memory");
                    }
                    __syncwarp();
                }
            }
            SM90_MOE_PROF_TMA_TILE_LOAD_BEGIN(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaA,
                                         is_linear1_phase, local_expert_idx, m_block_idx, n_block_idx);
            // v10 L1->L2 dataflow: the per-(pool block) K-block readiness mask only
            // ever gains bits inside one launch, so the producer keeps the last
            // acquired mask in a register and re-polls global memory (plus one
            // fence.proxy.async) ONLY when the next K-block is not yet covered.
            // The old producer paid one gpu-scope acquire round trip and one proxy
            // fence per K-block, serializing ~0.7 us of global latency in front of
            // every L2 TMA issue (measured: interleave=5 4-6% slower than grid sync).
            uint32_t l2_ready_cache = 0u;
            const bool has_tail_box = (kTailFuseMax > 0u) and (valid_m > BLOCK_M);
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                empty_barriers[stage_idx]->wait(phase ^ 1);
                const uint32_t tail_slot = tail_pipe_idx & 1u;
                const uint32_t tail_phase = (tail_pipe_idx >> 1) & 1u;
                if constexpr (kTailFuseMax > 0u) {
                    if (has_tail_box) {
                        tail_empty_barriers[tail_slot]->wait(tail_phase ^ 1u);
                    }
                }

                if (cute::elect_one_sync()) {
                    if (has_valid_m) {
                    if constexpr (kWeaveSm90InterleaveActive and kWeaveSm90KbDepInterleave) {
                        if (not is_linear1_phase and not l1_all_done) {
                            const uint32_t req_bit = 1u << k_block_idx;
                            if ((l2_ready_cache & req_bit) == 0u and
                                ptx::ld_acq(workspace.get_l1_tiles_done_count_ptr()) ==
                                    smem_expert_cache->l1_tile_prefix[kNumExpertsPerRank]) {
                                // Every L1 tile of the launch has released its
                                // output: this acquire covers all K-blocks of all
                                // remaining L2 tiles (one proxy fence below).
                                l1_all_done = true;
                                l2_ready_cache = 0xffffffffu;
                                asm volatile("fence.proxy.async.global;" ::: "memory");
                            }
                            if ((l2_ready_cache & req_bit) == 0u) {
                                if constexpr (2u * L1_OUT_BLOCK_N == BLOCK_K) {
                                    do {
                                        l2_ready_cache = ptx::ld_acq(interleave_ready_mb_queue + pool_block_idx) &
                                                         ptx::ld_acq(interleave_l1_done_base + pool_block_idx);
                                    } while ((l2_ready_cache & req_bit) == 0u);
                                } else {
                                    do {
                                        l2_ready_cache = ptx::ld_acq(interleave_ready_mb_queue + pool_block_idx);
                                    } while ((l2_ready_cache & req_bit) == 0u);
                                }
                                asm volatile("fence.proxy.async.global;" ::: "memory");
                            }
                        }
                    }
                    const uint32_t m_idx = pool_block_idx * BLOCK_M;
                    const uint32_t k_idx = k_block_idx * BLOCK_K;
                    const uint32_t n_m_boxes = kWeaveSm90AdaptBm ? cute::max(1u, (valid_m + 15u) >> 4) : 1u;
                    const uint32_t act_tx_bytes = kWeaveSm90AdaptBm
                        ? kNumTMATilesPerStage * n_m_boxes * 16u * kTMATileK * sizeof(a_dtype_t)
                        : SMEM_A_SIZE_PER_STAGE;

                    // TMA load A. BK256 is two independently-swizzled BK128
                    // planes so each tensor-map box stays within one 128B atom.
                    // Adaptive BM_e loads only ceil(valid_m/16) 16-row boxes.
                    #pragma unroll
                    for (uint32_t k_tile = 0; k_tile < kNumTMATilesPerStage; ++ k_tile) {
                        if constexpr (kWeaveSm90AdaptBm) {
                            for (uint32_t mbx = 0; mbx < n_m_boxes; ++ mbx) {
                                tma::copy<kTMATileK, 16u, kSwizzleAMode, a_dtype_t>(
                                    tensor_map_a_ptr, full_barriers[stage_idx],
                                    smem_a[stage_idx] + k_tile * LOAD_BLOCK_M * kTMATileK + mbx * 16u * kTMATileK,
                                    k_idx + k_tile * kTMATileK, m_idx + mbx * 16u, 1);
                            }
                        } else {
                            tma::copy<kTMATileK, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(
                                tensor_map_a_ptr, full_barriers[stage_idx],
                                smem_a[stage_idx] + k_tile * LOAD_BLOCK_M * kTMATileK,
                                k_idx + k_tile * kTMATileK, m_idx, 1);
                        }
                    }
                    if constexpr (kTailFuseMax > 0u) {
                        if (has_tail_box) {
                            tma::copy<kTMATileK, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(
                                tensor_map_a_ptr, full_barriers[stage_idx],
                                smem_a_tail[tail_slot],
                                k_idx, m_idx + BLOCK_M, 1);
                        }
                    }

                    // TMA load SFA with A on the same producer warp.
                    const uint32_t st_mul = (kTailFuseMax > 0u and has_tail_box) ? 2u : 1u;
                    if (is_linear1_phase) {
                        // L1 SFA per-128: one vector per BK128 plane.
                        #pragma unroll
                        for (uint32_t sf_group = 0;
                             sf_group < BLOCK_K / kGranK; ++ sf_group) {
                            tma::copy<BLOCK_M, 1, 0, float>(
                                tensor_map_sfa_ptr, full_barriers[stage_idx],
                                smem_sfa[stage_idx] +
                                    sf_group * kL2SFAHalfStride,
                                m_idx,
                                k_block_idx * (BLOCK_K / kGranK) + sf_group,
                                1);
                            if constexpr (kTailFuseMax > 0u) {
                                if (has_tail_box) {
                                    tma::copy<BLOCK_M, 1, 0, float>(
                                        tensor_map_sfa_ptr, full_barriers[stage_idx],
                                        smem_sfa_tail[tail_slot] +
                                            sf_group * kTailSFAHalfStride,
                                        m_idx + BLOCK_M,
                                        k_block_idx * (BLOCK_K / kGranK) + sf_group,
                                        1);
                                }
                            }
                        }
                        full_barriers[stage_idx]->arrive_and_expect_tx(
                            st_mul * (act_tx_bytes +
                                (BLOCK_K / kGranK) * BLOCK_M * sizeof(float)));
                    } else {
                        // L2 SFA per-64: one TMA per scale group.
                        #pragma unroll
                        for (uint32_t sf_group = 0;
                             sf_group < kNumL2SFAKGroups; ++ sf_group) {
                            tma::copy<BLOCK_M, 1, 0, float>(
                                tensor_map_sfa_ptr, full_barriers[stage_idx],
                                smem_sfa[stage_idx] +
                                    sf_group * kL2SFAHalfStride,
                                m_idx,
                                k_block_idx * kNumL2SFAKGroups + sf_group,
                                1);
                            if constexpr (kTailFuseMax > 0u) {
                                if (has_tail_box) {
                                    tma::copy<BLOCK_M, 1, 0, float>(
                                        tensor_map_sfa_ptr, full_barriers[stage_idx],
                                        smem_sfa_tail[tail_slot] +
                                            sf_group * kTailSFAHalfStride,
                                        m_idx + BLOCK_M,
                                        k_block_idx * kNumL2SFAKGroups + sf_group,
                                        1);
                                }
                            }
                        }
                        full_barriers[stage_idx]->arrive_and_expect_tx(
                            st_mul * (act_tx_bytes +
                                kNumL2SFAKGroups * BLOCK_M * sizeof(float)));
                    }
                    } else {
                        full_barriers[stage_idx]->arrive();
                    }
                }
                __syncwarp();
                if constexpr (kTailFuseMax > 0u) {
                    if (has_tail_box) ++tail_pipe_idx;
                }
            }
            SM90_MOE_PROF_TMA_TILE_LOAD_END(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaA,
                                       is_linear1_phase, local_expert_idx, m_block_idx, n_block_idx);
        });
        if constexpr (kSmemStreamCombineActive) {
            // All loads are issued; join the whole-CTA leftover-Combine sweep so
            // the TMA-A track also closes in Reduce instead of idling.
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            SM90_MOE_PROF_TMA_COMB_BEGIN(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaA);
            run_stream_smem_tail_combine(warp_idx);
            SM90_MOE_PROF_TMA_COMB_END(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaA);
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
        } else if constexpr (kWeaveSm90AllIdleCombActive) {
            // All loads are issued; join the CTA-wide tail Combine rendezvous.
            // Dispatch/epilogue only arrive after the NVLink before-combine
            // barrier, so every peer's scatter is visible before we reduce.
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            SM90_MOE_PROF_TMA_COMB_BEGIN(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaA);
            run_all_idle_reg_combine(sm_idx * kAllCombWarpsPerSM + warp_idx,
                                     kNumSMs * kAllCombWarpsPerSM);
            SM90_MOE_PROF_TMA_COMB_END(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaA);
        }
        SM90_MOE_PROF_TMA_CLOSE(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaA);

}

