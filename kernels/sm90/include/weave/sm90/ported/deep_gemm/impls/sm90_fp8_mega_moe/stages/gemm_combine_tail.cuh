#pragma once

// SM90 MegaMoE semantic stage: streaming / chunked / flattened tail Combine after GEMM2.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_await_policy_epoch, typename T_combine_barriers, typename T_combine_token_buffer, typename T_epilogue_thread_idx, typename T_epilogue_warp_idx, typename T_epilogue_wg_idx, typename T_input_topk_idx_buffer, typename T_lane_idx, typename T_num_tokens, typename T_run_all_idle_reg_combine, typename T_run_stream_smem_tail_combine, typename T_scat_meta_ptr, typename T_sm_idx, typename T_stream_reduce_token_range, typename T_sym_buffer, typename T_warp_idx_in_wg, typename T_weave_control, typename T_workspace, typename T_y>
__device__ __forceinline__ void weave_sm90_gemm_combine_tail(
    T_await_policy_epoch& await_policy_epoch, T_combine_barriers& combine_barriers, T_combine_token_buffer& combine_token_buffer, T_epilogue_thread_idx& epilogue_thread_idx, T_epilogue_warp_idx& epilogue_warp_idx, T_epilogue_wg_idx& epilogue_wg_idx, T_input_topk_idx_buffer& input_topk_idx_buffer, T_lane_idx& lane_idx, T_num_tokens& num_tokens, T_run_all_idle_reg_combine& run_all_idle_reg_combine, T_run_stream_smem_tail_combine& run_stream_smem_tail_combine, T_scat_meta_ptr& scat_meta_ptr, T_sm_idx& sm_idx, T_stream_reduce_token_range& stream_reduce_token_range, T_sym_buffer& sym_buffer, T_warp_idx_in_wg& warp_idx_in_wg, T_weave_control& weave_control, T_workspace& workspace, T_y& y) {
    constexpr uint32_t L2_SHAPE_N = kHidden;
    constexpr uint32_t kNumDispatchWarps = kNumDispatchThreads / 32;
    constexpr uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4;
    constexpr uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks;
    constexpr auto fp8_token_layout              = layout::Data(kHidden);
    constexpr uint32_t kCombineElementBytes = sizeof(nv_bfloat16);
    using a_dtype_t = cutlass::float_e4m3_t;
    using b_dtype_t = cutlass::float_e4m3_t;
    constexpr auto kWarpgroupLayout = layout::get_sm90_moe_warpgroup_layout(
        BLOCK_M, BLOCK_N, kNumEpilogueWarpgroups);
    constexpr bool kSplitNWarpgroups = kWarpgroupLayout.split_n;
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
    constexpr uint32_t kTotalStreamWarps = kNumSMs * (kNumEpilogueWarps + kNumReduceWarps);
    constexpr uint32_t kCombineSyncChunk = CombineSyncPol::kChunkTokens > 0u ? CombineSyncPol::kChunkTokens : 32u;
    constexpr uint32_t kDispatchActiveSms = DispatchSmPol::kActiveSms;
    constexpr bool kDirectL2Scatter =
        (!kSwapABActive) && (!kScatterOwnerComm) && MegaMoEPhase::direct_l2_scatter && WG_BLOCK_N == 128;
    constexpr uint32_t LOAD_BLOCK_M    = BLOCK_M;
    constexpr uint32_t LOAD_BLOCK_N    = BLOCK_N;
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    constexpr uint32_t SMEM_EXPERT_COUNT_SIZE =
        math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment);
    constexpr uint32_t SMEM_SEND_BUFFER_SIZE =
        math::constexpr_align(fp8_token_layout.get_num_bytes() * kNumDispatchWarps, kSharedMemoryAlignment);
    constexpr uint32_t SMEM_A_SIZE_PER_STAGE = LOAD_BLOCK_M * BLOCK_K * sizeof(a_dtype_t);
    constexpr uint32_t SMEM_B_SIZE_PER_STAGE = LOAD_BLOCK_N * BLOCK_K * sizeof(b_dtype_t);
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
    constexpr bool kDedupScatActive =
        kHbmScatQueueActive or
        ((not kWeaveSm90InterleaveActive) and (not kWeaveSm90ScatterRoleDisp) and
         kWeaveSm90DedupScatReq and (not kDirectL2Scatter) and
         (kNumMaxPoolTokens >= 2u * kNumRanks * kNumMaxTokensPerRank) and
         ((L2_SHAPE_N / WG_BLOCK_N) <= kNumExpertsPerRank * 6u));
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
    constexpr bool kWeaveSm90AllIdleCombActive =
        kWeaveSm90AllIdleCombReq and MegaMoEPhase::is_fused and kWeaveSm90FastComb and kWeaveSm90RegComb and
        (not kCombineSyncChunkActive) and (not kSmemStreamCombineActive) and
        (not kHbmScatQueueActive) and ((kHidden % 512u) == 0u);
    constexpr bool kEarlyStreamReduceActive = WEAVE_EARLY_STREAM_REDUCE != 0;
    constexpr uint32_t SMEM_BEFORE_BARRIER_SIZE =
        SMEM_DISPATCH_TOTAL_SIZE + SMEM_CD_SIZE +
        kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE);
    constexpr uint32_t kCombineInputHiddenBytes = kHidden * kCombineElementBytes;
    constexpr uint32_t kCombineOutputHiddenBytes = kHidden * sizeof(nv_bfloat16);
    constexpr uint32_t kCombineNumChunks = layout::get_sm90_moe_combine_num_chunks(
        kHidden, kNumEpilogueWarps, SMEM_BEFORE_BARRIER_SIZE,
        kCombineElementBytes, sizeof(nv_bfloat16));
    constexpr uint32_t kCombineChunkElems = kHidden / kCombineNumChunks;
    constexpr uint32_t kCombineInputChunkBytes =
        kCombineInputHiddenBytes / kCombineNumChunks;
    constexpr uint32_t kCombineOutputChunkBytes =
        kCombineOutputHiddenBytes / kCombineNumChunks;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx  = 1;
    constexpr uint32_t kEpilogueFullBarrierIdx          = 2;
    constexpr uint32_t kAllWarpCombineBarrierIdx        = 8;
    constexpr uint32_t kBeforeCombineReduceBarrierTag   = 2;
    constexpr uint32_t kNumCTAThreads =
        kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads;
    constexpr uint32_t kAllCombWarpsPerSM = kNumCTAThreads / 32u;
    constexpr uint32_t kEpilogueGridSyncIndex = 1;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];
        // Combine
        if constexpr (kSmemStreamCombineActive) {
            // Zero-grid_sync Scatter -> Combine handoff.  This CTA's own last
            // GEMM2 tile has been handed to its scatter warps (scat_meta.w = 1
            // above, ordered by the post-terminate Dispatch<->Epilogue
            // rendezvous), so the whole CTA meets at the CTA-local all-warp
            // barrier and enters the ready-gated tail at once: NO all-SM grid
            // sync and NO cross-rank before-combine NVLink barrier.  Every item
            // is reduced only after its arrival counter (published by the
            // peers' scatter warps) shows all of its top-k rows.
            const uint32_t epi_warp_in_cta =
                kNumDispatchWarps + kNumMMANonEpilogueWarps + epilogue_warp_idx;
            SM90_MOE_PROF_CHUNKED_COMBINE_BEGIN(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
            // Release the mid-kernel Reduce warps (WEAVE_REDUCE_WARPS > 0) from
            // their streaming sweep (they poll scat_meta.w >= 2); the scatter
            // warps read scat_meta for the last time before the post-terminate
            // rendezvous, so overwriting it here is race-free.
            if (epilogue_warp_idx == 0 and lane_idx == 0)
                ptx::st_shared(scat_meta_ptr, 0u, 0u, 0u, 2u);
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            run_stream_smem_tail_combine(epi_warp_in_cta);
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            // Paired with dispatch's post-tail sync: it may now clean workspace.
            ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
        } else if constexpr (not kCombineSyncChunkActive) {
            // NVLink barrier first: signals remote ranks that this rank's GEMM
            // outputs (NVLink scatter targets) are fully written.
            SM90_MOE_PROF_BEFORE_BAR2(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
            comm::nvlink_barrier<
                kNumRanks, kNumSMs, kNumEpilogueThreads,
                kEpilogueGridSyncIndex, kBeforeCombineReduceBarrierTag,
                comm::BarrierTimeoutPolicy::TrapOnly>(
                workspace, sym_buffer, sm_idx, epilogue_thread_idx,
                [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); }
            );
            SM90_MOE_PROF_AFTER_BAR2(MegaMoEPhase, sm_idx, epilogue_thread_idx);
            // Sync with dispatch (paired with dispatch's pre-cleanup sync) so that
            // dispatch may now safely clean workspace state.
            ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
            SM90_MOE_PROF_COMBINE_BEGIN(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
        }

        constexpr uint32_t kNumChunks = kCombineNumChunks;
        constexpr uint32_t kInputChunkBytes = kCombineInputChunkBytes;
        constexpr uint32_t kOutputChunkBytes = kCombineOutputChunkBytes;
        constexpr uint32_t kElemsPerVector = 8;
        constexpr uint32_t kInputVectorBytes = kElemsPerVector * kCombineElementBytes;
        constexpr uint32_t kNumVectorsPerLane =
            kCombineChunkElems / (32 * kElemsPerVector);
        constexpr uint32_t kNumBF16PairsPerVector = kElemsPerVector / 2;
        DG_STATIC_ASSERT(kInputChunkBytes % 16 == 0,
                         "Combine input chunk must be TMA-aligned");
        DG_STATIC_ASSERT(kOutputChunkBytes % 16 == 0,
                         "Combine output chunk must be TMA-aligned");
        DG_STATIC_ASSERT(kCombineChunkElems % (32 * kElemsPerVector) == 0,
                         "Combine chunk must distribute evenly across a warp");
        DG_STATIC_ASSERT(kNumTopk <= 32, "Top-k must fit in a single warp");

        const auto combine_load_buffer = utils::PatternVisitor([&](const uint32_t& i) {
            return math::advance_ptr<uint8_t>(
                smem_buffer,
                (epilogue_warp_idx + i * kNumEpilogueWarps) * kInputChunkBytes);
        });
        const auto combine_store_buffer = math::advance_ptr<uint4>(smem_buffer,
            2 * kNumEpilogueWarps * kInputChunkBytes +
                epilogue_warp_idx * kOutputChunkBytes);

        auto combine_load_barriers = utils::PatternVisitor([&](const uint32_t& i) {
            return combine_barriers[i + epilogue_warp_idx * 2];
        });

        uint32_t combine_phase = 0;
        uint32_t load_stage_idx = 0;

        const auto compute_token_combine_mask = [&](const uint32_t& token_idx) -> uint32_t {
            return weave_sm90_compute_token_combine_mask<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(input_topk_idx_buffer), decltype(lane_idx), decltype(sym_buffer)>(token_idx, input_topk_idx_buffer, lane_idx, sym_buffer);
        };


        if constexpr (kSmemStreamCombineActive) {
            // Already reduced above: mid-kernel sweep + whole-CTA leftover pass.
        } else if constexpr (kCombineSyncChunkActive) {
            // Chunked Dedup Combine Sync: stream Combine Reduce per G-token chunk
            // as soon as all contributing ranks have sent their deduplicated rows,
            // overlapping directly with tail Scatter with zero global barrier!
            // The per-chunk (token, sub-chunk) work partition is shared with the
            // WEAVE_REDUCE_WARPS streaming Reduce warps (see stream_reduce_token_range).
            // Tier-3 gate: when CTA-0 disables the dedicated Reduce lanes, the
            // epilogue warps cover every item with the epi-only stride.
            const uint32_t my_warp_gid = sm_idx * kNumEpilogueWarps + epilogue_warp_idx;
            if constexpr (kAllWarpHead)
                (void)await_policy_epoch();
            const uint32_t stream_stride = weave::stream_reduce_stride(
                weave_control, kTotalStreamWarps, kNumSMs * kNumEpilogueWarps);
            const uint32_t num_chunks = math::ceil_div(num_tokens, kCombineSyncChunk);
            bool prof_started = false;

            for (uint32_t c_base = 0u; c_base < num_chunks; c_base += 64u) {
                const uint32_t n_batch = cute::min(64u, num_chunks - c_base);
                uint64_t pending = (n_batch == 64u) ? ~0ull : ((1ull << n_batch) - 1ull);
                while (pending != 0ull) {
                    bool progressed = false;
                    uint64_t scan = pending;
                    while (scan != 0ull) {
                        const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(scan)) - 1);
                        scan &= (scan - 1ull);
                        const uint32_t c = c_base + bit;
                        uint32_t is_ready = 0u;
                        if (lane_idx == 0u) {
                            uint32_t cur = 0u;
                            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                                         : "=r"(cur)
                                         : "l"(workspace.get_combine_chunk_ready_ptr(c))
                                         : "memory");
                            const uint32_t tgt = *workspace.get_combine_chunk_target_ptr(c);
                            is_ready = (cur >= tgt) ? 1u : 0u;
                        }
                        is_ready = __shfl_sync(0xffffffffu, is_ready, 0);
                        if (is_ready) {
                            if (not prof_started) {
                                prof_started = true;
                                SM90_MOE_PROF_CHUNKED_COMBINE_BEGIN(
                                    MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
                            }
                            pending &= ~(1ull << bit);
                            progressed = true;
                            const uint32_t tok_lo = c * kCombineSyncChunk;
                            const uint32_t tok_hi = cute::min(tok_lo + kCombineSyncChunk, num_tokens);
                            stream_reduce_token_range(my_warp_gid, tok_lo, tok_hi, stream_stride);
                        }
                    }
                    if (not progressed) {
                        __nanosleep(200);
                    }
                }
            }
            if (not prof_started) {
                SM90_MOE_PROF_CHUNKED_COMBINE_BEGIN(
                    MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
            }
        } else if constexpr (kWeaveSm90AllIdleCombActive) {
            // The NVLink before-combine barrier + dispatch sync above already
            // ordered every peer scatter; rendezvous with the frontend warps
            // so the whole CTA reduces with one shared work partition.
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            run_all_idle_reg_combine(
                sm_idx * kAllCombWarpsPerSM + kNumDispatchWarps + kNumMMANonEpilogueWarps + epilogue_warp_idx,
                kNumSMs * kAllCombWarpsPerSM);
        } else if constexpr (kWeaveSm90FastComb or kEarlyStreamReduceActive) {
            constexpr uint32_t kTotalEpiWarps = kNumSMs * kNumEpilogueWarps;
            constexpr uint32_t kFineChunks = kHidden / 256u;
            if constexpr (kWeaveSm90RegComb) {
                constexpr uint32_t kHalfFineCand =
                    ((kHidden / 256u) % 2u == 0u) ? (kHidden / 512u) : kFineChunks;
                constexpr uint32_t kDualVecChunks =
                    (kHalfFineCand >= kNumChunks) ? kHalfFineCand : kFineChunks;
                if (num_tokens * kFineChunks <= kTotalEpiWarps) {
                    weave_sm90_run_flattened_combine<
MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kFineChunks, kFineChunks,
                        kWeaveSm90RegComb, kDedupScatActive, kHbmScatQueueActive,
                        kCombineInputHiddenBytes, kCombineOutputHiddenBytes,
                        kInputChunkBytes, kOutputChunkBytes, kElemsPerVector,
                        kNumBF16PairsPerVector, kCombineElementBytes,
                        kCombineInputChunkBytes, kCombineOutputChunkBytes>(
                        compute_token_combine_mask, workspace, combine_token_buffer, sym_buffer,
                        input_topk_idx_buffer, combine_store_buffer, y, num_tokens, sm_idx,
                        epilogue_warp_idx, lane_idx);

                } else if (kWeaveSm90RegCombMode >= 2 or num_tokens * 2u <= kTotalEpiWarps) {
                    weave_sm90_run_flattened_combine<
MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kDualVecChunks, kDualVecChunks,
                        kWeaveSm90RegComb, kDedupScatActive, kHbmScatQueueActive,
                        kCombineInputHiddenBytes, kCombineOutputHiddenBytes,
                        kInputChunkBytes, kOutputChunkBytes, kElemsPerVector,
                        kNumBF16PairsPerVector, kCombineElementBytes,
                        kCombineInputChunkBytes, kCombineOutputChunkBytes>(
                        compute_token_combine_mask, workspace, combine_token_buffer, sym_buffer,
                        input_topk_idx_buffer, combine_store_buffer, y, num_tokens, sm_idx,
                        epilogue_warp_idx, lane_idx);

                } else {
                    weave_sm90_run_flattened_combine<
MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kNumChunks, kNumChunks,
                        kWeaveSm90RegComb, kDedupScatActive, kHbmScatQueueActive,
                        kCombineInputHiddenBytes, kCombineOutputHiddenBytes,
                        kInputChunkBytes, kOutputChunkBytes, kElemsPerVector,
                        kNumBF16PairsPerVector, kCombineElementBytes,
                        kCombineInputChunkBytes, kCombineOutputChunkBytes>(
                        compute_token_combine_mask, workspace, combine_token_buffer, sym_buffer,
                        input_topk_idx_buffer, combine_store_buffer, y, num_tokens, sm_idx,
                        epilogue_warp_idx, lane_idx);

                }
            } else {
                constexpr uint32_t kMedCandidate =
                    ((kHidden / 256u) % 4u == 0u) ? 4u : (((kHidden / 256u) % 2u == 0u) ? 2u : 1u);
                constexpr uint32_t kMedChunks = kMedCandidate > kNumChunks ? kMedCandidate : kNumChunks;

                if (num_tokens * kMedChunks <= kTotalEpiWarps / 2u) {
                    weave_sm90_run_flattened_combine<
MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kFineChunks, kFineChunks,
                        kWeaveSm90RegComb, kDedupScatActive, kHbmScatQueueActive,
                        kCombineInputHiddenBytes, kCombineOutputHiddenBytes,
                        kInputChunkBytes, kOutputChunkBytes, kElemsPerVector,
                        kNumBF16PairsPerVector, kCombineElementBytes,
                        kCombineInputChunkBytes, kCombineOutputChunkBytes>(
                        compute_token_combine_mask, workspace, combine_token_buffer, sym_buffer,
                        input_topk_idx_buffer, combine_store_buffer, y, num_tokens, sm_idx,
                        epilogue_warp_idx, lane_idx);

                } else if (num_tokens * kNumChunks < kTotalEpiWarps) {
                    weave_sm90_run_flattened_combine<
MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kMedChunks, kMedChunks,
                        kWeaveSm90RegComb, kDedupScatActive, kHbmScatQueueActive,
                        kCombineInputHiddenBytes, kCombineOutputHiddenBytes,
                        kInputChunkBytes, kOutputChunkBytes, kElemsPerVector,
                        kNumBF16PairsPerVector, kCombineElementBytes,
                        kCombineInputChunkBytes, kCombineOutputChunkBytes>(
                        compute_token_combine_mask, workspace, combine_token_buffer, sym_buffer,
                        input_topk_idx_buffer, combine_store_buffer, y, num_tokens, sm_idx,
                        epilogue_warp_idx, lane_idx);

                } else {
                    weave_sm90_run_flattened_combine<
MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kNumChunks, kNumChunks,
                        kWeaveSm90RegComb, kDedupScatActive, kHbmScatQueueActive,
                        kCombineInputHiddenBytes, kCombineOutputHiddenBytes,
                        kInputChunkBytes, kOutputChunkBytes, kElemsPerVector,
                        kNumBF16PairsPerVector, kCombineElementBytes,
                        kCombineInputChunkBytes, kCombineOutputChunkBytes>(
                        compute_token_combine_mask, workspace, combine_token_buffer, sym_buffer,
                        input_topk_idx_buffer, combine_store_buffer, y, num_tokens, sm_idx,
                        epilogue_warp_idx, lane_idx);

                }
            }
        } else {
            for (uint32_t token_idx = sm_idx * kNumEpilogueWarps + epilogue_warp_idx;
                 token_idx < num_tokens;
                 token_idx += kNumSMs * kNumEpilogueWarps) {
                const uint32_t total_mask = compute_token_combine_mask(token_idx);

                for (uint32_t chunk = 0; chunk < kNumChunks; ++ chunk) {
                    const uint32_t input_chunk_byte_offset = chunk * kInputChunkBytes;
                    const uint32_t output_chunk_byte_offset = chunk * kOutputChunkBytes;

                    uint32_t mask = total_mask;
                    const auto move_mask_and_load = [&](const uint32_t& i) {
                        if (mask) {
                            const uint32_t slot_idx = __ffs(mask) - 1;
                            mask ^= 1 << slot_idx;
                            __syncwarp();
                            if (cute::elect_one_sync()) {
                                const auto src_ptr = math::advance_ptr<uint8_t>(
                                    combine_token_buffer.get_rank_buffer(slot_idx)
                                                        .get_data_buffer(token_idx).get_base_ptr(),
                                    input_chunk_byte_offset);
                                ptx::tma_load_1d(
                                    combine_load_buffer[i], src_ptr,
                                    combine_load_barriers[i], kInputChunkBytes);
                                ptx::mbarrier_arrive_and_set_tx(
                                    combine_load_barriers[i], kInputChunkBytes);
                            }
                            __syncwarp();
                            return true;
                        }
                        return false;
                    };

                    bool do_reduce = move_mask_and_load(load_stage_idx);

                    float2 reduced[kNumVectorsPerLane * kNumBF16PairsPerVector] = {};
                    while (do_reduce) {
                        do_reduce = move_mask_and_load(load_stage_idx ^ 1);
                        combine_load_barriers[load_stage_idx]->wait(combine_phase);
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumVectorsPerLane; ++ j) {
                            const uint32_t vector_idx = j * 32 + lane_idx;
                            const auto packed = *reinterpret_cast<const uint4*>(
                                combine_load_buffer[load_stage_idx] +
                                vector_idx * kInputVectorBytes);
                            const auto bf16_values =
                                reinterpret_cast<const nv_bfloat162*>(&packed);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                ptx::accumulate(
                                    reduced[j * kNumBF16PairsPerVector + l],
                                    bf16_values[l]);
                        }
                        combine_phase ^= load_stage_idx;
                        load_stage_idx ^= 1;
                    }

                    #pragma unroll
                    for (uint32_t j = 0; j < kNumVectorsPerLane; ++ j) {
                        uint4 casted;
                        auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                        #pragma unroll
                        for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                            casted_bf16[l] = __float22bfloat162_rn(
                                reduced[j * kNumBF16PairsPerVector + l]);

                        if (j == 0) {
                            ptx::tma_store_wait<0>();
                            __syncwarp();
                        }
                        ptx::st_shared(combine_store_buffer + j * 32 + lane_idx,
                                       casted.x, casted.y, casted.z, casted.w);
                    }
                    __syncwarp();

                    if (cute::elect_one_sync()) {
                        cute::tma_store_fence();
                        ptx::tma_store_1d(
                            math::advance_ptr(
                                y,
                                static_cast<uint64_t>(token_idx) * kCombineOutputHiddenBytes +
                                    output_chunk_byte_offset),
                            combine_store_buffer, kOutputChunkBytes);
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }
            }
        }
        SM90_MOE_PROF_COMBINE_END_AND_CLOSE(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
        if constexpr (kCombineSyncChunkActive) {
            ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
        }
}

