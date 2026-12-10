#pragma once

// SM90 MegaMoE semantic stage: per-tile GEMM mainloop + L1 SwiGLU / L2 scatter epilogue.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t WG_SMEM_CD_L1_STRIDE_N, typename T_advance_pipeline, typename T_arrive_empty_barrier, typename T_arrive_tail_empty_barrier, typename T_col_idx, typename T_combine_token_buffer, typename T_epilogue_thread_idx, typename T_epilogue_warp_idx, typename T_epilogue_wg_idx, typename T_full_barriers, typename T_get_scat_l2_elem_idx, typename T_hbm_chunk_count_base, typename T_hbm_chunks_done_base, typename T_hbm_enqueue_descriptor, typename T_hbm_max_chunks, typename T_hbm_scatter_slot_idx, typename T_hbm_stage_base, typename T_interleave_l1_done_base, typename T_interleave_ready_mb_queue, typename T_interleave_wave_cursor_base, typename T_is_linear1_phase, typename T_l1_tma_pending, typename T_l1_token_buffer, typename T_l1_topk_weights_buffer, typename T_l1_weights_sf, typename T_l2_sf_buffer, typename T_l2_weights_sf, typename T_lane_idx, typename T_local_expert_idx, typename T_m_block_idx, typename T_math_scat_phase, typename T_math_tail_pipe_idx, typename T_n_block_idx, typename T_num_k_blocks, typename T_phase, typename T_pool_block_idx, typename T_r_0, typename T_r_1, typename T_row_idx, typename T_scat_ever_used, typename T_scat_free_bar, typename T_scat_meta_ptr, typename T_scat_ready_bar, typename T_scat_slot_free, typename T_sm_idx, typename T_smem_a, typename T_smem_a_tail, typename T_smem_b, typename T_smem_cd_base, typename T_smem_cd_l1, typename T_smem_cd_l2, typename T_smem_cd_swap_l1_fp32, typename T_smem_cd_swap_l1_fp8, typename T_smem_expert_cache, typename T_smem_scat_l2, typename T_smem_sfa, typename T_smem_sfa_tail, typename T_stage_idx, typename T_sym_buffer, typename T_tensor_map_l1_output, typename T_valid_m, typename T_warp_idx_in_wg, typename T_workspace>
__device__ __forceinline__ void weave_sm90_gemm_tile(
    T_advance_pipeline& advance_pipeline, T_arrive_empty_barrier& arrive_empty_barrier, T_arrive_tail_empty_barrier& arrive_tail_empty_barrier, T_col_idx& col_idx, T_combine_token_buffer& combine_token_buffer, T_epilogue_thread_idx& epilogue_thread_idx, T_epilogue_warp_idx& epilogue_warp_idx, T_epilogue_wg_idx& epilogue_wg_idx, T_full_barriers& full_barriers, T_get_scat_l2_elem_idx& get_scat_l2_elem_idx, T_hbm_chunk_count_base& hbm_chunk_count_base, T_hbm_chunks_done_base& hbm_chunks_done_base, T_hbm_enqueue_descriptor& hbm_enqueue_descriptor, T_hbm_max_chunks& hbm_max_chunks, T_hbm_scatter_slot_idx& hbm_scatter_slot_idx, T_hbm_stage_base& hbm_stage_base, T_interleave_l1_done_base& interleave_l1_done_base, T_interleave_ready_mb_queue& interleave_ready_mb_queue, T_interleave_wave_cursor_base& interleave_wave_cursor_base, T_is_linear1_phase& is_linear1_phase, T_l1_tma_pending& l1_tma_pending, T_l1_token_buffer& l1_token_buffer, T_l1_topk_weights_buffer& l1_topk_weights_buffer, T_l1_weights_sf& l1_weights_sf, T_l2_sf_buffer& l2_sf_buffer, T_l2_weights_sf& l2_weights_sf, T_lane_idx& lane_idx, T_local_expert_idx& local_expert_idx, T_m_block_idx& m_block_idx, T_math_scat_phase& math_scat_phase, T_math_tail_pipe_idx& math_tail_pipe_idx, T_n_block_idx& n_block_idx, T_num_k_blocks& num_k_blocks, T_phase& phase, T_pool_block_idx& pool_block_idx, T_r_0& r_0, T_r_1& r_1, T_row_idx& row_idx, T_scat_ever_used& scat_ever_used, T_scat_free_bar& scat_free_bar, T_scat_meta_ptr& scat_meta_ptr, T_scat_ready_bar& scat_ready_bar, T_scat_slot_free& scat_slot_free, T_sm_idx& sm_idx, T_smem_a& smem_a, T_smem_a_tail& smem_a_tail, T_smem_b& smem_b, T_smem_cd_base& smem_cd_base, T_smem_cd_l1& smem_cd_l1, T_smem_cd_l2& smem_cd_l2, T_smem_cd_swap_l1_fp32& smem_cd_swap_l1_fp32, T_smem_cd_swap_l1_fp8& smem_cd_swap_l1_fp8, T_smem_expert_cache& smem_expert_cache, T_smem_scat_l2& smem_scat_l2, T_smem_sfa& smem_sfa, T_smem_sfa_tail& smem_sfa_tail, T_stage_idx& stage_idx, T_sym_buffer& sym_buffer, T_tensor_map_l1_output& tensor_map_l1_output, T_valid_m& valid_m, T_warp_idx_in_wg& warp_idx_in_wg, T_workspace& workspace) {
    constexpr uint32_t L1_SHAPE_N = kIntermediateHidden * 2;
    constexpr uint32_t L2_SHAPE_N = kHidden;
    constexpr uint32_t kNumDispatchWarps = kNumDispatchThreads / 32;
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4;
    constexpr uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks;
    constexpr auto fp8_token_layout              = layout::Data(kHidden);
    constexpr uint32_t kCombineElementBytes = sizeof(nv_bfloat16);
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
    constexpr uint32_t kSwapABTokenChunks = BLOCK_M / 8;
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
    constexpr bool kHbmScatQueueReq = ScatterPol::kHbmRequested;
    constexpr bool kScatterOwnerComm = ScatterPol::kCommOwned;
    constexpr bool kWeaveSm90ScatterRoleDisp = ScatterPol::kCommOwned;
    constexpr bool kScatDispActive = ScatterPol::kScatDispActive;
    constexpr bool kHbmScatQueueActive = ScatterPol::kHbmQueueActive;
    constexpr bool kScatStagingInDispatch =
        MegaMoEPhase::is_fused and kScatDispActive and (not kHbmScatQueueActive);
    constexpr bool kDirectL2Scatter =
        (!kSwapABActive) && (!kScatterOwnerComm) && MegaMoEPhase::direct_l2_scatter && WG_BLOCK_N == 128;
    constexpr bool kBF16ScaledAccum = kBF16ScaledAccumRequested;
    using L1WGMMA = typename mma::sm90::FP8MMASelector<WG_BLOCK_N>::type;
    constexpr uint32_t kL2ActsSFGranK  = 64;           // L2 acts SF (per-64 K, SM90 only)
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    constexpr uint32_t SMEM_EXPERT_COUNT_SIZE =
        math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment);
    constexpr uint32_t SMEM_SEND_BUFFER_SIZE =
        math::constexpr_align(fp8_token_layout.get_num_bytes() * kNumDispatchWarps, kSharedMemoryAlignment);
    constexpr uint32_t kL2SFAHalfStride =
        math::constexpr_align<uint32_t>(BLOCK_M * sizeof(float), 128u) / sizeof(float);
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
    constexpr uint32_t kScatL2RawBytes =
        kNumEpilogueWarpgroups * WG_BLOCK_M * kL2SmemStrideN * kCombineElementBytes;
    constexpr uint32_t SMEM_DISPATCH_TOTAL_SIZE = kScatStagingInDispatch
        ? cute::max(SMEM_DISPATCH_BASE_SIZE,
                    math::constexpr_align<uint32_t>(kScatL2RawBytes, kSharedMemoryAlignment))
        : SMEM_DISPATCH_BASE_SIZE;
    constexpr uint32_t SMEM_CD_SWAP_L1_FP32_SIZE =
        kSwapABActive ? BLOCK_M * L1_OUT_BLOCK_N * sizeof(float) : 0u;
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
#if defined(SM90_MOE_HYBRID_TAIL) && (SM90_MOE_HYBRID_TAIL > 0)
    constexpr uint32_t kHybridTailMax =
        kHybridTailEligible ? static_cast<uint32_t>(SM90_MOE_HYBRID_TAIL) : 0u;
#else
    constexpr uint32_t kHybridTailMax = 0u;
#endif
#if defined(SM90_MOE_TAIL_FUSE_MAX) && (SM90_MOE_TAIL_FUSE_MAX > 0)
    constexpr uint32_t kTailFuseMax =
        (kHybridTailEligible and kWeaveSm90UseExpertCache and (kWeaveSm90Mcast == 1u))
            ? static_cast<uint32_t>(SM90_MOE_TAIL_FUSE_MAX) : 0u;
#else
    constexpr uint32_t kTailFuseMax = 0u;
#endif
#if defined(SM90_MOE_FP32_PIPE) && (SM90_MOE_FP32_PIPE > 0)
    constexpr int kWeaveSm90Fp32Pipe =
        (kHybridTailEligible and not kBF16ScaledAccum) ? SM90_MOE_FP32_PIPE : 0;
#else
    constexpr int kWeaveSm90Fp32Pipe = 0;
#endif
#if defined(SM90_MOE_DEFER_L1_TMA) && SM90_MOE_DEFER_L1_TMA
    constexpr bool kWeaveSm90DeferL1Tma =
        (not MegaMoEPhase::is_fused) and MegaMoEPhase::runs_linear1 and kSplitNWarpgroups and not kSwapABActive;
#else
    constexpr bool kWeaveSm90DeferL1Tma = false;
#endif
#if defined(SM90_MOE_SWAP_PIPE) && SM90_MOE_SWAP_PIPE
    constexpr bool kWeaveSm90SwapPipe = true;
#else
    constexpr bool kWeaveSm90SwapPipe = false;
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
#if defined(SM90_MOE_FAST_SWAP_EPI) && SM90_MOE_FAST_SWAP_EPI
    constexpr bool kWeaveSm90FastSwapEpi = true;
#else
    constexpr bool kWeaveSm90FastSwapEpi = false;
#endif
    constexpr uint32_t kEpilogueFullBarrierIdx          = 2;
    constexpr uint32_t kEpilogueWGBarrierStartIdx       = 3;
    constexpr uint32_t kHbmScatterChunks = kHidden / WG_BLOCK_N;
            const uint32_t m_idx = pool_block_idx * BLOCK_M;
            const uint32_t epilogue_wg_m_idx = epilogue_wg_idx / kWarpgroupSplitN;
            const uint32_t epilogue_wg_n_idx = epilogue_wg_idx - epilogue_wg_m_idx * kWarpgroupSplitN;
            const uint32_t wg_n_idx = epilogue_wg_n_idx * WG_BLOCK_N;
            const uint32_t wg_l1_out_n_idx = epilogue_wg_n_idx * WG_L1_OUT_BLOCK_N;
            const uint32_t n_idx = n_block_idx * BLOCK_N + wg_n_idx;
            const uint32_t row_block_offset = epilogue_wg_m_idx * WG_BLOCK_M;
            const uint32_t smem_cd_l1_wg_offset = kSplitNWarpgroups ? 0 :
                epilogue_wg_idx * WG_BLOCK_M * WG_L1_OUT_BLOCK_N;
            const uint32_t row_offset_r0 = row_block_offset + r_0;
            const uint32_t row_offset_r1 = row_block_offset + r_1;
            const bool valid_r0 = row_offset_r0 < valid_m;
            const bool valid_r1 = row_offset_r1 < valid_m;
            // GEMM
            using WGMMA = L1WGMMA;
            constexpr uint32_t kAccumPerThread =
                (kSwapABActive and BLOCK_M == 16) ? 8u :
                ((kSwapABActive and BLOCK_M == 32) ? 16u : WGMMA::kNumAccum);
            float final_accum[kAccumPerThread];
            if constexpr (not kBF16ScaledAccum) {
                #pragma unroll
                for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                    final_accum[i] = 0.0f;
            }
            float accum[kAccumPerThread];


            const auto run_bk256_gemm_loop = [&]() {
                weave_sm90_run_bk256_gemm_loop<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kAccumPerThread, decltype(accum), decltype(advance_pipeline), decltype(arrive_empty_barrier), decltype(col_idx), decltype(final_accum), decltype(full_barriers), decltype(is_linear1_phase), decltype(l1_weights_sf), decltype(l2_weights_sf), decltype(local_expert_idx), decltype(n_block_idx), decltype(num_k_blocks), decltype(phase), decltype(row_block_offset), decltype(row_offset_r0), decltype(row_offset_r1), decltype(smem_a), decltype(smem_b), decltype(smem_sfa), decltype(stage_idx), decltype(valid_m), decltype(wg_n_idx)>(accum, advance_pipeline, arrive_empty_barrier, col_idx, final_accum, full_barriers, is_linear1_phase, l1_weights_sf, l2_weights_sf, local_expert_idx, n_block_idx, num_k_blocks, phase, row_block_offset, row_offset_r0, row_offset_r1, smem_a, smem_b, smem_sfa, stage_idx, valid_m, wg_n_idx);
            };


            // =========================================================================
            // C.3a: Pipelined FP32 Non-Swap 2-WG GEMM loop (BM=64, BN=256, WG_BN=128)
            //   Zero float* escapes; phase dead-eliminated via MegaMoEPhase::runs_*.
            //   kWeaveSm90Fp32Pipe == 1: L1 m64n128 single-buf + L2 m64n128 double-buf
            //   kWeaveSm90Fp32Pipe == 2: L1+L2 m64n128 double-buf (accum + accum_1)
            //   kWeaveSm90Fp32Pipe == 3: L1+L2 m64n128 single-buf + uniform descs + pre-wait scales
            // =========================================================================

            // =========================================================================
            // C.2 Hybrid Tail L1 & L2 Epilogues (array-ref, zero float* escape,
            // zero sw0/sw1 local arrays — reuses buf in-place to save 24 regs!).
            // =========================================================================
            const auto run_hybrid_tail_l1_epilogue = [&]<uint32_t kMaxChunks, uint32_t kH1Off, size_t kBufSize>(
                                                         float (&buf)[kBufSize],
                                                         const uint32_t& out_m_idx, const uint32_t& eff_m,
                                                         const bool& allow_defer) {
                weave_sm90_run_hybrid_tail_l1_epilogue<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kMaxChunks, kH1Off, kBufSize, decltype(col_idx), decltype(epilogue_warp_idx), decltype(epilogue_wg_idx), decltype(l1_tma_pending), decltype(l1_topk_weights_buffer), decltype(l2_sf_buffer), decltype(n_block_idx), decltype(row_idx), decltype(smem_cd_l1), decltype(tensor_map_l1_output), decltype(warp_idx_in_wg), decltype(wg_l1_out_n_idx)>(buf, out_m_idx, eff_m, allow_defer, col_idx, epilogue_warp_idx, epilogue_wg_idx, l1_tma_pending, l1_topk_weights_buffer, l2_sf_buffer, n_block_idx, row_idx, smem_cd_l1, tensor_map_l1_output, warp_idx_in_wg, wg_l1_out_n_idx);
            };

            const auto run_hybrid_tail_l2_epilogue = [&]<uint32_t kMaxChunks, uint32_t kH1Off, size_t kBufSize>(
                                                         const float (&buf)[kBufSize],
                                                         const uint32_t& out_m_idx, const uint32_t& eff_m) {
                weave_sm90_run_hybrid_tail_l2_epilogue<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kMaxChunks, kH1Off, kBufSize, decltype(col_idx), decltype(combine_token_buffer), decltype(epilogue_warp_idx), decltype(epilogue_wg_idx), decltype(get_scat_l2_elem_idx), decltype(lane_idx), decltype(math_scat_phase), decltype(n_block_idx), decltype(n_idx), decltype(r_0), decltype(r_1), decltype(row_idx), decltype(scat_ever_used), decltype(scat_free_bar), decltype(scat_meta_ptr), decltype(scat_ready_bar), decltype(scat_slot_free), decltype(smem_scat_l2), decltype(sym_buffer), decltype(workspace)>(buf, out_m_idx, eff_m, col_idx, combine_token_buffer, epilogue_warp_idx, epilogue_wg_idx, get_scat_l2_elem_idx, lane_idx, math_scat_phase, n_block_idx, n_idx, r_0, r_1, row_idx, scat_ever_used, scat_free_bar, scat_meta_ptr, scat_ready_bar, scat_slot_free, smem_scat_l2, sym_buffer, workspace);
            };

            const bool use_hybrid_tail = (kHybridTailMax > 0u) and (valid_m > 0u) and (valid_m <= kHybridTailMax);
            const bool use_supertile = (kTailFuseMax > 0u) and (valid_m > BLOCK_M);
            constexpr uint32_t kTailBufSize =
                (kTailFuseMax > 0u) ? ((kTailFuseMax <= 24u) ? 24u : 32u) : 1u;
            constexpr uint32_t kTailH1OffConst = (kTailFuseMax <= 24u) ? 12u : 16u;
            constexpr uint32_t kTailChunksConst = (kTailFuseMax <= 24u) ? 3u : 4u;
            float supertile_tail_final[kTailBufSize];

            SM90_MOE_PROF_TILE_MMA_BEGIN(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx,
                                    is_linear1_phase, local_expert_idx, m_block_idx, n_block_idx);
            if constexpr (kHybridTailMax > 0u or kTailFuseMax > 0u) {
                weave_sm90_gemm_hybrid_tail_path<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kAccumPerThread, kTailBufSize, kTailH1OffConst, decltype(accum), decltype(advance_pipeline), decltype(arrive_empty_barrier), decltype(arrive_tail_empty_barrier), decltype(col_idx), decltype(epilogue_wg_idx), decltype(final_accum), decltype(full_barriers), decltype(is_linear1_phase), decltype(l1_weights_sf), decltype(l2_sf_buffer), decltype(l2_weights_sf), decltype(local_expert_idx), decltype(math_tail_pipe_idx), decltype(n_block_idx), decltype(num_k_blocks), decltype(phase), decltype(row_block_offset), decltype(row_offset_r0), decltype(row_offset_r1), decltype(smem_a), decltype(smem_a_tail), decltype(smem_b), decltype(smem_sfa), decltype(smem_sfa_tail), decltype(stage_idx), decltype(supertile_tail_final), decltype(use_hybrid_tail), decltype(use_supertile), decltype(valid_m), decltype(wg_l1_out_n_idx), decltype(wg_n_idx), decltype(workspace)>(accum, advance_pipeline, arrive_empty_barrier, arrive_tail_empty_barrier, col_idx, epilogue_wg_idx, final_accum, full_barriers, is_linear1_phase, l1_weights_sf, l2_sf_buffer, l2_weights_sf, local_expert_idx, math_tail_pipe_idx, n_block_idx, num_k_blocks, phase, row_block_offset, row_offset_r0, row_offset_r1, smem_a, smem_a_tail, smem_b, smem_sfa, smem_sfa_tail, stage_idx, supertile_tail_final, use_hybrid_tail, use_supertile, valid_m, wg_l1_out_n_idx, wg_n_idx, workspace);
            } else if constexpr (BLOCK_K == 256) {
                run_bk256_gemm_loop();
            } else if constexpr (kWeaveSm90Fp32Pipe > 0) {
                weave_sm90_run_fp32_piped_gemm_loop<
                    MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS,
                                    kWeaveSm90Fp32Pipe, kSplitNWarpgroups, kSwapABActive, kAccumPerThread,
                                    WG_L1_OUT_BLOCK_N, L1_OUT_BLOCK_N, kL2ActsSFGranK, kEpilogueFullBarrierIdx,
                                    kEpilogueWGBarrierStartIdx, decltype(advance_pipeline),
                                    decltype(arrive_empty_barrier), decltype(full_barriers), decltype(smem_a),
                                    decltype(smem_b), decltype(smem_sfa), WGMMA, decltype(workspace),
                                    decltype(l2_sf_buffer)>(
                    advance_pipeline, arrive_empty_barrier, full_barriers, final_accum, accum,
                                    stage_idx, phase, is_linear1_phase, local_expert_idx, num_k_blocks,
                                    n_block_idx, row_block_offset, row_offset_r0, row_offset_r1, valid_m,
                                    wg_n_idx, wg_l1_out_n_idx, smem_a, smem_b, smem_sfa, col_idx, WGMMA{},
                                    workspace, l2_sf_buffer, epilogue_wg_idx);

            } else if constexpr (kBF16ScaledAccum and not kSwapABActive) {
                weave_sm90_run_bf16_scaled_accum_gemm_loop<
                    MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS,
                                    kBF16ScaledAccum, kSplitNWarpgroups, kSwapABActive, kAccumPerThread,
                                    WG_L1_OUT_BLOCK_N, L1_OUT_BLOCK_N, kL2ActsSFGranK, kEpilogueFullBarrierIdx,
                                    kEpilogueWGBarrierStartIdx, decltype(advance_pipeline),
                                    decltype(arrive_empty_barrier), decltype(full_barriers), decltype(smem_a),
                                    decltype(smem_b), decltype(smem_sfa), WGMMA, decltype(workspace),
                                    decltype(l2_sf_buffer)>(
                    advance_pipeline, arrive_empty_barrier, full_barriers, final_accum, accum,
                                    stage_idx, phase, is_linear1_phase, local_expert_idx, num_k_blocks,
                                    n_block_idx, row_block_offset, row_offset_r0, row_offset_r1, valid_m,
                                    wg_n_idx, wg_l1_out_n_idx, smem_a, smem_b, smem_sfa, col_idx, WGMMA{},
                                    workspace, l2_sf_buffer, epilogue_wg_idx);

            } else {
                weave_sm90_run_default_gemm_loop<
                    MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS,
                                    kAccumPerThread, kBF16ScaledAccum, kSwapABActive, kWeaveSm90SwapPipe,
                                    kL2SFAHalfStride, WG_BLOCK_N, decltype(advance_pipeline), decltype(arrive_empty_barrier), decltype(full_barriers), decltype(smem_a), decltype(smem_b), decltype(smem_sfa), WGMMA>(
                    advance_pipeline, arrive_empty_barrier, full_barriers, final_accum, accum,
                                    stage_idx, phase, is_linear1_phase, local_expert_idx, num_k_blocks,
                                    n_block_idx, row_block_offset, row_offset_r0, row_offset_r1, valid_m,
                                    wg_n_idx, wg_l1_out_n_idx, smem_a, smem_b, smem_sfa, col_idx,
                l1_weights_sf, l2_weights_sf);

            }
            SM90_MOE_PROF_TILE_MMA_END(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx,
                                  is_linear1_phase, local_expert_idx, m_block_idx, n_block_idx);

            // Skip epilogue when block is past valid M (when kWeaveSm90InterleaveActive or kScatDispActive on L2, fall through cleanly!).
            if (row_block_offset >= valid_m and not kWeaveSm90InterleaveActive and not (not is_linear1_phase and kScatDispActive)) {
                if ((is_linear1_phase and kWarpgroupSplitM > 1 and not kSplitNWarpgroups) or
                    (not is_linear1_phase and (kDirectL2Scatter or kWeaveSm90FastSwapL2))) {
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                } else {
                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                }
                return;
            }

            SM90_MOE_PROF_TILE_STORE_BEGIN(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx,
                                      is_linear1_phase, local_expert_idx, m_block_idx, n_block_idx,
                                      kScatterOwnerComm);
            if (is_linear1_phase) {
                if constexpr (kScatDispActive and not kHbmScatQueueActive and
                              (kScatL2RawBytes > SMEM_DISPATCH_TOTAL_SIZE)) {
                    if (scat_ever_used and not scat_slot_free) {
                        sm90_fp8_mega_moe_scat_bar_wait(scat_free_bar, math_scat_phase);
                        scat_slot_free = true;
                    }
                }
                if (row_block_offset < valid_m) {
                weave_sm90_run_l1_epilogue<
                    MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS,
                    kSwapABActive, kSplitNWarpgroups, kWeaveSm90DeferL1Tma,
                    kAccumPerThread, WG_L1_OUT_BLOCK_N, WG_SMEM_CD_L1_STRIDE_N,
                    L1_OUT_BLOCK_N, kHybridTailMax, kTailFuseMax, kWeaveSm90AdaptBm,
                    kL2ActsSFGranK, kTailChunksConst, kTailH1OffConst,
                    SMEM_CD_SWAP_L1_FP32_SIZE, kSwapABTokenChunks, kEpilogueFullBarrierIdx,
                    kEpilogueWGBarrierStartIdx>(
                    final_accum, l1_topk_weights_buffer, l2_sf_buffer, tensor_map_l1_output,
                    smem_cd_l1, smem_cd_swap_l1_fp8, smem_cd_swap_l1_fp32,
                    smem_cd_l1_wg_offset, l1_tma_pending,
                    use_supertile, valid_m, valid_r0, valid_r1, m_idx, pool_block_idx,
                    n_block_idx, wg_l1_out_n_idx, row_offset_r0, row_offset_r1, r_0, r_1,
                    col_idx, lane_idx, warp_idx_in_wg, epilogue_wg_idx, epilogue_thread_idx,
                    row_idx, epilogue_warp_idx, row_block_offset, use_hybrid_tail,
                    run_hybrid_tail_l1_epilogue, supertile_tail_final);
                } // end if (row_block_offset < valid_m) on L1

                if constexpr (kWeaveSm90InterleaveActive) {
                    // v10 zero-stall L1 -> L2 readiness signal (modes 5/6, split-N WGs).
                    // Under kSplitNWarpgroups the whole tile is ONE TMA store issued by
                    // epilogue thread 0 after a 512-thread barrier that already ordered
                    // every warp's SMEM tile + generic SF writes; thread 0's own
                    // tma_store_wait<0> then proves the store is complete.  So the second
                    // 512-thread barrier is redundant and is skipped, and the K-block bit
                    // is published with a fire-and-forget red.release (no returned old
                    // value: the old atom made warp 0 -- hence WG0's next WGMMA -- wait one
                    // full gpu-scope round trip per L1 tile).
                    constexpr bool kFastL1Signal =
                        kWeaveSm90KbDepInterleave and kSplitNWarpgroups;
                    if constexpr (not kFastL1Signal)
                        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                    if (epilogue_thread_idx == 0u) {
                        asm volatile("fence.acq_rel.gpu;" ::: "memory");
                        constexpr uint32_t kL1BlockNs = L1_SHAPE_N / BLOCK_N;
                        constexpr uint32_t kL2BlockNs = L2_SHAPE_N / BLOCK_N;
                        if constexpr (kWeaveSm90KbDepInterleave) {
                            if constexpr (L1_OUT_BLOCK_N == BLOCK_K) {
                                const uint32_t bit = 1u << n_block_idx;
                                asm volatile("red.release.gpu.global.or.b32 [%0], %1;"
                                             :: "l"(interleave_ready_mb_queue + pool_block_idx), "r"(bit)
                                             : "memory");
                            } else if constexpr (L1_OUT_BLOCK_N == 2u * BLOCK_K) {
                                const uint32_t bits = 3u << (2u * n_block_idx);
                                asm volatile("red.release.gpu.global.or.b32 [%0], %1;"
                                             :: "l"(interleave_ready_mb_queue + pool_block_idx), "r"(bits)
                                             : "memory");
                            } else {
                                DG_STATIC_ASSERT(2u * L1_OUT_BLOCK_N == BLOCK_K, "Unsupported L1_OUT_BLOCK_N / BLOCK_K ratio");
                                uint32_t* mask_arr = ((n_block_idx & 1u) == 0u) ? interleave_ready_mb_queue : interleave_l1_done_base;
                                const uint32_t bit = 1u << (n_block_idx >> 1);
                                asm volatile("red.release.gpu.global.or.b32 [%0], %1;"
                                             :: "l"(mask_arr + pool_block_idx), "r"(bit)
                                             : "memory");
                            }
                            // Launch-wide L1 completion count (TMA-A L2 fast path):
                            // one fire-and-forget release per L1 tile, after the
                            // fence that ordered this tile's completed TMA store.
                            asm volatile("red.release.gpu.global.add.u32 [%0], 1;"
                                         :: "l"(workspace.get_l1_tiles_done_count_ptr()) : "memory");
                        } else {
                            uint32_t* const ready_mb_write_ptr = workspace.get_shared_l1_task_count_ptr();
                            uint32_t* const ready_l2_avail_ptr = workspace.get_shared_l2_task_count_ptr();
                            if constexpr (kWeaveSm90InterleaveMode == 3) {
                                const uint32_t prev = ptx::atomic_add_rel(
                                    interleave_l1_done_base + pool_block_idx, 1u);
                                if (prev + 1u == kL1BlockNs) {
                                    const uint32_t q_slot = ptx::atomic_add(ready_mb_write_ptr, 1u);
                                    const uint32_t packed = ((local_expert_idx + 1u) << 20) | (m_block_idx & 0xfffffu);
                                    asm volatile("st.global.release.gpu.u32 [%0], %1;"
                                                 :: "l"(interleave_ready_mb_queue + q_slot), "r"(packed)
                                                 : "memory");
                                    ptx::atomic_add_rel(ready_l2_avail_ptr, kL2BlockNs);
                                }
                            } else if constexpr (kWeaveSm90InterleaveMode == 4 and kWeaveSm90HotColdMode == 0) {
                                const uint32_t mb = smem_expert_cache->m_blocks[local_expert_idx];
                                const uint32_t prev = ptx::atomic_add_rel(
                                    interleave_l1_done_base + local_expert_idx, 1u);
                                if (prev + 1u == mb * kL1BlockNs) {
                                    const uint32_t wave_idx = local_expert_idx / kNumExpertsPerWave;
                                    const uint32_t wave_e_lo = wave_idx * kNumExpertsPerWave;
                                    const uint32_t wave_mb_base = smem_expert_cache->pool_block_offset[wave_e_lo];
                                    const uint32_t q_off = ptx::atomic_add(interleave_wave_cursor_base + wave_idx, mb);
                                    for (uint32_t m_b = 0u; m_b < mb; ++ m_b) {
                                        const uint32_t packed = ((local_expert_idx + 1u) << 20) | (m_b & 0xfffffu);
                                        asm volatile("st.global.release.gpu.u32 [%0], %1;"
                                                     :: "l"(interleave_ready_mb_queue + wave_mb_base + q_off + m_b), "r"(packed)
                                                     : "memory");
                                    }
                                }
                            } else {
                                const uint32_t mb = smem_expert_cache->m_blocks[local_expert_idx];
                                const uint32_t prev = ptx::atomic_add_rel(
                                    interleave_l1_done_base + local_expert_idx, 1u);
                                if (prev + 1u == mb * kL1BlockNs) {
                                    const uint32_t q_base = ptx::atomic_add(ready_mb_write_ptr, mb);
                                    for (uint32_t m_b = 0u; m_b < mb; ++ m_b) {
                                        const uint32_t packed = ((local_expert_idx + 1u) << 20) | (m_b & 0xfffffu);
                                        asm volatile("st.global.release.gpu.u32 [%0], %1;"
                                                     :: "l"(interleave_ready_mb_queue + q_base + m_b), "r"(packed)
                                                     : "memory");
                                    }
                                    ptx::atomic_add_rel(ready_l2_avail_ptr, mb * kL2BlockNs);
                                }
                            }
                        }
                    }
                }
            } else {
                // L2 epilogue: BF16 cast and NVLink scatter
                constexpr uint32_t kNumRowsPerWarp = WG_BLOCK_M / 8;

                if constexpr (kHybridTailMax > 0u) {
                    if (use_hybrid_tail) {
                        constexpr uint32_t kHtChunks = (kHybridTailMax <= 24u) ? 3u : 6u;
                        constexpr uint32_t kHtH1Off  = (kHybridTailMax <= 24u) ? 12u : 24u;
                        run_hybrid_tail_l2_epilogue.template operator()<kHtChunks, kHtH1Off>(final_accum, m_idx, valid_m);
                    }
                }
                if (not use_hybrid_tail) {
                weave_sm90_run_l2_scatter_epilogue<
                    MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS,
                    kSwapABActive, kDirectL2Scatter, kScatDispActive, kHbmScatQueueActive,
                    kWeaveSm90DedupScatReq, kScatterOwnerComm, kWeaveSm90InterleaveActive,
                    kWeaveSm90FastSwapL2, kWeaveSm90FastSwapEpi, kCombineElementBytes,
                    WG_BLOCK_M, WG_BLOCK_N, kL2SmemStrideN, kNumRowsPerWarp, kHbmScatterChunks, kDedupScatActive,
                    kAccumPerThread,
                    kSwapABTokenChunks, kTailFuseMax, kEpilogueFullBarrierIdx,
                    kEpilogueWGBarrierStartIdx>(
                    final_accum, workspace, combine_token_buffer, sym_buffer, scat_free_bar,
                    scat_ready_bar, scat_meta_ptr, smem_scat_l2, smem_cd_l2,
                    get_scat_l2_elem_idx, use_hybrid_tail, valid_m, valid_r0, valid_r1, m_idx,
                    n_idx, n_block_idx, r_0, r_1, row_block_offset, row_offset_r0,
                    row_offset_r1, col_idx, lane_idx, epilogue_wg_idx,
                    epilogue_warp_idx, warp_idx_in_wg, smem_cd_base, hbm_stage_base,
                    hbm_chunk_count_base, hbm_chunks_done_base, hbm_max_chunks,
                    hbm_scatter_slot_idx, hbm_enqueue_descriptor, l1_token_buffer,
                    scat_ever_used, scat_slot_free, math_scat_phase);
                } // end if (not use_hybrid_tail) on L2
                if constexpr (kTailFuseMax > 0u) {
                    if (use_supertile) {
                        const uint32_t tail_m = valid_m - BLOCK_M;
                        run_hybrid_tail_l2_epilogue.template operator()<kTailChunksConst, kTailH1OffConst>(
                            supertile_tail_final, m_idx + BLOCK_M, tail_m);
                    }
                }
                if constexpr (kWeaveSm90InterleaveActive and
                              (not kScatDispActive or kHbmScatQueueActive) and
                              (not kDirectL2Scatter)) {
                    // CTA-wide barrier protects smem_cd_base across interleaved L2 -> L1
                    // transitions (only where the L2 tile is staged in smem_cd_base).
                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                }
            }
            SM90_MOE_PROF_TILE_STORE_END(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx,
                                    is_linear1_phase, local_expert_idx, m_block_idx, n_block_idx,
                                    kScatterOwnerComm);
}

