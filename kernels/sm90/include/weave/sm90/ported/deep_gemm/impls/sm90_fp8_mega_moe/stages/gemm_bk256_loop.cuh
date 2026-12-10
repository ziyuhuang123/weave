#pragma once

// SM90 MegaMoE semantic stage: BLOCK_K=256 GEMM mainloop (swap-AB pipelined and split-K paths).
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kAccumPerThread, typename T_accum, typename T_advance_pipeline, typename T_arrive_empty_barrier, typename T_col_idx, typename T_final_accum, typename T_full_barriers, typename T_is_linear1_phase, typename T_l1_weights_sf, typename T_l2_weights_sf, typename T_local_expert_idx, typename T_n_block_idx, typename T_num_k_blocks, typename T_phase, typename T_row_block_offset, typename T_row_offset_r0, typename T_row_offset_r1, typename T_smem_a, typename T_smem_b, typename T_smem_sfa, typename T_stage_idx, typename T_valid_m, typename T_wg_n_idx>
__device__ __forceinline__ void weave_sm90_run_bk256_gemm_loop(
    T_accum& accum, T_advance_pipeline& advance_pipeline, T_arrive_empty_barrier& arrive_empty_barrier, T_col_idx& col_idx, T_final_accum& final_accum, T_full_barriers& full_barriers, T_is_linear1_phase& is_linear1_phase, T_l1_weights_sf& l1_weights_sf, T_l2_weights_sf& l2_weights_sf, T_local_expert_idx& local_expert_idx, T_n_block_idx& n_block_idx, T_num_k_blocks& num_k_blocks, T_phase& phase, T_row_block_offset& row_block_offset, T_row_offset_r0& row_offset_r0, T_row_offset_r1& row_offset_r1, T_smem_a& smem_a, T_smem_b& smem_b, T_smem_sfa& smem_sfa, T_stage_idx& stage_idx, T_valid_m& valid_m, T_wg_n_idx& wg_n_idx) {
    constexpr uint32_t L1_SHAPE_N = kIntermediateHidden * 2;
    constexpr uint32_t L2_SHAPE_N = kHidden;
    constexpr uint32_t kNumDispatchWarps = kNumDispatchThreads / 32;
    constexpr uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4;
    constexpr auto kWarpgroupLayout = layout::get_sm90_moe_warpgroup_layout(
        BLOCK_M, BLOCK_N, kNumEpilogueWarpgroups);
    constexpr bool kSplitNWarpgroups = kWarpgroupLayout.split_n;
    constexpr uint32_t WG_BLOCK_M = kWarpgroupLayout.block_m;
    constexpr uint32_t WG_BLOCK_N = kWarpgroupLayout.block_n;
    constexpr bool kSwapABActive =
        kFP8SwapAB and kSplitNWarpgroups and (BLOCK_M == 64 or BLOCK_M == 32 or BLOCK_M == 16) and
        WG_BLOCK_N == 64 and
        (kNumEpilogueWarpgroups == 2 or kNumEpilogueWarpgroups == 4);
    constexpr bool kBF16ScaledAccum = kBF16ScaledAccumRequested;
    using L1WGMMA = typename mma::sm90::FP8MMASelector<WG_BLOCK_N>::type;
    constexpr uint32_t LOAD_BLOCK_M    = BLOCK_M;
    constexpr uint32_t LOAD_BLOCK_N    = BLOCK_N;
    constexpr uint32_t kGranK          = 128;          // L1 acts SF, weights SF
    constexpr uint32_t kL2ActsSFGranK  = 64;           // L2 acts SF (per-64 K, SM90 only)
    constexpr uint32_t kTMATileK       = 128;
    constexpr uint32_t kNumTMATilesPerStage = BLOCK_K / kTMATileK;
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
#if defined(SM90_MOE_PIPE_WGMMA) && SM90_MOE_PIPE_WGMMA
    constexpr bool kWeaveSm90PipeWgmma = true;
#else
    constexpr bool kWeaveSm90PipeWgmma = false;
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
#if defined(SM90_MOE_SWAP_PIPE) && SM90_MOE_SWAP_PIPE
    constexpr bool kWeaveSm90SwapPipe = true;
#else
    constexpr bool kWeaveSm90SwapPipe = false;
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
    constexpr uint32_t kNumCTAThreads =
        kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads;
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
    using WGMMA = L1WGMMA;
                if constexpr (BLOCK_K == 256 and kSwapABActive) {
                    constexpr uint32_t kL1SFKBlocks = kHidden / kGranK;
                    constexpr uint32_t kL2SFKBlocks = kIntermediateHidden / kGranK;
                    constexpr uint32_t kL1SFGateBlks = kIntermediateHidden / kGranK;
                    constexpr uint32_t kL1SFPerExpert =
                        (kIntermediateHidden * 2 / kGranK) * kL1SFKBlocks;
                    constexpr uint32_t kL2SFPerExpert =
                        (kHidden / kGranK) * kL2SFKBlocks;
                    nv_bfloat162 swap_final_bf16[kAccumPerThread / 2];
                    if constexpr (kBF16ScaledAccum) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 2; ++ i)
                            swap_final_bf16[i] = __float2bfloat162_rn(0.0f);
                    }

                    if constexpr (kWeaveSm90SwapPipe and kNumStages >= 2 and
                                  (kBF16ScaledAccum or kNumEpilogueRegisters >= 208 or BLOCK_M <= 32)) {
                        auto run_swap_bk256_piped = [&]<uint32_t N_SWAP>() {
                            weave_sm90_run_swap_bk256_piped<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kL1SFGateBlks, kL1SFKBlocks, kL1SFPerExpert, kL2SFKBlocks, kL2SFPerExpert, N_SWAP, decltype(advance_pipeline), decltype(arrive_empty_barrier), decltype(col_idx), decltype(final_accum), decltype(full_barriers), decltype(is_linear1_phase), decltype(l1_weights_sf), decltype(l2_weights_sf), decltype(local_expert_idx), decltype(n_block_idx), decltype(num_k_blocks), decltype(phase), decltype(smem_a), decltype(smem_b), decltype(smem_sfa), decltype(stage_idx), decltype(swap_final_bf16), decltype(valid_m), decltype(wg_n_idx)>(advance_pipeline, arrive_empty_barrier, col_idx, final_accum, full_barriers, is_linear1_phase, l1_weights_sf, l2_weights_sf, local_expert_idx, n_block_idx, num_k_blocks, phase, smem_a, smem_b, smem_sfa, stage_idx, swap_final_bf16, valid_m, wg_n_idx);
                        };

                        const uint32_t n_swap = ((valid_m + 7u) / 8u) * 8u;
                        if constexpr (BLOCK_M == 16) {
                            if (n_swap <= 8) run_swap_bk256_piped.template operator()<8>();
                            else             run_swap_bk256_piped.template operator()<16>();
                        } else if constexpr (BLOCK_M == 32) {
                            if (n_swap <= 8)       run_swap_bk256_piped.template operator()<8>();
                            else if (n_swap <= 16) run_swap_bk256_piped.template operator()<16>();
                            else if (n_swap <= 24) run_swap_bk256_piped.template operator()<24>();
                            else                   run_swap_bk256_piped.template operator()<32>();
                        } else {
#if !(defined(SM90_MOE_FULL_NSWAP) && SM90_MOE_FULL_NSWAP)
                            if (n_swap <= 8)       run_swap_bk256_piped.template operator()<8>();
                            else if (n_swap <= 16) run_swap_bk256_piped.template operator()<16>();
                            else if (n_swap <= 32) run_swap_bk256_piped.template operator()<32>();
                            else                   run_swap_bk256_piped.template operator()<64>();
#else
                            switch (n_swap) {
                                case 0:
                                case 8:  run_swap_bk256_piped.template operator()<8>();  break;
                                case 16: run_swap_bk256_piped.template operator()<16>(); break;
                                case 24: run_swap_bk256_piped.template operator()<24>(); break;
                                case 32: run_swap_bk256_piped.template operator()<32>(); break;
                                case 40: run_swap_bk256_piped.template operator()<40>(); break;
                                case 48: run_swap_bk256_piped.template operator()<48>(); break;
                                case 56: run_swap_bk256_piped.template operator()<56>(); break;
                                default: run_swap_bk256_piped.template operator()<64>(); break;
                            }
#endif
                        }
                    } else {
                    auto run_swap_ab_bk256_step = [&]<uint32_t N_SWAP>(const uint32_t& k_block_idx) {
                        weave_sm90_run_swap_ab_bk256_step<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kL1SFGateBlks, kL1SFKBlocks, kL1SFPerExpert, kL2SFKBlocks, kL2SFPerExpert, N_SWAP, decltype(arrive_empty_barrier), decltype(col_idx), decltype(final_accum), decltype(is_linear1_phase), decltype(l1_weights_sf), decltype(l2_weights_sf), decltype(local_expert_idx), decltype(n_block_idx), decltype(smem_a), decltype(smem_b), decltype(smem_sfa), decltype(stage_idx), decltype(swap_final_bf16), decltype(valid_m), decltype(wg_n_idx)>(k_block_idx, arrive_empty_barrier, col_idx, final_accum, is_linear1_phase, l1_weights_sf, l2_weights_sf, local_expert_idx, n_block_idx, smem_a, smem_b, smem_sfa, stage_idx, swap_final_bf16, valid_m, wg_n_idx);
                    };

                    const uint32_t n_swap = ((valid_m + 7u) / 8u) * 8u;
                    for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks;
                         advance_pipeline(k_block_idx)) {
                        full_barriers[stage_idx]->wait(phase);
                        if constexpr (BLOCK_M == 16) {
                            if (n_swap <= 8) run_swap_ab_bk256_step.template operator()<8>(k_block_idx);
                            else             run_swap_ab_bk256_step.template operator()<16>(k_block_idx);
                        } else if constexpr (BLOCK_M == 32) {
                            if (n_swap <= 8)       run_swap_ab_bk256_step.template operator()<8>(k_block_idx);
                            else if (n_swap <= 16) run_swap_ab_bk256_step.template operator()<16>(k_block_idx);
                            else if (n_swap <= 24) run_swap_ab_bk256_step.template operator()<24>(k_block_idx);
                            else                   run_swap_ab_bk256_step.template operator()<32>(k_block_idx);
                        } else {
                            switch (n_swap) {
                                case 8:  run_swap_ab_bk256_step.template operator()<8>(k_block_idx);  break;
                                case 16: run_swap_ab_bk256_step.template operator()<16>(k_block_idx); break;
                                case 24: run_swap_ab_bk256_step.template operator()<24>(k_block_idx); break;
                                case 32: run_swap_ab_bk256_step.template operator()<32>(k_block_idx); break;
                                case 40: run_swap_ab_bk256_step.template operator()<40>(k_block_idx); break;
                                case 48: run_swap_ab_bk256_step.template operator()<48>(k_block_idx); break;
                                case 56: run_swap_ab_bk256_step.template operator()<56>(k_block_idx); break;
                                default: run_swap_ab_bk256_step.template operator()<64>(k_block_idx); break;
                            }
                        }
                    }
                    }

                    if constexpr (kBF16ScaledAccum) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 2; ++ i) {
                            const float2 pair = __bfloat1622float2(swap_final_bf16[i]);
                            final_accum[2 * i] = pair.x;
                            final_accum[2 * i + 1] = pair.y;
                        }
                    }
                } else if constexpr (BLOCK_K == 256) {
                    constexpr uint32_t kL1SFKBlocks = kHidden / kGranK;
                    constexpr uint32_t kL2SFKBlocks =
                        kIntermediateHidden / kGranK;
                    constexpr uint32_t kL1SFGateBlks =
                        kIntermediateHidden / kGranK;
                    constexpr uint32_t kL1SFPerExpert =
                        (kIntermediateHidden * 2 / kGranK) * kL1SFKBlocks;
                    constexpr uint32_t kL2SFPerExpert =
                        (kHidden / kGranK) * kL2SFKBlocks;
                    nv_bfloat162 final_bf16[kAccumPerThread / 2];
                    if constexpr (kBF16ScaledAccum) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 2; ++ i)
                            final_bf16[i] = __float2bfloat162_rn(0.0f);
                    }

                    const auto issue_wgmma = [&]<uint32_t kNumWGMMAs>(
                                                     const uint32_t& k_plane,
                                                     const uint32_t& k_offset) {
                        weave_sm90_issue_wgmma<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kAccumPerThread, kNumWGMMAs, decltype(accum), decltype(row_block_offset), decltype(smem_a), decltype(smem_b), decltype(stage_idx), decltype(wg_n_idx)>(k_plane, k_offset, accum, row_block_offset, smem_a, smem_b, stage_idx, wg_n_idx);
                    };

                    const auto promote_l1 = [&](const float& scale_a_0,
                                                 const float& scale_a_1,
                                                 const float& gate_sf,
                                                 const float& up_sf) {
                        weave_sm90_promote_l1<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kAccumPerThread, decltype(accum), decltype(final_accum), decltype(final_bf16)>(scale_a_0, scale_a_1, gate_sf, up_sf, accum, final_accum, final_bf16);
                    };
                    const auto promote_l2 = [&](const float& scale_a_0,
                                                 const float& scale_a_1,
                                                 const float& l2_sf_lo,
                                                 const float& l2_sf_hi) {
                        weave_sm90_promote_l2<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kAccumPerThread, decltype(accum), decltype(final_accum), decltype(final_bf16)>(scale_a_0, scale_a_1, l2_sf_lo, l2_sf_hi, accum, final_accum, final_bf16);
                    };

                    if constexpr (kWeaveSm90PipeWgmma and not MegaMoEPhase::is_fused and
                                  kBF16ScaledAccum and WG_BLOCK_N == 128 and
                                  kNumStages >= 2 and kNumEpilogueRegisters >= 208) {
                        float accum_1[kAccumPerThread];
                        const auto issue_async_bk256 =
                            [&]<uint32_t kPlane, uint32_t kOffset, uint32_t kNumWGMMAs>(
                                const uint32_t& s_idx, float* acc) {
                                #pragma unroll
                                for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                                    ptx::warpgroup_fence_operand(acc[i]);
                                ptx::warpgroup_arrive();
                                #pragma unroll
                                for (uint32_t k = 0; k < kNumWGMMAs; ++ k) {
                                    auto desc_a = mma::sm90::make_smem_desc(
                                        smem_a[s_idx] +
                                            kPlane * LOAD_BLOCK_M * kTMATileK +
                                            row_block_offset * kTMATileK + kOffset +
                                            k * WGMMA::K,
                                        1);
                                    auto desc_b = mma::sm90::make_smem_desc(
                                        smem_b[s_idx] +
                                            kPlane * LOAD_BLOCK_N * kTMATileK +
                                            wg_n_idx * kTMATileK + kOffset +
                                            k * WGMMA::K,
                                        1);
                                    WGMMA::wgmma(desc_a, desc_b, acc, k);
                                }
                                ptx::warpgroup_commit_batch();
                                #pragma unroll
                                for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                                    ptx::warpgroup_fence_operand(acc[i]);
                            };

                        const auto promote_l1_buf = [&](float* acc,
                                                        const float& sa0, const float& sa1,
                                                        const float& g_sf, const float& u_sf) {
                            weave_sm90_promote_l1_buf<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kAccumPerThread, decltype(final_bf16)>(acc, sa0, sa1, g_sf, u_sf, final_bf16);
                        };

                        const auto promote_l2_buf = [&](float* acc,
                                                        const float& sa0, const float& sa1,
                                                        const float& w_sf) {
                            weave_sm90_promote_l2_buf<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kAccumPerThread, decltype(final_bf16)>(acc, sa0, sa1, w_sf, final_bf16);
                        };

                        if (is_linear1_phase) {
                            const uint32_t gate_n = (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                            const uint32_t up_n   = kL1SFGateBlks + gate_n;
                            const float* base     = l1_weights_sf + local_expert_idx * kL1SFPerExpert;
                            const float* wsf_gate = base + gate_n * kL1SFKBlocks;
                            const float* wsf_up   = base + up_n * kL1SFKBlocks;

                            uint32_t k_block_idx = 0;
                            full_barriers[stage_idx]->wait(phase);
                            uint32_t prev_s = stage_idx;
                            const float sa0_p0 = ptx::ld_shared(smem_sfa[prev_s] + row_offset_r0);
                            const float sa1_p0 = ptx::ld_shared(smem_sfa[prev_s] + row_offset_r1);
                            float prev_sa0_p1  = ptx::ld_shared(smem_sfa[prev_s] + kL2SFAHalfStride + row_offset_r0);
                            float prev_sa1_p1  = ptx::ld_shared(smem_sfa[prev_s] + kL2SFAHalfStride + row_offset_r1);
                            const float g_p0   = __ldg(wsf_gate + 0u);
                            const float u_p0   = __ldg(wsf_up + 0u);
                            float prev_g_p1    = __ldg(wsf_gate + 1u);
                            float prev_u_p1    = __ldg(wsf_up + 1u);

                            issue_async_bk256.template operator()<0u, 0u, kTMATileK / WGMMA::K>(prev_s, accum);
                            issue_async_bk256.template operator()<1u, 0u, kTMATileK / WGMMA::K>(prev_s, accum_1);
                            ptx::warpgroup_wait<1>();
                            promote_l1_buf(accum, sa0_p0, sa1_p0, g_p0, u_p0);
                            advance_pipeline(k_block_idx);

                            for (; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                full_barriers[stage_idx]->wait(phase);
                                const uint32_t curr_s = stage_idx;
                                const uint32_t sf_k = k_block_idx * kNumTMATilesPerStage;
                                const float curr_sa0_p0 = ptx::ld_shared(smem_sfa[curr_s] + row_offset_r0);
                                const float curr_sa1_p0 = ptx::ld_shared(smem_sfa[curr_s] + row_offset_r1);
                                const float curr_sa0_p1 = ptx::ld_shared(smem_sfa[curr_s] + kL2SFAHalfStride + row_offset_r0);
                                const float curr_sa1_p1 = ptx::ld_shared(smem_sfa[curr_s] + kL2SFAHalfStride + row_offset_r1);
                                const float curr_g_p0   = __ldg(wsf_gate + sf_k + 0u);
                                const float curr_u_p0   = __ldg(wsf_up + sf_k + 0u);
                                const float curr_g_p1   = __ldg(wsf_gate + sf_k + 1u);
                                const float curr_u_p1   = __ldg(wsf_up + sf_k + 1u);

                                issue_async_bk256.template operator()<0u, 0u, kTMATileK / WGMMA::K>(curr_s, accum);
                                ptx::warpgroup_wait<1>();
                                arrive_empty_barrier(prev_s);
                                promote_l1_buf(accum_1, prev_sa0_p1, prev_sa1_p1, prev_g_p1, prev_u_p1);

                                issue_async_bk256.template operator()<1u, 0u, kTMATileK / WGMMA::K>(curr_s, accum_1);
                                ptx::warpgroup_wait<1>();
                                promote_l1_buf(accum, curr_sa0_p0, curr_sa1_p0, curr_g_p0, curr_u_p0);

                                prev_s      = curr_s;
                                prev_sa0_p1 = curr_sa0_p1;
                                prev_sa1_p1 = curr_sa1_p1;
                                prev_g_p1   = curr_g_p1;
                                prev_u_p1   = curr_u_p1;
                            }
                            ptx::warpgroup_wait<0>();
                            arrive_empty_barrier(prev_s);
                            promote_l1_buf(accum_1, prev_sa0_p1, prev_sa1_p1, prev_g_p1, prev_u_p1);
                        } else {
                            const uint32_t sf_n = (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                            const float* wsf_col = l2_weights_sf +
                                local_expert_idx * kL2SFPerExpert + sf_n * kL2SFKBlocks;

                            uint32_t k_block_idx = 0;
                            full_barriers[stage_idx]->wait(phase);
                            uint32_t prev_s = stage_idx;
                            const float sa0_0 = ptx::ld_shared(smem_sfa[prev_s] + 0u * kL2SFAHalfStride + row_offset_r0);
                            const float sa1_0 = ptx::ld_shared(smem_sfa[prev_s] + 0u * kL2SFAHalfStride + row_offset_r1);
                            const float sa0_1 = ptx::ld_shared(smem_sfa[prev_s] + 1u * kL2SFAHalfStride + row_offset_r0);
                            const float sa1_1 = ptx::ld_shared(smem_sfa[prev_s] + 1u * kL2SFAHalfStride + row_offset_r1);
                            const float sa0_2 = ptx::ld_shared(smem_sfa[prev_s] + 2u * kL2SFAHalfStride + row_offset_r0);
                            const float sa1_2 = ptx::ld_shared(smem_sfa[prev_s] + 2u * kL2SFAHalfStride + row_offset_r1);
                            float prev_sa0_3  = ptx::ld_shared(smem_sfa[prev_s] + 3u * kL2SFAHalfStride + row_offset_r0);
                            float prev_sa1_3  = ptx::ld_shared(smem_sfa[prev_s] + 3u * kL2SFAHalfStride + row_offset_r1);
                            const float wsf_p0 = __ldg(wsf_col + 0u);
                            float prev_wsf_p1  = __ldg(wsf_col + 1u);

                            issue_async_bk256.template operator()<0u, 0u, kL2ActsSFGranK / WGMMA::K>(prev_s, accum);
                            issue_async_bk256.template operator()<0u, kL2ActsSFGranK, kL2ActsSFGranK / WGMMA::K>(prev_s, accum_1);
                            ptx::warpgroup_wait<1>();
                            promote_l2_buf(accum, sa0_0, sa1_0, wsf_p0);

                            issue_async_bk256.template operator()<1u, 0u, kL2ActsSFGranK / WGMMA::K>(prev_s, accum);
                            ptx::warpgroup_wait<1>();
                            promote_l2_buf(accum_1, sa0_1, sa1_1, wsf_p0);

                            issue_async_bk256.template operator()<1u, kL2ActsSFGranK, kL2ActsSFGranK / WGMMA::K>(prev_s, accum_1);
                            ptx::warpgroup_wait<1>();
                            promote_l2_buf(accum, sa0_2, sa1_2, prev_wsf_p1);
                            advance_pipeline(k_block_idx);

                            for (; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                full_barriers[stage_idx]->wait(phase);
                                const uint32_t curr_s = stage_idx;
                                const uint32_t sf_k = k_block_idx * kNumTMATilesPerStage;
                                const float curr_sa0_0  = ptx::ld_shared(smem_sfa[curr_s] + 0u * kL2SFAHalfStride + row_offset_r0);
                                const float curr_sa1_0  = ptx::ld_shared(smem_sfa[curr_s] + 0u * kL2SFAHalfStride + row_offset_r1);
                                const float curr_sa0_1  = ptx::ld_shared(smem_sfa[curr_s] + 1u * kL2SFAHalfStride + row_offset_r0);
                                const float curr_sa1_1  = ptx::ld_shared(smem_sfa[curr_s] + 1u * kL2SFAHalfStride + row_offset_r1);
                                const float curr_sa0_2  = ptx::ld_shared(smem_sfa[curr_s] + 2u * kL2SFAHalfStride + row_offset_r0);
                                const float curr_sa1_2  = ptx::ld_shared(smem_sfa[curr_s] + 2u * kL2SFAHalfStride + row_offset_r1);
                                const float curr_sa0_3  = ptx::ld_shared(smem_sfa[curr_s] + 3u * kL2SFAHalfStride + row_offset_r0);
                                const float curr_sa1_3  = ptx::ld_shared(smem_sfa[curr_s] + 3u * kL2SFAHalfStride + row_offset_r1);
                                const float curr_wsf_p0 = __ldg(wsf_col + sf_k + 0u);
                                const float curr_wsf_p1 = __ldg(wsf_col + sf_k + 1u);

                                issue_async_bk256.template operator()<0u, 0u, kL2ActsSFGranK / WGMMA::K>(curr_s, accum);
                                ptx::warpgroup_wait<1>();
                                arrive_empty_barrier(prev_s);
                                promote_l2_buf(accum_1, prev_sa0_3, prev_sa1_3, prev_wsf_p1);

                                issue_async_bk256.template operator()<0u, kL2ActsSFGranK, kL2ActsSFGranK / WGMMA::K>(curr_s, accum_1);
                                ptx::warpgroup_wait<1>();
                                promote_l2_buf(accum, curr_sa0_0, curr_sa1_0, curr_wsf_p0);

                                issue_async_bk256.template operator()<1u, 0u, kL2ActsSFGranK / WGMMA::K>(curr_s, accum);
                                ptx::warpgroup_wait<1>();
                                promote_l2_buf(accum_1, curr_sa0_1, curr_sa1_1, curr_wsf_p0);

                                issue_async_bk256.template operator()<1u, kL2ActsSFGranK, kL2ActsSFGranK / WGMMA::K>(curr_s, accum_1);
                                ptx::warpgroup_wait<1>();
                                promote_l2_buf(accum, curr_sa0_2, curr_sa1_2, curr_wsf_p1);

                                prev_s      = curr_s;
                                prev_sa0_3  = curr_sa0_3;
                                prev_sa1_3  = curr_sa1_3;
                                prev_wsf_p1 = curr_wsf_p1;
                            }
                            ptx::warpgroup_wait<0>();
                            arrive_empty_barrier(prev_s);
                            promote_l2_buf(accum_1, prev_sa0_3, prev_sa1_3, prev_wsf_p1);
                        }
                    } else {
                    for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks;
                         advance_pipeline(k_block_idx)) {
                        full_barriers[stage_idx]->wait(phase);

                        if (is_linear1_phase) {
                            const uint32_t gate_n =
                                (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                            const uint32_t up_n = kL1SFGateBlks + gate_n;
                            const float* base = l1_weights_sf +
                                local_expert_idx * kL1SFPerExpert;
                            #pragma unroll
                            for (uint32_t k_plane = 0;
                                 k_plane < kNumTMATilesPerStage; ++ k_plane) {
                                const float scale_a_0 = ptx::ld_shared(
                                    smem_sfa[stage_idx] +
                                        k_plane * kL2SFAHalfStride + row_offset_r0);
                                const float scale_a_1 = ptx::ld_shared(
                                    smem_sfa[stage_idx] +
                                        k_plane * kL2SFAHalfStride + row_offset_r1);
                                const uint32_t sf_k =
                                    k_block_idx * kNumTMATilesPerStage + k_plane;
                                const float gate_sf =
                                    __ldg(base + gate_n * kL1SFKBlocks + sf_k);
                                const float up_sf =
                                    __ldg(base + up_n * kL1SFKBlocks + sf_k);
                                issue_wgmma.template operator()<
                                    kTMATileK / WGMMA::K>(k_plane, 0);
                                promote_l1(
                                    scale_a_0, scale_a_1, gate_sf, up_sf);
                            }
                        } else {
                            const uint32_t sf_n =
                                (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                            const float* base = l2_weights_sf +
                                local_expert_idx * kL2SFPerExpert;
                            #pragma unroll
                            for (uint32_t sf_group = 0;
                                 sf_group < kNumL2SFAKGroups; ++ sf_group) {
                                const uint32_t k_plane = sf_group / 2u;
                                const uint32_t k_offset =
                                    (sf_group & 1u) * kL2ActsSFGranK;
                                const uint32_t sf_k =
                                    k_block_idx * kNumTMATilesPerStage + k_plane;
                                const float scale_a_0 = ptx::ld_shared(
                                    smem_sfa[stage_idx] +
                                        sf_group * kL2SFAHalfStride + row_offset_r0);
                                const float scale_a_1 = ptx::ld_shared(
                                    smem_sfa[stage_idx] +
                                        sf_group * kL2SFAHalfStride + row_offset_r1);
                                const float l2_sf_lo =
                                    __ldg(base + sf_n * kL2SFKBlocks + sf_k);
                                const float l2_sf_hi = WG_BLOCK_N > 128 ?
                                    __ldg(base +
                                          (sf_n + 1u) * kL2SFKBlocks + sf_k) :
                                    l2_sf_lo;
                                issue_wgmma.template operator()<
                                    kL2ActsSFGranK / WGMMA::K>(
                                        k_plane, k_offset);
                                promote_l2(scale_a_0, scale_a_1,
                                           l2_sf_lo, l2_sf_hi);
                            }
                        }
                        arrive_empty_barrier(stage_idx);
                    }
                    }

                    if constexpr (kBF16ScaledAccum) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 2; ++ i) {
                            const float2 pair = __bfloat1622float2(final_bf16[i]);
                            final_accum[2 * i] = pair.x;
                            final_accum[2 * i + 1] = pair.y;
                        }
                    }
                }
}

