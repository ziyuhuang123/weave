#pragma once

// SM90 MegaMoE semantic stage: hybrid-tail / super-tile / tail-fused GEMM+epilogue path.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kAccumPerThread, uint32_t kTailBufSize, uint32_t kTailH1OffConst, typename T_accum, typename T_advance_pipeline, typename T_arrive_empty_barrier, typename T_arrive_tail_empty_barrier, typename T_col_idx, typename T_epilogue_wg_idx, typename T_final_accum, typename T_full_barriers, typename T_is_linear1_phase, typename T_l1_weights_sf, typename T_l2_sf_buffer, typename T_l2_weights_sf, typename T_local_expert_idx, typename T_math_tail_pipe_idx, typename T_n_block_idx, typename T_num_k_blocks, typename T_phase, typename T_row_block_offset, typename T_row_offset_r0, typename T_row_offset_r1, typename T_smem_a, typename T_smem_a_tail, typename T_smem_b, typename T_smem_sfa, typename T_smem_sfa_tail, typename T_stage_idx, typename T_supertile_tail_final, typename T_use_hybrid_tail, typename T_use_supertile, typename T_valid_m, typename T_wg_l1_out_n_idx, typename T_wg_n_idx, typename T_workspace>
__device__ __forceinline__ void weave_sm90_gemm_hybrid_tail_path(
    T_accum& accum, T_advance_pipeline& advance_pipeline, T_arrive_empty_barrier& arrive_empty_barrier, T_arrive_tail_empty_barrier& arrive_tail_empty_barrier, T_col_idx& col_idx, T_epilogue_wg_idx& epilogue_wg_idx, T_final_accum& final_accum, T_full_barriers& full_barriers, T_is_linear1_phase& is_linear1_phase, T_l1_weights_sf& l1_weights_sf, T_l2_sf_buffer& l2_sf_buffer, T_l2_weights_sf& l2_weights_sf, T_local_expert_idx& local_expert_idx, T_math_tail_pipe_idx& math_tail_pipe_idx, T_n_block_idx& n_block_idx, T_num_k_blocks& num_k_blocks, T_phase& phase, T_row_block_offset& row_block_offset, T_row_offset_r0& row_offset_r0, T_row_offset_r1& row_offset_r1, T_smem_a& smem_a, T_smem_a_tail& smem_a_tail, T_smem_b& smem_b, T_smem_sfa& smem_sfa, T_smem_sfa_tail& smem_sfa_tail, T_stage_idx& stage_idx, T_supertile_tail_final& supertile_tail_final, T_use_hybrid_tail& use_hybrid_tail, T_use_supertile& use_supertile, T_valid_m& valid_m, T_wg_l1_out_n_idx& wg_l1_out_n_idx, T_wg_n_idx& wg_n_idx, T_workspace& workspace) {
    constexpr uint32_t L1_SHAPE_N = kIntermediateHidden * 2;
    constexpr uint32_t L2_SHAPE_N = kHidden;
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4;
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
    constexpr bool kBF16ScaledAccum = kBF16ScaledAccumRequested;
    using L1WGMMA = typename mma::sm90::FP8MMASelector<WG_BLOCK_N>::type;
    constexpr uint32_t LOAD_BLOCK_M    = BLOCK_M;
    constexpr uint32_t LOAD_BLOCK_N    = BLOCK_N;
    constexpr uint32_t kL2ActsSFGranK  = 64;           // L2 acts SF (per-64 K, SM90 only)
    constexpr uint32_t SMEM_A_SIZE_PER_STAGE = LOAD_BLOCK_M * BLOCK_K * sizeof(a_dtype_t);
    constexpr uint32_t SMEM_B_SIZE_PER_STAGE = LOAD_BLOCK_N * BLOCK_K * sizeof(b_dtype_t);
    constexpr uint32_t kL2SFAHalfStride =
        math::constexpr_align<uint32_t>(BLOCK_M * sizeof(float), 128u) / sizeof(float);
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
#if defined(SM90_MOE_SWAP_PIPE) && SM90_MOE_SWAP_PIPE
    constexpr bool kWeaveSm90SwapPipe = true;
#else
    constexpr bool kWeaveSm90SwapPipe = false;
#endif
    constexpr uint32_t kEpilogueFullBarrierIdx          = 2;
    constexpr uint32_t kEpilogueWGBarrierStartIdx       = 3;
    using WGMMA = L1WGMMA;
                if (use_hybrid_tail) {
                    if constexpr (kHybridTailMax > 0u) {
                        DG_STATIC_ASSERT(kHybridTailMax <= 48u, "Hybrid Tail Swap-AB supports valid_m <= 48");
                        constexpr uint32_t kL1SFKBlocks   = kHidden / 128;
                        constexpr uint32_t kL2SFKBlocks   = kIntermediateHidden / 128;
                        constexpr uint32_t kL1SFGateBlks  = kIntermediateHidden / 128;
                        constexpr uint32_t kL1SFPerExpert = (kIntermediateHidden * 2 / 128) * kL1SFKBlocks;
                        constexpr uint32_t kL2SFPerExpert = (kHidden / 128) * kL2SFKBlocks;
                        constexpr uint32_t kH1Off = (kHybridTailMax <= 24u) ? 12u : 24u;
                        const uint32_t n_swap = ((valid_m + 7u) / 8u) * 8u;

                        auto b_desc = mma::sm90::make_smem_desc(smem_b[0] + wg_n_idx * BLOCK_K, 1);
                        auto a_desc = mma::sm90::make_smem_desc(smem_a[0], 1);
                        const uint32_t b_desc_lo = __shfl_sync(0xffffffffu, b_desc.reg32_[0], 0);
                        const uint32_t a_desc_lo = __shfl_sync(0xffffffffu, a_desc.reg32_[0], 0);

                        if (is_linear1_phase) {
                            if constexpr (MegaMoEPhase::runs_linear1) {
                                const uint32_t gate_n = (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                                const uint32_t up_n   = kL1SFGateBlks + gate_n;
                                const float* base = l1_weights_sf + local_expert_idx * kL1SFPerExpert;

                                auto step_ht_l1 = [&]<uint32_t N_SWAP>(const uint32_t& s_idx,
                                                                       const float& g_sf, const float& u_sf) {
                                    weave_sm90_step_ht_l1<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kH1Off, N_SWAP, decltype(a_desc), decltype(a_desc_lo), decltype(accum), decltype(arrive_empty_barrier), decltype(b_desc), decltype(b_desc_lo), decltype(col_idx), decltype(final_accum), decltype(smem_sfa), decltype(valid_m)>(s_idx, g_sf, u_sf, a_desc, a_desc_lo, accum, arrive_empty_barrier, b_desc, b_desc_lo, col_idx, final_accum, smem_sfa, valid_m);
                                };

                                #pragma unroll 1
                                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                    full_barriers[stage_idx]->wait(phase);
                                    const float g_sf = __ldg(base + gate_n * kL1SFKBlocks + k_block_idx);
                                    const float u_sf = __ldg(base + up_n * kL1SFKBlocks + k_block_idx);
                                    if (n_swap <= 8u) {
                                        step_ht_l1.template operator()<8u>(stage_idx, g_sf, u_sf);
                                    } else if constexpr (kHybridTailMax > 8u) {
                                        if (n_swap <= 16u) {
                                            step_ht_l1.template operator()<16u>(stage_idx, g_sf, u_sf);
                                        } else if constexpr (kHybridTailMax > 16u) {
                                            if (n_swap <= 24u) {
                                                step_ht_l1.template operator()<24u>(stage_idx, g_sf, u_sf);
                                            } else if constexpr (kHybridTailMax > 24u) {
                                                if (n_swap <= 32u) {
                                                    step_ht_l1.template operator()<32u>(stage_idx, g_sf, u_sf);
                                                } else if constexpr (kHybridTailMax > 32u) {
                                                    if (n_swap <= 40u) {
                                                        step_ht_l1.template operator()<40u>(stage_idx, g_sf, u_sf);
                                                    } else if constexpr (kHybridTailMax > 40u) {
                                                        step_ht_l1.template operator()<48u>(stage_idx, g_sf, u_sf);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            if constexpr (MegaMoEPhase::runs_linear2) {
                                const uint32_t sf_n = (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                                const float* base = l2_weights_sf + local_expert_idx * kL2SFPerExpert + sf_n * kL2SFKBlocks;

                                auto step_ht_l2 = [&]<uint32_t N_SWAP>(const uint32_t& s_idx, const float& w_sf) {
                                    weave_sm90_step_ht_l2<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kH1Off, N_SWAP, decltype(a_desc), decltype(a_desc_lo), decltype(accum), decltype(arrive_empty_barrier), decltype(b_desc), decltype(b_desc_lo), decltype(col_idx), decltype(final_accum), decltype(smem_sfa), decltype(valid_m)>(s_idx, w_sf, a_desc, a_desc_lo, accum, arrive_empty_barrier, b_desc, b_desc_lo, col_idx, final_accum, smem_sfa, valid_m);
                                };

                                #pragma unroll 1
                                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                    full_barriers[stage_idx]->wait(phase);
                                    const float w_sf = __ldg(base + k_block_idx);
                                    if (n_swap <= 8u) {
                                        step_ht_l2.template operator()<8u>(stage_idx, w_sf);
                                    } else if constexpr (kHybridTailMax > 8u) {
                                        if (n_swap <= 16u) {
                                            step_ht_l2.template operator()<16u>(stage_idx, w_sf);
                                        } else if constexpr (kHybridTailMax > 16u) {
                                            if (n_swap <= 24u) {
                                                step_ht_l2.template operator()<24u>(stage_idx, w_sf);
                                            } else if constexpr (kHybridTailMax > 24u) {
                                                if (n_swap <= 32u) {
                                                    step_ht_l2.template operator()<32u>(stage_idx, w_sf);
                                                } else if constexpr (kHybridTailMax > 32u) {
                                                    if (n_swap <= 40u) {
                                                        step_ht_l2.template operator()<40u>(stage_idx, w_sf);
                                                    } else if constexpr (kHybridTailMax > 40u) {
                                                        step_ht_l2.template operator()<48u>(stage_idx, w_sf);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if (use_supertile) {
                    // C.2b: Weight-Reusing Super-Tile (64 + tail_m, 1 <= tail_m <= 32)
                    //   Full-speed m64n128 for Main 64 rows + pipelined 2x m64n{8..32}
                    //   for Tail rows reusing smem_b[stage] ALREADY in SMEM (0 extra weight traffic!).
                    if constexpr (kTailFuseMax > 0u) {
                        constexpr uint32_t kL1SFKBlocks   = kHidden / 128;
                        constexpr uint32_t kL2SFKBlocks   = kIntermediateHidden / 128;
                        constexpr uint32_t kL1SFGateBlks  = kIntermediateHidden / 128;
                        constexpr uint32_t kL1SFPerExpert = (kIntermediateHidden * 2 / 128) * kL1SFKBlocks;
                        constexpr uint32_t kL2SFPerExpert = (kHidden / 128) * kL2SFKBlocks;
                        constexpr uint32_t kTailH1Off = kTailH1OffConst;
                        const uint32_t tail_m = valid_m - BLOCK_M;
                        const uint32_t n_swap = ((tail_m + 7u) / 8u) * 8u;

                        #pragma unroll
                        for (uint32_t i = 0; i < kTailBufSize; ++ i)
                            supertile_tail_final[i] = 0.0f;

                        auto a_desc  = mma::sm90::make_smem_desc(smem_a[0] + row_block_offset * BLOCK_K, 1);
                        auto b_desc  = mma::sm90::make_smem_desc(smem_b[0] + wg_n_idx * BLOCK_K, 1);
                        auto at_desc = mma::sm90::make_smem_desc(smem_a_tail[0], 1);
                        const uint32_t a_desc_lo  = __shfl_sync(0xffffffffu, a_desc.reg32_[0], 0);
                        const uint32_t b_desc_lo  = __shfl_sync(0xffffffffu, b_desc.reg32_[0], 0);
                        const uint32_t at_desc_lo = __shfl_sync(0xffffffffu, at_desc.reg32_[0], 0);

                        if (is_linear1_phase) {
                            if constexpr (MegaMoEPhase::runs_linear1) {
                                const uint32_t gate_n = (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                                const uint32_t up_n   = kL1SFGateBlks + gate_n;
                                const float* base = l1_weights_sf + local_expert_idx * kL1SFPerExpert;

                                auto step_st_tail_l1 = [&]<uint32_t N_SWAP>(const uint32_t& s_idx, const uint32_t& ts,
                                                                            const float& g_sf, const float& u_sf) {
                                    weave_sm90_step_st_tail_l1<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kTailH1Off, N_SWAP, decltype(accum), decltype(arrive_tail_empty_barrier), decltype(at_desc), decltype(at_desc_lo), decltype(b_desc), decltype(b_desc_lo), decltype(col_idx), decltype(smem_sfa_tail), decltype(supertile_tail_final), decltype(tail_m)>(s_idx, ts, g_sf, u_sf, accum, arrive_tail_empty_barrier, at_desc, at_desc_lo, b_desc, b_desc_lo, col_idx, smem_sfa_tail, supertile_tail_final, tail_m);
                                };

                                #pragma unroll 1
                                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                    full_barriers[stage_idx]->wait(phase);
                                    const uint32_t ts = math_tail_pipe_idx & 1u;
                                    ++math_tail_pipe_idx;
                                    const float sa0 = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r0);
                                    const float sa1 = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r1);
                                    const float g_sf = __ldg(base + gate_n * kL1SFKBlocks + k_block_idx);
                                    const float u_sf = __ldg(base + up_n * kL1SFKBlocks + k_block_idx);

                                    if (n_swap <= 8u) {
                                        step_st_tail_l1.template operator()<8u>(stage_idx, ts, g_sf, u_sf);
                                    } else if constexpr (kTailFuseMax > 8u) {
                                        if (n_swap <= 16u) {
                                            step_st_tail_l1.template operator()<16u>(stage_idx, ts, g_sf, u_sf);
                                        } else if constexpr (kTailFuseMax > 16u) {
                                            if (n_swap <= 24u) {
                                                step_st_tail_l1.template operator()<24u>(stage_idx, ts, g_sf, u_sf);
                                            } else if constexpr (kTailFuseMax > 24u) {
                                                step_st_tail_l1.template operator()<32u>(stage_idx, ts, g_sf, u_sf);
                                            }
                                        }
                                    }

                                    // Main 64-row full-speed m64n128 WGMMA reusing smem_b[stage_idx]
                                    const uint32_t a_base = a_desc_lo + stage_idx * (SMEM_A_SIZE_PER_STAGE / 16u);
                                    const uint32_t b_base = b_desc_lo + stage_idx * (SMEM_B_SIZE_PER_STAGE / 16u);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                    ptx::warpgroup_arrive();
                                    #pragma unroll
                                    for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++ k) {
                                        a_desc.reg32_[0] = a_base + (k * WGMMA::K) / 16u;
                                        b_desc.reg32_[0] = b_base + (k * WGMMA::K) / 16u;
                                        WGMMA::wgmma(a_desc, b_desc, &accum[0], k);
                                    }
                                    ptx::warpgroup_commit_batch();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                    const float sg0 = sa0 * g_sf, su0 = sa0 * u_sf;
                                    const float sg1 = sa1 * g_sf, su1 = sa1 * u_sf;
                                    ptx::warpgroup_wait<0>();
                                    arrive_empty_barrier(stage_idx);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                                        const float s0 = (i & 1u) ? su0 : sg0;
                                        const float s1 = (i & 1u) ? su1 : sg1;
                                        final_accum[i * 4 + 0] += s0 * accum[i * 4 + 0];
                                        final_accum[i * 4 + 1] += s0 * accum[i * 4 + 1];
                                        final_accum[i * 4 + 2] += s1 * accum[i * 4 + 2];
                                        final_accum[i * 4 + 3] += s1 * accum[i * 4 + 3];
                                    }
                                }
                            }
                        } else {
                            if constexpr (MegaMoEPhase::runs_linear2) {
                                const uint32_t sf_n = (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                                const float* base = l2_weights_sf + local_expert_idx * kL2SFPerExpert + sf_n * kL2SFKBlocks;

                                auto step_st_tail_l2 = [&]<uint32_t N_SWAP>(const uint32_t& s_idx, const uint32_t& ts,
                                                                            const uint32_t& k_off, const uint32_t& sf_grp,
                                                                            const float& w_sf) {
                                    weave_sm90_step_st_tail_l2<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, kTailH1Off, N_SWAP, decltype(accum), decltype(at_desc), decltype(at_desc_lo), decltype(b_desc), decltype(b_desc_lo), decltype(col_idx), decltype(smem_sfa_tail), decltype(supertile_tail_final), decltype(tail_m)>(s_idx, ts, k_off, sf_grp, w_sf, accum, at_desc, at_desc_lo, b_desc, b_desc_lo, col_idx, smem_sfa_tail, supertile_tail_final, tail_m);
                                };

                                #pragma unroll 1
                                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                    full_barriers[stage_idx]->wait(phase);
                                    const uint32_t ts = math_tail_pipe_idx & 1u;
                                    ++math_tail_pipe_idx;
                                    const float w_sf = __ldg(base + k_block_idx);
                                    const uint32_t a_base = a_desc_lo + stage_idx * (SMEM_A_SIZE_PER_STAGE / 16u);
                                    const uint32_t b_base = b_desc_lo + stage_idx * (SMEM_B_SIZE_PER_STAGE / 16u);

                                    #pragma unroll 1
                                    for (uint32_t kh = 0u; kh < 2u; ++ kh) {
                                        const uint32_t k_off = kh * (BLOCK_K / 2u);
                                        if (n_swap <= 8u) {
                                            step_st_tail_l2.template operator()<8u>(stage_idx, ts, k_off, kh, w_sf);
                                        } else if constexpr (kTailFuseMax > 8u) {
                                            if (n_swap <= 16u) {
                                                step_st_tail_l2.template operator()<16u>(stage_idx, ts, k_off, kh, w_sf);
                                            } else if constexpr (kTailFuseMax > 16u) {
                                                if (n_swap <= 24u) {
                                                    step_st_tail_l2.template operator()<24u>(stage_idx, ts, k_off, kh, w_sf);
                                                } else if constexpr (kTailFuseMax > 24u) {
                                                    step_st_tail_l2.template operator()<32u>(stage_idx, ts, k_off, kh, w_sf);
                                                }
                                            }
                                        }
                                        if (kh == 1u) arrive_tail_empty_barrier(ts);

                                        const float sa0 = ptx::ld_shared(smem_sfa[stage_idx] + kh * kL2SFAHalfStride + row_offset_r0);
                                        const float sa1 = ptx::ld_shared(smem_sfa[stage_idx] + kh * kL2SFAHalfStride + row_offset_r1);
                                        #pragma unroll
                                        for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                        ptx::warpgroup_arrive();
                                        #pragma unroll
                                        for (uint32_t k = 0; k < (BLOCK_K / 2u) / WGMMA::K; ++ k) {
                                            a_desc.reg32_[0] = a_base + (k_off + k * WGMMA::K) / 16u;
                                            b_desc.reg32_[0] = b_base + (k_off + k * WGMMA::K) / 16u;
                                            WGMMA::wgmma(a_desc, b_desc, &accum[0], k);
                                        }
                                        ptx::warpgroup_commit_batch();
                                        #pragma unroll
                                        for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                        const float s0 = sa0 * w_sf, s1 = sa1 * w_sf;
                                        ptx::warpgroup_wait<0>();
                                        if (kh == 1u) arrive_empty_barrier(stage_idx);
                                        #pragma unroll
                                        for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                                            final_accum[i * 4 + 0] += s0 * accum[i * 4 + 0];
                                            final_accum[i * 4 + 1] += s0 * accum[i * 4 + 1];
                                            final_accum[i * 4 + 2] += s1 * accum[i * 4 + 2];
                                            final_accum[i * 4 + 3] += s1 * accum[i * 4 + 3];
                                        }
                                    }
                                }
                            }
                        }
                    }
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
}

