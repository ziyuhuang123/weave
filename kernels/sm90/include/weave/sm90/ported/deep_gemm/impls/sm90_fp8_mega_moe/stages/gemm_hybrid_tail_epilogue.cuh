#pragma once

// SM90 MegaMoE semantic stage: hybrid-tail L1 SwiGLU and L2 BF16 scatter epilogues.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kMaxChunks, uint32_t kH1Off, size_t kBufSize, typename T_col_idx, typename T_epilogue_warp_idx, typename T_epilogue_wg_idx, typename T_l1_tma_pending, typename T_l1_topk_weights_buffer, typename T_l2_sf_buffer, typename T_n_block_idx, typename T_row_idx, typename T_smem_cd_l1, typename T_tensor_map_l1_output, typename T_warp_idx_in_wg, typename T_wg_l1_out_n_idx>
__device__ __forceinline__ void weave_sm90_run_hybrid_tail_l1_epilogue(
    float (&buf)[kBufSize], const uint32_t& out_m_idx, const uint32_t& eff_m, const bool& allow_defer, T_col_idx& col_idx, T_epilogue_warp_idx& epilogue_warp_idx, T_epilogue_wg_idx& epilogue_wg_idx, T_l1_tma_pending& l1_tma_pending, T_l1_topk_weights_buffer& l1_topk_weights_buffer, T_l2_sf_buffer& l2_sf_buffer, T_n_block_idx& n_block_idx, T_row_idx& row_idx, T_smem_cd_l1& smem_cd_l1, T_tensor_map_l1_output& tensor_map_l1_output, T_warp_idx_in_wg& warp_idx_in_wg, T_wg_l1_out_n_idx& wg_l1_out_n_idx) {
    constexpr uint32_t L1_SHAPE_N = kIntermediateHidden * 2;
    constexpr uint32_t L2_SHAPE_N = kHidden;
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4;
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
#if defined(SM90_MOE_DEFER_L1_TMA) && SM90_MOE_DEFER_L1_TMA
    constexpr bool kWeaveSm90DeferL1Tma =
        (not MegaMoEPhase::is_fused) and MegaMoEPhase::runs_linear1 and kSplitNWarpgroups and not kSwapABActive;
#else
    constexpr bool kWeaveSm90DeferL1Tma = false;
#endif
    constexpr uint32_t kEpilogueFullBarrierIdx          = 2;
    constexpr uint32_t kEpilogueWGBarrierStartIdx       = 3;
                if constexpr ((kHybridTailMax > 0u or kTailFuseMax > 0u) and MegaMoEPhase::runs_linear1) {
                    if constexpr (kWeaveSm90DeferL1Tma) {
                        if (l1_tma_pending) {
                            if (epilogue_warp_idx == 0 and cute::elect_one_sync())
                                ptx::tma_store_wait<0>();
                            ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                            l1_tma_pending = false;
                        }
                    }
                    auto silu = [](float x) -> float {
                        const float e = kFastMath ? __expf(-x) : expf(-x);
                        const float sig = kFastMath ? math::fast_rcp(1.0f + e) : 1.0f / (1.0f + e);
                        return x * sig;
                    };
                    auto clamp_gate = [](float& x) {
                        if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity())
                            x = cute::min(x, kActivationClamp);
                    };
                    auto clamp_up = [](float& x) {
                        if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity())
                            x = cute::min(cute::max(x, -kActivationClamp), kActivationClamp);
                    };

                    const uint32_t num_chunks = (eff_m + 7u) / 8u;
                    const uint32_t out_col_0 = warp_idx_in_wg * 8u + row_idx;
                    const uint32_t out_col_1 = 32u + out_col_0;
                    // Rows 48..63 of smem_cd_l1 = 2048 B >= 2 WGs x 4 warps x 48 tokens x 4 B (1536 B).
                    float* const wg_amax_smem =
                        reinterpret_cast<float*>(smem_cd_l1 + 48u * L1_OUT_BLOCK_N) +
                        epilogue_wg_idx * 192u;

                    #pragma unroll
                    for (uint32_t i = 0u; i < kMaxChunks; ++ i) {
                        if (i < num_chunks) {
                            #pragma unroll
                            for (uint32_t s = 0u; s < 2u; ++ s) {
                                const uint32_t t = i * 8u + col_idx * 2u + s;
                                float v0 = 0.0f, v1 = 0.0f;
                                if (t < eff_m) {
                                    float g0 = buf[i * 4u + s];
                                    float u0 = buf[i * 4u + 2u + s];
                                    float g1 = buf[kH1Off + i * 4u + s];
                                    float u1 = buf[kH1Off + i * 4u + 2u + s];
                                    clamp_gate(g0); clamp_up(u0);
                                    clamp_gate(g1); clamp_up(u1);
                                    const float tw = __ldg(l1_topk_weights_buffer
                                        .get_data_buffer(out_m_idx + t)
                                        .template get_base_ptr<float>());
                                    v0 = silu(g0) * u0 * tw;
                                    v1 = silu(g1) * u1 * tw;
                                }
                                buf[i * 4u + s] = v0;
                                buf[kH1Off + i * 4u + s] = v1;
                                float wa = cute::max(cute::abs(v0), cute::abs(v1));
                                wa = cute::max(wa, __shfl_xor_sync(0xffffffffu, wa, 4));
                                wa = cute::max(wa, __shfl_xor_sync(0xffffffffu, wa, 8));
                                wa = cute::max(wa, __shfl_xor_sync(0xffffffffu, wa, 16));
                                if (row_idx == 0u and t < eff_m) {
                                    wg_amax_smem[t * 4u + warp_idx_in_wg] = wa;
                                }
                            }
                        }
                    }

                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    auto* const sf_base_ptr = l2_sf_buffer.template get_base_ptr<float>();
                    const uint32_t sf_group_idx = n_block_idx * 2u + epilogue_wg_idx;
                    #pragma unroll
                    for (uint32_t i = 0u; i < kMaxChunks; ++ i) {
                        if (i < num_chunks) {
                            #pragma unroll
                            for (uint32_t s = 0u; s < 2u; ++ s) {
                                const uint32_t t = i * 8u + col_idx * 2u + s;
                                float amax = 0.0f;
                                if (t < eff_m) {
                                    const float a0 = wg_amax_smem[t * 4u + 0u];
                                    const float a1 = wg_amax_smem[t * 4u + 1u];
                                    const float a2 = wg_amax_smem[t * 4u + 2u];
                                    const float a3 = wg_amax_smem[t * 4u + 3u];
                                    amax = cute::max(cute::max(a0, a1), cute::max(a2, a3));
                                }
                                float2 ap = {amax, amax}, sfp, sfinvp;
                                sm90_fp8_mega_moe_get_e4m3_sf_and_sf_inv(ap, sfp, sfinvp);
                                if (t < eff_m and warp_idx_in_wg == 0u and row_idx == 0u) {
                                    sf_base_ptr[sf_group_idx * kSFPoolStrideTokens + out_m_idx + t] = sfp.x;
                                }
                                const uint32_t q0 = (t < eff_m)
                                    ? static_cast<uint32_t>(__nv_fp8_e4m3(buf[i * 4u + s] * sfinvp.x).__x) : 0u;
                                const uint32_t q1 = (t < eff_m)
                                    ? static_cast<uint32_t>(__nv_fp8_e4m3(buf[kH1Off + i * 4u + s] * sfinvp.x).__x) : 0u;
                                const uint32_t q0_p = __shfl_xor_sync(0xffffffffu, q0, 4);
                                const uint32_t q1_p = __shfl_xor_sync(0xffffffffu, q1, 4);
                                if (t < eff_m and (row_idx & 1u) == 0u) {
                                    const uint16_t p0 = static_cast<uint16_t>(q0 | (q0_p << 8));
                                    const uint16_t p1 = static_cast<uint16_t>(q1 | (q1_p << 8));
                                    *reinterpret_cast<uint16_t*>(
                                        smem_cd_l1 + t * L1_OUT_BLOCK_N + wg_l1_out_n_idx + out_col_0) = p0;
                                    *reinterpret_cast<uint16_t*>(
                                        smem_cd_l1 + t * L1_OUT_BLOCK_N + wg_l1_out_n_idx + out_col_1) = p1;
                                }
                            }
                        }
                    }

                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                    if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                        const uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N;
                        cute::tma_store_fence();
                        cute::SM90_TMA_STORE_2D::copy(
                            &tensor_map_l1_output, smem_cd_l1, out_n_idx, out_m_idx);
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                    if constexpr (kWeaveSm90DeferL1Tma) {
                        if (allow_defer) {
                            l1_tma_pending = true;
                        } else {
                            ptx::tma_store_wait<0>();
                        }
                    } else {
                        ptx::tma_store_wait<0>();
                    }
                }
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kMaxChunks, uint32_t kH1Off, size_t kBufSize, typename T_col_idx, typename T_combine_token_buffer, typename T_epilogue_warp_idx, typename T_epilogue_wg_idx, typename T_get_scat_l2_elem_idx, typename T_lane_idx, typename T_math_scat_phase, typename T_n_block_idx, typename T_n_idx, typename T_r_0, typename T_r_1, typename T_row_idx, typename T_scat_ever_used, typename T_scat_free_bar, typename T_scat_meta_ptr, typename T_scat_ready_bar, typename T_scat_slot_free, typename T_smem_scat_l2, typename T_sym_buffer, typename T_workspace>
__device__ __forceinline__ void weave_sm90_run_hybrid_tail_l2_epilogue(
    const float (&buf)[kBufSize], const uint32_t& out_m_idx, const uint32_t& eff_m, T_col_idx& col_idx, T_combine_token_buffer& combine_token_buffer, T_epilogue_warp_idx& epilogue_warp_idx, T_epilogue_wg_idx& epilogue_wg_idx, T_get_scat_l2_elem_idx& get_scat_l2_elem_idx, T_lane_idx& lane_idx, T_math_scat_phase& math_scat_phase, T_n_block_idx& n_block_idx, T_n_idx& n_idx, T_r_0& r_0, T_r_1& r_1, T_row_idx& row_idx, T_scat_ever_used& scat_ever_used, T_scat_free_bar& scat_free_bar, T_scat_meta_ptr& scat_meta_ptr, T_scat_ready_bar& scat_ready_bar, T_scat_slot_free& scat_slot_free, T_smem_scat_l2& smem_scat_l2, T_sym_buffer& sym_buffer, T_workspace& workspace) {
    constexpr uint32_t L1_SHAPE_N = kIntermediateHidden * 2;
    constexpr uint32_t L2_SHAPE_N = kHidden;
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4;
    constexpr uint32_t kCombineElementBytes = sizeof(nv_bfloat16);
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
    constexpr bool kHbmScatQueueReq = ScatterPol::kHbmRequested;
    constexpr bool kScatterOwnerComm = ScatterPol::kCommOwned;
    constexpr bool kScatDispActive = ScatterPol::kScatDispActive;
    constexpr bool kHbmScatQueueActive = ScatterPol::kHbmQueueActive;
    constexpr bool kDirectL2Scatter =
        (!kSwapABActive) && (!kScatterOwnerComm) && MegaMoEPhase::direct_l2_scatter && WG_BLOCK_N == 128;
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
#if defined(SM90_MOE_DEDUP_SCAT) && SM90_MOE_DEDUP_SCAT
    constexpr bool kWeaveSm90DedupScatReq = true;
#else
    constexpr bool kWeaveSm90DedupScatReq = kHbmScatQueueReq;
#endif
                if constexpr ((kHybridTailMax > 0u or kTailFuseMax > 0u) and MegaMoEPhase::runs_linear2) {
                    const uint32_t num_chunks = (eff_m + 7u) / 8u;
                    auto f2bf16_u32 = [](float v) -> uint32_t {
                        const nv_bfloat16 bf = __float2bfloat16_rn(v);
                        return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&bf));
                    };

                    if constexpr (kScatDispActive and not kHbmScatQueueActive) {
                        if (not scat_slot_free) {
                            sm90_fp8_mega_moe_scat_bar_wait(scat_free_bar, math_scat_phase);
                            scat_slot_free = true;
                        }
                        if (epilogue_warp_idx == 0 and lane_idx == 0) {
                            ptx::st_shared(scat_meta_ptr, out_m_idx, n_block_idx, eff_m, 0u);
                        }
                        #pragma unroll
                        for (uint32_t i = 0u; i < kMaxChunks; ++ i) {
                            if (i < num_chunks) {
                                #pragma unroll
                                for (uint32_t s = 0u; s < 2u; ++ s) {
                                    const uint32_t t = i * 8u + col_idx * 2u + s;
                                    const uint32_t b00 = f2bf16_u32(buf[i * 4u + s]);
                                    const uint32_t b01 = f2bf16_u32(buf[i * 4u + 2u + s]);
                                    const uint32_t b10 = f2bf16_u32(buf[kH1Off + i * 4u + s]);
                                    const uint32_t b11 = f2bf16_u32(buf[kH1Off + i * 4u + 2u + s]);
                                    const uint32_t p00 = b00 | (__shfl_xor_sync(0xffffffffu, b00, 4) << 16);
                                    const uint32_t p01 = b01 | (__shfl_xor_sync(0xffffffffu, b01, 4) << 16);
                                    const uint32_t p10 = b10 | (__shfl_xor_sync(0xffffffffu, b10, 4) << 16);
                                    const uint32_t p11 = b11 | (__shfl_xor_sync(0xffffffffu, b11, 4) << 16);
                                    if (t < eff_m and (row_idx & 1u) == 0u) {
                                        ptx::st_shared(reinterpret_cast<const uint32_t*>(
                                            smem_scat_l2 + get_scat_l2_elem_idx(epilogue_wg_idx, t, r_0)), p00);
                                        ptx::st_shared(reinterpret_cast<const uint32_t*>(
                                            smem_scat_l2 + get_scat_l2_elem_idx(epilogue_wg_idx, t, r_1)), p01);
                                        ptx::st_shared(reinterpret_cast<const uint32_t*>(
                                            smem_scat_l2 + get_scat_l2_elem_idx(epilogue_wg_idx, t, 64u + r_0)), p10);
                                        ptx::st_shared(reinterpret_cast<const uint32_t*>(
                                            smem_scat_l2 + get_scat_l2_elem_idx(epilogue_wg_idx, t, 64u + r_1)), p11);
                                    }
                                }
                            }
                        }
                        __syncwarp();
                        if (lane_idx == 0) {
                            sm90_fp8_mega_moe_scat_bar_arrive(scat_ready_bar);
                        }
                        scat_ever_used = true;
                        scat_slot_free = false;
                    } else if constexpr (kDirectL2Scatter) {
                        #pragma unroll
                        for (uint32_t i = 0u; i < kMaxChunks; ++ i) {
                            if (i < num_chunks) {
                                #pragma unroll
                                for (uint32_t s = 0u; s < 2u; ++ s) {
                                    const uint32_t t = i * 8u + col_idx * 2u + s;
                                    uint32_t dst_rank_idx = 0u, dst_token_idx = 0u, dst_topk_idx = 0u;
                                    if (row_idx == 0u and t < eff_m) {
                                        const auto src_metadata = *workspace.get_token_src_metadata_ptr(out_m_idx + t);
                                        dst_rank_idx = src_metadata.rank_idx;
                                        dst_token_idx = src_metadata.token_idx;
                                        dst_topk_idx = kWeaveSm90DedupScatReq ? (src_metadata.topk_idx & 0xffu) : src_metadata.topk_idx;
                                    }
                                    dst_rank_idx  = __shfl_sync(0xffffffffu, dst_rank_idx,  static_cast<int>(col_idx));
                                    dst_token_idx = __shfl_sync(0xffffffffu, dst_token_idx, static_cast<int>(col_idx));
                                    dst_topk_idx  = __shfl_sync(0xffffffffu, dst_topk_idx,  static_cast<int>(col_idx));

                                    const uint32_t b00 = f2bf16_u32(buf[i * 4u + s]);
                                    const uint32_t b01 = f2bf16_u32(buf[i * 4u + 2u + s]);
                                    const uint32_t b10 = f2bf16_u32(buf[kH1Off + i * 4u + s]);
                                    const uint32_t b11 = f2bf16_u32(buf[kH1Off + i * 4u + 2u + s]);
                                    const uint32_t p00 = b00 | (__shfl_xor_sync(0xffffffffu, b00, 4) << 16);
                                    const uint32_t p01 = b01 | (__shfl_xor_sync(0xffffffffu, b01, 4) << 16);
                                    const uint32_t p10 = b10 | (__shfl_xor_sync(0xffffffffu, b10, 4) << 16);
                                    const uint32_t p11 = b11 | (__shfl_xor_sync(0xffffffffu, b11, 4) << 16);
                                    const uint2 q00 = make_uint2(p00, __shfl_xor_sync(0xffffffffu, p00, 8));
                                    const uint2 q01 = make_uint2(p01, __shfl_xor_sync(0xffffffffu, p01, 8));
                                    const uint2 q10 = make_uint2(p10, __shfl_xor_sync(0xffffffffu, p10, 8));
                                    const uint2 q11 = make_uint2(p11, __shfl_xor_sync(0xffffffffu, p11, 8));

                                    if (t < eff_m and (row_idx & 3u) == 0u) {
                                        const auto dst_token = combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                                               .get_data_buffer(dst_token_idx);
                                        auto dst_base = math::advance_ptr<uint8_t>(
                                            dst_token.get_base_ptr(), n_idx * kCombineElementBytes);
                                        auto mapped_dst_base = sym_buffer.map(dst_base, dst_rank_idx);
                                        *reinterpret_cast<uint2*>(mapped_dst_base + r_0 * sizeof(nv_bfloat16)) = q00;
                                        *reinterpret_cast<uint2*>(mapped_dst_base + r_1 * sizeof(nv_bfloat16)) = q01;
                                        *reinterpret_cast<uint2*>(mapped_dst_base + (64u + r_0) * sizeof(nv_bfloat16)) = q10;
                                        *reinterpret_cast<uint2*>(mapped_dst_base + (64u + r_1) * sizeof(nv_bfloat16)) = q11;
                                    }
                                }
                            }
                        }
                    }
                }
}

