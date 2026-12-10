#pragma once

// SM90 MegaMoE semantic stage: hybrid-tail and staged-tail L1/L2 WGMMA steps.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kH1Off, uint32_t N_SWAP, typename T_a_desc, typename T_a_desc_lo, typename T_accum, typename T_arrive_empty_barrier, typename T_b_desc, typename T_b_desc_lo, typename T_col_idx, typename T_final_accum, typename T_smem_sfa, typename T_valid_m>
__device__ __forceinline__ void weave_sm90_step_ht_l1(
    const uint32_t& s_idx, const float& g_sf, const float& u_sf, T_a_desc& a_desc, T_a_desc_lo& a_desc_lo, T_accum& accum, T_arrive_empty_barrier& arrive_empty_barrier, T_b_desc& b_desc, T_b_desc_lo& b_desc_lo, T_col_idx& col_idx, T_final_accum& final_accum, T_smem_sfa& smem_sfa, T_valid_m& valid_m) {
    using a_dtype_t = cutlass::float_e4m3_t;
    using b_dtype_t = cutlass::float_e4m3_t;
    constexpr uint32_t LOAD_BLOCK_M    = BLOCK_M;
    constexpr uint32_t LOAD_BLOCK_N    = BLOCK_N;
    constexpr uint32_t SMEM_A_SIZE_PER_STAGE = LOAD_BLOCK_M * BLOCK_K * sizeof(a_dtype_t);
    constexpr uint32_t SMEM_B_SIZE_PER_STAGE = LOAD_BLOCK_N * BLOCK_K * sizeof(b_dtype_t);
                                    using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                                    constexpr uint32_t kSwapAccum = SwapWGMMA::kNumAccum;
                                    const uint32_t b_base0 = b_desc_lo + s_idx * (SMEM_B_SIZE_PER_STAGE / 16u);
                                    const uint32_t b_base1 = b_base0 + (64u * BLOCK_K) / 16u;
                                    const uint32_t a_base  = a_desc_lo + s_idx * (SMEM_A_SIZE_PER_STAGE / 16u);

                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                    ptx::warpgroup_arrive();
                                    #pragma unroll
                                    for (uint32_t k = 0; k < BLOCK_K / SwapWGMMA::K; ++ k) {
                                        b_desc.reg32_[0] = b_base0 + (k * SwapWGMMA::K) / 16u;
                                        a_desc.reg32_[0] = a_base  + (k * SwapWGMMA::K) / 16u;
                                        SwapWGMMA::wgmma(b_desc, a_desc, &accum[0], k);
                                    }
                                    ptx::warpgroup_commit_batch();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[i]);

                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[kH1Off + i]);
                                    ptx::warpgroup_arrive();
                                    #pragma unroll
                                    for (uint32_t k = 0; k < BLOCK_K / SwapWGMMA::K; ++ k) {
                                        b_desc.reg32_[0] = b_base1 + (k * SwapWGMMA::K) / 16u;
                                        a_desc.reg32_[0] = a_base  + (k * SwapWGMMA::K) / 16u;
                                        SwapWGMMA::wgmma(b_desc, a_desc, &accum[kH1Off], k);
                                    }
                                    ptx::warpgroup_commit_batch();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[kH1Off + i]);

                                    ptx::warpgroup_wait<1>();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                        const uint32_t t0 = i * 8u + col_idx * 2u;
                                        const uint32_t t1 = t0 + 1u;
                                        const float sc0 = t0 < valid_m ? ptx::ld_shared(smem_sfa[s_idx] + t0) : 0.0f;
                                        const float sc1 = t1 < valid_m ? ptx::ld_shared(smem_sfa[s_idx] + t1) : 0.0f;
                                        final_accum[i * 4 + 0] += (sc0 * g_sf) * accum[i * 4 + 0];
                                        final_accum[i * 4 + 2] += (sc0 * u_sf) * accum[i * 4 + 2];
                                        final_accum[i * 4 + 1] += (sc1 * g_sf) * accum[i * 4 + 1];
                                        final_accum[i * 4 + 3] += (sc1 * u_sf) * accum[i * 4 + 3];
                                    }
                                    ptx::warpgroup_wait<0>();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[kH1Off + i]);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                        const uint32_t t0 = i * 8u + col_idx * 2u;
                                        const uint32_t t1 = t0 + 1u;
                                        const float sc0 = t0 < valid_m ? ptx::ld_shared(smem_sfa[s_idx] + t0) : 0.0f;
                                        const float sc1 = t1 < valid_m ? ptx::ld_shared(smem_sfa[s_idx] + t1) : 0.0f;
                                        final_accum[kH1Off + i * 4 + 0] += (sc0 * g_sf) * accum[kH1Off + i * 4 + 0];
                                        final_accum[kH1Off + i * 4 + 2] += (sc0 * u_sf) * accum[kH1Off + i * 4 + 2];
                                        final_accum[kH1Off + i * 4 + 1] += (sc1 * g_sf) * accum[kH1Off + i * 4 + 1];
                                        final_accum[kH1Off + i * 4 + 3] += (sc1 * u_sf) * accum[kH1Off + i * 4 + 3];
                                    }
                                    arrive_empty_barrier(s_idx);
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kH1Off, uint32_t N_SWAP, typename T_a_desc, typename T_a_desc_lo, typename T_accum, typename T_arrive_empty_barrier, typename T_b_desc, typename T_b_desc_lo, typename T_col_idx, typename T_final_accum, typename T_smem_sfa, typename T_valid_m>
__device__ __forceinline__ void weave_sm90_step_ht_l2(
    const uint32_t& s_idx, const float& w_sf, T_a_desc& a_desc, T_a_desc_lo& a_desc_lo, T_accum& accum, T_arrive_empty_barrier& arrive_empty_barrier, T_b_desc& b_desc, T_b_desc_lo& b_desc_lo, T_col_idx& col_idx, T_final_accum& final_accum, T_smem_sfa& smem_sfa, T_valid_m& valid_m) {
    using a_dtype_t = cutlass::float_e4m3_t;
    using b_dtype_t = cutlass::float_e4m3_t;
    constexpr uint32_t LOAD_BLOCK_M    = BLOCK_M;
    constexpr uint32_t LOAD_BLOCK_N    = BLOCK_N;
    constexpr uint32_t SMEM_A_SIZE_PER_STAGE = LOAD_BLOCK_M * BLOCK_K * sizeof(a_dtype_t);
    constexpr uint32_t SMEM_B_SIZE_PER_STAGE = LOAD_BLOCK_N * BLOCK_K * sizeof(b_dtype_t);
    constexpr uint32_t kL2SFAHalfStride =
        math::constexpr_align<uint32_t>(BLOCK_M * sizeof(float), 128u) / sizeof(float);
                                    using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                                    constexpr uint32_t kSwapAccum = SwapWGMMA::kNumAccum;
                                    const uint32_t b_base0 = b_desc_lo + s_idx * (SMEM_B_SIZE_PER_STAGE / 16u);
                                    const uint32_t b_base1 = b_base0 + (64u * BLOCK_K) / 16u;
                                    const uint32_t a_base  = a_desc_lo + s_idx * (SMEM_A_SIZE_PER_STAGE / 16u);

#define DG_HT_L2_ISSUE(K_OFF, B_BASE, ACC_OFF) \
                                    do { \
                                        _Pragma("unroll") \
                                        for (uint32_t _i = 0; _i < kSwapAccum; ++ _i) \
                                            ptx::warpgroup_fence_operand(accum[(ACC_OFF) + _i]); \
                                        ptx::warpgroup_arrive(); \
                                        _Pragma("unroll") \
                                        for (uint32_t _k = 0; _k < (BLOCK_K / 2u) / SwapWGMMA::K; ++ _k) { \
                                            b_desc.reg32_[0] = (B_BASE) + ((K_OFF) + _k * SwapWGMMA::K) / 16u; \
                                            a_desc.reg32_[0] = a_base   + ((K_OFF) + _k * SwapWGMMA::K) / 16u; \
                                            SwapWGMMA::wgmma(b_desc, a_desc, &accum[(ACC_OFF)], _k); \
                                        } \
                                        ptx::warpgroup_commit_batch(); \
                                        _Pragma("unroll") \
                                        for (uint32_t _i = 0; _i < kSwapAccum; ++ _i) \
                                            ptx::warpgroup_fence_operand(accum[(ACC_OFF) + _i]); \
                                    } while (0)

#define DG_HT_L2_PROM(SF_GRP, ACC_OFF) \
                                    do { \
                                        _Pragma("unroll") \
                                        for (uint32_t _i = 0; _i < kSwapAccum; ++ _i) \
                                            ptx::warpgroup_fence_operand(accum[(ACC_OFF) + _i]); \
                                        _Pragma("unroll") \
                                        for (uint32_t _i = 0; _i < kSwapAccum / 4; ++ _i) { \
                                            const uint32_t _t0 = _i * 8u + col_idx * 2u; \
                                            const uint32_t _t1 = _t0 + 1u; \
                                            const float _sc0 = (_t0 < valid_m ? ptx::ld_shared(smem_sfa[s_idx] + (SF_GRP) * kL2SFAHalfStride + _t0) : 0.0f) * w_sf; \
                                            const float _sc1 = (_t1 < valid_m ? ptx::ld_shared(smem_sfa[s_idx] + (SF_GRP) * kL2SFAHalfStride + _t1) : 0.0f) * w_sf; \
                                            final_accum[(ACC_OFF) + _i * 4 + 0] += _sc0 * accum[(ACC_OFF) + _i * 4 + 0]; \
                                            final_accum[(ACC_OFF) + _i * 4 + 2] += _sc0 * accum[(ACC_OFF) + _i * 4 + 2]; \
                                            final_accum[(ACC_OFF) + _i * 4 + 1] += _sc1 * accum[(ACC_OFF) + _i * 4 + 1]; \
                                            final_accum[(ACC_OFF) + _i * 4 + 3] += _sc1 * accum[(ACC_OFF) + _i * 4 + 3]; \
                                        } \
                                    } while (0)

                                    DG_HT_L2_ISSUE(0u, b_base0, 0u);
                                    DG_HT_L2_ISSUE(0u, b_base1, kH1Off);
                                    ptx::warpgroup_wait<1>();
                                    DG_HT_L2_PROM(0u, 0u);

                                    DG_HT_L2_ISSUE(BLOCK_K / 2u, b_base0, 0u);
                                    ptx::warpgroup_wait<1>();
                                    DG_HT_L2_PROM(0u, kH1Off);

                                    DG_HT_L2_ISSUE(BLOCK_K / 2u, b_base1, kH1Off);
                                    ptx::warpgroup_wait<1>();
                                    DG_HT_L2_PROM(1u, 0u);

                                    ptx::warpgroup_wait<0>();
                                    DG_HT_L2_PROM(1u, kH1Off);
                                    arrive_empty_barrier(s_idx);

#undef DG_HT_L2_ISSUE
#undef DG_HT_L2_PROM
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kTailH1Off, uint32_t N_SWAP, typename T_accum, typename T_arrive_tail_empty_barrier, typename T_at_desc, typename T_at_desc_lo, typename T_b_desc, typename T_b_desc_lo, typename T_col_idx, typename T_smem_sfa_tail, typename T_supertile_tail_final, typename T_tail_m>
__device__ __forceinline__ void weave_sm90_step_st_tail_l1(
    const uint32_t& s_idx, const uint32_t& ts, const float& g_sf, const float& u_sf, T_accum& accum, T_arrive_tail_empty_barrier& arrive_tail_empty_barrier, T_at_desc& at_desc, T_at_desc_lo& at_desc_lo, T_b_desc& b_desc, T_b_desc_lo& b_desc_lo, T_col_idx& col_idx, T_smem_sfa_tail& smem_sfa_tail, T_supertile_tail_final& supertile_tail_final, T_tail_m& tail_m) {
    using a_dtype_t = cutlass::float_e4m3_t;
    using b_dtype_t = cutlass::float_e4m3_t;
    constexpr uint32_t LOAD_BLOCK_M    = BLOCK_M;
    constexpr uint32_t LOAD_BLOCK_N    = BLOCK_N;
    constexpr uint32_t SMEM_A_SIZE_PER_STAGE = LOAD_BLOCK_M * BLOCK_K * sizeof(a_dtype_t);
    constexpr uint32_t SMEM_B_SIZE_PER_STAGE = LOAD_BLOCK_N * BLOCK_K * sizeof(b_dtype_t);
                                    using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                                    constexpr uint32_t kSwapAccum = SwapWGMMA::kNumAccum;
                                    const uint32_t b_base0 = b_desc_lo + s_idx * (SMEM_B_SIZE_PER_STAGE / 16u);
                                    const uint32_t b_base1 = b_base0 + (64u * BLOCK_K) / 16u;
                                    const uint32_t at_base = at_desc_lo + ts * (SMEM_A_SIZE_PER_STAGE / 16u);

                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                    ptx::warpgroup_arrive();
                                    #pragma unroll
                                    for (uint32_t k = 0; k < BLOCK_K / SwapWGMMA::K; ++ k) {
                                        b_desc.reg32_[0]  = b_base0 + (k * SwapWGMMA::K) / 16u;
                                        at_desc.reg32_[0] = at_base + (k * SwapWGMMA::K) / 16u;
                                        SwapWGMMA::wgmma(b_desc, at_desc, &accum[0], k);
                                    }
                                    ptx::warpgroup_commit_batch();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[i]);

                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[kTailH1Off + i]);
                                    ptx::warpgroup_arrive();
                                    #pragma unroll
                                    for (uint32_t k = 0; k < BLOCK_K / SwapWGMMA::K; ++ k) {
                                        b_desc.reg32_[0]  = b_base1 + (k * SwapWGMMA::K) / 16u;
                                        at_desc.reg32_[0] = at_base + (k * SwapWGMMA::K) / 16u;
                                        SwapWGMMA::wgmma(b_desc, at_desc, &accum[kTailH1Off], k);
                                    }
                                    ptx::warpgroup_commit_batch();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[kTailH1Off + i]);

                                    ptx::warpgroup_wait<1>();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                        const uint32_t t0 = i * 8u + col_idx * 2u;
                                        const uint32_t t1 = t0 + 1u;
                                        const float sc0 = t0 < tail_m ? ptx::ld_shared(smem_sfa_tail[ts] + t0) : 0.0f;
                                        const float sc1 = t1 < tail_m ? ptx::ld_shared(smem_sfa_tail[ts] + t1) : 0.0f;
                                        supertile_tail_final[i * 4 + 0] += (sc0 * g_sf) * accum[i * 4 + 0];
                                        supertile_tail_final[i * 4 + 2] += (sc0 * u_sf) * accum[i * 4 + 2];
                                        supertile_tail_final[i * 4 + 1] += (sc1 * g_sf) * accum[i * 4 + 1];
                                        supertile_tail_final[i * 4 + 3] += (sc1 * u_sf) * accum[i * 4 + 3];
                                    }
                                    ptx::warpgroup_wait<0>();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[kTailH1Off + i]);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                        const uint32_t t0 = i * 8u + col_idx * 2u;
                                        const uint32_t t1 = t0 + 1u;
                                        const float sc0 = t0 < tail_m ? ptx::ld_shared(smem_sfa_tail[ts] + t0) : 0.0f;
                                        const float sc1 = t1 < tail_m ? ptx::ld_shared(smem_sfa_tail[ts] + t1) : 0.0f;
                                        supertile_tail_final[kTailH1Off + i * 4 + 0] += (sc0 * g_sf) * accum[kTailH1Off + i * 4 + 0];
                                        supertile_tail_final[kTailH1Off + i * 4 + 2] += (sc0 * u_sf) * accum[kTailH1Off + i * 4 + 2];
                                        supertile_tail_final[kTailH1Off + i * 4 + 1] += (sc1 * g_sf) * accum[kTailH1Off + i * 4 + 1];
                                        supertile_tail_final[kTailH1Off + i * 4 + 3] += (sc1 * u_sf) * accum[kTailH1Off + i * 4 + 3];
                                    }
                                    arrive_tail_empty_barrier(ts);
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kTailH1Off, uint32_t N_SWAP, typename T_accum, typename T_at_desc, typename T_at_desc_lo, typename T_b_desc, typename T_b_desc_lo, typename T_col_idx, typename T_smem_sfa_tail, typename T_supertile_tail_final, typename T_tail_m>
__device__ __forceinline__ void weave_sm90_step_st_tail_l2(
    const uint32_t& s_idx, const uint32_t& ts, const uint32_t& k_off, const uint32_t& sf_grp, const float& w_sf, T_accum& accum, T_at_desc& at_desc, T_at_desc_lo& at_desc_lo, T_b_desc& b_desc, T_b_desc_lo& b_desc_lo, T_col_idx& col_idx, T_smem_sfa_tail& smem_sfa_tail, T_supertile_tail_final& supertile_tail_final, T_tail_m& tail_m) {
    using a_dtype_t = cutlass::float_e4m3_t;
    using b_dtype_t = cutlass::float_e4m3_t;
    constexpr uint32_t LOAD_BLOCK_M    = BLOCK_M;
    constexpr uint32_t LOAD_BLOCK_N    = BLOCK_N;
    constexpr uint32_t SMEM_A_SIZE_PER_STAGE = LOAD_BLOCK_M * BLOCK_K * sizeof(a_dtype_t);
    constexpr uint32_t SMEM_B_SIZE_PER_STAGE = LOAD_BLOCK_N * BLOCK_K * sizeof(b_dtype_t);
    constexpr uint32_t kL2SFAHalfStride =
        math::constexpr_align<uint32_t>(BLOCK_M * sizeof(float), 128u) / sizeof(float);
    constexpr uint32_t kTailSFAHalfStride = kL2SFAHalfStride;
                                    using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                                    constexpr uint32_t kSwapAccum = SwapWGMMA::kNumAccum;
                                    const uint32_t b_base0 = b_desc_lo + s_idx * (SMEM_B_SIZE_PER_STAGE / 16u);
                                    const uint32_t b_base1 = b_base0 + (64u * BLOCK_K) / 16u;
                                    const uint32_t at_base = at_desc_lo + ts * (SMEM_A_SIZE_PER_STAGE / 16u);

                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                    ptx::warpgroup_arrive();
                                    #pragma unroll
                                    for (uint32_t k = 0; k < (BLOCK_K / 2u) / SwapWGMMA::K; ++ k) {
                                        b_desc.reg32_[0]  = b_base0 + (k_off + k * SwapWGMMA::K) / 16u;
                                        at_desc.reg32_[0] = at_base + (k_off + k * SwapWGMMA::K) / 16u;
                                        SwapWGMMA::wgmma(b_desc, at_desc, &accum[0], k);
                                    }
                                    ptx::warpgroup_commit_batch();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[i]);

                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[kTailH1Off + i]);
                                    ptx::warpgroup_arrive();
                                    #pragma unroll
                                    for (uint32_t k = 0; k < (BLOCK_K / 2u) / SwapWGMMA::K; ++ k) {
                                        b_desc.reg32_[0]  = b_base1 + (k_off + k * SwapWGMMA::K) / 16u;
                                        at_desc.reg32_[0] = at_base + (k_off + k * SwapWGMMA::K) / 16u;
                                        SwapWGMMA::wgmma(b_desc, at_desc, &accum[kTailH1Off], k);
                                    }
                                    ptx::warpgroup_commit_batch();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[kTailH1Off + i]);

                                    ptx::warpgroup_wait<1>();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                        const uint32_t t0 = i * 8u + col_idx * 2u;
                                        const uint32_t t1 = t0 + 1u;
                                        const float sc0 = (t0 < tail_m ? ptx::ld_shared(smem_sfa_tail[ts] + sf_grp * kTailSFAHalfStride + t0) : 0.0f) * w_sf;
                                        const float sc1 = (t1 < tail_m ? ptx::ld_shared(smem_sfa_tail[ts] + sf_grp * kTailSFAHalfStride + t1) : 0.0f) * w_sf;
                                        supertile_tail_final[i * 4 + 0] += sc0 * accum[i * 4 + 0];
                                        supertile_tail_final[i * 4 + 2] += sc0 * accum[i * 4 + 2];
                                        supertile_tail_final[i * 4 + 1] += sc1 * accum[i * 4 + 1];
                                        supertile_tail_final[i * 4 + 3] += sc1 * accum[i * 4 + 3];
                                    }
                                    ptx::warpgroup_wait<0>();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[kTailH1Off + i]);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                        const uint32_t t0 = i * 8u + col_idx * 2u;
                                        const uint32_t t1 = t0 + 1u;
                                        const float sc0 = (t0 < tail_m ? ptx::ld_shared(smem_sfa_tail[ts] + sf_grp * kTailSFAHalfStride + t0) : 0.0f) * w_sf;
                                        const float sc1 = (t1 < tail_m ? ptx::ld_shared(smem_sfa_tail[ts] + sf_grp * kTailSFAHalfStride + t1) : 0.0f) * w_sf;
                                        supertile_tail_final[kTailH1Off + i * 4 + 0] += sc0 * accum[kTailH1Off + i * 4 + 0];
                                        supertile_tail_final[kTailH1Off + i * 4 + 2] += sc0 * accum[kTailH1Off + i * 4 + 2];
                                        supertile_tail_final[kTailH1Off + i * 4 + 1] += sc1 * accum[kTailH1Off + i * 4 + 1];
                                        supertile_tail_final[kTailH1Off + i * 4 + 3] += sc1 * accum[kTailH1Off + i * 4 + 3];
                                    }
}

