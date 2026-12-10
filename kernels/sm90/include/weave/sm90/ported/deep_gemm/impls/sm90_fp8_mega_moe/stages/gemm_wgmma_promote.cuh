#pragma once

// SM90 MegaMoE semantic stage: WGMMA issue and L1/L2 scale promotion (direct and buffered).
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kAccumPerThread, uint32_t kNumWGMMAs, typename T_accum, typename T_row_block_offset, typename T_smem_a, typename T_smem_b, typename T_stage_idx, typename T_wg_n_idx>
__device__ __forceinline__ void weave_sm90_issue_wgmma(
    const uint32_t& k_plane, const uint32_t& k_offset, T_accum& accum, T_row_block_offset& row_block_offset, T_smem_a& smem_a, T_smem_b& smem_b, T_stage_idx& stage_idx, T_wg_n_idx& wg_n_idx) {
    constexpr uint32_t LOAD_BLOCK_M    = BLOCK_M;
    constexpr uint32_t LOAD_BLOCK_N    = BLOCK_N;
    constexpr uint32_t kTMATileK       = 128;
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                            ptx::warpgroup_fence_operand(accum[i]);
                        ptx::warpgroup_arrive();
                        #pragma unroll
                        for (uint32_t k = 0; k < kNumWGMMAs; ++ k) {
                            auto desc_a = mma::sm90::make_smem_desc(
                                smem_a[stage_idx] +
                                    k_plane * LOAD_BLOCK_M * kTMATileK +
                                    row_block_offset * kTMATileK + k_offset +
                                    k * WGMMA::K,
                                1);
                            auto desc_b = mma::sm90::make_smem_desc(
                                smem_b[stage_idx] +
                                    k_plane * LOAD_BLOCK_N * kTMATileK +
                                    wg_n_idx * kTMATileK + k_offset +
                                    k * WGMMA::K,
                                1);
                            WGMMA::wgmma(desc_a, desc_b, accum, k != 0);
                        }
                        ptx::warpgroup_commit_batch();
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                            ptx::warpgroup_fence_operand(accum[i]);
                        ptx::warpgroup_wait<0>();
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kAccumPerThread, typename T_accum, typename T_final_accum, typename T_final_bf16>
__device__ __forceinline__ void weave_sm90_promote_l1(
    const float& scale_a_0, const float& scale_a_1, const float& gate_sf, const float& up_sf, T_accum& accum, T_final_accum& final_accum, T_final_bf16& final_bf16) {
    constexpr bool kBF16ScaledAccum = kBF16ScaledAccumRequested;
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                            const float weight_sf = (i & 1u) ? up_sf : gate_sf;
                            if constexpr (kBF16ScaledAccum) {
                                const nv_bfloat162 scale0 =
                                    __float2bfloat162_rn(scale_a_0 * weight_sf);
                                const nv_bfloat162 scale1 =
                                    __float2bfloat162_rn(scale_a_1 * weight_sf);
                                final_bf16[2 * i] = __hfma2(
                                    __floats2bfloat162_rn(
                                        accum[4 * i], accum[4 * i + 1]),
                                    scale0, final_bf16[2 * i]);
                                final_bf16[2 * i + 1] = __hfma2(
                                    __floats2bfloat162_rn(
                                        accum[4 * i + 2], accum[4 * i + 3]),
                                    scale1, final_bf16[2 * i + 1]);
                            } else {
                                final_accum[i*4+0] +=
                                    scale_a_0 * weight_sf * accum[i*4+0];
                                final_accum[i*4+1] +=
                                    scale_a_0 * weight_sf * accum[i*4+1];
                                final_accum[i*4+2] +=
                                    scale_a_1 * weight_sf * accum[i*4+2];
                                final_accum[i*4+3] +=
                                    scale_a_1 * weight_sf * accum[i*4+3];
                            }
                        }
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kAccumPerThread, typename T_accum, typename T_final_accum, typename T_final_bf16>
__device__ __forceinline__ void weave_sm90_promote_l2(
    const float& scale_a_0, const float& scale_a_1, const float& l2_sf_lo, const float& l2_sf_hi, T_accum& accum, T_final_accum& final_accum, T_final_bf16& final_bf16) {
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4;
    constexpr auto kWarpgroupLayout = layout::get_sm90_moe_warpgroup_layout(
        BLOCK_M, BLOCK_N, kNumEpilogueWarpgroups);
    constexpr uint32_t WG_BLOCK_N = kWarpgroupLayout.block_n;
    constexpr bool kBF16ScaledAccum = kBF16ScaledAccumRequested;
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                            const float weight_sf =
                                (WG_BLOCK_N > 128 and i >= 16u) ?
                                    l2_sf_hi : l2_sf_lo;
                            if constexpr (kBF16ScaledAccum) {
                                const nv_bfloat162 scale0 =
                                    __float2bfloat162_rn(scale_a_0 * weight_sf);
                                const nv_bfloat162 scale1 =
                                    __float2bfloat162_rn(scale_a_1 * weight_sf);
                                final_bf16[2 * i] = __hfma2(
                                    __floats2bfloat162_rn(
                                        accum[4 * i], accum[4 * i + 1]),
                                    scale0, final_bf16[2 * i]);
                                final_bf16[2 * i + 1] = __hfma2(
                                    __floats2bfloat162_rn(
                                        accum[4 * i + 2], accum[4 * i + 3]),
                                    scale1, final_bf16[2 * i + 1]);
                            } else {
                                final_accum[i*4+0] +=
                                    scale_a_0 * weight_sf * accum[i*4+0];
                                final_accum[i*4+1] +=
                                    scale_a_0 * weight_sf * accum[i*4+1];
                                final_accum[i*4+2] +=
                                    scale_a_1 * weight_sf * accum[i*4+2];
                                final_accum[i*4+3] +=
                                    scale_a_1 * weight_sf * accum[i*4+3];
                            }
                        }
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kAccumPerThread, typename T_final_bf16>
__device__ __forceinline__ void weave_sm90_promote_l1_buf(
    float* acc, const float& sa0, const float& sa1, const float& g_sf, const float& u_sf, T_final_bf16& final_bf16) {
                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                                ptx::warpgroup_fence_operand(acc[i]);
                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                                const float w_sf = (i & 1u) ? u_sf : g_sf;
                                const nv_bfloat162 s0 = __float2bfloat162_rn(sa0 * w_sf);
                                const nv_bfloat162 s1 = __float2bfloat162_rn(sa1 * w_sf);
                                final_bf16[2 * i] = __hfma2(
                                    __floats2bfloat162_rn(acc[4 * i], acc[4 * i + 1]), s0, final_bf16[2 * i]);
                                final_bf16[2 * i + 1] = __hfma2(
                                    __floats2bfloat162_rn(acc[4 * i + 2], acc[4 * i + 3]), s1, final_bf16[2 * i + 1]);
                            }
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kAccumPerThread, typename T_final_bf16>
__device__ __forceinline__ void weave_sm90_promote_l2_buf(
    float* acc, const float& sa0, const float& sa1, const float& w_sf, T_final_bf16& final_bf16) {
                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                                ptx::warpgroup_fence_operand(acc[i]);
                            const nv_bfloat162 s0 = __float2bfloat162_rn(sa0 * w_sf);
                            const nv_bfloat162 s1 = __float2bfloat162_rn(sa1 * w_sf);
                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                                final_bf16[2 * i] = __hfma2(
                                    __floats2bfloat162_rn(acc[4 * i], acc[4 * i + 1]), s0, final_bf16[2 * i]);
                                final_bf16[2 * i + 1] = __hfma2(
                                    __floats2bfloat162_rn(acc[4 * i + 2], acc[4 * i + 3]), s1, final_bf16[2 * i + 1]);
                            }
}

