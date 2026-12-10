#pragma once

// SM90 MegaMoE semantic stage: BK256 swap-AB pipelined WGMMA loop and swap-AB K-step.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kL1SFGateBlks, uint32_t kL1SFKBlocks, uint32_t kL1SFPerExpert, uint32_t kL2SFKBlocks, uint32_t kL2SFPerExpert, uint32_t N_SWAP, typename T_advance_pipeline, typename T_arrive_empty_barrier, typename T_col_idx, typename T_final_accum, typename T_full_barriers, typename T_is_linear1_phase, typename T_l1_weights_sf, typename T_l2_weights_sf, typename T_local_expert_idx, typename T_n_block_idx, typename T_num_k_blocks, typename T_phase, typename T_smem_a, typename T_smem_b, typename T_smem_sfa, typename T_stage_idx, typename T_swap_final_bf16, typename T_valid_m, typename T_wg_n_idx>
__device__ __forceinline__ void weave_sm90_run_swap_bk256_piped(
    T_advance_pipeline& advance_pipeline, T_arrive_empty_barrier& arrive_empty_barrier, T_col_idx& col_idx, T_final_accum& final_accum, T_full_barriers& full_barriers, T_is_linear1_phase& is_linear1_phase, T_l1_weights_sf& l1_weights_sf, T_l2_weights_sf& l2_weights_sf, T_local_expert_idx& local_expert_idx, T_n_block_idx& n_block_idx, T_num_k_blocks& num_k_blocks, T_phase& phase, T_smem_a& smem_a, T_smem_b& smem_b, T_smem_sfa& smem_sfa, T_stage_idx& stage_idx, T_swap_final_bf16& swap_final_bf16, T_valid_m& valid_m, T_wg_n_idx& wg_n_idx) {
    constexpr bool kBF16ScaledAccum = kBF16ScaledAccumRequested;
    constexpr uint32_t LOAD_BLOCK_M    = BLOCK_M;
    constexpr uint32_t LOAD_BLOCK_N    = BLOCK_N;
    constexpr uint32_t kL2ActsSFGranK  = 64;           // L2 acts SF (per-64 K, SM90 only)
    constexpr uint32_t kTMATileK       = 128;
    constexpr uint32_t kNumTMATilesPerStage = BLOCK_K / kTMATileK;
    constexpr uint32_t kL2SFAHalfStride =
        math::constexpr_align<uint32_t>(BLOCK_M * sizeof(float), 128u) / sizeof(float);
                            using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                            constexpr uint32_t kSwapAccum = SwapWGMMA::kNumAccum;
                            float swap_acc_0[kSwapAccum];
                            float swap_acc_1[kSwapAccum];

                            auto issue_swap_bk256 = [&]<uint32_t kPlane, uint32_t kOff, uint32_t kCnt>(
                                                        const uint32_t& s_idx, float* acc) {
                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                    ptx::warpgroup_fence_operand(acc[i]);
                                ptx::warpgroup_arrive();
                                #pragma unroll
                                for (uint32_t k = 0; k < kCnt; ++ k) {
                                    auto desc_a = mma::sm90::make_smem_desc(
                                        smem_b[s_idx] + kPlane * LOAD_BLOCK_N * kTMATileK +
                                        wg_n_idx * kTMATileK + kOff + k * SwapWGMMA::K, 1);
                                    auto desc_b = mma::sm90::make_smem_desc(
                                        smem_a[s_idx] + kPlane * LOAD_BLOCK_M * kTMATileK +
                                        kOff + k * SwapWGMMA::K, 1);
                                    SwapWGMMA::wgmma(desc_a, desc_b, acc, k);
                                }
                                ptx::warpgroup_commit_batch();
                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                    ptx::warpgroup_fence_operand(acc[i]);
                            };

                            if (is_linear1_phase) {
                                auto promote_swap_l1 = [&](const uint32_t& s_idx, const uint32_t& k_plane,
                                                           const float& g_sf, const float& u_sf,
                                                           float* acc) {
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                        ptx::warpgroup_fence_operand(acc[i]);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                        const uint32_t token_0 = i * 8 + col_idx * 2;
                                        const uint32_t token_1 = token_0 + 1;
                                        const float scale_0 = token_0 < valid_m ?
                                            ptx::ld_shared(smem_sfa[s_idx] + k_plane * kL2SFAHalfStride + token_0) : 0.0f;
                                        const float scale_1 = token_1 < valid_m ?
                                            ptx::ld_shared(smem_sfa[s_idx] + k_plane * kL2SFAHalfStride + token_1) : 0.0f;
                                        if constexpr (kBF16ScaledAccum) {
                                            swap_final_bf16[2 * i] = __hfma2(
                                                __floats2bfloat162_rn(acc[4 * i], acc[4 * i + 1]),
                                                __floats2bfloat162_rn(scale_0 * g_sf, scale_1 * g_sf),
                                                swap_final_bf16[2 * i]);
                                            swap_final_bf16[2 * i + 1] = __hfma2(
                                                __floats2bfloat162_rn(acc[4 * i + 2], acc[4 * i + 3]),
                                                __floats2bfloat162_rn(scale_0 * u_sf, scale_1 * u_sf),
                                                swap_final_bf16[2 * i + 1]);
                                        } else {
                                            final_accum[i * 4 + 0] += scale_0 * g_sf * acc[i * 4 + 0];
                                            final_accum[i * 4 + 2] += scale_0 * u_sf * acc[i * 4 + 2];
                                            final_accum[i * 4 + 1] += scale_1 * g_sf * acc[i * 4 + 1];
                                            final_accum[i * 4 + 3] += scale_1 * u_sf * acc[i * 4 + 3];
                                        }
                                    }
                                };

                                const uint32_t gate_n = (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                                const uint32_t up_n   = kL1SFGateBlks + gate_n;
                                const float* wsf_base = l1_weights_sf + local_expert_idx * kL1SFPerExpert;
                                const float* wsf_gate = wsf_base + gate_n * kL1SFKBlocks;
                                const float* wsf_up   = wsf_base + up_n * kL1SFKBlocks;

                                uint32_t k_block_idx = 0;
                                full_barriers[stage_idx]->wait(phase);
                                uint32_t prev_s = stage_idx;
                                const float g_p0 = __ldg(wsf_gate + 0u);
                                const float u_p0 = __ldg(wsf_up + 0u);
                                float prev_g_p1 = __ldg(wsf_gate + 1u);
                                float prev_u_p1 = __ldg(wsf_up + 1u);

                                issue_swap_bk256.template operator()<0u, 0u, kTMATileK / SwapWGMMA::K>(prev_s, swap_acc_0);
                                issue_swap_bk256.template operator()<1u, 0u, kTMATileK / SwapWGMMA::K>(prev_s, swap_acc_1);
                                ptx::warpgroup_wait<1>();
                                promote_swap_l1(prev_s, 0u, g_p0, u_p0, swap_acc_0);
                                advance_pipeline(k_block_idx);

                                for (; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                    full_barriers[stage_idx]->wait(phase);
                                    const uint32_t curr_s = stage_idx;
                                    const uint32_t sf_k = k_block_idx * kNumTMATilesPerStage;
                                    const float curr_g_p0 = __ldg(wsf_gate + sf_k + 0u);
                                    const float curr_u_p0 = __ldg(wsf_up + sf_k + 0u);
                                    const float curr_g_p1 = __ldg(wsf_gate + sf_k + 1u);
                                    const float curr_u_p1 = __ldg(wsf_up + sf_k + 1u);

                                    issue_swap_bk256.template operator()<0u, 0u, kTMATileK / SwapWGMMA::K>(curr_s, swap_acc_0);
                                    ptx::warpgroup_wait<1>();
                                    promote_swap_l1(prev_s, 1u, prev_g_p1, prev_u_p1, swap_acc_1);
                                    arrive_empty_barrier(prev_s);

                                    issue_swap_bk256.template operator()<1u, 0u, kTMATileK / SwapWGMMA::K>(curr_s, swap_acc_1);
                                    ptx::warpgroup_wait<1>();
                                    promote_swap_l1(curr_s, 0u, curr_g_p0, curr_u_p0, swap_acc_0);

                                    prev_s = curr_s;
                                    prev_g_p1 = curr_g_p1;
                                    prev_u_p1 = curr_u_p1;
                                }
                                ptx::warpgroup_wait<0>();
                                promote_swap_l1(prev_s, 1u, prev_g_p1, prev_u_p1, swap_acc_1);
                                arrive_empty_barrier(prev_s);
                            } else {
                                auto promote_swap_l2 = [&](const uint32_t& s_idx, const uint32_t& sf_grp,
                                                           const float& w_sf, float* acc) {
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                        ptx::warpgroup_fence_operand(acc[i]);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                        const uint32_t token_0 = i * 8 + col_idx * 2;
                                        const uint32_t token_1 = token_0 + 1;
                                        const float scale_0 = token_0 < valid_m ?
                                            ptx::ld_shared(smem_sfa[s_idx] + sf_grp * kL2SFAHalfStride + token_0) : 0.0f;
                                        const float scale_1 = token_1 < valid_m ?
                                            ptx::ld_shared(smem_sfa[s_idx] + sf_grp * kL2SFAHalfStride + token_1) : 0.0f;
                                        if constexpr (kBF16ScaledAccum) {
                                            swap_final_bf16[2 * i] = __hfma2(
                                                __floats2bfloat162_rn(acc[4 * i], acc[4 * i + 1]),
                                                __floats2bfloat162_rn(scale_0 * w_sf, scale_1 * w_sf),
                                                swap_final_bf16[2 * i]);
                                            swap_final_bf16[2 * i + 1] = __hfma2(
                                                __floats2bfloat162_rn(acc[4 * i + 2], acc[4 * i + 3]),
                                                __floats2bfloat162_rn(scale_0 * w_sf, scale_1 * w_sf),
                                                swap_final_bf16[2 * i + 1]);
                                        } else {
                                            final_accum[i * 4 + 0] += scale_0 * w_sf * acc[i * 4 + 0];
                                            final_accum[i * 4 + 2] += scale_0 * w_sf * acc[i * 4 + 2];
                                            final_accum[i * 4 + 1] += scale_1 * w_sf * acc[i * 4 + 1];
                                            final_accum[i * 4 + 3] += scale_1 * w_sf * acc[i * 4 + 3];
                                        }
                                    }
                                };

                                const uint32_t sf_n = (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                                const float* wsf_base = l2_weights_sf + local_expert_idx * kL2SFPerExpert + sf_n * kL2SFKBlocks;

                                uint32_t k_block_idx = 0;
                                full_barriers[stage_idx]->wait(phase);
                                uint32_t prev_s = stage_idx;
                                const float wsf_p0 = __ldg(wsf_base + 0u);
                                float prev_wsf_p1 = __ldg(wsf_base + 1u);

                                issue_swap_bk256.template operator()<0u, 0u, kL2ActsSFGranK / SwapWGMMA::K>(prev_s, swap_acc_0);
                                issue_swap_bk256.template operator()<0u, kL2ActsSFGranK, kL2ActsSFGranK / SwapWGMMA::K>(prev_s, swap_acc_1);
                                ptx::warpgroup_wait<1>();
                                promote_swap_l2(prev_s, 0u, wsf_p0, swap_acc_0);

                                issue_swap_bk256.template operator()<1u, 0u, kL2ActsSFGranK / SwapWGMMA::K>(prev_s, swap_acc_0);
                                ptx::warpgroup_wait<1>();
                                promote_swap_l2(prev_s, 1u, wsf_p0, swap_acc_1);

                                issue_swap_bk256.template operator()<1u, kL2ActsSFGranK, kL2ActsSFGranK / SwapWGMMA::K>(prev_s, swap_acc_1);
                                ptx::warpgroup_wait<1>();
                                promote_swap_l2(prev_s, 2u, prev_wsf_p1, swap_acc_0);
                                advance_pipeline(k_block_idx);

                                for (; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                    full_barriers[stage_idx]->wait(phase);
                                    const uint32_t curr_s = stage_idx;
                                    const uint32_t sf_k = k_block_idx * kNumTMATilesPerStage;
                                    const float curr_wsf_p0 = __ldg(wsf_base + sf_k + 0u);
                                    const float curr_wsf_p1 = __ldg(wsf_base + sf_k + 1u);

                                    issue_swap_bk256.template operator()<0u, 0u, kL2ActsSFGranK / SwapWGMMA::K>(curr_s, swap_acc_0);
                                    ptx::warpgroup_wait<1>();
                                    promote_swap_l2(prev_s, 3u, prev_wsf_p1, swap_acc_1);
                                    arrive_empty_barrier(prev_s);

                                    issue_swap_bk256.template operator()<0u, kL2ActsSFGranK, kL2ActsSFGranK / SwapWGMMA::K>(curr_s, swap_acc_1);
                                    ptx::warpgroup_wait<1>();
                                    promote_swap_l2(curr_s, 0u, curr_wsf_p0, swap_acc_0);

                                    issue_swap_bk256.template operator()<1u, 0u, kL2ActsSFGranK / SwapWGMMA::K>(curr_s, swap_acc_0);
                                    ptx::warpgroup_wait<1>();
                                    promote_swap_l2(curr_s, 1u, curr_wsf_p0, swap_acc_1);

                                    issue_swap_bk256.template operator()<1u, kL2ActsSFGranK, kL2ActsSFGranK / SwapWGMMA::K>(curr_s, swap_acc_1);
                                    ptx::warpgroup_wait<1>();
                                    promote_swap_l2(curr_s, 2u, curr_wsf_p1, swap_acc_0);

                                    prev_s = curr_s;
                                    prev_wsf_p1 = curr_wsf_p1;
                                }
                                ptx::warpgroup_wait<0>();
                                promote_swap_l2(prev_s, 3u, prev_wsf_p1, swap_acc_1);
                                arrive_empty_barrier(prev_s);
                            }
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kL1SFGateBlks, uint32_t kL1SFKBlocks, uint32_t kL1SFPerExpert, uint32_t kL2SFKBlocks, uint32_t kL2SFPerExpert, uint32_t N_SWAP, typename T_arrive_empty_barrier, typename T_col_idx, typename T_final_accum, typename T_is_linear1_phase, typename T_l1_weights_sf, typename T_l2_weights_sf, typename T_local_expert_idx, typename T_n_block_idx, typename T_smem_a, typename T_smem_b, typename T_smem_sfa, typename T_stage_idx, typename T_swap_final_bf16, typename T_valid_m, typename T_wg_n_idx>
__device__ __forceinline__ void weave_sm90_run_swap_ab_bk256_step(
    const uint32_t& k_block_idx, T_arrive_empty_barrier& arrive_empty_barrier, T_col_idx& col_idx, T_final_accum& final_accum, T_is_linear1_phase& is_linear1_phase, T_l1_weights_sf& l1_weights_sf, T_l2_weights_sf& l2_weights_sf, T_local_expert_idx& local_expert_idx, T_n_block_idx& n_block_idx, T_smem_a& smem_a, T_smem_b& smem_b, T_smem_sfa& smem_sfa, T_stage_idx& stage_idx, T_swap_final_bf16& swap_final_bf16, T_valid_m& valid_m, T_wg_n_idx& wg_n_idx) {
    constexpr bool kBF16ScaledAccum = kBF16ScaledAccumRequested;
    constexpr uint32_t LOAD_BLOCK_M    = BLOCK_M;
    constexpr uint32_t LOAD_BLOCK_N    = BLOCK_N;
    constexpr uint32_t kL2ActsSFGranK  = 64;           // L2 acts SF (per-64 K, SM90 only)
    constexpr uint32_t kTMATileK       = 128;
    constexpr uint32_t kNumTMATilesPerStage = BLOCK_K / kTMATileK;
    constexpr uint32_t kL2SFAHalfStride =
        math::constexpr_align<uint32_t>(BLOCK_M * sizeof(float), 128u) / sizeof(float);
    constexpr uint32_t kNumL2SFAKGroups = BLOCK_K / kL2ActsSFGranK;
                        using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                        constexpr uint32_t kSwapAccum = SwapWGMMA::kNumAccum;
                        float swap_accum[kSwapAccum];

                        if (is_linear1_phase) {
                            const uint32_t gate_n = (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                            const uint32_t up_n   = kL1SFGateBlks + gate_n;
                            const float* base = l1_weights_sf + local_expert_idx * kL1SFPerExpert;

                            #pragma unroll
                            for (uint32_t k_plane = 0; k_plane < kNumTMATilesPerStage; ++ k_plane) {
                                const uint32_t sf_k = k_block_idx * kNumTMATilesPerStage + k_plane;
                                const float gate_sf = __ldg(base + gate_n * kL1SFKBlocks + sf_k);
                                const float up_sf   = __ldg(base + up_n * kL1SFKBlocks + sf_k);

                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                    ptx::warpgroup_fence_operand(swap_accum[i]);
                                ptx::warpgroup_arrive();
                                #pragma unroll
                                for (uint32_t k = 0; k < kTMATileK / SwapWGMMA::K; ++ k) {
                                    auto desc_a = mma::sm90::make_smem_desc(
                                        smem_b[stage_idx] + k_plane * LOAD_BLOCK_N * kTMATileK +
                                        wg_n_idx * kTMATileK + k * SwapWGMMA::K, 1);
                                    auto desc_b = mma::sm90::make_smem_desc(
                                        smem_a[stage_idx] + k_plane * LOAD_BLOCK_M * kTMATileK +
                                        k * SwapWGMMA::K, 1);
                                    SwapWGMMA::wgmma(desc_a, desc_b, swap_accum, k);
                                }
                                ptx::warpgroup_commit_batch();
                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                    ptx::warpgroup_fence_operand(swap_accum[i]);
                                ptx::warpgroup_wait<0>();

                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                    const uint32_t token_0 = i * 8 + col_idx * 2;
                                    const uint32_t token_1 = token_0 + 1;
                                    const float scale_0 = token_0 < valid_m ?
                                        ptx::ld_shared(smem_sfa[stage_idx] + k_plane * kL2SFAHalfStride + token_0) : 0.0f;
                                    const float scale_1 = token_1 < valid_m ?
                                        ptx::ld_shared(smem_sfa[stage_idx] + k_plane * kL2SFAHalfStride + token_1) : 0.0f;
                                    if constexpr (kBF16ScaledAccum) {
                                        swap_final_bf16[2 * i] = __hfma2(
                                            __floats2bfloat162_rn(swap_accum[4 * i], swap_accum[4 * i + 1]),
                                            __floats2bfloat162_rn(scale_0 * gate_sf, scale_1 * gate_sf),
                                            swap_final_bf16[2 * i]);
                                        swap_final_bf16[2 * i + 1] = __hfma2(
                                            __floats2bfloat162_rn(swap_accum[4 * i + 2], swap_accum[4 * i + 3]),
                                            __floats2bfloat162_rn(scale_0 * up_sf, scale_1 * up_sf),
                                            swap_final_bf16[2 * i + 1]);
                                    } else {
                                        final_accum[i * 4 + 0] += scale_0 * gate_sf * swap_accum[i * 4 + 0];
                                        final_accum[i * 4 + 2] += scale_0 * up_sf * swap_accum[i * 4 + 2];
                                        final_accum[i * 4 + 1] += scale_1 * gate_sf * swap_accum[i * 4 + 1];
                                        final_accum[i * 4 + 3] += scale_1 * up_sf * swap_accum[i * 4 + 3];
                                    }
                                }
                            }
                            arrive_empty_barrier(stage_idx);
                        } else {
                            const uint32_t sf_n = (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                            const float* base = l2_weights_sf + local_expert_idx * kL2SFPerExpert;

                            #pragma unroll
                            for (uint32_t sf_group = 0; sf_group < kNumL2SFAKGroups; ++ sf_group) {
                                const uint32_t k_plane = sf_group / 2u;
                                const uint32_t k_offset = (sf_group & 1u) * kL2ActsSFGranK;
                                const uint32_t sf_k = k_block_idx * kNumTMATilesPerStage + k_plane;
                                const float l2_sf = __ldg(base + sf_n * kL2SFKBlocks + sf_k);

                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                    ptx::warpgroup_fence_operand(swap_accum[i]);
                                ptx::warpgroup_arrive();
                                #pragma unroll
                                for (uint32_t k = 0; k < kL2ActsSFGranK / SwapWGMMA::K; ++ k) {
                                    auto desc_a = mma::sm90::make_smem_desc(
                                        smem_b[stage_idx] + k_plane * LOAD_BLOCK_N * kTMATileK +
                                        wg_n_idx * kTMATileK + k_offset + k * SwapWGMMA::K, 1);
                                    auto desc_b = mma::sm90::make_smem_desc(
                                        smem_a[stage_idx] + k_plane * LOAD_BLOCK_M * kTMATileK +
                                        k_offset + k * SwapWGMMA::K, 1);
                                    SwapWGMMA::wgmma(desc_a, desc_b, swap_accum, k);
                                }
                                ptx::warpgroup_commit_batch();
                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                    ptx::warpgroup_fence_operand(swap_accum[i]);
                                ptx::warpgroup_wait<0>();

                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                    const uint32_t token_0 = i * 8 + col_idx * 2;
                                    const uint32_t token_1 = token_0 + 1;
                                    const float scale_0 = token_0 < valid_m ?
                                        ptx::ld_shared(smem_sfa[stage_idx] + sf_group * kL2SFAHalfStride + token_0) : 0.0f;
                                    const float scale_1 = token_1 < valid_m ?
                                        ptx::ld_shared(smem_sfa[stage_idx] + sf_group * kL2SFAHalfStride + token_1) : 0.0f;
                                    if constexpr (kBF16ScaledAccum) {
                                        swap_final_bf16[2 * i] = __hfma2(
                                            __floats2bfloat162_rn(swap_accum[4 * i], swap_accum[4 * i + 1]),
                                            __floats2bfloat162_rn(scale_0 * l2_sf, scale_1 * l2_sf),
                                            swap_final_bf16[2 * i]);
                                        swap_final_bf16[2 * i + 1] = __hfma2(
                                            __floats2bfloat162_rn(swap_accum[4 * i + 2], swap_accum[4 * i + 3]),
                                            __floats2bfloat162_rn(scale_0 * l2_sf, scale_1 * l2_sf),
                                            swap_final_bf16[2 * i + 1]);
                                    } else {
                                        final_accum[i * 4 + 0] += scale_0 * l2_sf * swap_accum[i * 4 + 0];
                                        final_accum[i * 4 + 2] += scale_0 * l2_sf * swap_accum[i * 4 + 2];
                                        final_accum[i * 4 + 1] += scale_1 * l2_sf * swap_accum[i * 4 + 1];
                                        final_accum[i * 4 + 3] += scale_1 * l2_sf * swap_accum[i * 4 + 3];
                                    }
                                }
                            }
                            arrive_empty_barrier(stage_idx);
                        }
}

