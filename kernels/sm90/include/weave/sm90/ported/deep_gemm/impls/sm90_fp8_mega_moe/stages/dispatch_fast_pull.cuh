#pragma once

// SM90 MegaMoE semantic stage: register-direct fast pull: local-rank copy, dedup leader/follower row copy and TMA pull fallback.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kNumSFFloats, typename T_copy_local_pool_token, typename T_current_rank_in_expert_idx, typename T_drain_one_dedup_fifo, typename T_fifo_count, typename T_fifo_tail, typename T_input_sf_buffer, typename T_input_token_buffer, typename T_l1_sf_buffer, typename T_l1_token_buffer, typename T_l1_topk_weights_buffer, typename T_lane_idx, typename T_m_block_pool_idx, typename T_my_dedup_fifo, typename T_packed_topk_meta, typename T_pool_token_idx, typename T_pull_buffer, typename T_pull_mbarrier, typename T_pull_mbarrier_phase, typename T_slot_meta_ptr, typename T_src_token_idx, typename T_sym_buffer, typename T_workspace>
__device__ __forceinline__ void weave_sm90_dispatch_fast_pull_direct(
    T_copy_local_pool_token& copy_local_pool_token, T_current_rank_in_expert_idx& current_rank_in_expert_idx, T_drain_one_dedup_fifo& drain_one_dedup_fifo, T_fifo_count& fifo_count, T_fifo_tail& fifo_tail, T_input_sf_buffer& input_sf_buffer, T_input_token_buffer& input_token_buffer, T_l1_sf_buffer& l1_sf_buffer, T_l1_token_buffer& l1_token_buffer, T_l1_topk_weights_buffer& l1_topk_weights_buffer, T_lane_idx& lane_idx, T_m_block_pool_idx& m_block_pool_idx, T_my_dedup_fifo& my_dedup_fifo, T_packed_topk_meta& packed_topk_meta, T_pool_token_idx& pool_token_idx, T_pull_buffer& pull_buffer, T_pull_mbarrier& pull_mbarrier, T_pull_mbarrier_phase& pull_mbarrier_phase, T_slot_meta_ptr& slot_meta_ptr, T_src_token_idx& src_token_idx, T_sym_buffer& sym_buffer, T_workspace& workspace) {
#if defined(SM90_MOE_DEDUP_DISP) && SM90_MOE_DEDUP_DISP
    constexpr bool kWeaveSm90DedupDispReq = true;
#else
    constexpr bool kWeaveSm90DedupDispReq = false;
#endif
    constexpr bool kWeaveSm90DedupDisp =
        kWeaveSm90DedupDispReq and ((3u * (kNumMaxPoolTokens / 8u)) >= kNumRanks * kNumMaxTokensPerRank);
    constexpr uint32_t kRegPullBytes = static_cast<uint32_t>(WEAVE_REG_PULL_BYTES);
    constexpr uint32_t kRegPullVecsPerLane = kRegPullBytes == 0u ? 1u : kRegPullBytes / (32u * 16u);
    constexpr uint32_t kRegPullChunkVecs = 32u * kRegPullVecsPerLane;
    constexpr uint32_t kRegPullTokenVecs = kHidden / 16u;
    constexpr uint32_t kDedupFifoCap = 16u;
                const uint32_t pushed_weight_bits = *(slot_meta_ptr + kNumMaxTokensPerRank);
                auto* local_sf_ptr = l1_sf_buffer.template get_base_ptr<float>();

                if (current_rank_in_expert_idx == sym_buffer.rank_idx) {
                    // Direct local-rank HBM/L2 vectorized copy (bypasses SMEM + 2x TMA + mbarrier)
                    const auto* src_vec = reinterpret_cast<const uint4*>(
                        input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr());
                    auto* dst_vec = reinterpret_cast<uint4*>(
                        l1_token_buffer.get_data_buffer(pool_token_idx).get_base_ptr());
                    #pragma unroll
                    for (uint32_t v = lane_idx; v < kHidden / 16u; v += 32u) {
                        dst_vec[v] = src_vec[v];
                    }
                    const auto* local_in_sf = input_sf_buffer.get_data_buffer(src_token_idx).template get_base_ptr<float>();
                    #pragma unroll
                    for (uint32_t s = lane_idx; s < kNumSFFloats; s += 32u) {
                        local_sf_ptr[s * kSFPoolStrideTokens + pool_token_idx] = local_in_sf[s];
                    }
                    if (lane_idx == 0) {
                        *l1_topk_weights_buffer.get_data_buffer(pool_token_idx).template get_base_ptr<float>() =
                            __uint_as_float(pushed_weight_bits);
                        *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                            {current_rank_in_expert_idx, src_token_idx, packed_topk_meta};
                    }
                    __syncwarp();
                    if (lane_idx == 0) {
                        ptx::red_add_rel(workspace.get_l1_full_count_ptr(m_block_pool_idx), 1u);
                    }
                    __syncwarp();
                } else {
                    uint32_t dedup_prev = 0u;
                    uint32_t* dedup_ptr = nullptr;
                    if constexpr (kWeaveSm90DedupDisp) {
                        dedup_ptr = workspace.get_l1_empty_count_ptr(0) +
                                    current_rank_in_expert_idx * kNumMaxTokensPerRank + src_token_idx;
                        if (lane_idx == 0) {
                            dedup_prev = atomicCAS(dedup_ptr, 0u, 0x40000000u | pool_token_idx);
                        }
                        dedup_prev = __shfl_sync(0xffffffff, dedup_prev, 0);
                    }

                    if (not kWeaveSm90DedupDisp or dedup_prev == 0u) {
                        // Unique remote token (or dedup leader): overlapped NVLink TMA + vectorized float4 SF
                        if constexpr (kRegPullBytes == 0u) {
                            if (cute::elect_one_sync()) {
                                ptx::tma_load_1d(
                                    pull_buffer.get_base_ptr(),
                                    sym_buffer.map(input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(),
                                                   current_rank_in_expert_idx),
                                    pull_mbarrier, kHidden);
                                ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kHidden);
                            }
                        } else {
                            // Zero-SMEM register-direct pull: each warp moves the token in
                            // kRegPullBytes chunks; every lane issues all kRegPullVecsPerLane
                            // NVLink loads of a chunk before its local pool stores.
                            const auto* src_vec = reinterpret_cast<const uint4*>(
                                sym_buffer.map(input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(),
                                               current_rank_in_expert_idx));
                            auto* dst_vec = reinterpret_cast<uint4*>(
                                l1_token_buffer.get_data_buffer(pool_token_idx).get_base_ptr());
                            #pragma unroll
                            for (uint32_t base_v = 0u; base_v < kRegPullTokenVecs; base_v += kRegPullChunkVecs) {
                                uint4 pull_regs[kRegPullVecsPerLane];
                                #pragma unroll
                                for (uint32_t r = 0u; r < kRegPullVecsPerLane; ++ r) {
                                    const uint32_t v = base_v + r * 32u + lane_idx;
                                    if (v < kRegPullTokenVecs)
                                        pull_regs[r] = __ldcg(src_vec + v);
                                }
                                #pragma unroll
                                for (uint32_t r = 0u; r < kRegPullVecsPerLane; ++ r) {
                                    const uint32_t v = base_v + r * 32u + lane_idx;
                                    if (v < kRegPullTokenVecs)
                                        dst_vec[v] = pull_regs[r];
                                }
                            }
                        }
                        const auto* remote_sf_ptr = sym_buffer.map(
                            input_sf_buffer.get_data_buffer(src_token_idx).template get_base_ptr<float>(),
                            current_rank_in_expert_idx);
                        if constexpr (kNumSFFloats % 4u == 0u and kNumSFFloats / 4u <= 32u) {
                            if (lane_idx < kNumSFFloats / 4u) {
                                const float4 sf4 = ptx::ld_global(reinterpret_cast<const float4*>(remote_sf_ptr) + lane_idx);
                                const uint32_t base_s = lane_idx * 4u;
                                local_sf_ptr[(base_s + 0u) * kSFPoolStrideTokens + pool_token_idx] = sf4.x;
                                local_sf_ptr[(base_s + 1u) * kSFPoolStrideTokens + pool_token_idx] = sf4.y;
                                local_sf_ptr[(base_s + 2u) * kSFPoolStrideTokens + pool_token_idx] = sf4.z;
                                local_sf_ptr[(base_s + 3u) * kSFPoolStrideTokens + pool_token_idx] = sf4.w;
                            }
                        } else {
                            #pragma unroll
                            for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumSFFloats, 32u); ++ i) {
                                const uint32_t j = i * 32 + lane_idx;
                                if (j < kNumSFFloats)
                                    local_sf_ptr[j * kSFPoolStrideTokens + pool_token_idx] = remote_sf_ptr[j];
                            }
                        }
                        if (lane_idx == 0) {
                            *l1_topk_weights_buffer.get_data_buffer(pool_token_idx).template get_base_ptr<float>() =
                                __uint_as_float(pushed_weight_bits);
                            *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                                {current_rank_in_expert_idx, src_token_idx, packed_topk_meta};
                        }
                        __syncwarp();
                        if constexpr (kRegPullBytes == 0u) {
                            if (cute::elect_one_sync()) {
                                ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);
                                ptx::tma_store_1d(
                                    l1_token_buffer.get_data_buffer(pool_token_idx).get_base_ptr(),
                                    pull_buffer.get_base_ptr(), pull_buffer.get_num_bytes());
                                cute::tma_store_arrive();
                                ptx::tma_store_wait<0>();
                                if constexpr (kWeaveSm90DedupDisp) {
                                    asm volatile("st.release.gpu.global.u32 [%0], %1;"
                                                 :: "l"(dedup_ptr), "r"(0x80000000u | pool_token_idx) : "memory");
                                }
                                ptx::red_add_rel(workspace.get_l1_full_count_ptr(m_block_pool_idx), 1u);
                            }
                        } else {
                            // The warp-synchronous generic stores above are ordered before
                            // lane 0's GPU-scope release (same contract as the local-rank copy);
                            // the GEMM producer issues fence.proxy.async before its TMA reads.
                            if (lane_idx == 0) {
                                if constexpr (kWeaveSm90DedupDisp) {
                                    asm volatile("st.release.gpu.global.u32 [%0], %1;"
                                                 :: "l"(dedup_ptr), "r"(0x80000000u | pool_token_idx) : "memory");
                                }
                                ptx::red_add_rel(workspace.get_l1_full_count_ptr(m_block_pool_idx), 1u);
                            }
                        }
                        __syncwarp();
                    } else if ((dedup_prev & 0x80000000u) != 0u) {
                        // Leader already published token to local L1 pool -> copy from local L2!
                        if (lane_idx == 0) {
                            (void)ptx::ld_acq(dedup_ptr);
                        }
                        __syncwarp();
                        copy_local_pool_token(
                            pool_token_idx, dedup_prev & 0x3fffffffu,
                            current_rank_in_expert_idx, src_token_idx,
                            packed_topk_meta, pushed_weight_bits, m_block_pool_idx);
                    } else {
                        // Leader still in flight -> defer into circular SMEM FIFO so unique pulls continue!
                        if (fifo_count == kDedupFifoCap) {
                            drain_one_dedup_fifo(true);
                        }
                        if (lane_idx == 0) {
                            my_dedup_fifo[fifo_tail] = {
                                pool_token_idx,
                                dedup_prev & 0x3fffffffu,
                                current_rank_in_expert_idx,
                                src_token_idx,
                                packed_topk_meta,
                                pushed_weight_bits,
                                m_block_pool_idx,
                                0u
                            };
                        }
                        __syncwarp();
                        fifo_tail = (fifo_tail + 1u) & (kDedupFifoCap - 1u);
                        ++ fifo_count;
                    }
                    if constexpr (kWeaveSm90DedupDisp) {
                        drain_one_dedup_fifo(false);
                    }
                }
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kNumSFFloats, typename T_current_rank_in_expert_idx, typename T_input_sf_buffer, typename T_input_token_buffer, typename T_input_topk_weights_buffer, typename T_l1_sf_buffer, typename T_l1_token_buffer, typename T_l1_topk_weights_buffer, typename T_lane_idx, typename T_m_block_pool_idx, typename T_packed_topk_meta, typename T_pool_token_idx, typename T_pull_buffer, typename T_pull_mbarrier, typename T_pull_mbarrier_phase, typename T_src_token_idx, typename T_src_token_topk_idx, typename T_sym_buffer, typename T_workspace>
__device__ __forceinline__ void weave_sm90_dispatch_fast_pull_tma(
    T_current_rank_in_expert_idx& current_rank_in_expert_idx, T_input_sf_buffer& input_sf_buffer, T_input_token_buffer& input_token_buffer, T_input_topk_weights_buffer& input_topk_weights_buffer, T_l1_sf_buffer& l1_sf_buffer, T_l1_token_buffer& l1_token_buffer, T_l1_topk_weights_buffer& l1_topk_weights_buffer, T_lane_idx& lane_idx, T_m_block_pool_idx& m_block_pool_idx, T_packed_topk_meta& packed_topk_meta, T_pool_token_idx& pool_token_idx, T_pull_buffer& pull_buffer, T_pull_mbarrier& pull_mbarrier, T_pull_mbarrier_phase& pull_mbarrier_phase, T_src_token_idx& src_token_idx, T_src_token_topk_idx& src_token_topk_idx, T_sym_buffer& sym_buffer, T_workspace& workspace) {
                // TMA pull token data into SMEM (Official path)
                if (cute::elect_one_sync()) {
                    ptx::tma_load_1d(
                        pull_buffer.get_base_ptr(),
                        sym_buffer.map(input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(),
                                       current_rank_in_expert_idx),
                        pull_mbarrier, kHidden);
                }
                __syncwarp();

                const auto remote_sf_ptr = sym_buffer.map(
                    input_sf_buffer.get_data_buffer(src_token_idx).template get_base_ptr<float>(),
                    current_rank_in_expert_idx);
                const auto local_sf_ptr  = l1_sf_buffer.template get_base_ptr<float>();
                #pragma unroll
                for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumSFFloats, 32u); ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    if (j < kNumSFFloats)
                        local_sf_ptr[j * kSFPoolStrideTokens + pool_token_idx] = remote_sf_ptr[j];
                }
                __syncwarp();

                if (cute::elect_one_sync()) {
                    const auto weight = *sym_buffer.map(
                        input_topk_weights_buffer.template get_base_ptr<float>() + src_token_topk_idx,
                        current_rank_in_expert_idx);
                    *l1_topk_weights_buffer.get_data_buffer(pool_token_idx).template get_base_ptr<float>() = weight;

                    ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kHidden);
                    ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);

                    ptx::tma_store_1d(
                        l1_token_buffer.get_data_buffer(pool_token_idx).get_base_ptr(),
                        pull_buffer.get_base_ptr(), pull_buffer.get_num_bytes());

                    *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                        {current_rank_in_expert_idx, src_token_idx, packed_topk_meta};

                    cute::tma_store_arrive();
                    ptx::tma_store_wait<0>();
                    ptx::red_add_rel(workspace.get_l1_full_count_ptr(m_block_pool_idx), 1);
                }
                __syncwarp();
}

