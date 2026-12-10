#pragma once

// SM90 MegaMoE semantic stage: local pool token copy and circular SMEM dedup-FIFO drain.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_l1_sf_buffer, typename T_l1_token_buffer, typename T_l1_topk_weights_buffer, typename T_lane_idx, typename T_workspace>
__device__ __forceinline__ void weave_sm90_copy_local_pool_token(
    const uint32_t& dst_pool_idx, const uint32_t& src_pool_idx, const uint32_t& src_rank, const uint32_t& src_tok, const uint32_t& topk_meta, const uint32_t& w_bits, const uint32_t& m_blk_pool_idx, T_l1_sf_buffer& l1_sf_buffer, T_l1_token_buffer& l1_token_buffer, T_l1_topk_weights_buffer& l1_topk_weights_buffer, T_lane_idx& lane_idx, T_workspace& workspace) {
            const auto* src_vec = reinterpret_cast<const uint4*>(
                l1_token_buffer.get_data_buffer(src_pool_idx).get_base_ptr());
            auto* dst_vec = reinterpret_cast<uint4*>(
                l1_token_buffer.get_data_buffer(dst_pool_idx).get_base_ptr());
            #pragma unroll
            for (uint32_t v = lane_idx; v < kHidden / 16u; v += 32u) {
                dst_vec[v] = src_vec[v];
            }
            constexpr uint32_t kNumSFFloatsLocal = kHidden / 128u;
            auto* local_sf_ptr = l1_sf_buffer.template get_base_ptr<float>();
            #pragma unroll
            for (uint32_t s = lane_idx; s < kNumSFFloatsLocal; s += 32u) {
                local_sf_ptr[s * kSFPoolStrideTokens + dst_pool_idx] =
                    local_sf_ptr[s * kSFPoolStrideTokens + src_pool_idx];
            }
            if (lane_idx == 0) {
                *l1_topk_weights_buffer.get_data_buffer(dst_pool_idx).template get_base_ptr<float>() =
                    __uint_as_float(w_bits);
                *workspace.get_token_src_metadata_ptr(dst_pool_idx) =
                    {src_rank, src_tok, topk_meta};
            }
            __syncwarp();
            if (lane_idx == 0) {
                ptx::red_add_rel(workspace.get_l1_full_count_ptr(m_blk_pool_idx), 1u);
            }
            __syncwarp();
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_copy_local_pool_token, typename T_fifo_count, typename T_fifo_head, typename T_lane_idx, typename T_my_dedup_fifo, typename T_workspace>
__device__ __forceinline__ bool weave_sm90_drain_one_dedup_fifo(
    const bool& block_until_ready, T_copy_local_pool_token& copy_local_pool_token, T_fifo_count& fifo_count, T_fifo_head& fifo_head, T_lane_idx& lane_idx, T_my_dedup_fifo& my_dedup_fifo, T_workspace& workspace) {
    constexpr uint32_t kDedupFifoCap = 16u;
            if (fifo_count == 0u) return false;
            const WeaveSm90DedupDeferredEntry ent = my_dedup_fifo[fifo_head];
            uint32_t* dptr = workspace.get_l1_empty_count_ptr(0) +
                             ent.src_rank_idx * kNumMaxTokensPerRank + ent.src_token_idx;
            uint32_t ready = 0u;
            if (lane_idx == 0) {
                if (block_until_ready) {
                    while ((ptx::ld_acq(dptr) & 0x80000000u) == 0u) {}
                    ready = 1u;
                } else {
                    ready = (ptx::ld_acq(dptr) & 0x80000000u) ? 1u : 0u;
                }
            }
            ready = __shfl_sync(0xffffffff, ready, 0);
            if (not ready) return false;
            copy_local_pool_token(
                ent.pool_token_idx, ent.leader_pool_idx,
                ent.src_rank_idx, ent.src_token_idx,
                ent.packed_topk_meta, ent.weight_bits, ent.m_block_pool_idx);
            fifo_head = (fifo_head + 1u) & (kDedupFifoCap - 1u);
            -- fifo_count;
            return true;
}

