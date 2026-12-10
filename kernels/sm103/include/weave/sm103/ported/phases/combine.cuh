#pragma once

#include <type_traits>
#include <weave/sm103/ported/impls/kernel_config.cuh>

namespace deep_gemm::detail {

template <typename Config, uint32_t kNumEpilogueRegisters, uint32_t kNumChunks>
__device__ __forceinline__ void combine_reduce(
    void* y, const uint32_t num_tokens, const typename Config::output_dtype_t* rms_weights,
    const float rms_eps, const uint32_t sm_idx, const uint32_t lane_idx,
    const uint32_t epilogue_warp_idx, const uint32_t epilogue_thread_idx,
    const auto& sym_buffer, const auto& buffer, const auto& workspace, auto& shared_storage,
    const auto& combine_load_buffer, auto& combine_load_barriers, float* smem_rms_weights,
    uint32_t& rms_stage_idx, uint32_t& combine_phase, uint32_t& load_stage_idx) {
    using output_dtype_t = typename Config::output_dtype_t;
    static constexpr uint32_t kHidden = Config::kHidden, kNumTopk = Config::kNumTopk;
    static constexpr uint32_t kNumSharedExperts = Config::kNumSharedExperts;
    static constexpr uint32_t kNumEpilogueWarps = Config::kNumEpilogueWarps;
    static constexpr uint32_t kNumEpilogueThreads = Config::kNumEpilogueThreads;
    static constexpr uint32_t kNumRanks = Config::kNumRanks, kNumSMs = Config::kNumSMs;
    static constexpr uint32_t kNumExpertsPerRank = Config::kNumExpertsPerRank;
    static constexpr bool kHasShared = Config::kHasShared, kWithRMSNorm = Config::kWithRMSNorm;
    constexpr bool kIsOutputFP32 = cute::is_same_v<output_dtype_t, float>;
    constexpr uint32_t kEpilogueFullBarrierIdx = 2;
    constexpr uint32_t kRMSNormBarrierStartIdx = 3 + Config::kNumEpilogueWarpgroups;
    constexpr uint32_t kNumHiddenBytes = kHidden * sizeof(nv_bfloat16);
    constexpr uint32_t kNumElemsPerUint4 = sizeof(uint4) / sizeof(nv_bfloat162);
    constexpr uint32_t kNumChunkBytes = kNumHiddenBytes / kNumChunks;
    constexpr uint32_t kNumChunkUint4 = kNumChunkBytes / sizeof(uint4);
    constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / 32;
        // Cache RMSNorm weights once as FP32 in shared memory for all epilogue warps
        if constexpr (kWithRMSNorm) {
            for (uint32_t i = epilogue_thread_idx; i < kHidden; i += kNumEpilogueThreads)
                smem_rms_weights[i] = static_cast<float>(rms_weights[i]);
            ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
        }

        // Iterate over all token chunks, 1 token 1 topk latency: ~3 us
        // RMSNorm keeps a token's chunks in adjacent warps of the same CTA
        constexpr uint32_t kNumWarpsPerCombineGroup = kWithRMSNorm ? kNumChunks : 1;
        constexpr uint32_t kNumCombineStride = kNumSMs * kNumEpilogueWarps;
        DG_STATIC_ASSERT(kNumCombineStride % kNumChunks == 0, "Combine stride must preserve chunk index");
        const uint32_t combine_group_idx = epilogue_warp_idx / kNumWarpsPerCombineGroup * kNumSMs + sm_idx;
        const uint32_t first_token_chunk_idx = combine_group_idx * kNumWarpsPerCombineGroup +
                                               epilogue_warp_idx % kNumWarpsPerCombineGroup;
        const uint32_t chunk_idx = first_token_chunk_idx % kNumChunks;
        const uint32_t chunk_byte_offset = chunk_idx * kNumChunkBytes;

        // Order local shared-expert generic stores before async TMA loads if shared experts are active
        if constexpr (kNumSharedExperts > 0)
            ptx::fence_async_global();

        using ready_mask_t = cute::conditional_t<(kNumRanks <= 32u), uint32_t, uint64_t>;
        // Per-slot wait keeps peer pointers live across the combine accumulators; use eager cached wait
        // when epilogue register headroom is tight (e.g. 128-reg accumulators with <=168 epilogue regs).
        constexpr bool kWaitPerSlot = (kNumUint4PerLane * 8u + 48u <= kNumEpilogueRegisters) and not kHasShared;
        ready_mask_t known_ready_ranks = 0;
        for (uint32_t token_chunk_idx = first_token_chunk_idx; token_chunk_idx < num_tokens * kNumChunks; token_chunk_idx += kNumCombineStride) {
            const uint32_t token_idx = token_chunk_idx / kNumChunks;

            // Read top-k slot indices: each lane reads one slot, then broadcast via exchange
            const int stored_topk_slot_idx = lane_idx < kNumTopk ?
                static_cast<int>(buffer.input_topk_idx_buffer.template get_base_ptr<int64_t>()[token_idx * kNumTopk + lane_idx]) :
                (kNumSharedExperts > 0 and lane_idx == kNumTopk ? static_cast<int>(kNumTopk) : -1);
            const uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);

            // Cache already-ready peer ranks across token chunks and wait per-slot when register budget allows
            // (sgl-project/DeepGEMM #147 75cfbcd + #160 a96d065).
            const bool is_routed = lane_idx < kNumTopk and stored_topk_slot_idx >= 0;
            const uint32_t peer_rank = is_routed ? static_cast<uint32_t>(stored_topk_slot_idx) / kNumExpertsPerRank : 0u;
            const ready_mask_t peer_rank_bit = (kWaitPerSlot and kNumRanks <= 64 and is_routed) ? (ready_mask_t(1) << peer_rank) : ready_mask_t(0);
            const auto peer_ready_ptr = workspace.get_combine_ready_count_ptr(peer_rank);
            // Without per-slot wait the mask is never updated, so keep is_lane_ready independent of it
            // (lets the compiler drop the cross-chunk caching machinery on tight epilogue budgets).
            bool is_lane_ready = not is_routed or (kWaitPerSlot and ((known_ready_ranks & peer_rank_bit) != 0));
            const auto record_ready_ranks = [&]() {
                if constexpr (kWaitPerSlot) {
                    if constexpr (kNumRanks <= 32) {
                        known_ready_ranks |= __reduce_or_sync(
                            0xffffffff, is_lane_ready ? static_cast<uint32_t>(peer_rank_bit) : 0u);
                    } else if constexpr (kNumRanks <= 64) {
                        const uint64_t ready_bit = is_lane_ready ? static_cast<uint64_t>(peer_rank_bit) : 0ull;
                        known_ready_ranks |=
                            static_cast<uint64_t>(__reduce_or_sync(0xffffffff, static_cast<uint32_t>(ready_bit))) |
                            (static_cast<uint64_t>(__reduce_or_sync(0xffffffff, static_cast<uint32_t>(ready_bit >> 32))) << 32);
                    }
                }
            };
            const auto wait_slot_ready = [&](const uint32_t& slot_idx) {
                if constexpr (kWaitPerSlot) {
                    if ((__ballot_sync(0xffffffff, is_lane_ready) >> slot_idx) & 1u)
                        return;
                    comm::wait_until([&]() {
                        if (not is_lane_ready)
                            is_lane_ready = ptx::ld_acq_sys(peer_ready_ptr) == 0;
                        return (__ballot_sync(0xffffffff, is_lane_ready) >> slot_idx & 1u) != 0;
                    }, [&]() { printf("DeepGEMM combine peers timeout: rank=%u, token=%u\n", sym_buffer.rank_idx, token_idx); });
                    ptx::fence_async_global();
                    record_ready_ranks();
                }
            };
            if constexpr (not kWaitPerSlot) {
                if (not __all_sync(0xffffffff, is_lane_ready)) {
                    comm::wait_until([&]() {
                        if (not is_lane_ready)
                            is_lane_ready = ptx::ld_acq_sys(peer_ready_ptr) == 0;
                        return __all_sync(0xffffffff, is_lane_ready);
                    }, [&]() { printf("DeepGEMM combine peers timeout: rank=%u, token=%u\n", sym_buffer.rank_idx, token_idx); });
                    ptx::fence_async_global();
                }
            }

            // Move mask and load
            uint32_t mask = total_mask;
            const auto move_mask_and_load = [&](const uint32_t& i) {
                if (mask) {
                    // Shared slot goes first, then routed slots in top-k order
                    const uint32_t slot_idx = (mask >> kNumTopk) ? kNumTopk : __ffs(mask) - 1;
                    mask ^= 1 << slot_idx;
                    if constexpr (kWaitPerSlot)
                        wait_slot_ready(slot_idx);

                    // Load
                    if (cute::elect_one_sync()) {
                        const auto src_ptr = math::advance_ptr<uint8_t>(
                            buffer.combine_token_buffer.get_rank_buffer(slot_idx)
                                                .get_data_buffer(token_idx).get_base_ptr(),
                            chunk_byte_offset);
                        ptx::tma_load_1d(combine_load_buffer[i], src_ptr, combine_load_barriers[i], kNumChunkBytes);
                        ptx::mbarrier_arrive_and_set_tx(combine_load_barriers[i], kNumChunkBytes);
                    }
                    __syncwarp();
                    return true;
                }
                return false;
            };

            // Load the first selection
            bool do_reduce = move_mask_and_load(load_stage_idx);

            // Accumulate all top-k contributions for this chunk in float registers
            float2 reduced[kNumUint4PerLane * kNumElemsPerUint4] = {};
            while (do_reduce) {
                // Prefetch next top-k into the buffer while current is being accumulated
                do_reduce = move_mask_and_load(load_stage_idx ^ 1);

                // Accumulate
                combine_load_barriers[load_stage_idx]->wait(combine_phase);
                #pragma unroll
                for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                    const auto uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
                    const auto bf16_values = reinterpret_cast<const nv_bfloat162*>(&uint4_values);
                    #pragma unroll
                    for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                        ptx::accumulate(reduced[j * kNumElemsPerUint4 + l], bf16_values[l]);
                }
                cutlass::arch::fence_view_async_shared();
                combine_phase ^= load_stage_idx;
                load_stage_idx ^= 1;
            }

            float inv_rms = 1.0f;
            if constexpr (kWithRMSNorm) {
                float2 sum_sq[4] = {};
                #pragma unroll
                for (uint32_t value_idx = 0; value_idx < kNumUint4PerLane * kNumElemsPerUint4; ++ value_idx) {
                    // BF16 RMSNorm consumes the BF16-rounded combine output.
                    if constexpr (not kIsOutputFP32)
                        reduced[value_idx] = ptx::cvt_bf16x2_to_fp32x2(__float22bfloat162_rn(reduced[value_idx]));
                    sum_sq[value_idx & 3] = __ffma2_rn(reduced[value_idx], reduced[value_idx], sum_sq[value_idx & 3]);
                }
                const auto sum_01 = __fadd2_rn(sum_sq[0], sum_sq[1]);
                const auto sum_23 = __fadd2_rn(sum_sq[2], sum_sq[3]);
                const auto sum_all = __fadd2_rn(sum_01, sum_23);
                float total_sum_sq = sum_all.x + sum_all.y;
                // All lanes receive the warp sum, so any elected lane can publish it.
                total_sum_sq = math::warp_reduce_sum<32>(total_sum_sq);

                if constexpr (kNumChunks == 2) {
                    const auto rms_stage = shared_storage.reduction.sum_sq[rms_stage_idx];
                    if (cute::elect_one_sync())
                        ptx::st_shared(rms_stage + epilogue_warp_idx, total_sum_sq);
                    ptx::sync_unaligned(64, kRMSNormBarrierStartIdx + epilogue_warp_idx / 2);
                    total_sum_sq += ptx::ld_shared(rms_stage + (epilogue_warp_idx ^ 1));
                    // The next token's barrier orders these reads before this bank is reused.
                    rms_stage_idx ^= 1;
                }
                inv_rms = rsqrtf(total_sum_sq * (1.0f / kHidden) + rms_eps);
            }

            // Apply optional RMSNorm and write directly via coalesced global stores
            const auto inv_rms2 = make_float2(inv_rms, inv_rms);
            #pragma unroll
            for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                const uint32_t hidden_idx = chunk_idx * (kHidden / kNumChunks) +
                    (j * 32 + lane_idx) * (kNumElemsPerUint4 * 2);
                float2 vals[kNumElemsPerUint4];
                #pragma unroll
                for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l) {
                    vals[l] = reduced[j * kNumElemsPerUint4 + l];
                    if constexpr (kWithRMSNorm) {
                        const auto weight = ptx::ld_shared(reinterpret_cast<const float2*>(smem_rms_weights + hidden_idx + l * 2));
                        vals[l] = __fmul2_rn(__fmul2_rn(vals[l], inv_rms2), weight);
                    }
                }

                const auto dst = reinterpret_cast<output_dtype_t*>(y) + static_cast<uint64_t>(token_idx) * kHidden + hidden_idx;
                if constexpr (kIsOutputFP32) {
                    ptx::st_evict_first(dst, vals[0], vals[1], vals[2], vals[3]);
                } else {
                    uint4 casted;
                    auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                    #pragma unroll
                    for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                        casted_bf16[l] = __float22bfloat162_rn(vals[l]);
                    ptx::st_evict_first(reinterpret_cast<uint4*>(dst), casted);
                }
            }
        }
}

} // namespace deep_gemm::detail
