#pragma once
// SM90 MegaMoE semantic stage: the flattened chunk Combine of the epilogue warps
// (one (token, sub-chunk) item per work id, register-reduce or SMEM-staged).
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kRunChunks,
          bool kWeaveSm90RegComb, bool kDedupScatActive, bool kHbmScatQueueActive,
          uint32_t kCombineInputHiddenBytes, uint32_t kCombineOutputHiddenBytes,
          uint32_t kInputChunkBytes, uint32_t kOutputChunkBytes, uint32_t kElemsPerVector,
          uint32_t kNumBF16PairsPerVector, uint32_t kCombineElementBytes,
          uint32_t kCombineInputChunkBytes, uint32_t kCombineOutputChunkBytes,
          typename MaskFn, typename WorkspaceT, typename CombineBufT, typename SymBufferT,
          typename InputTopkBufT, typename StoreBufferT>
__device__ __forceinline__ static void
weave_sm90_run_flattened_combine(MaskFn&& compute_token_combine_mask, const WorkspaceT& workspace,
                                 const CombineBufT& combine_token_buffer,
                                 const SymBufferT& sym_buffer, const InputTopkBufT& input_topk_idx_buffer,
                                 StoreBufferT* combine_store_buffer, void* y,
                                 const uint32_t num_tokens, const uint32_t sm_idx,
                                 const uint32_t epilogue_warp_idx, const uint32_t lane_idx) {
            constexpr uint32_t kRunChunkElems = kHidden / kRunChunks;
            constexpr uint32_t kRunInputBytes = kCombineInputHiddenBytes / kRunChunks;
            constexpr uint32_t kRunOutputBytes = kCombineOutputHiddenBytes / kRunChunks;
            constexpr uint32_t kRunVecsPerLane = kRunChunkElems / (32u * kElemsPerVector);
            DG_STATIC_ASSERT(kRunInputBytes <= kInputChunkBytes and kRunOutputBytes <= kOutputChunkBytes,
                             "Flattened combine chunk exceeds warp SMEM staging buffer");

            const uint32_t total_items = num_tokens * kRunChunks;
            const bool y_aligned_16 = (reinterpret_cast<uintptr_t>(y) & 15u) == 0u;
            uint32_t cached_token = 0xffffffffu;
            uint32_t cached_mask = 0u;
            for (uint32_t work_id = sm_idx * kNumEpilogueWarps + epilogue_warp_idx;
                 work_id < total_items;
                 work_id += kNumSMs * kNumEpilogueWarps) {
                const uint32_t token_idx = work_id / kRunChunks;
                const uint32_t chunk = work_id - token_idx * kRunChunks;
                if (token_idx != cached_token) {
                    cached_token = token_idx;
                    cached_mask = compute_token_combine_mask(token_idx);
                }
                const uint32_t input_chunk_byte_offset = chunk * kRunInputBytes;
                const uint32_t output_chunk_byte_offset = chunk * kRunOutputBytes;

                if constexpr (kWeaveSm90RegComb and kRunVecsPerLane <= 2u) {
                    uint32_t mask = cached_mask;
                    float2 reduced[kRunVecsPerLane * kNumBF16PairsPerVector] = {};
                    while (mask & (mask - 1u)) {
                        const uint32_t slot0 = static_cast<uint32_t>(__ffs(mask) - 1);
                        mask &= (mask - 1u);
                        const uint32_t slot1 = static_cast<uint32_t>(__ffs(mask) - 1);
                        mask &= (mask - 1u);

                        const auto* src0 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot0)
                                                    .get_data_buffer(token_idx).get_base_ptr(),
                                input_chunk_byte_offset));
                        const auto* src1 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot1)
                                                    .get_data_buffer(token_idx).get_base_ptr(),
                                input_chunk_byte_offset));

                        uint4 v0[kRunVecsPerLane];
                        uint4 v1[kRunVecsPerLane];
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j)
                            v0[j] = ptx::ld_evict_first(src0 + j * 32u + lane_idx);
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j)
                            v1[j] = ptx::ld_evict_first(src1 + j * 32u + lane_idx);

                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            const auto* bf0 = reinterpret_cast<const nv_bfloat162*>(&v0[j]);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                ptx::accumulate(
                                    reduced[j * kNumBF16PairsPerVector + l],
                                    bf0[l]);
                        }
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            const auto* bf1 = reinterpret_cast<const nv_bfloat162*>(&v1[j]);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                ptx::accumulate(
                                    reduced[j * kNumBF16PairsPerVector + l],
                                    bf1[l]);
                        }
                    }
                    if (mask) {
                        const uint32_t slot0 = static_cast<uint32_t>(__ffs(mask) - 1);
                        const auto* src0 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot0)
                                                    .get_data_buffer(token_idx).get_base_ptr(),
                                input_chunk_byte_offset));
                        uint4 v0[kRunVecsPerLane];
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j)
                            v0[j] = ptx::ld_evict_first(src0 + j * 32u + lane_idx);
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            const auto* bf0 = reinterpret_cast<const nv_bfloat162*>(&v0[j]);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                ptx::accumulate(
                                    reduced[j * kNumBF16PairsPerVector + l],
                                    bf0[l]);
                        }
                    }

                    auto* dst_y_ptr = math::advance_ptr<uint8_t>(
                        y,
                        static_cast<uint64_t>(token_idx) * kCombineOutputHiddenBytes +
                            output_chunk_byte_offset);
                    if (y_aligned_16) {
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            uint4 casted;
                            auto* casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                casted_bf16[l] = __float22bfloat162_rn(
                                    reduced[j * kNumBF16PairsPerVector + l]);
                            *reinterpret_cast<uint4*>(dst_y_ptr + (j * 32u + lane_idx) * 16u) = casted;
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            auto* dst_bf16 = reinterpret_cast<nv_bfloat16*>(
                                dst_y_ptr + (j * 32u + lane_idx) * 16u);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l) {
                                const float2 r_pair = reduced[j * kNumBF16PairsPerVector + l];
                                dst_bf16[2u * l + 0u] = __float2bfloat16_rn(r_pair.x);
                                dst_bf16[2u * l + 1u] = __float2bfloat16_rn(r_pair.y);
                            }
                        }
                    }
                } else {
                    uint32_t mask = cached_mask;
                    const auto move_mask_and_load = [&](const uint32_t& i) {
                        if (mask) {
                            const uint32_t slot_idx = __ffs(mask) - 1;
                            mask ^= 1u << slot_idx;
                            __syncwarp();
                            if (cute::elect_one_sync()) {
                                const auto src_ptr = math::advance_ptr<uint8_t>(
                                    combine_token_buffer.get_rank_buffer(slot_idx)
                                                        .get_data_buffer(token_idx).get_base_ptr(),
                                    input_chunk_byte_offset);
                                ptx::tma_load_1d(
                                    combine_load_buffer[i], src_ptr,
                                    combine_load_barriers[i], kRunInputBytes);
                                ptx::mbarrier_arrive_and_set_tx(
                                    combine_load_barriers[i], kRunInputBytes);
                            }
                            __syncwarp();
                            return true;
                        }
                        return false;
                    };

                    bool do_reduce = move_mask_and_load(load_stage_idx);
                    float2 reduced[kRunVecsPerLane * kNumBF16PairsPerVector] = {};
                    while (do_reduce) {
                        do_reduce = move_mask_and_load(load_stage_idx ^ 1);
                        combine_load_barriers[load_stage_idx]->wait(combine_phase);
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            const uint32_t vector_idx = j * 32 + lane_idx;
                            const auto packed = *reinterpret_cast<const uint4*>(
                                combine_load_buffer[load_stage_idx] +
                                vector_idx * kInputVectorBytes);
                            const auto bf16_values =
                                reinterpret_cast<const nv_bfloat162*>(&packed);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                ptx::accumulate(
                                    reduced[j * kNumBF16PairsPerVector + l],
                                    bf16_values[l]);
                        }
                        combine_phase ^= load_stage_idx;
                        load_stage_idx ^= 1;
                    }

                    #pragma unroll
                    for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                        uint4 casted;
                        auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                        #pragma unroll
                        for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                            casted_bf16[l] = __float22bfloat162_rn(
                                reduced[j * kNumBF16PairsPerVector + l]);

                        if (j == 0) {
                            ptx::tma_store_wait<0>();
                            __syncwarp();
                        }
                        ptx::st_shared(combine_store_buffer + j * 32 + lane_idx,
                                       casted.x, casted.y, casted.z, casted.w);
                    }
                    __syncwarp();

                    if (cute::elect_one_sync()) {
                        cute::tma_store_fence();
                        ptx::tma_store_1d(
                            math::advance_ptr(
                                y,
                                static_cast<uint64_t>(token_idx) * kCombineOutputHiddenBytes +
                                    output_chunk_byte_offset),
                            combine_store_buffer, kRunOutputBytes);
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }
            }
}
