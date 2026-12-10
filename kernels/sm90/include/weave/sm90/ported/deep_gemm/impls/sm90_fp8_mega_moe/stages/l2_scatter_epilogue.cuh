#pragma once
// SM90 MegaMoE semantic stage: L2 (BF16 scatter + readiness publish) epilogue of
// one selected block, executed by the math warpgroup epilogue lanes.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS,
          bool kSwapABActive, bool kDirectL2Scatter, bool kScatDispActive,
          bool kHbmScatQueueActive, bool kWeaveSm90DedupScatReq, bool kScatterOwnerComm,
          bool kWeaveSm90InterleaveActive, bool kWeaveSm90FastSwapL2, bool kWeaveSm90FastSwapEpi,
          uint32_t kCombineElementBytes, uint32_t WG_BLOCK_M, uint32_t WG_BLOCK_N,
          uint32_t kL2SmemStrideN, uint32_t kNumRowsPerWarp,
          uint32_t kHbmScatterChunks, bool kDedupScatActive,
          uint32_t kAccumPerThread, uint32_t kSwapABTokenChunks, uint32_t kTailFuseMax,
          uint32_t kEpilogueFullBarrierIdx, uint32_t kEpilogueWGBarrierStartIdx,
          typename ScatIdxFn, typename WorkspaceT, typename CombineBufT, typename SymBufferT,
          typename BarrierT, typename SmemScatT, typename SmemCdL2T, typename SmemBaseT,
          typename HbmSlotFn, typename HbmEnqueueFn, typename L1TokenBufT>
__device__ __forceinline__ void
weave_sm90_run_l2_scatter_epilogue(float (&final_accum)[kAccumPerThread],
                                   const WorkspaceT& workspace,
                                   const CombineBufT& combine_token_buffer,
                                   const SymBufferT& sym_buffer, BarrierT* scat_free_bar,
                                   BarrierT* scat_ready_bar, uint4* scat_meta_ptr,
                                   SmemScatT* smem_scat_l2, SmemCdL2T* smem_cd_l2,
                                   ScatIdxFn&& get_scat_l2_elem_idx, const bool use_hybrid_tail,
                                   const uint32_t valid_m, const bool valid_r0, const bool valid_r1,
                                   const uint32_t m_idx, const uint32_t n_idx,
                                   const uint32_t n_block_idx, const uint32_t r_0, const uint32_t r_1,
                                   const uint32_t row_block_offset, const uint32_t row_offset_r0,
                                   const uint32_t row_offset_r1,
                                   const uint32_t col_idx, const uint32_t lane_idx,
                                   const uint32_t epilogue_wg_idx, const uint32_t epilogue_warp_idx,
                                   const uint32_t warp_idx_in_wg, SmemBaseT* smem_cd_base,
                                   uint8_t* hbm_stage_base, uint32_t* hbm_chunk_count_base,
                                   uint32_t* hbm_chunks_done_base, const uint32_t hbm_max_chunks,
                                   HbmSlotFn&& hbm_scatter_slot_idx,
                                   HbmEnqueueFn&& hbm_enqueue_descriptor,
                                   const L1TokenBufT& l1_token_buffer,
                                   bool& scat_ever_used, bool& scat_slot_free,
                                   uint32_t& math_scat_phase) {
                if constexpr (kScatDispActive and not kHbmScatQueueActive) {
                    if (valid_m > 0u) {
                        if (not scat_slot_free) {
                            sm90_fp8_mega_moe_scat_bar_wait(scat_free_bar, math_scat_phase);
                            scat_slot_free = true;
                        }
                        if (epilogue_warp_idx == 0 and lane_idx == 0) {
                            const uint32_t main_m = (kTailFuseMax > 0u and valid_m > BLOCK_M) ? BLOCK_M : valid_m;
                            ptx::st_shared(scat_meta_ptr, m_idx, n_block_idx, main_m, 0u);
                        }
                        if (row_block_offset < valid_m) {
                            if constexpr (kSwapABActive) {
                                auto store_scat_u16 = [&](const uint32_t& token,
                                                          const uint32_t& col,
                                                          const float& value) {
                                    const nv_bfloat16 bf = __float2bfloat16_rn(value);
                                    const uint16_t raw = *reinterpret_cast<const uint16_t*>(&bf);
                                    const uint32_t idx = get_scat_l2_elem_idx(epilogue_wg_idx, token, col);
                                    asm volatile("st.shared.u16 [%0], %1;"
                                                 :: "l"(__cvta_generic_to_shared(smem_scat_l2 + idx)),
                                                    "h"(raw));
                                };
                                auto store_l2_swap_chunk = [&](const uint32_t& i) {
                                    const uint32_t token_0 = i * 8 + col_idx * 2;
                                    const uint32_t token_1 = token_0 + 1;
                                    if (token_0 < valid_m) {
                                        store_scat_u16(token_0, r_0, final_accum[i * 4 + 0]);
                                        store_scat_u16(token_0, r_1, final_accum[i * 4 + 2]);
                                    }
                                    if (token_1 < valid_m) {
                                        store_scat_u16(token_1, r_0, final_accum[i * 4 + 1]);
                                        store_scat_u16(token_1, r_1, final_accum[i * 4 + 3]);
                                    }
                                };
                                const uint32_t num_swap_token_chunks = (valid_m + 7u) / 8u;
                                store_l2_swap_chunk(0);
                                if (valid_m > 8) {
                                    #pragma unroll
                                    for (uint32_t i = 1; i < kSwapABTokenChunks; ++ i) {
                                        if (i < num_swap_token_chunks)
                                            store_l2_swap_chunk(i);
                                    }
                                }
                            } else {
                                #pragma unroll
                                for (uint32_t i = 0; i < kAccumPerThread / 8; ++ i) {
                                    const uint32_t chunk_lo = 2 * i, chunk_hi = 2 * i + 1;
                                    auto write_scat_pair = [&](const uint32_t& row,
                                                               const uint32_t& col,
                                                               float value0,
                                                               float value1) {
                                        const uint32_t packed = math::cast_into_bf16_and_pack(value0, value1);
                                        const uint32_t idx = get_scat_l2_elem_idx(epilogue_wg_idx, row, col);
                                        ptx::st_shared(reinterpret_cast<const uint32_t*>(smem_scat_l2 + idx), packed);
                                    };
                                    if (valid_r0) {
                                        write_scat_pair(r_0, chunk_lo * 8 + col_idx * 2,
                                            final_accum[chunk_lo * 4 + 0],
                                            final_accum[chunk_lo * 4 + 1]);
                                        write_scat_pair(r_0, chunk_hi * 8 + col_idx * 2,
                                            final_accum[chunk_hi * 4 + 0],
                                            final_accum[chunk_hi * 4 + 1]);
                                    }
                                    if (valid_r1) {
                                        write_scat_pair(r_1, chunk_lo * 8 + col_idx * 2,
                                            final_accum[chunk_lo * 4 + 2],
                                            final_accum[chunk_lo * 4 + 3]);
                                        write_scat_pair(r_1, chunk_hi * 8 + col_idx * 2,
                                            final_accum[chunk_hi * 4 + 2],
                                            final_accum[chunk_hi * 4 + 3]);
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
                    }
                } else if (row_block_offset < valid_m) {
                if constexpr (kDirectL2Scatter) {
                    DG_STATIC_ASSERT(WG_BLOCK_N == 128, "Direct L2 scatter only supports N128");

                    auto scatter_direct_row = [&](const uint32_t& row_offset, const bool& valid_row,
                                                  const uint32_t& row_accum_offset) {
                        if (valid_row) {
                            uint32_t dst_rank_idx = 0, dst_token_idx = 0, dst_topk_idx = 0;
                            const uint32_t row_group_base = lane_idx - col_idx;
                            if (col_idx == 0) {
                                const auto src_metadata = *workspace.get_token_src_metadata_ptr(m_idx + row_offset);
                                dst_rank_idx = src_metadata.rank_idx;
                                dst_token_idx = src_metadata.token_idx;
                                dst_topk_idx = kWeaveSm90DedupScatReq ? (src_metadata.topk_idx & 0xffu) : src_metadata.topk_idx;
                            }
                            const uint32_t row_group_mask = 0xfu << row_group_base;
                            const int src_lane = static_cast<int>(row_group_base);
                            dst_rank_idx = __shfl_sync(row_group_mask, dst_rank_idx, src_lane);
                            dst_token_idx = __shfl_sync(row_group_mask, dst_token_idx, src_lane);
                            dst_topk_idx = __shfl_sync(row_group_mask, dst_topk_idx, src_lane);
                            const auto dst_token = combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                                   .get_data_buffer(dst_token_idx);
                            auto dst_base = math::advance_ptr<uint8_t>(
                                dst_token.get_base_ptr(), n_idx * kCombineElementBytes);
                            auto mapped_dst_base = sym_buffer.map(dst_base, dst_rank_idx);

                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread / 8; ++ i) {
                                const uint32_t chunk_lo = 2 * i, chunk_hi = 2 * i + 1;
                                const uint32_t col_lo = chunk_lo * 8 + col_idx * 2;
                                const uint32_t col_hi = chunk_hi * 8 + col_idx * 2;
                                const uint32_t packed_lo = math::cast_into_bf16_and_pack(
                                    final_accum[chunk_lo * 4 + row_accum_offset + 0],
                                    final_accum[chunk_lo * 4 + row_accum_offset + 1]);
                                const uint32_t packed_hi = math::cast_into_bf16_and_pack(
                                    final_accum[chunk_hi * 4 + row_accum_offset + 0],
                                    final_accum[chunk_hi * 4 + row_accum_offset + 1]);
                                *reinterpret_cast<uint32_t*>(
                                    mapped_dst_base + col_lo * sizeof(nv_bfloat16)) = packed_lo;
                                *reinterpret_cast<uint32_t*>(
                                    mapped_dst_base + col_hi * sizeof(nv_bfloat16)) = packed_hi;
                            }
                        }
                    };

                    scatter_direct_row(row_offset_r0, valid_r0, 0);
                    scatter_direct_row(row_offset_r1, valid_r1, 2);
                } else {
                    auto store_l2_scalar = [&](const uint32_t& elem_idx, const float& value) {
                        smem_cd_l2[elem_idx] = __float2bfloat16_rn(value);
                    };
                    auto store_l2_pair = [&](const uint32_t& elem_idx,
                                             float value0, float value1) {
                        *reinterpret_cast<uint32_t*>(smem_cd_l2 + elem_idx) =
                            math::cast_into_bf16_and_pack(value0, value1);
                    };
                    if constexpr (kSwapABActive) {
                        constexpr bool kSwapL2XorSwz = kWeaveSm90FastSwapEpi and not kWeaveSm90FastSwapL2;
                        const uint32_t wg_smem_base =
                            epilogue_wg_idx * WG_BLOCK_M * kL2SmemStrideN;
                        const uint32_t r0_col = kSwapL2XorSwz ? (r_0 ^ (col_idx * 16u)) : r_0;
                        const uint32_t r1_col = kSwapL2XorSwz ? (r_1 ^ (col_idx * 16u)) : r_1;
                        auto store_value = [&](const uint32_t& token,
                                               const uint32_t& col,
                                               const float value) {
                            store_l2_scalar(
                                wg_smem_base + token * kL2SmemStrideN + col,
                                value);
                        };

                        auto store_l2_swap_chunk = [&](const uint32_t& i) {
                            const uint32_t token_0 = i * 8 + col_idx * 2;
                            const uint32_t token_1 = token_0 + 1;
                            if (token_0 < valid_m) {
                                store_value(token_0, r0_col, final_accum[i * 4 + 0]);
                                store_value(token_0, r1_col, final_accum[i * 4 + 2]);
                            }
                            if (token_1 < valid_m) {
                                store_value(token_1, r0_col, final_accum[i * 4 + 1]);
                                store_value(token_1, r1_col, final_accum[i * 4 + 3]);
                            }
                        };

                        const uint32_t num_swap_token_chunks = (valid_m + 7u) / 8u;
                        store_l2_swap_chunk(0);
                        if (valid_m > 8) {
                            #pragma unroll
                            for (uint32_t i = 1; i < kSwapABTokenChunks; ++ i) {
                                if (i < num_swap_token_chunks)
                                    store_l2_swap_chunk(i);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 8; ++ i) {
                            const uint32_t chunk_lo = 2 * i, chunk_hi = 2 * i + 1;
                            auto write_pair = [&](const uint32_t row,
                                                  const uint32_t col,
                                                  const float value0,
                                                  const float value1) {
                                const uint32_t elem_idx =
                                    epilogue_wg_idx * WG_BLOCK_M * WG_BLOCK_N +
                                    row * WG_BLOCK_N + col;
                                store_l2_pair(elem_idx, value0, value1);
                            };
                            if (valid_r0) {
                                write_pair(r_0, chunk_lo * 8 + col_idx * 2,
                                    final_accum[chunk_lo * 4 + 0],
                                    final_accum[chunk_lo * 4 + 1]);
                                write_pair(r_0, chunk_hi * 8 + col_idx * 2,
                                    final_accum[chunk_hi * 4 + 0],
                                    final_accum[chunk_hi * 4 + 1]);
                            }
                            if (valid_r1) {
                                write_pair(r_1, chunk_lo * 8 + col_idx * 2,
                                    final_accum[chunk_lo * 4 + 2],
                                    final_accum[chunk_lo * 4 + 3]);
                                write_pair(r_1, chunk_hi * 8 + col_idx * 2,
                                    final_accum[chunk_hi * 4 + 2],
                                    final_accum[chunk_hi * 4 + 3]);
                            }
                        }
                    }

                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Scatter to remote ranks via NVLink (one row per warp-pair)
                    // Each warpgroup-warp covers 8 unique rows x 2 (r_0 + r_1 doubled by warps)
                    // Lane group of 16 within a warp ->1 row.
                    const uint32_t row_in_warp_block = lane_idx / 16;  // 0 or 1
                    const uint32_t lane_in_row = lane_idx % 16;
                    const uint32_t cols_per_lane = WG_BLOCK_N / 16;
                    static_assert(WG_BLOCK_N == 64 or WG_BLOCK_N == 128 or WG_BLOCK_N == 256,
                                  "L2 scatter supports per-WG N64/N128/N256");

                    const uint32_t half_mask = 0xffffu << (row_in_warp_block * 16u);
                    const uint32_t half_base_lane = row_in_warp_block * 16u;
                    const uint32_t l2_wg_tile_idx = n_idx / WG_BLOCK_N;

                    #pragma unroll
                    for (uint32_t j = 0; j < kNumRowsPerWarp; ++ j) {
                        const uint32_t row_in_wg = (kWeaveSm90FastSwapEpi or kWeaveSm90FastSwapL2)
                            ? (j * 8u + warp_idx_in_wg * 2u + row_in_warp_block)
                            : (warp_idx_in_wg * (kNumRowsPerWarp * 2) + j * 2 + row_in_warp_block);
                        const uint32_t m_idx_in_block = row_block_offset + row_in_wg;
                        if (m_idx_in_block >= valid_m) break;

                        const auto src_metadata = *workspace.get_token_src_metadata_ptr(m_idx + m_idx_in_block);
                        const uint32_t dst_rank_idx = src_metadata.rank_idx;
                        const uint32_t dst_token_idx = src_metadata.token_idx;
                        const uint32_t raw_topk_meta = src_metadata.topk_idx;
                        const uint32_t dst_topk_idx = kWeaveSm90DedupScatReq ? (raw_topk_meta & 0xffu) : raw_topk_meta;

                        constexpr bool kSwapL2XorSwz = kSwapABActive and kWeaveSm90FastSwapEpi and not kWeaveSm90FastSwapL2;
                        const uint32_t l2_smem_col = kSwapL2XorSwz
                            ? ((lane_in_row * cols_per_lane) ^ (((row_in_wg >> 1) & 3u) << 4))
                            : (lane_in_row * cols_per_lane);
                        const uint32_t smem_elem_idx =
                            epilogue_wg_idx * WG_BLOCK_M * kL2SmemStrideN +
                            row_in_wg * kL2SmemStrideN + l2_smem_col;
                        auto smem_ptr = static_cast<uint8_t*>(smem_cd_base) + smem_elem_idx * kCombineElementBytes;
                        constexpr uint32_t kScatterBytesPerLane =
                            (WG_BLOCK_N / 16) * kCombineElementBytes;

                        if constexpr (kHbmScatQueueActive) {
                            const uint32_t dup_count_raw = (raw_topk_meta >> 16) & 0xffu;
                            const uint32_t dup_count = dup_count_raw == 0u ? 1u : dup_count_raw;
                            const uint32_t leader_topk_idx = (raw_topk_meta >> 8) & 0xffu;
                            const uint32_t slot = hbm_scatter_slot_idx(dst_rank_idx, dst_token_idx);
                            auto* const stage_ptr =
                                hbm_stage_base +
                                static_cast<uint64_t>(slot) * kHidden * sizeof(nv_bfloat16) +
                                n_idx * sizeof(nv_bfloat16) +
                                lane_in_row * kScatterBytesPerLane;

                            auto write_stage_vec = [&]() {
                                if constexpr (kScatterBytesPerLane == 32u) {
                                    reinterpret_cast<uint4*>(stage_ptr)[0] =
                                        reinterpret_cast<const uint4*>(smem_ptr)[0];
                                    reinterpret_cast<uint4*>(stage_ptr)[1] =
                                        reinterpret_cast<const uint4*>(smem_ptr)[1];
                                } else if constexpr (kScatterBytesPerLane == 16u) {
                                    *reinterpret_cast<uint4*>(stage_ptr) =
                                        *reinterpret_cast<const uint4*>(smem_ptr);
                                } else {
                                    DG_STATIC_ASSERT(kScatterBytesPerLane == 8u,
                                                     "Unexpected HBM scatter width");
                                    *reinterpret_cast<uint2*>(stage_ptr) =
                                        *reinterpret_cast<const uint2*>(smem_ptr);
                                }
                            };

                            if (dup_count == 1u) {
                                // Fast path: unique (dst_rank, dst_token) on this rank ->
                                // zero cnt_ptr atomics, zero spin-waits, single GPU release.
                                write_stage_vec();
                                asm volatile("fence.release.gpu;" ::: "memory");
                                __syncwarp(half_mask);
                                if (lane_in_row == 0u) {
                                    const uint32_t prev_done = ptx::atomic_add_acq_rel_gpu(
                                        hbm_chunks_done_base + slot, 1u);
                                    if (prev_done + 1u == kHbmScatterChunks) {
                                        hbm_chunks_done_base[slot] = 0u;
                                        hbm_enqueue_descriptor(slot, dst_rank_idx,
                                                               dst_token_idx, leader_topk_idx);
                                    }
                                }
                                __syncwarp(half_mask);
                                continue;
                            }

                            const uint32_t chunk_idx = n_idx / WG_BLOCK_N;
                            uint32_t* const cnt_ptr =
                                hbm_chunk_count_base + slot * hbm_max_chunks + chunk_idx;
                            uint32_t ticket = 0u;
                            if (lane_in_row == 0u) {
                                ticket = ptx::atomic_add(cnt_ptr, 1u) & 0xffffu;
                            }
                            ticket = __shfl_sync(half_mask, ticket, half_base_lane);

                            uint32_t is_chunk_last = 0u;
                            if (ticket == 0u) {
                                write_stage_vec();
                                asm volatile("fence.release.gpu;" ::: "memory");
                                __syncwarp(half_mask);
                                if (lane_in_row == 0u) {
                                    // Merge init-done (0x40000000) and contributor-done (0x00010000)
                                    // into ONE release atomic instead of two separate fence+atomic pairs!
                                    const uint32_t prev_fin = ptx::atomic_add_rel(cnt_ptr, 0x40010000u);
                                    is_chunk_last =
                                        ((((prev_fin >> 16) & 0xffu) + 1u) == dup_count) ? 1u : 0u;
                                }
                            } else {
                                if (lane_in_row == 0u) {
                                    while ((ptx::ld_acq(cnt_ptr) & 0x40000000u) == 0u) {
                                        __nanosleep(50);
                                    }
                                }
                                __syncwarp(half_mask);
                                auto* stage_bf162 = reinterpret_cast<__nv_bfloat162*>(stage_ptr);
                                const auto* smem_bf162 =
                                    reinterpret_cast<const __nv_bfloat162*>(smem_ptr);
                                #pragma unroll
                                for (uint32_t p = 0; p < kScatterBytesPerLane / 4u; ++p) {
                                    atomicAdd(stage_bf162 + p, smem_bf162[p]);
                                }
                                asm volatile("fence.release.gpu;" ::: "memory");
                                __syncwarp(half_mask);
                                if (lane_in_row == 0u) {
                                    const uint32_t prev_fin = ptx::atomic_add_rel(cnt_ptr, 0x00010000u);
                                    is_chunk_last =
                                        ((((prev_fin >> 16) & 0xffu) + 1u) == dup_count) ? 1u : 0u;
                                }
                            }
                            is_chunk_last = __shfl_sync(half_mask, is_chunk_last, half_base_lane);
                            if (is_chunk_last) {
                                if (lane_in_row == 0u) {
                                    // Lock-free local-dedup memory-order hardening (merged
                                    // from 7e33e16): every duplicate hit publishes its bf16x2
                                    // merge with fence.release.gpu + atom.release on cnt_ptr,
                                    // so the last contributor must ACQUIRE cnt_ptr before
                                    // releasing hbm_chunks_done.  Without this acquire the comm
                                    // warp that later drains the queue could read the staging
                                    // slot before a peer epilogue warpgroup's merge is visible.
                                    (void)ptx::ld_acq(cnt_ptr);
                                    asm volatile("fence.acq_rel.gpu;" ::: "memory");
                                    const uint32_t prev_done = ptx::atomic_add_acq_rel_gpu(
                                        hbm_chunks_done_base + slot, 1u);
                                    if (prev_done + 1u == kHbmScatterChunks) {
                                        hbm_chunks_done_base[slot] = 0u;
                                        hbm_enqueue_descriptor(slot, dst_rank_idx,
                                                               dst_token_idx, leader_topk_idx);
                                    }
                                    *cnt_ptr = 0u;
                                }
                            }
                            __syncwarp(half_mask);
                            continue;
                        }
                        if constexpr (not kScatterOwnerComm) {
                        if constexpr (kDedupScatActive) {
                            const uint32_t dup_count = (raw_topk_meta >> 16) & 0xffu;
                            const uint32_t leader_topk_idx = (raw_topk_meta >> 8) & 0xffu;
                            if (dst_rank_idx != sym_buffer.rank_idx and dup_count >= 2u) {
                                uint32_t* cnt_ptr = workspace.get_src_token_topk_idx_ptr(
                                    l2_wg_tile_idx / 6u,
                                    dst_rank_idx,
                                    (2u + (l2_wg_tile_idx % 6u)) * kNumMaxTokensPerRank + dst_token_idx);
                                uint32_t ticket = 0u;
                                if (lane_in_row == 0u) {
                                    ticket = ptx::atomic_add(cnt_ptr, 1u) & 0xffu;
                                }
                                ticket = __shfl_sync(half_mask, ticket, half_base_lane);

                                auto* stage_base = reinterpret_cast<uint8_t*>(l1_token_buffer.get_base_ptr()) +
                                    (static_cast<uint64_t>(dst_rank_idx * kNumMaxTokensPerRank + dst_token_idx) *
                                     kHidden * kCombineElementBytes) +
                                    n_idx * kCombineElementBytes + lane_in_row * kScatterBytesPerLane;

                                if (ticket == 0u) {
                                    if constexpr (kScatterBytesPerLane == 32) {
                                        reinterpret_cast<uint4*>(stage_base)[0] = reinterpret_cast<const uint4*>(smem_ptr)[0];
                                        reinterpret_cast<uint4*>(stage_base)[1] = reinterpret_cast<const uint4*>(smem_ptr)[1];
                                    } else if constexpr (kScatterBytesPerLane == 16) {
                                        *reinterpret_cast<uint4*>(stage_base) = *reinterpret_cast<const uint4*>(smem_ptr);
                                    } else {
                                        *reinterpret_cast<uint2*>(stage_base) = *reinterpret_cast<const uint2*>(smem_ptr);
                                    }
                                    __syncwarp(half_mask);
                                    if (lane_in_row == 0u) {
                                        asm volatile("fence.acq_rel.gpu;" ::: "memory");
                                        ptx::atomic_add_rel(cnt_ptr, 0x40010000u);
                                    }
                                    __syncwarp(half_mask);
                                } else {
                                    if (lane_in_row == 0u) {
                                        while ((ptx::ld_acq(cnt_ptr) & 0x40000000u) == 0u) {}
                                    }
                                    __syncwarp(half_mask);
                                    auto* stage_bf162 = reinterpret_cast<__nv_bfloat162*>(stage_base);
                                    const auto* smem_bf162 = reinterpret_cast<const __nv_bfloat162*>(smem_ptr);
                                    #pragma unroll
                                    for (uint32_t p = 0; p < kScatterBytesPerLane / 4u; ++ p) {
                                        atomicAdd(stage_bf162 + p, smem_bf162[p]);
                                    }
                                    __syncwarp(half_mask);
                                    uint32_t is_last = 0u;
                                    if (lane_in_row == 0u) {
                                        asm volatile("fence.acq_rel.gpu;" ::: "memory");
                                        const uint32_t prev_fin = ptx::atomic_add_rel(cnt_ptr, 0x00010000u);
                                        is_last = ((((prev_fin >> 16) & 0xffu) + 1u) == dup_count) ? 1u : 0u;
                                        if (is_last) {
                                            (void)ptx::ld_acq(cnt_ptr);
                                            asm volatile("fence.acq_rel.gpu;" ::: "memory");
                                        }
                                    }
                                    is_last = __shfl_sync(half_mask, is_last, half_base_lane);
                                    if (is_last) {
                                        const auto dst_token = combine_token_buffer.get_rank_buffer(leader_topk_idx)
                                                               .get_data_buffer(dst_token_idx);
                                        auto dst_ptr = math::advance_ptr<uint8_t>(
                                            dst_token.get_base_ptr(),
                                            n_idx * kCombineElementBytes + lane_in_row * kScatterBytesPerLane);
                                        auto mapped_dst_ptr = sym_buffer.map(dst_ptr, dst_rank_idx);
                                        if constexpr (kScatterBytesPerLane == 32) {
                                            const auto p0 = reinterpret_cast<const uint4*>(stage_base)[0];
                                            const auto p1 = reinterpret_cast<const uint4*>(stage_base)[1];
                                            __syncwarp(half_mask);
                                            if (lane_in_row == 0u) *cnt_ptr = 0u;
                                            reinterpret_cast<uint4*>(mapped_dst_ptr)[0] = p0;
                                            reinterpret_cast<uint4*>(mapped_dst_ptr)[1] = p1;
                                        } else if constexpr (kScatterBytesPerLane == 16) {
                                            const auto p0 = *reinterpret_cast<const uint4*>(stage_base);
                                            __syncwarp(half_mask);
                                            if (lane_in_row == 0u) *cnt_ptr = 0u;
                                            *reinterpret_cast<uint4*>(mapped_dst_ptr) = p0;
                                        } else {
                                            const auto p0 = *reinterpret_cast<const uint2*>(stage_base);
                                            __syncwarp(half_mask);
                                            if (lane_in_row == 0u) *cnt_ptr = 0u;
                                            *reinterpret_cast<uint2*>(mapped_dst_ptr) = p0;
                                        }
                                    }
                                }
                                continue;
                            }
                        }

                        const auto dst_token = combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                               .get_data_buffer(dst_token_idx);
                        auto dst_ptr = math::advance_ptr<uint8_t>(
                            dst_token.get_base_ptr(),
                            n_idx * kCombineElementBytes + lane_in_row * kScatterBytesPerLane);
                        auto mapped_dst_ptr = sym_buffer.map(dst_ptr, dst_rank_idx);

                        if constexpr (kScatterBytesPerLane == 32) {
                            const auto packed0 = *reinterpret_cast<uint4*>(smem_ptr);
                            const auto packed1 = *(reinterpret_cast<uint4*>(smem_ptr) + 1);
                            reinterpret_cast<uint4*>(mapped_dst_ptr)[0] = packed0;
                            reinterpret_cast<uint4*>(mapped_dst_ptr)[1] = packed1;
                        } else if constexpr (kScatterBytesPerLane == 16) {
                            const auto packed = *reinterpret_cast<uint4*>(smem_ptr);
                            *reinterpret_cast<uint4*>(mapped_dst_ptr) = packed;
                        } else if constexpr (kScatterBytesPerLane == 8) {
                            const auto packed = *reinterpret_cast<uint2*>(smem_ptr);
                            *reinterpret_cast<uint2*>(mapped_dst_ptr) = packed;
                        } else {
                            DG_STATIC_ASSERT(kScatterBytesPerLane == 4,
                                             "Unexpected L2 scatter width");
                            *reinterpret_cast<uint32_t*>(mapped_dst_ptr) =
                                *reinterpret_cast<uint32_t*>(smem_ptr);
                        }
                        } // end if constexpr (not kScatterOwnerComm)
                    }

                    if constexpr (kWeaveSm90FastSwapL2 and not kWeaveSm90InterleaveActive) {
                        ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                    } else if constexpr (not kWeaveSm90InterleaveActive) {
                        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                    }
                }
                } // end if (row_block_offset < valid_m) on L2
}
