#pragma once

// SM90 MegaMoE semantic stage: the L2 scatter hand-off loop of the fused
// dispatch warps.  Warps [0, kNumScatWarps) pull one staged L2 tile after the
// other out of the comm-owned SMEM scratch and push it NVLink-direct to the
// per-(token, top-k) combine rows, publishing the per-(token, item) arrival
// counters that the streaming Reduce consumes.  Moved verbatim out of
// SM90MegaMoECoreRunner::run; knobs become non-type template parameters.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS,
          bool kScatDispActive, bool kStreamGapReduce, bool kSmemStreamCombineActive,
          bool kWeaveSm90DedupScatReq, uint32_t kNumDispatchWarps,
          uint32_t kNumScatWarps, uint32_t kNumReduceWarps,
          uint32_t kNumDispatchRegisters, uint32_t kCombineElementBytes,
          uint32_t WG_BLOCK_M, uint32_t WG_BLOCK_N, uint32_t kWarpgroupSplitN,
          uint32_t kStreamRowBlocks, uint32_t kStreamTilesPerItem,
          typename GapStepFn, typename ScatIdxFn, typename TryWaitFn,
          typename WorkspaceT, typename CombineBufT, typename SymBufferT, typename BarrierT>
__device__ __forceinline__ void
weave_sm90_run_dispatch_l2_scatter_loop(
    GapStepFn&& gap_step, ScatIdxFn&& get_scat_l2_elem_idx, TryWaitFn&& scat_bar_try_wait,
    const WorkspaceT& workspace, const CombineBufT& combine_token_buffer,
    const SymBufferT& sym_buffer, BarrierT* scat_ready_bar, BarrierT* scat_free_bar,
    uint4* scat_meta_ptr, nv_bfloat16* smem_scat_l2, uint32_t* stream_arrival,
    const uint32_t sm_idx, const uint32_t warp_idx, const uint32_t lane_idx) {
        if constexpr (kScatDispActive) {
            constexpr uint32_t kRowBytesPerLane = (BLOCK_N * kCombineElementBytes) / 32u;
            constexpr uint32_t kRowElemsPerLane = BLOCK_N / 32u;
            DG_STATIC_ASSERT(kRowBytesPerLane == 4u or kRowBytesPerLane == 8u or
                             kRowBytesPerLane == 16u or kRowBytesPerLane == 32u,
                             "Unexpected BLOCK_N scatter width per lane");
            constexpr uint32_t kRegBatch =
                (kRowBytesPerLane == 32u) ? (kNumDispatchRegisters <= 32u ? 1u : 2u) :
                ((kRowBytesPerLane == 16u) ? (kNumDispatchRegisters <= 32u ? 2u : 4u) : 4u);
            DG_STATIC_ASSERT(kRegBatch <= 32u, "kRegBatch must fit in warp lanes");

            if (warp_idx >= kNumScatWarps)
                return;
            uint32_t disp_scat_phase = 0u;
            if (lane_idx == 0) {
                sm90_fp8_mega_moe_scat_bar_arrive(scat_free_bar);
            }
            __syncwarp();

            // 7.2a: the gap-Reduce warps poll the ready barrier without blocking
            // and spend every miss on one streaming Reduce item.
            const bool gap_reduce_warp =
                kStreamGapReduce and warp_idx >= kNumDispatchWarps - kNumReduceWarps;
            while (true) {
                if (gap_reduce_warp) {
                    // Each lane observes the phase itself (acquire on its own
                    // try_wait); the warp leaves only when all lanes have, so
                    // the full-mask collectives inside gap_step never diverge.
                    // v11: WEAVE_GAP_REDUCE_BUDGET caps the items reduced per gap
                    // (0 = unlimited).  The scatter barrier is re-polled after every
                    // item, so a pending L2 tile always preempts the Reduce; once the
                    // budget is spent the warp blocks on the barrier (no more HBM
                    // reads in this gap).  gap_step() is warp-uniform.
                    constexpr uint32_t kGapBudget = static_cast<uint32_t>(WEAVE_GAP_REDUCE_BUDGET);
                    uint32_t gap_reduced = 0u;
                    bool lane_done = false;
                    while (true) {
                        if (not lane_done)
                            lane_done = scat_bar_try_wait(scat_ready_bar, disp_scat_phase);
                        if (__all_sync(0xffffffffu, lane_done))
                            break;
                        if (kGapBudget != 0u and gap_reduced >= kGapBudget) {
                            sm90_fp8_mega_moe_scat_bar_wait(scat_ready_bar, disp_scat_phase);
                            break;
                        }
                        if (gap_step()) {
                            if (gap_reduced == 0u) {
                                SM90_MOE_PROF_DISP_COMB_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                            }
                            ++ gap_reduced;
                        }
                    }
                    if (gap_reduced != 0u) {
                        SM90_MOE_PROF_DISP_COMB_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                    }
                    disp_scat_phase ^= 1u;
                } else {
                    sm90_fp8_mega_moe_scat_bar_wait(scat_ready_bar, disp_scat_phase);
                }
                const uint4 meta = ptx::ld_shared(scat_meta_ptr);
                if (meta.w != 0u) {
                    break;
                }
                const uint32_t tile_m_idx     = meta.x;
                const uint32_t tile_n_blk_idx = meta.y;
                const uint32_t tile_valid_m   = meta.z;
                const uint32_t base_col_bytes = tile_n_blk_idx * BLOCK_N * kCombineElementBytes;
                SM90_MOE_PROF_DISP_SCAT_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps,
                                         tile_m_idx / BLOCK_M, tile_n_blk_idx);

                bool arrived_free = false;
                for (uint32_t r_base = warp_idx;
                     r_base < tile_valid_m;
                     r_base += kRegBatch * kNumScatWarps) {
                    const bool is_last_batch =
                        (r_base + kRegBatch * kNumScatWarps) >= tile_valid_m;

                    uint64_t my_row_dst_addr = 0ull;
                    if (lane_idx < kRegBatch) {
                        const uint32_t r_meta = r_base + lane_idx * kNumScatWarps;
                        if (r_meta < tile_valid_m) {
                            const auto src_meta = *workspace.get_token_src_metadata_ptr(tile_m_idx + r_meta);
                            const uint32_t dst_topk = kWeaveSm90DedupScatReq ? (src_meta.topk_idx & 0xffu) : src_meta.topk_idx;
                            const auto dst_tok_buf = combine_token_buffer.get_rank_buffer(dst_topk)
                                                                         .get_data_buffer(src_meta.token_idx);
                            auto* dst_ptr = math::advance_ptr<uint8_t>(dst_tok_buf.get_base_ptr(), base_col_bytes);
                            my_row_dst_addr = reinterpret_cast<uint64_t>(sym_buffer.map(dst_ptr, src_meta.rank_idx));
                        }
                    }

                    if constexpr (kRowBytesPerLane == 16u) {
                        uint4 reg_vec[kRegBatch];
                        const uint32_t col = lane_idx * kRowElemsPerLane;
                        const uint32_t wg_n = col / WG_BLOCK_N;
                        const uint32_t col_in_wg = col % WG_BLOCK_N;
                        #pragma unroll
                        for (uint32_t b = 0; b < kRegBatch; ++ b) {
                            const uint32_t r = r_base + b * kNumScatWarps;
                            if (r < tile_valid_m) {
                                const uint32_t wg_m = r / WG_BLOCK_M;
                                const uint32_t row_in_wg = r % WG_BLOCK_M;
                                const uint32_t wg = wg_m * kWarpgroupSplitN + wg_n;
                                const uint32_t idx = get_scat_l2_elem_idx(wg, row_in_wg, col_in_wg);
                                reg_vec[b] = ptx::ld_shared(reinterpret_cast<const uint4*>(smem_scat_l2 + idx));
                            }
                        }
                        if (is_last_batch) {
                            __syncwarp();
                            if (lane_idx == 0) {
                                sm90_fp8_mega_moe_scat_bar_arrive(scat_free_bar);
                            }
                            arrived_free = true;
                        }
                        #pragma unroll
                        for (uint32_t b = 0; b < kRegBatch; ++ b) {
                            const uint32_t r = r_base + b * kNumScatWarps;
                            if (r >= tile_valid_m) break;
                            const uint64_t row_addr = __shfl_sync(0xffffffff, my_row_dst_addr, b);
                            *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(row_addr) + lane_idx * 16u) = reg_vec[b];
                        }
                    } else if constexpr (kRowBytesPerLane == 8u) {
                        uint2 reg_vec[kRegBatch];
                        const uint32_t col = lane_idx * kRowElemsPerLane;
                        const uint32_t wg_n = col / WG_BLOCK_N;
                        const uint32_t col_in_wg = col % WG_BLOCK_N;
                        #pragma unroll
                        for (uint32_t b = 0; b < kRegBatch; ++ b) {
                            const uint32_t r = r_base + b * kNumScatWarps;
                            if (r < tile_valid_m) {
                                const uint32_t wg_m = r / WG_BLOCK_M;
                                const uint32_t row_in_wg = r % WG_BLOCK_M;
                                const uint32_t wg = wg_m * kWarpgroupSplitN + wg_n;
                                const uint32_t idx = get_scat_l2_elem_idx(wg, row_in_wg, col_in_wg);
                                uint2 v;
                                asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];"
                                             : "=r"(v.x), "=r"(v.y)
                                             : "l"(__cvta_generic_to_shared(smem_scat_l2 + idx)));
                                reg_vec[b] = v;
                            }
                        }
                        if (is_last_batch) {
                            __syncwarp();
                            if (lane_idx == 0) {
                                sm90_fp8_mega_moe_scat_bar_arrive(scat_free_bar);
                            }
                            arrived_free = true;
                        }
                        #pragma unroll
                        for (uint32_t b = 0; b < kRegBatch; ++ b) {
                            const uint32_t r = r_base + b * kNumScatWarps;
                            if (r >= tile_valid_m) break;
                            const uint64_t row_addr = __shfl_sync(0xffffffff, my_row_dst_addr, b);
                            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(row_addr) + lane_idx * 8u) = reg_vec[b];
                        }
                    } else if constexpr (kRowBytesPerLane == 32u) {
                        uint4 reg_vec0[kRegBatch];
                        uint4 reg_vec1[kRegBatch];
                        const uint32_t col0 = lane_idx * 8u;
                        const uint32_t col1 = 256u + lane_idx * 8u;
                        const uint32_t wg_n0 = col0 / WG_BLOCK_N, col_in_wg0 = col0 % WG_BLOCK_N;
                        const uint32_t wg_n1 = col1 / WG_BLOCK_N, col_in_wg1 = col1 % WG_BLOCK_N;
                        #pragma unroll
                        for (uint32_t b = 0; b < kRegBatch; ++ b) {
                            const uint32_t r = r_base + b * kNumScatWarps;
                            if (r < tile_valid_m) {
                                const uint32_t wg_m = r / WG_BLOCK_M;
                                const uint32_t row_in_wg = r % WG_BLOCK_M;
                                const uint32_t idx0 = get_scat_l2_elem_idx(wg_m * kWarpgroupSplitN + wg_n0, row_in_wg, col_in_wg0);
                                const uint32_t idx1 = get_scat_l2_elem_idx(wg_m * kWarpgroupSplitN + wg_n1, row_in_wg, col_in_wg1);
                                reg_vec0[b] = ptx::ld_shared(reinterpret_cast<const uint4*>(smem_scat_l2 + idx0));
                                reg_vec1[b] = ptx::ld_shared(reinterpret_cast<const uint4*>(smem_scat_l2 + idx1));
                            }
                        }
                        if (is_last_batch) {
                            __syncwarp();
                            if (lane_idx == 0) {
                                sm90_fp8_mega_moe_scat_bar_arrive(scat_free_bar);
                            }
                            arrived_free = true;
                        }
                        #pragma unroll
                        for (uint32_t b = 0; b < kRegBatch; ++ b) {
                            const uint32_t r = r_base + b * kNumScatWarps;
                            if (r >= tile_valid_m) break;
                            const uint64_t row_addr = __shfl_sync(0xffffffff, my_row_dst_addr, b);
                            auto* mapped = reinterpret_cast<uint8_t*>(row_addr) + lane_idx * 16u;
                            *reinterpret_cast<uint4*>(mapped) = reg_vec0[b];
                            *reinterpret_cast<uint4*>(mapped + 512u) = reg_vec1[b];
                        }
                    } else {
                        uint32_t reg_vec[kRegBatch];
                        const uint32_t col = lane_idx * 2u;
                        const uint32_t wg_n = col / WG_BLOCK_N;
                        const uint32_t col_in_wg = col % WG_BLOCK_N;
                        #pragma unroll
                        for (uint32_t b = 0; b < kRegBatch; ++ b) {
                            const uint32_t r = r_base + b * kNumScatWarps;
                            if (r < tile_valid_m) {
                                const uint32_t wg_m = r / WG_BLOCK_M;
                                const uint32_t row_in_wg = r % WG_BLOCK_M;
                                const uint32_t wg = wg_m * kWarpgroupSplitN + wg_n;
                                const uint32_t idx = get_scat_l2_elem_idx(wg, row_in_wg, col_in_wg);
                                reg_vec[b] = ptx::ld_shared(reinterpret_cast<const uint32_t*>(smem_scat_l2 + idx));
                            }
                        }
                        if (is_last_batch) {
                            __syncwarp();
                            if (lane_idx == 0) {
                                sm90_fp8_mega_moe_scat_bar_arrive(scat_free_bar);
                            }
                            arrived_free = true;
                        }
                        #pragma unroll
                        for (uint32_t b = 0; b < kRegBatch; ++ b) {
                            const uint32_t r = r_base + b * kNumScatWarps;
                            if (r >= tile_valid_m) break;
                            const uint64_t row_addr = __shfl_sync(0xffffffff, my_row_dst_addr, b);
                            *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(row_addr) + lane_idx * 4u) = reg_vec[b];
                        }
                    }
                }
                if (not arrived_free) {
                    if (lane_idx == 0) {
                        sm90_fp8_mega_moe_scat_bar_arrive(scat_free_bar);
                    }
                }
                if constexpr (kSmemStreamCombineActive) {
                    // Per-tile arrival publish.  Every row this warp scattered in
                    // this tile is r = warp_idx + k * kNumScatWarps.  One warp-wide
                    // __syncwarp + fence.acq_rel.sys orders all 32 lanes' NVLink
                    // row stores (the same ordering argument as the per-batch
                    // form: the warp sync makes every lane's stores observed by
                    // the fencing lane, the sys fence is cumulative), and the
                    // relaxed sys reds after it form the release pattern the
                    // peer's ld.acquire.sys pairs with.  Compared with the
                    // per-batch form this issues 1 MEMBAR.SYS per (warp, tile)
                    // instead of 2 per kRegBatch rows, and it runs after the
                    // scat_free_bar arrive, i.e. off the epilogue's critical path.
                    __syncwarp();
                    ptx::fence_acq_rel_sys();
                    for (uint32_t r = warp_idx + lane_idx * kNumScatWarps;
                         r < tile_valid_m; r += 32u * kNumScatWarps) {
                        const auto src_meta = *workspace.get_token_src_metadata_ptr(tile_m_idx + r);
                        auto* remote_arrival = sym_buffer.map(
                            stream_arrival + src_meta.token_idx * kStreamRowBlocks + tile_n_blk_idx / kStreamTilesPerItem,
                            src_meta.rank_idx);
                        asm volatile("red.relaxed.sys.global.add.u32 [%0], 1;"
                                     :: "l"(remote_arrival) : "memory");
                    }
                }
                SM90_MOE_PROF_DISP_SCAT_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps,
                                       tile_m_idx / BLOCK_M, tile_n_blk_idx);
            }
        }
}
