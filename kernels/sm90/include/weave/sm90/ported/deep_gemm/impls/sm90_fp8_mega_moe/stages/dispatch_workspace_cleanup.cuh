#pragma once

// SM90 MegaMoE semantic stage: post-dispatch workspace cleanup.
// Resets the per-expert pool counts, the barrier-free L1/L2 interleave ready
// words, the local-expert task counters and the dedup staging buffer once every
// dispatch warp has finished Notify + Pull, so the next launch starts from a
// clean ring.  Moved verbatim out of SM90MegaMoECoreRunner::run; the compile
// time knobs it reads arrive as non-type template parameters so the emitted
// SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS,
          bool kWeaveSm90DedupDisp, bool kWeaveSm90DynSched, bool kWeaveSm90FastClean,
          bool kWeaveSm90InterleaveActive, int kWeaveSm90InterleaveMode,
          bool kWeaveSm90UseExpertCache, uint32_t kNumExpertWaves, uint32_t kTailFuseMax,
          uint32_t L1_OUT_BLOCK_N, bool kWeaveSm90KbDepInterleave,
          uint32_t kNumDispatchWarps, uint32_t kNumExpertsPerRank,
          uint32_t kDispatchBarrierIdx,
          typename ToL1Fn, typename WorkspaceT, typename SchedulerT, typename ExpertCacheT>
__device__ __forceinline__ void
weave_sm90_cleanup_workspace(const WorkspaceT& workspace, SchedulerT& scheduler,
                             ExpertCacheT* smem_expert_cache,
                             uint32_t* interleave_wave_cursor_base,
                             uint32_t* interleave_l1_done_base,
                             uint32_t* interleave_ready_mb_queue,
                             ToL1Fn&& to_l1_count_units,
                             int* cumulative_local_expert_recv_stats,
                             const uint32_t sm_idx, const uint32_t thread_idx,
                             const uint32_t warp_idx, const uint32_t lane_idx) {
        DG_STATIC_ASSERT(kNumSMs > 1, "Invalid SM count");
        if constexpr (kWeaveSm90DedupDisp) {
            constexpr uint32_t kDedupWords = kNumRanks * kNumMaxTokensPerRank;
            auto* dedup_base = workspace.get_l1_empty_count_ptr(0);
            auto* dedup_vec = reinterpret_cast<uint4*>(dedup_base);
            const uint32_t gtid = sm_idx * kNumDispatchThreads + thread_idx;
            const uint32_t gstride = kNumSMs * kNumDispatchThreads;
            for (uint32_t q = gtid; q < kDedupWords / 4u; q += gstride) {
                uint4 cur;
                asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(cur.x), "=r"(cur.y), "=r"(cur.z), "=r"(cur.w)
                             : "l"(dedup_vec + q));
                if ((cur.x | cur.y | cur.z | cur.w) != 0u) {
                    dedup_vec[q] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if constexpr ((kDedupWords % 4u) != 0u) {
                for (uint32_t idx = (kDedupWords & ~3u) + gtid; idx < kDedupWords; idx += gstride) {
                    uint32_t w = 0u;
                    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(w) : "l"(dedup_base + idx));
                    if (w != 0u) {
                        dedup_base[idx] = 0u;
                    }
                }
            }
        }
        if (sm_idx == 0) {
            if constexpr (kWeaveSm90DynSched) {
                if (thread_idx == 0) {
                    if constexpr (kWeaveSm90FastClean) {
                        uint32_t* l1_tc = workspace.get_l1_task_count_ptr();
                        uint32_t* l2_tc = workspace.get_l2_task_count_ptr();
                        if (*l1_tc != 0u) *l1_tc = 0u;
                        if (*l2_tc != 0u) *l2_tc = 0u;
                    } else {
                        *workspace.get_l1_task_count_ptr() = 0u;
                        *workspace.get_l2_task_count_ptr() = 0u;
                    }
                    if constexpr (kWeaveSm90InterleaveActive) {
                        *workspace.get_shared_l1_task_count_ptr() = 0u;
                        *workspace.get_shared_l2_task_count_ptr() = 0u;
                        *workspace.get_l1_tiles_done_count_ptr() = 0u;
                    }
                }
                if constexpr (kWeaveSm90InterleaveActive and kWeaveSm90InterleaveMode == 4) {
                    for (uint32_t w = thread_idx; w < kNumExpertWaves; w += kNumDispatchThreads) {
                        interleave_wave_cursor_base[w] = 0u;
                    }
                }
            }
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads)
                *workspace.get_expert_send_count_ptr(i) = 0;
        } else if constexpr (kWeaveSm90FastClean) {
            DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Not enough dispatch warps");
            for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1) {
                uint32_t num_recv_tokens = 0u;
                if constexpr (kWeaveSm90UseExpertCache) {
                    num_recv_tokens = smem_expert_cache->recv_tokens[i];
                } else {
                    num_recv_tokens = scheduler.get_num_tokens(i);
                }

                // Always clear expert_recv_count_sum_ptr(i) because upper 32 bits hold (kNumSMs * kNumRanks).
                if (warp_idx == 0 and lane_idx == 0) {
                    *workspace.get_expert_recv_count_sum_ptr(i) = 0;
                }

                // Skip pool offset reduction, stats atomic, and l1_full_count loop when expert received 0 tokens.
                if (num_recv_tokens > 0u) {
                    if constexpr (MegaMoEPhase::one_warp_cleanup) {
                        if (warp_idx == 0) {
                            uint32_t num_recv_m_blocks = 0u;
                            uint32_t cleanup_pool_block_offset = 0u;
                            if constexpr (kWeaveSm90UseExpertCache) {
                                num_recv_m_blocks = (kTailFuseMax > 0u)
                                    ? math::ceil_div(num_recv_tokens, BLOCK_M)
                                    : smem_expert_cache->m_blocks[i];
                                cleanup_pool_block_offset = smem_expert_cache->pool_block_offset[i];
                            } else {
                                num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);
                                cleanup_pool_block_offset = scheduler.get_pool_block_offset(i);
                            }
                            to_l1_count_units(cleanup_pool_block_offset, num_recv_m_blocks, num_recv_tokens);
                            if (lane_idx == 0 and cumulative_local_expert_recv_stats != nullptr) {
                                ptx::red_add(cumulative_local_expert_recv_stats + i, static_cast<int>(num_recv_tokens));
                            }
                            if constexpr (kWeaveSm90InterleaveActive and kWeaveSm90InterleaveMode >= 1 and kWeaveSm90InterleaveMode <= 4 and kWeaveSm90InterleaveMode != 3) {
                                if (lane_idx == 0) interleave_l1_done_base[i] = 0u;
                            }
                            for (uint32_t j = lane_idx; j < num_recv_m_blocks; j += 32u) {
                                *workspace.get_l1_full_count_ptr(cleanup_pool_block_offset + j) = 0;
                                if constexpr (kWeaveSm90InterleaveActive) {
                                    interleave_ready_mb_queue[cleanup_pool_block_offset + j] = 0u;
                                    if constexpr (kWeaveSm90InterleaveMode == 3 or (kWeaveSm90KbDepInterleave and (2u * L1_OUT_BLOCK_N == BLOCK_K))) {
                                        interleave_l1_done_base[cleanup_pool_block_offset + j] = 0u;
                                    }
                                }
                            }
                            __syncwarp();
                        }
                    } else {
                        uint32_t num_recv_m_blocks = 0u;
                        uint32_t cleanup_pool_block_offset = 0u;
                        if constexpr (kWeaveSm90UseExpertCache) {
                            num_recv_m_blocks = (kTailFuseMax > 0u)
                                ? math::ceil_div(num_recv_tokens, BLOCK_M)
                                : smem_expert_cache->m_blocks[i];
                            cleanup_pool_block_offset = smem_expert_cache->pool_block_offset[i];
                        } else {
                            num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);
                            cleanup_pool_block_offset = scheduler.get_pool_block_offset(i);
                        }
                        to_l1_count_units(cleanup_pool_block_offset, num_recv_m_blocks, num_recv_tokens);
                        if (warp_idx == 1) {
                            if (cute::elect_one_sync() and cumulative_local_expert_recv_stats != nullptr) {
                                ptx::red_add(cumulative_local_expert_recv_stats + i, static_cast<int>(num_recv_tokens));
                            }
                            __syncwarp();
                        }
                        if constexpr (kWeaveSm90InterleaveActive and kWeaveSm90InterleaveMode >= 1 and kWeaveSm90InterleaveMode <= 4 and kWeaveSm90InterleaveMode != 3) {
                            if (thread_idx == 0) interleave_l1_done_base[i] = 0u;
                        }
                        for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads) {
                            *workspace.get_l1_full_count_ptr(cleanup_pool_block_offset + j) = 0;
                            if constexpr (kWeaveSm90InterleaveActive) {
                                interleave_ready_mb_queue[cleanup_pool_block_offset + j] = 0u;
                                if constexpr (kWeaveSm90InterleaveMode == 3 or (kWeaveSm90KbDepInterleave and (2u * L1_OUT_BLOCK_N == BLOCK_K))) {
                                    interleave_l1_done_base[cleanup_pool_block_offset + j] = 0u;
                                }
                            }
                        }
                        __syncwarp();
                    }
                }
            }
        } else {
            for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1) {
                const auto num_recv_tokens = static_cast<uint32_t>(
                    *workspace.get_expert_recv_count_sum_ptr(i));
                uint32_t num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);
                uint32_t cleanup_pool_block_offset = scheduler.get_pool_block_offset(i);
                to_l1_count_units(cleanup_pool_block_offset, num_recv_m_blocks, num_recv_tokens);

                if constexpr (!MegaMoEPhase::one_warp_cleanup)
                    ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

                DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Not enough dispatch warps");
                if constexpr (MegaMoEPhase::one_warp_cleanup) {
                    if (warp_idx == 0) {
                        if (lane_idx == 0) {
                            *workspace.get_expert_recv_count_sum_ptr(i) = 0;
                            if (cumulative_local_expert_recv_stats != nullptr)
                                ptx::red_add(cumulative_local_expert_recv_stats + i, static_cast<int>(num_recv_tokens));
                        }
                    }
                } else {
                    if (warp_idx == 0) {
                        *workspace.get_expert_recv_count_sum_ptr(i) = 0;
                    } else if (warp_idx == 1) {
                        if (cute::elect_one_sync() and cumulative_local_expert_recv_stats != nullptr)
                            ptx::red_add(cumulative_local_expert_recv_stats + i, static_cast<int>(num_recv_tokens));
                        __syncwarp();
                    }
                }

                if constexpr (MegaMoEPhase::one_warp_cleanup) {
                    if (warp_idx == 0) {
                        if constexpr (kWeaveSm90InterleaveActive and kWeaveSm90InterleaveMode >= 1 and kWeaveSm90InterleaveMode <= 4 and kWeaveSm90InterleaveMode != 3) {
                            if (lane_idx == 0 and num_recv_tokens > 0u) interleave_l1_done_base[i] = 0u;
                        }
                        for (uint32_t j = lane_idx; j < num_recv_m_blocks; j += 32) {
                            *workspace.get_l1_full_count_ptr(cleanup_pool_block_offset + j) = 0;
                            if constexpr (kWeaveSm90InterleaveActive) {
                                interleave_ready_mb_queue[cleanup_pool_block_offset + j] = 0u;
                                if constexpr (kWeaveSm90InterleaveMode == 3 or (kWeaveSm90KbDepInterleave and (2u * L1_OUT_BLOCK_N == BLOCK_K))) {
                                    interleave_l1_done_base[cleanup_pool_block_offset + j] = 0u;
                                }
                            }
                        }
                        __syncwarp();
                    }
                } else {
                    if constexpr (kWeaveSm90InterleaveActive and kWeaveSm90InterleaveMode >= 1 and kWeaveSm90InterleaveMode <= 4 and kWeaveSm90InterleaveMode != 3) {
                        if (thread_idx == 0 and num_recv_tokens > 0u) interleave_l1_done_base[i] = 0u;
                    }
                    for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads) {
                        *workspace.get_l1_full_count_ptr(cleanup_pool_block_offset + j) = 0;
                        if constexpr (kWeaveSm90InterleaveActive) {
                            interleave_ready_mb_queue[cleanup_pool_block_offset + j] = 0u;
                            if constexpr (kWeaveSm90InterleaveMode == 3 or (kWeaveSm90KbDepInterleave and (2u * L1_OUT_BLOCK_N == BLOCK_K))) {
                                interleave_l1_done_base[cleanup_pool_block_offset + j] = 0u;
                            }
                        }
                    }
                    __syncwarp();
                }
            }
        }
}
