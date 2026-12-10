#pragma once

// SM90 MegaMoE semantic stage: single-phase / interleaved block-role iteration and L1 count-unit conversion.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_advance_dyn_ring, typename T_dsmem_publish_peer_ring, typename T_dyn_free_barriers, typename T_dyn_phase, typename T_dyn_ready_barriers, typename T_dyn_slot, typename T_lane_idx, typename T_load_scheduler_from_expert_cache, typename T_scheduler, typename T_sm_idx, typename T_smem_expert_cache, typename T_workspace>
__device__ __forceinline__ void weave_sm90_run_single_phase_blocks(
    const bool is_l1, const int role_id, auto&& func, T_advance_dyn_ring& advance_dyn_ring, T_dsmem_publish_peer_ring& dsmem_publish_peer_ring, T_dyn_free_barriers& dyn_free_barriers, T_dyn_phase& dyn_phase, T_dyn_ready_barriers& dyn_ready_barriers, T_dyn_slot& dyn_slot, T_lane_idx& lane_idx, T_load_scheduler_from_expert_cache& load_scheduler_from_expert_cache, T_scheduler& scheduler, T_sm_idx& sm_idx, T_smem_expert_cache& smem_expert_cache, T_workspace& workspace) {
    constexpr uint32_t L1_SHAPE_N = kIntermediateHidden * 2;
    constexpr uint32_t L1_SHAPE_K = kHidden;
    constexpr uint32_t L2_SHAPE_N = kHidden;
    constexpr uint32_t L2_SHAPE_K = kIntermediateHidden;
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4;
    constexpr uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks;
    constexpr auto kWarpgroupLayout = layout::get_sm90_moe_warpgroup_layout(
        BLOCK_M, BLOCK_N, kNumEpilogueWarpgroups);
    constexpr bool kSplitNWarpgroups = kWarpgroupLayout.split_n;
    constexpr uint32_t WG_BLOCK_M = kWarpgroupLayout.block_m;
    constexpr uint32_t WG_BLOCK_N = kWarpgroupLayout.block_n;
    constexpr bool kSwapABActive =
        kFP8SwapAB and kSplitNWarpgroups and (BLOCK_M == 64 or BLOCK_M == 32 or BLOCK_M == 16) and
        WG_BLOCK_N == 64 and
        (kNumEpilogueWarpgroups == 2 or kNumEpilogueWarpgroups == 4);
#if defined(SM90_MOE_COMPACT_NOTIFY) && SM90_MOE_COMPACT_NOTIFY
    constexpr bool kWeaveSm90CompactNotify = true;
#else
    constexpr bool kWeaveSm90CompactNotify = false;
#endif
#if (defined(SM90_MOE_DYN_SCHED) && SM90_MOE_DYN_SCHED) || (defined(SM90_MOE_INTERLEAVE_L1_L2) && (SM90_MOE_INTERLEAVE_L1_L2 > 0)) || (defined(SM90_MOE_HOT_COLD_L1) && (SM90_MOE_HOT_COLD_L1 > 0))
    constexpr bool kWeaveSm90DynSched = true;
#else
    constexpr bool kWeaveSm90DynSched = false;
#endif
#if defined(SM90_MOE_CACHE_RANK_COUNTS) && SM90_MOE_CACHE_RANK_COUNTS
    constexpr bool kWeaveSm90CacheRankCountsReq = true;
#else
    constexpr bool kWeaveSm90CacheRankCountsReq = false;
#endif
    constexpr bool kWeaveSm90CacheRankCountsSmem =
        kWeaveSm90CacheRankCountsReq and MegaMoEPhase::runs_linear1;
    constexpr bool kWeaveSm90UseExpertCache =
        kWeaveSm90CompactNotify or kWeaveSm90DynSched or kWeaveSm90CacheRankCountsSmem;
#if defined(SM90_MOE_ADAPT_BM) && SM90_MOE_ADAPT_BM
    constexpr bool kWeaveSm90AdaptBmReq = true;
#else
    constexpr bool kWeaveSm90AdaptBmReq = false;
#endif
    constexpr bool kWeaveSm90AdaptBm =
        kWeaveSm90AdaptBmReq and kSwapABActive and (BLOCK_M == 64u) and kSplitNWarpgroups and kWeaveSm90UseExpertCache;
#if defined(SM90_MOE_STATIC_STRIDE) && SM90_MOE_STATIC_STRIDE
    constexpr bool kWeaveSm90StaticStride = true;
#else
    constexpr bool kWeaveSm90StaticStride = false;
#endif
#if defined(SM90_MOE_MCAST) && (SM90_MOE_MCAST == 2)
    constexpr uint32_t kWeaveSm90Mcast =
        (MegaMoEPhase::is_fused and kWeaveSm90DynSched and (kNumSMs % 2u == 0u) and
         ((L1_SHAPE_N / BLOCK_N) % 2u == 0u) and ((L2_SHAPE_N / BLOCK_N) % 2u == 0u)) ? 2u : 1u;
#else
    constexpr uint32_t kWeaveSm90Mcast = 1u;
#endif
    constexpr bool kHybridTailEligible =
        (not kSwapABActive) and (BLOCK_M == 64u) and (BLOCK_K == 128u) and
        (WG_BLOCK_M == 64u) and (WG_BLOCK_N == 128u) and kSplitNWarpgroups;
#if defined(SM90_MOE_TAIL_FUSE_MAX) && (SM90_MOE_TAIL_FUSE_MAX > 0)
    constexpr uint32_t kTailFuseMax =
        (kHybridTailEligible and kWeaveSm90UseExpertCache and (kWeaveSm90Mcast == 1u))
            ? static_cast<uint32_t>(SM90_MOE_TAIL_FUSE_MAX) : 0u;
#else
    constexpr uint32_t kTailFuseMax = 0u;
#endif
#if defined(SM90_MOE_SWIZZLE_TILES) && SM90_MOE_SWIZZLE_TILES
    constexpr bool kWeaveSm90SwizzleTiles = true;
#else
    constexpr bool kWeaveSm90SwizzleTiles = false;
#endif
#if defined(SM90_MOE_GROUP_M)
    constexpr uint32_t kWeaveSm90GroupMDefault = static_cast<uint32_t>(SM90_MOE_GROUP_M);
#else
    constexpr uint32_t kWeaveSm90GroupMDefault = 4u;
#endif
#if defined(SM90_MOE_L1_GROUP_M)
    constexpr uint32_t kWeaveSm90L1GroupM = static_cast<uint32_t>(SM90_MOE_L1_GROUP_M);
#else
    constexpr uint32_t kWeaveSm90L1GroupM = kWeaveSm90SwizzleTiles ? kWeaveSm90GroupMDefault : 0u;
#endif
#if defined(SM90_MOE_L2_GROUP_M)
    constexpr uint32_t kWeaveSm90L2GroupM = static_cast<uint32_t>(SM90_MOE_L2_GROUP_M);
#else
    constexpr uint32_t kWeaveSm90L2GroupM = kWeaveSm90SwizzleTiles ? kWeaveSm90GroupMDefault : 0u;
#endif
        const uint32_t phase_block_ks = is_l1 ? (L1_SHAPE_K / BLOCK_K) : (L2_SHAPE_K / BLOCK_K);
        const uint32_t phase_block_ns = is_l1 ? (L1_SHAPE_N / BLOCK_N) : (L2_SHAPE_N / BLOCK_N);
        const bool phase_nmajor = is_l1 ? MegaMoEPhase::l1_nmajor_schedule : MegaMoEPhase::l2_nmajor_schedule;

        if constexpr (kWeaveSm90DynSched) {
            const uint32_t* tile_prefix = is_l1 ? smem_expert_cache->l1_tile_prefix
                                                : smem_expert_cache->l2_tile_prefix;
            const uint32_t total_tiles = tile_prefix[kNumExpertsPerRank];
            if (sm_idx >= total_tiles)
                return;
            uint32_t* task_ptr = is_l1 ? workspace.get_l1_task_count_ptr()
                                       : workspace.get_l2_task_count_ptr();

            auto dispatch_tile_id = [&](const uint32_t& tile_id) {
                uint32_t lo = 0u, hi = kNumExpertsPerRank;
                while (hi - lo > 1u) {
                    const uint32_t mid = (lo + hi) >> 1;
                    if (tile_prefix[mid] <= tile_id) lo = mid;
                    else hi = mid;
                }
                const uint32_t local_tile = tile_id - tile_prefix[lo];
                const uint32_t local_expert_idx = smem_expert_cache->exec_expert[lo];
                const uint32_t num_m_blocks = smem_expert_cache->m_blocks[local_expert_idx];
                const uint32_t recv_tokens = smem_expert_cache->recv_tokens[local_expert_idx];
                const uint32_t pool_block_offset = smem_expert_cache->pool_block_offset[local_expert_idx];
                uint32_t m_block_idx, n_block_idx;
                if constexpr (kWeaveSm90Mcast == 2u) {
                    const uint32_t pair_m = num_m_blocks & ~1u;
                    const uint32_t pair_tiles = pair_m * phase_block_ns;
                    if (local_tile < pair_tiles) {
                        const uint32_t raw_gm = is_l1 ? (kWeaveSm90L1GroupM > 1u ? kWeaveSm90L1GroupM : 2u)
                                                      : (kWeaveSm90L2GroupM > 1u ? kWeaveSm90L2GroupM : 2u);
                        const uint32_t even_gm = (raw_gm >= 2u) ? (raw_gm & ~1u) : 2u;
                        const uint32_t tiles_per_group = even_gm * phase_block_ns;
                        const uint32_t group_id = local_tile / tiles_per_group;
                        const uint32_t in_group = local_tile - group_id * tiles_per_group;
                        const uint32_t group_base_m = group_id * even_gm;
                        const uint32_t rem_m = pair_m - group_base_m;
                        const uint32_t eff_gm = rem_m < even_gm ? rem_m : even_gm;
                        n_block_idx = in_group / eff_gm;
                        m_block_idx = group_base_m + (in_group - n_block_idx * eff_gm);
                    } else {
                        m_block_idx = pair_m;
                        n_block_idx = local_tile - pair_tiles;
                    }
                } else if constexpr (kWeaveSm90SwizzleTiles) {
                    const uint32_t phase_group_m = is_l1 ? kWeaveSm90L1GroupM : kWeaveSm90L2GroupM;
                    if (phase_group_m > 1u) {
                        if (is_l1) {
                            constexpr uint32_t kL1GroupM = kWeaveSm90L1GroupM > 1u ? kWeaveSm90L1GroupM : 4u;
                            constexpr uint32_t kL1TilesPerGroup = kL1GroupM * (L1_SHAPE_N / BLOCK_N);
                            const uint32_t group_id = local_tile / kL1TilesPerGroup;
                            const uint32_t in_group = local_tile - group_id * kL1TilesPerGroup;
                            const uint32_t group_base_m = group_id * kL1GroupM;
                            const uint32_t rem_m = num_m_blocks - group_base_m;
                            if (rem_m >= kL1GroupM) {
                                n_block_idx = in_group / kL1GroupM;
                                m_block_idx = group_base_m + (in_group - n_block_idx * kL1GroupM);
                            } else {
                                n_block_idx = in_group / rem_m;
                                m_block_idx = group_base_m + (in_group - n_block_idx * rem_m);
                            }
                        } else {
                            constexpr uint32_t kL2GroupM = kWeaveSm90L2GroupM > 1u ? kWeaveSm90L2GroupM : 4u;
                            constexpr uint32_t kL2TilesPerGroup = kL2GroupM * (L2_SHAPE_N / BLOCK_N);
                            const uint32_t group_id = local_tile / kL2TilesPerGroup;
                            const uint32_t in_group = local_tile - group_id * kL2TilesPerGroup;
                            const uint32_t group_base_m = group_id * kL2GroupM;
                            const uint32_t rem_m = num_m_blocks - group_base_m;
                            if (rem_m >= kL2GroupM) {
                                n_block_idx = in_group / kL2GroupM;
                                m_block_idx = group_base_m + (in_group - n_block_idx * kL2GroupM);
                            } else {
                                n_block_idx = in_group / rem_m;
                                m_block_idx = group_base_m + (in_group - n_block_idx * rem_m);
                            }
                        }
                    } else if (phase_nmajor) {
                        n_block_idx = local_tile / num_m_blocks;
                        m_block_idx = local_tile - n_block_idx * num_m_blocks;
                    } else {
                        m_block_idx = local_tile / phase_block_ns;
                        n_block_idx = local_tile - m_block_idx * phase_block_ns;
                    }
                } else if (phase_nmajor) {
                    n_block_idx = local_tile / num_m_blocks;
                    m_block_idx = local_tile - n_block_idx * num_m_blocks;
                } else {
                    m_block_idx = local_tile / phase_block_ns;
                    n_block_idx = local_tile - m_block_idx * phase_block_ns;
                }
                const uint32_t ebm = kWeaveSm90AdaptBm ? smem_expert_cache->expert_bm[local_expert_idx] : BLOCK_M;
                const uint32_t m_start = m_block_idx * ebm;
                const uint32_t valid_m = (kTailFuseMax > 0u and m_block_idx + 1u == num_m_blocks)
                    ? (m_start < recv_tokens ? (recv_tokens - m_start) : 0u)
                    : (m_start < recv_tokens ? cute::min(recv_tokens - m_start, ebm) : 0u);
                func(is_l1, local_expert_idx, phase_block_ks, m_block_idx, n_block_idx,
                     pool_block_offset + m_block_idx, valid_m);
            };

            if constexpr (kWeaveSm90StaticStride) {
                for (uint32_t next_tile = sm_idx; next_tile < total_tiles; next_tile += kNumSMs) {
                    dispatch_tile_id(next_tile);
                }
            } else {
                // Wave 0 starts with deterministic sm_idx (zero atomics), then dynamic ring
                uint32_t next_tile = sm_idx;
                while (true) {
                    dispatch_tile_id(next_tile);
                    if (total_tiles <= kNumSMs)
                        break;
                    if constexpr (kWeaveSm90Mcast == 2u) {
                        const uint32_t cta_rank = cute::block_rank_in_cluster();
                        if (role_id == 1 and cta_rank == 0u) {
                            dyn_free_barriers[dyn_slot]->wait(dyn_phase ^ 1u);
                            if (lane_idx == 0) {
                                next_tile = kNumSMs + ptx::atomic_add(task_ptr, 2u);
                                ptx::st_shared(smem_expert_cache->dyn_tile_ring + dyn_slot, next_tile);
                                dyn_ready_barriers[dyn_slot]->arrive();
                                dsmem_publish_peer_ring(dyn_slot, next_tile + 1u);
                            }
                            next_tile = __shfl_sync(0xffffffff, next_tile, 0);
                        } else {
                            dyn_ready_barriers[dyn_slot]->wait(dyn_phase);
                            next_tile = ptx::ld_shared(smem_expert_cache->dyn_tile_ring + dyn_slot);
                            if (lane_idx == 0)
                                dyn_free_barriers[dyn_slot]->arrive(0u);
                        }
                    } else {
                        if (role_id == 1) {
                            // TMA B producer fetches next global tile index
                            dyn_free_barriers[dyn_slot]->wait(dyn_phase ^ 1u);
                            if (lane_idx == 0) {
                                next_tile = kNumSMs + ptx::atomic_add(task_ptr, 1u);
                                ptx::st_shared(smem_expert_cache->dyn_tile_ring + dyn_slot, next_tile);
                                dyn_ready_barriers[dyn_slot]->arrive();
                            }
                            next_tile = __shfl_sync(0xffffffff, next_tile, 0);
                        } else {
                            // TMA A (role_id == 0) and Role 3 warps (role_id == 2) consume next tile index
                            dyn_ready_barriers[dyn_slot]->wait(dyn_phase);
                            next_tile = ptx::ld_shared(smem_expert_cache->dyn_tile_ring + dyn_slot);
                            if (lane_idx == 0)
                                dyn_free_barriers[dyn_slot]->arrive();
                        }
                    }
                    advance_dyn_ring();
                    if (next_tile >= total_tiles)
                        break;
                }
            }
        } else {
            if constexpr (kWeaveSm90UseExpertCache) {
                load_scheduler_from_expert_cache();
            } else {
                scheduler.fetch_expert_recv_count();
            }
            scheduler.block_idx = sm_idx;
            scheduler.set_expert_idx(0);
            if (is_l1) {
                while (scheduler.current_local_expert_idx < kNumExpertsPerRank) {
                    if (scheduler.template fetch_next_phase_block<sched::SM90BlockPhase::Linear1>()) {
                        scheduler.block_idx += kNumSMs;
                        func(true, scheduler.current_local_expert_idx, L1_SHAPE_K / BLOCK_K,
                             scheduler.m_block_idx, scheduler.n_block_idx,
                             scheduler.get_current_pool_block_offset() + scheduler.m_block_idx,
                             scheduler.template get_valid_m<false>());
                    } else if (scheduler.current_local_expert_idx >= kNumExpertsPerRank) {
                        break;
                    }
                }
            } else {
                while (scheduler.current_local_expert_idx < kNumExpertsPerRank) {
                    if (scheduler.template fetch_next_phase_block<sched::SM90BlockPhase::Linear2>()) {
                        scheduler.block_idx += kNumSMs;
                        func(false, scheduler.current_local_expert_idx, L2_SHAPE_K / BLOCK_K,
                             scheduler.m_block_idx, scheduler.n_block_idx,
                             scheduler.get_current_pool_block_offset() + scheduler.m_block_idx,
                             scheduler.template get_valid_m<false>());
                    } else if (scheduler.current_local_expert_idx >= kNumExpertsPerRank) {
                        break;
                    }
                }
            }
        }
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_run_interleaved_l1_l2_blocks, typename T_run_single_phase_blocks, typename T_sm_idx>
__device__ __forceinline__ void weave_sm90_for_each_selected_block_role(
    const int role_id, const uint32_t& fused_tid, auto&& func, T_run_interleaved_l1_l2_blocks& run_interleaved_l1_l2_blocks, T_run_single_phase_blocks& run_single_phase_blocks, T_sm_idx& sm_idx) {
        if constexpr (MegaMoEPhase::is_fused) {
            // The ONLY fused path: barrier-free L1<->L2 interleave.  Every L2 tile
            // waits only on the K-block readiness bits of the L1 tiles it consumes
            // (red.release.gpu.or by the L1 epilogue, ld.acquire by TMA-A).
            run_interleaved_l1_l2_blocks(role_id, fused_tid, func);
        } else if constexpr (MegaMoEPhase::runs_linear1) {
            SM90_MOE_PROF_ROLE_PHASE_BEGIN(MegaMoEPhase, sm_idx, role_id, fused_tid, true);
            run_single_phase_blocks(true, role_id, func);
            SM90_MOE_PROF_ROLE_PHASE_END(MegaMoEPhase, sm_idx, role_id, fused_tid, true);
        } else {
            SM90_MOE_PROF_ROLE_PHASE_BEGIN(MegaMoEPhase, sm_idx, role_id, fused_tid, false);
            run_single_phase_blocks(false, role_id, func);
            SM90_MOE_PROF_ROLE_PHASE_END(MegaMoEPhase, sm_idx, role_id, fused_tid, false);
        }
}

// Converts a cleanup range (pool block offset in this phase's BLOCK_M units and
// #m-blocks) into l1_full_count units (WEAVE_BLOCK_M_L1) for the split L2 kernel
// of a decoupled-BLOCK_M launch.  Identity when both phases share BLOCK_M.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS>
__device__ __forceinline__ void weave_sm90_to_l1_count_units(
    uint32_t& pool_off, uint32_t& num_mb, const uint32_t num_tokens_e) {
    constexpr uint32_t kL1CountBlockM =
        (MegaMoEPhase::runs_linear1 or WEAVE_BLOCK_M_L1 == 0) ? BLOCK_M : static_cast<uint32_t>(WEAVE_BLOCK_M_L1);
        if constexpr (kL1CountBlockM != BLOCK_M) {
            pool_off = (pool_off * BLOCK_M) / kL1CountBlockM;
            num_mb = math::ceil_div(num_tokens_e, kL1CountBlockM);
        }
}

