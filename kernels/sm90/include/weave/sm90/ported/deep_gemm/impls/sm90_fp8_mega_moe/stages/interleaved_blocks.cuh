#pragma once

// SM90 MegaMoE semantic stage: barrier-free L1/L2 interleave block-role driver (modes 5/6/7).
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_advance_dyn_ring, typename T_dsmem_publish_peer_ring, typename T_dyn_free_barriers, typename T_dyn_phase, typename T_dyn_ready_barriers, typename T_dyn_slot, typename T_interleave_ready_mb_queue, typename T_lane_idx, typename T_sm_idx, typename T_smem_expert_cache, typename T_workspace>
__device__ __forceinline__ void weave_sm90_run_interleaved_l1_l2_blocks(
    const int role_id, const uint32_t& fused_tid, auto&& func, T_advance_dyn_ring& advance_dyn_ring, T_dsmem_publish_peer_ring& dsmem_publish_peer_ring, T_dyn_free_barriers& dyn_free_barriers, T_dyn_phase& dyn_phase, T_dyn_ready_barriers& dyn_ready_barriers, T_dyn_slot& dyn_slot, T_interleave_ready_mb_queue& interleave_ready_mb_queue, T_lane_idx& lane_idx, T_sm_idx& sm_idx, T_smem_expert_cache& smem_expert_cache, T_workspace& workspace) {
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
#if defined(SM90_MOE_INTERLEAVE_L1_L2) && (SM90_MOE_INTERLEAVE_L1_L2 > 0)
    constexpr int kWeaveSm90InterleaveMode = SM90_MOE_INTERLEAVE_L1_L2;
#elif WEAVE_L2_KBLOCK_DEP
    // Mode 5 is the 64-bit XOR L2KBlockDependency schedule with a tight
    // 1 L2 <-> 1 L1 alternating wave order.
    constexpr int kWeaveSm90InterleaveMode = 5;
#else
    constexpr int kWeaveSm90InterleaveMode = 0;
#endif
#if defined(SM90_MOE_COMPACT_NOTIFY) && SM90_MOE_COMPACT_NOTIFY
    constexpr bool kWeaveSm90CompactNotify = true;
#else
    constexpr bool kWeaveSm90CompactNotify = false;
#endif
#if defined(SM90_MOE_HOT_COLD_L1) && (SM90_MOE_HOT_COLD_L1 > 0)
    constexpr int kWeaveSm90HotColdMode = SM90_MOE_HOT_COLD_L1;
#else
    constexpr int kWeaveSm90HotColdMode = 0;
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
    constexpr uint32_t kNumExpertWaves =
        math::constexpr_ceil_div(kNumExpertsPerRank, kNumExpertsPerWave);
        constexpr uint32_t kL1BlockKs = L1_SHAPE_K / BLOCK_K;
        constexpr uint32_t kL2BlockKs = L2_SHAPE_K / BLOCK_K;
        constexpr uint32_t kL1BlockNs = L1_SHAPE_N / BLOCK_N;
        constexpr uint32_t kL2BlockNs = L2_SHAPE_N / BLOCK_N;

        const uint32_t total_l1_tiles = smem_expert_cache->l1_tile_prefix[kNumExpertsPerRank];
        const uint32_t total_l2_tiles = smem_expert_cache->l2_tile_prefix[kNumExpertsPerRank];
        if (total_l1_tiles == 0u)
            return;

        uint32_t* const l1_cursor_ptr      = workspace.get_l1_task_count_ptr();
        uint32_t* const l2_cursor_ptr      = workspace.get_l2_task_count_ptr();
        uint32_t* const ready_l2_avail_ptr = workspace.get_shared_l2_task_count_ptr();

        auto dispatch_interleaved_l1 = [&](const uint32_t& tile_id) {
            weave_sm90_dispatch_interleaved_l1<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(func), decltype(fused_tid), decltype(kL1BlockKs), decltype(kL1BlockNs), decltype(role_id), decltype(sm_idx), decltype(smem_expert_cache)>(tile_id, func, fused_tid, kL1BlockKs, kL1BlockNs, role_id, sm_idx, smem_expert_cache);
        };

        auto dispatch_interleaved_l2_direct_tile = [&](const uint32_t& l2_tile_id) {
            weave_sm90_dispatch_interleaved_l2_direct_tile<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(func), decltype(fused_tid), decltype(kL2BlockKs), decltype(kL2BlockNs), decltype(role_id), decltype(sm_idx), decltype(smem_expert_cache)>(l2_tile_id, func, fused_tid, kL2BlockKs, kL2BlockNs, role_id, sm_idx, smem_expert_cache);
        };

        auto dispatch_interleaved_l2 = [&](const uint32_t& l2_seq_tile, const uint32_t& packed_desc) {
            weave_sm90_dispatch_interleaved_l2<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(func), decltype(fused_tid), decltype(kL2BlockKs), decltype(kL2BlockNs), decltype(role_id), decltype(sm_idx), decltype(smem_expert_cache)>(l2_seq_tile, packed_desc, func, fused_tid, kL2BlockKs, kL2BlockNs, role_id, sm_idx, smem_expert_cache);
        };

        if constexpr (kWeaveSm90InterleaveMode == 7) {
            // =========================================================================
            // Mode 7 (v11): lag-W expert task queue, zero wave boundaries.
            //   Collapsed to ONE single `func(...)` call site so NVCC always inlines
            //   Role 3 math without duplicating SASS 3x or spilling capture frames.
            // =========================================================================
            constexpr uint32_t kLag = cute::max(1u, cute::min(static_cast<uint32_t>(WEAVE_TASKQ_LAG), kNumExpertsPerRank));
            const uint32_t total_vtasks = total_l1_tiles + total_l2_tiles;
            const uint32_t head_l1 = smem_expert_cache->l1_tile_prefix[kLag];
            const uint32_t direct_l1 = cute::min(kNumSMs, head_l1);
            uint32_t tag = (sm_idx < direct_l1) ? sm_idx : 0xfffffffeu;

            while (true) {
                if (tag == 0xfffffffeu) {
                    if (total_vtasks <= direct_l1)
                        break;
                    tag = 0xffffffffu;
                    if (role_id == 1) {
                        dyn_free_barriers[dyn_slot]->wait(dyn_phase ^ 1u);
                        if (lane_idx == 0) {
                            const uint32_t vtask = direct_l1 + ptx::atomic_add(l1_cursor_ptr, 1u);
                            if (vtask < total_vtasks) {
                                if (vtask < head_l1) {
                                    tag = vtask;
                                } else {
                                    uint32_t j_lo = 0u, j_hi = kNumExpertsPerRank;
                                    while (j_hi - j_lo > 1u) {
                                        const uint32_t j_mid = (j_lo + j_hi) >> 1;
                                        const uint32_t f_mid =
                                            smem_expert_cache->l1_tile_prefix[cute::min(kNumExpertsPerRank, j_mid + kLag)] +
                                            smem_expert_cache->l2_tile_prefix[j_mid];
                                        if (f_mid <= vtask) j_lo = j_mid;
                                        else j_hi = j_mid;
                                    }
                                    const uint32_t f_j =
                                        smem_expert_cache->l1_tile_prefix[cute::min(kNumExpertsPerRank, j_lo + kLag)] +
                                        smem_expert_cache->l2_tile_prefix[j_lo];
                                    const uint32_t off = vtask - f_j;
                                    const uint32_t l2_cnt =
                                        smem_expert_cache->l2_tile_prefix[j_lo + 1u] - smem_expert_cache->l2_tile_prefix[j_lo];
                                    if (off < l2_cnt) {
                                        tag = 0x80000000u | (smem_expert_cache->l2_tile_prefix[j_lo] + off);
                                    } else {
                                        tag = smem_expert_cache->l1_tile_prefix[j_lo + kLag] + (off - l2_cnt);
                                    }
                                }
                            } else {
                                tag = 0xffffffffu;
                            }
                            ptx::st_shared(smem_expert_cache->dyn_tile_ring + dyn_slot, tag);
                            dyn_ready_barriers[dyn_slot]->arrive();
                        }
                        tag = __shfl_sync(0xffffffff, tag, 0);
                    } else {
                        dyn_ready_barriers[dyn_slot]->wait(dyn_phase);
                        tag = ptx::ld_shared(smem_expert_cache->dyn_tile_ring + dyn_slot);
                        if (lane_idx == 0)
                            dyn_free_barriers[dyn_slot]->arrive();
                    }
                    advance_dyn_ring();
                    if (tag == 0xffffffffu)
                        break;
                }

                const bool is_l1 = (tag & 0x80000000u) == 0u;
                const uint32_t tile_id = tag & 0x7fffffffu;
                const uint32_t* const tile_prefix =
                    is_l1 ? smem_expert_cache->l1_tile_prefix : smem_expert_cache->l2_tile_prefix;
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
                const uint32_t phase_block_ns = is_l1 ? kL1BlockNs : kL2BlockNs;
                const uint32_t phase_block_ks = is_l1 ? kL1BlockKs : kL2BlockKs;
                uint32_t m_block_idx, n_block_idx;
                if constexpr (kWeaveSm90Mcast == 2u) {
                    const uint32_t pair_m = num_m_blocks & ~1u;
                    const uint32_t pair_tiles = pair_m * phase_block_ns;
                    if (local_tile < pair_tiles) {
                        const uint32_t raw_gm = is_l1
                            ? (kWeaveSm90L1GroupM > 1u ? kWeaveSm90L1GroupM : 2u)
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
                } else {
                    const uint32_t grp_m = kWeaveSm90SwizzleTiles ? (is_l1 ? kWeaveSm90L1GroupM : kWeaveSm90L2GroupM) : 0u;
                    const bool phase_nmajor = is_l1 ? MegaMoEPhase::l1_nmajor_schedule : MegaMoEPhase::l2_nmajor_schedule;
                    if (grp_m > 1u) {
                        const uint32_t tiles_per_group = grp_m * phase_block_ns;
                        const uint32_t group_id = local_tile / tiles_per_group;
                        const uint32_t in_group = local_tile - group_id * tiles_per_group;
                        const uint32_t group_base_m = group_id * grp_m;
                        const uint32_t rem_m = num_m_blocks - group_base_m;
                        const uint32_t eff_gm = rem_m >= grp_m ? grp_m : rem_m;
                        n_block_idx = in_group / eff_gm;
                        m_block_idx = group_base_m + (in_group - n_block_idx * eff_gm);
                    } else if (phase_nmajor) {
                        n_block_idx = local_tile / num_m_blocks;
                        m_block_idx = local_tile - n_block_idx * num_m_blocks;
                    } else {
                        m_block_idx = local_tile / phase_block_ns;
                        n_block_idx = local_tile - m_block_idx * phase_block_ns;
                    }
                }
                const uint32_t ebm = kWeaveSm90AdaptBm ? smem_expert_cache->expert_bm[local_expert_idx] : BLOCK_M;
                const uint32_t m_start = m_block_idx * ebm;
                const uint32_t valid_m = (kTailFuseMax > 0u and m_block_idx + 1u == num_m_blocks)
                    ? (m_start < recv_tokens ? (recv_tokens - m_start) : 0u)
                    : (m_start < recv_tokens ? cute::min(recv_tokens - m_start, ebm) : 0u);
                SM90_MOE_PROF_INTERLEAVE_TILE_BEGIN(MegaMoEPhase, sm_idx, role_id, fused_tid, is_l1);
                func(is_l1, local_expert_idx, phase_block_ks, m_block_idx, n_block_idx,
                     pool_block_offset + m_block_idx, valid_m);
                SM90_MOE_PROF_INTERLEAVE_TILE_END(MegaMoEPhase, sm_idx, role_id, fused_tid, is_l1);
                tag = 0xfffffffeu;
            }
            return;
        }

        if constexpr (kWeaveSm90InterleaveMode == 6) {
            // =========================================================================
            // Mode 6: Wave-Lagged EPW Pipelining (L1(w+1) before L2(w))!
            //   - W <= 1: exact Mode-5 [L1(0), L2(0)] virtual-task order.
            //   - W >= 2: 2*W sub-waves:
            //       s=0        -> L1(0)
            //       s=1        -> L1(1)
            //       even s>=2  -> L2((s-2)/2)   (except the final sub-wave)
            //       odd  s>=3  -> L1((s+1)/2)
            //       s=2W-1     -> L2(W-1)
            //     hence every L2(w) is lagged by at least one full sub-wave.
            //   - Same Mode-5 K-block bitmask release/wait and workspace cleanup.
            // =========================================================================
            const uint32_t total_vtasks = total_l1_tiles + total_l2_tiles;
            const uint32_t w0_e_hi = cute::min(kNumExpertsPerRank, kNumExpertsPerWave);
            const uint32_t wave0_direct_l1 = cute::min(kNumSMs, smem_expert_cache->l1_tile_prefix[w0_e_hi]);
            if (sm_idx < wave0_direct_l1) {
                dispatch_interleaved_l1(sm_idx);
            }
            if (total_vtasks <= wave0_direct_l1)
                return;

            while (true) {
                uint32_t tag = 0xffffffffu;
                const uint32_t cta_rank = (kWeaveSm90Mcast == 2u) ? cute::block_rank_in_cluster() : 0u;
                if (role_id == 1 and (kWeaveSm90Mcast != 2u or cta_rank == 0u)) {
                    dyn_free_barriers[dyn_slot]->wait(dyn_phase ^ 1u);
                    if (lane_idx == 0) {
                        const uint32_t vtask = wave0_direct_l1 + ptx::atomic_add(l1_cursor_ptr, kWeaveSm90Mcast);
                        if (vtask < total_vtasks) {
                            if constexpr (kNumExpertWaves <= 1u) {
                                // Exact Mode-5 single-wave order: all L1(0), then all L2(0).
                                if (vtask < total_l1_tiles) {
                                    tag = vtask;
                                } else {
                                    tag = 0x80000000u | (vtask - total_l1_tiles);
                                }
                            } else {
                                uint32_t cum = 0u;
                                #pragma unroll 1
                                for (uint32_t s = 0u; s < 2u * kNumExpertWaves; ++ s) {
                                    bool is_l2 = false;
                                    uint32_t w = 0u;
                                    if (s == 0u) {
                                        is_l2 = false; w = 0u;
                                    } else if (s == 1u) {
                                        is_l2 = false; w = 1u;
                                    } else if (s == 2u * kNumExpertWaves - 1u) {
                                        is_l2 = true; w = kNumExpertWaves - 1u;
                                    } else if ((s & 1u) == 0u) {
                                        is_l2 = true; w = (s - 2u) >> 1;
                                    } else {
                                        is_l2 = false; w = (s + 1u) >> 1;
                                    }
                                    const uint32_t e_lo = w * kNumExpertsPerWave;
                                    const uint32_t e_hi = cute::min(kNumExpertsPerRank, e_lo + kNumExpertsPerWave);
                                    const uint32_t cnt_s = is_l2
                                        ? (smem_expert_cache->l2_tile_prefix[e_hi] - smem_expert_cache->l2_tile_prefix[e_lo])
                                        : (smem_expert_cache->l1_tile_prefix[e_hi] - smem_expert_cache->l1_tile_prefix[e_lo]);
                                    if (vtask < cum + cnt_s) {
                                        const uint32_t in_sub = vtask - cum;
                                        tag = is_l2
                                            ? (0x80000000u | (smem_expert_cache->l2_tile_prefix[e_lo] + in_sub))
                                            : (smem_expert_cache->l1_tile_prefix[e_lo] + in_sub);
                                        break;
                                    }
                                    cum += cnt_s;
                                }
                            }
                        } else {
                            tag = 0xffffffffu;
                        }
                        ptx::st_shared(smem_expert_cache->dyn_tile_ring + dyn_slot, tag);
                        dyn_ready_barriers[dyn_slot]->arrive();
                        if constexpr (kWeaveSm90Mcast == 2u) {
                            const uint32_t peer_tag = (tag == 0xffffffffu) ? 0xffffffffu : (tag + 1u);
                            dsmem_publish_peer_ring(dyn_slot, peer_tag);
                        }
                    }
                    tag = __shfl_sync(0xffffffff, tag, 0);
                } else {
                    dyn_ready_barriers[dyn_slot]->wait(dyn_phase);
                    tag = ptx::ld_shared(smem_expert_cache->dyn_tile_ring + dyn_slot);
                    if (lane_idx == 0) {
                        if constexpr (kWeaveSm90Mcast == 2u)
                            dyn_free_barriers[dyn_slot]->arrive(0u);
                        else
                            dyn_free_barriers[dyn_slot]->arrive();
                    }
                }
                advance_dyn_ring();
                if (tag == 0xffffffffu)
                    break;
                if ((tag & 0x80000000u) == 0u) {
                    dispatch_interleaved_l1(tag);
                } else {
                    dispatch_interleaved_l2_direct_tile(tag & 0x7fffffffu);
                }
            }
            return;
        }

        if constexpr (kWeaveSm90InterleaveMode == 5) {
            // =========================================================================
            // Mode 5: Official B300-Style `epw` Wave Alternation + `L2KBlockDependency`!
            //   - Tasks alternate per `epw` wave: [Wave w: L1(epw)] -> [Wave w: L2(epw)].
            //   - TMA Warp B claims `vtask` via `atomicAdd` with ZERO global-memory spin,
            //     immediately prefetching L2 weights from HBM while L1 tiles finish!
            //   - TMA Warp A waits ONLY on `1u << k_block_idx` in `interleave_ready_mb_queue`
            //     inside the L2 K-loop, streaming hot L2-cached activations K-block by K-block!
            // =========================================================================
            const uint32_t total_vtasks = total_l1_tiles + total_l2_tiles;
            const uint32_t w0_e_hi = cute::min(kNumExpertsPerRank, kNumExpertsPerWave);
            const uint32_t wave0_direct_l1 = cute::min(kNumSMs, smem_expert_cache->l1_tile_prefix[w0_e_hi]);
            if (sm_idx < wave0_direct_l1) {
                dispatch_interleaved_l1(sm_idx);
            }
            if (total_vtasks <= wave0_direct_l1)
                return;

            weave_sm90_interleave_mode5_loop<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(advance_dyn_ring), decltype(dispatch_interleaved_l1), decltype(dispatch_interleaved_l2_direct_tile), decltype(dyn_free_barriers), decltype(dyn_phase), decltype(dyn_ready_barriers), decltype(dyn_slot), decltype(l1_cursor_ptr), decltype(lane_idx), decltype(role_id), decltype(smem_expert_cache), decltype(total_vtasks), decltype(wave0_direct_l1)>(advance_dyn_ring, dispatch_interleaved_l1, dispatch_interleaved_l2_direct_tile, dyn_free_barriers, dyn_phase, dyn_ready_barriers, dyn_slot, l1_cursor_ptr, lane_idx, role_id, smem_expert_cache, total_vtasks, wave0_direct_l1);
            return;
        }

        if constexpr (kWeaveSm90InterleaveMode == 4 and kWeaveSm90HotColdMode == 0) {
            // =========================================================================
            // Mode 4: Expert-Per-Wave (kNumExpertsPerWave = epw) Interleaved L1/L2 atomicAdd!
            // Virtual task stream:
            //   [Wave 0: L1(epw)] -> [Wave 0: Ready-L2(epw)] ->
            //   [Wave 1: L1(epw)] -> [Wave 1: Ready-L2(epw)] -> ...
            // Single lock-free atomicAdd cursor with ZERO grid_sync hard boundaries!
            // =========================================================================
            const uint32_t total_vtasks = total_l1_tiles + total_l2_tiles;
            uint32_t first_wave_l1 = 0u;
            #pragma unroll 1
            for (uint32_t w = 0u; w < kNumExpertWaves; ++ w) {
                const uint32_t e_lo = w * kNumExpertsPerWave;
                const uint32_t e_hi = cute::min(kNumExpertsPerRank, e_lo + kNumExpertsPerWave);
                const uint32_t wl1 = smem_expert_cache->l1_tile_prefix[e_hi] - smem_expert_cache->l1_tile_prefix[e_lo];
                if (wl1 > 0u) {
                    first_wave_l1 = wl1;
                    break;
                }
            }
            const uint32_t wave0_direct_l1 = cute::min(kNumSMs, first_wave_l1);
            if (sm_idx < wave0_direct_l1) {
                dispatch_interleaved_l1(sm_idx);
            }
            if (total_vtasks <= wave0_direct_l1)
                return;

            weave_sm90_interleave_mode4_loop<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(advance_dyn_ring), decltype(dispatch_interleaved_l1), decltype(dispatch_interleaved_l2), decltype(dyn_free_barriers), decltype(dyn_phase), decltype(dyn_ready_barriers), decltype(dyn_slot), decltype(interleave_ready_mb_queue), decltype(kL2BlockNs), decltype(l1_cursor_ptr), decltype(lane_idx), decltype(role_id), decltype(smem_expert_cache), decltype(total_vtasks), decltype(wave0_direct_l1)>(advance_dyn_ring, dispatch_interleaved_l1, dispatch_interleaved_l2, dyn_free_barriers, dyn_phase, dyn_ready_barriers, dyn_slot, interleave_ready_mb_queue, kL2BlockNs, l1_cursor_ptr, lane_idx, role_id, smem_expert_cache, total_vtasks, wave0_direct_l1);
            return;
        }

        // Modes 1..3: Global Ready-L2 / Balanced / M-Block Interleaved atomicAdd
        weave_sm90_interleave_fallback_loop<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS, decltype(advance_dyn_ring), decltype(dispatch_interleaved_l1), decltype(dispatch_interleaved_l2), decltype(dyn_free_barriers), decltype(dyn_phase), decltype(dyn_ready_barriers), decltype(dyn_slot), decltype(interleave_ready_mb_queue), decltype(kL2BlockNs), decltype(l1_cursor_ptr), decltype(l2_cursor_ptr), decltype(lane_idx), decltype(ready_l2_avail_ptr), decltype(role_id), decltype(sm_idx), decltype(smem_expert_cache), decltype(total_l1_tiles), decltype(total_l2_tiles)>(advance_dyn_ring, dispatch_interleaved_l1, dispatch_interleaved_l2, dyn_free_barriers, dyn_phase, dyn_ready_barriers, dyn_slot, interleave_ready_mb_queue, kL2BlockNs, l1_cursor_ptr, l2_cursor_ptr, lane_idx, ready_l2_avail_ptr, role_id, sm_idx, smem_expert_cache, total_l1_tiles, total_l2_tiles);
}

