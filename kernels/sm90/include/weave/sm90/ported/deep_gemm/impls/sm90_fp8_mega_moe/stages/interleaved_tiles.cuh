#pragma once

// SM90 MegaMoE semantic stage: barrier-free L1/L2 interleave tile dispatch descriptors.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_func, typename T_fused_tid, typename T_kL1BlockKs, typename T_kL1BlockNs, typename T_role_id, typename T_sm_idx, typename T_smem_expert_cache>
__device__ __forceinline__ void weave_sm90_dispatch_interleaved_l1(
    const uint32_t& tile_id, T_func& func, T_fused_tid& fused_tid, T_kL1BlockKs& kL1BlockKs, T_kL1BlockNs& kL1BlockNs, T_role_id& role_id, T_sm_idx& sm_idx, T_smem_expert_cache& smem_expert_cache) {
    constexpr uint32_t L1_SHAPE_N = kIntermediateHidden * 2;
    constexpr uint32_t L2_SHAPE_N = kHidden;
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
            uint32_t lo = 0u, hi = kNumExpertsPerRank;
            while (hi - lo > 1u) {
                const uint32_t mid = (lo + hi) >> 1;
                if (smem_expert_cache->l1_tile_prefix[mid] <= tile_id) lo = mid;
                else hi = mid;
            }
            const uint32_t local_tile = tile_id - smem_expert_cache->l1_tile_prefix[lo];
            const uint32_t local_expert_idx = smem_expert_cache->exec_expert[lo];
            const uint32_t num_m_blocks = smem_expert_cache->m_blocks[local_expert_idx];
            const uint32_t recv_tokens = smem_expert_cache->recv_tokens[local_expert_idx];
            const uint32_t pool_block_offset = smem_expert_cache->pool_block_offset[local_expert_idx];
            uint32_t m_block_idx, n_block_idx;
            if constexpr (kWeaveSm90Mcast == 2u) {
                const uint32_t pair_m = num_m_blocks & ~1u;
                const uint32_t pair_tiles = pair_m * kL1BlockNs;
                if (local_tile < pair_tiles) {
                    constexpr uint32_t kRawGm = kWeaveSm90L1GroupM > 1u ? kWeaveSm90L1GroupM : 2u;
                    constexpr uint32_t kEvenGm = (kRawGm >= 2u) ? (kRawGm & ~1u) : 2u;
                    const uint32_t tiles_per_group = kEvenGm * kL1BlockNs;
                    const uint32_t group_id = local_tile / tiles_per_group;
                    const uint32_t in_group = local_tile - group_id * tiles_per_group;
                    const uint32_t group_base_m = group_id * kEvenGm;
                    const uint32_t rem_m = pair_m - group_base_m;
                    const uint32_t eff_gm = rem_m < kEvenGm ? rem_m : kEvenGm;
                    n_block_idx = in_group / eff_gm;
                    m_block_idx = group_base_m + (in_group - n_block_idx * eff_gm);
                } else {
                    m_block_idx = pair_m;
                    n_block_idx = local_tile - pair_tiles;
                }
            } else if constexpr (kWeaveSm90SwizzleTiles and (kWeaveSm90L1GroupM > 1u)) {
                constexpr uint32_t kL1GroupM = kWeaveSm90L1GroupM > 1u ? kWeaveSm90L1GroupM : 4u;
                constexpr uint32_t kL1TilesPerGroup = kL1GroupM * kL1BlockNs;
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
            } else if constexpr (MegaMoEPhase::l1_nmajor_schedule) {
                n_block_idx = local_tile / num_m_blocks;
                m_block_idx = local_tile - n_block_idx * num_m_blocks;
            } else {
                m_block_idx = local_tile / kL1BlockNs;
                n_block_idx = local_tile - m_block_idx * kL1BlockNs;
            }
            const uint32_t ebm = kWeaveSm90AdaptBm ? smem_expert_cache->expert_bm[local_expert_idx] : BLOCK_M;
            const uint32_t m_start = m_block_idx * ebm;
            const uint32_t valid_m = (kTailFuseMax > 0u and m_block_idx + 1u == num_m_blocks)
                ? (m_start < recv_tokens ? (recv_tokens - m_start) : 0u)
                : (m_start < recv_tokens ? cute::min(recv_tokens - m_start, ebm) : 0u);
            SM90_MOE_PROF_INTERLEAVE_TILE_BEGIN(MegaMoEPhase, sm_idx, role_id, fused_tid, true);
            func(true, local_expert_idx, kL1BlockKs, m_block_idx, n_block_idx,
                 pool_block_offset + m_block_idx, valid_m);
            SM90_MOE_PROF_INTERLEAVE_TILE_END(MegaMoEPhase, sm_idx, role_id, fused_tid, true);
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_func, typename T_fused_tid, typename T_kL2BlockKs, typename T_kL2BlockNs, typename T_role_id, typename T_sm_idx, typename T_smem_expert_cache>
__device__ __forceinline__ void weave_sm90_dispatch_interleaved_l2_direct_tile(
    const uint32_t& l2_tile_id, T_func& func, T_fused_tid& fused_tid, T_kL2BlockKs& kL2BlockKs, T_kL2BlockNs& kL2BlockNs, T_role_id& role_id, T_sm_idx& sm_idx, T_smem_expert_cache& smem_expert_cache) {
    constexpr uint32_t L1_SHAPE_N = kIntermediateHidden * 2;
    constexpr uint32_t L2_SHAPE_N = kHidden;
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
#if defined(SM90_MOE_L2_GROUP_M)
    constexpr uint32_t kWeaveSm90L2GroupM = static_cast<uint32_t>(SM90_MOE_L2_GROUP_M);
#else
    constexpr uint32_t kWeaveSm90L2GroupM = kWeaveSm90SwizzleTiles ? kWeaveSm90GroupMDefault : 0u;
#endif
            uint32_t lo = 0u, hi = kNumExpertsPerRank;
            while (hi - lo > 1u) {
                const uint32_t mid = (lo + hi) >> 1;
                if (smem_expert_cache->l2_tile_prefix[mid] <= l2_tile_id) lo = mid;
                else hi = mid;
            }
            const uint32_t local_tile = l2_tile_id - smem_expert_cache->l2_tile_prefix[lo];
            const uint32_t local_expert_idx = smem_expert_cache->exec_expert[lo];
            const uint32_t num_m_blocks = smem_expert_cache->m_blocks[local_expert_idx];
            const uint32_t recv_tokens = smem_expert_cache->recv_tokens[local_expert_idx];
            const uint32_t pool_block_offset = smem_expert_cache->pool_block_offset[local_expert_idx];
            uint32_t m_block_idx, n_block_idx;
            if constexpr (kWeaveSm90Mcast == 2u) {
                const uint32_t pair_m = num_m_blocks & ~1u;
                const uint32_t pair_tiles = pair_m * kL2BlockNs;
                if (local_tile < pair_tiles) {
                    constexpr uint32_t kRawGm = kWeaveSm90L2GroupM > 1u ? kWeaveSm90L2GroupM : 2u;
                    constexpr uint32_t kEvenGm = (kRawGm >= 2u) ? (kRawGm & ~1u) : 2u;
                    const uint32_t tiles_per_group = kEvenGm * kL2BlockNs;
                    const uint32_t group_id = local_tile / tiles_per_group;
                    const uint32_t in_group = local_tile - group_id * tiles_per_group;
                    const uint32_t group_base_m = group_id * kEvenGm;
                    const uint32_t rem_m = pair_m - group_base_m;
                    const uint32_t eff_gm = rem_m < kEvenGm ? rem_m : kEvenGm;
                    n_block_idx = in_group / eff_gm;
                    m_block_idx = group_base_m + (in_group - n_block_idx * eff_gm);
                } else {
                    m_block_idx = pair_m;
                    n_block_idx = local_tile - pair_tiles;
                }
            } else if constexpr (kWeaveSm90SwizzleTiles and (kWeaveSm90L2GroupM > 1u)) {
                constexpr uint32_t kL2GroupM = kWeaveSm90L2GroupM > 1u ? kWeaveSm90L2GroupM : 4u;
                constexpr uint32_t kL2TilesPerGroup = kL2GroupM * kL2BlockNs;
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
            } else if constexpr (MegaMoEPhase::l2_nmajor_schedule) {
                n_block_idx = local_tile / num_m_blocks;
                m_block_idx = local_tile - n_block_idx * num_m_blocks;
            } else {
                m_block_idx = local_tile / kL2BlockNs;
                n_block_idx = local_tile - m_block_idx * kL2BlockNs;
            }
            const uint32_t ebm = kWeaveSm90AdaptBm ? smem_expert_cache->expert_bm[local_expert_idx] : BLOCK_M;
            const uint32_t m_start = m_block_idx * ebm;
            const uint32_t valid_m = (kTailFuseMax > 0u and m_block_idx + 1u == num_m_blocks)
                ? (m_start < recv_tokens ? (recv_tokens - m_start) : 0u)
                : (m_start < recv_tokens ? cute::min(recv_tokens - m_start, ebm) : 0u);
            SM90_MOE_PROF_INTERLEAVE_TILE_BEGIN(MegaMoEPhase, sm_idx, role_id, fused_tid, false);
            func(false, local_expert_idx, kL2BlockKs, m_block_idx, n_block_idx,
                 pool_block_offset + m_block_idx, valid_m);
            SM90_MOE_PROF_INTERLEAVE_TILE_END(MegaMoEPhase, sm_idx, role_id, fused_tid, false);
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_func, typename T_fused_tid, typename T_kL2BlockKs, typename T_kL2BlockNs, typename T_role_id, typename T_sm_idx, typename T_smem_expert_cache>
__device__ __forceinline__ void weave_sm90_dispatch_interleaved_l2(
    const uint32_t& l2_seq_tile, const uint32_t& packed_desc, T_func& func, T_fused_tid& fused_tid, T_kL2BlockKs& kL2BlockKs, T_kL2BlockNs& kL2BlockNs, T_role_id& role_id, T_sm_idx& sm_idx, T_smem_expert_cache& smem_expert_cache) {
    constexpr uint32_t L1_SHAPE_N = kIntermediateHidden * 2;
    constexpr uint32_t L2_SHAPE_N = kHidden;
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4;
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
#if defined(SM90_MOE_L2_GROUP_M)
    constexpr uint32_t kWeaveSm90L2GroupM = static_cast<uint32_t>(SM90_MOE_L2_GROUP_M);
#else
    constexpr uint32_t kWeaveSm90L2GroupM = kWeaveSm90SwizzleTiles ? kWeaveSm90GroupMDefault : 0u;
#endif
            const uint32_t local_expert_idx = (packed_desc >> 20) - 1u;
            const uint32_t ord_idx = packed_desc & 0xfffffu;
            const uint32_t in_mb_n = l2_seq_tile % kL2BlockNs;
            const uint32_t num_m_blocks = smem_expert_cache->m_blocks[local_expert_idx];
            const uint32_t recv_tokens = smem_expert_cache->recv_tokens[local_expert_idx];
            const uint32_t pool_block_offset = smem_expert_cache->pool_block_offset[local_expert_idx];
            uint32_t m_block_idx = ord_idx;
            uint32_t n_block_idx = in_mb_n;
            if constexpr (kWeaveSm90InterleaveMode != 3) {
                const uint32_t local_tile = ord_idx * kL2BlockNs + in_mb_n;
                if constexpr (kWeaveSm90SwizzleTiles and (kWeaveSm90L2GroupM > 1u)) {
                    constexpr uint32_t kL2GroupM = kWeaveSm90L2GroupM > 1u ? kWeaveSm90L2GroupM : 4u;
                    constexpr uint32_t kL2TilesPerGroup = kL2GroupM * kL2BlockNs;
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
                } else if constexpr (MegaMoEPhase::l2_nmajor_schedule) {
                    n_block_idx = local_tile / num_m_blocks;
                    m_block_idx = local_tile - n_block_idx * num_m_blocks;
                }
            }
            const uint32_t ebm = kWeaveSm90AdaptBm ? smem_expert_cache->expert_bm[local_expert_idx] : BLOCK_M;
            const uint32_t m_start = m_block_idx * ebm;
            const uint32_t valid_m = (kTailFuseMax > 0u and m_block_idx + 1u == num_m_blocks)
                ? (m_start < recv_tokens ? (recv_tokens - m_start) : 0u)
                : (m_start < recv_tokens ? cute::min(recv_tokens - m_start, ebm) : 0u);
            SM90_MOE_PROF_INTERLEAVE_TILE_BEGIN(MegaMoEPhase, sm_idx, role_id, fused_tid, false);
            func(false, local_expert_idx, kL2BlockKs, m_block_idx, n_block_idx,
                 pool_block_offset + m_block_idx, valid_m);
            SM90_MOE_PROF_INTERLEAVE_TILE_END(MegaMoEPhase, sm_idx, role_id, fused_tid, false);
}

