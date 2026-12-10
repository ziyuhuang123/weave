#pragma once

// SM90 MegaMoE semantic stage: all-warp Head Dispatch (WEAVE_V_HEAD) slot mapping and register-direct token pull.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
// Role-interleaved head slot order.  The CTA warps are [Dispatch x kHD][TMA-A,
// TMA-B][WG0 x4][WG1 x4]...; rank r enumerates them round-robin over the role
// groups (D0, TMA-A, WG0.w0, WG1.w0, WG2.w0, WG3.w0, D1, TMA-B, WG0.w1, ...), and
// L = r * kNumSMs + sm_idx.  With a quota below the slot count (auto = N/2) every
// role -- both Dispatch warps, both TMA warps and all four Math WGs -- still owns
// head tokens on every SM, instead of only the lowest-numbered CTA warps.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS>
__device__ __forceinline__ uint32_t weave_sm90_head_warp_rank(
    const uint32_t w) {
        constexpr uint32_t kHD = kNumDispatchThreads / 32u;
        constexpr uint32_t kHN = kNumNonEpilogueThreads / 32u;
        constexpr uint32_t kHG = kNumEpilogueThreads / 128u;      // Math WGs, 4 warps each
        uint32_t g, j;
        if (w < kHD) { g = 0u; j = w; }
        else if (w < kHD + kHN) { g = 1u; j = w - kHD; }
        else { g = 2u + (w - kHD - kHN) / 4u; j = (w - kHD - kHN) % 4u; }
        const auto gsize = [&](const uint32_t gg) -> uint32_t {
            return gg == 0u ? kHD : (gg == 1u ? kHN : 4u);
        };
        uint32_t r = 0u;
        #pragma unroll
        for (uint32_t gg = 0u; gg < 2u + kHG; ++ gg) {
            r += cute::min(gsize(gg), j);                  // all ranks of rounds < j
            r += (gg < g and gsize(gg) > j) ? 1u : 0u;     // earlier groups of round j
        }
        return r;
}

// Per-warp inclusive token prefix of the local experts (kHeadEPL experts per
// lane, contiguous), from the SMEM expert cache.  Returns the received total.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kHeadEPL, typename T_lane_idx, typename T_smem_expert_cache>
__device__ __forceinline__ uint32_t weave_sm90_head_token_prefix(
    uint32_t (&pfx)[kHeadEPL], T_lane_idx& lane_idx, T_smem_expert_cache& smem_expert_cache) {
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4;
    constexpr uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks;
    constexpr auto kWarpgroupLayout = layout::get_sm90_moe_warpgroup_layout(
        BLOCK_M, BLOCK_N, kNumEpilogueWarpgroups);
    constexpr bool kSplitNWarpgroups = kWarpgroupLayout.split_n;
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
#if defined(SM90_MOE_HOT_COLD_L1) && (SM90_MOE_HOT_COLD_L1 > 0)
    constexpr int kWeaveSm90HotColdMode = SM90_MOE_HOT_COLD_L1;
#else
    constexpr int kWeaveSm90HotColdMode = 0;
#endif
    constexpr uint32_t kWeaveSm90HotColdKeys =
        kNumExpertsPerRank >= 32u ? (kNumExpertsPerRank / 32u) : 1u;
    constexpr bool kWeaveSm90HotColdSortable =
        (kNumExpertsPerRank == 32u * kWeaveSm90HotColdKeys) and
        (kWeaveSm90HotColdKeys == 1u or kWeaveSm90HotColdKeys == 2u or kWeaveSm90HotColdKeys == 4u) and
        ((kNumExpertsPerRank & (kNumExpertsPerRank - 1u)) == 0u);
    constexpr bool kWeaveSm90HotColdActive = (kWeaveSm90HotColdMode > 0) and kWeaveSm90HotColdSortable;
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
    constexpr bool kPullExecOrder = kWeaveSm90HotColdActive and kWeaveSm90AdaptBm;
        uint32_t run = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < kHeadEPL; ++ j) {
            const uint32_t e = lane_idx * kHeadEPL + j;
            run += (e < kNumExpertsPerRank)
                ? smem_expert_cache->recv_tokens[kPullExecOrder ? smem_expert_cache->exec_expert[e] : e] : 0u;
            pfx[j] = run;
        }
        uint32_t incl = run;
        #pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, incl, off);
            if (lane_idx >= off) incl += n;
        }
        const uint32_t excl = incl - run;
        #pragma unroll
        for (uint32_t j = 0u; j < kHeadEPL; ++ j) pfx[j] += excl;
        return __shfl_sync(0xffffffffu, incl, 31);
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, uint32_t kHeadEPL, typename T_input_sf_buffer, typename T_input_token_buffer, typename T_l1_sf_buffer, typename T_l1_token_buffer, typename T_l1_topk_weights_buffer, typename T_lane_idx, typename T_smem_expert_cache, typename T_sym_buffer, typename T_workspace>
__device__ __forceinline__ void weave_sm90_head_pull_one(
    const uint32_t token_idx, const uint32_t (&pfx)[kHeadEPL], T_input_sf_buffer& input_sf_buffer, T_input_token_buffer& input_token_buffer, T_l1_sf_buffer& l1_sf_buffer, T_l1_token_buffer& l1_token_buffer, T_l1_topk_weights_buffer& l1_topk_weights_buffer, T_lane_idx& lane_idx, T_smem_expert_cache& smem_expert_cache, T_sym_buffer& sym_buffer, T_workspace& workspace) {
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4;
    constexpr uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks;
    constexpr auto kWarpgroupLayout = layout::get_sm90_moe_warpgroup_layout(
        BLOCK_M, BLOCK_N, kNumEpilogueWarpgroups);
    constexpr bool kSplitNWarpgroups = kWarpgroupLayout.split_n;
    constexpr uint32_t WG_BLOCK_N = kWarpgroupLayout.block_n;
    constexpr bool kSwapABActive =
        kFP8SwapAB and kSplitNWarpgroups and (BLOCK_M == 64 or BLOCK_M == 32 or BLOCK_M == 16) and
        WG_BLOCK_N == 64 and
        (kNumEpilogueWarpgroups == 2 or kNumEpilogueWarpgroups == 4);
#if defined(SM90_MOE_SCATTER_ROLE_DISP) && SM90_MOE_SCATTER_ROLE_DISP
    constexpr bool kWeaveSm90ScatterRoleDispReq = true;
#else
    constexpr bool kWeaveSm90ScatterRoleDispReq = false;
#endif
    using ScatterPol = Sm90ScatterPolicy<
        static_cast<uint32_t>(WEAVE_SCATTER_OWNER),
        static_cast<uint32_t>(WEAVE_SCATTER_STAGING),
        kWeaveSm90ScatterRoleDispReq,
        (WEAVE_HBM_SCATTER_QUEUE != 0),
        (WEAVE_LOCAL_SCATTER_DEDUP != 0),
        static_cast<uint32_t>(WEAVE_SCATTER_ACTIVE_SMS),
        MegaMoEPhase::runs_linear2,
        MegaMoEPhase::is_fused>;
    constexpr bool kHbmScatQueueReq = ScatterPol::kHbmRequested;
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
    constexpr uint32_t kWeaveSm90HotColdKeys =
        kNumExpertsPerRank >= 32u ? (kNumExpertsPerRank / 32u) : 1u;
    constexpr bool kWeaveSm90HotColdSortable =
        (kNumExpertsPerRank == 32u * kWeaveSm90HotColdKeys) and
        (kWeaveSm90HotColdKeys == 1u or kWeaveSm90HotColdKeys == 2u or kWeaveSm90HotColdKeys == 4u) and
        ((kNumExpertsPerRank & (kNumExpertsPerRank - 1u)) == 0u);
    constexpr bool kWeaveSm90HotColdActive = (kWeaveSm90HotColdMode > 0) and kWeaveSm90HotColdSortable;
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
    constexpr bool kPullExecOrder = kWeaveSm90HotColdActive and kWeaveSm90AdaptBm;
#if defined(SM90_MOE_DEDUP_DISP) && SM90_MOE_DEDUP_DISP
    constexpr bool kWeaveSm90DedupDispReq = true;
#else
    constexpr bool kWeaveSm90DedupDispReq = false;
#endif
    constexpr bool kWeaveSm90DedupDisp =
        kWeaveSm90DedupDispReq and ((3u * (kNumMaxPoolTokens / 8u)) >= kNumRanks * kNumMaxTokensPerRank);
#if defined(SM90_MOE_DEDUP_SCAT) && SM90_MOE_DEDUP_SCAT
    constexpr bool kWeaveSm90DedupScatReq = true;
#else
    constexpr bool kWeaveSm90DedupScatReq = kHbmScatQueueReq;
#endif
    constexpr uint32_t kVecs = 4u;   // uint4 loads in flight per lane per round (register-direct, 16 regs)
        uint32_t cnt_le = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < kHeadEPL; ++ j) cnt_le += (pfx[j] <= token_idx) ? 1u : 0u;
        const uint32_t e_slot = __reduce_add_sync(0xffffffffu, cnt_le);
        const uint32_t e = kPullExecOrder ? smem_expert_cache->exec_expert[e_slot] : e_slot;
        uint32_t expert_start = 0u;
        if (e_slot > 0u) {
            const uint32_t owner = (e_slot - 1u) / kHeadEPL, sel = (e_slot - 1u) % kHeadEPL;
            uint32_t mine = 0u;
            #pragma unroll
            for (uint32_t j = 0u; j < kHeadEPL; ++ j) mine = (j == sel) ? pfx[j] : mine;
            expert_start = __shfl_sync(0xffffffffu, mine, owner);
        }
        // Round-robin rank selection (identical to the dispatch warps, R <= 32).
        const uint32_t phys_r =
#if defined(SM90_MOE_DEDUP_TIER) && SM90_MOE_DEDUP_TIER
            (lane_idx < kNumRanks) ? ((sym_buffer.rank_idx + lane_idx) % kNumRanks) : lane_idx;
#else
            lane_idx;
#endif
        uint32_t remaining = lane_idx < kNumRanks
            ? static_cast<uint32_t>(smem_expert_cache->get_rank_count(e, phys_r)) : 0u;
        uint32_t offset = 0u, slot_idx = token_idx - expert_start;
        uint32_t rank_sel = 0u, token_idx_in_rank = 0u;
        while (true) {
            const uint32_t active = __ballot_sync(0xffffffffu, remaining > 0u);
            const uint32_t num_active = __popc(active);
            const uint32_t length = __reduce_min_sync(0xffffffffu, remaining > 0u ? remaining : 0xffffffffu);
            const uint32_t num_round = length * num_active;
            if (slot_idx < num_round) {
                rank_sel = __fns(active, 0, slot_idx % num_active + 1u);
                token_idx_in_rank = offset + slot_idx / num_active;
                break;
            }
            slot_idx -= num_round;
            offset += length;
            remaining -= cute::min(remaining, length);
        }
#if defined(SM90_MOE_DEDUP_TIER) && SM90_MOE_DEDUP_TIER
        rank_sel = (sym_buffer.rank_idx + rank_sel) % kNumRanks;
#endif
        const auto* slot_meta_ptr = workspace.get_src_token_topk_idx_ptr(e, rank_sel, token_idx_in_rank);
        const uint32_t raw_token_topk_idx = *slot_meta_ptr;
        const uint32_t src_token_topk_idx = kWeaveSm90DedupScatReq ? (raw_token_topk_idx & 0x1fffffu) : raw_token_topk_idx;
        const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
        const uint32_t src_topk_idx  = src_token_topk_idx % kNumTopk;
        const uint32_t packed_topk_meta = kWeaveSm90DedupScatReq
            ? (((raw_token_topk_idx >> 26) << 16) | (((raw_token_topk_idx >> 21) & 0x1fu) << 8) | src_topk_idx)
            : src_topk_idx;
        const uint32_t token_idx_in_expert = token_idx - expert_start;
        const uint32_t pool_base = smem_expert_cache->pool_block_offset[e];
        uint32_t pool_token_idx, m_block_pool_idx;
        if constexpr (kWeaveSm90AdaptBm) {
            const uint32_t cur_ebm = smem_expert_cache->expert_bm[e];
            const uint32_t mb_in_exp = token_idx_in_expert / cur_ebm;
            m_block_pool_idx = pool_base + mb_in_exp;
            pool_token_idx = m_block_pool_idx * BLOCK_M + (token_idx_in_expert - mb_in_exp * cur_ebm);
        } else {
            pool_token_idx = pool_base * BLOCK_M + token_idx_in_expert;
            m_block_pool_idx = pool_base + token_idx_in_expert / BLOCK_M;
        }
        const uint32_t pushed_weight_bits = *(slot_meta_ptr + kNumMaxTokensPerRank);
        constexpr uint32_t kNumSFFloatsH = kHidden / 128u;
        constexpr uint32_t kTokVecs = kHidden / 16u;
        auto* local_sf_ptr = l1_sf_buffer.template get_base_ptr<float>();
        auto* dst_vec = reinterpret_cast<uint4*>(l1_token_buffer.get_data_buffer(pool_token_idx).get_base_ptr());
        const auto copy_row = [&](const uint4* src_vec, const float* src_sf, const uint32_t sf_stride) {
            #pragma unroll
            for (uint32_t base_v = 0u; base_v < kTokVecs; base_v += 32u * kVecs) {
                uint4 regs[kVecs];
                #pragma unroll
                for (uint32_t r = 0u; r < kVecs; ++ r) {
                    const uint32_t v = base_v + r * 32u + lane_idx;
                    if (v < kTokVecs) regs[r] = __ldcg(src_vec + v);
                }
                #pragma unroll
                for (uint32_t r = 0u; r < kVecs; ++ r) {
                    const uint32_t v = base_v + r * 32u + lane_idx;
                    if (v < kTokVecs) dst_vec[v] = regs[r];
                }
            }
            if (sf_stride == 0u) {
                if (lane_idx < kNumSFFloatsH / 4u) {
                    const float4 sf4 = ptx::ld_global(reinterpret_cast<const float4*>(src_sf) + lane_idx);
                    const uint32_t base_s = lane_idx * 4u;
                    local_sf_ptr[(base_s + 0u) * kSFPoolStrideTokens + pool_token_idx] = sf4.x;
                    local_sf_ptr[(base_s + 1u) * kSFPoolStrideTokens + pool_token_idx] = sf4.y;
                    local_sf_ptr[(base_s + 2u) * kSFPoolStrideTokens + pool_token_idx] = sf4.z;
                    local_sf_ptr[(base_s + 3u) * kSFPoolStrideTokens + pool_token_idx] = sf4.w;
                }
            } else {
                #pragma unroll
                for (uint32_t s = lane_idx; s < kNumSFFloatsH; s += 32u)
                    local_sf_ptr[s * kSFPoolStrideTokens + pool_token_idx] = src_sf[s * sf_stride];
            }
            if (lane_idx == 0u) {
                *l1_topk_weights_buffer.get_data_buffer(pool_token_idx).template get_base_ptr<float>() =
                    __uint_as_float(pushed_weight_bits);
                *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                    {rank_sel, src_token_idx, packed_topk_meta};
            }
            __syncwarp();
        };
        uint32_t* dedup_ptr = nullptr;
        bool publish_leader = false;
        if (rank_sel == static_cast<uint32_t>(sym_buffer.rank_idx)) {
            copy_row(reinterpret_cast<const uint4*>(input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr()),
                     input_sf_buffer.get_data_buffer(src_token_idx).template get_base_ptr<float>(), 0u);
        } else {
            uint32_t dedup_prev = 0u;
            if constexpr (kWeaveSm90DedupDisp) {
                dedup_ptr = workspace.get_l1_empty_count_ptr(0) + rank_sel * kNumMaxTokensPerRank + src_token_idx;
                if (lane_idx == 0u)
                    dedup_prev = atomicCAS(dedup_ptr, 0u, 0x40000000u | pool_token_idx);
                dedup_prev = __shfl_sync(0xffffffffu, dedup_prev, 0);
            }
            if (kWeaveSm90DedupDisp and (dedup_prev & 0x80000000u) != 0u) {
                // Leader already published the row into the local pool.
                if (lane_idx == 0u) (void)ptx::ld_acq(dedup_ptr);
                __syncwarp();
                const uint32_t src_pool = dedup_prev & 0x3fffffffu;
                copy_row(reinterpret_cast<const uint4*>(l1_token_buffer.get_data_buffer(src_pool).get_base_ptr()),
                         local_sf_ptr + src_pool, kSFPoolStrideTokens);
            } else {
                // Unique pull, dedup leader, or follower of an in-flight leader.
                publish_leader = kWeaveSm90DedupDisp and dedup_prev == 0u;
                copy_row(reinterpret_cast<const uint4*>(sym_buffer.map(
                             input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), rank_sel)),
                         sym_buffer.map(input_sf_buffer.get_data_buffer(src_token_idx).template get_base_ptr<float>(), rank_sel),
                         0u);
            }
        }
        if (lane_idx == 0u) {
            if (publish_leader) {
                asm volatile("st.release.gpu.global.u32 [%0], %1;"
                             :: "l"(dedup_ptr), "r"(0x80000000u | pool_token_idx) : "memory");
            }
            ptx::red_add_rel(workspace.get_l1_full_count_ptr(m_block_pool_idx), 1u);
        }
        __syncwarp();
}

// Head loop of one NON-dispatch warp (TMA-A/B, Math+Epi).  prof_track is the
// WeaveProfiler role track this warp reports on (emitted only when prof_emit).
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_head_pull_one, typename T_head_token_prefix, typename T_head_warp_rank, typename T_sm_idx, typename T_warp_idx>
__device__ __forceinline__ void weave_sm90_run_all_warp_head(
    const uint32_t prof_track, const bool prof_emit, T_head_pull_one& head_pull_one, T_head_token_prefix& head_token_prefix, T_head_warp_rank& head_warp_rank, T_sm_idx& sm_idx, T_warp_idx& warp_idx) {
    constexpr uint32_t kNumDispatchWarps = kNumDispatchThreads / 32;
    constexpr uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks;
    using DispatchSmPol = Sm90PartialSmPolicy<
        static_cast<uint32_t>(WEAVE_DISPATCH_ACTIVE_SMS), kNumSMs>;
    constexpr uint32_t kDispatchActiveSms = DispatchSmPol::kActiveSms;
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
    constexpr bool kWeaveSm90CacheRankCounts =
        kWeaveSm90CacheRankCountsSmem and (kNumMaxTokensPerRank <= 65535u);
    constexpr bool kWeaveSm90UseExpertCache =
        kWeaveSm90CompactNotify or kWeaveSm90DynSched or kWeaveSm90CacheRankCountsSmem;
#if (defined(SM90_MOE_FAST_PULL) && SM90_MOE_FAST_PULL) || (defined(SM90_MOE_DEDUP_DISP) && SM90_MOE_DEDUP_DISP)
    constexpr bool kWeaveSm90FastPull = (kNumRanks >= 2u);
#else
    constexpr bool kWeaveSm90FastPull = false;
#endif
#if defined(SM90_MOE_D_MASK_MODE) && SM90_MOE_D_MASK_MODE
    constexpr int kWeaveSm90DMaskMode = SM90_MOE_D_MASK_MODE;
#else
    constexpr int kWeaveSm90DMaskMode = 0;
#endif
    constexpr bool kWeaveSm90HeteroD8D4 =
        (kWeaveSm90DMaskMode > 0) and
        (kNumDispatchWarps == 2u or kNumDispatchWarps == 6u or kNumDispatchWarps == 8u) and
        MegaMoEPhase::runs_linear1;
    constexpr uint32_t kNumCTAWarpsHead =
        (kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads) / 32u;
    constexpr uint32_t kHeadSlots = kDispatchActiveSms * kNumCTAWarpsHead - 1u;
    constexpr uint32_t kHeadEPL = (kNumExpertsPerRank + 31u) / 32u;
    constexpr uint32_t kVHeadKnob =
        (static_cast<uint32_t>(WEAVE_V_HEAD) == 0xffffffffu) ? 0u : static_cast<uint32_t>(WEAVE_V_HEAD);
    constexpr bool kAllWarpHead =
        MegaMoEPhase::is_fused and MegaMoEPhase::runs_linear1 and kWeaveSm90UseExpertCache and
        (kNumNonEpilogueThreads == 64u) and (kNumEpilogueThreads % 128u == 0u) and kWeaveSm90FastPull and kWeaveSm90CacheRankCounts and
        (not kWeaveSm90HeteroD8D4) and (WEAVE_SM0_STREAM_SCHED == 0) and
        (kDispatchActiveSms > 0u and kDispatchActiveSms <= kNumSMs) and
        (WEAVE_HEAD_PULL_CHUNK == 0) and (kHeadEPL <= 8u) and (kNumRanks <= 32u) and
        (kHidden % (32u * 16u) == 0u) and (kHidden / 128u) % 4u == 0u and (kHidden / 128u) / 4u <= 32u;
    constexpr uint32_t kHeadQuota = kVHeadKnob > 0u ? kVHeadKnob : (kHeadSlots + 1u) / 2u;
        if constexpr (kAllWarpHead) {
            // v13: a non-dispatch SM (WEAVE_DISPATCH_ACTIVE_SMS < kNumSMs) owns no
            // head slot; its TMA / Math+Epi warps go straight to their GEMM role.
            // No barrier sits inside this loop, so skipping it cannot hang.
            if (not DispatchSmPol::is_active(sm_idx))
                return;
            const uint32_t lin = head_warp_rank(warp_idx) * kDispatchActiveSms +
                                 DispatchSmPol::active_rank(sm_idx);
            uint32_t pfx[kHeadEPL];
            const uint32_t total = head_token_prefix(pfx);
            const uint32_t head_end = cute::min(kHeadQuota, total);
            if (lin == 0u or lin - 1u >= head_end)
                return;
            SM90_MOE_PROF_HEAD_PULL_BEGIN(MegaMoEPhase, sm_idx, prof_track, prof_emit);
            for (uint32_t t = lin - 1u; t < head_end; t += kHeadSlots)
                head_pull_one(t, pfx);
            SM90_MOE_PROF_HEAD_PULL_END(MegaMoEPhase, sm_idx, prof_track, prof_emit);
        }
}

