#pragma once

// SM90 MegaMoE semantic stage: policy-epoch entry handshake, DSMEM peer-ring publish and scheduler reload from the SMEM expert cache.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_lane_idx, typename T_weave_control, typename T_weave_epoch_base>
__device__ __forceinline__ bool weave_sm90_await_policy_epoch(
    T_lane_idx& lane_idx, T_weave_control& weave_control, T_weave_epoch_base& weave_epoch_base) {
    constexpr uint32_t kNumDispatchWarps = kNumDispatchThreads / 32;
    constexpr uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks;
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
    using DispatchSmPol = Sm90PartialSmPolicy<
        static_cast<uint32_t>(WEAVE_DISPATCH_ACTIVE_SMS), kNumSMs>;
    using CombineSyncPol = Sm90CombineSyncPolicy<
        static_cast<uint32_t>(WEAVE_COMBINE_SYNC_CHUNK),
        ScatterPol::kHbmQueueActive,
        MegaMoEPhase::is_fused>;
    constexpr bool kScatDispActive = ScatterPol::kScatDispActive;
    constexpr bool kHbmScatQueueActive = ScatterPol::kHbmQueueActive;
    constexpr bool kCombineSyncChunkActive = CombineSyncPol::kActive;
    constexpr bool kSmemStreamCombineActive =
        MegaMoEPhase::is_fused and kScatDispActive and (not kHbmScatQueueActive) and
        (not kCombineSyncChunkActive);
    constexpr uint32_t kNumReduceWarps =
        (MegaMoEPhase::is_fused and
         ((kCombineSyncChunkActive and kHbmScatQueueActive) or kSmemStreamCombineActive))
            ? static_cast<uint32_t>(WEAVE_REDUCE_WARPS) : 0u;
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
    constexpr uint32_t kHeadEPL = (kNumExpertsPerRank + 31u) / 32u;
    constexpr bool kAllWarpHead =
        MegaMoEPhase::is_fused and MegaMoEPhase::runs_linear1 and kWeaveSm90UseExpertCache and
        (kNumNonEpilogueThreads == 64u) and (kNumEpilogueThreads % 128u == 0u) and kWeaveSm90FastPull and kWeaveSm90CacheRankCounts and
        (not kWeaveSm90HeteroD8D4) and (WEAVE_SM0_STREAM_SCHED == 0) and
        (kDispatchActiveSms > 0u and kDispatchActiveSms <= kNumSMs) and
        (WEAVE_HEAD_PULL_CHUNK == 0) and (kHeadEPL <= 8u) and (kNumRanks <= 32u) and
        (kHidden % (32u * 16u) == 0u) and (kHidden / 128u) % 4u == 0u and (kHidden / 128u) / 4u <= 32u;
    constexpr bool kNeedCta0Policy =
        (not kAllWarpHead) or (kNumReduceWarps > 0u and not kSmemStreamCombineActive) or kCombineSyncChunkActive;
        if constexpr (not kNeedCta0Policy) {
            return false;
        } else {
            uint32_t ok = 0u;
            if (lane_idx == 0u) {
                ok = weave::wait_policy_epoch(weave_control, weave_epoch_base + 1u) ? 1u : 0u;
            }
            return __shfl_sync(0xffffffffu, ok, 0) != 0u;
        }
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_dyn_ready_barriers, typename T_smem_expert_cache>
__device__ __forceinline__ void weave_sm90_dsmem_publish_peer_ring(
    const uint32_t& slot, const uint32_t& peer_val, T_dyn_ready_barriers& dyn_ready_barriers, T_smem_expert_cache& smem_expert_cache) {
        const uint32_t local_smem_u32 = static_cast<uint32_t>(
            __cvta_generic_to_shared(smem_expert_cache->dyn_tile_ring + slot));
        uint32_t peer_dsmem_u32;
        asm volatile(
            "mapa.shared::cluster.u32 %0, %1, %2;\n"
            "st.shared::cluster.u32 [%0], %3;\n"
            "fence.acq_rel.cluster;\n"
            : "=r"(peer_dsmem_u32)
            : "r"(local_smem_u32), "r"(1u), "r"(peer_val)
            : "memory"
        );
        dyn_ready_barriers[slot]->arrive(1u);
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_lane_idx, typename T_scheduler, typename T_smem_expert_cache>
__device__ __forceinline__ void weave_sm90_load_scheduler_from_expert_cache(
    T_lane_idx& lane_idx, T_scheduler& scheduler, T_smem_expert_cache& smem_expert_cache) {
    constexpr uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks;
        #pragma unroll
        for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumExpertsPerRank, 32u); ++ i) {
            const uint32_t e = i * 32u + lane_idx;
            scheduler.stored_num_tokens_per_expert[i] =
                (e < kNumExpertsPerRank) ? smem_expert_cache->recv_tokens[e] : 0u;
        }
        __syncwarp();
}

