#pragma once

// SM90 MegaMoE semantic stage: comm-owned SMEM streaming engine: item claim, tail Combine, Reduce warp and HBM queue drain.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
// Middle-of-kernel step on one item: reduce it iff every valid top-k row
// has landed its column block (arrival >= popc(mask)) and this visitor has
// not reduced it yet.  Returns true iff it reduced the item.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_lane_idx, typename T_stream_arrival, typename T_stream_claim, typename T_stream_combine_mask, typename T_stream_item_coords, typename T_stream_smem_reduce_rows>
__device__ __forceinline__ bool weave_sm90_stream_smem_try_item(
    const uint32_t work_id, T_lane_idx& lane_idx, T_stream_arrival& stream_arrival, T_stream_claim& stream_claim, T_stream_combine_mask& stream_combine_mask, T_stream_item_coords& stream_item_coords, T_stream_smem_reduce_rows& stream_smem_reduce_rows) {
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
    constexpr uint32_t kStreamItemCols = BLOCK_N >= 256u ? BLOCK_N : 256u;
    constexpr uint32_t kStreamTilesPerItem = kStreamItemCols / BLOCK_N;
    constexpr uint32_t kStreamRowBlocks = kHidden / kStreamItemCols;
    constexpr uint32_t kSmemCombChunk = static_cast<uint32_t>(WEAVE_SMEM_COMB_CHUNK);
    constexpr bool kStreamMidOff = kSmemCombChunk == 0u;
        if constexpr (kSmemStreamCombineActive and not kStreamMidOff) {
            uint32_t token_idx, chunk;
            stream_item_coords(work_id, token_idx, chunk);
            const uint32_t bit = 1u << chunk;
            // Repeated middle sweeps revisit the same items; an already
            // claimed one needs neither the top-k load nor the arrival poll.
            // Lane 0 issues the claim red.or below, so lane 0 reads it back
            // (program order) and broadcasts: the skip is warp-uniform.
            uint32_t claim_word = 0u;
            if (lane_idx == 0u)
                claim_word = ptx::ld_acq(stream_claim + token_idx);
            if (__shfl_sync(0xffffffffu, claim_word, 0) & bit)
                return false;
            const uint32_t mask = stream_combine_mask(token_idx);
            const uint32_t expected = static_cast<uint32_t>(__popc(mask)) * kStreamTilesPerItem;
            auto* arrival_ptr = stream_arrival + token_idx * kStreamRowBlocks + chunk;
            uint32_t ready = 0u;
            if (lane_idx == 0u)
                ready = (ptx::ld_acq_sys(arrival_ptr) >= expected) ? 1u : 0u;
            ready = __shfl_sync(0xffffffffu, ready, 0);
            if (not ready)
                return false;
            if (lane_idx == 0u)
                atomicOr(stream_claim + token_idx, bit);   // sole visitor: no-return red.or
            stream_smem_reduce_rows(token_idx, chunk, mask);
            return true;
        }
        return false;
}

// v11 gap-Reduce form of the step above: the comm warps (W0/W1) are not tied
// to their own 2-of-20 sole-visitor share of the item space.  They walk the
// global gap partition (all kNumSMs * kNumReduceWarps gap warps, any owner's
// items) and claim with a returning atom.or, so two gap warps never reduce the
// same item.  The item's static owner (epilogue mid sweep / whole-CTA tail)
// skips it once the claim bit is visible; if the owner raced past the claim
// word before the bit landed, both visitors write bit-identical BF16 (all
// top-k rows had landed and the FP32 summation order is fixed), so a race
// only costs a redundant reduce, never a wrong value.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_lane_idx, typename T_stream_arrival, typename T_stream_claim, typename T_stream_combine_mask, typename T_stream_item_coords, typename T_stream_smem_reduce_rows>
__device__ __forceinline__ bool weave_sm90_stream_smem_try_item_any(
    const uint32_t work_id, T_lane_idx& lane_idx, T_stream_arrival& stream_arrival, T_stream_claim& stream_claim, T_stream_combine_mask& stream_combine_mask, T_stream_item_coords& stream_item_coords, T_stream_smem_reduce_rows& stream_smem_reduce_rows) {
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
    constexpr uint32_t kStreamItemCols = BLOCK_N >= 256u ? BLOCK_N : 256u;
    constexpr uint32_t kStreamTilesPerItem = kStreamItemCols / BLOCK_N;
    constexpr uint32_t kStreamRowBlocks = kHidden / kStreamItemCols;
    constexpr uint32_t kSmemCombChunk = static_cast<uint32_t>(WEAVE_SMEM_COMB_CHUNK);
    constexpr bool kStreamMidOff = kSmemCombChunk == 0u;
        if constexpr (kSmemStreamCombineActive and not kStreamMidOff) {
            uint32_t token_idx, chunk;
            stream_item_coords(work_id, token_idx, chunk);
            const uint32_t bit = 1u << chunk;
            uint32_t claim_word = 0u;
            if (lane_idx == 0u)
                claim_word = ptx::ld_acq(stream_claim + token_idx);
            if (__shfl_sync(0xffffffffu, claim_word, 0) & bit)
                return false;
            const uint32_t mask = stream_combine_mask(token_idx);
            const uint32_t expected = static_cast<uint32_t>(__popc(mask)) * kStreamTilesPerItem;
            auto* arrival_ptr = stream_arrival + token_idx * kStreamRowBlocks + chunk;
            uint32_t won = 0u;
            if (lane_idx == 0u and ptx::ld_acq_sys(arrival_ptr) >= expected)
                won = ((atomicOr(stream_claim + token_idx, bit) & bit) == 0u) ? 1u : 0u;
            if (__shfl_sync(0xffffffffu, won, 0) == 0u)
                return false;
            stream_smem_reduce_rows(token_idx, chunk, mask);
            return true;
        }
        return false;
}

// One full middle sweep over this visitor's items (epilogue warps, and the
// Reduce warps' rank-skew loop).
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_num_tokens, typename T_stream_smem_try_item>
__device__ __forceinline__ void weave_sm90_stream_smem_reduce_items(
    const uint32_t my_gid, const uint32_t stride, T_num_tokens& num_tokens, T_stream_smem_try_item& stream_smem_try_item) {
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
    constexpr uint32_t kStreamItemCols = BLOCK_N >= 256u ? BLOCK_N : 256u;
    constexpr uint32_t kStreamRowBlocks = kHidden / kStreamItemCols;
    constexpr uint32_t kStreamSubChunks = kStreamRowBlocks;
        if constexpr (kSmemStreamCombineActive) {
            const uint32_t total_items = num_tokens * kStreamSubChunks;
            for (uint32_t work_id = my_gid; work_id < total_items; work_id += stride)
                stream_smem_try_item(work_id);
        }
}

// Ready-gated whole-CTA tail Combine (zero grid_sync, zero before-combine
// NVLink barrier).  Every CTA warp (Dispatch, TMA-A/B, idle frontend, all
// Math WGs) owns the static partition work_id = gid + k * kStreamParticipants
// of the (token, item) space and reduces an item as soon as ALL of its
// top-k rows have landed: the peers' scatter warps publish, per (warp, tile),
// fence.acq_rel.sys + red.relaxed.sys.add on arrival[token, item] of the
// token's home rank, and this warp acquires it with ld.acquire.sys
// (arrival >= popc(topk mask) * kStreamTilesPerItem).  An SM that finishes
// its last GEMM2 + Scatter tile early starts reducing ready items while the
// straggler SMs / ranks are still scattering.
//   Pass 1 visits the warp's items in order without blocking and records the
//   not-yet-ready ones in a per-lane pending bitmask (item k -> lane k % 32,
//   bit k / 32; items k >= 1024 are waited for in place); later passes
//   revisit only pending items, sleeping briefly when a pass made no progress.
//   Sole consumer (WEAVE_REDUCE_WARPS == 0): this warp is the only reader of
//   arrival[item], and all `expected` red.adds of this launch have been
//   acquired when it sees arrival >= expected, so it resets the word to 0
//   right there: no end-of-kernel arrival clean (and no grid sync for it).
//   The next launch's red.adds are ordered after this store by the
//   end-of-kernel after-workspace-clean NVLink barrier (release on every rank).
//   With WEAVE_REDUCE_WARPS > 0 the mid-kernel streaming Reduce may already
//   have claimed an item (claim bit) and the end-of-kernel clean resets the
//   arrival/claim words, so the tail only skips claimed items.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_lane_idx, typename T_num_tokens, typename T_sm_idx, typename T_stream_arrival, typename T_stream_claim, typename T_stream_combine_mask, typename T_stream_item_coords, typename T_stream_smem_reduce_rows>
__device__ __forceinline__ void weave_sm90_run_stream_smem_tail_combine(
    const uint32_t warp_in_cta, T_lane_idx& lane_idx, T_num_tokens& num_tokens, T_sm_idx& sm_idx, T_stream_arrival& stream_arrival, T_stream_claim& stream_claim, T_stream_combine_mask& stream_combine_mask, T_stream_item_coords& stream_item_coords, T_stream_smem_reduce_rows& stream_smem_reduce_rows) {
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
    constexpr uint32_t kNumCTAThreads =
        kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads;
    constexpr uint32_t kAllCombWarpsPerSM = kNumCTAThreads / 32u;
    constexpr uint32_t kStreamItemCols = BLOCK_N >= 256u ? BLOCK_N : 256u;
    constexpr uint32_t kStreamTilesPerItem = kStreamItemCols / BLOCK_N;
    constexpr uint32_t kStreamRowBlocks = kHidden / kStreamItemCols;
    constexpr uint32_t kStreamSubChunks = kStreamRowBlocks;
    constexpr uint32_t kStreamParticipants = kNumSMs * kAllCombWarpsPerSM;
        if constexpr (kSmemStreamCombineActive) {
            constexpr bool kSoleConsumer = (kNumReduceWarps == 0u);
            constexpr uint32_t kMaxPendingItems = 32u * 32u;
            const uint32_t total_items = num_tokens * kStreamSubChunks;
            const uint32_t gid = sm_idx * kAllCombWarpsPerSM + warp_in_cta;
            const auto t_start = clock64();
            // Returns true (warp-uniform) iff the item is done (reduced or claimed).
            const auto ready_item = [&](const uint32_t work_id, const bool blocking) -> bool {
                uint32_t token_idx, chunk;
                stream_item_coords(work_id, token_idx, chunk);
                if constexpr (not kSoleConsumer) {
                    // Lane 0 issued this visitor's red.or claims, so its own load
                    // sees them in program order; the shfl makes the skip uniform.
                    uint32_t claim_word = 0u;
                    if (lane_idx == 0u)
                        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                                     : "=r"(claim_word) : "l"(stream_claim + token_idx) : "memory");
                    claim_word = __shfl_sync(0xffffffffu, claim_word, 0);
                    if (claim_word & (1u << chunk))
                        return true;
                }
                const uint32_t mask = stream_combine_mask(token_idx);
                const uint32_t expected = static_cast<uint32_t>(__popc(mask)) * kStreamTilesPerItem;
                auto* arrival_ptr = stream_arrival + token_idx * kStreamRowBlocks + chunk;
                uint32_t ready = 1u;
                if (lane_idx == 0u and expected > 0u) {
                    uint32_t seen = ptx::ld_acq_sys(arrival_ptr);
                    while (blocking and seen < expected) {
                        __nanosleep(40);
                        if (clock64() - t_start >= comm::kNumTimeoutCycles)
                            asm volatile("trap;");
                        seen = ptx::ld_acq_sys(arrival_ptr);
                    }
                    ready = seen >= expected ? 1u : 0u;
                    if constexpr (kSoleConsumer) {
                        if (ready)
                            *arrival_ptr = 0u;
                    }
                }
                if (__shfl_sync(0xffffffffu, ready, 0) == 0u)
                    return false;
                stream_smem_reduce_rows(token_idx, chunk, mask);
                return true;
            };
            uint32_t pending = 0u;   // per lane: bit b <-> item k = 32 * b + lane
            uint32_t k = 0u;
            for (uint32_t work_id = gid; work_id < total_items; work_id += kStreamParticipants, ++ k) {
                const bool done = ready_item(work_id, k >= kMaxPendingItems);
                if (not done and lane_idx == (k & 31u))
                    pending |= 1u << (k >> 5);
            }
            while (__any_sync(0xffffffffu, pending != 0u)) {
                bool progress = false;
                #pragma unroll 1
                for (uint32_t b = 0u; b < 32u; ++ b) {
                    uint32_t lanes = __ballot_sync(0xffffffffu, (pending >> b) & 1u);
                    while (lanes != 0u) {
                        const uint32_t l = static_cast<uint32_t>(__ffs(lanes) - 1);
                        lanes &= lanes - 1u;
                        if (ready_item(gid + (32u * b + l) * kStreamParticipants, false)) {
                            progress = true;
                            if (lane_idx == l)
                                pending &= ~(1u << b);
                        }
                    }
                }
                if (not progress) {
                    __nanosleep(64);
                    if (lane_idx == 0u and clock64() - t_start >= comm::kNumTimeoutCycles)
                        asm volatile("trap;");
                }
            }
        }
}

// WEAVE_REDUCE_WARPS: the last kNumReduceWarps dispatch warps leave Pull and
// stream-reduce ready combine chunks during Middle, cooperatively draining the
// HBM scatter queue (scatter SMs only) so no chunk can starve its senders.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_gap_reduce_gid, typename T_hbm_queue_process_entry, typename T_hbm_queue_try_claim, typename T_lane_idx, typename T_num_tokens, typename T_scat_meta_ptr, typename T_sm_idx, typename T_stream_reduce_token_range, typename T_stream_smem_try_item, typename T_stream_smem_try_item_any, typename T_workspace>
__device__ __forceinline__ void weave_sm90_run_stream_reduce_warp(
    const uint32_t disp_warp_idx, T_gap_reduce_gid& gap_reduce_gid, T_hbm_queue_process_entry& hbm_queue_process_entry, T_hbm_queue_try_claim& hbm_queue_try_claim, T_lane_idx& lane_idx, T_num_tokens& num_tokens, T_scat_meta_ptr& scat_meta_ptr, T_sm_idx& sm_idx, T_stream_reduce_token_range& stream_reduce_token_range, T_stream_smem_try_item& stream_smem_try_item, T_stream_smem_try_item_any& stream_smem_try_item_any, T_workspace& workspace) {
    constexpr uint32_t kNumDispatchWarps = kNumDispatchThreads / 32;
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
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
    using ScatterSmPol = Sm90PartialSmPolicy<
        static_cast<uint32_t>(WEAVE_SCATTER_ACTIVE_SMS), kNumSMs>;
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
    constexpr uint32_t kReqScatWarps =
        (WEAVE_SCATTER_WARPS == 0u or WEAVE_SCATTER_WARPS > kNumDispatchWarps)
            ? kNumDispatchWarps : static_cast<uint32_t>(WEAVE_SCATTER_WARPS);
    constexpr bool kStreamGapReduce =
        kSmemStreamCombineActive and (kReqScatWarps == kNumDispatchWarps) and (kNumReduceWarps > 0u);
    constexpr uint32_t kTotalStreamWarps = kNumSMs * (kNumEpilogueWarps + kNumReduceWarps);
    constexpr uint32_t kCombineSyncChunk = CombineSyncPol::kChunkTokens > 0u ? CombineSyncPol::kChunkTokens : 32u;
    constexpr uint32_t kNumCTAThreads =
        kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads;
    constexpr uint32_t kAllCombWarpsPerSM = kNumCTAThreads / 32u;
    constexpr uint32_t kStreamItemCols = BLOCK_N >= 256u ? BLOCK_N : 256u;
    constexpr uint32_t kStreamRowBlocks = kHidden / kStreamItemCols;
    constexpr uint32_t kStreamSubChunks = kStreamRowBlocks;
    constexpr uint32_t kStreamParticipants = kNumSMs * kAllCombWarpsPerSM;
    constexpr uint32_t kQueueNone = 0xffffffffu, kQueueDrained = 0xfffffffeu;
    constexpr uint32_t kGapReduceParticipants = kNumSMs * (kNumReduceWarps > 0u ? kNumReduceWarps : 1u);
        if constexpr (kSmemStreamCombineActive) {
            // Middle pass on the SMEM engine: claim whatever is already ready and
            // skip the rest (the tail owns the leftovers).  The sweep keeps running
            // through the rank-skew window -- after this CTA's own scatter has
            // terminated (scat_meta.w == 1) while the peers are still landing
            // their top-k rows -- and only stops once the epilogue has entered the
            // tail (scat_meta.w == 2); the whole-CTA ready-gated tail then finishes
            // the rest, waiting per item on its arrival counter.
            // Stopping at the local terminate (the previous rule) left exactly the
            // skew window, where the data keeps arriving, without any Reduce
            // progress.  Dedicated Reduce warps are not part of the post-terminate
            // Dispatch<->Epilogue rendezvous (kScatHandoffSyncThreads); gap-Reduce
            // warps (kStreamGapReduce) enter this loop only AFTER it.  Either way,
            // waiting on the epilogue here cannot wedge it.  w is re-checked after
            // every item so the tail rendezvous is not held by a whole sweep.
            // The exit decision is warp-uniform: a 128-bit ld.shared.v4 has no
            // single-copy-atomicity guarantee against the epilogue's st.shared.v4,
            // so lanes could otherwise split on w and the full-mask ballot /
            // match / shfl inside the sweep would run with a partial warp.  The
            // loop must also only exit at w >= 2: these warps next arrive at the
            // post-tail Dispatch<->Epilogue rendezvous (barrier 1), which must not
            // overlap the still-pending post-terminate instance.
            // v11: gap-Reduce warps keep walking the global gap partition (any
            // owner, contended claim); dedicated Reduce warps their own share.
            const uint32_t my_gid = kStreamGapReduce ? gap_reduce_gid
                                                     : (sm_idx * kAllCombWarpsPerSM + disp_warp_idx);
            constexpr uint32_t kMyStride = kStreamGapReduce ? kGapReduceParticipants : kStreamParticipants;
            const uint32_t total_items = num_tokens * kStreamSubChunks;
            uint32_t work_id = my_gid;
            while (true) {
                const uint32_t meta_w = __shfl_sync(0xffffffffu, ptx::ld_shared(scat_meta_ptr).w, 0);
                if (meta_w >= 2u)
                    break;
                if (work_id >= total_items) {
                    work_id = my_gid;
                    __nanosleep(200);
                    continue;
                }
                if constexpr (kStreamGapReduce)
                    stream_smem_try_item_any(work_id);
                else
                    stream_smem_try_item(work_id);
                work_id += kMyStride;
            }
        } else if constexpr (kNumReduceWarps > 0u) {
            const uint32_t reduce_gid = kNumSMs * kNumEpilogueWarps + sm_idx * kNumReduceWarps +
                (disp_warp_idx - (kNumDispatchWarps - kNumReduceWarps));
            bool drain_done = not ScatterSmPol::is_active(sm_idx);
            const uint32_t num_chunks = math::ceil_div(num_tokens, kCombineSyncChunk);
            const auto drain_step = [&]() -> bool {
                if (drain_done) return false;
                const uint32_t q = hbm_queue_try_claim();
                if (q == kQueueDrained) { drain_done = true; return false; }
                if (q == kQueueNone) return false;
                hbm_queue_process_entry(q);
                return true;
            };
            for (uint32_t c_base = 0u; c_base < num_chunks; c_base += 64u) {
                const uint32_t n_batch = cute::min(64u, num_chunks - c_base);
                uint64_t pending = (n_batch == 64u) ? ~0ull : ((1ull << n_batch) - 1ull);
                while (pending != 0ull) {
                    bool progressed = drain_step();
                    uint64_t scan = pending;
                    while (scan != 0ull) {
                        const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(scan)) - 1);
                        scan &= (scan - 1ull);
                        const uint32_t c = c_base + bit;
                        uint32_t is_ready = 0u;
                        if (lane_idx == 0u) {
                            uint32_t cur = 0u;
                            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                                         : "=r"(cur)
                                         : "l"(workspace.get_combine_chunk_ready_ptr(c))
                                         : "memory");
                            const uint32_t tgt = *workspace.get_combine_chunk_target_ptr(c);
                            is_ready = (cur >= tgt) ? 1u : 0u;
                        }
                        is_ready = __shfl_sync(0xffffffffu, is_ready, 0);
                        if (is_ready) {
                            pending &= ~(1ull << bit);
                            progressed = true;
                            const uint32_t tok_lo = c * kCombineSyncChunk;
                            const uint32_t tok_hi = cute::min(tok_lo + kCombineSyncChunk, num_tokens);
                            stream_reduce_token_range(reduce_gid, tok_lo, tok_hi, kTotalStreamWarps);
                        }
                    }
                    if (not progressed) {
                        __nanosleep(200);
                    }
                }
            }
            while (not drain_done) {
                if (not drain_step())
                    __nanosleep(200);
            }
        }
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_hbm_epilogue_done, typename T_hbm_queue_head, typename T_hbm_queue_process_entry, typename T_hbm_queue_ready, typename T_hbm_queue_tail, typename T_lane_idx, typename T_sm_idx, typename T_warp_idx>
__device__ __forceinline__ void weave_sm90_run_hbm_scatter_queue_drain(
    T_hbm_epilogue_done& hbm_epilogue_done, T_hbm_queue_head& hbm_queue_head, T_hbm_queue_process_entry& hbm_queue_process_entry, T_hbm_queue_ready& hbm_queue_ready, T_hbm_queue_tail& hbm_queue_tail, T_lane_idx& lane_idx, T_sm_idx& sm_idx, T_warp_idx& warp_idx) {
    constexpr uint32_t kNumDispatchWarps = kNumDispatchThreads / 32;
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
    using ScatterSmPol = Sm90PartialSmPolicy<
        static_cast<uint32_t>(WEAVE_SCATTER_ACTIVE_SMS), kNumSMs>;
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
    constexpr uint32_t kReqScatWarps =
        (WEAVE_SCATTER_WARPS == 0u or WEAVE_SCATTER_WARPS > kNumDispatchWarps)
            ? kNumDispatchWarps : static_cast<uint32_t>(WEAVE_SCATTER_WARPS);
    constexpr bool kStreamGapReduce =
        kSmemStreamCombineActive and (kReqScatWarps == kNumDispatchWarps) and (kNumReduceWarps > 0u);
    constexpr uint32_t kNumScatWarps = kStreamGapReduce ? kReqScatWarps :
        ((kReqScatWarps + kNumReduceWarps > kNumDispatchWarps) ? (kNumDispatchWarps - kNumReduceWarps) : kReqScatWarps);
        if constexpr (kHbmScatQueueActive) {
            const bool is_scatter_sm = ScatterSmPol::is_active(sm_idx);
            if (not is_scatter_sm or warp_idx >= kNumScatWarps) {
                // Quiet dispatch warps: Pull is complete; do not touch L2/NVLink.
                if constexpr (not kCombineSyncChunkActive) {
                    while (ptx::ld_acq(hbm_epilogue_done) < kNumSMs) {
                        __nanosleep(2000);
                    }
                }
                return;
            }

            while (true) {
                uint32_t queue_idx = 0xffffffffu;
                if (lane_idx == 0u) {
                    while (true) {
                        const uint32_t head = ptx::ld_acq(hbm_queue_head);
                        uint32_t tail = ptx::ld_acq(hbm_queue_tail);
                        if (head >= tail) {
                            if (ptx::ld_acq(hbm_epilogue_done) >= kNumSMs) {
                                // Acquire the producer epoch before re-reading the
                                // tail; otherwise a stale tail read could make the
                                // drainer exit with rows still queued.
                                tail = ptx::ld_acq(hbm_queue_tail);
                                if (head >= tail) {
                                    break;
                                }
                            } else {
                                __nanosleep(200);
                                continue;
                            }
                        }
                        if (atomicCAS(hbm_queue_head, head, head + 1u) == head) {
                            queue_idx = head;
                            break;
                        }
                    }
                    if (queue_idx != 0xffffffffu) {
                        while (ptx::ld_acq(hbm_queue_ready + queue_idx) == 0u) {
                            __nanosleep(50);
                        }
                    }
                }
                queue_idx = __shfl_sync(0xffffffffu, queue_idx, 0);
                if (queue_idx == 0xffffffffu) {
                    break;
                }

                hbm_queue_process_entry(queue_idx);
            }
            // Order every peer-memory store before CTA/NVLink barriers that release combine.
            if constexpr (not kCombineSyncChunkActive) {
                ptx::fence_acq_rel_sys();
            }
        }
}

