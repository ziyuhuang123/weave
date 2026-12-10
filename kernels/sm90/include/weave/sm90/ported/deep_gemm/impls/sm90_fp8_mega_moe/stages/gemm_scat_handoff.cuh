#pragma once

// SM90 MegaMoE semantic stage: deferred L1 TMA drain, Math close and comm-side scatter handoff.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, int kRoleMode, typename T_epilogue_thread_idx, typename T_epilogue_warp_idx, typename T_epilogue_wg_idx, typename T_hbm_epilogue_done, typename T_l1_tma_pending, typename T_lane_idx, typename T_math_scat_phase, typename T_scat_free_bar, typename T_scat_meta_ptr, typename T_scat_ready_bar, typename T_scat_slot_free, typename T_sm_idx, typename T_warp_idx_in_wg>
__device__ __forceinline__ void weave_sm90_gemm_scat_handoff(
    T_epilogue_thread_idx& epilogue_thread_idx, T_epilogue_warp_idx& epilogue_warp_idx, T_epilogue_wg_idx& epilogue_wg_idx, T_hbm_epilogue_done& hbm_epilogue_done, T_l1_tma_pending& l1_tma_pending, T_lane_idx& lane_idx, T_math_scat_phase& math_scat_phase, T_scat_free_bar& scat_free_bar, T_scat_meta_ptr& scat_meta_ptr, T_scat_ready_bar& scat_ready_bar, T_scat_slot_free& scat_slot_free, T_sm_idx& sm_idx, T_warp_idx_in_wg& warp_idx_in_wg) {
    constexpr uint32_t kNumDispatchWarps = kNumDispatchThreads / 32;
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4;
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
    constexpr uint32_t kScatHandoffSyncThreads = (kSmemStreamCombineActive and not kStreamGapReduce)
        ? (kNumDispatchWarps - kNumReduceWarps) * 32u + kNumEpilogueThreads
        : kNumDispatchThreads + kNumEpilogueThreads;
#if defined(SM90_MOE_DEFER_L1_TMA) && SM90_MOE_DEFER_L1_TMA
    constexpr bool kWeaveSm90DeferL1Tma =
        (not MegaMoEPhase::is_fused) and MegaMoEPhase::runs_linear1 and kSplitNWarpgroups and not kSwapABActive;
#else
    constexpr bool kWeaveSm90DeferL1Tma = false;
#endif
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx  = 1;
    constexpr uint32_t kEpilogueFullBarrierIdx          = 2;
        if constexpr (kWeaveSm90DeferL1Tma) {
            if (l1_tma_pending) {
                if (epilogue_warp_idx == 0 and cute::elect_one_sync())
                    ptx::tma_store_wait<0>();
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                l1_tma_pending = false;
            }
        }

        if constexpr (!MegaMoEPhase::runs_linear2) {
            SM90_MOE_PROF_MATH_CLOSE(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
            return;
        }

        if constexpr (kHbmScatQueueActive) {
            // Every epilogue warpgroup has published its staging chunks. Signal
            // the throttled drainer; under chunked combine sync we skip the
            // rendezvous and stream Combine concurrently with tail Scatter.
            ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
            if (epilogue_thread_idx == 0u) {
                asm volatile("fence.acq_rel.gpu;" ::: "memory");
                ptx::red_add_rel(hbm_epilogue_done, 1u);
            }
            if constexpr (not kCombineSyncChunkActive) {
                ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads,
                                    kDispatchWithEpilogueBarrierIdx);
            }
        } else if constexpr (kScatDispActive) {
            if (not scat_slot_free) {
                sm90_fp8_mega_moe_scat_bar_wait(scat_free_bar, math_scat_phase);
                scat_slot_free = true;
            }
            if (epilogue_warp_idx == 0 and lane_idx == 0) {
                ptx::st_shared(scat_meta_ptr, 0u, 0u, 0u, 1u);
            }
            __syncwarp();
            if (lane_idx == 0) {
                sm90_fp8_mega_moe_scat_bar_arrive(scat_ready_bar);
            }
            ptx::sync_unaligned(kScatHandoffSyncThreads, kDispatchWithEpilogueBarrierIdx);
        }
}

