#pragma once

// SM90 MegaMoE semantic stage: comm-side L2 scatter slot indexing, HBM queue descriptor enqueue and barrier try-wait.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS>
__device__ __forceinline__ uint32_t weave_sm90_get_scat_l2_elem_idx(
    const uint32_t& wg_idx, const uint32_t& row_in_wg, const uint32_t& col_in_wg) {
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
    constexpr bool kSwizzleScatL2 = ((WG_BLOCK_N % 64u) == 0u);
        if constexpr (kSwizzleScatL2) {
            const uint32_t chunk = col_in_wg >> 3;
            const uint32_t rem   = col_in_wg & 7u;
            const uint32_t row_swz = kSwapABActive ? ((row_in_wg >> 1) & 7u) : (row_in_wg & 7u);
            return wg_idx * WG_BLOCK_M * WG_BLOCK_N +
                   row_in_wg * WG_BLOCK_N +
                   ((chunk ^ row_swz) << 3) + rem;
        } else {
            return wg_idx * WG_BLOCK_M * WG_BLOCK_N +
                   row_in_wg * WG_BLOCK_N + col_in_wg;
        }
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS>
__device__ __forceinline__ uint32_t weave_sm90_hbm_scatter_slot_idx(
    const uint32_t& dst_rank, const uint32_t& dst_token) {
        return dst_rank * kNumMaxTokensPerRank + dst_token;
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_hbm_queue_desc, typename T_hbm_queue_ready, typename T_hbm_queue_tail>
__device__ __forceinline__ void weave_sm90_hbm_enqueue_descriptor(
    const uint32_t& slot, const uint32_t& dst_rank, const uint32_t& dst_token, const uint32_t& dst_topk, T_hbm_queue_desc& hbm_queue_desc, T_hbm_queue_ready& hbm_queue_ready, T_hbm_queue_tail& hbm_queue_tail) {
        const uint32_t ticket = ptx::atomic_add(hbm_queue_tail, 1u);
        auto* desc = hbm_queue_desc + ticket;
        desc->dst_rank = dst_rank;
        desc->token = dst_token;
        desc->topk = dst_topk;
        desc->reserved = slot;
        asm volatile("st.release.gpu.global.u32 [%0], %1;"
                     :: "l"(hbm_queue_ready + ticket), "r"(1u) : "memory");
}

// Non-blocking probe of a scatter-handoff mbarrier phase (7.2a gap Reduce):
// try_wait with a short suspend hint returns true once the phase completed,
// false after <= ~128 ns, so the caller can interleave Reduce work.  The
// result is per lane; the caller makes it warp-uniform and flips the parity.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS>
__device__ __forceinline__ bool weave_sm90_scat_bar_try_wait(
    cutlass::arch::ClusterTransactionBarrier* bar, const uint32_t parity) {
        uint32_t done;
        asm volatile(
            "{\n\t"
            ".reg .pred P1;\n\t"
            "mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2, 128;\n\t"
            "selp.u32 %0, 1, 0, P1;\n\t"
            "}\n\t"
            : "=r"(done)
            : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(bar))), "r"(parity)
            : "memory");
        return done != 0u;
}

// One HBM scatter-queue row: stage -> remote combine buffer, then chunk accounting.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_combine_token_buffer, typename T_hbm_queue_completed, typename T_hbm_queue_desc, typename T_hbm_queue_ready, typename T_hbm_stage_base, typename T_lane_idx, typename T_sm_idx, typename T_sym_buffer, typename T_warp_idx, typename T_workspace>
__device__ __forceinline__ void weave_sm90_hbm_queue_process_entry(
    const uint32_t queue_idx, T_combine_token_buffer& combine_token_buffer, T_hbm_queue_completed& hbm_queue_completed, T_hbm_queue_desc& hbm_queue_desc, T_hbm_queue_ready& hbm_queue_ready, T_hbm_stage_base& hbm_stage_base, T_lane_idx& lane_idx, T_sm_idx& sm_idx, T_sym_buffer& sym_buffer, T_warp_idx& warp_idx, T_workspace& workspace) {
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
    using CombineSyncPol = Sm90CombineSyncPolicy<
        static_cast<uint32_t>(WEAVE_COMBINE_SYNC_CHUNK),
        ScatterPol::kHbmQueueActive,
        MegaMoEPhase::is_fused>;
    constexpr bool kHbmScatQueueActive = ScatterPol::kHbmQueueActive;
    constexpr bool kCombineSyncChunkActive = CombineSyncPol::kActive;
    constexpr uint32_t kCombineSyncChunk = CombineSyncPol::kChunkTokens > 0u ? CombineSyncPol::kChunkTokens : 32u;
        if constexpr (kHbmScatQueueActive) {
            constexpr uint32_t kHiddenVecs = (kHidden * sizeof(nv_bfloat16)) / sizeof(uint4);
            const auto* const stage_bytes = hbm_stage_base;
            const layout::nv_moe::ScatterQueueDesc desc = hbm_queue_desc[queue_idx];
            SM90_MOE_PROF_DISP_SCAT_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx,
                                     kNumDispatchWarps, desc.token / BLOCK_M,
                                     desc.topk);
            const uint64_t stage_off =
                static_cast<uint64_t>(desc.reserved) * kHidden * sizeof(nv_bfloat16);
            const auto* src_vec = reinterpret_cast<const uint4*>(stage_bytes + stage_off);
            const auto dst_token =
                combine_token_buffer.get_rank_buffer(desc.topk)
                    .get_data_buffer(desc.token);
            auto* dst_vec = reinterpret_cast<uint4*>(
                sym_buffer.map(dst_token.get_base_ptr(), desc.dst_rank));
            #pragma unroll 4
            for (uint32_t v = lane_idx; v < kHiddenVecs; v += 32u) {
                dst_vec[v] = src_vec[v];
            }
            __syncwarp();
            if (lane_idx == 0u) {
                hbm_queue_ready[queue_idx] = 0u;
                if constexpr (kCombineSyncChunkActive) {
                    const uint32_t chunk_id = desc.token / kCombineSyncChunk;
                    // Flush this warp's NVLink stores to system visibility before
                    // incrementing the cheap local L2 chunk counter.
                    ptx::fence_acq_rel_sys();
                    auto* sent_ptr = workspace.get_combine_chunk_sent_ptr(desc.dst_rank, chunk_id);
                    const uint32_t prev_sent = ptx::atomic_add_acq_rel_gpu(sent_ptr, 1u);
                    auto* exp_ptr = workspace.get_combine_chunk_expected_ptr(desc.dst_rank, chunk_id);
                    const uint32_t expected = *exp_ptr;
                    if (prev_sent + 1u == expected) {
                        *sent_ptr = 0u;
                        *exp_ptr = 0u;
                        auto* remote_ready = sym_buffer.map(
                            workspace.get_combine_chunk_ready_ptr(chunk_id), desc.dst_rank);
                        asm volatile("red.release.sys.global.add.u32 [%0], 1;"
                                     :: "l"(remote_ready) : "memory");
                    }
                }
                ptx::red_add_rel(hbm_queue_completed, 1u);
            }
            SM90_MOE_PROF_DISP_SCAT_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx,
                                   kNumDispatchWarps, desc.token / BLOCK_M,
                                   desc.topk);
        }
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_hbm_epilogue_done, typename T_hbm_queue_head, typename T_hbm_queue_ready, typename T_hbm_queue_tail, typename T_lane_idx>
__device__ __forceinline__ uint32_t weave_sm90_hbm_queue_try_claim(
    T_hbm_epilogue_done& hbm_epilogue_done, T_hbm_queue_head& hbm_queue_head, T_hbm_queue_ready& hbm_queue_ready, T_hbm_queue_tail& hbm_queue_tail, T_lane_idx& lane_idx) {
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
    constexpr bool kHbmScatQueueActive = ScatterPol::kHbmQueueActive;
    constexpr uint32_t kQueueNone = 0xffffffffu, kQueueDrained = 0xfffffffeu;
        uint32_t result = kQueueNone;
        if constexpr (kHbmScatQueueActive) {
            if (lane_idx == 0u) {
                const uint32_t head = ptx::ld_acq(hbm_queue_head);
                uint32_t tail = ptx::ld_acq(hbm_queue_tail);
                if (head < tail) {
                    if (atomicCAS(hbm_queue_head, head, head + 1u) == head) {
                        while (ptx::ld_acq(hbm_queue_ready + head) == 0u) {
                            __nanosleep(50);
                        }
                        result = head;
                    }
                } else if (ptx::ld_acq(hbm_epilogue_done) >= kNumSMs) {
                    tail = ptx::ld_acq(hbm_queue_tail);
                    if (head >= tail)
                        result = kQueueDrained;
                }
            }
            result = __shfl_sync(0xffffffffu, result, 0);
        }
        return result;
}

