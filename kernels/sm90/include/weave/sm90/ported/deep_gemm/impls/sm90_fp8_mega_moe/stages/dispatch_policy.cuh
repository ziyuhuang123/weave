#pragma once

// SM90 MegaMoE semantic stage: hetero D8D4 notify, grid-sync notify fallback and CTA0 weave policy publish.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_active_d_warps, typename T_hetero_cnt_ptr, typename T_lane_idx, typename T_sm_idx, typename T_smem_expert_count, typename T_warp_idx, typename T_workspace>
__device__ __forceinline__ void weave_sm90_dispatch_hetero_notify(
    T_active_d_warps& active_d_warps, T_hetero_cnt_ptr& hetero_cnt_ptr, T_lane_idx& lane_idx, T_sm_idx& sm_idx, T_smem_expert_count& smem_expert_count, T_warp_idx& warp_idx, T_workspace& workspace) {
    constexpr uint32_t kNumDispatchWarps = kNumDispatchThreads / 32;
#if defined(SM90_MOE_D_MASK_MODE) && SM90_MOE_D_MASK_MODE
    constexpr int kWeaveSm90DMaskMode = SM90_MOE_D_MASK_MODE;
#else
    constexpr int kWeaveSm90DMaskMode = 0;
#endif
    constexpr uint32_t kDispatchBarrierIdx              = 0;
            uint32_t hw_smid = sm_idx;
            asm volatile("mov.u32 %0, %%smid;" : "=r"(hw_smid));
            const uint32_t norm_smid = (hw_smid < kNumSMs) ? hw_smid : (hw_smid % kNumSMs);
            if constexpr (kNumDispatchWarps == 6u) {
                if constexpr (kWeaveSm90DMaskMode == 1) {
                    active_d_warps = ((hw_smid & 1u) == 0u) ? 6u : 2u;
                } else if constexpr (kWeaveSm90DMaskMode == 2) {
                    active_d_warps = (norm_smid < (kNumSMs / 2u)) ? 6u : 2u;
                } else if constexpr (kWeaveSm90DMaskMode == 3) {
                    active_d_warps = (norm_smid < (kNumSMs / 2u)) ? 6u : 0u;
                } else if constexpr (kWeaveSm90DMaskMode == 4) {
                    active_d_warps = ((hw_smid & 1u) == 0u) ? 6u : 0u;
                } else if constexpr (kWeaveSm90DMaskMode == 5) {
                    active_d_warps = ((hw_smid & 3u) != 3u) ? 6u : 2u;
                }
            } else if constexpr (kNumDispatchWarps == 2u) {
                if constexpr (kWeaveSm90DMaskMode == 1) {
                    active_d_warps = ((hw_smid & 1u) == 0u) ? 2u : 0u;
                } else if constexpr (kWeaveSm90DMaskMode == 2) {
                    active_d_warps = (norm_smid < (kNumSMs / 2u)) ? 2u : 0u;
                } else if constexpr (kWeaveSm90DMaskMode == 3) {
                    active_d_warps = ((hw_smid & 3u) == 0u) ? 2u : 0u;
                } else if constexpr (kWeaveSm90DMaskMode == 4) {
                    active_d_warps = ((hw_smid & 3u) != 3u) ? 2u : 0u;
                } else if constexpr (kWeaveSm90DMaskMode == 5) {
                    active_d_warps = (norm_smid >= (kNumSMs / 2u)) ? 2u : 0u;
                }
            } else {
                const bool is_d8_sm = (kWeaveSm90DMaskMode == 1) ? ((hw_smid & 1u) == 0u) : (norm_smid < (kNumSMs / 2u));
                active_d_warps = is_d8_sm ? 8u : 4u;
            }
            // Isolated slot in Workspace 128B header padding [48..51] --zero overlap with ring buffers!
            hetero_cnt_ptr = math::advance_ptr<uint32_t>(workspace.base, 48u);
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
            if (warp_idx == 0 and lane_idx == 0) {
                const uint32_t w_base = (active_d_warps > 0u)
                    ? ptx::atomic_add_rel(hetero_cnt_ptr, active_d_warps)
                    : 0u;
                ptx::st_shared(smem_expert_count + 0, w_base);
            }
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_hetero_cnt_ptr, typename T_hetero_pull_start, typename T_hetero_pull_stride, typename T_lane_idx, typename T_num_tokens, typename T_sm_idx, typename T_smem_expert_count, typename T_sym_buffer, typename T_thread_idx, typename T_warp_idx, typename T_workspace>
__device__ __forceinline__ void weave_sm90_dispatch_grid_sync_notify(
    T_hetero_cnt_ptr& hetero_cnt_ptr, T_hetero_pull_start& hetero_pull_start, T_hetero_pull_stride& hetero_pull_stride, T_lane_idx& lane_idx, T_num_tokens& num_tokens, T_sm_idx& sm_idx, T_smem_expert_count& smem_expert_count, T_sym_buffer& sym_buffer, T_thread_idx& thread_idx, T_warp_idx& warp_idx, T_workspace& workspace) {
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
    using CombineSyncPol = Sm90CombineSyncPolicy<
        static_cast<uint32_t>(WEAVE_COMBINE_SYNC_CHUNK),
        ScatterPol::kHbmQueueActive,
        MegaMoEPhase::is_fused>;
    constexpr bool kCombineSyncChunkActive = CombineSyncPol::kActive;
    constexpr uint32_t kCombineSyncChunk = CombineSyncPol::kChunkTokens > 0u ? CombineSyncPol::kChunkTokens : 32u;
#if defined(SM90_MOE_COMPACT_NOTIFY) && SM90_MOE_COMPACT_NOTIFY
    constexpr bool kWeaveSm90CompactNotify = true;
#else
    constexpr bool kWeaveSm90CompactNotify = false;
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
    constexpr uint32_t kDispatchBarrierIdx              = 0;
    constexpr uint32_t kBeforeDispatchPullBarrierTag    = 1;
    constexpr uint32_t kDispatchGridSyncIndex = 0;
        comm::grid_sync<
            kNumSMs, kDispatchGridSyncIndex,
            comm::BarrierTimeoutPolicy::TrapOnly>(
            workspace, sm_idx, thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); }
        );

        if constexpr (kWeaveSm90HeteroD8D4) {
            if (warp_idx == 0 and lane_idx == 0) {
                ptx::st_shared(smem_expert_count + 1, ptx::ld_acq(hetero_cnt_ptr));
            }
        }

        if (sm_idx == 0) {
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
                const auto dst_rank_idx = i / kNumExpertsPerRank;
                const auto dst_local_expert_idx = i % kNumExpertsPerRank;
                const auto expert_status = *workspace.get_expert_send_count_ptr(i);
                const uint64_t local_cnt = expert_status & 0xffffffffull;
                *sym_buffer.map(
                    workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx),
                    dst_rank_idx) = local_cnt;
                if constexpr (kWeaveSm90CompactNotify) {
                    const uint64_t send_packet = (static_cast<uint64_t>(kNumSMs) << 32) | local_cnt;
                    auto* dst_sum_ptr = sym_buffer.map(
                        workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx);
                    asm volatile("red.release.sys.global.add.u64 [%0], %1;" :: "l"(dst_sum_ptr), "l"(send_packet) : "memory");
                } else {
                    ptx::atomic_add_sys(
                        sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx),
                        expert_status);
                }
            }
            if constexpr (kCombineSyncChunkActive) {
                const uint32_t num_chunks = math::ceil_div(num_tokens, kCombineSyncChunk);
                for (uint32_t c = thread_idx; c < num_chunks; c += kNumDispatchThreads) {
                    uint32_t target_ranks = 0u;
                    for (uint32_t sr = 0u; sr < kNumRanks; ++sr) {
                        auto* send_ptr = workspace.get_combine_chunk_send_cnt_ptr(sr, c);
                        const uint32_t cnt = *send_ptr;
                        *send_ptr = 0u;
                        if (cnt > 0u) {
                            *sym_buffer.map(
                                workspace.get_combine_chunk_expected_ptr(sym_buffer.rank_idx, c),
                                sr) = cnt;
                            ++target_ranks;
                        }
                    }
                    *workspace.get_combine_chunk_target_ptr(c) = target_ranks;
                }
            }
        }
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
        if constexpr (kWeaveSm90HeteroD8D4) {
            hetero_pull_start = ptx::ld_shared(smem_expert_count + 0) + warp_idx;
            hetero_pull_stride = ptx::ld_shared(smem_expert_count + 1);
        }

        SM90_MOE_PROF_BEFORE_BAR1(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
        comm::nvlink_barrier<
            kNumRanks, kNumSMs, kNumDispatchThreads,
            kDispatchGridSyncIndex, kBeforeDispatchPullBarrierTag,
            comm::BarrierTimeoutPolicy::TrapOnly>(
            workspace, sym_buffer, sm_idx, thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
            false, true);
        SM90_MOE_PROF_AFTER_BAR1(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_lane_idx, typename T_sm_idx, typename T_smem_expert_cache, typename T_warp_idx, typename T_weave_control, typename T_weave_epoch_base, typename T_workspace>
__device__ __forceinline__ void weave_sm90_dispatch_cta0_policy(
    T_lane_idx& lane_idx, T_sm_idx& sm_idx, T_smem_expert_cache& smem_expert_cache, T_warp_idx& warp_idx, T_weave_control& weave_control, T_weave_epoch_base& weave_epoch_base, T_workspace& workspace) {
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
    constexpr bool kCombineSyncChunkActive = CombineSyncPol::kActive;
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
    constexpr bool kGridFreeNotify =
        MegaMoEPhase::is_fused and kWeaveSm90CompactNotify and kWeaveSm90UseExpertCache and
        (not kWeaveSm90HeteroD8D4) and (not kCombineSyncChunkActive);
    constexpr uint32_t kHeadEPL = (kNumExpertsPerRank + 31u) / 32u;
    constexpr bool kAllWarpHead =
        MegaMoEPhase::is_fused and MegaMoEPhase::runs_linear1 and kWeaveSm90UseExpertCache and
        (kNumNonEpilogueThreads == 64u) and (kNumEpilogueThreads % 128u == 0u) and kWeaveSm90FastPull and kWeaveSm90CacheRankCounts and
        (not kWeaveSm90HeteroD8D4) and (WEAVE_SM0_STREAM_SCHED == 0) and
        (kDispatchActiveSms > 0u and kDispatchActiveSms <= kNumSMs) and
        (WEAVE_HEAD_PULL_CHUNK == 0) and (kHeadEPL <= 8u) and (kNumRanks <= 32u) and
        (kHidden % (32u * 16u) == 0u) and (kHidden / 128u) % 4u == 0u and (kHidden / 128u) / 4u <= 32u;
    constexpr uint32_t kDispatchBarrierIdx              = 0;
            if (warp_idx == 0u and (not kAllWarpHead or sm_idx == 0u)) {
                const uint32_t weave_epoch = weave_epoch_base + 1u;
                if (sm_idx == 0u) {
                    uint32_t recv_total = 0u;
                    if constexpr (kWeaveSm90UseExpertCache) {
                        uint32_t recv_lane = 0u;
                        for (uint32_t e = lane_idx; e < kNumExpertsPerRank; e += 32u)
                            recv_lane += smem_expert_cache->recv_tokens[e];
                        recv_total = __reduce_add_sync(0xffffffffu, recv_lane);
                    }
                    if (lane_idx == 0u) {
                        if constexpr (kGridFreeNotify) {
                            auto* const entry_cnt = workspace.get_weave_entry_count_ptr();
                            const auto t_wait = clock64();
                            while (ptx::ld_acq(entry_cnt) < kNumSMs) {
                                if (clock64() - t_wait >= comm::kNumTimeoutCycles)
                                    asm volatile("trap;");
                            }
                            *entry_cnt = 0u;
                        }
                        const weave::WorkloadSpec wl{
                            kNumExpertsPerRank,
                            static_cast<uint32_t>(kHidden),
                            static_cast<uint32_t>(kIntermediateHidden)};
                        const weave::WeaveKnobs knobs = weave::default_weave_knobs(
                            weave::HardwareArch::H20_SM90, weave::PrecisionMode::FP8xFP8);
                        const weave::MeasuredProfile prof = weave::get_measured_profile(
                            kNumSMs, BLOCK_M, kNumDispatchWarps);
                        if constexpr (kWeaveSm90UseExpertCache) {
                            (void)weave::cta0_select_and_publish(
                                weave_control, weave::HardwareArch::H20_SM90, prof, wl, knobs,
                                smem_expert_cache->recv_tokens, recv_total, weave_epoch);
                        } else {
                            (void)weave::cta0_select_from_packed_hist(
                                weave_control, weave::HardwareArch::H20_SM90, prof, wl, knobs,
                                workspace.get_expert_recv_count_sum_ptr(), 0u, weave_epoch);
                        }
                    }
                } else if (lane_idx == 0u) {
                    (void)weave::wait_policy_epoch(weave_control, weave_epoch);
                }
            }
            if constexpr (not kAllWarpHead) {
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
            }
}

