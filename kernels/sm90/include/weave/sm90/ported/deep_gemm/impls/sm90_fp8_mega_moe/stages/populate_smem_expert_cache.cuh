#pragma once

// SM90 MegaMoE semantic stage: populate the CTA-local SMEM expert cache with
// the post-Notify per-expert receive histogram (warp 0 scans the experts and
// writes pool/tile prefixes; one more warp mirrors the per-rank counts on the
// cached-rank-count path).  Moved verbatim out of
// SM90MegaMoECoreRunner::run; knobs become non-type template parameters.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS,
          bool kGridFreeNotify, bool kWeaveSm90CacheRankCounts, bool kWeaveSm90HotColdActive,
          uint32_t kWeaveSm90HotColdKeys, int kWeaveSm90HotColdMode, bool kWeaveSm90AdaptBm,
          uint32_t kPoolBlockM, uint32_t kTailFuseMax, uint32_t L1_SHAPE_N,
          uint32_t L2_SHAPE_N, uint32_t kNumExpertsPerRank, uint32_t kNumDispatchWarps,
          typename WorkspaceT, typename ExpertCacheT>
__device__ __forceinline__ void
weave_sm90_populate_smem_expert_cache(const WorkspaceT& workspace,
                                      ExpertCacheT* smem_expert_cache,
                                      const uint32_t warp_idx, const uint32_t lane_idx) {
        if (warp_idx == 0) {
            uint32_t run_pool = 0u, run_l1 = 0u, run_l2 = 0u;
            if (lane_idx == 0) {
                smem_expert_cache->pool_block_offset[0] = 0u;
                smem_expert_cache->l1_tile_prefix[0] = 0u;
                smem_expert_cache->l2_tile_prefix[0] = 0u;
            }
            for (uint32_t base_e = 0; base_e < kNumExpertsPerRank; base_e += 32u) {
                const uint32_t e = base_e + lane_idx;
                uint32_t cnt = 0u;
                if (e < kNumExpertsPerRank) {
                    uint64_t v = 0;
                    if constexpr (kGridFreeNotify) {
                        // Per-expert cross-rank readiness: every source rank's
                        // last local SM published (1 << 32) | count with a sys
                        // release after its packed_send / weight / recv-count
                        // stores, so this acquire also covers those.
                        const auto t_wait = clock64();
                        do {
                            v = ptx::ld_acq_sys(workspace.get_expert_recv_count_sum_ptr(e));
                            if (clock64() - t_wait >= comm::kNumTimeoutCycles)
                                asm volatile("trap;");
                        } while (static_cast<uint32_t>(v >> 32) != kNumRanks);
                    } else if constexpr (MegaMoEPhase::runs_linear1) {
                        v = ptx::ld_acq_sys(workspace.get_expert_recv_count_sum_ptr(e));
                    } else {
                        const auto t_wait = clock64();
                        do {
                            v = ptx::ld_acq_sys(workspace.get_expert_recv_count_sum_ptr(e));
                            if (clock64() - t_wait >= comm::kNumTimeoutCycles)
                                asm volatile("trap;");
                        } while (static_cast<uint32_t>(v >> 32) != kNumSMs * kNumRanks);
                    }
                    cnt = static_cast<uint32_t>(v);
                }
                const uint32_t raw_mb = math::ceil_div(cnt, BLOCK_M);
                const uint32_t rem_m = cnt & (BLOCK_M - 1u);
                const uint32_t mb = (kTailFuseMax > 0u and cnt > BLOCK_M and
                                     rem_m > 0u and rem_m <= kTailFuseMax)
                    ? (raw_mb - 1u) : raw_mb;
                const uint32_t ebm = (kWeaveSm90AdaptBm and cnt > 0u) ? (((math::ceil_div(cnt, mb) + 15u) >> 4) << 4) : BLOCK_M;
                const uint32_t l1_t = mb * (L1_SHAPE_N / BLOCK_N);
                const uint32_t l2_t = mb * (L2_SHAPE_N / BLOCK_N);
                // Pool blocks (BLOCK_M units) reserved for this expert: padded to kPoolBlockM.
                const uint32_t pool_mb = (kPoolBlockM == BLOCK_M) ? raw_mb
                    : math::ceil_div(cnt, kPoolBlockM) * (kPoolBlockM / BLOCK_M);
                uint32_t scan_mb = pool_mb, scan_l1 = l1_t, scan_l2 = l2_t;
                #pragma unroll
                for (int offset = 1; offset < 32; offset <<= 1) {
                    const uint32_t n_mb = __shfl_up_sync(0xffffffff, scan_mb, offset);
                    const uint32_t n_l1 = __shfl_up_sync(0xffffffff, scan_l1, offset);
                    const uint32_t n_l2 = __shfl_up_sync(0xffffffff, scan_l2, offset);
                    if (static_cast<int>(lane_idx) >= offset) {
                        scan_mb += n_mb;
                        scan_l1 += n_l1;
                        scan_l2 += n_l2;
                    }
                }
                if (e < kNumExpertsPerRank) {
                    smem_expert_cache->recv_tokens[e] = cnt;
                    smem_expert_cache->m_blocks[e] = mb;
                    smem_expert_cache->expert_bm[e] = ebm;
                    smem_expert_cache->pool_block_offset[e + 1] = run_pool + scan_mb;
                    if constexpr (not kWeaveSm90HotColdActive) {
                        smem_expert_cache->exec_expert[e] = e;
                        smem_expert_cache->l1_tile_prefix[e + 1] = run_l1 + scan_l1;
                        smem_expert_cache->l2_tile_prefix[e + 1] = run_l2 + scan_l2;
                    }
                }
                run_pool += __shfl_sync(0xffffffff, scan_mb, 31);
                run_l1   += __shfl_sync(0xffffffff, scan_l1, 31);
                run_l2   += __shfl_sync(0xffffffff, scan_l2, 31);
            }
            __syncwarp();
            if constexpr (kWeaveSm90HotColdActive) {
                // In-register bitonic sort of all kNumExpertsPerRank experts by M-block
                // count (LPT), then optional hot+cold pairing.  64 experts fit 2 keys per
                // lane, 128 experts fit 4; both stay inside one warp with no SMEM scratch.
                constexpr uint32_t kKeys = kWeaveSm90HotColdKeys;
                constexpr uint32_t kIdMask = kNumExpertsPerRank - 1u;
                uint32_t kv[kKeys];
                #pragma unroll
                for (uint32_t t = 0; t < kKeys; ++t) {
                    const uint32_t i = lane_idx * kKeys + t;
                    kv[t] = (i < kNumExpertsPerRank)
                        ? ((smem_expert_cache->m_blocks[i] << 16) | (kIdMask - i))
                        : 0u;
                }
                for (uint32_t k = 2u; k <= kNumExpertsPerRank; k <<= 1) {
                    for (uint32_t j = (k >> 1); j > 0u; j >>= 1) {
                        if (j < kKeys) {
                            #pragma unroll
                            for (uint32_t t = 0; t < kKeys; ++t) {
                                const uint32_t u = t ^ j;
                                if (u > t) {
                                    const uint32_t i = lane_idx * kKeys + t;
                                    const bool desc = ((i & k) == 0u);
                                    if ((kv[t] < kv[u]) == desc) {
                                        const uint32_t tmp = kv[t]; kv[t] = kv[u]; kv[u] = tmp;
                                    }
                                }
                            }
                        } else {
                            const uint32_t lane_xor = j / kKeys;
                            const bool low_lane = ((lane_idx & lane_xor) == 0u);
                            #pragma unroll
                            for (uint32_t t = 0; t < kKeys; ++t) {
                                const uint32_t i = lane_idx * kKeys + t;
                                const uint32_t peer = __shfl_xor_sync(0xffffffff, kv[t], lane_xor);
                                const bool desc = ((i & k) == 0u);
                                if ((kv[t] < peer) == (desc == low_lane)) kv[t] = peer;
                            }
                        }
                    }
                }
                // Descending LPT order into exec_expert (execution slot -> raw expert id).
                #pragma unroll
                for (uint32_t t = 0; t < kKeys; ++t) {
                    const uint32_t i = lane_idx * kKeys + t;
                    if (i < kNumExpertsPerRank)
                        smem_expert_cache->exec_expert[i] = kIdMask - (kv[t] & kIdMask);
                }
                __syncwarp();
                if constexpr (kWeaveSm90HotColdMode == 2) {
                    // Pair the hottest with the coldest inside every wave so no wave is
                    // all-cold: slot 2i <- LPT[i], slot 2i+1 <- LPT[E-1-i].
                    uint32_t tmp[kKeys];
                    #pragma unroll
                    for (uint32_t t = 0; t < kKeys; ++t) {
                        const uint32_t i = lane_idx * kKeys + t;
                        tmp[t] = (i < kNumExpertsPerRank)
                            ? smem_expert_cache->exec_expert[
                                  (i & 1u) == 0u ? (i >> 1) : (kNumExpertsPerRank - 1u - (i >> 1))]
                            : 0u;
                    }
                    __syncwarp();
                    #pragma unroll
                    for (uint32_t t = 0; t < kKeys; ++t) {
                        const uint32_t i = lane_idx * kKeys + t;
                        if (i < kNumExpertsPerRank) smem_expert_cache->exec_expert[i] = tmp[t];
                    }
                    __syncwarp();
                }
                uint32_t ord_l1 = 0u, ord_l2 = 0u;
                for (uint32_t base_o = 0u; base_o < kNumExpertsPerRank; base_o += 32u) {
                    const uint32_t o = base_o + lane_idx;
                    const uint32_t mb_o = (o < kNumExpertsPerRank)
                        ? smem_expert_cache->m_blocks[smem_expert_cache->exec_expert[o]]
                        : 0u;
                    uint32_t s_l1 = mb_o * (L1_SHAPE_N / BLOCK_N);
                    uint32_t s_l2 = mb_o * (L2_SHAPE_N / BLOCK_N);
                    #pragma unroll
                    for (int offset = 1; offset < 32; offset <<= 1) {
                        const uint32_t n_l1 = __shfl_up_sync(0xffffffff, s_l1, offset);
                        const uint32_t n_l2 = __shfl_up_sync(0xffffffff, s_l2, offset);
                        if (static_cast<int>(lane_idx) >= offset) { s_l1 += n_l1; s_l2 += n_l2; }
                    }
                    if (o < kNumExpertsPerRank) {
                        smem_expert_cache->l1_tile_prefix[o + 1] = ord_l1 + s_l1;
                        smem_expert_cache->l2_tile_prefix[o + 1] = ord_l2 + s_l2;
                    }
                    ord_l1 += __shfl_sync(0xffffffff, s_l1, 31);
                    ord_l2 += __shfl_sync(0xffffffff, s_l2, 31);
                }
                __syncwarp();
            }
        } else if constexpr (kWeaveSm90CacheRankCounts) {
            DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Rank count cache expects >= 2 dispatch warps");
            constexpr uint32_t kRankCacheLoadThreads = (kNumDispatchWarps - 1u) * 32u;
            constexpr uint32_t kTotalRankExpertEntries = kNumRanks * kNumExpertsPerRank;
            const uint32_t rc_tid = (warp_idx - 1u) * 32u + lane_idx;
            #pragma unroll 4
            for (uint32_t idx = rc_tid; idx < kTotalRankExpertEntries; idx += kRankCacheLoadThreads) {
                const uint32_t r = idx / kNumExpertsPerRank;
                const uint32_t e = idx - r * kNumExpertsPerRank;
                if constexpr (kGridFreeNotify) {
                    // No Notify grid_sync / NVLink barrier orders this load after
                    // the source ranks' count stores: acquire expert e's per-rank
                    // readiness word first (high 32 bits == kNumRanks means every
                    // source rank's red.release.sys -- issued after its plain store
                    // of recv_count(src, e) -- is visible).  Without it this load
                    // races warp 0's wait and reads 0 (fresh buffer) or the
                    // previous launch's count.
                    const auto t_wait = clock64();
                    while (static_cast<uint32_t>(
                               ptx::ld_acq_sys(workspace.get_expert_recv_count_sum_ptr(e)) >> 32) != kNumRanks) {
                        if (clock64() - t_wait >= comm::kNumTimeoutCycles)
                            asm volatile("trap;");
                    }
                }
                const uint32_t cnt = static_cast<uint32_t>(
                    ptx::ld_volatile(workspace.get_expert_recv_count_ptr(r, e)));
                smem_expert_cache->set_rank_count(e, r, static_cast<uint16_t>(cnt));
            }
            __syncwarp();
        }
}
