#pragma once

// Scoped compile-time policy structs keep SM90 scheduling, strict binary
// scatter ownership, partial-SM dispatch/scatter, and chunked dedup combine
// sync cleanly factored so ptxas dead-eliminates inactive branches.
template <uint32_t kActiveSmsReq, uint32_t kNumSMs>
struct Sm90PartialSmPolicy {
    static constexpr uint32_t kActiveSms =
        (kActiveSmsReq > 0u and kActiveSmsReq < kNumSMs) ? kActiveSmsReq : kNumSMs;
    static constexpr bool kThrottled = kActiveSms < kNumSMs;

    // SM0-inclusive evenly-spaced subset of exactly kActiveSms SMs.
    CUTLASS_DEVICE static bool is_active(const uint32_t sm_idx) {
        if constexpr (not kThrottled) {
            return true;
        } else {
            return sm_idx == 0u or
                   ((sm_idx * kActiveSms) / kNumSMs != ((sm_idx - 1u) * kActiveSms) / kNumSMs);
        }
    }

    // Dense rank in [0, kActiveSms) for any active SM.
    CUTLASS_DEVICE static uint32_t active_rank(const uint32_t sm_idx) {
        if constexpr (not kThrottled) {
            return sm_idx;
        } else {
            return (sm_idx * kActiveSms) / kNumSMs;
        }
    }
};

template <uint32_t kOwnerKnob, uint32_t kStagingKnob, bool kLegacyDispRole,
          bool kHbmQueueKnob, bool kLocalDedupKnob, uint32_t kScatterSmsKnob,
          bool kRunsLinear2, bool kIsFused>
struct Sm90ScatterPolicy {
    static constexpr bool kHbmRequested =
        kHbmQueueKnob or kLocalDedupKnob or (kStagingKnob == 2u) or
        (kScatterSmsKnob > 0u and kStagingKnob != 1u and not kLegacyDispRole);
    static constexpr bool kSmemRequested =
        (kStagingKnob == 1u) or (kLegacyDispRole and not kHbmRequested);
    static constexpr bool kCommOwned =
        (kOwnerKnob == 1u) or kHbmRequested or kSmemRequested;
    static constexpr uint32_t kStagingMode =
        kHbmRequested ? 2u : (kSmemRequested ? 1u : 0u);
    static constexpr bool kScatDispActive = kCommOwned and kRunsLinear2;
    static constexpr bool kHbmQueueActive = kHbmRequested and kScatDispActive and kIsFused;
    static constexpr bool kSmemHandoffActive = kScatDispActive and not kHbmQueueActive;
    // Strict binary guarantee: under comm_only, Epilogue never issues remote NVLink stores.
    static constexpr bool kEpilogueRemoteScatterAllowed = (not kCommOwned) and kRunsLinear2;

    static_assert(not (kOwnerKnob == 0u and kStagingKnob != 0u),
                  "WEAVE_SCATTER_OWNER=epilogue_only requires WEAVE_SCATTER_STAGING=reg_2stage");
    // Host and device must agree on the staging mode (the host sizes the L2
    // SMEM tile from it): an explicit smem staging may not be combined with
    // the HBM queue / local dedup switches that force hbm_dedup here.
    static_assert(not (kStagingKnob == 1u and (kHbmQueueKnob or kLocalDedupKnob)),
                  "WEAVE_SCATTER_STAGING=smem conflicts with WEAVE_HBM_SCATTER_QUEUE / WEAVE_LOCAL_SCATTER_DEDUP");
    static_assert(not (kOwnerKnob == 1u and kStagingMode == 0u),
                  "WEAVE_SCATTER_OWNER=comm_only requires smem or hbm_dedup staging");
    static_assert(not (kCommOwned and kEpilogueRemoteScatterAllowed),
                  "Mixed Epilogue+Comm scatter is strictly forbidden");
};

template <uint32_t kChunkG, bool kHbmQueueActive, bool kIsFused>
struct Sm90CombineSyncPolicy {
    static constexpr uint32_t kChunkTokens = kChunkG;
    static constexpr bool kActive = (kChunkG > 0u) and kHbmQueueActive and kIsFused;
    static_assert(kChunkG == 0u or kChunkG == 16u or kChunkG == 32u or
                  kChunkG == 64u or kChunkG == 128u,
                  "WEAVE_COMBINE_SYNC_CHUNK must be 0, 16, 32, 64, or 128");
    static_assert(kChunkG == 0u or kHbmQueueActive,
                  "WEAVE_COMBINE_SYNC_CHUNK>0 requires hbm_dedup local scatter dedup");
};

// Pipeline (cluster=1, no TMA multicast):
//   * Dispatch warps: pull tokens (FP8) and SF (per-128 channel float) from
//     remote ranks via NVLink into the local L1 pool.
//   * One A+SFA producer warp and one B producer warp feed the pipeline.
//   * Math warpgroups consume each
//     stage with WGMMA, accumulate into registers, then run the epilogue:
//       - L1 (Linear1): SwiGLU with gate/up granularity-8 interleaved layout,
//         per-row amax over the 64 post-SwiGLU columns of this block, FP8 e4m3
//         quantize, STSM into SMEM, TMA store to local L1 output buffer.
//         The per-row SF is written as a *float* into the L2-acts SF buffer at
//         per-64 K granularity (one SF per L1 N block), so each block is fully
//         self-contained and no cross-CTA amax synchronisation is needed.
//       - L2 (Linear2): BF16 cast of the GEMM output, STSM into SMEM, then
//         NVLink scatter to remote combine buffers.
//   * After all GEMM blocks, the math warps run the COMBINE step using the
//     same BF16 top-k reduction scheme as the SM100 path.

enum class MegaMoEPhaseKind {
    Linear1,
    Linear2,
    Fused
};

template <uint32_t kNumExpertsPerRank, uint32_t kNumRanks = 1, bool kHasRankCounts = false>
struct alignas(16) WeaveSm90ExpertCache {
    uint32_t recv_tokens[kNumExpertsPerRank];
    uint32_t m_blocks[kNumExpertsPerRank];
    uint32_t expert_bm[kNumExpertsPerRank];
    uint32_t pool_block_offset[kNumExpertsPerRank + 1];
    uint32_t l1_tile_prefix[kNumExpertsPerRank + 1];
    uint32_t l2_tile_prefix[kNumExpertsPerRank + 1];
    uint32_t exec_expert[kNumExpertsPerRank];
    uint32_t dyn_tile_ring[8];
    uint32_t dyn_aux_ring[8];

    CUTLASS_DEVICE void set_rank_count(const uint32_t&, const uint32_t&, const uint16_t&) {}
    CUTLASS_DEVICE uint16_t get_rank_count(const uint32_t&, const uint32_t&) const { return 0u; }
};

template <uint32_t kNumExpertsPerRank, uint32_t kNumRanks>
struct alignas(16) WeaveSm90ExpertCache<kNumExpertsPerRank, kNumRanks, true> {
    uint32_t recv_tokens[kNumExpertsPerRank];
    uint32_t m_blocks[kNumExpertsPerRank];
    uint32_t expert_bm[kNumExpertsPerRank];
    uint32_t pool_block_offset[kNumExpertsPerRank + 1];
    uint32_t l1_tile_prefix[kNumExpertsPerRank + 1];
    uint32_t l2_tile_prefix[kNumExpertsPerRank + 1];
    uint32_t exec_expert[kNumExpertsPerRank];
    uint32_t dyn_tile_ring[8];
    uint32_t dyn_aux_ring[8];
    uint16_t recv_by_rank[kNumExpertsPerRank][kNumRanks];

    CUTLASS_DEVICE void set_rank_count(const uint32_t& e, const uint32_t& r, const uint16_t& v) {
        recv_by_rank[e][r] = v;
    }
    CUTLASS_DEVICE uint16_t get_rank_count(const uint32_t& e, const uint32_t& r) const {
        return recv_by_rank[e][r];
    }
};

struct alignas(16) WeaveSm90DedupDeferredEntry {
    uint32_t pool_token_idx;
    uint32_t leader_pool_idx;
    uint32_t src_rank_idx;
    uint32_t src_token_idx;
    uint32_t packed_topk_meta;
    uint32_t weight_bits;
    uint32_t m_block_pool_idx;
    uint32_t pad0;
};

__forceinline__ __device__ void sm90_fp8_mega_moe_get_e4m3_sf_and_sf_inv(
    const float2& amax, float2& sf, float2& sf_inv) {
    constexpr float kScale = 1.0f / 448.0f;
    const auto scaled = make_float2(
        __fmul_rn(amax.x, kScale), __fmul_rn(amax.y, kScale));
    const auto exp_x = sm90_moe_math::fast_log2_ceil(scaled.x);
    const auto exp_y = sm90_moe_math::fast_log2_ceil(scaled.y);
    sf.x = sm90_moe_math::fast_pow2(exp_x), sf_inv.x = sm90_moe_math::fast_pow2(-exp_x);
    sf.y = sm90_moe_math::fast_pow2(exp_y), sf_inv.y = sm90_moe_math::fast_pow2(-exp_y);
}

__forceinline__ __device__ void sm90_fp8_mega_moe_scat_bar_arrive(
    cutlass::arch::ClusterTransactionBarrier* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n\t"
                 :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(bar)))
                 : "memory");
}

__forceinline__ __device__ void sm90_fp8_mega_moe_scat_bar_wait(
    cutlass::arch::ClusterTransactionBarrier* bar, uint32_t& phase) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "SM90_MOE_SCAT_WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 0x989680;\n\t"
        "@!P1 bra SM90_MOE_SCAT_WAIT_%=;\n\t"
        "}\n\t"
        :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(bar))), "r"(phase)
        : "memory");
    phase ^= 1u;
}

template <MegaMoEPhaseKind kKind,
          bool kNMajorScheduleRequested,
          bool kDirectL2ScatterRequested = false,
          bool kOneWarpCleanupRequested = false,
          bool kL1NMajorScheduleRequested = false>
struct MegaMoEPhasePolicy {
    static constexpr bool is_fused = kKind == MegaMoEPhaseKind::Fused;
    static constexpr bool runs_linear1 = (kKind == MegaMoEPhaseKind::Linear1) or is_fused;
    static constexpr bool runs_linear2 = (kKind == MegaMoEPhaseKind::Linear2) or is_fused;
    static constexpr bool nmajor_schedule = kNMajorScheduleRequested;
    static constexpr bool l1_nmajor_schedule =
        is_fused ? kL1NMajorScheduleRequested
                 : (kKind == MegaMoEPhaseKind::Linear1 and kNMajorScheduleRequested);
    static constexpr bool l2_nmajor_schedule =
        runs_linear2 and kNMajorScheduleRequested;
    static constexpr bool direct_l2_scatter =
        runs_linear2 and kDirectL2ScatterRequested;
    static constexpr bool one_warp_cleanup =
        runs_linear2 and kOneWarpCleanupRequested;

    template <typename Scheduler, typename Func>
    CUTLASS_DEVICE static void for_each_selected_block(Scheduler& scheduler, Func&& func) {
        if constexpr (runs_linear1 and not is_fused) {
            scheduler.template for_each_phase_block<sched::SM90BlockPhase::Linear1>(
                [&](const uint32_t& local_expert_idx, const uint32_t& num_k_blocks,
                    const uint32_t& m_block_idx, const uint32_t& n_block_idx) {
                    func(true, local_expert_idx, num_k_blocks, m_block_idx, n_block_idx,
                         scheduler.get_current_pool_block_offset() + m_block_idx,
                         scheduler.template get_valid_m<false>());
                });
        } else if constexpr (runs_linear2 and not is_fused) {
            scheduler.template for_each_phase_block<sched::SM90BlockPhase::Linear2>(
                [&](const uint32_t& local_expert_idx, const uint32_t& num_k_blocks,
                    const uint32_t& m_block_idx, const uint32_t& n_block_idx) {
                    func(false, local_expert_idx, num_k_blocks, m_block_idx, n_block_idx,
                         scheduler.get_current_pool_block_offset() + m_block_idx,
                         scheduler.template get_valid_m<false>());
                });
        }
    }
};

