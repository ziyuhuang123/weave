#pragma once

// SM90 MegaMoE semantic stage: chunked streaming Combine reduce: token mask, range reduce and SMEM row reduce.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
// ---- Chunked stream Combine Reduce, shared by the epilogue warps and the ----
// ---- WEAVE_REDUCE_WARPS dedicated streaming Reduce warps                  ----
// Global participant ids: epilogue warps [0, kNumSMs * kNumEpilogueWarps), reduce
// warps after them.  Every (token, sub-chunk) item of a ready chunk is reduced by
// exactly one participant (static stride kTotalStreamWarps), zero SMEM.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_input_topk_idx_buffer, typename T_lane_idx, typename T_sym_buffer>
__device__ __forceinline__ uint32_t weave_sm90_stream_combine_mask(
    const uint32_t& token_idx, T_input_topk_idx_buffer& input_topk_idx_buffer, T_lane_idx& lane_idx, T_sym_buffer& sym_buffer) {
    constexpr uint32_t L2_SHAPE_N = kHidden;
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
#if defined(SM90_MOE_INTERLEAVE_L1_L2) && (SM90_MOE_INTERLEAVE_L1_L2 > 0)
    constexpr int kWeaveSm90InterleaveMode = SM90_MOE_INTERLEAVE_L1_L2;
#elif WEAVE_L2_KBLOCK_DEP
    // Mode 5 is the 64-bit XOR L2KBlockDependency schedule with a tight
    // 1 L2 <-> 1 L1 alternating wave order.
    constexpr int kWeaveSm90InterleaveMode = 5;
#else
    constexpr int kWeaveSm90InterleaveMode = 0;
#endif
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
    constexpr bool kScatterOwnerComm = ScatterPol::kCommOwned;
    constexpr bool kWeaveSm90ScatterRoleDisp = ScatterPol::kCommOwned;
    constexpr bool kHbmScatQueueActive = ScatterPol::kHbmQueueActive;
    constexpr bool kDirectL2Scatter =
        (!kSwapABActive) && (!kScatterOwnerComm) && MegaMoEPhase::direct_l2_scatter && WG_BLOCK_N == 128;
#if (defined(SM90_MOE_DYN_SCHED) && SM90_MOE_DYN_SCHED) || (defined(SM90_MOE_INTERLEAVE_L1_L2) && (SM90_MOE_INTERLEAVE_L1_L2 > 0)) || (defined(SM90_MOE_HOT_COLD_L1) && (SM90_MOE_HOT_COLD_L1 > 0))
    constexpr bool kWeaveSm90DynSched = true;
#else
    constexpr bool kWeaveSm90DynSched = false;
#endif
    constexpr bool kWeaveSm90InterleaveActive =
        (kWeaveSm90InterleaveMode > 0) and MegaMoEPhase::is_fused and kWeaveSm90DynSched;
#if defined(SM90_MOE_DEDUP_SCAT) && SM90_MOE_DEDUP_SCAT
    constexpr bool kWeaveSm90DedupScatReq = true;
#else
    constexpr bool kWeaveSm90DedupScatReq = kHbmScatQueueReq;
#endif
    constexpr bool kDedupScatActive =
        kHbmScatQueueActive or
        ((not kWeaveSm90InterleaveActive) and (not kWeaveSm90ScatterRoleDisp) and
         kWeaveSm90DedupScatReq and (not kDirectL2Scatter) and
         (kNumMaxPoolTokens >= 2u * kNumRanks * kNumMaxTokensPerRank) and
         ((L2_SHAPE_N / WG_BLOCK_N) <= kNumExpertsPerRank * 6u));
        const int stored_topk_slot_idx = lane_idx < kNumTopk ?
            static_cast<int>(__ldg(input_topk_idx_buffer.template get_base_ptr<int64_t>() + token_idx * kNumTopk + lane_idx)) : -1;
        uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);
        if constexpr (kDedupScatActive) {
            bool keep_slot = false;
            if (stored_topk_slot_idx >= 0) {
                const uint32_t slot_dst_rank = static_cast<uint32_t>(stored_topk_slot_idx) / kNumExpertsPerRank;
                const uint32_t peer_mask = __match_any_sync(total_mask, slot_dst_rank);
                const uint32_t leader_lane = static_cast<uint32_t>(__ffs(peer_mask) - 1);
                keep_slot = kHbmScatQueueActive
                    ? (lane_idx == leader_lane)
                    : ((slot_dst_rank == sym_buffer.rank_idx) or (lane_idx == leader_lane));
            }
            total_mask = __ballot_sync(0xffffffff, keep_slot);
        }
        return total_mask;
}

// stream_stride is the live participant count: kTotalStreamWarps when the
// Tier-3 gate keeps the dedicated Reduce lanes, kNumSMs*kNumEpilogueWarps
// when it gates them off (the epilogue warps then cover every item).  The
// chunk granularity kStreamChunks stays compile-time so all participants
// agree on the item space regardless of the runtime stride.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_combine_token_buffer, typename T_lane_idx, typename T_stream_combine_mask, typename T_y>
__device__ __forceinline__ void weave_sm90_stream_reduce_token_range(
    const uint32_t my_warp_gid, const uint32_t tok_lo, const uint32_t tok_hi, const uint32_t stream_stride, T_combine_token_buffer& combine_token_buffer, T_lane_idx& lane_idx, T_stream_combine_mask& stream_combine_mask, T_y& y) {
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    constexpr uint32_t kCombineElementBytes = sizeof(nv_bfloat16);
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
    constexpr uint32_t kTotalStreamWarps = kNumSMs * (kNumEpilogueWarps + kNumReduceWarps);
    constexpr uint32_t kCombineSyncChunk = CombineSyncPol::kChunkTokens > 0u ? CombineSyncPol::kChunkTokens : 32u;
    constexpr uint32_t kCombineInputHiddenBytes = kHidden * kCombineElementBytes;
    constexpr uint32_t kCombineOutputHiddenBytes = kHidden * sizeof(nv_bfloat16);
        if constexpr (kCombineSyncChunkActive) {
            constexpr uint32_t kElemsPerVector = 8u;
            constexpr uint32_t kNumBF16PairsPerVector = kElemsPerVector / 2u;
            constexpr uint32_t kFineChunks = kHidden / 256u;
            constexpr uint32_t kDualChunks = ((kHidden % 512u) == 0u) ? (kHidden / 512u) : kFineChunks;
            constexpr uint32_t kStreamChunks =
                ((kCombineSyncChunk * kFineChunks) <= kTotalStreamWarps) ? kFineChunks : kDualChunks;
            constexpr uint32_t kStreamInputBytes = kCombineInputHiddenBytes / kStreamChunks;
            constexpr uint32_t kStreamOutputBytes = kCombineOutputHiddenBytes / kStreamChunks;
            constexpr uint32_t kStreamVecsPerLane = (kHidden / kStreamChunks) / (32u * kElemsPerVector);
            static_assert(kStreamVecsPerLane <= 2u, "Chunked stream combine expects <= 2 uint4 per lane");
            const bool y_aligned_16 = (reinterpret_cast<uintptr_t>(y) & 15u) == 0u;
                const uint32_t range_tokens = tok_hi - tok_lo;
                const uint32_t total_items = range_tokens * kStreamChunks;
                uint32_t cached_token = 0xffffffffu;
                uint32_t cached_mask = 0u;
                for (uint32_t work_id = my_warp_gid; work_id < total_items; work_id += stream_stride) {
                    const uint32_t token_idx = tok_lo + (work_id / kStreamChunks);
                    const uint32_t chunk = work_id % kStreamChunks;
                    if (token_idx != cached_token) {
                        cached_token = token_idx;
                        cached_mask = stream_combine_mask(token_idx);
                    }
                    const uint32_t input_off = chunk * kStreamInputBytes;
                    const uint32_t output_off = chunk * kStreamOutputBytes;
                    uint32_t mask = cached_mask;
                    float2 reduced[kStreamVecsPerLane * kNumBF16PairsPerVector] = {};
                    while (mask & (mask - 1u)) {
                        const uint32_t slot0 = static_cast<uint32_t>(__ffs(mask) - 1);
                        mask &= (mask - 1u);
                        const uint32_t slot1 = static_cast<uint32_t>(__ffs(mask) - 1);
                        mask &= (mask - 1u);
                        const auto* src0 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot0).get_data_buffer(token_idx).get_base_ptr(),
                                input_off));
                        const auto* src1 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot1).get_data_buffer(token_idx).get_base_ptr(),
                                input_off));
                        uint4 v0[kStreamVecsPerLane], v1[kStreamVecsPerLane];
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j)
                            v0[j] = ptx::ld_evict_first(src0 + j * 32u + lane_idx);
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j)
                            v1[j] = ptx::ld_evict_first(src1 + j * 32u + lane_idx);
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                            const auto* bf0 = reinterpret_cast<const nv_bfloat162*>(&v0[j]);
                            const auto* bf1 = reinterpret_cast<const nv_bfloat162*>(&v1[j]);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++l) {
                                ptx::accumulate(reduced[j * kNumBF16PairsPerVector + l], bf0[l]);
                                ptx::accumulate(reduced[j * kNumBF16PairsPerVector + l], bf1[l]);
                            }
                        }
                    }
                    if (mask) {
                        const uint32_t slot0 = static_cast<uint32_t>(__ffs(mask) - 1);
                        const auto* src0 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot0).get_data_buffer(token_idx).get_base_ptr(),
                                input_off));
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                            const uint4 v0 = ptx::ld_evict_first(src0 + j * 32u + lane_idx);
                            const auto* bf0 = reinterpret_cast<const nv_bfloat162*>(&v0);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++l)
                                ptx::accumulate(reduced[j * kNumBF16PairsPerVector + l], bf0[l]);
                        }
                    }
                    auto* dst_y_ptr = math::advance_ptr<uint8_t>(
                        y, static_cast<uint64_t>(token_idx) * kCombineOutputHiddenBytes + output_off);
                    if (y_aligned_16) {
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                            uint4 casted;
                            auto* casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++l)
                                casted_bf16[l] = __float22bfloat162_rn(reduced[j * kNumBF16PairsPerVector + l]);
                            *reinterpret_cast<uint4*>(dst_y_ptr + (j * 32u + lane_idx) * 16u) = casted;
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                            auto* dst_bf16 = reinterpret_cast<nv_bfloat16*>(dst_y_ptr + (j * 32u + lane_idx) * 16u);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++l) {
                                const float2 r_pair = reduced[j * kNumBF16PairsPerVector + l];
                                dst_bf16[2u * l + 0u] = __float2bfloat16_rn(r_pair.x);
                                dst_bf16[2u * l + 1u] = __float2bfloat16_rn(r_pair.y);
                            }
                        }
                    }
                }
        }
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_combine_token_buffer, typename T_lane_idx, typename T_y>
__device__ __forceinline__ void weave_sm90_stream_smem_reduce_rows(
    const uint32_t token_idx, const uint32_t chunk, const uint32_t mask, T_combine_token_buffer& combine_token_buffer, T_lane_idx& lane_idx, T_y& y) {
    constexpr uint32_t kCombineElementBytes = sizeof(nv_bfloat16);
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
    constexpr uint32_t kCombineOutputHiddenBytes = kHidden * sizeof(nv_bfloat16);
    constexpr uint32_t kStreamItemCols = BLOCK_N >= 256u ? BLOCK_N : 256u;
    constexpr uint32_t kStreamVecsPerLane = kStreamItemCols / 256u;
    constexpr uint32_t kStreamPairsPerVec = 4u;   // 8 bf16 lanes per uint4
        if constexpr (kSmemStreamCombineActive) {
            constexpr uint32_t kPairsPerVec = kStreamPairsPerVec;
            // Rows in flight per round: the same 4 x uint4 per lane of memory
            // parallelism as the R=0 all-idle register Combine (2 rows x 2 vecs).
#ifdef WEAVE_STREAM_ROWS_IN_FLIGHT
            // Internal A/B hook: rows of loads in flight per round (register
            // pressure of the whole-CTA tail on the 32-register frontend warps).
            constexpr uint32_t kRowsInFlight = static_cast<uint32_t>(WEAVE_STREAM_ROWS_IN_FLIGHT);
            DG_STATIC_ASSERT(kRowsInFlight >= 1u and kRowsInFlight <= 8u, "WEAVE_STREAM_ROWS_IN_FLIGHT must be 1..8");
#else
            constexpr uint32_t kRowsInFlight = kStreamVecsPerLane == 1u ? 4u : 2u;
#endif
            constexpr uint32_t kSubChunkInputBytes = kStreamItemCols * kCombineElementBytes;
            constexpr uint32_t kSubChunkOutputBytes = kStreamItemCols * sizeof(nv_bfloat16);
            const uint32_t input_off = chunk * kSubChunkInputBytes;
            const uint32_t output_off = chunk * kSubChunkOutputBytes;
            float2 reduced[kStreamVecsPerLane * kPairsPerVec] = {};
            uint32_t m = mask;
            #pragma unroll 1
            while (m) {
                uint4 v[kRowsInFlight][kStreamVecsPerLane];
                bool valid[kRowsInFlight];
                #pragma unroll
                for (uint32_t i = 0; i < kRowsInFlight; ++i) {
                    valid[i] = m != 0u;
                    if (valid[i]) {
                        const uint32_t slot = static_cast<uint32_t>(__ffs(m) - 1);
                        m &= (m - 1u);
                        const auto* src = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot).get_data_buffer(token_idx).get_base_ptr(),
                                input_off));
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j)
                            v[i][j] = ptx::ld_evict_first(src + j * 32u + lane_idx);
                    }
                }
                // Ascending slot order, one row at a time per element: the same
                // FP32 summation order as the single-row form.
                #pragma unroll
                for (uint32_t i = 0; i < kRowsInFlight; ++i) {
                    if (valid[i]) {
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                            const auto* bf = reinterpret_cast<const nv_bfloat162*>(&v[i][j]);
                            #pragma unroll
                            for (uint32_t l = 0; l < kPairsPerVec; ++l)
                                ptx::accumulate(reduced[j * kPairsPerVec + l], bf[l]);
                        }
                    }
                }
            }
            auto* dst_y = math::advance_ptr<uint8_t>(
                y, static_cast<uint64_t>(token_idx) * kCombineOutputHiddenBytes + output_off);
            if ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u) {
                #pragma unroll
                for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                    uint4 casted;
                    auto* casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                    #pragma unroll
                    for (uint32_t l = 0; l < kPairsPerVec; ++l)
                        casted_bf16[l] = __float22bfloat162_rn(reduced[j * kPairsPerVec + l]);
                    *reinterpret_cast<uint4*>(dst_y + (j * 32u + lane_idx) * 16u) = casted;
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                    auto* dst_bf16 = reinterpret_cast<nv_bfloat16*>(dst_y + (j * 32u + lane_idx) * 16u);
                    #pragma unroll
                    for (uint32_t l = 0; l < kPairsPerVec; ++l) {
                        const float2 r_pair = reduced[j * kPairsPerVec + l];
                        dst_bf16[2u * l + 0u] = __float2bfloat16_rn(r_pair.x);
                        dst_bf16[2u * l + 1u] = __float2bfloat16_rn(r_pair.y);
                    }
                }
            }
        }
}

// Work item -> (token, column block).  Default: token-major (v9).  With
// COMBINE_SYNC_CHUNK = C > 0, tokens are grouped in C-token chunks and the
// items of one chunk are column-major (all C tokens of column block 0, then
// block 1, ...), so consecutive visitors poll the same L2 column block of a
// token run, i.e. the order in which the scatter warps land them.  It is a
// bijection on [0, num_tokens * kStreamSubChunks) (the last chunk may hold
// fewer than C tokens), and the middle and the tail use the same map, so the
// sole-visitor rule of the claim bits is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_num_tokens>
__device__ __forceinline__ void weave_sm90_stream_item_coords(
    const uint32_t work_id, uint32_t& token_idx, uint32_t& chunk, T_num_tokens& num_tokens) {
    constexpr uint32_t kStreamItemCols = BLOCK_N >= 256u ? BLOCK_N : 256u;
    constexpr uint32_t kStreamRowBlocks = kHidden / kStreamItemCols;
    constexpr uint32_t kStreamSubChunks = kStreamRowBlocks;
    constexpr uint32_t kSmemCombChunk = static_cast<uint32_t>(WEAVE_SMEM_COMB_CHUNK);
    constexpr bool kStreamColMajor = (kSmemCombChunk != 0u) and (kSmemCombChunk != 0xFFFFFFFFu);
        if constexpr (kStreamColMajor) {
            constexpr uint32_t kPer = kSmemCombChunk * kStreamSubChunks;
            const uint32_t c = work_id / kPer;
            const uint32_t r = work_id - c * kPer;
            const uint32_t tok_lo = c * kSmemCombChunk;
            const uint32_t ct = cute::min(kSmemCombChunk, num_tokens - tok_lo);
            chunk = r / ct;
            token_idx = tok_lo + (r - chunk * ct);
        } else {
            token_idx = work_id / kStreamSubChunks;
            chunk = work_id % kStreamSubChunks;
        }
}

