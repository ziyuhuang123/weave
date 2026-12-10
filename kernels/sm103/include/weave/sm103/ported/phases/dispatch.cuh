#pragma once

#include <weave/sm103/ported/impls/kernel_config.cuh>

namespace deep_gemm::detail {

template <typename Config>
__device__ __forceinline__ void dispatch(
    const uint32_t& sm_idx, const uint32_t& warp_idx,
    const uint32_t& thread_idx, const uint32_t& lane_idx,
    const uint32_t& num_tokens, int* cumulative_local_expert_recv_stats,
    const auto& sym_buffer, const auto& buffer, const auto& workspace,
    auto& scheduler, auto& shared_storage, const auto& smem_send_buffers,
    const auto& transform_sf_token_idx_in_block) {
    static constexpr uint32_t kHidden = Config::kHidden;
    static constexpr uint32_t kNumExperts = Config::kNumExperts;
    static constexpr uint32_t kNumTopk = Config::kNumTopk;
    static constexpr uint32_t BLOCK_M = Config::BLOCK_M;
    static constexpr uint32_t BLOCK_N = Config::BLOCK_N;
    static constexpr uint32_t SF_BLOCK_M = Config::SF_BLOCK_M;
    static constexpr uint32_t kNumRingTokens = Config::kNumRingTokens;
    static constexpr uint32_t kNumSFRingTokens = Config::kNumSFRingTokens;
    static constexpr uint32_t kNumBytesPerPull = Config::kNumBytesPerPull;
    static constexpr uint32_t kNumPullTokens = Config::kNumPullTokens;
    static constexpr uint32_t kNumDispatchThreads = Config::kNumDispatchThreads;
    static constexpr uint32_t kNumEpilogueThreads = Config::kNumEpilogueThreads;
    static constexpr uint32_t kNumSMs = Config::kNumSMs;
    static constexpr uint32_t kNumRanks = Config::kNumRanks;
    static constexpr uint32_t kRegPullBytes = Config::kRegPullBytes;
    static constexpr uint32_t kDispatchActiveSMs = Config::kDispatchActiveSMs;
    static constexpr uint32_t kNumDispatchWarps = Config::kNumDispatchWarps;
    static constexpr uint32_t kNumPullTokensPerWarp = Config::kNumPullTokensPerWarp;
    static constexpr uint32_t kNumExpertsPerRank = Config::kNumExpertsPerRank;
    static constexpr uint32_t kNumRingBlocks = Config::kNumRingBlocks;
    static constexpr uint32_t L1_SHAPE_N = Config::L1_SHAPE_N;
    constexpr uint32_t kDispatchBarrierIdx = 0, kDispatchWithEpilogueBarrierIdx = 1;
    constexpr uint32_t kAfterWorkspaceCleanBarrierTag = 1, kDispatchGridSyncIndex = 0;
        // Dispatch warps
        DG_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");
        constexpr uint32_t kNumActivateLanes = kNumPullTokensPerWarp * kNumTopk;
        const auto read_topk_idx = [&](const auto& process) {
            // TODO: figure out better unrolling
            // Now, `unroll` is better than `unroll 8`
            #pragma unroll
            for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumPullTokensPerWarp;
                 i < num_tokens;
                 i += kNumSMs * kNumDispatchWarps * kNumPullTokensPerWarp) {
                // Allocate slots for each token-topk
                int expert_idx = -1;
                if (i + (lane_idx / kNumTopk) < num_tokens and lane_idx < kNumActivateLanes) {
                    expert_idx = static_cast<int>(
                        buffer.input_topk_idx_buffer.template get_base_ptr<int64_t>()[i * kNumTopk + lane_idx]);
                    if (expert_idx >= 0)
                        process(i * kNumTopk + lane_idx, expert_idx);
                }
                __syncwarp();
            }
        };

        // Count experts' tokens
        read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
           atomicAdd_block(shared_storage.dispatch.expert_token_count + expert_idx, 1);
        });
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

        // Get SM offsets; the last SM publishes the expert's total count to its owner rank.
        // Reverted to the official 09e7d8e per-expert distributed publishing: #179's single global
        // arrival atomic + one-SM-publishes-all + sys fence regressed fp8xfp4 decode (qwen3.5-397b
        // S=128 EP4 measured 0.896x vs 09e7d8e) by serializing all expert publishes through one SM.
        #pragma unroll
        for (uint32_t expert_idx = thread_idx; expert_idx < kNumExperts; expert_idx += kNumDispatchThreads) {
            const uint64_t send_value = (1ull << 32) | static_cast<uint64_t>(shared_storage.dispatch.expert_token_count[expert_idx]);
            const auto old_status = ptx::atomic_add(workspace.get_expert_send_count_ptr(expert_idx), send_value);
            shared_storage.dispatch.expert_token_count[expert_idx] = static_cast<uint32_t>(old_status);
            if (static_cast<uint32_t>(old_status >> 32) == kNumSMs - 1) {
                const auto dst_rank_idx = expert_idx / kNumExpertsPerRank, dst_local_expert_idx = expert_idx % kNumExpertsPerRank;
                const auto expert_status = (1ull << 32) | static_cast<uint32_t>(old_status + send_value);
                ptx::st_relaxed_sys(
                    sym_buffer.map(workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx), dst_rank_idx),
                    expert_status);
                ptx::red_add_relaxed_sys(
                    sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx),
                    expert_status);
            }
        }
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

        // Write source indices (~2 us with 512 tokens)
        read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
            const auto dst_rank_idx = expert_idx / kNumExpertsPerRank;
            const auto dst_slot_idx = atomicAdd_block(shared_storage.dispatch.expert_token_count + expert_idx, 1);
            const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                expert_idx % kNumExpertsPerRank, sym_buffer.rank_idx, dst_slot_idx);
            ptx::st_relaxed_sys(sym_buffer.map(dst_ptr, dst_rank_idx), token_topk_idx + 1);
        });

        // Wait for every source rank's token count
        scheduler.fetch_expert_recv_count();

        // Ensure all dispatch warps have read the counts before cleanup
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Pull token data and SF from the remote ranks into the local ring buffer
        uint32_t pull_mbarrier_phase = 0, num_pull_tokens = 0;
        const auto pull_buffer = smem_send_buffers.get_rank_buffer(warp_idx);
        const auto pull_mbarrier = &shared_storage.dispatch_barriers[warp_idx];
        const auto local_sf_ptr = buffer.l1_sf_buffer.template get_base_ptr<uint32_t>();

        // Per-rank counts for current expert (re-loaded when expert changes)
        constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumRanks, 32u);
        int current_expert_idx = -1;
        uint32_t phys_expert_idx = 0;
        uint32_t stored_rank_count[kNumRanksPerLane] = {};
        uint32_t expert_start_idx = 0, expert_end_idx = 0;
        uint32_t expert_pool_block_offset = 0;
        uint32_t expert_block_m = 0;

        // A batch pulls one whole token per lane, unless a token is wider than one pull: then a batch is one token
        constexpr uint32_t kActiveDispatchSMs =
            (kDispatchActiveSMs == 0u or kDispatchActiveSMs > kNumSMs) ? kNumSMs : kDispatchActiveSMs;
        constexpr uint32_t kNumGlobalWarps = kActiveDispatchSMs * kNumDispatchWarps;
        constexpr uint32_t kNumChunks = kHidden / kNumBytesPerPull;
        constexpr uint32_t kNumSFUint32 = kHidden / 128;
        constexpr uint32_t kNumSFIters = math::constexpr_ceil_div(kNumPullTokens * kNumSFUint32, 32u);
        constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
        DG_STATIC_ASSERT(0 < kNumPullTokens and kNumPullTokens <= 32, "Invalid pull tokens");
        DG_STATIC_ASSERT(kNumChunks * kNumBytesPerPull == kHidden, "kNumBytesPerPull must divide hidden");
        DG_STATIC_ASSERT(kNumSFUint32 > 0 and kHidden % 128 == 0, "Invalid SF");
        DG_STATIC_ASSERT(kNumChunks == 1 or kNumPullTokens == 1, "A multi-token batch requires one chunk");

        // One batched lane owns one token: remote rank, saved source index, pool token and M-block tail flag
        uint32_t stored_rank_idx = 0, stored_pool_token_idx = 0;
        uint32_t stored_src_token_topk_idx = 0;
        bool stored_is_last_token_in_block = false;

        // Single-token values are uniform; wider batches broadcast from their owner lanes.
        const auto get_stored_value = [&](const auto& value, const uint32_t pull_token_idx) {
            return kNumPullTokens == 1 ? value : ptx::exchange(value, pull_token_idx);
        };
        const auto wait_ring_slot = [&](const uint32_t pool_token_idx) {
            const uint32_t pool_block_idx = pool_token_idx / BLOCK_M;
            const uint32_t target = (pool_block_idx / kNumRingBlocks) * kNumL1BlockNs;
            if (target > 0) {
                const auto empty_ptr = workspace.get_l1_empty_count_ptr(pool_block_idx % kNumRingBlocks);
                while (ptx::ld_acq(empty_ptr) < target);
                return true;
            }
            return false;
        };
        const auto batched_pull = [&]() {
            const uint32_t num_current_pull_tokens = kNumPullTokens == 1 ? 1u : num_pull_tokens;
            const uint32_t src_token_topk_idx = stored_src_token_topk_idx;
            const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
            const uint32_t src_topk_idx = src_token_topk_idx % kNumTopk;
            const auto src_base_ptr = sym_buffer.map(
                buffer.input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), stored_rank_idx);

            if constexpr (kRegPullBytes > 0u) {
                // Zero-SMEM Register-Direct Pull: 32-lane coalesced ld.global.nc.L2::256B.v4.u32 -> st.global.cg.v4.u32
                constexpr uint32_t kVecPerRegChunk = kRegPullBytes / (32u * sizeof(uint4));
                constexpr uint32_t kNumRegChunks = kHidden / kRegPullBytes;
                constexpr uint32_t kSFPerLane = math::constexpr_ceil_div(kNumSFUint32, 32u);
                DG_STATIC_ASSERT(kRegPullBytes % (32u * sizeof(uint4)) == 0u, "Invalid reg pull chunk bytes");
                DG_STATIC_ASSERT(kHidden % kRegPullBytes == 0u, "kRegPullBytes must divide kHidden");
                DG_STATIC_ASSERT(kNumPullTokens == 1u, "Register-direct pull requires kNumPullTokens == 1");

                // Order generic stores after the previous wave's TMA reads on ring wrap (#174 / #135)
                if (wait_ring_slot(stored_pool_token_idx))
                    ptx::fence_async_global();

                const auto* src_u4 = reinterpret_cast<const uint4*>(src_base_ptr);
                const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).get_base_ptr();
                auto* dst_u4 = reinterpret_cast<uint4*>(dst_base_ptr);

                uint4 regs[kVecPerRegChunk];
                #pragma unroll 1
                for (uint32_t c = 0; c + 1u < kNumRegChunks; ++ c) {
                    const uint32_t chunk_u4 = c * (kRegPullBytes / sizeof(uint4));
                    #pragma unroll
                    for (uint32_t v = 0; v < kVecPerRegChunk; ++ v) {
                        asm volatile("ld.global.nc.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                                     : "=r"(regs[v].x), "=r"(regs[v].y), "=r"(regs[v].z), "=r"(regs[v].w)
                                     : "l"(src_u4 + chunk_u4 + v * 32u + lane_idx));
                    }
                    #pragma unroll
                    for (uint32_t v = 0; v < kVecPerRegChunk; ++ v) {
                        asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
                                     :: "l"(dst_u4 + chunk_u4 + v * 32u + lane_idx),
                                        "r"(regs[v].x), "r"(regs[v].y), "r"(regs[v].z), "r"(regs[v].w)
                                     : "memory");
                    }
                }

                // Overlap last payload chunk with remote SF and weight loads to collapse NVLink RTTs
                constexpr uint32_t kLastChunkU4 = (kNumRegChunks - 1u) * (kRegPullBytes / sizeof(uint4));
                #pragma unroll
                for (uint32_t v = 0; v < kVecPerRegChunk; ++ v) {
                    asm volatile("ld.global.nc.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(regs[v].x), "=r"(regs[v].y), "=r"(regs[v].z), "=r"(regs[v].w)
                                 : "l"(src_u4 + kLastChunkU4 + v * 32u + lane_idx));
                }

                const auto remote_sf_ptr = sym_buffer.map(
                    buffer.input_sf_buffer.get_data_buffer(src_token_idx).template get_base_ptr<uint32_t>(), stored_rank_idx);
                uint32_t sf_regs[kSFPerLane] = {};
                #pragma unroll
                for (uint32_t i = 0; i < kSFPerLane; ++ i) {
                    const uint32_t j = i * 32u + lane_idx;
                    if (j < kNumSFUint32) {
                        asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(sf_regs[i]) : "l"(remote_sf_ptr + j));
                    }
                }

                float remote_weight = 0.0f;
                if (lane_idx == 0u) {
                    const auto* remote_w_ptr = sym_buffer.map(
                        buffer.input_topk_weights_buffer.template get_base_ptr<float>() + src_token_topk_idx, stored_rank_idx);
                    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(remote_weight) : "l"(remote_w_ptr));
                }

                #pragma unroll
                for (uint32_t v = 0; v < kVecPerRegChunk; ++ v) {
                    asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
                                 :: "l"(dst_u4 + kLastChunkU4 + v * 32u + lane_idx),
                                    "r"(regs[v].x), "r"(regs[v].y), "r"(regs[v].z), "r"(regs[v].w)
                                 : "memory");
                }

                const uint32_t ring_block_idx = (stored_pool_token_idx / BLOCK_M) % kNumRingBlocks;
                const uint32_t sf_ring_token_idx = ring_block_idx * SF_BLOCK_M + transform_sf_token_idx_in_block(stored_pool_token_idx % BLOCK_M);
                #pragma unroll
                for (uint32_t i = 0; i < kSFPerLane; ++ i) {
                    const uint32_t j = i * 32u + lane_idx;
                    if (j < kNumSFUint32)
                        __stcg(local_sf_ptr + static_cast<uint64_t>(j) * kNumSFRingTokens + sf_ring_token_idx, sf_regs[i]);
                }

                if (lane_idx == 0u) {
                    *buffer.l1_topk_weights_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).template get_base_ptr<float>() = remote_weight;
                    *workspace.get_token_src_metadata_ptr(stored_pool_token_idx) =
                        layout::inference::TokenSrcMetadata(stored_rank_idx, src_token_idx, src_topk_idx);
                }
                // Order each lane's generic token & SF stores before the TMA async proxy reads in consumer CTAs
                ptx::fence_async_global();
                __syncwarp();
                if (cute::elect_one_sync()) {
                    ptx::red_add_rel(workspace.get_l1_full_count_ptr(ring_block_idx),
                        stored_is_last_token_in_block ? BLOCK_M - (stored_pool_token_idx % BLOCK_M) : 1u);
                }
                __syncwarp();
                num_pull_tokens = 0;
                return;
            } else {

            // Match the original single-token ring wait before issuing its chunks.
            if constexpr (kNumPullTokens == 1)
                wait_ring_slot(stored_pool_token_idx);
            const auto issue_pull = [&](const uint32_t chunk_idx, const uint32_t pull_token_idx, void* src_ptr) {
                ptx::tma_load_1d(
                    pull_buffer.get_data_buffer(pull_token_idx).get_base_ptr(),
                    math::advance_ptr(src_ptr, chunk_idx * kNumBytesPerPull), pull_mbarrier, kNumBytesPerPull);
            };
            const auto issue_pull_store = [&](const uint32_t chunk_idx, const uint32_t pull_token_idx) {
                const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).get_base_ptr();
                uint32_t chunk_phase = pull_mbarrier_phase ^ (chunk_idx & 1u);
                ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, chunk_phase);
                ptx::tma_store_1d(
                    math::advance_ptr(dst_base_ptr, chunk_idx * kNumBytesPerPull),
                    pull_buffer.get_data_buffer(pull_token_idx).get_base_ptr(), kNumBytesPerPull);
                cute::tma_store_arrive();
                ptx::tma_store_wait<0>();
            };

            if constexpr (kNumPullTokens == 1) {
                if (cute::elect_one_sync()) {
                    #pragma unroll
                    for (uint32_t chunk_idx = 0; chunk_idx < kNumChunks; ++ chunk_idx) {
                        issue_pull(chunk_idx, 0, src_base_ptr);
                        ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kNumBytesPerPull);
                        if (chunk_idx + 1 < kNumChunks)
                            issue_pull_store(chunk_idx, 0);
                    }
                }
            } else {
                // Broadcast one address, then issue TMA from the elected thread.
                #pragma unroll
                for (uint32_t pull_token_idx = 0; pull_token_idx < kNumPullTokens; ++ pull_token_idx) {
                    const auto src_ptr = ptx::exchange(src_base_ptr, pull_token_idx);
                    if (cute::elect_one_sync()) {
                        if (pull_token_idx < num_current_pull_tokens)
                            issue_pull(0, pull_token_idx, src_ptr);
                    }
                    __syncwarp();
                }
                if (cute::elect_one_sync())
                    ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, num_current_pull_tokens * kNumBytesPerPull);
            }
            __syncwarp();

            if constexpr (kNumPullTokens > 1) {
                if (lane_idx < num_current_pull_tokens)
                    wait_ring_slot(stored_pool_token_idx);
                __syncwarp();
            }

            // Read weights early and consume them after the independent data/SF work.
            const float weight = (kNumPullTokens == 1 or lane_idx < num_current_pull_tokens) ? *sym_buffer.map(
                buffer.input_topk_weights_buffer.template get_base_ptr<float>() + src_token_topk_idx, stored_rank_idx) : 0.0f;

            // Issue all remote SF loads before local __stcg stores so multi-iteration SFs share one NVLink RTT
            // with the weight load and TMA pull (sgl-project/DeepGEMM #163 5121415, #160 a96d065, #179 6697ec1).
            if constexpr (kNumPullTokens == 1) {
                const auto remote_sf_ptr = sym_buffer.map(
                    buffer.input_sf_buffer.get_data_buffer(src_token_idx).template get_base_ptr<uint32_t>(), stored_rank_idx);
                uint32_t pulled_sf[kNumSFIters];
                #pragma unroll
                for (uint32_t sf_batch_idx = 0; sf_batch_idx < kNumSFIters; ++ sf_batch_idx) {
                    const uint32_t sf_col_idx = sf_batch_idx * 32 + lane_idx;
                    pulled_sf[sf_batch_idx] = sf_col_idx < kNumSFUint32 ? remote_sf_ptr[sf_col_idx] : 0u;
                }
                const uint32_t ring_block_idx = (stored_pool_token_idx / BLOCK_M) % kNumRingBlocks;
                const uint32_t sf_ring_token_idx = ring_block_idx * SF_BLOCK_M +
                    transform_sf_token_idx_in_block(stored_pool_token_idx % BLOCK_M);
                #pragma unroll
                for (uint32_t sf_batch_idx = 0; sf_batch_idx < kNumSFIters; ++ sf_batch_idx) {
                    const uint32_t sf_col_idx = sf_batch_idx * 32 + lane_idx;
                    if (sf_col_idx < kNumSFUint32)
                        __stcg(local_sf_ptr + static_cast<uint64_t>(sf_col_idx) * kNumSFRingTokens + sf_ring_token_idx, pulled_sf[sf_batch_idx]);
                }
            } else {
                uint32_t pulled_sf[kNumSFIters];
                uint64_t sf_dst_idx[kNumSFIters];
                #pragma unroll
                for (uint32_t sf_batch_idx = 0; sf_batch_idx < kNumSFIters; ++ sf_batch_idx) {
                    const uint32_t sf_idx = sf_batch_idx * 32 + lane_idx;
                    const uint32_t pull_token_idx = cute::min(sf_idx / kNumSFUint32, kNumPullTokens - 1);
                    const uint32_t sf_col_idx = sf_idx % kNumSFUint32;
                    const uint32_t rank_idx = get_stored_value(stored_rank_idx, pull_token_idx);
                    const uint32_t token_idx = get_stored_value(src_token_idx, pull_token_idx);
                    const uint32_t pool_token_idx = get_stored_value(stored_pool_token_idx, pull_token_idx);
                    pulled_sf[sf_batch_idx] = 0u;
                    sf_dst_idx[sf_batch_idx] = ~0ull;
                    if (sf_idx < num_current_pull_tokens * kNumSFUint32) {
                        const auto remote_sf_ptr = sym_buffer.map(
                            buffer.input_sf_buffer.get_data_buffer(token_idx).template get_base_ptr<uint32_t>(), rank_idx);
                        const uint32_t ring_block_idx = (pool_token_idx / BLOCK_M) % kNumRingBlocks;
                        const uint32_t sf_ring_token_idx = ring_block_idx * SF_BLOCK_M +
                            transform_sf_token_idx_in_block(pool_token_idx % BLOCK_M);
                        pulled_sf[sf_batch_idx] = remote_sf_ptr[sf_col_idx];
                        sf_dst_idx[sf_batch_idx] = static_cast<uint64_t>(sf_col_idx) * kNumSFRingTokens + sf_ring_token_idx;
                    }
                }
                #pragma unroll
                for (uint32_t sf_batch_idx = 0; sf_batch_idx < kNumSFIters; ++ sf_batch_idx) {
                    if (sf_dst_idx[sf_batch_idx] != ~0ull)
                        __stcg(local_sf_ptr + sf_dst_idx[sf_batch_idx], pulled_sf[sf_batch_idx]);
                }
            }
            __syncwarp();

            // Keep single-token metadata and its last store in the same elected block.
            if constexpr (kNumPullTokens == 1) {
                if (cute::elect_one_sync()) {
                    *buffer.l1_topk_weights_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).template get_base_ptr<float>() = weight;
                    *workspace.get_token_src_metadata_ptr(stored_pool_token_idx) =
                        layout::inference::TokenSrcMetadata(stored_rank_idx, src_token_idx, src_topk_idx);
                    issue_pull_store(kNumChunks - 1, 0);
                }
            } else {
                if (lane_idx < num_current_pull_tokens) {
                    *buffer.l1_topk_weights_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).template get_base_ptr<float>() = weight;
                    *workspace.get_token_src_metadata_ptr(stored_pool_token_idx) =
                        layout::inference::TokenSrcMetadata(stored_rank_idx, src_token_idx, src_topk_idx);
                }
                __syncwarp();
                const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).get_base_ptr();
                #pragma unroll
                for (uint32_t pull_token_idx = 0; pull_token_idx < kNumPullTokens; ++ pull_token_idx) {
                    const auto dst_ptr = ptx::exchange(dst_base_ptr, pull_token_idx);
                    if (cute::elect_one_sync()) {
                        uint32_t batch_phase = pull_mbarrier_phase;
                        ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, batch_phase);
                        if (pull_token_idx < num_current_pull_tokens) {
                            ptx::tma_store_1d(dst_ptr,
                                pull_buffer.get_data_buffer(pull_token_idx).get_base_ptr(), kNumBytesPerPull);
                        }
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }
            }
            // Drain every elected issuer before publishing readiness.
            ptx::tma_store_wait<0>();
            __syncwarp();
            if (kNumPullTokens == 1 ? cute::elect_one_sync() : lane_idx < num_current_pull_tokens) {
                // The last valid token also accounts for the block's padding
                ptx::red_add_rel(workspace.get_l1_full_count_ptr((stored_pool_token_idx / BLOCK_M) % kNumRingBlocks),
                    stored_is_last_token_in_block ? BLOCK_M - (stored_pool_token_idx % BLOCK_M) : 1u);
            }
            __syncwarp();
            pull_mbarrier_phase ^= kNumChunks & 1u;
            num_pull_tokens = 0;
            }
        };

        if (sm_idx < kActiveDispatchSMs)
        for (uint32_t token_idx = sm_idx * kNumDispatchWarps + warp_idx; ; token_idx += kNumGlobalWarps) {
            // Advance expert until within the range
            int old_expert_idx = current_expert_idx;
            while (token_idx >= expert_end_idx) {
                if (++ current_expert_idx >= kNumExpertsPerRank)
                    break;

                // Update pool block offset for the new expert
                expert_pool_block_offset += math::ceil_div(expert_end_idx - expert_start_idx, BLOCK_M);

                // Move start and end to the next expert
                expert_start_idx = expert_end_idx;
                expert_end_idx += scheduler.get_num_tokens(current_expert_idx);
            }

            // Finish all tokens
            if (current_expert_idx >= kNumExpertsPerRank) {
                if (num_pull_tokens > 0)
                    batched_pull();
                break;
            }

            // Load per-rank counts when expert changes
            if (old_expert_idx != current_expert_idx) {
                old_expert_idx = current_expert_idx;
                phys_expert_idx = scheduler.get_expert_id(current_expert_idx);
                expert_block_m = scheduler.get_expert_block_m(current_expert_idx);
                // A rank's slot may land after its contribution to the sum; acquire its arrival word
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    uint64_t value = 0;
                    while (j < kNumRanks and ((value = ptx::ld_acq_sys(workspace.get_expert_recv_count_ptr(j, phys_expert_idx))) >> 32) != 1);
                    stored_rank_count[i] = static_cast<uint32_t>(value);
                }
                __syncwarp();
            }

            // Round-robin rank selection via iterative min-peeling
            uint32_t current_rank_in_expert_idx;
            uint32_t remaining[kNumRanksPerLane];
            #pragma unroll
            for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                remaining[i] = stored_rank_count[i];
            uint32_t offset = 0;
            uint32_t token_idx_in_expert = token_idx - expert_start_idx;
            uint32_t slot_idx = token_idx_in_expert;
            uint32_t token_idx_in_rank;
            while (true) {
                // Compute active count and min across all ranks
                // NOTES: reduce within each lane first, then warp-reduce once
                uint32_t num_actives_in_lane = 0;
                uint32_t min_in_lane = 0xffffffff;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    num_actives_in_lane += remaining[i] > 0;
                    if (remaining[i] > 0)
                        min_in_lane = cute::min(min_in_lane, remaining[i]);
                }
                const uint32_t num_active_ranks = __reduce_add_sync(0xffffffff, num_actives_in_lane);
                const uint32_t length = __reduce_min_sync(0xffffffff, min_in_lane);

                // Hit in the current round
                const uint32_t num_round_tokens = length * num_active_ranks;
                if (slot_idx < num_round_tokens) {
                    const uint32_t slot_idx_in_round = slot_idx % num_active_ranks;
                    uint32_t num_seen_ranks = 0;
                    current_rank_in_expert_idx = 0;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                        const uint32_t mask = __ballot_sync(0xffffffff, remaining[i] > 0);
                        const uint32_t num_active_lanes = __popc(mask);
                        if (slot_idx_in_round >= num_seen_ranks and slot_idx_in_round < num_seen_ranks + num_active_lanes)
                            current_rank_in_expert_idx = i * 32 + __fns(mask, 0, slot_idx_in_round - num_seen_ranks + 1);
                        num_seen_ranks += num_active_lanes;
                    }
                    token_idx_in_rank = offset + (slot_idx / num_active_ranks);
                    break;
                }

                // Move into the next round
                slot_idx -= num_round_tokens;
                offset += length;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                    remaining[i] -= cute::min(remaining[i], length);
            }

            // Keep one token descriptor per lane; flush the batch once every stage slot is claimed
            if (kNumPullTokens == 1 or lane_idx == num_pull_tokens) {
                stored_rank_idx = current_rank_in_expert_idx;
                // Source slots are published independently of the counts.
                uint32_t source;
                while ((source = ptx::ld_volatile(workspace.get_src_token_topk_idx_ptr(
                    phys_expert_idx, current_rank_in_expert_idx, token_idx_in_rank))) == 0);
                stored_src_token_topk_idx = source - 1;
                const uint32_t expert_m_block_idx = token_idx_in_expert / expert_block_m;
                const uint32_t token_idx_in_block = token_idx_in_expert % expert_block_m;
                stored_pool_token_idx = (expert_pool_block_offset + expert_m_block_idx) * BLOCK_M + token_idx_in_block;
                // The expert may end before the block is full
                stored_is_last_token_in_block = token_idx_in_block + 1 == expert_block_m or
                                                token_idx + 1 == expert_end_idx;
            }
            if constexpr (kNumPullTokens == 1) {
                batched_pull();
            } else {
                __syncwarp();
                if (++ num_pull_tokens == kNumPullTokens)
                    batched_pull();
            }
        }

        // Clean workspace for the next usage, and also do cumulative stats
        // NOTES: it is overlapped with combine reduction epilogue
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        DG_STATIC_ASSERT(kNumSMs > 1, "Invalid SM count");
        if (sm_idx == 0) {
            // SM 0: clear expert send count and schedule task counters
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads)
                *workspace.get_expert_send_count_ptr(i) = 0;
            if (warp_idx == 0 and cute::elect_one_sync()) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumDeviceLocalityDomains; ++ i) {
                    workspace.get_l1_task_count_ptr()[i] = workspace.get_l2_task_count_ptr()[i] = 0;
                    workspace.get_shared_l1_task_count_ptr()[i] = workspace.get_shared_l2_task_count_ptr()[i] = 0;
                }
            }
            __syncwarp();
            for (uint32_t i = thread_idx; i < workspace.num_shared_l2_pool_blocks; i += kNumDispatchThreads)
                *workspace.get_shared_l2_full_count_ptr(i) = 0;
            __syncwarp();
        } else {
            // Other SMs: clean blocks (walk LPT-sorted slots -> physical expert IDs)
            for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1) {
                const uint32_t cleanup_phys_expert_idx = scheduler.get_expert_id(i);
                // Expert token count (cached at fetch time) before clearing
                const auto num_recv_tokens = scheduler.get_num_tokens(i);
                const auto num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);

                // Compute expert pool block offset
                expert_pool_block_offset = scheduler.get_pool_block_offset(i);

                // Wait read count ready
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

                // Clean expert token count, and add cumulative results
                DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Not enough dispatch warps");
                if (warp_idx == 0) {
                    *workspace.get_expert_recv_count_sum_ptr(cleanup_phys_expert_idx) = 0;
                } else if (warp_idx == 1) {
                    if (cute::elect_one_sync() and cumulative_local_expert_recv_stats != nullptr)
                        ptx::red_add(cumulative_local_expert_recv_stats + cleanup_phys_expert_idx, static_cast<int>(num_recv_tokens));
                    __syncwarp();
                }


                // Clean L1 and L2 full stuffs and ring buffer counts
                for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads) {
                    *workspace.get_l1_full_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l1_empty_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l2_full_mask_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l2_empty_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                }
                __syncwarp();
            }
            // Clear used source slots and counts across dispatch warps
            for (uint32_t pair_idx = (sm_idx - 1) * kNumDispatchWarps + warp_idx;
                 pair_idx < kNumExperts; pair_idx += (kNumSMs - 1) * kNumDispatchWarps) {
                const auto count_ptr = workspace.get_expert_recv_count_ptr(pair_idx % kNumRanks, pair_idx / kNumRanks);
                // Empty experts skip the pull-side arrival wait
                uint64_t count;
                while (((count = ptx::ld_volatile(count_ptr)) >> 32) != 1);
                const uint32_t num_source_tokens = static_cast<uint32_t>(count);
                for (uint32_t source_idx = lane_idx; source_idx < num_source_tokens; source_idx += 32)
                    *workspace.get_src_token_topk_idx_ptr(pair_idx / kNumRanks, pair_idx % kNumRanks, source_idx) = 0;
                __syncwarp();
                *count_ptr = 0;
            }
        }

        // Wait for all ranks to finish cleaning
        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads,
                             kDispatchGridSyncIndex, kAfterWorkspaceCleanBarrierTag>(
            workspace, sym_buffer, sm_idx, thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
            /* Before the NVLink barrier, there is a grid sync */ true,
            /* At the end of kernel does not need to sync */ false
        );
}

} // namespace deep_gemm::detail
