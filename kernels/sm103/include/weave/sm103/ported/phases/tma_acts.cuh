#pragma once

#include <type_traits>
#include <weave/sm103/ported/impls/kernel_config.cuh>

namespace deep_gemm::detail {

template <typename Config>
__device__ __forceinline__ void tma_load_acts(
    auto& scheduler, const auto& workspace, auto& shared_storage,
    const layout::inference::MegaMoEPartialActMaps& partial_act_maps,
    const cute::TmaDescriptor& tensor_map_l1_acts, const cute::TmaDescriptor& tensor_map_l2_acts,
    const cute::TmaDescriptor& tensor_map_shared_l1_acts, const cute::TmaDescriptor& tensor_map_shared_l2_acts,
    const cute::TmaDescriptor& tensor_map_l1_acts_sf, const cute::TmaDescriptor& tensor_map_l2_acts_sf,
    const cute::TmaDescriptor& tensor_map_shared_l1_acts_sf, const cute::TmaDescriptor& tensor_map_shared_l2_acts_sf,
    const bool& is_leader_cta, uint32_t& stage_idx, uint32_t& phase, auto& advance_pipeline) {
    using SharedStorage = std::remove_reference_t<decltype(shared_storage)>;
    using task_info_t = typename Config::task_info_t;
    using a_dtype_t = typename Config::a_dtype_t;
    static constexpr uint32_t BLOCK_M = Config::BLOCK_M, BLOCK_N = Config::BLOCK_N;
    static constexpr uint32_t BLOCK_K = Config::BLOCK_K, SF_BLOCK_M = Config::SF_BLOCK_M;
    static constexpr uint32_t kNumRingBlocks = Config::kNumRingBlocks;
    static constexpr uint32_t SHARED_L2_SHAPE_K = Config::SHARED_L2_SHAPE_K;
    static constexpr uint32_t L1_SHAPE_N = Config::L1_SHAPE_N;
    constexpr uint32_t LOAD_BLOCK_M = BLOCK_M / 2, kSwizzleAMode = 128;
    using L2KBlockDependency = mega_moe::inference::L2KBlockDependency<L1_SHAPE_N, BLOCK_N, BLOCK_K>;
        // GEMM TMA load warp for tokens with SFA
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            const auto num_tma_rows = task_info.get_umma_aligned_valid_m() / 2;
            auto tensor_map_a_ptr = task_info.block_phase == mega_moe::inference::BlockPhase::Linear1 ? &tensor_map_l1_acts :
                                    task_info.block_phase == mega_moe::inference::BlockPhase::Linear2 ? &tensor_map_l2_acts :
                                    task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_acts :
                                  /*task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts;
            if (num_tma_rows < LOAD_BLOCK_M)
                tensor_map_a_ptr = &partial_act_maps.maps[static_cast<uint32_t>(task_info.block_phase) - 1]
                    [num_tma_rows / layout::inference::MegaMoEPartialActMaps::kRowStep - 1];
            const auto tensor_map_sfa_ptr = task_info.block_phase == mega_moe::inference::BlockPhase::Linear1 ? &tensor_map_l1_acts_sf :
                                            task_info.block_phase == mega_moe::inference::BlockPhase::Linear2 ? &tensor_map_l2_acts_sf :
                                            task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_acts_sf :
                                          /*task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts_sf;
            const auto num_k_blocks = math::ceil_div(task_info.shape_k, BLOCK_K);

            // Compute pool block offset for this expert
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            const uint32_t block_idx = task_info.is_shared() ? pool_block_idx : ring_block_idx;

            // Wait the entire token arrival
            if (task_info.block_phase == mega_moe::inference::BlockPhase::Linear1) {
                const auto ptr = workspace.get_l1_full_count_ptr(block_idx);
                const auto num_expected_tokens = BLOCK_M * (pool_block_idx / kNumRingBlocks + 1);
                while (ptx::ld_acq(ptr) != num_expected_tokens);
                ptx::fence_async_global();
            } else if (task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear2) {
                const auto ptr = workspace.get_shared_l2_full_count_ptr(block_idx);
                const auto num_expected_blocks = (SHARED_L2_SHAPE_K / BLOCK_N) * 2;
                while (ptx::ld_acq(ptr) != num_expected_blocks);
                ptx::fence_async_global();
            }

            L2KBlockDependency l2_k_block_dependency(workspace.get_l2_full_mask_ptr(ring_block_idx), pool_block_idx / kNumRingBlocks);
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                if (task_info.block_phase == mega_moe::inference::BlockPhase::Linear2)
                    l2_k_block_dependency.wait(k_block_idx);

                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // Compute token offsets from block index
                uint32_t m_idx = block_idx * BLOCK_M;
                uint32_t k_idx = k_block_idx * BLOCK_K;
                const uint32_t sfa_m_idx = block_idx * SF_BLOCK_M;
                uint32_t sfa_k_idx = k_block_idx * (BLOCK_K / 128);

                // Add 2 CTA offsets for non-leader CTA
                if (not is_leader_cta)
                    m_idx += num_tma_rows;

                // TMA copy tokens and SFA, then arrive at full barrier
                // Every M block's activations are reused across all N clusters of L1 and L2 (#162 ca17027)
                if (cute::elect_one_sync()) {
                    constexpr uint64_t kActsCacheHint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_LAST);
                    tma::copy<BLOCK_K, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t, false, kActsCacheHint>(
                        tensor_map_a_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_a[stage_idx], k_idx, m_idx, 2);
                    tma::copy<SF_BLOCK_M, 1, 0>(
                        tensor_map_sfa_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfa[stage_idx], sfa_m_idx, sfa_k_idx, 2);
                    if (is_leader_cta) {
                        shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                            2 * (num_tma_rows * BLOCK_K * sizeof(a_dtype_t) + sizeof(SharedStorage::smem_sfa[0])));
                    } else {
                        shared_storage.full_barriers[stage_idx].arrive(0u);
                    }
                }
                __syncwarp();
            }
        }
}

} // namespace deep_gemm::detail
