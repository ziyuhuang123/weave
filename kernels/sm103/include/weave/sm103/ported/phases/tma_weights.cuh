#pragma once

#include <type_traits>
#include <weave/sm103/ported/impls/kernel_config.cuh>

namespace deep_gemm::detail {

template <typename Config>
__device__ __forceinline__ void tma_load_weights(
    auto& scheduler, auto& shared_storage,
    const cute::TmaDescriptor& tensor_map_l1_weights, const cute::TmaDescriptor& tensor_map_l2_weights,
    const cute::TmaDescriptor& tensor_map_shared_l1_weights, const cute::TmaDescriptor& tensor_map_shared_l2_weights,
    const cute::TmaDescriptor& tensor_map_l1_weights_sf, const cute::TmaDescriptor& tensor_map_l2_weights_sf,
    const cute::TmaDescriptor& tensor_map_shared_l1_weights_sf, const cute::TmaDescriptor& tensor_map_shared_l2_weights_sf,
    const bool& is_leader_cta, uint32_t& stage_idx, uint32_t& phase, auto& advance_pipeline) {
    using SharedStorage = std::remove_reference_t<decltype(shared_storage)>;
    using task_info_t = typename Config::task_info_t;
    using weight_dtype_t = typename Config::weight_dtype_t;
    using shared_b_dtype_t = typename Config::shared_b_dtype_t;
    static constexpr bool kIsWeightFP8 = Config::kIsWeightFP8;
    static constexpr uint32_t BLOCK_N = Config::BLOCK_N, BLOCK_K = Config::BLOCK_K;
    constexpr uint32_t kGranK = 32, LOAD_BLOCK_N = BLOCK_N, kSwizzleBMode = 128;
        // GEMM TMA load warp for weights with SF
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            const auto tensor_map_b_ptr = task_info.block_phase == mega_moe::inference::BlockPhase::Linear1 ? &tensor_map_l1_weights :
                                          task_info.block_phase == mega_moe::inference::BlockPhase::Linear2 ? &tensor_map_l2_weights :
                                          task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_weights :
                                        /*task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_weights;
            const auto tensor_map_sfb_ptr = task_info.block_phase == mega_moe::inference::BlockPhase::Linear1 ? &tensor_map_l1_weights_sf :
                                            task_info.block_phase == mega_moe::inference::BlockPhase::Linear2 ? &tensor_map_l2_weights_sf :
                                            task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_weights_sf :
                                          /*task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_weights_sf;

            const auto shape_k = task_info.shape_k;
            const auto shape_n = task_info.shape_n;
            const auto shape_sfb_k = math::ceil_div(shape_k, kGranK * 4u);
            const auto n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            const auto num_k_blocks = math::ceil_div(shape_k, BLOCK_K);

            const uint32_t half_n = shape_n / 2, n_idx = n_block_idx * BLOCK_N, half_idx = n_idx >= half_n;
            const uint32_t half_n_idx = n_idx - half_idx * half_n, expert_idx = task_info.is_shared() ? 0 : task_info.local_expert_idx;
            constexpr uint64_t kWeightEvictLast = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_LAST);
            constexpr uint64_t kWeightEvictNormal = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL);
            const bool reuse_weights_in_l2 = not task_info.is_shared() and task_info.num_m_blocks >= 2;

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // Compute weight offset
                uint32_t k_idx = k_block_idx * BLOCK_K;
                uint32_t sfb_n_idx = n_block_idx * BLOCK_N;
                uint32_t sfb_k_idx = task_info.is_shared() ? k_block_idx * (BLOCK_K / 128) : task_info.local_expert_idx * shape_sfb_k + k_block_idx * (BLOCK_K / 128);

                // TMA copy weights with SF
                if (cute::elect_one_sync()) {
                    if (task_info.is_shared()) {
                        tma::copy_nd<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, shared_b_dtype_t, 4>(
                            tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], reinterpret_cast<shared_b_dtype_t*>(shared_storage.smem_b[stage_idx]), 2, k_idx, half_n_idx, half_idx, expert_idx);
                        tma::copy<BLOCK_N, 1, 0>(
                            tensor_map_sfb_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfb[stage_idx], sfb_n_idx, sfb_k_idx, 2);
                        if (is_leader_cta) {
                            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(sizeof(SharedStorage::smem_b[0]) * 2 + sizeof(SharedStorage::smem_sfb[0]) * 2);
                        } else {
                            shared_storage.full_barriers[stage_idx].arrive(0u);
                        }
                    } else {
                        if (reuse_weights_in_l2) {
                            tma::copy_nd<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, weight_dtype_t, 4, kWeightEvictLast>(
                                tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], 2, k_idx, half_n_idx, half_idx, expert_idx);
                            tma::copy<BLOCK_N, 1, 0, uint32_t, false, kWeightEvictLast>(
                                tensor_map_sfb_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfb[stage_idx], sfb_n_idx, sfb_k_idx, 2);
                        } else {
                            tma::copy_nd<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, weight_dtype_t, 4, kWeightEvictNormal>(
                                tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], 2, k_idx, half_n_idx, half_idx, expert_idx);
                            tma::copy<BLOCK_N, 1, 0, uint32_t, false, kWeightEvictNormal>(
                                tensor_map_sfb_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfb[stage_idx], sfb_n_idx, sfb_k_idx, 2);
                        }
                        if (is_leader_cta) {
                            constexpr uint32_t kNumWeightBytes = sizeof(SharedStorage::smem_b[0]) * 2 /
                                (kIsWeightFP8 ? 1 : 2);
                            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(kNumWeightBytes + sizeof(SharedStorage::smem_sfb[0]) * 2);
                        } else {
                            shared_storage.full_barriers[stage_idx].arrive(0u);
                        }
                    }
                }
                __syncwarp();
            }
        }
}

} // namespace deep_gemm::detail
