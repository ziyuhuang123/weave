#pragma once

// SM90 MegaMoE semantic stage: barrier-free interleave XOR-K (mode 5), epw (mode 4) and fallback task loops.
// Moved verbatim out of SM90MegaMoECoreRunner::run; the compile-time
// constants it reads are re-declared from the same expressions so the
// emitted SASS is unchanged.
template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_advance_dyn_ring, typename T_dispatch_interleaved_l1, typename T_dispatch_interleaved_l2_direct_tile, typename T_dyn_free_barriers, typename T_dyn_phase, typename T_dyn_ready_barriers, typename T_dyn_slot, typename T_l1_cursor_ptr, typename T_lane_idx, typename T_role_id, typename T_smem_expert_cache, typename T_total_vtasks, typename T_wave0_direct_l1>
__device__ __forceinline__ void weave_sm90_interleave_mode5_loop(
    T_advance_dyn_ring& advance_dyn_ring, T_dispatch_interleaved_l1& dispatch_interleaved_l1, T_dispatch_interleaved_l2_direct_tile& dispatch_interleaved_l2_direct_tile, T_dyn_free_barriers& dyn_free_barriers, T_dyn_phase& dyn_phase, T_dyn_ready_barriers& dyn_ready_barriers, T_dyn_slot& dyn_slot, T_l1_cursor_ptr& l1_cursor_ptr, T_lane_idx& lane_idx, T_role_id& role_id, T_smem_expert_cache& smem_expert_cache, T_total_vtasks& total_vtasks, T_wave0_direct_l1& wave0_direct_l1) {
    constexpr uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks;
    constexpr uint32_t kNumExpertWaves =
        math::constexpr_ceil_div(kNumExpertsPerRank, kNumExpertsPerWave);
            while (true) {
                uint32_t tag = 0xffffffffu;
                if (role_id == 1) {
                    dyn_free_barriers[dyn_slot]->wait(dyn_phase ^ 1u);
                    if (lane_idx == 0) {
                        const uint32_t vtask = wave0_direct_l1 + ptx::atomic_add(l1_cursor_ptr, 1u);
                        if (vtask < total_vtasks) {
                            uint32_t w_lo = 0u, w_hi = kNumExpertWaves;
                            while (w_hi - w_lo > 1u) {
                                const uint32_t w_mid = (w_lo + w_hi) >> 1;
                                const uint32_t e_mid = w_mid * kNumExpertsPerWave;
                                const uint32_t v_mid =
                                    smem_expert_cache->l1_tile_prefix[e_mid] +
                                    smem_expert_cache->l2_tile_prefix[e_mid];
                                if (v_mid <= vtask) w_lo = w_mid;
                                else w_hi = w_mid;
                            }
                            const uint32_t e_lo = w_lo * kNumExpertsPerWave;
                            const uint32_t e_hi = cute::min(kNumExpertsPerRank, e_lo + kNumExpertsPerWave);
                            const uint32_t v_base =
                                smem_expert_cache->l1_tile_prefix[e_lo] +
                                smem_expert_cache->l2_tile_prefix[e_lo];
                            const uint32_t in_wave = vtask - v_base;
                            const uint32_t w_l1 =
                                smem_expert_cache->l1_tile_prefix[e_hi] -
                                smem_expert_cache->l1_tile_prefix[e_lo];
                            if (in_wave < w_l1) {
                                tag = smem_expert_cache->l1_tile_prefix[e_lo] + in_wave;
                            } else {
                                tag = 0x80000000u | (smem_expert_cache->l2_tile_prefix[e_lo] + (in_wave - w_l1));
                            }
                        } else {
                            tag = 0xffffffffu;
                        }
                        ptx::st_shared(smem_expert_cache->dyn_tile_ring + dyn_slot, tag);
                        dyn_ready_barriers[dyn_slot]->arrive();
                    }
                    tag = __shfl_sync(0xffffffff, tag, 0);
                } else {
                    dyn_ready_barriers[dyn_slot]->wait(dyn_phase);
                    tag = ptx::ld_shared(smem_expert_cache->dyn_tile_ring + dyn_slot);
                    if (lane_idx == 0)
                        dyn_free_barriers[dyn_slot]->arrive();
                }
                advance_dyn_ring();
                if (tag == 0xffffffffu)
                    break;
                if ((tag & 0x80000000u) == 0u) {
                    dispatch_interleaved_l1(tag);
                } else {
                    dispatch_interleaved_l2_direct_tile(tag & 0x7fffffffu);
                }
            }
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_advance_dyn_ring, typename T_dispatch_interleaved_l1, typename T_dispatch_interleaved_l2, typename T_dyn_free_barriers, typename T_dyn_phase, typename T_dyn_ready_barriers, typename T_dyn_slot, typename T_interleave_ready_mb_queue, typename T_kL2BlockNs, typename T_l1_cursor_ptr, typename T_lane_idx, typename T_role_id, typename T_smem_expert_cache, typename T_total_vtasks, typename T_wave0_direct_l1>
__device__ __forceinline__ void weave_sm90_interleave_mode4_loop(
    T_advance_dyn_ring& advance_dyn_ring, T_dispatch_interleaved_l1& dispatch_interleaved_l1, T_dispatch_interleaved_l2& dispatch_interleaved_l2, T_dyn_free_barriers& dyn_free_barriers, T_dyn_phase& dyn_phase, T_dyn_ready_barriers& dyn_ready_barriers, T_dyn_slot& dyn_slot, T_interleave_ready_mb_queue& interleave_ready_mb_queue, T_kL2BlockNs& kL2BlockNs, T_l1_cursor_ptr& l1_cursor_ptr, T_lane_idx& lane_idx, T_role_id& role_id, T_smem_expert_cache& smem_expert_cache, T_total_vtasks& total_vtasks, T_wave0_direct_l1& wave0_direct_l1) {
    constexpr uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks;
    constexpr uint32_t kNumExpertWaves =
        math::constexpr_ceil_div(kNumExpertsPerRank, kNumExpertsPerWave);
            while (true) {
                uint32_t tag = 0xffffffffu;
                uint32_t packed_aux = 0u;
                if (role_id == 1) {
                    dyn_free_barriers[dyn_slot]->wait(dyn_phase ^ 1u);
                    if (lane_idx == 0) {
                        const uint32_t vtask = wave0_direct_l1 + ptx::atomic_add(l1_cursor_ptr, 1u);
                        if (vtask < total_vtasks) {
                            uint32_t w_lo = 0u, w_hi = kNumExpertWaves;
                            while (w_hi - w_lo > 1u) {
                                const uint32_t w_mid = (w_lo + w_hi) >> 1;
                                const uint32_t e_mid = w_mid * kNumExpertsPerWave;
                                const uint32_t v_mid =
                                    smem_expert_cache->l1_tile_prefix[e_mid] +
                                    smem_expert_cache->l2_tile_prefix[e_mid];
                                if (v_mid <= vtask) w_lo = w_mid;
                                else w_hi = w_mid;
                            }
                            const uint32_t e_lo = w_lo * kNumExpertsPerWave;
                            const uint32_t e_hi = cute::min(kNumExpertsPerRank, e_lo + kNumExpertsPerWave);
                            const uint32_t v_base =
                                smem_expert_cache->l1_tile_prefix[e_lo] +
                                smem_expert_cache->l2_tile_prefix[e_lo];
                            const uint32_t in_wave = vtask - v_base;
                            const uint32_t w_l1 =
                                smem_expert_cache->l1_tile_prefix[e_hi] -
                                smem_expert_cache->l1_tile_prefix[e_lo];
                            if (in_wave < w_l1) {
                                tag = smem_expert_cache->l1_tile_prefix[e_lo] + in_wave;
                            } else {
                                const uint32_t in_wave_l2 = in_wave - w_l1;
                                const uint32_t wave_mb_base = smem_expert_cache->pool_block_offset[e_lo];
                                const uint32_t r_mb = wave_mb_base + (in_wave_l2 / kL2BlockNs);
                                do {
                                    packed_aux = ptx::ld_acq(interleave_ready_mb_queue + r_mb);
                                } while (packed_aux == 0u);
                                tag = 0x80000000u | in_wave_l2;
                            }
                        } else {
                            tag = 0xffffffffu;
                        }
                        ptx::st_shared(smem_expert_cache->dyn_tile_ring + dyn_slot, tag);
                        ptx::st_shared(smem_expert_cache->dyn_aux_ring + dyn_slot, packed_aux);
                        dyn_ready_barriers[dyn_slot]->arrive();
                    }
                    tag = __shfl_sync(0xffffffff, tag, 0);
                    packed_aux = __shfl_sync(0xffffffff, packed_aux, 0);
                } else {
                    dyn_ready_barriers[dyn_slot]->wait(dyn_phase);
                    tag = ptx::ld_shared(smem_expert_cache->dyn_tile_ring + dyn_slot);
                    packed_aux = ptx::ld_shared(smem_expert_cache->dyn_aux_ring + dyn_slot);
                    if (lane_idx == 0)
                        dyn_free_barriers[dyn_slot]->arrive();
                }
                advance_dyn_ring();
                if (tag == 0xffffffffu)
                    break;
                if ((tag & 0x80000000u) == 0u) {
                    dispatch_interleaved_l1(tag);
                } else {
                    dispatch_interleaved_l2(tag & 0x7fffffffu, packed_aux);
                }
            }
}

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS, typename T_advance_dyn_ring, typename T_dispatch_interleaved_l1, typename T_dispatch_interleaved_l2, typename T_dyn_free_barriers, typename T_dyn_phase, typename T_dyn_ready_barriers, typename T_dyn_slot, typename T_interleave_ready_mb_queue, typename T_kL2BlockNs, typename T_l1_cursor_ptr, typename T_l2_cursor_ptr, typename T_lane_idx, typename T_ready_l2_avail_ptr, typename T_role_id, typename T_sm_idx, typename T_smem_expert_cache, typename T_total_l1_tiles, typename T_total_l2_tiles>
__device__ __forceinline__ void weave_sm90_interleave_fallback_loop(
    T_advance_dyn_ring& advance_dyn_ring, T_dispatch_interleaved_l1& dispatch_interleaved_l1, T_dispatch_interleaved_l2& dispatch_interleaved_l2, T_dyn_free_barriers& dyn_free_barriers, T_dyn_phase& dyn_phase, T_dyn_ready_barriers& dyn_ready_barriers, T_dyn_slot& dyn_slot, T_interleave_ready_mb_queue& interleave_ready_mb_queue, T_kL2BlockNs& kL2BlockNs, T_l1_cursor_ptr& l1_cursor_ptr, T_l2_cursor_ptr& l2_cursor_ptr, T_lane_idx& lane_idx, T_ready_l2_avail_ptr& ready_l2_avail_ptr, T_role_id& role_id, T_sm_idx& sm_idx, T_smem_expert_cache& smem_expert_cache, T_total_l1_tiles& total_l1_tiles, T_total_l2_tiles& total_l2_tiles) {
#if defined(SM90_MOE_INTERLEAVE_L1_L2) && (SM90_MOE_INTERLEAVE_L1_L2 > 0)
    constexpr int kWeaveSm90InterleaveMode = SM90_MOE_INTERLEAVE_L1_L2;
#elif WEAVE_L2_KBLOCK_DEP
    // Mode 5 is the 64-bit XOR L2KBlockDependency schedule with a tight
    // 1 L2 <-> 1 L1 alternating wave order.
    constexpr int kWeaveSm90InterleaveMode = 5;
#else
    constexpr int kWeaveSm90InterleaveMode = 0;
#endif
        if (sm_idx < total_l1_tiles) {
            dispatch_interleaved_l1(sm_idx);
        }

        while (true) {
            uint32_t tag = 0xffffffffu;
            uint32_t packed_aux = 0u;
            if (role_id == 1) {
                dyn_free_barriers[dyn_slot]->wait(dyn_phase ^ 1u);
                if (lane_idx == 0) {
                    auto try_claim_ready_l2 = [&]() -> bool {
                        uint32_t cur_l2 = ptx::ld_volatile(l2_cursor_ptr);
                        const uint32_t avail_l2 = ptx::ld_acq(ready_l2_avail_ptr);
                        while (cur_l2 < avail_l2) {
                            const uint32_t old = atomicCAS(l2_cursor_ptr, cur_l2, cur_l2 + 1u);
                            if (old == cur_l2) {
                                tag = 0x80000000u | cur_l2;
                                return true;
                            }
                            cur_l2 = old;
                        }
                        return false;
                    };
                    auto try_claim_l1 = [&]() -> bool {
                        if (total_l1_tiles <= kNumSMs)
                            return false;
                        if (kNumSMs + ptx::ld_volatile(l1_cursor_ptr) >= total_l1_tiles)
                            return false;
                        const uint32_t my_l1 = kNumSMs + ptx::atomic_add(l1_cursor_ptr, 1u);
                        if (my_l1 < total_l1_tiles) {
                            tag = my_l1;
                            return true;
                        }
                        return false;
                    };

                    constexpr bool kBalancedSplit = (kWeaveSm90InterleaveMode == 2 or kWeaveSm90InterleaveMode == 3);
                    const bool prefer_l2 = kBalancedSplit ? ((sm_idx & 1u) == 0u) : true;
                    bool claimed = false;
                    if (prefer_l2) {
                        claimed = try_claim_ready_l2();
                        if (not claimed) claimed = try_claim_l1();
                    } else {
                        claimed = try_claim_l1();
                        if (not claimed) claimed = try_claim_ready_l2();
                    }

                    if (not claimed) {
                        // All L1 tiles have now been claimed across the grid; claim remaining L2 tile via atomicAdd!
                        const uint32_t my_l2 = ptx::atomic_add(l2_cursor_ptr, 1u);
                        if (my_l2 < total_l2_tiles) {
                            tag = 0x80000000u | my_l2;
                        } else {
                            tag = 0xffffffffu;
                        }
                    }

                    if (tag != 0xffffffffu and (tag & 0x80000000u) != 0u) {
                        const uint32_t r_mb = (tag & 0x7fffffffu) / kL2BlockNs;
                        do {
                            packed_aux = ptx::ld_acq(interleave_ready_mb_queue + r_mb);
                        } while (packed_aux == 0u);
                    }
                    ptx::st_shared(smem_expert_cache->dyn_tile_ring + dyn_slot, tag);
                    ptx::st_shared(smem_expert_cache->dyn_aux_ring + dyn_slot, packed_aux);
                    dyn_ready_barriers[dyn_slot]->arrive();
                }
                tag = __shfl_sync(0xffffffff, tag, 0);
                packed_aux = __shfl_sync(0xffffffff, packed_aux, 0);
            } else {
                dyn_ready_barriers[dyn_slot]->wait(dyn_phase);
                tag = ptx::ld_shared(smem_expert_cache->dyn_tile_ring + dyn_slot);
                packed_aux = ptx::ld_shared(smem_expert_cache->dyn_aux_ring + dyn_slot);
                if (lane_idx == 0)
                    dyn_free_barriers[dyn_slot]->arrive();
            }
            advance_dyn_ring();
            if (tag == 0xffffffffu)
                break;
            if ((tag & 0x80000000u) == 0u) {
                dispatch_interleaved_l1(tag);
            } else {
                dispatch_interleaved_l2(tag & 0x7fffffffu, packed_aux);
            }
        }
}

