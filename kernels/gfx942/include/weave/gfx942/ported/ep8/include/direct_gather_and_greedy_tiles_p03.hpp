#pragma once
#ifndef WEAVE_PLAN_HOST_ONLY
template <typename DispatchEnv, typename Ov1Ext>
__device__ __forceinline__ bool v983_route_plan_parallel_80cta(
    const DispatchEnv& env, const Ov1Ext& o, void* arena) {
    const auto& e = env.base;
    const auto& ck = env.ck;
    const unsigned cta = blockIdx.x;
    const unsigned tid = threadIdx.x;
    if (tid >= 256u) return true;

    const unsigned local_experts = (e.world > 0u) ? (e.n_experts / e.world) : 0u;
    const bool fp16 = (e.flags & 2u) != 0u;
    const unsigned region_bytes = V809_META_HEADER + e.capacity * V809_META_STRIDE;

    auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
    auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
    auto* counts = reinterpret_cast<unsigned*>(e.expert_counts);
    auto* offsets = reinterpret_cast<unsigned*>(ck.ck_m64_offsets);
    auto* stage1_ids = WEAVE_STAGE1_GATHER_IDS(env);
    auto* stage2_ids = reinterpret_cast<int*>(ck.ck_m64_sorted_ids);
    auto* route_id = reinterpret_cast<unsigned*>(o.row_route_id);
    auto* route_weight = reinterpret_cast<float*>(o.stage2_weights);
    auto* bucket_rows = reinterpret_cast<unsigned*>(o.bucket_route_rows);
    auto* source_rows = reinterpret_cast<unsigned*>(e.source_bucket_rows);

    auto* plan = reinterpret_cast<WeaveTilePlanTable*>(ck.ck_a);
    auto* descs = reinterpret_cast<WeaveMTileDesc*>(reinterpret_cast<char*>(ck.ck_a) + 64);
    auto* g_hist = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(ck.ck_a) + 49152); // [1024]
    auto* g_curs = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(ck.ck_a) + 53248); // [1024]
    auto* g_stat = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(ck.ck_a) + 57344); // [16]

    WeaveLdsU8* lds = reinterpret_cast<WeaveLdsU8*>(reinterpret_cast<uintptr_t>(g_v1262_phase_arena));
    (void)arena;
    WeaveLdsU32* lds_hist = reinterpret_cast<WeaveLdsU32*>(lds); // 0..4095
    WeaveLdsU32* fail_lds = reinterpret_cast<WeaveLdsU32*>(lds + 65484u);

    // ------------------------------------------------------------------------
    // Step 1: CTA 0 validates meta_ready, loads source_rows, zeroes g_hist/g_stat
    // ------------------------------------------------------------------------
    if (cta == 0u) {
        if (e.world == 0u || e.world > 16u || local_experts == 0u || local_experts > 64u) {
            if (tid == 0u) {
                weave_error(reinterpret_cast<unsigned*>(e.error), 123u);
                __hip_atomic_store(pf + 5u, 2u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                // Fail-fast: release comm waves 4..7 (they wait on pf[1]) so the
                // kernel exits promptly instead of spinning the full wait budget.
                __hip_atomic_store(pf + 1u, 2u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            return false;
        }
        if (tid == 0u) *fail_lds = 0u;
        weave_4wave_barrier_65440();

        const auto* recv_progress = reinterpret_cast<const V809SourceProgress*>(
            reinterpret_cast<const unsigned char*>(
                reinterpret_cast<const uint64_t*>(e.peer_progress_table)[e.rank]) -
            static_cast<uint64_t>(e.rank) * sizeof(V809SourceProgress));
        if (tid < e.world) {
            const unsigned src = tid;
            const unsigned long long started = weave_clock();
            const unsigned* meta_p = reinterpret_cast<const unsigned*>(&recv_progress[src].meta_ready);
            unsigned spins = 0u;
            while (__hip_atomic_load(meta_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != V809_PROGRESS_MAGIC) {
                if ((spins & 63u) == 0u && (weave_clock() - started >= WEAVE_EP8_READY_TIMEOUT_TICKS)) {
                    if (tid == 0u) v983_store_system(reinterpret_cast<unsigned*>(trace + 31u), 8u);
                    weave_error(reinterpret_cast<unsigned*>(e.error), 120u);
                    *fail_lds = 1u;
                    break;
                }
                if (spins < 256u) {
                    asm volatile("s_nop 0\n" ::: "memory");
                } else {
                    __builtin_amdgcn_s_sleep(1);
                }
                ++spins;
            }
        }
        __syncwarp();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        weave_4wave_barrier_65440();

        if (*fail_lds == 0u && tid < e.world) {
            const unsigned src = tid;
            const unsigned char* region = reinterpret_cast<const unsigned char*>(e.recv_meta) +
                                          static_cast<uint64_t>(src) * region_bytes;
            const unsigned n = static_cast<unsigned>(*reinterpret_cast<const uint64_t*>(region));
            if (n > e.capacity) {
                source_rows[src] = 0u;
                weave_error(reinterpret_cast<unsigned*>(e.error), 121u);
                *fail_lds = 1u;
            } else {
                source_rows[src] = n;
            }
        }
        for (unsigned i = tid; i < e.world * local_experts; i += 256u) g_hist[i] = 0u;
        if (tid < 8u) g_stat[tid] = 0u;
        weave_4wave_barrier_65440();

        if (tid == 0u) {
            // The agent-scope release store below publishes source_rows/g_hist/g_stat.
            const unsigned s1 = (*fail_lds != 0u) ? 2u : 1u;
            __hip_atomic_store(pf + 5u, s1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            // Fail-fast: on Step-1 failure also publish pf[1]=2 so comm waves 4..7
            // (and the final combine gate) exit immediately instead of spinning the
            // full v983_wait_ge budget (~400 ms) waiting for a plan that never comes.
            if (s1 == 2u) __hip_atomic_store(pf + 1u, 2u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }

    // ------------------------------------------------------------------------
    // Step 2: All 80 CTAs (20,480 threads) scan recv_meta -> CTA LDS hist -> g_hist
    // ------------------------------------------------------------------------
    if (weave_rp_wait_val_4wave(pf + 5u, reinterpret_cast<unsigned*>(e.error), 211u) != 1u)
        return false;

    const unsigned n_bins = e.world * local_experts;
    for (unsigned i = tid; i < n_bins; i += 256u) lds_hist[i] = 0u;
    if (tid == 0u) *fail_lds = 0u;
    weave_4wave_barrier_65440();

    const unsigned gtid = cta * 256u + tid;
    constexpr unsigned kGridThreads = 80u * 256u;

    for (unsigned src = 0u; src < e.world; ++src) {
        const unsigned n = source_rows[src];
        const unsigned char* region = reinterpret_cast<const unsigned char*>(e.recv_meta) +
                                      static_cast<uint64_t>(src) * region_bytes;
        for (unsigned slot = gtid; slot < n; slot += kGridThreads) {
            const auto* m = reinterpret_cast<const V809Meta*>(
                region + V809_META_HEADER + static_cast<uint64_t>(slot) * V809_META_STRIDE);
            if (m->nexp > e.topk || m->nexp > V809_MAX_TOPK) {
                weave_error(reinterpret_cast<unsigned*>(e.error), 122u);
                *fail_lds = 1u;
                continue;
            }
            for (unsigned k = 0u; k < m->nexp; ++k) {
                const unsigned lid = m->lid[k];
                if (lid >= local_experts) {
                    weave_error(reinterpret_cast<unsigned*>(e.error), 123u);
                    *fail_lds = 1u;
                } else {
                    __hip_atomic_fetch_add(lds_hist + (src * local_experts + lid), 1u,
                                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
                }
            }
        }
    }
    weave_4wave_barrier_65440();

    if (*fail_lds != 0u && tid == 0u) {
        __hip_atomic_fetch_or(g_stat + 3u, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    for (unsigned i = tid; i < n_bins; i += 256u) {
        const unsigned v = lds_hist[i];
        if (v != 0u) {
            __hip_atomic_fetch_add(g_hist + i, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    weave_4wave_barrier_65440();

    volatile WeaveBk64LocalU32* sh_last = reinterpret_cast<volatile WeaveBk64LocalU32*>(
        lds + 65476u);
    if (tid == 0u) {
        // acq_rel RMW below publishes this CTA's g_hist adds.
        *sh_last = (__hip_atomic_fetch_add(g_stat + 0u, 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT) + 1u == 80u) ? 1u : 0u;
    }
    weave_4wave_barrier_65440();

    // ------------------------------------------------------------------------
    // Step 3: Last CTA builds WeaveTilePlanTable, WeaveMTileDesc[], g_curs[], padding
    // ------------------------------------------------------------------------
    if (*sh_last != 0u) {
        WeaveLdsU32* plan_counts = reinterpret_cast<WeaveLdsU32*>(lds + 16384u); // [64]
        WeaveLdsU32* plan_padded = reinterpret_cast<WeaveLdsU32*>(lds + 16640u); // [64]
        WeaveLdsU32* plan_tiles  = reinterpret_cast<WeaveLdsU32*>(lds + 16896u); // [64][5]
        if (tid == 0u) *fail_lds = g_stat[3];
        weave_4wave_barrier_65440();

        if (*fail_lds == 0u) {
            WeaveLdsU32* exp_tiles     = reinterpret_cast<WeaveLdsU32*>(lds + 18176u); // [64]
            WeaveLdsU32* exp_dom       = reinterpret_cast<WeaveLdsU32*>(lds + 18432u); // [64]
            WeaveLdsU32* exp_write_cur = reinterpret_cast<WeaveLdsU32*>(lds + 18688u); // [64]
            WeaveLdsU32* use_cap64_lds = reinterpret_cast<WeaveLdsU32*>(lds + 18944u); // [1]
            // Wave 0 covers all local_experts <= 64 in one pass; 6-step warp shuffle gives
            // total_padded_rows with ZERO extra barriers and ZERO serial loops!
            if (tid < 64u) {
                uint32_t c = 0u, q = 0u, pad = 0u;
                if (tid < local_experts) {
                    for (unsigned src = 0u; src < e.world; ++src)
                        c += g_hist[src * local_experts + tid];
                    counts[tid] = c;
                    plan_counts[tid] = c;
                    q = (c + 15u) >> 4u;
#if WEAVE_BM_TIER_MODE == 0
                    pad = (q == 0u) ? 0u : (((q + 3u) >> 2u) << 6u);
#else
                    pad = q << 4u;
#endif
                    plan_padded[tid] = pad;
                }
                uint32_t wsum = pad;
                wsum += __shfl_xor(wsum, 32, 64);
                wsum += __shfl_xor(wsum, 16, 64);
                wsum += __shfl_xor(wsum, 8, 64);
                wsum += __shfl_xor(wsum, 4, 64);
                wsum += __shfl_xor(wsum, 2, 64);
                wsum += __shfl_xor(wsum, 1, 64);
#if WEAVE_BM_TIER_MODE == 2
                const bool cap64_w0 = (wsum < 2560u);
#else
                const bool cap64_w0 = false;
#endif
                if (tid == 0u) *use_cap64_lds = cap64_w0 ? 1u : 0u;
                if (tid < local_experts) {
                    uint32_t t5[5];
                    if (cap64_w0) weave_compute_expert_tile_counts_cap64(q, t5);
                    else          weave_compute_expert_tile_counts(q, t5);
                    uint32_t nt = 0u;
                    #pragma unroll
                    for (unsigned b = 0u; b < 5u; ++b) {
                        plan_tiles[tid * 5u + b] = t5[b];
                        nt += t5[b];
                    }
                    exp_tiles[tid] = nt;
                }
            }
            weave_4wave_barrier_65440();
            const bool cap64_mode = (*use_cap64_lds != 0u);

            for (unsigned lid = tid; lid < local_experts; lid += 256u) {
                uint32_t row_base = 0u;
                for (unsigned prev = 0u; prev < lid; ++prev)
                    row_base += plan_padded[prev];
                offsets[lid] = row_base;
                for (unsigned src = 0u; src < e.world; ++src) {
                    uint32_t src_prefix = 0u;
                    for (unsigned prev_src = 0u; prev_src < src; ++prev_src)
                        src_prefix += g_hist[prev_src * local_experts + lid];
                    g_curs[src * local_experts + lid] = row_base + src_prefix;
                }
            }
            for (unsigned b = tid; b < 5u; b += 256u) {
                uint32_t bucket_total = 0u;
                for (unsigned lid = 0u; lid < local_experts; ++lid)
                    bucket_total += plan_tiles[lid * 5u + b];
                plan->num_tiles[b] = bucket_total;
            }
            weave_4wave_barrier_65440();

            auto* xp = reinterpret_cast<WeaveXcdPlan*>(
                reinterpret_cast<char*>(ck.ck_a) + WEAVE_XCD_PLAN_OFFSET);
            if (tid == 0u) {
                uint32_t total_tokens = 0u, run = 0u;
                for (unsigned lid = 0u; lid < local_experts; ++lid) {
                    total_tokens += plan_counts[lid];
                    run += plan_padded[lid];
                }
                offsets[local_experts] = run;
                plan->bucket_offset[0] = 0u;
                for (unsigned b = 1u; b < 5u; ++b)
                    plan->bucket_offset[b] = plan->bucket_offset[b - 1u] + plan->num_tiles[b - 1u];
                plan->total_m_tiles = plan->bucket_offset[4] + plan->num_tiles[4];
                plan->total_padded_rows = run;
                plan->pad_gather_slot = e.world * e.capacity;
                plan->total_valid_rows = total_tokens;

                if (run > ck.ck_route_rows || plan->total_m_tiles > WEAVE_MAX_M_TILES) {
                    weave_error(reinterpret_cast<unsigned*>(e.error), 124u);
                    *fail_lds = 1u;
                }
                auto* max_id = reinterpret_cast<int*>(ck.ck_max_token_id);
                max_id[0] = static_cast<int>(run);
                for (unsigned lid = 0u; lid <= local_experts; ++lid)
                    max_id[1u + lid] = static_cast<int>(offsets[lid]);
                reinterpret_cast<unsigned*>(e.num_valid_ids)[0] = run;
                reinterpret_cast<unsigned*>(e.num_valid_ids)[1] = total_tokens;
                reinterpret_cast<unsigned*>(e.sort_stats)[0] = total_tokens;
                reinterpret_cast<unsigned*>(e.sort_stats)[1] = run;
                trace[10] = 0ull;
                trace[11] = 0ull;
                trace[12] = 0ull;

                // Fast XCD planner:
                // - Small/medium S (<2560 rows): num_dom=1 (5 scalar writes, 0 mt_order overhead, exact base LPT order).
                // - Large S (>=2560 rows) or huge weights (H>=6144 && >48 tiles): 4-XCD expert-grouped
                //   pinning with 2-tier heavy-experts-first layout in O(2*E_local) (<4 us).
                if (*fail_lds == 0u) {
#if defined(WEAVE_LOCALITY_DOMAINS) && (WEAVE_LOCALITY_DOMAINS == 1)
                    const unsigned num_dom = 1u;
#else
                    const unsigned num_dom = ((run >= 2560u) ||
                                              (ck.ck_hidden >= 6144u && plan->total_m_tiles > 48u)) ? 4u : 1u;
#endif
                    xp->num_domains = static_cast<uint16_t>(num_dom);
                    xp->s1_cur[0] = 0u;
                    xp->s2_cur[0] = 0u;
                    if (num_dom == 1u) {
                        xp->xcd_mt_begin[0] = 0u;
                        xp->xcd_mt_begin[1] = static_cast<uint16_t>(plan->total_m_tiles);
                    } else {
                        for (unsigned q = 1u; q < 4u; ++q) {
                            xp->s1_cur[q] = 0u;
                            xp->s2_cur[q] = 0u;
                        }
                        uint32_t dom_load[4]   = {0u, 0u, 0u, 0u};
                        uint32_t dom_hi_cnt[4] = {0u, 0u, 0u, 0u};
                        uint32_t dom_lo_cnt[4] = {0u, 0u, 0u, 0u};
                        for (unsigned lid = 0u; lid < local_experts; ++lid) {
                            const uint32_t rows_w = plan_padded[lid];
                            if (rows_w > 0u) {
                                unsigned best_q = 0u;
                                if (dom_load[1] < dom_load[best_q]) best_q = 1u;
                                if (dom_load[2] < dom_load[best_q]) best_q = 2u;
                                if (dom_load[3] < dom_load[best_q]) best_q = 3u;
                                exp_dom[lid] = best_q;
                                dom_load[best_q] += rows_w;
                                const uint32_t nt = exp_tiles[lid];
                                if (rows_w >= 128u) dom_hi_cnt[best_q] += nt;
                                else                dom_lo_cnt[best_q] += nt;
                            } else {
                                exp_dom[lid] = 0xffu;
                            }
                        }
                        uint32_t dom_hi_cur[4], dom_lo_cur[4];
                        uint32_t acc = 0u;
                        for (unsigned q = 0u; q < 4u; ++q) {
                            xp->xcd_mt_begin[q] = static_cast<uint16_t>(acc);
                            dom_hi_cur[q] = acc;
                            acc += dom_hi_cnt[q];
                            dom_lo_cur[q] = acc;
                            acc += dom_lo_cnt[q];
                        }
                        xp->xcd_mt_begin[4] = static_cast<uint16_t>(acc);
                        for (unsigned lid = 0u; lid < local_experts; ++lid) {
                            const unsigned q = exp_dom[lid];
                            if (q < 4u) {
                                const uint32_t nt = exp_tiles[lid];
                                if (plan_padded[lid] >= 128u) {
                                    exp_write_cur[lid] = dom_hi_cur[q];
                                    dom_hi_cur[q] += nt;
                                } else {
                                    exp_write_cur[lid] = dom_lo_cur[q];
                                    dom_lo_cur[q] += nt;
                                }
                            }
                        }
                    }
                }
            }
            weave_4wave_barrier_65440();

            if (*fail_lds == 0u) {
                const bool emit_mt_order = (xp->num_domains > 1u);
                for (unsigned lid = tid; lid < local_experts; lid += 256u) {
                    WeaveGreedyTilePlan p = weave_greedy_plan_init(plan_counts[lid]);
                    uint32_t cur_row = offsets[lid];
                    uint32_t previous_bucket = 5u, local_bucket_index = 0u;
                    uint32_t exp_ord_cur = emit_mt_order ? exp_write_cur[lid] : 0u;
                    uint32_t valid_rows = 0u, bm = 0u;
                    while ((bm = (cap64_mode ? weave_greedy_next_tile_cap64(p, valid_rows)
                                             : weave_greedy_next_tile(p, valid_rows))) != 0u) {
                        const unsigned b = static_cast<unsigned>(weave_bm_to_bucket(bm));
                        if (b != previous_bucket) {
                            previous_bucket = b;
                            local_bucket_index = 0u;
                        }
                        uint32_t expert_prefix = 0u;
                        for (unsigned prev = 0u; prev < lid; ++prev)
                            expert_prefix += plan_tiles[prev * 5u + b];
                        const uint32_t out_idx = plan->bucket_offset[b] + expert_prefix + local_bucket_index;
                        ++local_bucket_index;
                        WeaveMTileDesc d{};
                        d.expert_id = lid;
                        d.row_start = cur_row;
                        d.bm = static_cast<uint16_t>(bm);
                        d.valid_rows = static_cast<uint16_t>(valid_rows);
                        d.tile_idx = out_idx;
                        descs[out_idx] = d;
                        if (emit_mt_order) {
                            xp->mt_order[exp_ord_cur++] = static_cast<uint16_t>(out_idx);
                        }
#if WEAVE_BM_TIER_MODE == 0
                        cur_row += 64u;
#else
                        cur_row += ((valid_rows + 15u) & ~15u);
#endif
                    }
                }
                const unsigned pad_gather = plan->pad_gather_slot;
                const unsigned padded_rows = plan->total_padded_rows;
                for (unsigned lid = tid; lid < local_experts; lid += 256u) {
                    const unsigned begin = offsets[lid], end = offsets[lid + 1u];
                    for (unsigned r = begin + plan_counts[lid]; r < end; ++r) {
                        stage1_ids[r] = static_cast<int>(pad_gather);
                        stage2_ids[r] = static_cast<int>(padded_rows);
                        route_id[r] = 0xffffffffu;
                        route_weight[r] = 0.0f;
                    }
                }
            }
            weave_4wave_barrier_65440();
        }
        if (tid == 0u) {
            // The agent-scope release store below publishes the plan/descs/ids.
            const unsigned s3 = (*fail_lds != 0u) ? 2u : 1u;
            __hip_atomic_store(pf + 6u, s3, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            // Fail-fast: mirror Step-1 so a Step-3 plan failure also releases the
            // comm waves promptly via pf[1]=2.
            if (s3 == 2u) __hip_atomic_store(pf + 1u, 2u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }

    // ------------------------------------------------------------------------
    // Step 4: All 80 CTAs (20,480 threads) scatter routes in parallel!
    // ------------------------------------------------------------------------
    if (weave_rp_wait_val_4wave(pf + 6u, reinterpret_cast<unsigned*>(e.error), 211u) != 1u)
        return false;

    const unsigned padded_rows = plan->total_padded_rows;
    if (tid == 0u) *fail_lds = 0u;
    weave_4wave_barrier_65440();

    for (unsigned src = 0u; src < e.world; ++src) {
        const unsigned n = source_rows[src];
        const unsigned char* region = reinterpret_cast<const unsigned char*>(e.recv_meta) +
                                      static_cast<uint64_t>(src) * region_bytes;
        for (unsigned slot = gtid; slot < n; slot += kGridThreads) {
            const auto* m = reinterpret_cast<const V809Meta*>(
                region + V809_META_HEADER + static_cast<uint64_t>(slot) * V809_META_STRIDE);
            const unsigned nexp = m->nexp;
            const unsigned max_k = (nexp <= e.topk && nexp <= V809_MAX_TOPK) ? nexp : 0u;
            for (unsigned k = 0u; k < max_k; ++k) {
                const unsigned lid = m->lid[k];
                if (lid >= local_experts) continue;
                const unsigned row = __hip_atomic_fetch_add(
                    g_curs + src * local_experts + lid, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (row >= padded_rows) {
                    weave_error(reinterpret_cast<unsigned*>(e.error), 125u);
                    *fail_lds = 1u;
                    continue;
                }
                const unsigned phys_slot = src * e.capacity + slot;
                stage1_ids[row] = static_cast<int>(phys_slot);
                stage2_ids[row] = static_cast<int>(row);
                route_id[row] = (src * (e.capacity + 1u) + slot) | (k << 24u);
                route_weight[row] = weave_weight_value(m->wbits[k], fp16);
                bucket_rows[(src * e.capacity + slot) * e.topk + k] = row;
            }
        }
    }
    weave_4wave_barrier_65440();

    if (*fail_lds != 0u && tid == 0u) {
        __hip_atomic_fetch_or(g_stat + 3u, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    if (tid == 0u) {
        // acq_rel RMW below publishes the scattered ids/weights.
        if (__hip_atomic_fetch_add(g_stat + 2u, 1u, __ATOMIC_ACQ_REL,
                                   __HIP_MEMORY_SCOPE_AGENT) + 1u == 80u) {
            const unsigned err = __hip_atomic_load(g_stat + 3u, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(pf + 1u, (err != 0u) ? 2u : 1u,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }

    return weave_rp_wait_val_4wave(pf + 1u, reinterpret_cast<unsigned*>(e.error), 211u) == 1u;
}

#endif  // WEAVE_PLAN_HOST_ONLY
