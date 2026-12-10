#pragma once
static __device__ __forceinline__ void weave_ep8_s1_1x4_bm128(
    const int32_t* __restrict__ s_ids_tile,
    int32_t expert_id,
    const uint8_t* __restrict__ a_base,
    const uint8_t* __restrict__ b_base,
    const float* __restrict__ a_scale_base,
    const float* __restrict__ b_scale_base,
    uint8_t* __restrict__ quant_out_base,
    float* __restrict__ quant_scale_base,
    unsigned row_offset,
    unsigned valid_rows,
    unsigned tile_n,
    unsigned num_tokens,
    unsigned route_rows,
    unsigned N,
    unsigned K,
    unsigned char* arena)
{
    asm volatile("" ::: "memory");
    unsigned tid = threadIdx.x & 255u;
    asm volatile("" : "+v"(tid));
    WeaveLdsU8* const lds = weave_lds_ptr(arena);

    const unsigned wave_idx = tid >> 6u;
    const unsigned lane = tid & 63u;
    const unsigned m_lane = lane & 15u;
    const unsigned k_grp = lane >> 4u;

    constexpr unsigned kStageBytes = 8192u;  // 128 * 64 B
    constexpr unsigned kSaBaseOff  = 16384u; // 2 * 512 B = 1024 B
    constexpr unsigned kTokOff     = 17408u; // 128 * 4 B = 512 B (total 17,920 B!)

    WeaveLdsU32* lds_tok = reinterpret_cast<WeaveLdsU32*>(lds + kTokOff);
    if (tid < 128u) {
        lds_tok[tid] = (tid < valid_rows)
            ? (static_cast<uint32_t>(weave_as1_arr(s_ids_tile)[tid]) & 0xffffffu)
            : num_tokens;
    }
    weave_4wave_lds_barrier_65440(arena);

    const unsigned num_k128 = __builtin_amdgcn_readfirstlane(K >> 7u);
    const unsigned num_k64  = __builtin_amdgcn_readfirstlane(K >> 6u);
    const unsigned n_blocks = __builtin_amdgcn_readfirstlane(N >> 7u);
    const unsigned exp_u    = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(expert_id));
    const uint32_t nk_bytes = __builtin_amdgcn_readfirstlane(N * K);
    const uint8_t* b_gate_exp = b_base + static_cast<uint64_t>(exp_u) * (static_cast<uint64_t>(nk_bytes) * 2ull);

    const uint64_t expert_bs_stride = static_cast<uint64_t>(n_blocks) * 2ull * num_k128;
    const float* bs_gate_ptr = b_scale_base + static_cast<uint64_t>(exp_u) * expert_bs_stride
        + static_cast<uint64_t>(tile_n) * num_k128;
    const uint32_t bs_up_stride = __builtin_amdgcn_readfirstlane(n_blocks * num_k128);
    WeaveAgprConstAs4* bs_gate_s = weave_agpr_make_as4_f32(bs_gate_ptr);

    const uint32_t a_limit  = __builtin_amdgcn_readfirstlane(num_tokens * K);
    const uint32_t sa_limit = __builtin_amdgcn_readfirstlane(num_tokens * num_k128 * 4u);
    const uint32_t b_limit  = __builtin_amdgcn_readfirstlane(nk_bytes * 2u);
    const WeaveEp8ABuf a_rsrc  = weave_ep8_make_abuf(a_base, a_limit);
    const WeaveEp8ABuf sa_rsrc = weave_ep8_make_abuf(a_scale_base, sa_limit);
    const WeaveEp8BBuf b_rsrc  = weave_ep8_make_bbuf(b_gate_exp, b_limit);

    const unsigned a_r64 = tid >> 2u;
    const unsigned a_c16 = tid & 3u;
    uint32_t a_voff[2];
    #pragma unroll
    for (unsigned ap = 0u; ap < 2u; ++ap) {
        const unsigned r = ap * 64u + a_r64;
        const uint32_t tok = lds_tok[r];
        a_voff[ap] = ((r < valid_rows) && (tok < num_tokens)) ? (tok * K + a_c16 * 16u) : a_limit;
    }
    const bool sa_active = (tid < 128u);
    const uint32_t tok_sa = sa_active ? lds_tok[tid] : num_tokens;
    const uint32_t sa_voff = (sa_active && (tid < valid_rows) && (tok_sa < num_tokens))
        ? (tok_sa * num_k128 * 4u) : sa_limit;

    const uint32_t b_nstride = __builtin_amdgcn_readfirstlane(num_k64 * 1024u);
    const uint32_t b_voff0 = ((tile_n * 8u + wave_idx * 2u) * num_k64 * 64u + lane) * 16u;

    WeaveAgprAcc4 gate_acc[8][2];
    WeaveAgprAcc4 up_acc[8][2];
    #pragma unroll
    for (unsigned mx = 0u; mx < 8u; ++mx) {
        weave_agpr_acc_zero(gate_acc[mx][0]); weave_agpr_acc_zero(gate_acc[mx][1]);
        weave_agpr_acc_zero(up_acc[mx][0]);   weave_agpr_acc_zero(up_acc[mx][1]);
    }

    // Prologue: k64 = 0
    {
        const WeaveAgprI64x2 a0 = weave_ep8_ld_i64x2(a_rsrc, a_voff[0], 0u);
        const WeaveAgprI64x2 a1 = weave_ep8_ld_i64x2(a_rsrc, a_voff[1], 0u);
        const float sa0 = weave_ep8_ld_f32(sa_rsrc, sa_voff, 0u);
        const unsigned r0 = a_r64, r1 = 64u + a_r64;
        weave_ep8_lds_st_i64x2(lds + r0 * 64u + (a_c16 ^ ((r0 >> 1u) & 3u)) * 16u, a0);
        weave_ep8_lds_st_i64x2(lds + r1 * 64u + (a_c16 ^ ((r1 >> 1u) & 3u)) * 16u, a1);
        if (sa_active) reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff)[tid] = sa0;
    }
    WeaveAgprI64x2 bg_cur[2], bu_cur[2];
    bg_cur[0] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, 0u);
    bg_cur[1] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, b_nstride);
    bu_cur[0] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, nk_bytes);
    bu_cur[1] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, nk_bytes + b_nstride);
    float sb_g_cur = bs_gate_s[0];
    float sb_u_cur = bs_gate_s[bs_up_stride];
    weave_4wave_lds_barrier_65440(arena);

    #pragma clang loop unroll(disable)
    for (unsigned k64 = 0u; k64 + 1u < num_k64; ++k64) {
        const unsigned nxt_k64 = k64 + 1u;
        const uint32_t ak_off = nxt_k64 * 64u;
        const uint32_t bk_off = nxt_k64 * 1024u;
        const bool need_next_scale = ((nxt_k64 & 1u) == 0u);
        const unsigned nxt_k128 = nxt_k64 >> 1u;

        const WeaveLdsU8* lds_a_cur = lds + (k64 & 1u) * kStageBytes;
        const WeaveLdsF32* lds_sa_cur = reinterpret_cast<const WeaveLdsF32*>(
            lds + kSaBaseOff + ((k64 >> 1u) & 1u) * 512u);
        WeaveLdsU8* lds_a_nxt = lds + (nxt_k64 & 1u) * kStageBytes;

        // Staggered full prefetch: issue A_next + Bu_next BEFORE Gate (512 cycles flight),
        // then reload Bg_cur IN-PLACE right after Gate (256+ cycles flight, saves 16 VGPRs -> 0 spills!)
        const WeaveAgprI64x2 a_n0 = weave_ep8_ld_i64x2(a_rsrc, a_voff[0], ak_off);
        const WeaveAgprI64x2 a_n1 = weave_ep8_ld_i64x2(a_rsrc, a_voff[1], ak_off);
        const WeaveAgprI64x2 bu_n0 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, nk_bytes + bk_off);
        const WeaveAgprI64x2 bu_n1 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, nk_bytes + bk_off + b_nstride);
        float sa_nxt = 0.0f, sb_g_nxt = sb_g_cur, sb_u_nxt = sb_u_cur;
        if (need_next_scale) {
            sa_nxt = weave_ep8_ld_f32(sa_rsrc, sa_voff, nxt_k128 * 4u);
            sb_g_nxt = bs_gate_s[nxt_k128];
            sb_u_nxt = bs_gate_s[bs_up_stride + nxt_k128];
        }

        {
            WeaveAgprF32x4 t0a, t1a, t0b, t1b;
            float sab_a = 0.0f, sab_b = 0.0f;
            #pragma unroll
            for (unsigned m2 = 0u; m2 < 8u; m2 += 2u) {
                {
                    const unsigned rm = m2 * 16u + m_lane;
                    const WeaveAgprI64x2 av = weave_ep8_lds_ld_i64x2(
                        lds_a_cur + rm * 64u + (k_grp ^ ((rm >> 1u) & 3u)) * 16u);
                    sab_a = lds_sa_cur[rm] * sb_g_cur;
                    weave_mfma_f8_z(t0a, bg_cur[0][0], av[0]);
                    weave_mfma_f8_z(t1a, bg_cur[1][0], av[0]);
                    weave_mfma_f8_a(t0a, bg_cur[0][1], av[1]);
                    weave_mfma_f8_a(t1a, bg_cur[1][1], av[1]);
                    if (m2 > 0u) {
                        weave_agpr_prom_acc4(gate_acc[m2 - 1u][0], t0b, sab_b);
                        weave_agpr_prom_acc4(gate_acc[m2 - 1u][1], t1b, sab_b);
                    }
                }
                {
                    const unsigned rm = (m2 + 1u) * 16u + m_lane;
                    const WeaveAgprI64x2 av = weave_ep8_lds_ld_i64x2(
                        lds_a_cur + rm * 64u + (k_grp ^ ((rm >> 1u) & 3u)) * 16u);
                    sab_b = lds_sa_cur[rm] * sb_g_cur;
                    weave_mfma_f8_z(t0b, bg_cur[0][0], av[0]);
                    weave_mfma_f8_z(t1b, bg_cur[1][0], av[0]);
                    weave_mfma_f8_a(t0b, bg_cur[0][1], av[1]);
                    weave_mfma_f8_a(t1b, bg_cur[1][1], av[1]);
                    weave_agpr_prom_acc4(gate_acc[m2][0], t0a, sab_a);
                    weave_agpr_prom_acc4(gate_acc[m2][1], t1a, sab_a);
                }
            }
            asm volatile("" : "+v"(bg_cur[0]), "+v"(bg_cur[1]));
            bg_cur[0] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk_off);
            bg_cur[1] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk_off + b_nstride);

            #pragma unroll
            for (unsigned m2 = 0u; m2 < 8u; m2 += 2u) {
                {
                    const unsigned rm = m2 * 16u + m_lane;
                    const WeaveAgprI64x2 av = weave_ep8_lds_ld_i64x2(
                        lds_a_cur + rm * 64u + (k_grp ^ ((rm >> 1u) & 3u)) * 16u);
                    sab_a = lds_sa_cur[rm] * sb_u_cur;
                    weave_mfma_f8_z(t0a, bu_cur[0][0], av[0]);
                    weave_mfma_f8_z(t1a, bu_cur[1][0], av[0]);
                    weave_mfma_f8_a(t0a, bu_cur[0][1], av[1]);
                    weave_mfma_f8_a(t1a, bu_cur[1][1], av[1]);
                    if (m2 == 0u) {
                        weave_agpr_prom_acc4(gate_acc[7][0], t0b, sab_b);
                        weave_agpr_prom_acc4(gate_acc[7][1], t1b, sab_b);
                    } else {
                        weave_agpr_prom_acc4(up_acc[m2 - 1u][0], t0b, sab_b);
                        weave_agpr_prom_acc4(up_acc[m2 - 1u][1], t1b, sab_b);
                    }
                }
                {
                    const unsigned rm = (m2 + 1u) * 16u + m_lane;
                    const WeaveAgprI64x2 av = weave_ep8_lds_ld_i64x2(
                        lds_a_cur + rm * 64u + (k_grp ^ ((rm >> 1u) & 3u)) * 16u);
                    sab_b = lds_sa_cur[rm] * sb_u_cur;
                    weave_mfma_f8_z(t0b, bu_cur[0][0], av[0]);
                    weave_mfma_f8_z(t1b, bu_cur[1][0], av[0]);
                    weave_mfma_f8_a(t0b, bu_cur[0][1], av[1]);
                    weave_mfma_f8_a(t1b, bu_cur[1][1], av[1]);
                    weave_agpr_prom_acc4(up_acc[m2][0], t0a, sab_a);
                    weave_agpr_prom_acc4(up_acc[m2][1], t1a, sab_a);
                }
            }
            weave_agpr_prom_acc4(up_acc[7][0], t0b, sab_b);
            weave_agpr_prom_acc4(up_acc[7][1], t1b, sab_b);
        }

        bu_cur[0] = bu_n0; bu_cur[1] = bu_n1;
        const unsigned r0 = a_r64, r1 = 64u + a_r64;
        weave_ep8_lds_st_i64x2(lds_a_nxt + r0 * 64u + (a_c16 ^ ((r0 >> 1u) & 3u)) * 16u, a_n0);
        weave_ep8_lds_st_i64x2(lds_a_nxt + r1 * 64u + (a_c16 ^ ((r1 >> 1u) & 3u)) * 16u, a_n1);
        if (need_next_scale) {
            if (sa_active) {
                reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff + (nxt_k128 & 1u) * 512u)[tid] = sa_nxt;
            }
            sb_g_cur = sb_g_nxt;
            sb_u_cur = sb_u_nxt;
        }
        weave_4wave_lds_barrier_65440(arena);
    }

    // Final K=64 step: k64 = num_k64 - 1
    {
        const unsigned last_k64 = num_k64 - 1u;
        const WeaveLdsU8* lds_a_cur = lds + (last_k64 & 1u) * kStageBytes;
        const WeaveLdsF32* lds_sa_cur = reinterpret_cast<const WeaveLdsF32*>(
            lds + kSaBaseOff + ((last_k64 >> 1u) & 1u) * 512u);
        WeaveAgprF32x4 t0a, t1a, t0b, t1b;
        float sab_a = 0.0f, sab_b = 0.0f;
        #pragma unroll
        for (unsigned m2 = 0u; m2 < 8u; m2 += 2u) {
            {
                const unsigned rm = m2 * 16u + m_lane;
                const WeaveAgprI64x2 av = weave_ep8_lds_ld_i64x2(
                    lds_a_cur + rm * 64u + (k_grp ^ ((rm >> 1u) & 3u)) * 16u);
                sab_a = lds_sa_cur[rm] * sb_g_cur;
                weave_mfma_f8_z(t0a, bg_cur[0][0], av[0]);
                weave_mfma_f8_z(t1a, bg_cur[1][0], av[0]);
                weave_mfma_f8_a(t0a, bg_cur[0][1], av[1]);
                weave_mfma_f8_a(t1a, bg_cur[1][1], av[1]);
                if (m2 > 0u) {
                    weave_agpr_prom_acc4(gate_acc[m2 - 1u][0], t0b, sab_b);
                    weave_agpr_prom_acc4(gate_acc[m2 - 1u][1], t1b, sab_b);
                }
            }
            {
                const unsigned rm = (m2 + 1u) * 16u + m_lane;
                const WeaveAgprI64x2 av = weave_ep8_lds_ld_i64x2(
                    lds_a_cur + rm * 64u + (k_grp ^ ((rm >> 1u) & 3u)) * 16u);
                sab_b = lds_sa_cur[rm] * sb_g_cur;
                weave_mfma_f8_z(t0b, bg_cur[0][0], av[0]);
                weave_mfma_f8_z(t1b, bg_cur[1][0], av[0]);
                weave_mfma_f8_a(t0b, bg_cur[0][1], av[1]);
                weave_mfma_f8_a(t1b, bg_cur[1][1], av[1]);
                weave_agpr_prom_acc4(gate_acc[m2][0], t0a, sab_a);
                weave_agpr_prom_acc4(gate_acc[m2][1], t1a, sab_a);
            }
        }
        #pragma unroll
        for (unsigned m2 = 0u; m2 < 8u; m2 += 2u) {
            {
                const unsigned rm = m2 * 16u + m_lane;
                const WeaveAgprI64x2 av = weave_ep8_lds_ld_i64x2(
                    lds_a_cur + rm * 64u + (k_grp ^ ((rm >> 1u) & 3u)) * 16u);
                sab_a = lds_sa_cur[rm] * sb_u_cur;
                weave_mfma_f8_z(t0a, bu_cur[0][0], av[0]);
                weave_mfma_f8_z(t1a, bu_cur[1][0], av[0]);
                weave_mfma_f8_a(t0a, bu_cur[0][1], av[1]);
                weave_mfma_f8_a(t1a, bu_cur[1][1], av[1]);
                if (m2 == 0u) {
                    weave_agpr_prom_acc4(gate_acc[7][0], t0b, sab_b);
                    weave_agpr_prom_acc4(gate_acc[7][1], t1b, sab_b);
                } else {
                    weave_agpr_prom_acc4(up_acc[m2 - 1u][0], t0b, sab_b);
                    weave_agpr_prom_acc4(up_acc[m2 - 1u][1], t1b, sab_b);
                }
            }
            {
                const unsigned rm = (m2 + 1u) * 16u + m_lane;
                const WeaveAgprI64x2 av = weave_ep8_lds_ld_i64x2(
                    lds_a_cur + rm * 64u + (k_grp ^ ((rm >> 1u) & 3u)) * 16u);
                sab_b = lds_sa_cur[rm] * sb_u_cur;
                weave_mfma_f8_z(t0b, bu_cur[0][0], av[0]);
                weave_mfma_f8_z(t1b, bu_cur[1][0], av[0]);
                weave_mfma_f8_a(t0b, bu_cur[0][1], av[1]);
                weave_mfma_f8_a(t1b, bu_cur[1][1], av[1]);
                weave_agpr_prom_acc4(up_acc[m2][0], t0a, sab_a);
                weave_agpr_prom_acc4(up_acc[m2][1], t1a, sab_a);
            }
        }
        weave_agpr_prom_acc4(up_acc[7][0], t0b, sab_b);
        weave_agpr_prom_acc4(up_acc[7][1], t1b, sab_b);
    }
    weave_4wave_lds_barrier_65440(arena);

    // 2-pass epilogue in lds[0..16383] (leaves lds_tok at 17408 intact!)
    WeaveLdsU16* lds_q = reinterpret_cast<WeaveLdsU16*>(lds);
    const unsigned q_row = tid >> 4u;
    const unsigned q_lane = tid & 15u;
    auto run_ep_s1 = [&]<unsigned kEp>() {
        #pragma unroll
        for (unsigned m_i = 0u; m_i < 4u; ++m_i) {
            constexpr unsigned kMxBase = kEp * 4u;
            const unsigned mx = kMxBase + m_i;
            const unsigned lds_r = m_i * 16u + m_lane;
            #pragma unroll
            for (unsigned nx = 0u; nx < 2u; ++nx) {
                const unsigned col = (wave_idx * 2u + nx) * 16u + k_grp * 4u;
                const uint32_t p0 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                    weave_bk64_silu(gate_acc[mx][nx].lo[0]) * up_acc[mx][nx].lo[0])) |
                    (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                    weave_bk64_silu(gate_acc[mx][nx].lo[1]) * up_acc[mx][nx].lo[1])) << 16u);
                const uint32_t p1 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                    weave_bk64_silu(gate_acc[mx][nx].hi[0]) * up_acc[mx][nx].hi[0])) |
                    (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                    weave_bk64_silu(gate_acc[mx][nx].hi[1]) * up_acc[mx][nx].hi[1])) << 16u);
                *reinterpret_cast<WeaveLdsU2*>(lds_q + lds_r * 128u + col) = make_uint2(p0, p1);
            }
        }
        weave_4wave_lds_barrier_65440(arena);

        #pragma clang loop unroll(disable)
        for (unsigned r0 = 0u; r0 < 64u; r0 += 16u) {
            const unsigned lds_r = r0 + q_row;
            const unsigned r = kEp * 64u + lds_r;
            const unsigned dense_row = row_offset + r;
            const bool valid = (r < valid_rows) && (dense_row < route_rows) && (lds_tok[r] < num_tokens);
            uint4 raw = make_uint4(0, 0, 0, 0);
            if (valid) raw = *reinterpret_cast<const WeaveLdsU4*>(lds_q + lds_r * 128u + q_lane * 8u);
            weave_ep8_quant_bf16x8_store(raw, valid, q_lane, static_cast<uint64_t>(dense_row) * n_blocks + tile_n, quant_out_base, quant_scale_base);
        }
        weave_4wave_lds_barrier_65440(arena);
    };
    run_ep_s1.template operator()<0u>();
    run_ep_s1.template operator()<1u>();
    asm volatile("" ::: "memory");
}

// ============================================================================
// 4. STAGE 2 BN=64 (BM=16, 32, 64): 3-Stage (K=384) / 2-Stage (K=256) Pipeline
// ============================================================================
