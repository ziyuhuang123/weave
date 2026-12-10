#pragma once
template <unsigned kBM>
static __device__ __forceinline__ void weave_ep8_s2_agpr_bn64(
    const int32_t* __restrict__ s2_ids_tile,
    int32_t expert_id,
    const uint8_t* __restrict__ a_base,
    const uint8_t* __restrict__ b_base,
    const float* __restrict__ a_scale_base,
    const float* __restrict__ b_scale_base,
    const float* __restrict__ weights_tile,
    uint16_t* __restrict__ c_out_base,
    unsigned row_offset,
    unsigned valid_rows,
    unsigned tile_n64,
    unsigned route_rows,
    unsigned N,
    unsigned K,
    unsigned char* arena)
{
    static_assert(kBM == 16u || kBM == 32u || kBM == 64u);
    asm volatile("" ::: "memory");
    unsigned tid = threadIdx.x & 255u;
    asm volatile("" : "+v"(tid));
    WeaveLdsU8* const lds = weave_lds_ptr(arena);

    const unsigned wave_idx = tid >> 6u;
    const unsigned lane = tid & 63u;
    const unsigned m_lane = lane & 15u;
    const unsigned k_grp = lane >> 4u;

    constexpr unsigned kMXDL = kBM / 16u;
    constexpr unsigned kTokOff = 16384u;

    WeaveLdsU32* lds_tok = reinterpret_cast<WeaveLdsU32*>(lds + kTokOff);
    if (tid < kBM) {
        lds_tok[tid] = (tid < valid_rows)
            ? (static_cast<uint32_t>(weave_as1_arr(s2_ids_tile)[tid]) & 0xffffffu)
            : route_rows;
    }
    weave_4wave_lds_barrier_65440(arena);

    const unsigned num_k128 = __builtin_amdgcn_readfirstlane(K >> 7u);
    const unsigned num_k64  = __builtin_amdgcn_readfirstlane(K >> 6u);
    const unsigned n_blocks128 = __builtin_amdgcn_readfirstlane(N >> 7u);
    const unsigned tile_n128 = __builtin_amdgcn_readfirstlane(tile_n64 >> 1u);
    const unsigned exp_u = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(expert_id));
    const uint64_t nk_bytes = static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
    const uint8_t* b_exp = b_base + static_cast<uint64_t>(exp_u) * nk_bytes;
    const float* bs_row = b_scale_base + (static_cast<uint64_t>(exp_u) * n_blocks128 + tile_n128) * num_k128;
    WeaveAgprConstAs4* bs_s = weave_agpr_make_as4_f32(bs_row);

    const uint32_t a_limit  = __builtin_amdgcn_readfirstlane(route_rows * K);
    const uint32_t sa_limit = __builtin_amdgcn_readfirstlane(route_rows * num_k128 * 4u);
    const uint32_t b_limit  = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(nk_bytes));
    const WeaveEp8ABuf a_rsrc  = weave_ep8_make_abuf(a_base, a_limit);
    const WeaveEp8ABuf sa_rsrc = weave_ep8_make_abuf(a_scale_base, sa_limit);
    const WeaveEp8BBuf b_rsrc  = weave_ep8_make_bbuf(b_exp, b_limit);

    const uint32_t b_voff0 = ((tile_n64 * 4u + wave_idx) * num_k64 * 64u + lane) * 16u;

    WeaveAgprAcc4 acc[kMXDL];
    uint32_t a_voff[kMXDL];
    uint32_t sa_voff[kMXDL];
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        weave_agpr_acc_zero(acc[mx]);
        const unsigned r = mx * 16u + m_lane;
        const uint32_t tok = lds_tok[r];
        const bool ok = (r < valid_rows) && (tok < route_rows);
        a_voff[mx]  = ok ? (tok * K + k_grp * 16u) : a_limit;
        sa_voff[mx] = ok ? (tok * num_k128 * 4u) : sa_limit;
    }

    auto load_half = [&](unsigned k64_idx, WeaveAgprI64x2 (&av)[kMXDL], WeaveAgprI64x2& bc) {
        const uint32_t ak = k64_idx * 64u;
        const uint32_t bk = k64_idx * 1024u;
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            av[mx] = weave_ep8_ld_i64x2(a_rsrc, a_voff[mx], ak);
        }
        bc = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk);
    };

    auto load_scales = [&](unsigned k128_idx, float (&sa)[kMXDL], float& sb) {
        const uint32_t sak = k128_idx * 4u;
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            sa[mx] = weave_ep8_ld_f32(sa_rsrc, sa_voff[mx], sak);
        }
        sb = bs_s[k128_idx];
    };

    auto mfma_half = [&](const WeaveAgprI64x2 (&av)[kMXDL], const WeaveAgprI64x2& bc,
                         const float (&sa)[kMXDL], float sb) {
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            WeaveAgprF32x4 t0;
            weave_mfma_f8_z(t0, bc[0], av[mx][0]);
            weave_mfma_f8_a(t0, bc[1], av[mx][1]);
            weave_agpr_prom_acc4(acc[mx], t0, sa[mx] * sb);
        }
    };

    auto mfma_k128 = [&](const WeaveAgprI64x2 (&av0)[kMXDL], const WeaveAgprI64x2 (&av1)[kMXDL],
                         const WeaveAgprI64x2& b0, const WeaveAgprI64x2& b1,
                         const float (&sa)[kMXDL], float sb) {
        WeaveAgprF32x4 t[kMXDL];
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            weave_mfma_f8_z(t[mx], b0[0], av0[mx][0]);
            weave_mfma_f8_a(t[mx], b0[1], av0[mx][1]);
            weave_mfma_f8_a(t[mx], b1[0], av1[mx][0]);
            weave_mfma_f8_a(t[mx], b1[1], av1[mx][1]);
        }
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            weave_agpr_prom_acc4(acc[mx], t[mx], sa[mx] * sb);
        }
    };

    if constexpr (kBM <= 32u) {
        if (num_k128 >= 3u) {
            WeaveAgprI64x2 av0_0[kMXDL], av1_0[kMXDL], b0_0, b1_0;
            WeaveAgprI64x2 av0_1[kMXDL], av1_1[kMXDL], b0_1, b1_1;
            WeaveAgprI64x2 av0_2[kMXDL], av1_2[kMXDL], b0_2, b1_2;
            float sa_0[kMXDL], sa_1[kMXDL], sa_2[kMXDL], sb_0, sb_1, sb_2;

            load_half(0u, av0_0, b0_0); load_scales(0u, sa_0, sb_0); load_half(1u, av1_0, b1_0);
            load_half(2u, av0_1, b0_1); load_scales(1u, sa_1, sb_1); load_half(3u, av1_1, b1_1);
            load_half(4u, av0_2, b0_2); load_scales(2u, sa_2, sb_2); load_half(5u, av1_2, b1_2);

            #pragma clang loop unroll(disable)
            for (unsigned kb = 0u; kb + 3u < num_k128; ++kb) {
                const unsigned nn = kb + 3u;
                mfma_k128(av0_0, av1_0, b0_0, b1_0, sa_0, sb_0);
                load_half(nn * 2u + 0u, av0_0, b0_0);
                float sa_nn[kMXDL], sb_nn;
                load_scales(nn, sa_nn, sb_nn);
                load_half(nn * 2u + 1u, av1_0, b1_0);

                #pragma unroll
                for (unsigned mx = 0u; mx < kMXDL; ++mx) {
                    const WeaveAgprI64x2 t0 = av0_0[mx]; av0_0[mx] = av0_1[mx]; av0_1[mx] = av0_2[mx]; av0_2[mx] = t0;
                    const WeaveAgprI64x2 t1 = av1_0[mx]; av1_0[mx] = av1_1[mx]; av1_1[mx] = av1_2[mx]; av1_2[mx] = t1;
                    sa_0[mx] = sa_1[mx]; sa_1[mx] = sa_2[mx]; sa_2[mx] = sa_nn[mx];
                }
                const WeaveAgprI64x2 q0 = b0_0; b0_0 = b0_1; b0_1 = b0_2; b0_2 = q0;
                const WeaveAgprI64x2 q1 = b1_0; b1_0 = b1_1; b1_1 = b1_2; b1_2 = q1;
                sb_0 = sb_1; sb_1 = sb_2; sb_2 = sb_nn;
            }
            mfma_k128(av0_0, av1_0, b0_0, b1_0, sa_0, sb_0);
            mfma_k128(av0_1, av1_1, b0_1, b1_1, sa_1, sb_1);
            mfma_k128(av0_2, av1_2, b0_2, b1_2, sa_2, sb_2);
        } else {
            #pragma clang loop unroll(disable)
            for (unsigned kb = 0u; kb < num_k128; ++kb) {
                WeaveAgprI64x2 av0[kMXDL], av1[kMXDL], b0, b1;
                float sa[kMXDL], sb;
                load_half(kb * 2u + 0u, av0, b0); load_scales(kb, sa, sb); load_half(kb * 2u + 1u, av1, b1);
                mfma_k128(av0, av1, b0, b1, sa, sb);
            }
        }
    } else {
        if ((num_k128 >= 2u) && ((num_k128 & 1u) == 0u)) {
            WeaveAgprI64x2 av0_a[kMXDL], av1_a[kMXDL], b0_a, b1_a; float sa_a[kMXDL], sb_a;
            WeaveAgprI64x2 av0_b[kMXDL], av1_b[kMXDL], b0_b, b1_b; float sa_b[kMXDL], sb_b;
            load_half(0u, av0_a, b0_a); load_scales(0u, sa_a, sb_a); load_half(1u, av1_a, b1_a);
            load_half(2u, av0_b, b0_b); load_scales(1u, sa_b, sb_b); load_half(3u, av1_b, b1_b);

            #pragma clang loop unroll(disable)
            for (unsigned kb = 0u; kb + 2u < num_k128; kb += 2u) {
                mfma_k128(av0_a, av1_a, b0_a, b1_a, sa_a, sb_a);
                load_half((kb + 2u) * 2u + 0u, av0_a, b0_a); load_scales(kb + 2u, sa_a, sb_a); load_half((kb + 2u) * 2u + 1u, av1_a, b1_a);

                mfma_k128(av0_b, av1_b, b0_b, b1_b, sa_b, sb_b);
                load_half((kb + 3u) * 2u + 0u, av0_b, b0_b); load_scales(kb + 3u, sa_b, sb_b); load_half((kb + 3u) * 2u + 1u, av1_b, b1_b);
            }
            mfma_k128(av0_a, av1_a, b0_a, b1_a, sa_a, sb_a);
            mfma_k128(av0_b, av1_b, b0_b, b1_b, sa_b, sb_b);
        } else {
            #pragma clang loop unroll(disable)
            for (unsigned kb = 0u; kb < num_k128; ++kb) {
                WeaveAgprI64x2 av0[kMXDL], av1[kMXDL], b0, b1;
                float sa[kMXDL], sb;
                load_half(kb * 2u + 0u, av0, b0); load_scales(kb, sa, sb); load_half(kb * 2u + 1u, av1, b1);
                mfma_k128(av0, av1, b0, b1, sa, sb);
            }
        }
    }

    WeaveLdsU16* lds_c = reinterpret_cast<WeaveLdsU16*>(lds);
    const unsigned h_row = tid >> 3u;
    const unsigned h_lane = tid & 7u;
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        const unsigned r = mx * 16u + m_lane;
        const float weight = (r < valid_rows) ? weave_as1_arr(weights_tile)[r] : 0.0f;
        const unsigned col = wave_idx * 16u + k_grp * 4u;
        const uint32_t p0 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx].lo[0] * weight)) |
            (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx].lo[1] * weight)) << 16u);
        const uint32_t p1 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx].hi[0] * weight)) |
            (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx].hi[1] * weight)) << 16u);
        const unsigned c8 = (col >> 2u) ^ (r & 7u);
        *reinterpret_cast<WeaveLdsU2*>(lds_c + r * 64u + c8 * 4u) = make_uint2(p0, p1);
    }
    weave_4wave_lds_barrier_65440(arena);

    #pragma clang loop unroll(disable)
    for (unsigned r0 = 0u; r0 < kBM; r0 += 32u) {
        const unsigned r = r0 + h_row;
        if (r < kBM) {
            const uint32_t tok_m = lds_tok[r];
            if (r < valid_rows && tok_m < route_rows && (row_offset + r) < route_rows) {
                const unsigned c8_0 = (h_lane * 2u + 0u) ^ (r & 7u);
                const unsigned c8_1 = (h_lane * 2u + 1u) ^ (r & 7u);
                const uint2 u0 = *reinterpret_cast<const WeaveLdsU2*>(lds_c + r * 64u + c8_0 * 4u);
                const uint2 u1 = *reinterpret_cast<const WeaveLdsU2*>(lds_c + r * 64u + c8_1 * 4u);
                weave_gstore_u4(c_out_base + static_cast<uint64_t>(tok_m) * N + tile_n64 * 64u + h_lane * 8u,
                                make_uint4(u0.x, u0.y, u1.x, u1.y));
            }
        }
    }
    weave_4wave_lds_barrier_65440(arena);
    asm volatile("" ::: "memory");
}

// ============================================================================
// 5. STAGE 2 BN=256 (BM=16, 32, 64): 1x4 Split-B Computing (tile_n, tile_n+1)
//    Halves A traffic & K-loop barriers! Proven +11%..+12% faster on S=128!
// ============================================================================
