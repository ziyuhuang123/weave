#pragma once
// ---------------------------------------------------------------------------
// Phase 3A: Scatter transfer body for one (src, slot) bucket.
// Reads gemm2_output directly from MALL via SC0|SC1 (zero buffer_inv), locally
// merges multi-expert hits in FP32 with 2x column MLP, and writes one BF16 row
// to remote return_recv_payload via SC0|SC1 (zero buffer_wbl2).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void v1988_push_bucket_fast_body(
    const WeaveDispatchExt& env,
    const V983Ov1Ext& o,
    unsigned src,
    unsigned slot,
    unsigned nexp,
    unsigned lane) {
  const V964DispatchExt& e = env.base;
  const unsigned H = o.hidden;
  const unsigned key = src * e.capacity + slot;
  const auto* rows = reinterpret_cast<const unsigned*>(o.bucket_route_rows) +
                     static_cast<uint64_t>(key) * e.topk;
  const auto* out = reinterpret_cast<const uint16_t*>(o.gemm2_output);
  auto* remote = reinterpret_cast<uint16_t*>(
      reinterpret_cast<const uint64_t*>(o.peer_return_payload_table)[src]) +
      static_cast<uint64_t>(slot) * H;
  const WeaveEp8ABuf rdst = weave_ep8_make_abuf(remote, H * 2u);

  if (nexp == 1u) {
    const unsigned row0 = __builtin_amdgcn_readfirstlane(rows[0]);
    if (row0 == 0xffffffffu) {
      weave_comm_error(reinterpret_cast<unsigned*>(e.error), 141u);
      return;
    }
    const WeaveEp8ABuf rg = weave_ep8_make_abuf(out + static_cast<uint64_t>(row0) * H, H * 2u);
    unsigned col = lane * 8u;
    #pragma clang loop unroll(disable)
    for (; col + 1536u < H; col += 2048u) {
      const uint4 v0 = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rg, col * 2u);
      const uint4 v1 = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rg, (col + 512u) * 2u);
      const uint4 v2 = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rg, (col + 1024u) * 2u);
      const uint4 v3 = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rg, (col + 1536u) * 2u);
      weave_comm_buf_st_u4<kWeaveScatterStoreCpol>(rdst, col * 2u, v0);
      weave_comm_buf_st_u4<kWeaveScatterStoreCpol>(rdst, (col + 512u) * 2u, v1);
      weave_comm_buf_st_u4<kWeaveScatterStoreCpol>(rdst, (col + 1024u) * 2u, v2);
      weave_comm_buf_st_u4<kWeaveScatterStoreCpol>(rdst, (col + 1536u) * 2u, v3);
    }
    for (; col + 512u < H; col += 1024u) {
      const uint4 v0 = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rg, col * 2u);
      const uint4 v1 = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rg, (col + 512u) * 2u);
      weave_comm_buf_st_u4<kWeaveScatterStoreCpol>(rdst, col * 2u, v0);
      weave_comm_buf_st_u4<kWeaveScatterStoreCpol>(rdst, (col + 512u) * 2u, v1);
    }
    for (; col < H; col += 512u) {
      const uint4 v0 = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rg, col * 2u);
      weave_comm_buf_st_u4<kWeaveScatterStoreCpol>(rdst, col * 2u, v0);
    }
  } else {
    unsigned col = lane * 8u;
    #pragma clang loop unroll(disable)
    for (; col + 512u < H; col += 1024u) {
      float sa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      float sb[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      #pragma clang loop unroll(disable)
      for (unsigned k = 0u; k < nexp && k < V809_MAX_TOPK; ++k) {
        const unsigned rk = __builtin_amdgcn_readfirstlane(rows[k]);
        if (rk == 0xffffffffu) {
          weave_comm_error(reinterpret_cast<unsigned*>(e.error), 141u);
          continue;
        }
        const WeaveEp8ABuf rg = weave_ep8_make_abuf(out + static_cast<uint64_t>(rk) * H, H * 2u);
        const uint4 va = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rg, col * 2u);
        const uint4 vb = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rg, (col + 512u) * 2u);
        weave_comm_acc_bf16x8(sa, va);
        weave_comm_acc_bf16x8(sb, vb);
      }
      weave_comm_buf_st_u4<kWeaveScatterStoreCpol>(rdst, col * 2u, weave_comm_pack_bf16x8(sa));
      weave_comm_buf_st_u4<kWeaveScatterStoreCpol>(rdst, (col + 512u) * 2u, weave_comm_pack_bf16x8(sb));
    }
    for (; col < H; col += 512u) {
      float sa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      #pragma clang loop unroll(disable)
      for (unsigned k = 0u; k < nexp && k < V809_MAX_TOPK; ++k) {
        const unsigned rk = __builtin_amdgcn_readfirstlane(rows[k]);
        if (rk == 0xffffffffu) {
          weave_comm_error(reinterpret_cast<unsigned*>(e.error), 141u);
          continue;
        }
        const WeaveEp8ABuf rg = weave_ep8_make_abuf(out + static_cast<uint64_t>(rk) * H, H * 2u);
        const uint4 va = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rg, col * 2u);
        weave_comm_acc_bf16x8(sa, va);
      }
      weave_comm_buf_st_u4<kWeaveScatterStoreCpol>(rdst, col * 2u, weave_comm_pack_bf16x8(sa));
    }
  }
}

// ---------------------------------------------------------------------------
// Phase 3B: All-wave SC0|SC1 home reduction (zero buffer_inv, zero home_done).
// The default caller confirms all peers' chunk_done[0] == 1.  Experimental mode
// 2 instead waits here only for source ranks with a row for this token.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void v1988_home_sum_fast(
    const WeaveDispatchExt& env,
    const V983Ov1Ext& o,
    unsigned token,
    unsigned lane,
    unsigned col_begin,
    unsigned col_end) {
  const V964DispatchExt& e = env.base;
  const unsigned H = o.hidden;
  const auto* base_return = reinterpret_cast<const uint16_t*>(o.return_recv_payload);
  const auto* home_slots = reinterpret_cast<const unsigned*>(o.home_slots);
  auto* final_out = reinterpret_cast<uint16_t*>(o.final_output) +
                    static_cast<uint64_t>(token) * H;

#if defined(WEAVE_EARLY_STREAM_REDUCE) && (WEAVE_EARLY_STREAM_REDUCE == 2)
  const auto* local_recv_prog = reinterpret_cast<const V809SourceProgress*>(
      reinterpret_cast<const unsigned char*>(
          reinterpret_cast<const uint64_t*>(e.peer_progress_table)[e.rank]) -
      static_cast<uint64_t>(e.rank) * sizeof(V809SourceProgress));
  int ok = 1;
  if (lane < e.world) {
    const unsigned slot = home_slots[static_cast<uint64_t>(token) * e.world + lane];
    if (slot != 0xffffffffu) {
      const unsigned* p = &local_recv_prog[lane].chunk_done[0];
      if (weave_comm_load_relaxed_sys(p) < 1u) {
        const unsigned long long started = weave_comm_clock();
        unsigned spins = 0u, backoff = 2u;
        while (weave_comm_load_relaxed_sys(p) < 1u) {
          weave_comm_sleep(backoff);
          if (backoff < 8u) backoff <<= 1;
          ++spins;
          if ((spins & 63u) == 0u) {
            if (weave_comm_load_relaxed_sys(reinterpret_cast<const unsigned*>(e.error)) != 0u ||
                (weave_comm_clock() - started >= WEAVE_POST_QUEUE_BUDGET(e))) {
              weave_comm_error(reinterpret_cast<unsigned*>(e.error), 210u);
              ok = 0;
              break;
            }
          }
        }
      }
    }
  }
  if (__ballot(ok == 0) != 0ull) return;
  __syncwarp();
#endif

  if (e.world == 8u) {
    const uint4 hs0 = *reinterpret_cast<const uint4*>(home_slots + static_cast<uint64_t>(token) * 8ull);
    const uint4 hs1 = *reinterpret_cast<const uint4*>(home_slots + static_cast<uint64_t>(token) * 8ull + 4ull);
    const unsigned slots8[8] = {
        static_cast<unsigned>(__builtin_amdgcn_readfirstlane(hs0.x)),
        static_cast<unsigned>(__builtin_amdgcn_readfirstlane(hs0.y)),
        static_cast<unsigned>(__builtin_amdgcn_readfirstlane(hs0.z)),
        static_cast<unsigned>(__builtin_amdgcn_readfirstlane(hs0.w)),
        static_cast<unsigned>(__builtin_amdgcn_readfirstlane(hs1.x)),
        static_cast<unsigned>(__builtin_amdgcn_readfirstlane(hs1.y)),
        static_cast<unsigned>(__builtin_amdgcn_readfirstlane(hs1.z)),
        static_cast<unsigned>(__builtin_amdgcn_readfirstlane(hs1.w))};

    unsigned active_cnt = 0u;
    unsigned only_d = 0u, only_s = 0u;
    #pragma unroll
    for (unsigned d = 0u; d < 8u; ++d) {
      if (slots8[d] != 0xffffffffu) {
        ++active_cnt;
        only_d = d;
        only_s = slots8[d];
      }
    }

    if (active_cnt == 0u) {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      for (unsigned col = col_begin + lane * 8u; col < col_end; col += 512u) {
        *reinterpret_cast<uint4*>(final_out + col) = z;
      }
      return;
    }

    if (active_cnt == 1u) {
      const uint16_t* src_row = base_return + (static_cast<uint64_t>(only_d) * e.capacity + only_s) * H;
      const WeaveEp8ABuf rsrc = weave_ep8_make_abuf(src_row, H * 2u);
      unsigned col = col_begin + lane * 8u;
      #pragma clang loop unroll(disable)
      for (; col + 512u < col_end; col += 1024u) {
        const uint4 va = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rsrc, col * 2u);
        const uint4 vb = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rsrc, (col + 512u) * 2u);
        *reinterpret_cast<uint4*>(final_out + col) = va;
        *reinterpret_cast<uint4*>(final_out + col + 512u) = vb;
      }
      for (; col < col_end; col += 512u) {
        *reinterpret_cast<uint4*>(final_out + col) =
            weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rsrc, col * 2u);
      }
      return;
    }

    unsigned col = col_begin + lane * 8u;
    #pragma clang loop unroll(disable)
    for (; col + 512u < col_end; col += 1024u) {
      float sa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      float sb[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      #pragma unroll
      for (unsigned d = 0u; d < 8u; ++d) {
        if (slots8[d] != 0xffffffffu) {
          const uint16_t* src_row = base_return + (static_cast<uint64_t>(d) * e.capacity + slots8[d]) * H;
          const WeaveEp8ABuf rsrc = weave_ep8_make_abuf(src_row, H * 2u);
          const uint4 va = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rsrc, col * 2u);
          const uint4 vb = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rsrc, (col + 512u) * 2u);
          weave_comm_acc_bf16x8(sa, va);
          weave_comm_acc_bf16x8(sb, vb);
        }
      }
      *reinterpret_cast<uint4*>(final_out + col) = weave_comm_pack_bf16x8(sa);
      *reinterpret_cast<uint4*>(final_out + col + 512u) = weave_comm_pack_bf16x8(sb);
    }
    for (; col < col_end; col += 512u) {
      float sa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      #pragma unroll
      for (unsigned d = 0u; d < 8u; ++d) {
        if (slots8[d] != 0xffffffffu) {
          const uint16_t* src_row = base_return + (static_cast<uint64_t>(d) * e.capacity + slots8[d]) * H;
          const WeaveEp8ABuf rsrc = weave_ep8_make_abuf(src_row, H * 2u);
          const uint4 va = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rsrc, col * 2u);
          weave_comm_acc_bf16x8(sa, va);
        }
      }
      *reinterpret_cast<uint4*>(final_out + col) = weave_comm_pack_bf16x8(sa);
    }
    return;
  }

  // Generic world != 8 path
  for (unsigned col = col_begin + lane * 8u; col < col_end; col += 512u) {
    float sa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned d = 0u; d < e.world; ++d) {
      const unsigned slot = home_slots[static_cast<uint64_t>(token) * e.world + d];
      if (slot != 0xffffffffu) {
        const uint16_t* src_row = base_return + (static_cast<uint64_t>(d) * e.capacity + slot) * H;
        const WeaveEp8ABuf rsrc = weave_ep8_make_abuf(src_row, H * 2u);
        weave_comm_acc_bf16x8(sa, weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rsrc, col * 2u));
      }
    }
    *reinterpret_cast<uint4*>(final_out + col) = weave_comm_pack_bf16x8(sa);
  }
}

// ---------------------------------------------------------------------------
// Phase 3: Unified link-parallel source-striped Scatter + all-wave Home Sum.
// Works for any e.world <= 16 using the two 64B cache lines of V1988PostControl.
// ---------------------------------------------------------------------------
