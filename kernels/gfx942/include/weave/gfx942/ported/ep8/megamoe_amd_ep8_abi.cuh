#pragma once
#define V809_MAX_WORLD 16u
#define V809_MAX_TOPK 12u
#define V809_META_STRIDE 64u
#define V809_META_HEADER 4096u
#define V809_CHUNK_ROWS 8u
#define V809_MAX_CHUNKS 512u
#define V809_PROGRESS_MAGIC 0x44385052u  /* "D8PR" */
#define V918_SORT_BLOCK 32u
#define V1864_CTAS 80u
#define V1864_ROLE_64_16 0u
#define V1864_ROLE_72_8 1u
#define V1864_ROLE_76_4 2u
#define V1867_TIMEOUT_TICKS 2000000ull

struct __attribute__((packed)) V964DispatchExt {
  uint64_t x;                       // local token rows
  uint64_t x_scale;                 // local scale rows; ignored if scale_groups=0
  uint64_t topk_ids;                // int32 [t_local][topk], global expert ids
  uint64_t topk_weights;            // f32  [t_local][topk]
  uint64_t expert_map;              // uint32 [n_experts], (dst<<16)|lid

  // Every table has [world] uint64 entries.  The peer tables contain the
  // destination-rank VA at which this source rank's receive slice starts.
  uint64_t local_meta_table;        // local send metadata regions
  uint64_t peer_meta_table;         // destination recv metadata regions
  uint64_t peer_payload_table;      // destination recv hidden regions
  uint64_t peer_scale_table;        // destination recv scale regions
  uint64_t peer_progress_table;     // destination SourceProgress regions

  uint64_t bucket_count;            // u32 [world]
  uint64_t bucket_cursor;           // u32 [world]
  uint64_t bucket_prefix;           // u32 [world+1]
  uint64_t chunk_prefix;            // u32 [world+1]
  uint64_t total_chunks;            // u32 [1]
  uint64_t error;                   // u32 [1], sticky first error
  uint64_t sync_state;              // u32 barriers, host-prezeroed
  uint64_t reserved0;               // must be zero

  uint32_t t_local;
  uint32_t topk;
  uint32_t capacity;                // bucket slots available per destination
  uint32_t payload_bytes;           // bytes per hidden row, multiple of 16
  uint32_t scale_groups;            // float scales per row; 0 disables scale
  uint32_t world;
  uint32_t rank;
  uint32_t flags;                   // bit0=include_self, bit1=weight bits are FP16 (else BF16)
  uint32_t n_experts;
  uint32_t max_chunks;              // == V809_MAX_CHUNKS

  // v918 receiver-side route table.  All arrays are on the destination rank.
  // recv_meta points at the local [world][META_HEADER + capacity*META_STRIDE]
  // receive area; source s starts at recv_meta + s*meta_region_bytes.
  uint64_t recv_meta;
  uint64_t expert_counts;           // u32 [local_experts], actual valid routes
  uint64_t expert_offsets;          // u32 [local_experts+1], 32-row padded prefix
  uint64_t expert_cursors;          // u32 [local_experts], host-prezeroed scatter cursors
  uint64_t sorted_ids;              // u32 [sort_capacity], v67 route IDs + raw padding
  uint64_t sorted_weights;          // f32 [sort_capacity], expanded from metadata bits
  uint64_t sorted_expert_ids;       // u32 [ceil(sort_capacity/32)]
  uint64_t num_valid_ids;           // u32 [2] = {padded_rows, physical_route_span}
  uint64_t sort_stats;              // u32 [4] = {total_routes, padded_rows, route_span, local_experts}

  // v964 immutable route-directory publication.  All pointers are on the
  // destination rank.  route_generation points to a host-managed nonzero u32
  // that changes once per logical layer generation; inverse_generation is
  // host-zeroed before the first generation and is never cleared afterwards.
  uint64_t route_header;            // RouteDirectoryHeader[1]
  uint64_t source_bucket_rows;      // u32 [world], terminal recv metadata counts
  uint64_t padded_bases;            // u32 [local_experts]
  uint64_t block_prefix;            // u32 [3][local_experts+1]
  uint64_t inverse_generation;      // u32 [world*(capacity+1)*topk]
  uint64_t inverse_row;             // u32 [world*(capacity+1)*topk]
  uint64_t route_entries;           // RouteDirectoryEntry[padded_rows]
  uint64_t route_generation;        // u32 [1], host nonzero generation
  uint32_t sort_capacity;           // total rows available including 32-row padding
  uint32_t sort_block;              // must be V918_SORT_BLOCK

  // v964 ExpertIngress publication.  block_states contains
  // max_blocks+1 entries; the final entry is the inactive-lane sentinel.
  uint64_t ingress_header;          // IngressHeader[1]
  uint64_t ingress_source_states;   // SourceIngressState[world]
  uint64_t ingress_block_states;    // BlockIngressState[max_blocks+1]
  uint32_t ingress_max_blocks;
  uint32_t ingress_block_m;         // 32, 64, or 128
};
static_assert(sizeof(V964DispatchExt) == 360, "V964DispatchExt ABI changed");

// weave fail-closed CK stage1 attachment.  The first 360 bytes above are kept
// byte-for-byte identical to v964.  The suffix is 168 bytes and starts on an
// eight-byte boundary, so one 528-byte kernarg carries both the accepted
// ingress contract and the exact v956 GEMM1 body.
struct __attribute__((packed)) WeaveCkExt {
  uint64_t ck_a;                    // dense FP8 route rows, CK p_a_grid
  union {
    uint64_t ck_a_scale;            // legacy ABI name; unused by direct gather
    uint64_t ck_sorted_token_ids;   // Stage-1 phys_slot gather IDs
  };
  uint64_t ck_b;                    // expert-major pre-shuffled gate/up FP8
  uint64_t ck_b_scale;              // expert-major gate/up F32 scales
  uint64_t ck_dense_a;              // provenance alias of ck_a
  uint64_t ck_dense_a_scale;        // provenance alias of ck_a_scale
  uint64_t ck_stage1_output;        // F32 [dense_row_capacity][intermediate]
  uint64_t ck_quant_output;         // FP8 [dense_row_capacity][intermediate]
  uint64_t ck_quant_scale;          // F32 [dense_row_capacity][groups_per_row]
  uint64_t ck_m64_sorted_ids;       // i32 [route_row_capacity]
  uint64_t ck_m64_expert_ids;       // i32 [ceil(route_row_capacity/64)]
  uint64_t ck_m64_offsets;          // u32 [local_experts+1], 64-row padded
  uint64_t ck_m64_cursors;          // u32 [local_experts+1], exact route prefix
  uint64_t ck_max_token_id;         // i32 [local_experts+2]
  uint64_t ck_diagnostics;          // u64 [8], optional but non-null

  uint32_t ck_route_rows;           // host capacity for the runtime-M route table
  uint32_t ck_num_tokens;           // exact upper bound on real received routes
  uint32_t ck_dense_row_capacity;   // physical rows including one sentinel
  uint32_t ck_hidden;               // K, multiple of 128
  uint32_t ck_intermediate;         // N, multiple of 128
  uint32_t ck_local_experts;
  uint32_t ck_topk;                 // must be 1: route ids carry no high k bits
  uint32_t ck_groups_per_row;       // ck_hidden / 128
  uint32_t ck_m64_block_rows;       // must be 64
  uint32_t ck_n_block_cols;         // must be 128
  uint32_t ck_route_sentinel;       // must equal the actual M64 row count at runtime
  uint32_t ck_flags;                // must be zero
};
static_assert(sizeof(WeaveCkExt) == 168, "WeaveCkExt ABI changed");

struct __attribute__((packed)) WeaveDispatchExt {
  V964DispatchExt base;
  WeaveCkExt ck;
};
static_assert(sizeof(WeaveDispatchExt) == 528, "WeaveDispatchExt ABI changed");

struct alignas(64) V809Meta {
  uint32_t home;                    // local source token index
  uint32_t nexp;                    // valid [0,topk] entries
  uint16_t lid[V809_MAX_TOPK];      // destination-local expert ids
  uint16_t wbits[V809_MAX_TOPK];    // BF16 bits for v67; FP16 bits for official baseline
  uint8_t  _reserved[8];            // pad to exact 64 B stride (6-model generalization)
};
static_assert(sizeof(V809Meta) == 64, "V809Meta stride must stay 64");
#define V809_META_STRUCT_DEFINED 1

struct alignas(64) V809SourceProgress {
  uint64_t meta_ready;
  uint64_t payload_rows;
  uint32_t chunk_done[V809_MAX_CHUNKS];
};
static_assert(sizeof(V809SourceProgress) == 2112, "progress header layout changed");




// v1864 runtime OV1 roles: compute CTAs [0,compute_ctas) and communication
// CTAs [comm_base,80). Every CTA is 512T, so all eight waves in a communication
// CTA execute dispatch, owner-sum return, and home-sum work. No whole-grid
// barrier is used; fine-grained acquire/release flags and s_sleep backoff carry
// every producer-consumer dependency.
struct __attribute__((packed)) V983Ov1Ext {
  uint64_t peer_payload_ready_table;
  uint64_t recv_payload_ready;
  uint64_t peer_return_payload_table;
  uint64_t return_recv_payload;
  uint64_t peer_home_arrival_table;
  uint64_t home_arrival;
  uint64_t home_expected;
  uint64_t home_slots;
  uint64_t plan_flags;
  uint64_t a_tile_ready;
  uint64_t a_tile_rows_done;
  uint64_t stage1_tile_done;
  uint64_t row_n_done;
  uint64_t bucket_done;
  uint64_t bucket_route_rows;
  uint64_t bucket_sent;
  uint64_t row_route_id;
  uint64_t stage2_weights;
  uint64_t final_output;
  uint64_t gemm2_output;
  uint64_t ck_w2;
  uint64_t ck_w2_scale;
  uint64_t trace;
  uint64_t byte_counters;
  uint64_t scatter_time;
  uint64_t dispatch_time;
  uint64_t home_done;
  uint64_t post_control;            // local V1988PostControl, followed by its ready queue
  uint64_t gemm_width;              // 128 selects N128, 256 selects N256
  uint64_t peer_post_state_table;   // uint64 [2][world]: peer controls, peer home_expected
  uint32_t hidden;
  uint32_t intermediate;
  uint32_t n1_blocks;
  uint32_t n2_blocks;
  uint32_t mode;
  uint32_t block_m;
  uint32_t comm_chunk_rows;
  uint32_t role_config;             // 0=64/16, 1=72/8, 2=76/4
};
static_assert(sizeof(V983Ov1Ext) == 272, "V983Ov1Ext ABI changed");
struct __attribute__((packed)) V983Envelope {
  WeaveDispatchExt base;
  V983Ov1Ext ov1;
};
static_assert(sizeof(V983Envelope) == 800, "V1864 envelope ABI changed");

#include <weave/gfx942/ported/third_party_overlay/m16_packet_support.hpp>

// Per-rank 128-byte scatter control header (ABI-stable layout).
// Cache line 0 holds 16 per-source scatter claim cursors (scat_cur[0..15]);
// cache line 1 holds 16 per-source scatter completion counters (scat_done[0..15]).
#define V1988_POST_HEADER_BYTES 128u
#define V1988_POST_WAIT_TICKS 20000000ull
struct alignas(64) V1988PostControl {
  uint64_t tail;
  uint64_t reserved0[7];
  uint64_t claimed;
  uint64_t reserved1[7];
};
static_assert(sizeof(V1988PostControl) == V1988_POST_HEADER_BYTES,
              "V1988 post control header changed");

// Runtime M selects the official M32/M64/M128 GEMM2 body. M128 also selects
// its native N128 tile; M32/M64 use N256. The full forward remains one CO.

struct V1864Roles {
  unsigned compute_ctas;
  unsigned comm_base;
  unsigned comm_ctas;
};

__device__ __forceinline__ bool v1864_decode_roles(unsigned config, V1864Roles& r) {
  switch(config) {
    case V1864_ROLE_64_16: r = {64u, 64u, 16u}; return true;
    case V1864_ROLE_72_8:  r = {72u, 72u,  8u}; return true;
    case V1864_ROLE_76_4:  r = {76u, 76u,  4u}; return true;
    default: return false;
  }
}

__device__ __forceinline__ unsigned long long v983_clock() {
  return (unsigned long long)__builtin_amdgcn_s_memrealtime();
}
__device__ __forceinline__ void v983_error(unsigned int* error, unsigned code) {
  (void)atomicCAS(error, 0u, code);
}
__device__ __forceinline__ unsigned v983_load_system(const unsigned* p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void v983_store_system(unsigned* p, unsigned value) {
  __hip_atomic_store(p, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void v983_sleep(unsigned backoff) {
  if (backoff <= 512u) {
    asm volatile("s_nop 0" ::: "memory");
  } else {
    __builtin_amdgcn_s_sleep(1);
  }
}
__device__ __forceinline__ unsigned long long v983_divmod_u32(unsigned value,
                                                               unsigned divisor) {
  asm volatile("" : "+v"(value), "+s"(divisor));
  const unsigned q = value / divisor;
  const unsigned r = value - q * divisor;
  return ((unsigned long long)q << 32) | (unsigned long long)r;
}

// v1895 diagnostic: every cross-role readiness wait is bounded.  The limit is
// deliberately far above a correct launch's wait time; timeout encodes the
// wait code in the existing per-CTA trace word and publishes a sticky device
// error so the host can return compact state instead of hanging the cell.
#define V1895_WAIT_SPINS 1048576u
#define V1895_TIMEOUT_TAG 0x1895000000000000ull
__device__ __forceinline__ bool v983_wait_ge(const unsigned* p, unsigned target,
                                              unsigned long long* spin,
                                              unsigned* error, unsigned code) {
  unsigned backoff = 1u, spins = 0u;
#if WEAVE_OPT_RELAXED_SPIN
  // relaxed 轮询：不带 acquire 语义，因此不会每圈作废 L1/L2；
  // 条件满足后在函数返回前补一次 acquire 栅栏，保证后续读到的 payload 是新的。
  while(__hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < target) {
#else
  while(v983_load_system(p) < target) {
#endif
    v983_sleep(backoff);
    if(spin && ((spins & 255u) == 0u)) atomicAdd(spin, 1ull);
    ++spins;
    if(spins >= V1895_WAIT_SPINS) {
      const unsigned observed = v983_load_system(p);
      if(spin) spin[0] = V1895_TIMEOUT_TAG | ((unsigned long long)code << 32) |
                         (unsigned long long)observed;
      v983_error(error, code);
      return false;
    }
    if (backoff <= 512u) ++backoff;
  }
#if WEAVE_OPT_RELAXED_SPIN
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
#endif
  return true;
}
__device__ __forceinline__ bool v983_wait_ge_agent(const unsigned* p, unsigned target,
                                                   unsigned long long* spin,
                                                   unsigned* error, unsigned code) {
  if (__hip_atomic_load(const_cast<unsigned*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >= target) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    return true;
  }
  unsigned spins = 0u;
  while(__hip_atomic_load(const_cast<unsigned*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
    if (spins < 64u) {
      asm volatile("s_nop 0" ::: "memory");
    } else {
      __builtin_amdgcn_s_sleep(1);
    }
    if(spin && ((spins & 255u) == 0u)) atomicAdd(spin, 1ull);
    ++spins;
    if(spins >= V1895_WAIT_SPINS) {
      const unsigned observed = __hip_atomic_load(const_cast<unsigned*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
      if(spin) spin[0] = V1895_TIMEOUT_TAG | ((unsigned long long)code << 32) |
                         (unsigned long long)observed;
      v983_error(error, code);
      return false;
    }
  }
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  return true;
}
__device__ __forceinline__ uint16_t v983_weight_bits(float value, bool fp16) {
  if(fp16) return __half_as_ushort(__float2half_rn(value));
  const unsigned u = __float_as_uint(value);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float v983_weight_value(uint16_t bits, bool fp16) {
  if(fp16) return __half2float(__ushort_as_half(bits));
  return __uint_as_float((unsigned)bits << 16);
}
__device__ __forceinline__ uint16_t v983_bf16(float value) {
  const unsigned u = __float_as_uint(value);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float v983_bf16_value(uint16_t bits) {
  return __uint_as_float((unsigned)bits << 16);
}
__device__ __forceinline__ void v983_mark(unsigned long long* trace,
                                           unsigned cta, unsigned slot) {
  if(threadIdx.x == 0u) trace[16u + cta * 16u + slot] = v983_clock();
}
