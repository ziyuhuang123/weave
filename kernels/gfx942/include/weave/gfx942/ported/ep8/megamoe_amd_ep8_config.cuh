#pragma once
#include <weave/gfx942/ported/scheduler/weave_knobs.cuh>

// MI308X per-CU 8-wave split: 0 = auto, 1 = 0-8, 2 = 4-4, 3 = 8-0.
#ifndef WEAVE_CU_WAVE_SPLIT
#define WEAVE_CU_WAVE_SPLIT 0
#endif
#if WEAVE_CU_WAVE_SPLIT < 0 || WEAVE_CU_WAVE_SPLIT > 3
#error "MI308X WEAVE_CU_WAVE_SPLIT must be 0 (auto), 1 (0-8), 2 (4-4) or 3 (8-0)"
#endif
// Legacy internal auto threshold fallback.
#ifndef WEAVE_AMD_8WAVE_MIN_TOK
#define WEAVE_AMD_8WAVE_MIN_TOK WEAVE_DUALGROUP_MIN_TOKENS
#endif

// Unified AMD knob subset.  Locality domains are XCDs on gfx942 (4 x 20 CUs).
#ifndef WEAVE_LOCALITY_DOMAINS
#define WEAVE_LOCALITY_DOMAINS 0
#endif
#ifndef WEAVE_SCATTER_ACTIVE_SMS
#define WEAVE_SCATTER_ACTIVE_SMS 0
#endif
// Per-CTA scatter (post-GEMM2 drain) wave count: 0 = all 8 waves of a CTA may
// claim buckets, 4/8 = cap the drain at that many waves.  The drain work is
// claimed from the V1988 per-source cursors with atomics, so any non-empty
// subset of waves finishes the whole queue; capping trades push concurrency
// for fewer waves polling the peers' post queues.
#ifndef WEAVE_SCATTER_WARPS
#define WEAVE_SCATTER_WARPS 0
#endif
#if (WEAVE_SCATTER_WARPS) != 0 && (WEAVE_SCATTER_WARPS) != 4 && (WEAVE_SCATTER_WARPS) != 8
#error "MI308X EP8 WEAVE_SCATTER_WARPS must be 0 (all waves), 4 or 8"
#endif
#ifndef WEAVE_SM0_STREAM_SCHED
#define WEAVE_SM0_STREAM_SCHED 0
#endif
#ifndef WEAVE_L2_KBLOCK_DEP
#define WEAVE_L2_KBLOCK_DEP 0
#endif
#ifndef WEAVE_RING_BLOCKS
#define WEAVE_RING_BLOCKS 0
#endif
#ifndef WEAVE_EARLY_STREAM_REDUCE
#define WEAVE_EARLY_STREAM_REDUCE 0
#endif
#ifndef WEAVE_LOCAL_SCATTER_DEDUP
#define WEAVE_LOCAL_SCATTER_DEDUP 0
#endif
#if WEAVE_LOCALITY_DOMAINS != 0 && WEAVE_LOCALITY_DOMAINS != 1 && WEAVE_LOCALITY_DOMAINS != 4
#error "MI308X WEAVE_LOCALITY_DOMAINS must be 0, 1 or 4"
#endif
// ---------------------------------------------------------------------------
// MI308X EP8 compile-time wiring of the unified WEAVE_* knobs.  Every branch
// folds at compile time (#if / constexpr): zero extra VGPRs, zero extra
// s_barrier, and the default values reproduce the validated build.
//   WEAVE_DISPATCH_ACTIVE_SMS = D, 0 < D < 80 : only CTAs [0, D) run the
//       register-direct dispatch (meta copy + dynamic payload claims).
//   WEAVE_SCATTER_ACTIVE_SMS  = K, 0 < K < 80 : only CTAs [0, K) drain the
//       post-GEMM2 scatter queue; the static home-sum stays on every CTA.
//   WEAVE_SM0_STREAM_SCHED = 1 : CTA 0 comm waves (4..7) form a dedicated
//       route/ingress stream: they copy the route metadata to every
//       destination, take no payload tokens, never join GEMM group 1, and
//       pre-validate every M tile's ingress (a_tile_ready) for the GEMM CUs.
//   WEAVE_CU_WAVE_SPLIT = 3 (8-0) : the last V1864_8_0_COMM_CTAS CTAs are
//       dedicated 8-wave comm CUs (waves 0..3 run only the mandatory 80-CTA
//       route plan, then dispatch); every other CTA is an 8-wave compute CU.
//   WEAVE_V_HEAD = N, 0 < N < 64 : head local-plan claim quota (tokens per
//       atomic claim; shrink-only, same rule as the EP16 policy rail).
//   WEAVE_BLOCK_M_L1 / WEAVE_BLOCK_M_L2 = C : independent Stage-1 / Stage-2
//       execution blockM cap; plan tiles with bm > C run as ceil(rows / C)
//       chunks of the BM=C kernel (the shared tile plan is unchanged).
//   WEAVE_SCATTER_OWNER with WEAVE_SCATTER_OWNER_EXPLICIT=1 (set by the build
//       scripts only when the user names an owner): strict owner of every
//       remote FC2 push, 0 = epilogue_only (GEMM waves 0..3), 1 = comm_only
//       (comm waves 4..7).  Unset keeps the validated mixed drain.
// ---------------------------------------------------------------------------
#ifndef WEAVE_SCATTER_OWNER_EXPLICIT
#define WEAVE_SCATTER_OWNER_EXPLICIT 0
#endif
#ifndef WEAVE_LOCAL_SCATTER_DEDUP_EXPLICIT
#define WEAVE_LOCAL_SCATTER_DEDUP_EXPLICIT 0
#endif
#if (WEAVE_DISPATCH_ACTIVE_SMS) < 0 || (WEAVE_DISPATCH_ACTIVE_SMS) > 80
#error "MI308X EP8 WEAVE_DISPATCH_ACTIVE_SMS must be in [0, 80]"
#endif
#if (WEAVE_SCATTER_ACTIVE_SMS) < 0 || (WEAVE_SCATTER_ACTIVE_SMS) > 80
#error "MI308X EP8 WEAVE_SCATTER_ACTIVE_SMS must be in [0, 80]"
#endif
#if (WEAVE_SM0_STREAM_SCHED) != 0 && (WEAVE_SM0_STREAM_SCHED) != 1
#error "MI308X EP8 WEAVE_SM0_STREAM_SCHED must be 0 or 1"
#endif
#if (WEAVE_SM0_STREAM_SCHED) != 0 && (WEAVE_CU_WAVE_SPLIT == 3)
#error "MI308X EP8: WEAVE_SM0_STREAM_SCHED=1 conflicts with WEAVE_CU_WAVE_SPLIT=8-0 (CTA 0 is a compute CU in 8-0)"
#endif
#if (WEAVE_SM0_STREAM_SCHED) != 0 && (WEAVE_DISPATCH_ACTIVE_SMS) == 1
#error "MI308X EP8: WEAVE_SM0_STREAM_SCHED=1 needs WEAVE_DISPATCH_ACTIVE_SMS == 0 or >= 2 (CTA 0 takes no payload tokens)"
#endif
#if (WEAVE_BLOCK_M_L1) != 0 && (WEAVE_BLOCK_M_L1) != 16 && (WEAVE_BLOCK_M_L1) != 32 && \
    (WEAVE_BLOCK_M_L1) != 64 && (WEAVE_BLOCK_M_L1) != 128
#error "MI308X EP8 WEAVE_BLOCK_M_L1 must be 0 (plan blockM), 16, 32, 64 or 128"
#endif
#if (WEAVE_BLOCK_M_L2) != 0 && (WEAVE_BLOCK_M_L2) != 16 && (WEAVE_BLOCK_M_L2) != 32 && \
    (WEAVE_BLOCK_M_L2) != 64 && (WEAVE_BLOCK_M_L2) != 128
#error "MI308X EP8 WEAVE_BLOCK_M_L2 must be 0 (plan blockM), 16, 32, 64 or 128"
#endif
#if (WEAVE_SCATTER_OWNER) != 0 && (WEAVE_SCATTER_OWNER) != 1
#error "MI308X EP8 WEAVE_SCATTER_OWNER must be 0 (epilogue_only) or 1 (comm_only)"
#endif
#if WEAVE_SCATTER_OWNER_EXPLICIT && ((WEAVE_SCATTER_OWNER) == 0) && \
    defined(WEAVE_ALL_WAVE_COMBINE) && (WEAVE_ALL_WAVE_COMBINE == 0)
#error "MI308X EP8: WEAVE_SCATTER_OWNER=epilogue_only needs WEAVE_ALL_WAVE_COMBINE=1 (GEMM waves 0..3 must reach the combine)"
#endif
// The wave cap must leave at least one wave able to drain: with the comm-only
// owner (or with WEAVE_ALL_WAVE_COMBINE=0) only waves 4..7 reach the drain, so
// capping at 4 would starve the V1988 post queue entirely.
#if ((WEAVE_SCATTER_WARPS) == 4) && \
    ((WEAVE_SCATTER_OWNER_EXPLICIT && ((WEAVE_SCATTER_OWNER) == 1)) || \
     (defined(WEAVE_ALL_WAVE_COMBINE) && (WEAVE_ALL_WAVE_COMBINE == 0)))
#error "MI308X EP8: WEAVE_SCATTER_WARPS=4 leaves no drain wave with comm_only / WEAVE_ALL_WAVE_COMBINE=0; use 8"
#endif
#if (WEAVE_COMBINE_SYNC_CHUNK) != 0
#error "MI308X EP8: WEAVE_COMBINE_SYNC_CHUNK != 0 is not implemented (the V1988 post queue releases every completed (src,token) bucket individually; there is no chunked release)"
#endif
#if (WEAVE_REDUCE_WARPS) != 0
#error "MI308X EP8: WEAVE_REDUCE_WARPS != 0 is not implemented (dedicated 2/4/8 Reduce waves cannot be carved out of the 4-wave comm group)"
#endif
#if (WEAVE_LOCAL_SCATTER_DEDUP) != 0 && (WEAVE_LOCAL_SCATTER_DEDUP) != 1
#error "MI308X EP8 WEAVE_LOCAL_SCATTER_DEDUP must be 0 or 1"
#endif
#if WEAVE_LOCAL_SCATTER_DEDUP_EXPLICIT && ((WEAVE_LOCAL_SCATTER_DEDUP) == 0)
#error "MI308X EP8 always merges multi-expert hits locally (fp32 -> bf16) before the push (one return slot per (src,token)); per-hit scatter (WEAVE_LOCAL_SCATTER_DEDUP=0) is not supported"
#endif
#define V1864_DISPATCH_CTAS \
  ((((WEAVE_DISPATCH_ACTIVE_SMS) > 0) && ((WEAVE_DISPATCH_ACTIVE_SMS) < 80)) \
       ? (unsigned)(WEAVE_DISPATCH_ACTIVE_SMS) : 80u)
#define V1864_8_0_COMM_CTAS \
  ((((WEAVE_DISPATCH_ACTIVE_SMS) > 0) && ((WEAVE_DISPATCH_ACTIVE_SMS) < 80)) \
       ? (unsigned)(WEAVE_DISPATCH_ACTIVE_SMS) : 16u)
#define V1864_GEMM_CTAS ((WEAVE_CU_WAVE_SPLIT == 3) ? (80u - V1864_8_0_COMM_CTAS) : 80u)
#define V1988_SCATTER_CTAS \
  ((((WEAVE_SCATTER_ACTIVE_SMS) > 0) && ((WEAVE_SCATTER_ACTIVE_SMS) < 80)) \
       ? (unsigned)(WEAVE_SCATTER_ACTIVE_SMS) : 80u)
// Preprocessor-evaluable: 1 iff the post-queue drain participation is gated.
#define V1988_DRAIN_GATED \
  ((((WEAVE_SCATTER_ACTIVE_SMS) > 0) && ((WEAVE_SCATTER_ACTIVE_SMS) < 80)) || \
   (WEAVE_SCATTER_OWNER_EXPLICIT != 0) || ((WEAVE_SCATTER_WARPS) != 0))
// MEGA_OPT_OPTIONS_BEGIN
#ifndef WEAVE_OPT_RELAXED_SPIN
#define WEAVE_OPT_RELAXED_SPIN 0
#endif
#ifndef WEAVE_OPT_LOCAL_SCOPE
#define WEAVE_OPT_LOCAL_SCOPE 0
#endif
#if (WEAVE_OPT_RELAXED_SPIN != 0 && WEAVE_OPT_RELAXED_SPIN != 1)
#error WEAVE_OPT_RELAXED_SPIN must be 0 or 1
#endif
#if (WEAVE_OPT_LOCAL_SCOPE != 0 && WEAVE_OPT_LOCAL_SCOPE != 1)
#error WEAVE_OPT_LOCAL_SCOPE must be 0 or 1
#endif
#if WEAVE_OPT_LOCAL_SCOPE
#define WEAVE_LOCAL_FENCE()  __threadfence()
#define WEAVE_LOCAL_SCOPE_V  __HIP_MEMORY_SCOPE_AGENT
#else
#define WEAVE_LOCAL_FENCE()  __threadfence_system()
#define WEAVE_LOCAL_SCOPE_V  __HIP_MEMORY_SCOPE_SYSTEM
#endif
// MEGA_OPT_OPTIONS_END
// PARALLEL_ROUTE_PLAN_OPTIONS_BEGIN
#ifndef WEAVE_PARALLEL_ROUTE_PLAN
#define WEAVE_PARALLEL_ROUTE_PLAN 0
#endif
#ifndef WEAVE_TILE_TRACE_ONLY
#define WEAVE_TILE_TRACE_ONLY 0
#endif
#if (WEAVE_PARALLEL_ROUTE_PLAN != 0 && WEAVE_PARALLEL_ROUTE_PLAN != 1) || (WEAVE_TILE_TRACE_ONLY != 0 && WEAVE_TILE_TRACE_ONLY != 1)
#error Route-plan and tile-trace switches must be0 or1
#endif
// PARALLEL_ROUTE_PLAN_OPTIONS_END
// ADAPTIVE_POST_TIMEOUT_OPTIONS_BEGIN
#ifndef WEAVE_ADAPTIVE_POST_TIMEOUT
#define WEAVE_ADAPTIVE_POST_TIMEOUT 0
#endif
#if WEAVE_ADAPTIVE_POST_TIMEOUT
#define WEAVE_POST_QUEUE_BUDGET(e) (((e).t_local > 8u) ? 200000000ull : V1988_POST_WAIT_TICKS)
#else
#define WEAVE_POST_QUEUE_BUDGET(e) V1988_POST_WAIT_TICKS
#endif
// ADAPTIVE_POST_TIMEOUT_OPTIONS_END
// SMALLS16_STAGE_OPTIONS_BEGIN
#ifndef WEAVE_S16_PLAN_CAP
#define WEAVE_S16_PLAN_CAP 0
#endif
#ifndef WEAVE_S16_STATIC_DISPATCH
#define WEAVE_S16_STATIC_DISPATCH 0
#endif
#ifndef WEAVE_S16_MAX_LOCAL_TOKENS
#define WEAVE_S16_MAX_LOCAL_TOKENS 8u
#endif
#if (WEAVE_S16_PLAN_CAP != 0 && WEAVE_S16_PLAN_CAP != 1) || (WEAVE_S16_STATIC_DISPATCH != 0 && WEAVE_S16_STATIC_DISPATCH != 1)
#error S16 scheduling switches must be 0 or 1
#endif
// SMALLS16_STAGE_OPTIONS_END
// Independent CPU-only candidate derived from source_1556/work/post_fix_stage_ov1_current.hip.
// Dynamic global payload-key claims use the existing bucket_cursor scratch word;
// post work uses the existing V1988PostControl::claimed ABI word. Not compiled
// or measured. Merge only after the independent raw-barrier repair lands.
// v1864 runtime-role single-launch OV1 kernel.
// One compiled 80x512 body selects 64/16, 72/8, or 76/4 compute/communication
// CTAs from the 800-byte kernarg. GEMM, dispatch, owner-sum return, and home
// sum bodies are byte-for-byte inherited from v988; only the role bounds and
// loop strides are runtime parameters. No whole-grid barrier exists.
//
// This child version starts from the v964-named v941 integration source, uses
// the v940 route-directory producer for the dispatch->GEMM1 seam, and replaces
// the older 32 B LDS ingress staging with the audited v943 per-source global
// staging.  The route directory is finalized first; a grid barrier publishes
// it to all CTAs; one workgroup then consumes each source, seals every source,
// and one worker finishes the ingress generation.
//
// Inputs are the real router outputs (global expert ids and f32 weights), the
// local FP8/scale (or BF16, with scale_groups=0) token rows, and a packed
// expert map whose value is (destination_rank << 16) | local_expert_id.
//
// The kernel builds one bucket per (token,destination), writes the compact
// metadata locally, then streams payload rows directly into each destination
// rank's IPC receive pool.  A per-source progress region exposes:
//   meta_ready   : destination has the bucket header and all metadata slots
//   payload_rows : number of contiguous bucket rows whose payload and scale
//                  have landed and are visible at system scope
//   chunk_done[] : producer-side chunk acknowledgements used to advance the
//                  contiguous payload_rows value
//
// The object is deliberately single-launch and host-prezeroes plan/progress
// state.  v918 appends a receiver-side, per-local-expert counting sort to the
// accepted v809 dispatch body.  Route IDs use the v67 receiver encoding
// g2p | (k << 24), where g2p = source * (capacity + 1) + source_slot.  It uses the weave 80 workgroups x 512 threads envelope, 65,536 B
// static LDS (one workgroup per CU), SGPR<=112, VGPR+AGPR<=512, no private
// memory, no scratch, no spills.  world<=16 is a compile-time ABI bound; the
// active intra-node transport used here is EP8 IPC.  EP16 will need a separate
// transport.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#include <weave/gfx942/ported/include/v1262_subwave_barrier.hpp>
#include <weave/gfx942/ported/third_party_overlay/official_m16_m32_configs_v1262.hpp>
#include <weave/gfx942/ported/include/weave_ck_512_configs.hpp>
#include <weave/gfx942/ported/third_party_overlay/gemm2_configs_v1010_hip.hpp>
#include <weave/gfx942/ported/third_party_overlay/v956_stage1_body.hpp>
#include <weave/gfx942/ported/third_party_overlay/fi_lite_hip.h>
extern "C" {
__device__ FiBuf fi_lite_global;
}

// fast-instrument post-scheduler timeline.  Group 0 is the low-volume core
// path (claim/wait/task/participation), group 1 adds nested task diagnostics,
// and group 2 covers the communication/GEMM preamble.
enum : uint32_t {
  V1988_EV_ENTER_POST = 1,
  V1988_EV_POST_PLAN_WAIT = 2,
  V1988_EV_POST_SCHED = 3,
  V1988_EV_TICKET_CLAIM = 4,
  V1988_EV_TICKET_BASE = 5,
  V1988_EV_QUEUE_WAIT = 6,
  V1988_EV_SCATTER = 7,
  V1988_EV_SCATTER_READY_WAIT = 8,
  V1988_EV_SCATTER_COPY = 9,
  V1988_EV_HOME_REDUCE = 10,
  V1988_EV_HOME_READY_WAIT = 11,
  V1988_EV_HOME_COMPUTE = 12,
  V1988_EV_LOCAL_PLAN = 13,
  V1988_EV_DISPATCH_WAIT_PLAN = 14,
  V1988_EV_DISPATCH_META = 15,
  V1988_EV_DISPATCH_PAYLOAD = 16,
  V1988_EV_ROUTE_PLAN = 17,
  V1988_EV_ROUTE_WAIT_META = 18,
  V1988_EV_DENSE_A = 19,
  V1988_EV_DENSE_A_WAIT_PLAN = 20,
  V1988_EV_DENSE_A_TILE_WAIT = 21,
  V1988_EV_DENSE_A_TILE_COPY = 22,
  V1988_EV_GEMM1 = 23,
  V1988_EV_GEMM1_WAIT_ROUTE = 24,
  V1988_EV_GEMM1_TILE_WAIT = 25,
  V1988_EV_GEMM1_TILE = 26,
  V1988_EV_GEMM2 = 27,
  V1988_EV_GEMM2_TILE_WAIT = 28,
  V1988_EV_GEMM2_TILE = 29,
  V1988_EV_POST_JOIN = 30,
  V1988_EV_KERNEL_DONE = 31,
  V1988_EV_DISPATCH = 32,
};
#define V1988_FI_CORE 0u
#define V1988_FI_DETAIL 1u
#define V1988_FI_PHASE 2u

