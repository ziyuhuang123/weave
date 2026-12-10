#pragma once

#include <cstdint>

namespace deep_gemm {

// Canonical WeaveProfiler FILITE02 tags & semantic event IDs (knowledge/semantic_ids.json)
constexpr uint32_t kWeaveSm90FiTagEnd    = 0x80000000u;
constexpr uint32_t kWeaveSm90FiTagOpen   = 0x40000000u;
constexpr uint32_t kWeaveSm90FiTagMark   = 0x20000000u;
constexpr uint32_t kWeaveSm90FiTagClk    = 0x10000000u;
constexpr uint32_t kWeaveSm90FiTagClose  = 0x08000000u;
constexpr uint32_t kWeaveSm90FiTagIdMask = 0x0fffu;

constexpr uint32_t kWeaveSm90EvLoad          = 1u;   // "load"          : TMA A / TMA B tile load
constexpr uint32_t kWeaveSm90EvWait          = 2u;   // "wait"          : L1 pool ready wait / tile_sync wait
constexpr uint32_t kWeaveSm90EvMma           = 3u;   // "mma"           : Math WG WGMMA K-loop
constexpr uint32_t kWeaveSm90EvCompute       = 4u;   // "compute"       : SMEM expert cache / prefix scan
constexpr uint32_t kWeaveSm90EvEpilogue      = 5u;   // "epilogue"      : SwiGLU / quantize
constexpr uint32_t kWeaveSm90EvStore         = 6u;   // "store"         : L1 TMA store / L2 NVLink scatter
constexpr uint32_t kWeaveSm90EvBarrier       = 7u;   // "barrier"       : Fused L1->L2 grid_sync / CTA handoff
constexpr uint32_t kWeaveSm90EvDispatch      = 8u;   // "dispatch"      : Dispatch notify / cleanup_workspace
constexpr uint32_t kWeaveSm90EvCommunication = 9u;   // "communication" : NVLink bar1/bar2/bar3 & token pull
constexpr uint32_t kWeaveSm90EvGemm          = 10u;  // "gemm"          : GEMM phase envelope
constexpr uint32_t kWeaveSm90EvReduction     = 12u;  // "reduction"     : Combine BF16 top-k reduction
constexpr uint32_t kWeaveSm90EvMoe           = 13u;  // "moe"           : MoE phase
constexpr uint32_t kWeaveSm90EvMegakernel    = 15u;  // "megakernel"    : Persistent megakernel envelope

// Role tracks per SM (8 tracks per SM, covering all 78 SMs on H20 + up to 136 SMs on SM90)
constexpr uint32_t kWeaveSm90ProfTrackDispW0    = 0u;
constexpr uint32_t kWeaveSm90ProfTrackTmaA      = 1u;
constexpr uint32_t kWeaveSm90ProfTrackTmaB      = 2u;
constexpr uint32_t kWeaveSm90ProfTrackMathWG0   = 3u;
constexpr uint32_t kWeaveSm90ProfTrackMathWG1   = 4u;
constexpr uint32_t kWeaveSm90ProfTrackMathWG2   = 5u;
constexpr uint32_t kWeaveSm90ProfTrackMathWG3   = 6u;
constexpr uint32_t kWeaveSm90ProfTrackDispWLast = 7u;

constexpr uint64_t kWeaveSm90ProfMagic      = 0x313046525056575full;  // "_WVPRF01"
constexpr uint32_t kWeaveSm90ProfVersion    = 1u;
constexpr uint32_t kWeaveSm90ProfMaxSMs     = 136u;
constexpr uint32_t kWeaveSm90ProfNumTracks  = 8u;
constexpr uint32_t kWeaveSm90ProfTrackCap   = 2048u;

struct alignas(16) WeaveSm90FiRec {
    uint64_t t;
    uint32_t tag;
    uint32_t aux;
};
static_assert(sizeof(WeaveSm90FiRec) == 16, "WeaveSm90FiRec must be 16 bytes (FILITE02 ABI)");

// 512-byte (64 x u64 = 4 x 128B cachelines) per-SM summary record; zero false sharing across SMs.
struct alignas(128) WeaveSm90ProfSmRecord {
    // [0..3] Metadata & counters
    uint64_t physical_smid;           // [0]  lo32 = %smid, bit32 = 1 valid marker
    uint64_t tile_counts;             // [1]  lo32 = l1_tiles, hi32 = l2_tiles
    uint64_t disp_tokens_and_warps;   // [2]  lo32 = l1_l2_active_flags, hi32 = num_disp_warps
    uint64_t reserved_meta;           // [3]
    // [4..7] Per-track FiRec write cursors (8 x u32 = 32B = 4 x u64)
    uint32_t track_cursors[kWeaveSm90ProfNumTracks];

    // [8..19] Role 0: Dispatch warps timestamps (ns)
    uint64_t t_cta_entry;             // [8]  kernel entry before __syncthreads()
    uint64_t t_after_cta_init;        // [9]  immediately after __syncthreads()
    uint64_t t_before_nvlink_bar1;    // [10] end of Notify, before nvlink_barrier(tag=1)
    uint64_t t_after_nvlink_bar1;     // [11] after nvlink_barrier(tag=1)
    uint64_t t_before_pull;           // [12] after expert_cache / sync / fetch_recv_count, before pull loop
    uint64_t t_after_pull_w0;         // [13] warp 0 end of pull loop (+ dedup FIFO drain)
    uint64_t t_cleanup_start;         // [14] before cleanup_workspace()
    uint64_t t_cleanup_end;           // [15] after cleanup_workspace()
    uint64_t t_after_nvlink_bar3;     // [16] after nvlink_barrier(tag=3), Role 1 exit
    uint64_t t_l2_disp_prologue_end;  // [17] Split-L2 Role 1 after fetch_recv_count + first sync_unaligned
    uint64_t t_disp_pull_start_min;   // [18] min pull start across dispatch warps on this SM
    uint64_t t_disp_pull_end_max;     // [19] max pull end across ALL dispatch warps on this SM (atomicMax)

    // [20..31] Role 1 & Role 2: TMA A & TMA B timestamps & wait accumulators (ns)
    uint64_t t_tma_a_l1_start;        // [20]
    uint64_t t_tma_a_l1_end;          // [21]
    uint64_t l1_pool_wait_ns;         // [22] cumulative ns TMA A spun on l1_full_count_ptr == valid_m
    uint64_t tile_sync_wait_ns;       // [23] cumulative ns TMA A spun on L2 tile_sync (if enabled)
    uint64_t t_tma_a_sync_start;      // [24] Fused L1->L2 grid_sync start on TMA A
    uint64_t t_tma_a_sync_end;        // [25] Fused L1->L2 grid_sync + proxy fence end on TMA A
    uint64_t t_tma_a_l2_start;        // [26]
    uint64_t t_tma_a_l2_end;          // [27]
    uint64_t t_tma_b_l1_start;        // [28]
    uint64_t t_tma_b_l1_end;          // [29]
    uint64_t t_tma_b_l2_start;        // [30]
    uint64_t t_tma_b_l2_end;          // [31]

    // [32..55] Role 3: Math Warpgroups WG0..WG3 (warp_idx_in_wg == 0, lane == 0)
    uint64_t t_wg_l1_start[4];        // [32..35]
    uint64_t t_wg_l1_end[4];          // [36..39]
    uint64_t t_wg_sync_start[4];      // [40..43]
    uint64_t t_wg_sync_end[4];        // [44..47]
    uint64_t t_wg_l2_start[4];        // [48..51]
    uint64_t t_wg_l2_end[4];          // [52..55]

    // [56..63] Role 3 Tail: NVLink Barrier 2 + Combine
    uint64_t t_before_nvlink_bar2;    // [56] epilogue_thread_idx == 0 before nvlink_barrier(tag=2)
    uint64_t t_after_nvlink_bar2;     // [57] epilogue_thread_idx == 0 after nvlink_barrier(tag=2)
    uint64_t t_combine_start;         // [58] epilogue_thread_idx == 0 after pre-cleanup sync_unaligned
    uint64_t t_wg_combine_end[4];     // [59..62] atomicMax across the 4 warps in each WG
    uint64_t t_disp_wlast_after_pull; // [63] last dispatch warp pull end
};
static_assert(sizeof(WeaveSm90ProfSmRecord) == 512, "WeaveSm90ProfSmRecord must be exactly 512 bytes");

struct alignas(128) WeaveSm90ProfLaunchSlot {
    uint64_t magic;                   // [0] kWeaveSm90ProfMagic when written by SM 0
    uint32_t version;                 // [1.lo] kWeaveSm90ProfVersion
    uint32_t phase_kind;              // [1.hi] 1=Linear1, 2=Linear2, 3=Fused
    uint32_t grid_sms;                // [2.lo] kNumSMs
    uint32_t overflow_flags;          // [2.hi] bit0 = event cap overflow, bit1 = sm_idx >= MaxSMs
    uint32_t num_disp_threads;        // [3.lo]
    uint32_t num_epi_threads;         // [3.hi]
    uint32_t block_m;                 // [4.lo]
    uint32_t block_n;                 // [4.hi]
    uint32_t block_k;                 // [5.lo]
    uint32_t num_stages;              // [5.hi]
    uint32_t prof_level;              // [6.lo] SM90_MOE_PROF (1 or 2)
    uint32_t num_tokens_arg;          // [6.hi] runtime num_tokens
    uint64_t pad_hdr[9];              // pad header to 128 bytes
    WeaveSm90ProfSmRecord sm[kWeaveSm90ProfMaxSMs];
    WeaveSm90FiRec events[kWeaveSm90ProfMaxSMs][kWeaveSm90ProfNumTracks][kWeaveSm90ProfTrackCap];
};
static_assert(offsetof(WeaveSm90ProfLaunchSlot, sm) == 128, "LaunchSlot sm offset must be 128");

struct alignas(128) WeaveSm90ProfDeviceBuffer {
    // slot[0]: Linear1 (Split Official) OR Fused (Ours Megakernel)
    // slot[1]: Linear2 (Split Official; unused/zero in Fused mode)
    WeaveSm90ProfLaunchSlot slots[2];
};

#if defined(SM90_MOE_PROF) && (SM90_MOE_PROF > 0)
#include <weave/sm90/ported/deep_gemm/impls/sm90_weave_profiler/device_helpers.cuh>
#include <weave/sm90/ported/deep_gemm/impls/sm90_weave_profiler/macros.cuh>

#else  // SM90_MOE_PROF == 0 (100% zero-cost compile-time gate)

#define SM90_MOE_PROF_KERNEL_ARG_DECL
#define SM90_MOE_PROF_CORE_ARG_DECL
#define SM90_MOE_PROF_KERNEL_ARG_PASS

#define SM90_MOE_PROF_CTA_ENTRY(...)                  ((void)0)
#define SM90_MOE_PROF_AFTER_CTA_INIT(...)             ((void)0)
#define SM90_MOE_PROF_DISP_OPEN(...)                  ((void)0)
#define SM90_MOE_PROF_SPLIT_L2_PROLOGUE_BEGIN(...)    ((void)0)
#define SM90_MOE_PROF_SPLIT_L2_PROLOGUE_END(...)      ((void)0)
#define SM90_MOE_PROF_DISP_CLEANUP_BEGIN(...)         ((void)0)
#define SM90_MOE_PROF_DISP_CLEANUP_END(...)           ((void)0)
#define SM90_MOE_PROF_DISP_BAR3_END(...)              ((void)0)
#define SM90_MOE_PROF_DISP_CLOSE(...)                 ((void)0)
#define SM90_MOE_PROF_NOTIFY_BEGIN(...)               ((void)0)
#define SM90_MOE_PROF_BEFORE_BAR1(...)                ((void)0)
#define SM90_MOE_PROF_AFTER_BAR1(...)                 ((void)0)
#define SM90_MOE_PROF_BEFORE_PULL(...)                ((void)0)
#define SM90_MOE_PROF_AFTER_PULL(...)                 ((void)0)
#define SM90_MOE_PROF_HEAD_PULL_BEGIN(...)            ((void)0)
#define SM90_MOE_PROF_HEAD_PULL_END(...)              ((void)0)
#define SM90_MOE_PROF_ROLE_PHASE_BEGIN(...)           ((void)0)
#define SM90_MOE_PROF_ROLE_PHASE_END(...)             ((void)0)
#define SM90_MOE_PROF_ROLE_SYNC_BEGIN(...)            ((void)0)
#define SM90_MOE_PROF_ROLE_SYNC_END(...)              ((void)0)
#define SM90_MOE_PROF_INTERLEAVE_TILE_BEGIN(...)      ((void)0)
#define SM90_MOE_PROF_INTERLEAVE_TILE_END(...)        ((void)0)
#define SM90_MOE_PROF_DISP_SCAT_BEGIN(...)            ((void)0)
#define SM90_MOE_PROF_DISP_SCAT_END(...)              ((void)0)
#define SM90_MOE_PROF_DISP_COMB_BEGIN(...)            ((void)0)
#define SM90_MOE_PROF_DISP_COMB_END(...)              ((void)0)
#define SM90_MOE_PROF_TMA_OPEN(...)                   ((void)0)
#define SM90_MOE_PROF_TMA_CLOSE(...)                  ((void)0)
#define SM90_MOE_PROF_TMA_COMB_BEGIN(...)             ((void)0)
#define SM90_MOE_PROF_TMA_COMB_END(...)               ((void)0)
#define SM90_MOE_PROF_TMA_A_COUNT_TILE(...)           ((void)0)
#define SM90_MOE_PROF_TMA_TILE_LOAD_BEGIN(...)        ((void)0)
#define SM90_MOE_PROF_TMA_TILE_LOAD_END(...)          ((void)0)
#define SM90_MOE_PROF_TILE_MMA_BEGIN(...)             ((void)0)
#define SM90_MOE_PROF_TILE_MMA_END(...)               ((void)0)
#define SM90_MOE_PROF_TILE_STORE_BEGIN(...)           ((void)0)
#define SM90_MOE_PROF_TILE_STORE_END(...)             ((void)0)
#define SM90_MOE_PROF_MATH_OPEN(...)                  ((void)0)
#define SM90_MOE_PROF_MATH_CLOSE(...)                 ((void)0)
#define SM90_MOE_PROF_BEFORE_BAR2(...)                ((void)0)
#define SM90_MOE_PROF_AFTER_BAR2(...)                 ((void)0)
#define SM90_MOE_PROF_COMBINE_BEGIN(...)              ((void)0)
#define SM90_MOE_PROF_CHUNKED_COMBINE_BEGIN(...)      ((void)0)
#define SM90_MOE_PROF_COMBINE_END_AND_CLOSE(...)      ((void)0)

#endif  // SM90_MOE_PROF

}  // namespace deep_gemm
