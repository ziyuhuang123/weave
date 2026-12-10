#pragma once

__device__ __forceinline__ uint64_t sm90_weave_prof_globaltimer_ns() {
    uint64_t ts;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ts));
    return ts;
}

__device__ __forceinline__ uint32_t sm90_weave_prof_smid() {
    uint32_t s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

__device__ __forceinline__ uint32_t sm90_weave_prof_pack_tile_aux(
    const bool is_l1, const uint32_t expert_idx, const uint32_t m_blk, const uint32_t n_blk) {
    return ((is_l1 ? 0u : 1u) << 31) |
           ((expert_idx & 0x7fu) << 24) |
           ((m_blk & 0xfffu) << 12) |
           (n_blk & 0xfffu);
}

__device__ __forceinline__ void sm90_weave_prof_emit_rec(
    WeaveSm90ProfLaunchSlot* __restrict__ slot,
    const uint32_t sm_idx,
    const uint32_t track_id,
    const uint64_t ts,
    const uint32_t tag,
    const uint32_t aux) {
    if (slot == nullptr) return;
    if (sm_idx >= kWeaveSm90ProfMaxSMs || track_id >= kWeaveSm90ProfNumTracks) {
        atomicOr(&slot->overflow_flags, 2u);
        return;
    }
    uint32_t idx = slot->sm[sm_idx].track_cursors[track_id];
    if (idx < kWeaveSm90ProfTrackCap) {
        WeaveSm90FiRec* dst = &slot->events[sm_idx][track_id][idx];
        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(dst),
                        "r"(static_cast<uint32_t>(ts)),
                        "r"(static_cast<uint32_t>(ts >> 32)),
                        "r"(tag),
                        "r"(aux));
        slot->sm[sm_idx].track_cursors[track_id] = idx + 1u;
    } else if (idx == kWeaveSm90ProfTrackCap) {
        atomicOr(&slot->overflow_flags, 1u);
        slot->sm[sm_idx].track_cursors[track_id] = idx + 1u;
    }
}

__device__ __forceinline__ void sm90_weave_prof_emit_now(
    WeaveSm90ProfLaunchSlot* __restrict__ slot,
    const uint32_t sm_idx,
    const uint32_t track_id,
    const uint32_t tag,
    const uint32_t aux) {
    if (slot == nullptr) return;
    const uint64_t ts = sm90_weave_prof_globaltimer_ns();
    sm90_weave_prof_emit_rec(slot, sm_idx, track_id, ts, tag, aux);
}

#define SM90_MOE_PROF_KERNEL_ARG_DECL , uint64_t* const sm90_weave_prof_raw_ptr
#define SM90_MOE_PROF_CORE_ARG_DECL   , uint64_t* const sm90_weave_prof_raw_ptr
#define SM90_MOE_PROF_KERNEL_ARG_PASS , sm90_weave_prof_raw_ptr

#define SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT) \
    ((sm90_weave_prof_raw_ptr == nullptr) ? nullptr : \
     (&reinterpret_cast<WeaveSm90ProfDeviceBuffer*>(sm90_weave_prof_raw_ptr)->slots[ \
         (MegaMoEPhaseT::runs_linear2 && !MegaMoEPhaseT::runs_linear1) ? 1 : 0]))

#define SM90_MOE_PROF_CTA_ENTRY(MegaMoEPhaseT, sm_idx_, tid_, num_tokens_) \
    do { \
        if ((tid_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            _sl->sm[(sm_idx_)].physical_smid = (1ull << 32) | static_cast<uint64_t>(sm90_weave_prof_smid()); \
            _sl->sm[(sm_idx_)].t_cta_entry = _ts; \
            if ((sm_idx_) == 0u) { \
                _sl->magic = kWeaveSm90ProfMagic; \
                _sl->version = kWeaveSm90ProfVersion; \
                _sl->phase_kind = MegaMoEPhaseT::is_fused ? 3u : (MegaMoEPhaseT::runs_linear1 ? 1u : 2u); \
                _sl->grid_sms = kNumSMs; \
                _sl->num_disp_threads = kNumDispatchThreads; \
                _sl->num_epi_threads = kNumEpilogueThreads; \
                _sl->block_m = BLOCK_M; \
                _sl->block_n = BLOCK_N; \
                _sl->block_k = BLOCK_K; \
                _sl->num_stages = kNumStages; \
                _sl->prof_level = static_cast<uint32_t>(SM90_MOE_PROF); \
                _sl->num_tokens_arg = (num_tokens_); \
            } \
        } \
    } while (0)

#define SM90_MOE_PROF_AFTER_CTA_INIT(MegaMoEPhaseT, sm_idx_, tid_) \
    do { \
        if ((tid_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            _sl->sm[(sm_idx_)].t_after_cta_init = sm90_weave_prof_globaltimer_ns(); \
        } \
    } while (0)

// Role 1 (Dispatch) macros
#define SM90_MOE_PROF_DISP_OPEN(MegaMoEPhaseT, sm_idx_, warp_idx_, lane_idx_, num_disp_warps_) \
    do { \
        if ((lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            if ((warp_idx_) == 0u) { \
                const uint64_t _t0 = _sl->sm[(sm_idx_)].t_cta_entry; \
                sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, \
                    _t0 ? _t0 : sm90_weave_prof_globaltimer_ns(), \
                    kWeaveSm90FiTagOpen | kWeaveSm90ProfTrackDispW0, sm90_weave_prof_smid()); \
            } else if ((num_disp_warps_) > 1u && (warp_idx_) + 1u == (num_disp_warps_)) { \
                sm90_weave_prof_emit_now(_sl, (sm_idx_), kWeaveSm90ProfTrackDispWLast, \
                    kWeaveSm90FiTagOpen | kWeaveSm90ProfTrackDispWLast, sm90_weave_prof_smid()); \
            } \
        } \
    } while (0)

#define SM90_MOE_PROF_SPLIT_L2_PROLOGUE_BEGIN(MegaMoEPhaseT, sm_idx_, warp_idx_, lane_idx_) \
    do { \
        if ((warp_idx_) == 0u && (lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            sm90_weave_prof_emit_now(SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT), (sm_idx_), kWeaveSm90ProfTrackDispW0, \
                kWeaveSm90EvCompute, 2u); \
        } \
    } while (0)

#define SM90_MOE_PROF_SPLIT_L2_PROLOGUE_END(MegaMoEPhaseT, sm_idx_, warp_idx_, lane_idx_) \
    do { \
        if ((warp_idx_) == 0u && (lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            _sl->sm[(sm_idx_)].t_l2_disp_prologue_end = _ts; \
            sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, _ts, kWeaveSm90EvCompute | kWeaveSm90FiTagEnd, 2u); \
            sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, _ts, kWeaveSm90EvBarrier, 2u); \
        } \
    } while (0)

#define SM90_MOE_PROF_DISP_CLEANUP_BEGIN(MegaMoEPhaseT, sm_idx_, warp_idx_, lane_idx_, from_wait_barrier_) \
    do { \
        if ((warp_idx_) == 0u && (lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            _sl->sm[(sm_idx_)].t_cleanup_start = _ts; \
            if (from_wait_barrier_) { \
                sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, _ts, kWeaveSm90EvBarrier | kWeaveSm90FiTagEnd, 2u); \
            } \
            sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, _ts, kWeaveSm90EvDispatch, 2u); \
        } \
    } while (0)

#define SM90_MOE_PROF_DISP_CLEANUP_END(MegaMoEPhaseT, sm_idx_, warp_idx_, lane_idx_) \
    do { \
        if ((warp_idx_) == 0u && (lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            _sl->sm[(sm_idx_)].t_cleanup_end = _ts; \
            sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, _ts, kWeaveSm90EvDispatch | kWeaveSm90FiTagEnd, 2u); \
            sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, _ts, kWeaveSm90EvCommunication, 3u); \
        } \
    } while (0)

#define SM90_MOE_PROF_DISP_BAR3_END(MegaMoEPhaseT, sm_idx_, warp_idx_, lane_idx_) \
    do { \
        if ((warp_idx_) == 0u && (lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            _sl->sm[(sm_idx_)].t_after_nvlink_bar3 = _ts; \
            sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, _ts, kWeaveSm90EvCommunication | kWeaveSm90FiTagEnd, 3u); \
        } \
    } while (0)

#define SM90_MOE_PROF_DISP_CLOSE(MegaMoEPhaseT, sm_idx_, warp_idx_, lane_idx_, num_disp_warps_) \
    do { \
        if ((lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            if ((warp_idx_) == 0u) { \
                sm90_weave_prof_emit_now(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, kWeaveSm90FiTagClose, 0u); \
            } else if ((num_disp_warps_) > 1u && (warp_idx_) + 1u == (num_disp_warps_)) { \
                sm90_weave_prof_emit_now(_sl, (sm_idx_), kWeaveSm90ProfTrackDispWLast, kWeaveSm90FiTagClose, 0u); \
            } \
        } \
    } while (0)

#define SM90_MOE_PROF_NOTIFY_BEGIN(MegaMoEPhaseT, sm_idx_, warp_idx_, lane_idx_) \
    do { \
        if ((warp_idx_) == 0u && (lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            const uint64_t _t0 = _sl->sm[(sm_idx_)].t_cta_entry; \
            sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, \
                _t0 ? _t0 : sm90_weave_prof_globaltimer_ns(), kWeaveSm90EvDispatch, 1u); \
        } \
    } while (0)

#define SM90_MOE_PROF_BEFORE_BAR1(MegaMoEPhaseT, sm_idx_, warp_idx_, lane_idx_) \
    do { \
        if ((warp_idx_) == 0u && (lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            _sl->sm[(sm_idx_)].t_before_nvlink_bar1 = _ts; \
            sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, _ts, kWeaveSm90EvDispatch | kWeaveSm90FiTagEnd, 1u); \
            sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, _ts, kWeaveSm90EvCommunication, 1u); \
        } \
    } while (0)

#define SM90_MOE_PROF_AFTER_BAR1(MegaMoEPhaseT, sm_idx_, warp_idx_, lane_idx_) \
    do { \
        if ((warp_idx_) == 0u && (lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            _sl->sm[(sm_idx_)].t_after_nvlink_bar1 = _ts; \
            sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, _ts, kWeaveSm90EvCommunication | kWeaveSm90FiTagEnd, 1u); \
            sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, _ts, kWeaveSm90EvCompute, 1u); \
        } \
    } while (0)

#define SM90_MOE_PROF_BEFORE_PULL(MegaMoEPhaseT, sm_idx_, warp_idx_, lane_idx_, num_disp_warps_) \
    do { \
        if ((lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            if ((warp_idx_) == 0u) { \
                _sl->sm[(sm_idx_)].t_before_pull = _ts; \
                _sl->sm[(sm_idx_)].t_disp_pull_start_min = _ts; \
                sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, _ts, kWeaveSm90EvCompute | kWeaveSm90FiTagEnd, 1u); \
                sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, _ts, kWeaveSm90EvCommunication, 2u); \
            } else if ((num_disp_warps_) > 1u && (warp_idx_) + 1u == (num_disp_warps_)) { \
                sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispWLast, _ts, kWeaveSm90EvCommunication, 2u); \
            } \
        } \
    } while (0)

// v10 all-warp Head Dispatch: a NON-dispatch warp (TMA-A / TMA-B / Math+Epi WG)
// pulling its opening token(s) reports one "communication / pull" span (aux=2,
// the same Dispatch_Pull stage as the dispatch warps) on its own role track.
#define SM90_MOE_PROF_HEAD_PULL_BEGIN(MegaMoEPhaseT, sm_idx_, track_, emit_) \
    do { \
        if ((emit_) && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            sm90_weave_prof_emit_rec(SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT), (sm_idx_), (track_), \
                              sm90_weave_prof_globaltimer_ns(), kWeaveSm90EvCommunication, 2u); \
        } \
    } while (0)

#define SM90_MOE_PROF_HEAD_PULL_END(MegaMoEPhaseT, sm_idx_, track_, emit_) \
    do { \
        if ((emit_) && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            sm90_weave_prof_emit_rec(SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT), (sm_idx_), (track_), \
                              sm90_weave_prof_globaltimer_ns(), kWeaveSm90EvCommunication | kWeaveSm90FiTagEnd, 2u); \
        } \
    } while (0)

#define SM90_MOE_PROF_AFTER_PULL(MegaMoEPhaseT, sm_idx_, warp_idx_, lane_idx_, num_disp_warps_, is_fused_) \
    do { \
        if ((lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            atomicMax(reinterpret_cast<unsigned long long*>(&_sl->sm[(sm_idx_)].t_disp_pull_end_max), \
                      static_cast<unsigned long long>(_ts)); \
            if ((warp_idx_) == 0u) { \
                _sl->sm[(sm_idx_)].t_after_pull_w0 = _ts; \
                sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, _ts, kWeaveSm90EvCommunication | kWeaveSm90FiTagEnd, 2u); \
                if (is_fused_) { \
                    sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, _ts, kWeaveSm90EvBarrier, 2u); \
                } \
            } else if ((num_disp_warps_) > 1u && (warp_idx_) + 1u == (num_disp_warps_)) { \
                _sl->sm[(sm_idx_)].t_disp_wlast_after_pull = _ts; \
                sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispWLast, _ts, kWeaveSm90EvCommunication | kWeaveSm90FiTagEnd, 2u); \
            } \
        } \
    } while (0)

