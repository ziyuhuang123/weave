#pragma once
extern "C" __global__ void __launch_bounds__(512,1)
v1864_ov1_runtime_roles(V983Envelope envelope) {
  // ABI-preserving on-demand kernarg access: the by-value parameter keeps the
  // frozen 800-byte kernarg layout, but fields are read through the kernarg
  // segment pointer so uniform values lower to s_load (SGPR) on demand instead
  // of being eagerly copied into VGPRs.  This frees VGPRs for the fused GEMM.
  (void)envelope;
  const V983Envelope* envp =
      reinterpret_cast<const V983Envelope*>(__builtin_amdgcn_kernarg_segment_ptr());
  const WeaveDispatchExt& env = envp->base;
  const V983Ov1Ext& o = envp->ov1;
  const V964DispatchExt& e = env.base;
  const WeaveCkExt& ck = env.ck;
  const unsigned cta = blockIdx.x, tid = threadIdx.x;
  const unsigned wave = tid >> 6u;
  auto* phase_arena = g_v1262_phase_arena;
  auto* trace = (unsigned long long*)o.trace;
  // 8-0: CTAs [0, V1864_GEMM_CTAS) are 8-wave compute CUs, the last
  // V1864_8_0_COMM_CTAS CTAs (16 unless WEAVE_DISPATCH_ACTIVE_SMS names the
  // count) are dedicated 8-wave comm CUs.
  const V1864Roles roles = (WEAVE_CU_WAVE_SPLIT == 3)
      ? V1864Roles{V1864_GEMM_CTAS, V1864_GEMM_CTAS, V1864_8_0_COMM_CTAS}
      : V1864Roles{80u, 0u, 80u};
  // Fix K5: strictly enforce 80x512 persistent grid geometry BEFORE any trace access!
  if (gridDim.x != 80u || gridDim.y != 1u || gridDim.z != 1u ||
      blockDim.x != 512u || blockDim.y != 1u || blockDim.z != 1u) {
    if (cta == 0u && tid == 0u && e.error != 0u) v983_error((unsigned*)e.error, 99u);
    return;
  }
  // 6-model generalized entry guard (w5): %128 geometry, E_local<=64, K<=12.
  if(!v1864_validate_envelope_general(env, o, tid)) {
    if(tid == 0u && e.error != 0u) v983_error((unsigned*)e.error, 100u);
    return;
  }
  const unsigned long long t_entry = v983_clock();
  if(tid == 0u && trace != nullptr) trace[16u + cta * 16u + 0u] = t_entry;

  // Reset the 4-wave LDS barrier counters on EVERY CTA: all compute waves
  // (0..3) use them for the GEMM tile rendezvous.  Done while all eight waves
  // are still synchronized at entry, before the single entry s_barrier.
  weave_4wave_barrier_reset_65440(phase_arena);
  if (tid == 0u) {
    if (cta == 0u) weave_comm_st_agent_release(reinterpret_cast<unsigned*>(trace + 15u), 0u);
    v1262_publish_wait_context((unsigned*)e.error, e.rank, 1u);
#if WEAVE_CO_PROFILE
    auto* sc = weave_prof_slot(trace, cta, 0u);
    sc->t_open = t_entry;
    sc->hw_packed = weave_read_hw_packed();
    sc->cta_id = (unsigned short)cta;
    sc->role = 0u;
#endif
  }
#if WEAVE_CO_PROFILE
  if (tid == 256u) {
    auto* sm = weave_prof_slot(trace, cta, 1u);
    sm->t_open = t_entry;
    sm->hw_packed = weave_read_hw_packed();
    sm->cta_id = (unsigned short)cta;
    sm->role = 1u;
  }
#endif
  __syncthreads();  // the ONLY s_barrier in the kernel (entry rendezvous)

  const unsigned fi_wave = wave;
  FI_OPEN(fi_wave);

  // =========================================================================
  // Per-CU wave split (WEAVE_CU_WAVE_SPLIT: 0=auto, 1=0-8, 2=4-4, 3=8-0):
  //   * 0-8: 0 comm + 8 compute waves (waves 4..7 join dual-group GEMM)
  //   * 4-4: 4 comm + 4 compute waves (waves 0..3 Compute, waves 4..7 Comm)
  //   * 8-0: 8 comm + 0 compute waves on dedicated communication CUs
  // =========================================================================
  const bool is_comm_only_cu = (WEAVE_CU_WAVE_SPLIT == 3) && (cta >= roles.compute_ctas);
  // 8-0: compute CUs run 8 compute waves (waves 4..7 join GEMM right after the
  // local plan); the dedicated comm CUs never enter GEMM.
  const bool use_8wave = (WEAVE_CU_WAVE_SPLIT == 1) ? true
      : ((WEAVE_CU_WAVE_SPLIT == 3) ? !is_comm_only_cu
         : ((WEAVE_CU_WAVE_SPLIT == 2) ? false
            : (e.t_local >= ((WEAVE_AMD_8WAVE_MIN_TOK == 64) ? 8u : WEAVE_AMD_8WAVE_MIN_TOK))));
  if (wave < 4u && !is_comm_only_cu) {
    // COMPUTE half (Group 0, waves 0..3): 80-CTA parallel route plan then direct-gather GEMM1 + GEMM2.
    FI_BG(V1988_FI_PHASE, V1988_EV_ROUTE_PLAN, cta);
    const bool rp_ok = v983_route_plan_parallel_80cta(env, o, phase_arena);
    FI_EG(V1988_FI_PHASE, V1988_EV_ROUTE_PLAN, cta);
    if (!rp_ok) {
      FI_CLOSE();
      return;
    }
#if WEAVE_OVERLAP_PIPELINE == 0
    // Bulk-synchronous (-S-T ablation): wait for all local dispatch waves (320) across all 8 ranks
    // by waiting for all source slots in recv_payload_ready before starting GEMM1!
    {
      const auto* srows = reinterpret_cast<const unsigned*>(e.source_bucket_rows);
      const auto* rready = reinterpret_cast<const unsigned*>(o.recv_payload_ready);
      for (unsigned s = 0u; s < e.world; ++s) {
        const unsigned n_s = srows[s];
        if (n_s > 0u && tid == 0u) {
          (void)v983_wait_ge(rready + s * e.capacity + (n_s - 1u), 1u,
                             trace ? trace + 16u + cta * 16u + 14u : nullptr,
                             reinterpret_cast<unsigned*>(e.error), 203u);
        }
      }
      weave_4wave_barrier_65440(phase_arena);
    }
#endif
    if (tid == 0u && trace != nullptr) trace[16u + cta * 16u + 5u] = v983_clock();
    if (!weave_v4_group_no_error(reinterpret_cast<const unsigned*>(e.error), phase_arena)) {
      FI_CLOSE();
      return;
    }
    weave_v4_gemm1_direct(env, o, phase_arena, use_8wave FI_CTX_ARG);
    if (tid == 0u && trace != nullptr) trace[16u + cta * 16u + 6u] = v983_clock();
    if (!weave_v4_group_no_error(reinterpret_cast<const unsigned*>(e.error), phase_arena)) {
      FI_CLOSE();
      return;
    }
    weave_v4_gemm2_direct(env, o, phase_arena, use_8wave FI_CTX_ARG);
    if (tid == 0u && trace != nullptr) trace[16u + cta * 16u + 8u] = v983_clock();
#if WEAVE_OVERLAP_PIPELINE == 0
    if (tid == 0u) {
      // acq_rel RMW below publishes gemm2's output rows.
      (void)__hip_atomic_fetch_add(reinterpret_cast<unsigned*>(o.plan_flags) + 7u, 1u,
                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    }
#endif
  } else {
    // COMM half (Group 1, waves 4..7): ballot local plan + register-direct dispatch,
    // then dynamically transition into Group-1 Compute when use_8wave == true!
#if WEAVE_CU_WAVE_SPLIT == 3
    // 8-0 dedicated comm CU, waves 0..3: the 80-CTA route plan needs every CTA,
    // then these waves join the dispatch payload stream (no GEMM on this CU).
    if (wave < 4u) {
      FI_BG(V1988_FI_PHASE, V1988_EV_ROUTE_PLAN, cta);
      const bool rp_ok_comm = v983_route_plan_parallel_80cta(env, o, phase_arena);
      FI_EG(V1988_FI_PHASE, V1988_EV_ROUTE_PLAN, cta);
      if (!rp_ok_comm) {
        FI_CLOSE();
        return;
      }
    }
#endif
    v983_local_plan_4wave(env, o, roles FI_CTX_ARG);
    v983_dispatch_4wave(env, o, roles FI_CTX_ARG);
#if WEAVE_SM0_STREAM_SCHED
    // CTA 0 comm waves: dedicated ingress stream instead of GEMM group 1.
    if (cta == 0u) {
      if (weave_v4_group_no_error(reinterpret_cast<const unsigned*>(e.error), phase_arena) &&
          weave_v4_wait_eq1_agent_4wave(reinterpret_cast<const unsigned*>(o.plan_flags) + 1u,
                                  trace ? trace + 16u + 15u : nullptr,
                                  reinterpret_cast<unsigned*>(e.error), 211u, phase_arena)) {
        v1864_sm0_ingress_stream(env, o);
      }
    } else
#endif
    if (use_8wave && weave_v4_group_no_error(reinterpret_cast<const unsigned*>(e.error), phase_arena)) {
      if (weave_v4_wait_eq1_agent_4wave(reinterpret_cast<const unsigned*>(o.plan_flags) + 1u,
                                  trace ? trace + 16u + cta * 16u + 15u : nullptr,
                                  reinterpret_cast<unsigned*>(e.error), 211u, phase_arena)) {
        weave_v4_gemm1_direct(env, o, phase_arena, true FI_CTX_ARG);
        if (weave_v4_group_no_error(reinterpret_cast<const unsigned*>(e.error), phase_arena)) {
          weave_v4_gemm2_direct(env, o, phase_arena, true FI_CTX_ARG);
        }
      }
    }
  }

#if WEAVE_OVERLAP_PIPELINE == 0
  // Bulk-synchronous (-S-T ablation): wait for every GEMM CTA (80, or the
  // compute CUs under 8-0) to complete GEMM2 before Combine
  if (!weave_comm_wave_wait_ge_agent(reinterpret_cast<const unsigned*>(o.plan_flags) + 7u, V1864_GEMM_CTAS,
                               trace ? trace + 16u + cta * 16u + 14u : nullptr,
                               reinterpret_cast<unsigned*>(e.error), 214u)) {
    FI_CLOSE();
    return;
  }
#endif

  // Both halves join the hoisted/batched Combine scheduler independently.
  if (!weave_comm_wave_wait_eq1_agent(reinterpret_cast<const unsigned*>(o.plan_flags) + 1u,
                                      trace ? trace + 16u + cta * 16u + 14u : nullptr,
                                      reinterpret_cast<unsigned*>(e.error), 211u) ||
      weave_comm_ld_agent_relaxed((const unsigned*)e.error) != 0u) {
    FI_CLOSE();
    return;
  }
  if (!v1988_epilogue_finish_4wave(env, o, phase_arena FI_CTX_ARG)) {
    FI_CLOSE();
    return;
  }
  const unsigned long long t_done = v983_clock();
  if (tid == 0u) {
    trace[16u + cta * 16u + 9u] = t_done;
    trace[16u + cta * 16u + 10u] = t_done;
  }
  FI_CLOSE();
}
