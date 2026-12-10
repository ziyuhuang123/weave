#pragma once

#include <weave/sm103/abi_types.cuh>
#include <weave/sm103/dispatch_stage.cuh>
#include <weave/sm103/gemm1_swiglu_stage.cuh>
#include <weave/sm103/gemm2_stage.cuh>
#include <weave/sm103/ring_buffer.cuh>
#include <weave/sm103/scatter_combine.cuh>
#include <weave/sm103/scheduler_formula.cuh>
#include <weave/sm103/spatial_scatter.cuh>
#include <weave/sm103/temporal_sm0_fifo.cuh>

namespace weave {
namespace sm103 {

// Everything the slice needs beyond DeviceWeaveArgs: the per-expert schedule,
// the expert-major routing, stage scratch, and the SM0 FIFO handoff storage.
struct MegakernelContext {
    DeviceWeaveArgs args;
    const int* m_e;
    const int* route;
    const int* offsets;
    int* unique;
    int* expand;
    int* unique_count;
    float* dispatch_out;
    int* chunk_signal;
    int* queue_slots;
    int* queue_head;
    int* queue_tail;
    int queue_capacity;
    int g;
};

}  // namespace sm103
}  // namespace weave

#ifdef __CUDACC__
namespace weave {
namespace sm103 {

// One scheduled tile: Dispatch -> GEMM1+SwiGLU -> GEMM2 -> Scatter+Combine.
SM103_DEVICE void execute_tile(MegakernelContext& ctx, const DeviceWeaveArgs& a,
                               int task, int stride) {
    int n_experts = static_cast<int>(a.n_experts);
    int hidden = static_cast<int>(a.hidden);
    int inter = static_cast<int>(a.inter);
    int expert = 0;
    int tile = 0;
    if (!formula_task_at(ctx.m_e, n_experts, task, &expert, &tile)) return;
    int m = ctx.m_e[expert];
    int block_m = gemm1_profile_for_m(m).block_m;
    int row0 = tile * block_m;
    int rows = m - row0;
    if (rows > block_m) rows = block_m;
    int off = ctx.offsets[expert];
    dispatch_expert_rows(a.x.data, hidden, ctx.route, off, m,
                         static_cast<int>(a.dedup_mode),
                         static_cast<int>(a.reg_pull_bytes),
                         ctx.dispatch_out + static_cast<long long>(off) * hidden,
                         ctx.unique + off, ctx.expand + off,
                         ctx.unique_count + expert);
    BoundedRingBuffer ring{a.ring_data, stride, static_cast<int>(a.ring_slots),
                           L2KBlockDependency{a.ring_state,
                                              static_cast<int>(a.ring_slots)}};
    const float* w1e = a.w1.data + static_cast<long long>(expert) * hidden * inter;
    const float* w3e = a.w3.data + static_cast<long long>(expert) * hidden * inter;
    const float* w2e = a.w2.data + static_cast<long long>(expert) * inter * hidden;
    const float* tokens = ctx.dispatch_out + static_cast<long long>(off + row0) * hidden;
    if (!gemm1_swiglu_into_ring(ring, task, tokens, rows, hidden, inter, w1e, w3e)) {
        return;
    }
    float* expert_out = a.expert_out + static_cast<long long>(off + row0) * hidden;
    if (!gemm2_consume_ring(ring, task, rows, inter, hidden, w2e, expert_out)) return;
    int owner = resolve_spatial_owner(static_cast<int>(a.scatter_owner_code),
                                      static_cast<int>(a.comm_sms));
    if (scatter_owner_uses_epilogue(owner)) {
        for (int r = 0; r < rows; ++r) {
            int token = ctx.route[off + row0 + r];
            float weight = a.gates.data ? a.gates.data[token] : 1.0f;
            combine_accumulate(expert_out + static_cast<long long>(r) * hidden,
                               a.out.data + static_cast<long long>(token) * hidden,
                               hidden, weight);
        }
    } else if ((threadIdx.x >> 5) == 0) {
        ScatterQueue queue{ctx.queue_slots, ctx.queue_head, ctx.queue_tail,
                           ctx.queue_capacity};
        for (int r = threadIdx.x; r < rows; r += 32) queue.push(off + row0 + r);
        int routed_row = 0;
        while (queue.pop(&routed_row)) {
            int token = ctx.route[routed_row];
            float weight = a.gates.data ? a.gates.data[token] : 1.0f;
            combine_accumulate(a.expert_out +
                                   static_cast<long long>(routed_row) * hidden,
                               a.out.data + static_cast<long long>(token) * hidden,
                               hidden, weight);
        }
    }
}

// Vertical slice with temporal scheduling: a cooperative V_head prefix, then
// either the static formula sweep or the SM0 dynamic FIFO. The FIFO is filled by
// the launcher with exactly the post-head FormulaScheduler ids.
SM103_GLOBAL void weave_sm103_megakernel(MegakernelContext ctx) {
    DeviceWeaveArgs a = ctx.args;
    if (a.magic != kAbiMagic) return;
    int n_experts = static_cast<int>(a.n_experts);
    int inter = static_cast<int>(a.inter);
    int total = formula_task_count(ctx.m_e, n_experts);
    int stride = 0;
    for (int e = 0; e < n_experts; ++e) {
        int need = gemm1_profile_for_m(ctx.m_e[e]).block_m * inter;
        if (need > stride) stride = need;
    }
    int head = v_head_exit_task(static_cast<int>(a.v_head), total);
    for (int task = blockIdx.x; task < head; task += gridDim.x) {
        execute_tile(ctx, a, task, stride);
    }
    if (a.scheduler_mode == 1) {
        __shared__ int task_slot;
        __shared__ int has_task;
        Sm0FifoScheduler fifo{ctx.queue_slots, ctx.queue_head, ctx.queue_tail,
                              ctx.queue_capacity};
        for (;;) {
            if (threadIdx.x == 0) has_task = fifo.pop(&task_slot) ? 1 : 0;
            __syncthreads();
            if (!has_task) break;
            execute_tile(ctx, a, task_slot, stride);
            __syncthreads();
        }
    } else {
        for (int task = head + blockIdx.x; task < total; task += gridDim.x) {
            execute_tile(ctx, a, task, stride);
        }
    }
    if (blockIdx.x == 0 && threadIdx.x < 32) {
        for (int t = threadIdx.x * ctx.g; t < static_cast<int>(a.n_tokens);
             t += 32 * ctx.g) {
            scatter_signal_chunk(ctx.chunk_signal, t, ctx.g);
        }
    }
}

}  // namespace sm103
}  // namespace weave
#endif