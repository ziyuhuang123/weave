#pragma once

#include <weave/sm90/fp8_types.cuh>
#include <weave/sm90/dispatch_gemm_fp8.cuh>
#include <weave/sm90/scatter_combine_fp8.cuh>

namespace weave {
namespace sm90 {

using sm103::formula_task_at;
using sm103::formula_task_count;
using sm103::Sm0FifoScheduler;
using sm103::v_head_exit_task;

// Everything the plugin needs beyond DeviceWeaveArgs: the expert-major routing,
// stage scratch, the tile-wide ring geometry, and the FP8 contract fields.
struct Sm90Context {
    DeviceWeaveArgs args;
    unsigned int tag;
    int mma_code;
    const int* m_e;
    const int* route;
    const int* offsets;
    int* unique;
    int* expand;
    float* dispatch_out;
    int* chunk_signal;
    int* queue_slots;
    int* queue_head;
    int* queue_tail;
    int queue_capacity;
    int stride;
    float x_scale;
    float w_scale;
};

}  // namespace sm90
}  // namespace weave

#ifdef __CUDACC__
namespace weave {
namespace sm90 {

// One scheduled tile: Dispatch -> GEMM1+SwiGLU -> GEMM2 -> Scatter+Combine.
SM90_DEVICE void execute_tile(const Sm90Context& ctx, const DeviceWeaveArgs& a, int task) {
    int n_experts = static_cast<int>(a.n_experts);
    int expert = 0, tile = 0;
    if (!formula_task_at(ctx.m_e, n_experts, task, &expert, &tile)) return;
    int off = ctx.offsets[expert];
    int m = ctx.m_e[expert];
    int block_m = wgmma_tile_for_m(m).block_m;
    int row0 = tile * block_m;
    int rows = m - row0;
    if (rows > block_m) rows = block_m;
    int hidden = static_cast<int>(a.hidden), inter = static_cast<int>(a.inter);
    dispatch_block(a.x.data, hidden, ctx.route, off + row0, rows,
                   static_cast<int>(a.dedup_mode), ctx.x_scale,
                   static_cast<int>(a.reg_pull_bytes),
                   ctx.dispatch_out + static_cast<long long>(off + row0) * hidden,
                   ctx.unique + off + row0, ctx.expand + off + row0);
    BoundedRingBuffer ring{a.ring_data, ctx.stride, static_cast<int>(a.ring_slots),
                           L2KBlockDependency{a.ring_state,
                                              static_cast<int>(a.ring_slots)}};
    const float* w1e = a.w1.data + static_cast<long long>(expert) * hidden * inter;
    const float* w3e = a.w3.data + static_cast<long long>(expert) * hidden * inter;
    const float* w2e = a.w2.data + static_cast<long long>(expert) * inter * hidden;
    const float* tokens = ctx.dispatch_out + static_cast<long long>(off + row0) * hidden;
    if (!gemm1_fp8_into_ring(ring, task, tokens, rows, hidden, inter, w1e, w3e)) return;
    float* expert_out = a.expert_out + static_cast<long long>(off + row0) * hidden;
    if (!gemm2_fp8_from_ring(ring, task, rows, inter, hidden, w2e, expert_out)) return;
    int warps = blockDim.x >> 5;
    if (warps == 0) return;
    int owner = resolve_owner(static_cast<int>(a.scatter_owner_code),
                              static_cast<int>(a.comm_sms));
    if (owner_epilogue_only(owner)) {
        for (int r = threadIdx.x >> 5; r < rows; r += warps) {
            int token = ctx.route[off + row0 + r];
            float weight = a.gates.data ? a.gates.data[token] : 1.0f;
            combine_row_coop(a.out.data + static_cast<long long>(token) * hidden,
                             expert_out + static_cast<long long>(r) * hidden,
                             hidden, weight, threadIdx.x & 31);
        }
    } else if ((threadIdx.x >> 5) == 0) {
        sm103::ScatterQueue queue{ctx.queue_slots, ctx.queue_head, ctx.queue_tail,
                                  ctx.queue_capacity};
        for (int r = threadIdx.x; r < rows; r += 32) queue.push(off + row0 + r);
        int routed_row = 0;
        while (queue.pop(&routed_row)) {
            int token = ctx.route[routed_row];
            float weight = a.gates.data ? a.gates.data[token] : 1.0f;
            combine_row_coop(a.out.data + static_cast<long long>(token) * hidden,
                             a.expert_out + static_cast<long long>(routed_row) * hidden,
                             hidden, weight, threadIdx.x & 31);
        }
    }
}

// formula: static prefix sweep. sm0_fifo: cooperative V_head prefix, then the
// SM0 dynamic FIFO filled by the launcher with exactly the post-head task ids.
SM90_GLOBAL void weave_sm90_megakernel(Sm90Context ctx) {
    DeviceWeaveArgs a = ctx.args;
    if (a.magic != sm103::kAbiMagic || !fp8_abi_valid(ctx.tag, ctx.mma_code)) return;
    int n_experts = static_cast<int>(a.n_experts);
    int total = formula_task_count(ctx.m_e, n_experts);
    int head = v_head_exit_task(static_cast<int>(a.v_head), total);
    for (int task = blockIdx.x; task < head; task += gridDim.x) {
        execute_tile(ctx, a, task);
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
            execute_tile(ctx, a, task_slot);
            __syncthreads();
        }
    } else {
        for (int task = head + blockIdx.x; task < total; task += gridDim.x) {
            execute_tile(ctx, a, task);
        }
    }
    int g = static_cast<int>(a.ready_group);
    if (blockIdx.x == 0 && threadIdx.x < 32) {
        for (int t = threadIdx.x * g; t < static_cast<int>(a.n_tokens); t += 32 * g) {
            signal_chunk(ctx.chunk_signal, t, g);
        }
    }
}

}  // namespace sm90
}  // namespace weave
#endif
