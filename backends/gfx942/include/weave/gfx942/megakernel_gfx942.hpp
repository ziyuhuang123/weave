#pragma once

#include <weave/gfx942/fp8_stages.hpp>

namespace weave {
namespace gfx942 {
// Five block-M buckets, aligned with the gfx942 tau LUT 16/32/64/128/256.
GFX942_HD int block_m_for(int m) {
    if (m <= 16) return 16;
    if (m <= 32) return 32;
    if (m <= 64) return 64;
    if (m <= 128) return 128;
    return 256;
}
GFX942_HD int formula_task_count(const int* m_e, int n_experts) {
    int total = 0;
    for (int e = 0; e < n_experts; ++e) {
        if (m_e[e] > 0) total += (m_e[e] + block_m_for(m_e[e]) - 1) / block_m_for(m_e[e]);
    }
    return total;
}
GFX942_HD bool formula_task_at(const int* m_e, int n_experts, int index, int* expert,
                               int* tile) {
    for (int e = 0; e < n_experts && index >= 0; ++e) {
        int bm = block_m_for(m_e[e]);
        int tiles = m_e[e] > 0 ? (m_e[e] + bm - 1) / bm : 0;
        if (index < tiles) {
            *expert = e;
            *tile = index;
            return true;
        }
        index -= tiles;
    }
    return false;
}
// SM0 dynamic FIFO: the launcher enqueues exactly the post-head task ids.
struct ScatterFifo {
    int* slots;
    int* head;
    int* tail;
    int capacity;
    GFX942_HD bool push(int value) const {
        int h = *head;
        int t = *tail;
        if (capacity <= 0 || h - t >= capacity) return false;
        slots[h % capacity] = value;
        *head = h + 1;
        return true;
    }
    GFX942_HD bool pop(int* value) const {
        int t = *tail;
        if (t == *head) return false;
        *value = slots[t % capacity];
        *tail = t + 1;
        return true;
    }
};
// Everything beyond the packed ABI: expert schedule, routing, stage scratch and
// the SM0 queue. Every pointer is bound by the launcher.
struct MegakernelContext {
    DeviceGfx942Args args;
    const int* m_e;
    const int* route;
    const int* offsets;
    int* unique;
    int* expand;
    float* dispatch_out;
    float* routed;
    float* comm_out;
    int* chunk_signal;
    int* queue_slots;
    int* queue_head;
    int* queue_tail;
    int queue_capacity;
    int ring_stride;
};
GFX942_HD void combine_rows(const DeviceGfx942Args& a, const int* route,
                            const float* routed, int row_base, int rows, int hidden) {
    for (int r = 0; r < rows; ++r) {
        int token = route[row_base + r];
        float weight = a.gates.data ? a.gates.data[token] : 1.0f;
        float* dst = a.out.data + static_cast<long long>(token) * hidden;
        const float* src = routed + static_cast<long long>(r) * hidden;
        for (int k = 0; k < hidden; ++k) dst[k] += weight * src[k];
    }
}
// One scheduled tile: xGMI pull -> GEMM1+SwiGLU ring -> GEMM2 -> binary Scatter.
GFX942_HD int execute_tile(MegakernelContext& ctx, int task) {
    const DeviceGfx942Args& a = ctx.args;
    int expert = 0, tile = 0;
    if (!formula_task_at(ctx.m_e, static_cast<int>(a.n_experts), task, &expert, &tile)) {
        return 0;
    }
    int m = ctx.m_e[expert], block_m = block_m_for(m), row0 = tile * block_m;
    int rows = m - row0;
    if (rows > block_m) rows = block_m;
    int off = ctx.offsets[expert];
    int hidden = static_cast<int>(a.hidden), inter = static_cast<int>(a.inter);
    fp8_xgmi_pull(a.x.data, hidden, ctx.route, off, m, static_cast<int>(a.dedup_mode),
                  static_cast<int>(a.reg_pull_bytes),
                  ctx.dispatch_out + static_cast<long long>(off) * hidden,
                  ctx.unique + off, ctx.expand + off);
    if (rows <= 0) return 1;
    Fp8Ring ring{a.ring_data, ctx.ring_stride, static_cast<int>(a.ring_slots),
                 a.ring_state};
    const float* tokens = ctx.dispatch_out + static_cast<long long>(off + row0) * hidden;
    const float* w1e = a.w1.data + static_cast<long long>(expert) * hidden * inter;
    const float* w3e = a.w3.data + static_cast<long long>(expert) * hidden * inter;
    const float* w2e = a.w2.data + static_cast<long long>(expert) * inter * hidden;
    if (!fp8_gemm1_into_ring(ring, task, tokens, rows, hidden, inter, w1e, w3e)) return -1;
    float* routed = ctx.routed + static_cast<long long>(off + row0) * hidden;
    if (!fp8_gemm2_consume_ring(ring, task, rows, inter, hidden, w2e, routed)) return -2;
    const float* writeback = routed;
    if (static_cast<int>(a.scatter_owner_code) != 1) {
        float* staged = ctx.comm_out + static_cast<long long>(off + row0) * hidden;
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < hidden; ++k) {
                staged[static_cast<long long>(r) * hidden + k] =
                    routed[static_cast<long long>(r) * hidden + k];
            }
        }
        writeback = staged;
    }
    combine_rows(a, ctx.route, writeback, off + row0, rows, hidden);
    return 1;
}
}  // namespace gfx942
}  // namespace weave

#ifdef __HIPCC__
namespace weave {
namespace gfx942 {
// Unified gfx942 megakernel: V_head prefix, then formula sweep or SM0 FIFO.
GFX942_GLOBAL void weave_gfx942_megakernel(MegakernelContext ctx) {
    DeviceGfx942Args a = ctx.args;
    if (a.magic != kAbiMagic || threadIdx.x != 0) return;
    int total = formula_task_count(ctx.m_e, static_cast<int>(a.n_experts));
    int head = static_cast<int>(a.v_head);
    if (head > total) head = total;
    if (head < 0) head = 0;
    for (int task = blockIdx.x; task < head; task += gridDim.x) execute_tile(ctx, task);
    if (a.scheduler_mode == 1) {
        ScatterFifo fifo{ctx.queue_slots, ctx.queue_head, ctx.queue_tail,
                         ctx.queue_capacity};
        int task = 0;
        while (fifo.pop(&task)) execute_tile(ctx, task);
    } else {
        for (int task = head + blockIdx.x; task < total; task += gridDim.x) {
            execute_tile(ctx, task);
        }
    }
    if (blockIdx.x == 0) {
        for (int t = 0; t < static_cast<int>(a.n_tokens); t += static_cast<int>(a.g)) {
            fp8_signal_chunk(ctx.chunk_signal, t, static_cast<int>(a.g));
        }
    }
}
}  // namespace gfx942
}  // namespace weave
#endif