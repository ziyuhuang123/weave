#pragma once

#include <weave/sm90/fp8_types.cuh>
#include <weave/sm103/dispatch_stage.cuh>
#include <weave/sm103/gemm1_swiglu_stage.cuh>
#include <weave/sm103/gemm2_stage.cuh>
#include <weave/sm103/ring_buffer.cuh>

namespace weave {
namespace sm90 {

using sm103::BoundedRingBuffer;
using sm103::L2KBlockDependency;
using sm103::dispatch_plan;
using sm103::gemm1_swiglu_into_ring;
using sm103::gemm2_consume_ring;
using sm103::reg_pull_per_lane;
using sm103::reg_pull_supported;

// 448-level FP8 fake quantization, exactly the weave.testing.oracle contract:
// round-half-even on v/scale, clipped to [-448, 448], then scaled back.
SM90_HD float fp8_round(float v) {
#if defined(__CUDACC__)
    return rintf(v);
#else
    return __builtin_rintf(v);
#endif
}

SM90_HD float fp8_quant(float v, float scale) {
    if (!(scale > 0.0f)) return v;
    float q = fp8_round(v / scale);
    if (q > 448.0f) q = 448.0f;
    if (q < -448.0f) q = -448.0f;
    return q * scale;
}

// The dispatch pull is also the FP8 store: a routed row is fp8-representable
// before GEMM1 reads it. Dedup only rewrites the source row, so m_out == r_in.
SM90_HD int dispatch_expert_rows(const float* x, int hidden, const int* route, int off,
                                 int count, int dedup, float scale, float* out,
                                 int* unique_tokens, int* expand) {
    int unique = dispatch_plan(route, off, count, dedup, unique_tokens, expand);
    for (int j = 0; j < count; ++j) {
        const float* src = x + static_cast<long long>(unique_tokens[expand[j]]) * hidden;
        float* dst = out + static_cast<long long>(j) * hidden;
        for (int k = 0; k < hidden; ++k) dst[k] = fp8_quant(src[k], scale);
    }
    return unique;
}

// Stage 2: GEMM1 + SwiGLU writes the tile into its FC1 -> FC2 ring slot.
SM90_HD bool gemm1_fp8_into_ring(const BoundedRingBuffer& ring, int tile,
                                 const float* tokens, int m, int hidden, int inter,
                                 const float* w1, const float* w3) {
    return gemm1_swiglu_into_ring(ring, tile, tokens, m, hidden, inter, w1, w3);
}

// Stage 3: GEMM2 consumes that same slot once the producer published it.
SM90_HD bool gemm2_fp8_from_ring(const BoundedRingBuffer& ring, int tile, int m, int inter,
                                 int out_dim, const float* w2, float* out) {
    return gemm2_consume_ring(ring, tile, m, inter, out_dim, w2, out);
}

}  // namespace sm90
}  // namespace weave

#ifdef __CUDACC__
namespace weave {
namespace sm90 {

// Warp-cooperative quantized pull: REGS floats per lane, staged through eight
// registers so the hard 0-spill budget survives every bucket.
template <int REGS>
SM90_DEVICE void pull_row_warp(const float* src, float* dst, int n, float scale) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int chunk = 32 * REGS;
    for (int base = warp * chunk; base < n; base += warps * chunk) {
        const int idx = base + lane * REGS;
        if (idx + REGS <= n) {
            float v[8];
#pragma unroll
            for (int g = 0; g < REGS; g += 8) {
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = fp8_quant(src[idx + g + i], scale);
#pragma unroll
                for (int i = 0; i < 8; ++i) dst[idx + g + i] = v[i];
            }
        } else {
            for (int i = 0; idx + i < n; ++i) dst[idx + i] = fp8_quant(src[idx + i], scale);
        }
    }
}

// One expert block: thread 0 plans the dedup, every warp pulls a routed row.
SM90_DEVICE int dispatch_block(const float* x, int hidden, const int* route, int off,
                               int rows, int dedup, float scale, int reg_bytes,
                               float* out, int* unique_tokens, int* expand) {
    __shared__ int unique;
    if (threadIdx.x == 0) {
        unique = dispatch_plan(route, off, rows, dedup, unique_tokens, expand);
    }
    __syncthreads();
    for (int j = 0; j < rows; ++j) {
        const float* src = x + static_cast<long long>(unique_tokens[expand[j]]) * hidden;
        float* dst = out + static_cast<long long>(j) * hidden;
        switch (reg_bytes) {
            case 1024: pull_row_warp<8>(src, dst, hidden, scale); break;
            case 2048: pull_row_warp<16>(src, dst, hidden, scale); break;
            case 4096: pull_row_warp<32>(src, dst, hidden, scale); break;
            default: break;
        }
    }
    return unique;
}

SM90_GLOBAL void dispatch_stage_kernel(const float* x, int hidden, const int* route,
                                       const int* offsets, int n_experts, int dedup,
                                       int reg_bytes, float scale, float* out,
                                       int* unique, int* expand, int* unique_counts) {
    int e = blockIdx.x;
    if (e >= n_experts) return;
    int off = offsets[e];
    int unique_count = dispatch_block(x, hidden, route, off, offsets[e + 1] - off, dedup,
                                      scale, reg_bytes,
                                      out + static_cast<long long>(off) * hidden,
                                      unique + off, expand + off);
    if (threadIdx.x == 0) unique_counts[e] = unique_count;
}

SM90_GLOBAL void gemm1_stage_kernel(const float* dispatch_out, int off, int row0, int rows,
                                    int hidden, int inter, const float* w1, const float* w3,
                                    float* ring_data, int* ring_state, int slots, int stride,
                                    int tile) {
    BoundedRingBuffer ring{ring_data, stride, slots, L2KBlockDependency{ring_state, slots}};
    const float* tokens = dispatch_out + static_cast<long long>(off + row0) * hidden;
    gemm1_fp8_into_ring(ring, tile, tokens, rows, hidden, inter, w1, w3);
}

SM90_GLOBAL void gemm2_stage_kernel(int off, int row0, int rows, int hidden, int inter,
                                    const float* w2, float* ring_data, int* ring_state,
                                    int slots, int stride, float* expert_out, int tile) {
    BoundedRingBuffer ring{ring_data, stride, slots, L2KBlockDependency{ring_state, slots}};
    gemm2_fp8_from_ring(ring, tile, rows, inter, hidden, w2,
                        expert_out + static_cast<long long>(off + row0) * hidden);
}

}  // namespace sm90
}  // namespace weave
#endif
