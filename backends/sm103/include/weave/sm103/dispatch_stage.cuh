#pragma once

#include <weave/sm103/abi_types.cuh>

namespace weave {
namespace sm103 {

// 1024/2048/4096 B per 32-lane warp == 8/16/32 registers per lane. Nothing
// else is accepted: the pull granularity is a closed hardware contract.
struct DispatchPullConfig {
    int reg_bytes;

    SM103_HD bool valid() const { return reg_pull_supported(reg_bytes); }
    SM103_HD int regs_per_lane() const { return reg_pull_per_lane(reg_bytes); }
    SM103_HD int lane_bytes() const { return regs_per_lane() * 4; }
};

SM103_HD int dispatch_regs_for(int reg_bytes) {
    DispatchPullConfig cfg{reg_bytes};
    return cfg.valid() ? cfg.regs_per_lane() : 0;
}

// Stable per-expert dedup plan: unique_tokens[0..u) holds first occurrences and
// expand[j] is the local unique index used by routed row j. With dedup off the
// plan is the identity, so m_out = r_in in both modes.
SM103_HD int dispatch_plan(const int* route, int off, int count, int dedup,
                           int* unique_tokens, int* expand) {
    int unique = 0;
    for (int j = 0; j < count; ++j) {
        int token = route[off + j];
        int hit = unique;
        if (dedup) {
            for (int k = 0; k < unique; ++k) {
                if (unique_tokens[k] == token) {
                    hit = k;
                    break;
                }
            }
        }
        if (hit == unique) {
            unique_tokens[unique++] = token;
        }
        expand[j] = hit;
    }
    return unique;
}

SM103_HD int dispatch_output_rows(const int* offsets, int expert) {
    return offsets[expert + 1] - offsets[expert];
}

}  // namespace sm103
}  // namespace weave

#ifdef __CUDACC__
namespace weave {
namespace sm103 {

// Register-direct pull: each warp pulls REGS*32 floats, each lane keeps REGS
// floats. Groups of eight keep the live set small enough for a hard 0-spill
// budget while the configured chunk stays 8/16/32 registers per lane.
template <int REGS>
SM103_DEVICE void dispatch_reg_pull(const float* src, float* dst, int n) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int chunk = 32 * REGS;
    for (int base = warp * chunk; base < n; base += warps * chunk) {
        int idx = base + lane * REGS;
        if (idx + REGS <= n) {
            float v[8];
#pragma unroll
            for (int g = 0; g < REGS; g += 8) {
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = src[idx + g + i];
#pragma unroll
                for (int i = 0; i < 8; ++i) dst[idx + g + i] = v[i];
            }
        } else {
            for (int i = 0; idx + i < n; ++i) dst[idx + i] = src[idx + i];
        }
    }
}

SM103_DEVICE void dispatch_expert_rows(const float* x, int hidden, const int* route,
                                       int off, int count, int dedup, int reg_bytes,
                                       float* out, int* unique_tokens, int* expand,
                                       int* unique_count) {
    if (threadIdx.x == 0) {
        *unique_count = dispatch_plan(route, off, count, dedup, unique_tokens, expand);
    }
    __syncthreads();
    for (int j = 0; j < count; ++j) {
        const float* src = x + static_cast<long long>(unique_tokens[expand[j]]) * hidden;
        float* dst = out + static_cast<long long>(j) * hidden;
        switch (reg_bytes) {
            case 1024: dispatch_reg_pull<8>(src, dst, hidden); break;
            case 2048: dispatch_reg_pull<16>(src, dst, hidden); break;
            case 4096: dispatch_reg_pull<32>(src, dst, hidden); break;
            default: break;
        }
    }
}

SM103_GLOBAL void dispatch_stage_kernel(const float* x, int hidden, const int* route,
                                        const int* offsets, int n_experts, int dedup,
                                        int reg_bytes, float* out, int* unique_tokens,
                                        int* expand, int* unique_counts) {
    int e = blockIdx.x;
    if (e >= n_experts) return;
    int off = offsets[e];
    int count = offsets[e + 1] - off;
    dispatch_expert_rows(x, hidden, route, off, count, dedup, reg_bytes,
                         out + static_cast<long long>(off) * hidden,
                         unique_tokens + off, expand + off, unique_counts + e);
}

}  // namespace sm103
}  // namespace weave
#endif