#pragma once

#include <weave/sm103/abi_types.cuh>

namespace weave {
namespace sm103 {

enum ScatterStagingCode {
    kScatterReg2Stage = 0,
    kScatterSmem = 1,
    kScatterHbmDedup = 2,
};

enum ScatterOwnerCode {
    kScatterOwnerEpilogueOnly = 1,
    kScatterOwnerCommOnly = 2,
};

SM103_HD bool scatter_staging_valid(int code) {
    return code == kScatterReg2Stage || code == kScatterSmem || code == kScatterHbmDedup;
}

SM103_HD bool scatter_staging_uses_regs(int code) { return code == kScatterReg2Stage; }
SM103_HD bool scatter_staging_uses_smem(int code) { return code == kScatterSmem; }
SM103_HD bool scatter_staging_uses_hbm(int code) { return code == kScatterHbmDedup; }

// G-token chunking: exactly one readiness signal per destination G-token block.
// A signal is never emitted per token and never per tile.
SM103_HD int scatter_chunk_count(int n_tokens, int g) {
    if (n_tokens <= 0 || g <= 0) return 0;
    return (n_tokens + g - 1) / g;
}

SM103_HD int scatter_chunk_of(int token, int g) {
    return g > 0 && token >= 0 ? token / g : -1;
}

SM103_HD bool scatter_chunk_owner(int token, int g) {
    return g > 0 && token >= 0 && token % g == 0;
}

// One red.release.sys-class counter bump per target block; returns whether this
// token owns the signal. Non-owner tokens are pure no-ops.
SM103_HD bool scatter_signal_chunk(int* counter, int token, int g) {
    if (!scatter_chunk_owner(token, g)) return false;
#if defined(__CUDACC__)
    __threadfence_system();
    atomicAdd(counter, 1);
#else
    *counter += 1;
#endif
    return true;
}

// Top-k combine: row j of the routed buffer belongs to route[j] and carries
// weight weights[j]. Sequential order is fixed so host and device agree.
SM103_HD void combine_accumulate(const float* src, float* dst, int width, float weight) {
    for (int k = 0; k < width; ++k) {
        dst[k] += weight * src[k];
    }
}

SM103_HD void scatter_combine_tail(const float* routed, const int* route,
                                   const float* weights, int rows, int width,
                                   float* out) {
    for (int j = 0; j < rows; ++j) {
        combine_accumulate(routed + static_cast<long long>(j) * width,
                           out + static_cast<long long>(route[j]) * width,
                           width, weights[j]);
    }
}

// Epilogue-only writeback: drain the routed rows through the tail kernel with
// no communication-warp participation. The 0-knob contract means every row
// takes this path unconditionally.
SM103_HD int scatter_epilogue_rows(int rows, int owner_code) {
    return owner_code == kScatterOwnerEpilogueOnly ? rows : 0;
}

}  // namespace sm103
}  // namespace weave

#ifdef __CUDACC__
namespace weave {
namespace sm103 {

// Full-warp cooperative combine: all 32 lanes stride the row, so no lane serial
// loop dominates the epilogue.
SM103_DEVICE void warp_combine_row(float* dst, const float* src, int width, float weight) {
    int lane = threadIdx.x & 31;
    for (int k = lane; k < width; k += 32) {
        dst[k] += weight * src[k];
    }
}

SM103_GLOBAL void scatter_combine_kernel(const float* routed, const int* route,
                                         const float* weights, int rows, int width,
                                         int n_tokens, int g, int* signal,
                                         float* out) {
    int chunks = scatter_chunk_count(n_tokens, g);
    if (blockIdx.x < chunks && threadIdx.x == 0) {
        scatter_signal_chunk(signal, blockIdx.x * g, g);
    }
    int warps = blockDim.x >> 5;
    if (warps == 0) return;
    int total = gridDim.x * warps;
    for (int j = blockIdx.x * warps + (threadIdx.x >> 5); j < rows; j += total) {
        warp_combine_row(out + static_cast<long long>(route[j]) * width,
                         routed + static_cast<long long>(j) * width, width, weights[j]);
    }
}

}  // namespace sm103
}  // namespace weave
#endif