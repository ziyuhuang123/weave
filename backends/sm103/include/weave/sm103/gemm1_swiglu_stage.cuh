#pragma once

#include <weave/sm103/abi_types.cuh>
#include <weave/sm103/ring_buffer.cuh>

namespace weave {
namespace sm103 {

// One M bucket fully locks (blockM, blockN, blockK, mainloop stages, epilogue
// tiling). Selecting blockM alone is forbidden: the eight fields move together.
struct GemmTileProfile {
    int block_m;
    int block_n;
    int block_k;
    int mainloop_stages;
    int epi_m;
    int epi_n;
    int epi_k;
    int epi_stages;
};

// Complete, gapless coverage of m in [1, 512]; no bucket truncates a row count.
SM103_HD GemmTileProfile gemm1_profile_for_m(int m) {
    if (m <= 16) return {16, 128, 128, 4, 16, 128, 32, 2};
    if (m <= 32) return {32, 128, 128, 4, 32, 128, 32, 2};
    if (m <= 64) return {64, 128, 128, 4, 64, 128, 32, 2};
    if (m <= 80) return {80, 128, 64, 3, 80, 128, 32, 2};
    if (m <= 128) return {128, 128, 64, 3, 128, 128, 32, 2};
    if (m <= 192) return {192, 128, 64, 3, 192, 64, 32, 2};
    if (m <= 256) return {256, 128, 64, 3, 256, 64, 32, 2};
    return {256, 128, 64, 3, 256, 64, 32, 2};
}

SM103_HD int gemm1_tiles_for(int m) {
    if (m <= 0) return 0;
    int block_m = gemm1_profile_for_m(m).block_m;
    return (m + block_m - 1) / block_m;
}

SM103_HD bool profile_is_legal(const GemmTileProfile& p) {
    if (p.block_m <= 0 || p.block_n <= 0 || p.block_k <= 0) return false;
    if (p.mainloop_stages <= 0 || p.epi_stages <= 0) return false;
    if (p.epi_m <= 0 || p.epi_n <= 0 || p.epi_k <= 0) return false;
    if (p.epi_m > p.block_m || p.epi_n > p.block_n || p.epi_k > p.block_k) return false;
    return p.block_m % p.epi_m == 0 || p.epi_m % p.block_m == 0;
}

SM103_HD float sm103_expf(float x) {
#if defined(__CUDACC__)
    return expf(x);
#else
    return __builtin_expf(x);
#endif
}

SM103_HD float sm103_silu(float x) { return x / (1.0f + sm103_expf(-x)); }

// gate = token @ w1 (hidden x inter), up = token @ w3, out = silu(gate) * up.
// Both weights are expert-local row-major [hidden][inter].
SM103_HD void gemm1_swiglu_row(const float* token, const float* w1, const float* w3,
                               int hidden, int inter, float* out) {
    for (int n = 0; n < inter; ++n) {
        float gate = 0.0f;
        float up = 0.0f;
        for (int k = 0; k < hidden; ++k) {
            gate += token[k] * w1[k * inter + n];
            up += token[k] * w3[k * inter + n];
        }
        out[n] = sm103_silu(gate) * up;
    }
}

SM103_HD void gemm1_swiglu_tile(const float* tokens, int m, int hidden, int inter,
                                const float* w1, const float* w3, float* out) {
    for (int row = 0; row < m; ++row) {
        gemm1_swiglu_row(tokens + static_cast<long long>(row) * hidden, w1, w3,
                         hidden, inter, out + static_cast<long long>(row) * inter);
    }
}

// Producer side of FC1 -> FC2: compute into the ring slot, then publish it.
SM103_HD bool gemm1_swiglu_into_ring(const BoundedRingBuffer& ring, int tile,
                                     const float* tokens, int m, int hidden, int inter,
                                     const float* w1, const float* w3) {
    if (!ring.dep.is_free(tile)) return false;
    gemm1_swiglu_tile(tokens, m, hidden, inter, w1, w3, ring.slot_ptr(tile));
    return ring.write(tile);
}

}  // namespace sm103
}  // namespace weave

#ifdef __CUDACC__
namespace weave {
namespace sm103 {

SM103_GLOBAL void gemm1_swiglu_kernel(const float* tokens, int m, int hidden, int inter,
                                      const float* w1, const float* w3, float* out,
                                      int* ring_state, int ring_slots, int ring_stride,
                                      int tile) {
    if (tile >= 0) {
        BoundedRingBuffer ring{out, ring_stride, ring_slots,
                               L2KBlockDependency{ring_state, ring_slots}};
        gemm1_swiglu_into_ring(ring, tile, tokens, m, hidden, inter, w1, w3);
    } else {
        gemm1_swiglu_tile(tokens, m, hidden, inter, w1, w3, out);
    }
}

}  // namespace sm103
}  // namespace weave
#endif