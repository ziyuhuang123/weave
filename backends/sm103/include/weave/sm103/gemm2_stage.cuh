#pragma once

#include <weave/sm103/abi_types.cuh>
#include <weave/sm103/ring_buffer.cuh>

namespace weave {
namespace sm103 {

// GEMM2 has its own launch geometry: it may not inherit GEMM1's buckets even
// when the row count is identical, because its K/N axes are swapped.
struct Gemm2TileProfile {
    int block_m;
    int block_n;
    int block_k;
    int mainloop_stages;
    int epi_m;
    int epi_n;
    int epi_k;
    int epi_stages;
};

SM103_HD Gemm2TileProfile gemm2_profile_for_m(int m) {
    if (m <= 16) return {16, 128, 64, 5, 16, 64, 32, 3};
    if (m <= 32) return {32, 128, 64, 5, 32, 64, 32, 3};
    if (m <= 64) return {64, 128, 64, 5, 64, 64, 32, 3};
    if (m <= 80) return {80, 128, 32, 4, 80, 64, 32, 3};
    if (m <= 128) return {128, 128, 32, 4, 128, 64, 32, 3};
    if (m <= 192) return {192, 96, 32, 4, 192, 64, 32, 3};
    if (m <= 256) return {256, 96, 32, 4, 256, 64, 32, 3};
    return {256, 96, 32, 4, 256, 64, 32, 3};
}

SM103_HD int gemm2_tiles_for(int m) {
    if (m <= 0) return 0;
    return (m + gemm2_profile_for_m(m).block_m - 1) / gemm2_profile_for_m(m).block_m;
}

SM103_HD bool gemm2_profile_is_legal(const Gemm2TileProfile& p) {
    if (p.block_m <= 0 || p.block_n <= 0 || p.block_k <= 0) return false;
    if (p.mainloop_stages <= 0 || p.epi_stages <= 0) return false;
    if (p.epi_m <= 0 || p.epi_n <= 0 || p.epi_k <= 0) return false;
    if (p.epi_m > p.block_m || p.epi_n > p.block_n || p.epi_k > p.block_k) return false;
    return p.block_m % p.epi_m == 0 || p.epi_m % p.block_m == 0;
}

// out = hidden @ w2, with hidden [m][inter] and w2 [inter][hidden].
SM103_HD void gemm2_row(const float* hidden_vec, const float* w2, int inter,
                        int out_dim, float* out) {
    for (int n = 0; n < out_dim; ++n) {
        float acc = 0.0f;
        for (int k = 0; k < inter; ++k) {
            acc += hidden_vec[k] * w2[k * out_dim + n];
        }
        out[n] = acc;
    }
}

SM103_HD void gemm2_tile(const float* hidden_rows, int m, int inter, int out_dim,
                         const float* w2, float* out) {
    for (int row = 0; row < m; ++row) {
        gemm2_row(hidden_rows + static_cast<long long>(row) * inter, w2, inter,
                  out_dim, out + static_cast<long long>(row) * out_dim);
    }
}

// Consumer side: no slot may be touched before the producer publishes it, and
// the slot is released only after the accumulator consumed it.
SM103_HD bool gemm2_consume_ring(const BoundedRingBuffer& ring, int tile, int m,
                                 int inter, int out_dim, const float* w2, float* out) {
    if (!ring.read(tile)) return false;
    gemm2_tile(ring.slot_ptr(tile), m, inter, out_dim, w2, out);
    return ring.finish(tile);
}

}  // namespace sm103
}  // namespace weave

#ifdef __CUDACC__
namespace weave {
namespace sm103 {

SM103_GLOBAL void gemm2_stage_kernel(float* ring_data, int ring_stride, int* ring_state,
                                     int ring_slots, int tile, int m, int inter,
                                     int out_dim, const float* w2, float* out) {
    BoundedRingBuffer ring{ring_data, ring_stride, ring_slots,
                           L2KBlockDependency{ring_state, ring_slots}};
    gemm2_consume_ring(ring, tile, m, inter, out_dim, w2, out);
}

}  // namespace sm103
}  // namespace weave
#endif