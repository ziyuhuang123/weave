#pragma once

#include <weave/sm90/fp8_types.cuh>
#include <weave/sm103/scatter_combine.cuh>

namespace weave {
namespace sm90 {

using sm103::kScatterOwnerCommOnly;
using sm103::kScatterOwnerEpilogueOnly;
using sm103::resolve_scatter_owner;
using sm103::scatter_chunk_count;
using sm103::scatter_chunk_owner;

// One readiness bump per destination G-token block: a single
// red.release.sys.global.add, never one signal per token and never one per tile.
SM90_HD bool signal_chunk(int* counter, int token, int g) {
    if (g <= 0 || token < 0 || !scatter_chunk_owner(token, g)) return false;
#if defined(__CUDACC__)
    asm volatile("red.release.sys.global.add.u32 [%0], %1;" ::"l"(counter), "r"(1u)
                 : "memory");
#else
    *counter += 1;
#endif
    return true;
}

// Strict binary ownership: exactly epilogue_only or comm_only. There is no
// mixed path, and "auto" resolves deterministically to one of the two.
SM90_HD int resolve_owner(int code, int comm_sms) { return resolve_scatter_owner(code, comm_sms); }

SM90_HD bool owner_epilogue_only(int owner) { return owner == kScatterOwnerEpilogueOnly; }

SM90_HD bool owner_comm_only(int owner) { return owner == kScatterOwnerCommOnly; }

SM90_HD bool owner_binary(int owner) {
    return owner_epilogue_only(owner) || owner_comm_only(owner);
}

// 0-knob cooperative tail: a full warp strides the row over a fixed 32 lanes.
// There is no serial/parallel selector to tune and no per-row lock.
constexpr int kCombineLanes = 32;

SM90_HD void combine_row_coop(float* dst, const float* src, int width, float weight,
                              int lane) {
    for (int k = lane; k < width; k += kCombineLanes) {
        dst[k] += weight * src[k];
    }
}

}  // namespace sm90
}  // namespace weave
