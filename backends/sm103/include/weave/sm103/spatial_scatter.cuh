#pragma once

#include <weave/sm103/abi_types.cuh>
#include <weave/sm103/scatter_combine.cuh>

namespace weave {
namespace sm103 {

constexpr int kRegsPerSm = 65536;
constexpr int kLanesPerWarp = 32;
constexpr int kMaxThreadsPerSm = 2048;

// SM-level spatial partition. D and K are independent; equality is not
// required and is not a special case.
struct SpatialSplit {
    int dispatch_sms;
    int scatter_sms;
};

SM103_HD bool spatial_split_valid(const SpatialSplit& s, int total_sms) {
    if (s.dispatch_sms < 0 || s.scatter_sms < 0) return false;
    if (s.dispatch_sms + s.scatter_sms <= 0) return false;
    return s.dispatch_sms + s.scatter_sms <= total_sms;
}

SM103_HD bool spatial_is_asymmetric(const SpatialSplit& s) {
    return s.dispatch_sms != s.scatter_sms;
}

// Warp roles inside one SM. Register caps are per thread; the compile-time
// budget is warps * 32 lanes * regs and must fit the 65536-register SM.
struct WarpRecipe {
    int dispatch_warps;
    int norm_warps;
    int epilogue_warps;
    int dispatch_regs;
    int norm_regs;
    int epilogue_regs;
};

constexpr WarpRecipe kWarpRecipe4D4N8E = {4, 4, 8, 96, 72, 168};
constexpr WarpRecipe kWarpRecipe8D4N8E = {8, 4, 8, 64, 56, 192};
// Legalised 8D variant: the 192-register epilogue cap is arithmetically over
// budget, so the tuner must lower it before the recipe may launch.
constexpr WarpRecipe kWarpRecipe8D4N8E_Tuned = {8, 4, 8, 64, 56, 160};

SM103_HD int recipe_warps(const WarpRecipe& r) {
    return r.dispatch_warps + r.norm_warps + r.epilogue_warps;
}

SM103_HD int recipe_threads(const WarpRecipe& r) {
    return recipe_warps(r) * kLanesPerWarp;
}

SM103_HD long long recipe_register_total(const WarpRecipe& r) {
    long long total = static_cast<long long>(r.dispatch_warps) * kLanesPerWarp * r.dispatch_regs;
    total += static_cast<long long>(r.norm_warps) * kLanesPerWarp * r.norm_regs;
    total += static_cast<long long>(r.epilogue_warps) * kLanesPerWarp * r.epilogue_regs;
    return total;
}

SM103_HD bool recipe_fits_sm(const WarpRecipe& r) {
    if (r.dispatch_warps < 0 || r.norm_warps < 0 || r.epilogue_warps < 0) return false;
    if (recipe_threads(r) > kMaxThreadsPerSm) return false;
    return recipe_register_total(r) <= kRegsPerSm;
}

// Strict binary scatter ownership: exactly epilogue_only or comm_only. There is
// no mixed execution path, and "auto" resolves to one of the two.
SM103_HD bool scatter_owner_binary(int code) {
    return code == kScatterOwnerEpilogueOnly || code == kScatterOwnerCommOnly;
}

SM103_HD bool scatter_owner_uses_epilogue(int code) {
    return code == kScatterOwnerEpilogueOnly;
}

SM103_HD bool scatter_owner_uses_comm(int code) {
    return code == kScatterOwnerCommOnly;
}

SM103_HD int resolve_spatial_owner(int code, int comm_sms) {
    return resolve_scatter_owner(code, comm_sms);
}

SM103_HD int spatial_load(const int* ptr) {
#if defined(__CUDACC__)
    return atomicAdd(const_cast<int*>(ptr), 0);
#else
    return *const_cast<volatile const int*>(ptr);
#endif
}

// Lock-free handoff queue between tile producers and the dedicated comm warps.
// One slot per routed row; head/tail advance with CAS so no lock is taken.
struct ScatterQueue {
    int* slots;
    int* head;
    int* tail;
    int capacity;

    SM103_HD bool push(int value) const {
        for (int spin = 0; spin < 64; ++spin) {
            int h = spatial_load(head);
            int t = spatial_load(tail);
            if (h - t >= capacity) return false;
            slots[h % capacity] = value;
            sm103_fence();
            if (sm103_cas(head, h, h + 1)) return true;
        }
        return false;
    }

    SM103_HD bool pop(int* value) const {
        for (int spin = 0; spin < 64; ++spin) {
            int t = spatial_load(tail);
            int h = spatial_load(head);
            if (t == h) return false;
            *value = slots[t % capacity];
            sm103_fence();
            if (sm103_cas(tail, t, t + 1)) return true;
        }
        return false;
    }
};

}  // namespace sm103
}  // namespace weave

#ifdef __CUDACC__
namespace weave {
namespace sm103 {

SM103_GLOBAL void __launch_bounds__(512) spatial_probe_4d4n8e(const float* in,
                                                              float* out, int n) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;
    int warp = threadIdx.x >> 5;
    float scale = warp < 4 ? 96.0f : (warp < 8 ? 72.0f : 168.0f);
    out[index] = in[index] * scale;
}

SM103_GLOBAL void __launch_bounds__(640) spatial_probe_8d4n8e(const float* in,
                                                              float* out, int n) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;
    int warp = threadIdx.x >> 5;
    float scale = warp < 8 ? 64.0f : (warp < 12 ? 56.0f : 192.0f);
    out[index] = in[index] * scale;
}

}  // namespace sm103
}  // namespace weave
#endif