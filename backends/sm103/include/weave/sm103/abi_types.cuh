#pragma once

// Plain-old-data ABI shared by every SM103 stage. Only nvcc defines __CUDACC__.
#if defined(__CUDACC__)
#define SM103_HD __host__ __device__ __forceinline__
#define SM103_DEVICE __device__ __forceinline__
#define SM103_GLOBAL __global__
#else
#define SM103_HD inline
#define SM103_DEVICE inline
#define SM103_GLOBAL
#endif

namespace weave {
namespace sm103 {

constexpr unsigned int kAbiMagic = 0x57415645u;  // "WEAV"

SM103_HD bool sm103_cas(int* ptr, int compare, int value) {
#if defined(__CUDACC__)
    return atomicCAS(ptr, compare, value) == compare;
#else
    if (*ptr != compare) return false;
    *ptr = value;
    return true;
#endif
}

SM103_HD void sm103_fence() {
#if defined(__CUDACC__)
    __threadfence();
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}

SM103_HD void sm103_spin_hint() {
#if defined(__CUDACC__)
    __nanosleep(20);
#endif
}

struct TensorView {
    const float* data;
    unsigned long long rows;
    unsigned long long stride;  // floats per row
};

// WeavePlan configuration after the Python contract has been packed.
struct HostWeavePlan {
    int n_experts;
    int n_tokens;
    int hidden;
    int inter;
    int ring_slots;
    int dedup_mode;
    int reg_pull_bytes;
    int warp_split_code;
    int comm_sms;
    int v_head;
    int scatter_owner_code;
    int scheduler_mode;
    int ready_group;
};

// Device view of the contract: no heap, no env, fixed layout.
struct alignas(8) DeviceWeaveArgs {
    unsigned int magic;
    unsigned int n_experts;
    unsigned int n_tokens;
    unsigned int hidden;
    unsigned int inter;
    unsigned int ring_slots;
    unsigned int dedup_mode;
    unsigned int reg_pull_bytes;
    unsigned int warp_split_code;
    unsigned int comm_sms;
    unsigned int v_head;
    unsigned int scatter_owner_code;
    unsigned int scheduler_mode;
    unsigned int ready_group;
    TensorView x;
    TensorView gates;
    TensorView w1;
    TensorView w3;
    TensorView w2;
    TensorView out;
    const int* expert_ids;
    int* ring_state;
    float* ring_data;
    float* expert_out;
};

static_assert(sizeof(TensorView) == 24, "TensorView must stay 24 bytes");
static_assert(alignof(DeviceWeaveArgs) == 8, "DeviceWeaveArgs must stay 8-byte aligned");
static_assert(sizeof(DeviceWeaveArgs) == 232, "DeviceWeaveArgs must stay 232 bytes");
static_assert(__builtin_offsetof(DeviceWeaveArgs, x) == 56, "header block must end at 56");
static_assert(__builtin_offsetof(DeviceWeaveArgs, expert_ids) == 200, "views must end at 200");

SM103_HD bool reg_pull_supported(int bytes) {
    return bytes == 1024 || bytes == 2048 || bytes == 4096;
}

// A 32-lane warp always pulls a multiple of 1024 B: 8/16/32 registers.
SM103_HD int reg_pull_per_lane(int bytes) {
    return reg_pull_supported(bytes) ? bytes / 128 : 0;
}

SM103_HD bool dedup_mode_supported(int mode) { return mode == 0 || mode == 1; }

// "auto" (code 0) resolves deterministically; anything non-binary is invalid.
SM103_HD int resolve_scatter_owner(int code, int comm_sms) {
    if (code == 1 || code == 2) return code;
    if (code == 0) return comm_sms > 0 ? 2 : 1;
    return 0;
}

SM103_HD bool plan_is_valid(const HostWeavePlan& p) {
    if (p.n_experts <= 0 || p.n_tokens < 0 || p.hidden <= 0 || p.inter <= 0) return false;
    if (p.ring_slots <= 0 || p.ring_slots > 64) return false;
    if (!dedup_mode_supported(p.dedup_mode) || !reg_pull_supported(p.reg_pull_bytes)) return false;
    if (p.warp_split_code < 0 || p.warp_split_code > 5) return false;
    if (p.comm_sms < 0 || p.v_head < 0 || p.v_head > 64) return false;
    if (resolve_scatter_owner(p.scatter_owner_code, p.comm_sms) == 0) return false;
    return p.scheduler_mode == 0 || p.scheduler_mode == 1;
}

// WeavePlan -> DeviceWeaveArgs. Pointer fields stay null: the launcher binds
// them after packing, so a packed header never carries host addresses.
SM103_HD DeviceWeaveArgs pack_device_args(const HostWeavePlan& p) {
    DeviceWeaveArgs a{};
    if (!plan_is_valid(p)) return a;
    a.magic = kAbiMagic;
    a.n_experts = static_cast<unsigned int>(p.n_experts);
    a.n_tokens = static_cast<unsigned int>(p.n_tokens);
    a.hidden = static_cast<unsigned int>(p.hidden);
    a.inter = static_cast<unsigned int>(p.inter);
    a.ring_slots = static_cast<unsigned int>(p.ring_slots);
    a.dedup_mode = static_cast<unsigned int>(p.dedup_mode);
    a.reg_pull_bytes = static_cast<unsigned int>(p.reg_pull_bytes);
    a.warp_split_code = static_cast<unsigned int>(p.warp_split_code);
    a.comm_sms = static_cast<unsigned int>(p.comm_sms);
    a.v_head = static_cast<unsigned int>(p.v_head);
    a.scatter_owner_code = static_cast<unsigned int>(
        resolve_scatter_owner(p.scatter_owner_code, p.comm_sms));
    a.scheduler_mode = static_cast<unsigned int>(p.scheduler_mode);
    a.ready_group = static_cast<unsigned int>(p.ready_group);
    return a;
}

}  // namespace sm103
}  // namespace weave