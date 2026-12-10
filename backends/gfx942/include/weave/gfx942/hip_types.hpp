#pragma once

// Unified gfx942 (MI308X, 80 CU) ABI. Only hipcc defines __HIPCC__; the same
// header also builds as plain C++ so every stage can be checked on the host.
#if defined(__HIPCC__)
#define GFX942_HD __host__ __device__ __forceinline__
#define GFX942_DEVICE __device__ __forceinline__
#define GFX942_GLOBAL __global__
#else
#define GFX942_HD inline
#define GFX942_DEVICE inline
#define GFX942_GLOBAL
#endif
namespace weave {
namespace gfx942 {
constexpr int kCus = 80;
constexpr int kWaveLanes = 64;
constexpr int kWaves = 8;
constexpr int kMmaFp8xFp8 = 0;
constexpr unsigned int kAbiMagic = 0x57415645u;  // "WEAV"

// EP8 and EP16 are one parameterised contract, never two code copies.
GFX942_HD bool config_supported(int ep, int mma_code) {
    return (ep == 8 || ep == 16) && mma_code == kMmaFp8xFp8;
}

// 0-8 / 4-4 / 8-0 (comm - compute) wavefront split over the eight waves.
constexpr int kWaveSplit0To8 = 0;
constexpr int kWaveSplit4To4 = 1;
constexpr int kWaveSplit8To0 = 2;
GFX942_HD int comm_waves(int code) {
    if (code == kWaveSplit0To8) return 0;
    if (code == kWaveSplit4To4) return 4;
    if (code == kWaveSplit8To0) return 8;
    return -1;
}
GFX942_HD bool wave_split_valid(int code) { return comm_waves(code) >= 0; }
GFX942_HD int compute_cus(int code) {
    int comm = comm_waves(code);
    return comm < 0 ? 0 : kCus * (kWaves - comm) / kWaves;
}
GFX942_HD int comm_cus(int code) {
    int comm = comm_waves(code);
    return comm < 0 ? 0 : kCus * comm / kWaves;
}

// Five-level wave LUT shared with the mainline gfx942 profile. Every bucket is
// an anchor and efficiency is monotone: no fitted or position-dependent bias.
struct WaveBucket {
    int waves;
    float efficiency;
};
constexpr WaveBucket kWaveLut[5] = {
    {16, 0.40f}, {32, 0.44f}, {64, 0.49f}, {128, 0.53f}, {256, 0.57f}};
GFX942_HD float wave_efficiency(int waves) {
    for (int i = 0; i < 5; ++i) {
        if (waves <= kWaveLut[i].waves) return kWaveLut[i].efficiency;
    }
    return kWaveLut[4].efficiency;
}
// xGMI register-direct pull: 1024/2048/4096 B per 64-lane wave == 4/8/16 regs.
GFX942_HD bool reg_pull_supported(int bytes) {
    return bytes == 1024 || bytes == 2048 || bytes == 4096;
}
GFX942_HD int reg_pull_per_lane(int bytes) {
    return reg_pull_supported(bytes) ? bytes / (kWaveLanes * 4) : 0;
}
// Strict binary Scatter ownership; "auto" only picks between the two modes.
GFX942_HD int resolve_scatter_owner(int code, int comm_wave_count) {
    if (code == 1 || code == 2) return code;
    if (code == 0) return comm_wave_count > 0 ? 2 : 1;
    return 0;
}

struct TensorView {
    float* data;
    unsigned long long rows;
    unsigned long long stride;
};
// WeavePlan after the Python contract has been packed for gfx942. Validation
// lives in launcher.py; packing stays a pure field copy with no host pointers.
struct HostGfx942Plan {
    int ep;
    int mma_code;
    int wave_split_code;
    int n_experts;
    int n_tokens;
    int hidden;
    int inter;
    int ring_slots;
    int dedup_mode;
    int reg_pull_bytes;
    int g;
    int v_head;
    int scheduler_mode;
    int scatter_owner_code;
};

// Device view: no heap, no env, fixed layout.
struct alignas(8) DeviceGfx942Args {
    unsigned int magic;
    unsigned int ep;
    unsigned int mma_code;
    unsigned int wave_split_code;
    unsigned int n_experts;
    unsigned int n_tokens;
    unsigned int hidden;
    unsigned int inter;
    unsigned int ring_slots;
    unsigned int dedup_mode;
    unsigned int reg_pull_bytes;
    unsigned int g;
    unsigned int v_head;
    unsigned int scheduler_mode;
    unsigned int scatter_owner_code;
    unsigned int reserved;
    TensorView x;
    TensorView gates;
    TensorView w1;
    TensorView w3;
    TensorView w2;
    TensorView out;
    int* ring_state;
    float* ring_data;
};
static_assert(sizeof(TensorView) == 24, "TensorView must stay 24 bytes");
static_assert(alignof(DeviceGfx942Args) == 8, "DeviceGfx942Args must stay 8-byte aligned");
static_assert(sizeof(DeviceGfx942Args) == 224, "DeviceGfx942Args must stay 224 bytes");
static_assert(__builtin_offsetof(DeviceGfx942Args, x) == 64, "header block must end at 64");
static_assert(__builtin_offsetof(DeviceGfx942Args, ring_state) == 208, "views must end at 208");
GFX942_HD DeviceGfx942Args pack_device_args(const HostGfx942Plan& p) {
    DeviceGfx942Args a{};
    a.magic = kAbiMagic;
    a.ep = static_cast<unsigned int>(p.ep);
    a.mma_code = static_cast<unsigned int>(p.mma_code);
    a.wave_split_code = static_cast<unsigned int>(p.wave_split_code);
    a.n_experts = static_cast<unsigned int>(p.n_experts);
    a.n_tokens = static_cast<unsigned int>(p.n_tokens);
    a.hidden = static_cast<unsigned int>(p.hidden);
    a.inter = static_cast<unsigned int>(p.inter);
    a.ring_slots = static_cast<unsigned int>(p.ring_slots);
    a.dedup_mode = static_cast<unsigned int>(p.dedup_mode);
    a.reg_pull_bytes = static_cast<unsigned int>(p.reg_pull_bytes);
    a.g = static_cast<unsigned int>(p.g);
    a.v_head = static_cast<unsigned int>(p.v_head);
    a.scheduler_mode = static_cast<unsigned int>(p.scheduler_mode);
    a.scatter_owner_code = static_cast<unsigned int>(
        resolve_scatter_owner(p.scatter_owner_code, comm_waves(p.wave_split_code)));
    return a;
}

}  // namespace gfx942
}  // namespace weave