#pragma once

// SM90 (H20, 78 SM) FP8 plugin config. The trunk ABI, ring, partition and
// scheduler contracts are reused unchanged; this header adds only the H20
// fp8xfp8 contract, the WGMMA M->blockM coupling, and the 78-SM validation.
#include <weave/sm103/abi_types.cuh>
#include <weave/sm103/scheduler_formula.cuh>
#include <weave/sm103/spatial_scatter.cuh>
#include <weave/sm103/temporal_sm0_fifo.cuh>

#define SM90_HD SM103_HD
#define SM90_DEVICE SM103_DEVICE
#define SM90_GLOBAL SM103_GLOBAL

namespace weave {
namespace sm90 {

using sm103::DeviceWeaveArgs;
using sm103::SpatialSplit;
using sm103::WarpRecipe;

constexpr int kSms = 78;
constexpr unsigned int kFp8Tag = 0x46503853u;  // "FP8S"

enum MmaCode { kMmaFp8xFp8 = 0, kMmaFp8xFp4 = 1 };

SM90_HD bool same_name(const char* a, const char* b) {
    while (*a != '\0' && *a == *b) {
        ++a;
        ++b;
    }
    return *a == *b;
}

// H20 accepts fp8xfp8 only. fp8xfp4 is a known-but-unsupported pairing: it is
// rejected at pack time and never silently downgraded.
SM90_HD int mma_code_for(const char* name) {
    return same_name(name, "fp8xfp8") ? kMmaFp8xFp8
         : same_name(name, "fp8xfp4") ? kMmaFp8xFp4 : -1;
}

SM90_HD bool mma_supported(int code) { return code == kMmaFp8xFp8; }

SM90_HD bool fp8_abi_valid(unsigned int tag, int mma_code) {
    return tag == kFp8Tag && mma_supported(mma_code);
}

// One WGMMA bucket locks (blockM, blockN, blockK, warp grid, stages) together;
// blockM never moves alone.
struct WgmmaTile {
    int block_m;
    int block_n;
    int block_k;
    int warps_m;
    int warps_n;
    int stages;
};

// Gapless M -> blockM coupling for every routed row count in [1, 512].
SM90_HD WgmmaTile wgmma_tile_for_m(int m) {
    if (m <= 16) return {16, 128, 128, 1, 4, 4};
    if (m <= 32) return {32, 128, 128, 1, 4, 4};
    if (m <= 64) return {64, 128, 128, 1, 4, 4};
    if (m <= 96) return {96, 128, 64, 2, 4, 3};
    if (m <= 128) return {128, 128, 64, 2, 4, 3};
    if (m <= 192) return {192, 128, 64, 3, 4, 3};
    if (m <= 256) return {256, 128, 64, 4, 4, 3};
    return {256, 128, 64, 4, 4, 3};
}

SM90_HD int wgmma_tiles_for_m(int m) {
    if (m <= 0) return 0;
    int block_m = wgmma_tile_for_m(m).block_m;
    return (m + block_m - 1) / block_m;
}

SM90_HD bool wgmma_tile_legal(const WgmmaTile& t) {
    if (t.block_m <= 0 || t.block_n <= 0 || t.block_k <= 0) return false;
    if (t.block_n % 8 != 0 || t.block_k % 32 != 0) return false;
    if (t.stages < 2 || t.stages > 8) return false;
    if (t.warps_n <= 0 || t.warps_m * t.warps_n > 32) return false;
    return t.warps_m == (t.block_m + 63) / 64;
}

// Both H20 recipes: 4D+4N+8E (96/72/168) fits the 65536-register SM as written;
// 8D+4N+8E (64/56/192) does not, so legalize_partition must lower the epilogue
// cap before that recipe may launch.
constexpr WarpRecipe kSm90_4D4N8E = {4, 4, 8, 96, 72, 168};
constexpr WarpRecipe kSm90_8D4N8E = {8, 4, 8, 64, 56, 192};

SM90_HD bool partition_fits(const WarpRecipe& r) { return sm103::recipe_fits_sm(r); }

// ptxas allocates registers in 8-register granules; the epilogue cap is lowered
// to the next legal granule instead of rounding up over the SM budget.
SM90_HD WarpRecipe legalize_partition(WarpRecipe r) {
    long long fixed = static_cast<long long>(r.dispatch_warps) * 32 * r.dispatch_regs +
                      static_cast<long long>(r.norm_warps) * 32 * r.norm_regs;
    if (r.epilogue_warps <= 0 || fixed >= sm103::kRegsPerSm) return r;
    long long granule = (sm103::kRegsPerSm - fixed) / (32LL * r.epilogue_warps);
    if (granule > 0 && r.epilogue_regs > granule) {
        r.epilogue_regs = static_cast<int>(granule & ~7LL);
    }
    return r;
}

// D and K are independent over the 78 SMs; equality is neither required nor a
// special case.
SM90_HD bool split_valid(const SpatialSplit& s) {
    return sm103::spatial_split_valid(s, kSms);
}

SM90_HD bool split_asymmetric(const SpatialSplit& s) {
    return s.dispatch_sms != s.scatter_sms;
}

static_assert(sizeof(WgmmaTile) == 24, "WgmmaTile must stay 24 bytes");

}  // namespace sm90
}  // namespace weave
