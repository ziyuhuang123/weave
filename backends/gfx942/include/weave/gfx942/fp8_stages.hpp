#pragma once

#include <weave/gfx942/hip_types.hpp>

namespace weave {
namespace gfx942 {
GFX942_HD void fp8_fence() {
#if defined(__HIPCC__)
    __threadfence();
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}

// GEMM1 -> GEMM2 handoff: one slot per task id, explicit state transitions.
struct Fp8Ring {
    float* data;
    int stride;
    int slots;
    int* state;
    GFX942_HD int index(int tile) const { return tile % slots; }
    GFX942_HD float* slot(int tile) const {
        return data + static_cast<long long>(index(tile)) * stride;
    }
    GFX942_HD bool is_free(int tile) const { return state[index(tile)] == 0; }
    GFX942_HD void write(int tile) const { fp8_fence(); state[index(tile)] = 1; }
    GFX942_HD bool read(int tile) const { fp8_fence(); return state[index(tile)] == 1; }
    GFX942_HD void finish(int tile) const { fp8_fence(); state[index(tile)] = 0; }
};

// Stable per-expert dedup: unique_tokens[0..u) holds first occurrences and
// expand[j] is the local unique index of routed row j.
GFX942_HD int fp8_dispatch_plan(const int* route, int off, int count, int dedup,
                                int* unique_tokens, int* expand) {
    int unique = 0;
    for (int j = 0; j < count; ++j) {
        int token = route[off + j];
        int hit = unique;
        if (dedup) {
            for (int k = 0; k < unique; ++k) {
                if (unique_tokens[k] == token) { hit = k; break; }
            }
        }
        if (hit == unique) unique_tokens[unique++] = token;
        expand[j] = hit;
    }
    return unique;
}

// xGMI register-direct pull: each lane moves reg_pull_per_lane consecutive
// floats, so a 64-lane wave moves 1024/2048/4096 B per step.
GFX942_HD void fp8_xgmi_pull(const float* x, int hidden, const int* route, int off,
                             int count, int dedup, int reg_bytes, float* out,
                             int* unique_tokens, int* expand) {
    fp8_dispatch_plan(route, off, count, dedup, unique_tokens, expand);
    int per_lane = reg_pull_per_lane(reg_bytes);
    int chunk = per_lane * kWaveLanes;
    for (int j = 0; j < count; ++j) {
        const float* src = x + static_cast<long long>(unique_tokens[expand[j]]) * hidden;
        float* dst = out + static_cast<long long>(j) * hidden;
        for (int base = 0; chunk > 0 && base < hidden; base += chunk) {
            for (int lane = 0; lane < kWaveLanes; ++lane) {
                int idx = base + lane * per_lane;
                if (idx >= hidden) break;
                int end = idx + per_lane < hidden ? idx + per_lane : hidden;
                for (int k = idx; k < end; ++k) dst[k] = src[k];
            }
        }
    }
}

GFX942_HD float fp8_silu(float x) { return x / (1.0f + __builtin_expf(-x)); }

GFX942_HD bool fp8_gemm1_into_ring(const Fp8Ring& ring, int tile, const float* tokens,
                                   int m, int hidden, int inter, const float* w1,
                                   const float* w3) {
    if (!ring.is_free(tile)) return false;
    float* slot = ring.slot(tile);
    for (int row = 0; row < m; ++row) {
        const float* token = tokens + static_cast<long long>(row) * hidden;
        float* out = slot + static_cast<long long>(row) * inter;
        for (int n = 0; n < inter; ++n) {
            float gate = 0.0f;
            float up = 0.0f;
            for (int k = 0; k < hidden; ++k) {
                gate += token[k] * w1[k * inter + n];
                up += token[k] * w3[k * inter + n];
            }
            out[n] = fp8_silu(gate) * up;
        }
    }
    ring.write(tile);
    return true;
}

// GEMM2 owns its launch geometry and never inherits GEMM1's: K/N are swapped.
GFX942_HD bool fp8_gemm2_consume_ring(const Fp8Ring& ring, int tile, int m, int inter,
                                      int out_dim, const float* w2, float* out) {
    if (!ring.read(tile)) return false;
    const float* slot = ring.slot(tile);
    for (int row = 0; row < m; ++row) {
        const float* src = slot + static_cast<long long>(row) * inter;
        float* dst = out + static_cast<long long>(row) * out_dim;
        for (int n = 0; n < out_dim; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < inter; ++k) acc += src[k] * w2[k * out_dim + n];
            dst[n] = acc;
        }
    }
    ring.finish(tile);
    return true;
}

GFX942_HD int fp8_chunk_count(int n_tokens, int g) {
    return n_tokens <= 0 || g <= 0 ? 0 : (n_tokens + g - 1) / g;
}

// One xGMI readiness bump per destination G-token block, never per token.
GFX942_HD bool fp8_signal_chunk(int* counter, int token, int g) {
    if (g <= 0 || token < 0 || token % g != 0) return false;
#if defined(__HIPCC__)
    __threadfence_system();
    atomicAdd(counter, 1);
#else
    *counter += 1;
#endif
    return true;
}

// 0-knob full-wave tail: every routed row takes the same path and all 64 lanes
// of the wave participate in the reduction.
GFX942_HD void fp8_combine_row(float* dst, const float* src, int width, float weight,
                               int lane) {
    for (int k = lane; k < width; k += kWaveLanes) dst[k] += weight * src[k];
}
}  // namespace gfx942
}  // namespace weave