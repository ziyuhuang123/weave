#pragma once

#include <weave/sm103/abi_types.cuh>

namespace weave {
namespace sm103 {

// Per-slot state machine. 0 is the initial free state; a published slot of
// epoch e is 2e+1 and a consumed slot of epoch e is 2e+2, which is exactly the
// free state expected by the producer of epoch e+1.
struct L2KBlockDependency {
    int* state;
    int slots;

    SM103_HD int slot_of(int tile) const { return tile % slots; }
    SM103_HD int epoch_of(int tile) const { return tile / slots; }
    SM103_HD int observed(int slot) const { return *const_cast<volatile int*>(state + slot); }

    SM103_HD bool publish(int tile) const {
        int expected = 2 * epoch_of(tile);
        return sm103_cas(state + slot_of(tile), expected, expected + 1);
    }
    SM103_HD bool ready(int tile) const {
        return observed(slot_of(tile)) == 2 * epoch_of(tile) + 1;
    }
    SM103_HD bool release(int tile) const {
        int expected = 2 * epoch_of(tile) + 1;
        return sm103_cas(state + slot_of(tile), expected, expected + 1);
    }
    SM103_HD bool is_free(int tile) const {
        return observed(slot_of(tile)) == 2 * epoch_of(tile);
    }

    // Bounded spin: device code must never block a whole grid forever.
    SM103_HD bool wait_free(int tile, int spins) const {
        for (int i = 0; i < spins; ++i) {
            if (is_free(tile)) return true;
            sm103_spin_hint();
        }
        return is_free(tile);
    }
    SM103_HD bool wait_ready(int tile, int spins) const {
        for (int i = 0; i < spins; ++i) {
            if (ready(tile)) return true;
            sm103_spin_hint();
        }
        return ready(tile);
    }
};

// FC1 -> FC2 bounded modular ring: slot == tile_idx % slot_count, so the
// resident footprint is slot_count tiles instead of the whole expert batch.
struct BoundedRingBuffer {
    float* data;
    int stride;  // floats per slot
    int slot_count;
    L2KBlockDependency dep;

    SM103_HD float* slot_ptr(int tile) const {
        return data + static_cast<long long>(tile % slot_count) * stride;
    }
    SM103_HD bool write(int tile) const {
        sm103_fence();
        return dep.publish(tile);
    }
    SM103_HD bool read(int tile) const { return dep.ready(tile); }
    SM103_HD bool finish(int tile) const {
        sm103_fence();
        return dep.release(tile);
    }
};

// How much smaller the resident ring is than materialising every token row in
// HBM, in permille. 8000..8999 permille is the documented 8-9x compression.
SM103_HD int ring_hbm_compression_permille(int n_tokens, int block_m, int slots) {
    if (n_tokens <= 0 || block_m <= 0 || slots <= 0) return 0;
    return static_cast<int>((static_cast<long long>(n_tokens) * 1000) /
                            (static_cast<long long>(block_m) * slots));
}

}  // namespace sm103
}  // namespace weave

#ifdef __CUDACC__
namespace weave {
namespace sm103 {

// Real device probe: keeps the protocol and modular arithmetic on the ptxas
// register-allocation path with zero local arrays.
SM103_GLOBAL void ring_buffer_probe(int* state, float* data, int slots, int stride,
                                    int tiles, float* out) {
    BoundedRingBuffer ring{data, stride, slots, L2KBlockDependency{state, slots}};
    int tile = blockIdx.x * blockDim.x + threadIdx.x;
    int step = gridDim.x * blockDim.x;
    for (; tile < tiles; tile += step) {
        if (!ring.write(tile)) continue;
        float* row = ring.slot_ptr(tile);
        for (int i = threadIdx.x; i < stride; i += blockDim.x) {
            row[i] = static_cast<float>(tile + i);
        }
        ring.finish(tile);
        out[tile] = row[threadIdx.x % stride];
    }
}

}  // namespace sm103
}  // namespace weave
#endif