#pragma once

#include <weave/sm103/abi_types.cuh>
#include <weave/sm103/gemm1_swiglu_stage.cuh>

namespace weave {
namespace sm103 {

// Static prefix-sum schedule over per-expert row counts. Each expert e owns
// ceil(m_e / blockM(m_e)) tiles; concatenating those ranges is a complete,
// duplicate-free enumeration of every tile in the layer.
SM103_HD int formula_expert_tiles(int m) { return gemm1_tiles_for(m); }

SM103_HD int formula_task_count(const int* m_e, int n_experts) {
    int total = 0;
    for (int e = 0; e < n_experts; ++e) {
        total += formula_expert_tiles(m_e[e]);
    }
    return total;
}

SM103_HD int formula_prefix(const int* m_e, int n_experts, int expert) {
    int total = 0;
    for (int e = 0; e < expert; ++e) {
        total += formula_expert_tiles(m_e[e]);
    }
    return total;
}

SM103_HD bool formula_task_at(const int* m_e, int n_experts, int index, int* expert,
                              int* tile) {
    if (index < 0) return false;
    int base = 0;
    for (int e = 0; e < n_experts; ++e) {
        int count = formula_expert_tiles(m_e[e]);
        if (index < base + count) {
            *expert = e;
            *tile = index - base;
            return true;
        }
        base += count;
    }
    return false;
}

SM103_HD int formula_index_of(const int* m_e, int n_experts, int expert, int tile) {
    if (expert < 0 || expert >= n_experts) return -1;
    if (tile < 0 || tile >= formula_expert_tiles(m_e[expert])) return -1;
    return formula_prefix(m_e, n_experts, expert) + tile;
}

}  // namespace sm103
}  // namespace weave