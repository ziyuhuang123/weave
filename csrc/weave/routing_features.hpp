#pragma once
// Zero-heap routing histogram: 512 slots fixed on the stack, no allocation.
#include <array>
namespace weave {
constexpr int kMaxExperts = 512;
struct RoutingFeatures {
    std::array<int, kMaxExperts> hist{};
    int n_experts = 0;
    int rows_total = 0;
    int n_active = 0;
    int max_rows = 0;
};
inline bool extract_routing_features(const int* expert_ids, int n_tokens, int n_experts,
                                     RoutingFeatures& out) {
    if (expert_ids == nullptr || n_experts <= 0 || n_experts > kMaxExperts || n_tokens < 0)
        return false;
    out = RoutingFeatures{};
    out.n_experts = n_experts;
    for (int i = 0; i < n_tokens; ++i) {
        const int expert = expert_ids[i];
        if (expert < 0 || expert >= n_experts) return false;
        ++out.hist[expert];
    }
    for (int e = 0; e < n_experts; ++e) {
        const int rows = out.hist[e];
        out.rows_total += rows;
        if (rows > 0) ++out.n_active;
        if (rows > out.max_rows) out.max_rows = rows;
    }
    return true;
}
}  // namespace weave