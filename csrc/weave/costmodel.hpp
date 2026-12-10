#pragma once
// Online cost model mirroring weave/costmodel/physical.py operation-for-operation.
#include <algorithm>
#include "weave/routing_features.hpp"
namespace weave {
constexpr int kMaxRows = 512;
struct CostBreakdown {
    double total_us = 0.0;
    double dispatch_us = 0.0;
    double gemm_us = 0.0;
    double scatter_us = 0.0;
    double combine_us = 0.0;
};
struct CostParams {
    const int* hist = nullptr;
    int n_experts = 0;
    int block_m = 1;
    const double* tau_lut = nullptr;  // 513 entries, index 0..512
    double shape_scale = 1.0;
    double alpha_wave = 0.0;
    int parallel_units = 1;
    double b_mem_gbps = 1.0;
    double b_combine_gbps = 1.0;
    double t0_us = 0.0;
    long long dispatch_rows = 0;
    double hidden = 1.0;
    double token_bytes_in = 1.0;
    double token_bytes_out = 1.0;
    double comp_eff = 1.0;
    int ep = 2;
    double inter = 0.0;
    double l2_bytes = 0.0;
    double rho0 = 0.0;
    double kappa_l2 = 0.0;
};
inline CostBreakdown compute_costs(const CostParams& p) {
    CostBreakdown out;
    if (p.hist == nullptr || p.tau_lut == nullptr || p.n_experts <= 0 ||
        p.block_m <= 0 || p.parallel_units <= 0 || p.comp_eff <= 0.0 ||
        p.b_mem_gbps <= 0.0 || p.b_combine_gbps <= 0.0)
        return out;
    double gemm_raw = 0.0;
    long long tiles = 0;
    long long rows_total = 0;
    long long active = 0;
    for (int e = 0; e < p.n_experts; ++e) {
        const int rows = p.hist[e];
        if (rows <= 0) continue;
        ++active;
        rows_total += rows;
        const long long k = (rows + p.block_m - 1) / p.block_m;
        tiles += k;
        const int idx = rows > kMaxRows ? kMaxRows : rows;
        gemm_raw += static_cast<double>(k) * p.tau_lut[idx];
    }
    double wave = 1.0;
    if (tiles > 0) {
        const long long waves = (tiles + p.parallel_units - 1) / p.parallel_units;
        wave = 1.0 + p.alpha_wave *
               (static_cast<double>(p.parallel_units) * static_cast<double>(waves) /
                    static_cast<double>(tiles) - 1.0);
    }
    const double dispatch_bytes =
        static_cast<double>(p.dispatch_rows) * p.hidden * p.token_bytes_in;
    const double out_bytes =
        static_cast<double>(rows_total) * p.hidden * p.token_bytes_out;
    const double dispatch_bw = p.ep > 1 ? p.b_combine_gbps : p.b_mem_gbps;
    out.dispatch_us = dispatch_bytes / (dispatch_bw * 1e9) * 1e6;
    out.gemm_us = gemm_raw * p.shape_scale * wave / p.comp_eff;
    if (p.inter > 0.0) {
        const double weight_bytes = 3.0 * p.hidden * p.inter * p.token_bytes_in;
        const double wpass_us = weight_bytes / (p.b_mem_gbps * 1e9) * 1e6;
        const double w_act = static_cast<double>(active) * weight_bytes;
        const double denom = w_act + p.kappa_l2 * p.l2_bytes;
        const double rho = p.l2_bytes > 0.0 && denom > 0.0 ? p.rho0 * w_act / denom : 0.0;
        const double extra = static_cast<double>(tiles > active ? tiles - active : 0);
        const double base_mem_us = static_cast<double>(active) * wpass_us +
            static_cast<double>(rows_total) * (p.hidden + p.inter) * p.token_bytes_in /
                (p.b_mem_gbps * 1e9) * 1e6;
        out.gemm_us = std::max(out.gemm_us + extra * rho * wpass_us, base_mem_us);
    }
    out.scatter_us = out_bytes / (p.b_mem_gbps * 1e9) * 1e6;
    out.combine_us = out_bytes / (p.b_combine_gbps * 1e9) * 1e6;
    out.total_us = p.t0_us + out.dispatch_us + out.gemm_us + out.scatter_us + out.combine_us;
    return out;
}
}  // namespace weave