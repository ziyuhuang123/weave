// Minimal C ABI for ctypes: no PyTorch extension, no heap, no getenv.
#include "weave/costmodel.hpp"
extern "C" {
struct WeaveCostC {
    double total_us;
    double dispatch_us;
    double gemm_us;
    double scatter_us;
    double combine_us;
};
WeaveCostC weave_compute_costs(const int* hist, int n_experts, int block_m,
                               const double* tau_lut, double shape_scale,
                               double alpha_wave, int parallel_units,
                               double b_mem_gbps, double b_combine_gbps,
                               double t0_us, long long dispatch_rows, double hidden,
                               double token_bytes_in, double token_bytes_out,
                               double comp_eff, int ep, double inter, double l2_bytes,
                               double rho0, double kappa_l2) {
    weave::CostParams p;
    p.hist = hist;
    p.n_experts = n_experts;
    p.block_m = block_m;
    p.tau_lut = tau_lut;
    p.shape_scale = shape_scale;
    p.alpha_wave = alpha_wave;
    p.parallel_units = parallel_units;
    p.b_mem_gbps = b_mem_gbps;
    p.b_combine_gbps = b_combine_gbps;
    p.t0_us = t0_us;
    p.dispatch_rows = dispatch_rows;
    p.hidden = hidden;
    p.token_bytes_in = token_bytes_in;
    p.token_bytes_out = token_bytes_out;
    p.comp_eff = comp_eff;
    p.ep = ep;
    p.inter = inter;
    p.l2_bytes = l2_bytes;
    p.rho0 = rho0;
    p.kappa_l2 = kappa_l2;
    const weave::CostBreakdown r = weave::compute_costs(p);
    WeaveCostC out{r.total_us, r.dispatch_us, r.gemm_us, r.scatter_us, r.combine_us};
    return out;
}
int weave_extract_hist(const int* expert_ids, int n_tokens, int n_experts, int* hist) {
    weave::RoutingFeatures features;
    if (hist == nullptr || !weave::extract_routing_features(expert_ids, n_tokens, n_experts,
                                                             features))
        return -1;
    for (int e = 0; e < n_experts; ++e) hist[e] = features.hist[e];
    return features.rows_total;
}
}