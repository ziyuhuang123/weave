#pragma once
// Zero-heap C++ twin of planner/costmodel.py::stage1_terms + stage2_terms.
//
// The floating-point operation order below IS the parity contract with the Python
// reference: 448/448 cases must agree bit for bit (see tests/test_cpp_parity.py).
#include <cmath>
#include <cstdint>

namespace weave {

constexpr int kMaxExperts = 512;
constexpr int kMaxRows = 512;

// Routing histogram: 512 integer slots, no allocation.
struct RoutingFeatures {
    int hist[kMaxExperts] = {};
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

// V0 routing_features.hpp provenance flags.
constexpr unsigned kFlagPerExpert = 1u << 0;       // HW_FLAG_PER_EXPERT
constexpr unsigned kFlagAdditiveReload = 1u << 1;  // HW_FLAG_ADDITIVE_RELOAD

struct TimelineParams {
    const int* hist = nullptr;      // n_experts entries
    int n_experts = 0;
    int rows_total = 0;
    int n_active = 0;
    int hot_rows = 0;
    int bm = 1;
    const double* tau_lut = nullptr;  // 1..tau_len, index m-1
    int tau_len = kMaxRows;
    int n1 = 0;
    int n2 = 0;
    int clusters = 1;
    double alpha_wave = 1.0;
    double rho0 = 0.0;
    double kappa_l2_bytes = 0.0;
    double wbytes = 0.0;
    double wpass_us = 0.0;
    double act_per_row = 0.0;
    unsigned flags = 0;
    // Stage 2
    double t0 = 0.0;
    double c_cont = 0.0;
    double phi = 1.0;
    double epi_per_row = 0.0;
    double scat_per_row = 0.0;
    double pull_per_row = 0.0;
    double head_per_row = 0.0;
    double tail_per_row = 0.0;
    double tail_hot = 0.0;
    double hoff = 0.0;
    double m_first_cap = 0.0;
    int owner_comm = 0;
    int dedup = 0;
    long long r_in = 0;
    long long u_in = 0;
};

struct Timeline {
    double predicted_us = 0.0;
    double t_gemm = 0.0;
    double t_wave = 0.0;
    double t_reload = 0.0;
    double t_wpass = 0.0;
    double t_act = 0.0;
    double t_epi = 0.0;
    double t_scat = 0.0;
    double t_pull = 0.0;
    double t_head = 0.0;
    double t_mid = 0.0;
    double t_tail = 0.0;
    double q_wave = 1.0;
    double f_wave = 1.0;
    double rho_l2 = 0.0;
    double tau_us = 0.0;
    long long tiles = 0;
    int bm_eff = 0;
};

inline Timeline eval_timeline(const TimelineParams& p) {
    Timeline out;
    out.bm_eff = p.bm;
    if (p.hist == nullptr || p.tau_lut == nullptr || p.n_experts <= 0 || p.bm <= 0 ||
        p.tau_len <= 0 || p.clusters <= 0)
        return out;
    const bool per_expert = (p.flags & kFlagPerExpert) != 0;
    const bool additive = (p.flags & kFlagAdditiveReload) != 0;
    // --- Stage 1a: exact per-expert tile count and tau sum ---------------------------
    long long k_total = 0;
    double k_tau = 0.0;
    for (int e = 0; e < p.n_experts; ++e) {
        const int rows = p.hist[e];
        if (rows <= 0) continue;
        const long long tiles = (static_cast<long long>(rows) + p.bm - 1) / p.bm;
        k_total += tiles;
        const int idx = rows < p.tau_len ? rows : p.tau_len;
        if (per_expert) {
            k_tau += static_cast<double>(tiles) * p.tau_lut[idx - 1];
        }
    }
    out.tiles = k_total;
    double tau = 0.0;
    double t_wave = 0.0;
    if (per_expert) {
        tau = k_total > 0 ? k_tau / static_cast<double>(k_total) : 0.0;
        const double j = static_cast<double>(k_total) *
                         (static_cast<double>(p.n1) + static_cast<double>(p.n2));
        if (j > 0.0) {
            const double waves = std::ceil(j / static_cast<double>(p.clusters));
            out.q_wave = static_cast<double>(p.clusters) * waves / j;
            out.f_wave = 1.0 + p.alpha_wave * (out.q_wave - 1.0);
            t_wave = (k_tau * (static_cast<double>(p.n1) + static_cast<double>(p.n2)) /
                      static_cast<double>(p.clusters)) * out.f_wave;
        }
    } else {
        const int m_eff = k_total > 0
            ? static_cast<int>(std::lround(static_cast<double>(p.rows_total) /
                                           static_cast<double>(k_total)))
            : 1;
        const int idx = (m_eff < 1 ? 1 : (m_eff > p.tau_len ? p.tau_len : m_eff));
        tau = p.tau_lut[idx - 1];
        const double j = static_cast<double>(k_total) *
                         (static_cast<double>(p.n1) + static_cast<double>(p.n2));
        if (j > 0.0) {
            const double waves = std::ceil(j / static_cast<double>(p.clusters));
            out.q_wave = static_cast<double>(p.clusters) * waves / j;
            out.f_wave = 1.0 + p.alpha_wave * (out.q_wave - 1.0);
            t_wave = (j / static_cast<double>(p.clusters)) * tau * out.f_wave;
        }
    }
    out.tau_us = tau;
    out.t_wave = t_wave;
    // --- Stage 1b: L2 weight reload + memory floor -----------------------------------
    const double w_act = static_cast<double>(p.n_active) * p.wbytes;
    const double denom = w_act + p.kappa_l2_bytes;
    const double rho = denom > 0.0 ? p.rho0 * w_act / denom : 0.0;
    double extra = static_cast<double>(k_total) - static_cast<double>(p.n_active);
    if (extra < 0.0) extra = 0.0;
    out.rho_l2 = rho;
    out.t_wpass = static_cast<double>(p.n_active) * p.wpass_us;
    out.t_reload = extra * rho * p.wpass_us;
    out.t_act = static_cast<double>(p.rows_total) * p.act_per_row;
    if (additive) {
        const double w_add = t_wave + out.t_reload;
        const double base = out.t_wpass + out.t_act;
        out.t_gemm = w_add > base ? w_add : base;
    } else {
        const double mem = out.t_wpass + out.t_reload + out.t_act;
        out.t_gemm = t_wave > mem ? t_wave : mem;
    }
    if (p.hot_rows > 0) {
        const long long j_hot = static_cast<long long>((p.hot_rows + p.bm - 1) / p.bm) *
                                (static_cast<long long>(p.n1) + p.n2);
        const int idx = p.hot_rows < p.tau_len ? p.hot_rows : p.tau_len;
        const double tau_hot = p.tau_lut[idx - 1];
        const double waves = std::ceil(static_cast<double>(j_hot) /
                                       static_cast<double>(p.clusters));
        const double strag = waves * tau_hot;
        if (strag > out.t_gemm) out.t_gemm = strag;
    }
    // --- Stage 2: head / body / tail --------------------------------------------------
    const double d_in = p.dedup ? static_cast<double>(p.u_in) : static_cast<double>(p.r_in);
    const double m_out = static_cast<double>(p.r_in);   // dedup never shrinks the egress
    const double m_first = d_in < p.m_first_cap ? d_in : p.m_first_cap;
    out.t_head = p.t0 + m_first * p.head_per_row;
    out.t_pull = (d_in - m_first) * p.pull_per_row;
    out.t_epi = static_cast<double>(p.rows_total) * p.epi_per_row;
    out.t_scat = m_out * p.scat_per_row;
    double comp = out.t_gemm * p.phi + out.t_epi;
    double comm = 0.0;
    if (p.owner_comm > 0) {
        comp += p.hoff;
        comm = out.t_pull + out.t_scat;
    } else {
        comp += out.t_scat;
        comm = out.t_pull;
    }
    const double mx = comp >= comm ? comp : comm;
    const double mn = comp < comm ? comp : comm;
    out.t_mid = mx + p.c_cont * mn;
    out.t_tail = static_cast<double>(p.rows_total) * p.tail_per_row +
                 p.tail_hot * static_cast<double>(p.hot_rows);
    out.predicted_us = out.t_head + out.t_mid + out.t_tail;
    return out;
}

}  // namespace weave