// C ABI for the zero-heap timeline engine.  Struct-passing keeps the ctypes mirror exact:
// every field below is mirrored, in order, by planner/cpp_bridge.py.
#include "costmodel.hpp"

extern "C" {

constexpr int kWeaveAbiVersion = 1;

struct WeaveTimelineParamsC {
    int abi_version;
    const int* hist;
    int n_experts;
    int rows_total;
    int n_active;
    int hot_rows;
    int bm;
    const double* tau_lut;
    int tau_len;
    int n1;
    int n2;
    int clusters;
    double alpha_wave;
    double rho0;
    double kappa_l2_bytes;
    double wbytes;
    double wpass_us;
    double act_per_row;
    unsigned int flags;
    double t0;
    double c_cont;
    double phi;
    double epi_per_row;
    double scat_per_row;
    double pull_per_row;
    double head_per_row;
    double tail_per_row;
    double tail_hot;
    double hoff;
    double m_first_cap;
    int owner_comm;
    int dedup;
    long long r_in;
    long long u_in;
};

struct WeaveTimelineC {
    double predicted_us;
    double t_gemm;
    double t_wave;
    double t_reload;
    double t_wpass;
    double t_act;
    double t_epi;
    double t_scat;
    double t_pull;
    double t_head;
    double t_mid;
    double t_tail;
    double q_wave;
    double f_wave;
    double rho_l2;
    double tau_us;
    long long tiles;
    int bm_eff;
};

WeaveTimelineC weave_eval_timeline_c(const WeaveTimelineParamsC* in) {
    WeaveTimelineC out{};
    if (in == nullptr || in->abi_version != kWeaveAbiVersion) return out;
    weave::TimelineParams p;
    p.hist = in->hist;
    p.n_experts = in->n_experts;
    p.rows_total = in->rows_total;
    p.n_active = in->n_active;
    p.hot_rows = in->hot_rows;
    p.bm = in->bm;
    p.tau_lut = in->tau_lut;
    p.tau_len = in->tau_len;
    p.n1 = in->n1;
    p.n2 = in->n2;
    p.clusters = in->clusters;
    p.alpha_wave = in->alpha_wave;
    p.rho0 = in->rho0;
    p.kappa_l2_bytes = in->kappa_l2_bytes;
    p.wbytes = in->wbytes;
    p.wpass_us = in->wpass_us;
    p.act_per_row = in->act_per_row;
    p.flags = in->flags;
    p.t0 = in->t0;
    p.c_cont = in->c_cont;
    p.phi = in->phi;
    p.epi_per_row = in->epi_per_row;
    p.scat_per_row = in->scat_per_row;
    p.pull_per_row = in->pull_per_row;
    p.head_per_row = in->head_per_row;
    p.tail_per_row = in->tail_per_row;
    p.tail_hot = in->tail_hot;
    p.hoff = in->hoff;
    p.m_first_cap = in->m_first_cap;
    p.owner_comm = in->owner_comm;
    p.dedup = in->dedup;
    p.r_in = in->r_in;
    p.u_in = in->u_in;
    const weave::Timeline t = weave::eval_timeline(p);
    out.predicted_us = t.predicted_us;
    out.t_gemm = t.t_gemm;
    out.t_wave = t.t_wave;
    out.t_reload = t.t_reload;
    out.t_wpass = t.t_wpass;
    out.t_act = t.t_act;
    out.t_epi = t.t_epi;
    out.t_scat = t.t_scat;
    out.t_pull = t.t_pull;
    out.t_head = t.t_head;
    out.t_mid = t.t_mid;
    out.t_tail = t.t_tail;
    out.q_wave = t.q_wave;
    out.f_wave = t.f_wave;
    out.rho_l2 = t.rho_l2;
    out.tau_us = t.tau_us;
    out.tiles = t.tiles;
    out.bm_eff = t.bm_eff;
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

}  // extern "C"