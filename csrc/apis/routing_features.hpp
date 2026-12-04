#pragma once
// =============================================================================
// Variable-token routing feature extraction for the Weave runtime cost model.
//
// Design invariants:
//   - Compiles at most 2 cubins total (int64_t and int32_t index types),
//     never parameterized on num_tokens, num_experts, world, or rank.
//   - Zero dynamic GPU/CPU allocations per step; writes into a pre-allocated
//     int32 buffer of length E + 2*world.
//   - Handles num_tokens == 0 cleanly (memsets out_vec to zero without
//     launching a kernel so the caller's all_reduce never hangs).
//   - reduce_routing_vec performs pure integer aggregation on CPU;
//     select_variant_from_rows / select_variant_from_vec evaluate the exact
//     canonical roofline formula over a compact flat coefficient table in C++
//     with zero per-step heap allocations.
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/python.h>

#include "../runtime/jit.hpp"
#include "../utils/exception.hpp"

namespace deep_gemm::routing_features {

namespace py = pybind11;

static auto get_extract_kernel(const bool is_i64) {
    using KernelPtr = decltype(jit->compile(std::string{}, std::string{}));
    struct CachedKernel {
        const void* runtime_ptr = nullptr;
        KernelPtr kernel;
    };
    thread_local CachedKernel cache[2];
    auto& slot = cache[is_i64 ? 0 : 1];
    const void* cur_runtime = static_cast<const void*>(jit.operator->());
    if (slot.runtime_ptr == cur_runtime and slot.kernel != nullptr)
        return slot.kernel;
    const char* idx_type = is_i64 ? "int64_t" : "int32_t";
    const char* kernel_name = is_i64 ? "weave_extract_routing_vec_i64" : "weave_extract_routing_vec_i32";
    slot.kernel = jit->compile(kernel_name, std::format(R"(
#include <deep_gemm/impls/weave_routing_features.cuh>
using namespace deep_gemm;
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&weave_extract_routing_vec_kernel<{}>);
}}
)", idx_type));
    slot.runtime_ptr = cur_runtime;
    return slot.kernel;
}

static void extract_routing_vec(const torch::Tensor& topk_idx,
                                int num_tokens,
                                int num_experts,
                                int world,
                                int rank,
                                const torch::Tensor& out_vec) {
    DG_HOST_ASSERT(topk_idx.dim() == 2);
    DG_HOST_ASSERT(topk_idx.is_cuda());
    DG_HOST_ASSERT(topk_idx.stride(1) == 1);
    DG_HOST_ASSERT(num_tokens >= 0 and num_tokens <= topk_idx.size(0));
    DG_HOST_ASSERT(num_experts > 0 and world > 0 and (num_experts % world == 0));
    DG_HOST_ASSERT(rank >= 0 and rank < world);

    const int vec_len = num_experts + 2 * world;
    DG_HOST_ASSERT(out_vec.dim() == 1 and out_vec.is_cuda() and out_vec.is_contiguous());
    DG_HOST_ASSERT(out_vec.scalar_type() == torch::kInt32);
    DG_HOST_ASSERT(out_vec.numel() >= vec_len);

    const auto stream = at::cuda::getCurrentCUDAStream();
    DG_CUDA_RUNTIME_CHECK(cudaMemsetAsync(
        out_vec.data_ptr(), 0, static_cast<size_t>(vec_len) * sizeof(int32_t), stream));

    const int num_topk = static_cast<int>(topk_idx.size(1));
    if (num_tokens == 0 or num_topk == 0)
        return;

    const bool is_i64 = topk_idx.scalar_type() == torch::kInt64;
    const bool is_i32 = topk_idx.scalar_type() == torch::kInt32;
    DG_HOST_ASSERT(is_i64 or is_i32);

    const auto kernel = get_extract_kernel(is_i64);

    constexpr int kThreads = 256;
    const int blocks = std::min((num_tokens + kThreads - 1) / kThreads, 64);
    const bool use_smem = vec_len <= 4096;
    const int smem_bytes = use_smem ? vec_len * static_cast<int>(sizeof(int32_t)) : 0;

    jit->launch(kernel, {
        .num_smem_bytes = smem_bytes,
        .grid_dim = dim3(static_cast<unsigned>(blocks), 1, 1),
        .block_dim = dim3(kThreads, 1, 1),
    }, topk_idx.data_ptr(), out_vec.data_ptr(),
       static_cast<int32_t>(num_tokens),
       static_cast<int32_t>(num_topk),
       static_cast<int32_t>(num_experts),
       static_cast<int32_t>(world),
       static_cast<int32_t>(rank),
       static_cast<int64_t>(topk_idx.stride(0)),
       static_cast<int32_t>(use_smem ? 1 : 0));
}

// Pure integer aggregation of the all-reduced [hist(E), r_in(world), u_in(world)]
// CPU vector into `world` rows:
//   [experts, rows, k_tiles[bm_0], ..., k_tiles[bm_{B-1}], r_in, u_in, hot_rows,
//    flat_rows, plan_pad, plan_tiles]
static std::vector<std::vector<int64_t>> reduce_routing_vec(
        const torch::Tensor& cpu_vec,
        int num_experts,
        int world,
        const std::vector<int>& bms) {
    DG_HOST_ASSERT(cpu_vec.dim() == 1 and cpu_vec.is_cpu() and cpu_vec.is_contiguous());
    DG_HOST_ASSERT(num_experts > 0 and world > 0 and (num_experts % world == 0));
    const int vec_len = num_experts + 2 * world;
    DG_HOST_ASSERT(cpu_vec.numel() >= vec_len);
    const bool is_i32 = cpu_vec.scalar_type() == torch::kInt32;
    const bool is_i64 = cpu_vec.scalar_type() == torch::kInt64;
    DG_HOST_ASSERT(is_i32 or is_i64);
    for (int bm : bms)
        DG_HOST_ASSERT(bm > 0);

    const int epr = num_experts / world;
    const size_t n_bm = bms.size();
    const size_t cols = 8 + n_bm;
    std::vector<std::vector<int64_t>> rows(static_cast<size_t>(world),
                                           std::vector<int64_t>(cols, 0));

    const int32_t* p32 = is_i32 ? cpu_vec.data_ptr<int32_t>() : nullptr;
    const int64_t* p64 = is_i64 ? cpu_vec.data_ptr<int64_t>() : nullptr;
    auto at_idx = [p32, p64](int i) -> int64_t {
        return p32 != nullptr ? static_cast<int64_t>(p32[i]) : p64[i];
    };

    for (int j = 0; j < world; ++j) {
        auto& out = rows[static_cast<size_t>(j)];
        int64_t experts = 0;
        int64_t total_rows = 0;
        int64_t hot_rows = 0;
        int64_t plan_pad = 0;
        int64_t plan_tiles = 0;
        const int base = j * epr;
        for (int e = 0; e < epr; ++e) {
            const int64_t m = at_idx(base + e);
            if (m > 0) {
                ++experts;
                total_rows += m;
                if (m > hot_rows)
                    hot_rows = m;
                for (size_t b = 0; b < n_bm; ++b) {
                    const int64_t bm = static_cast<int64_t>(bms[b]);
                    out[2 + b] += (m + bm - 1) / bm;
                }
                const int64_t q = (m + 15) / 16;
                const int64_t qbase = q / 16;
                const int64_t rem = q % 16;
                const int64_t n256 = qbase + (rem >= 12 ? 1 : 0);
                const int64_t n128 = (rem >= 6 && rem <= 11) ? 1 : 0;
                const int64_t n64 = (rem == 3 || rem == 4 || rem == 5 || rem == 11) ? 1 : 0;
                const int64_t n32 = (rem == 2 || rem == 10) ? 1 : 0;
                const int64_t n16 = (rem == 1 || rem == 5 || rem == 9) ? 1 : 0;
                plan_tiles += n256 + n128 + n64 + n32 + n16;
                plan_pad += 256 * n256 + 128 * n128 + 64 * n64 + 32 * n32 + 16 * n16;
            }
        }
        const int64_t denom = std::max<int64_t>(1, experts * hot_rows);
        out[0] = experts;
        out[1] = total_rows;
        out[2 + n_bm] = at_idx(num_experts + j);
        out[3 + n_bm] = at_idx(num_experts + world + j);
        out[4 + n_bm] = hot_rows;
        out[5 + n_bm] = (total_rows * total_rows) / denom;
        out[6 + n_bm] = plan_pad;
        out[7 + n_bm] = plan_tiles;
    }
    return rows;
}

// =============================================================================
// Compact flat-table C++ variant selector (zero per-step heap allocations)
// =============================================================================
// Must stay bit-for-bit identical to weave_moe/mega/costmodel.py::pack_coeff_table
// and rank_cost_us / select_table_rows.
static constexpr int kCoeffStride = 19;
static constexpr int kMetaStride = 5;
static constexpr int32_t kFlagAdaptivePlan  = 1 << 0;
static constexpr int32_t kFlagAdaptiveSub64 = 1 << 1;
static constexpr int32_t kFlagGemm2Separate = 1 << 2;
static constexpr int32_t kFlagCommMeanRows  = 1 << 3;
static constexpr int32_t kFlagIsDefault     = 1 << 4;

static inline int64_t quant_tiles_i64(const int64_t k, const int64_t w) {
    return w > 0 ? w * ((k + w - 1) / w) : k;
}

static std::tuple<int, double, double> select_variant_core(
        const int64_t* feat_rows,
        int world,
        int row_stride,
        int n_bm,
        const double* params,
        const int32_t* meta,
        int num_variants,
        int default_idx,
        int default_block_m,
        double min_gain) {
    DG_HOST_ASSERT(num_variants > 0 and world > 0 and n_bm >= 0);
    const int r_col = 2 + n_bm;
    const int u_col = 3 + n_bm;
    const int h_col = 4 + n_bm;
    const int flat_col = 5 + n_bm;
    const int pad_col = 6 + n_bm;
    const int tile_col = 7 + n_bm;
    DG_HOST_ASSERT(row_stride > h_col);
    const bool has_flat = row_stride > flat_col;
    const bool has_ext = row_stride > tile_col;

    double sum_rows = 0.0;
    for (int j = 0; j < world; ++j)
        sum_rows += static_cast<double>(feat_rows[static_cast<size_t>(j) * static_cast<size_t>(row_stride) + 1]);
    const double mean_rows = sum_rows / static_cast<double>(world);

    // High-block guard, identical to select_features / _select_table_rows_py: when every
    // active expert averages < 2 rows, a 64/128-row tile is almost pure padding and the
    // fitted tau no longer describes the work, so tall tiles are not candidates.
    double max_mean = 0.0;
    bool any_active = false;
    for (int j = 0; j < world; ++j) {
        const int64_t* row = feat_rows + static_cast<size_t>(j) * static_cast<size_t>(row_stride);
        if (row[0] > 0) {
            any_active = true;
            const double m = static_cast<double>(row[1]) / static_cast<double>(row[0]);
            if (m > max_mean)
                max_mean = m;
        }
    }
    bool narrow_only = false;
    if (any_active and max_mean < 2.0) {
        for (int v = 0; v < num_variants; ++v) {
            if (meta[static_cast<size_t>(v) * kMetaStride + 2] <= 32) {
                narrow_only = true;
                break;
            }
        }
    }

    double totals_stack[64];
    std::vector<double> totals_heap;
    double* totals = totals_stack;
    if (num_variants > 64) {
        totals_heap.resize(static_cast<size_t>(num_variants));
        totals = totals_heap.data();
    }

    int best_idx = 0;
    double best_us = std::numeric_limits<double>::infinity();
    int ref_idx = -1;
    double ref_us = std::numeric_limits<double>::infinity();
    double min1 = std::numeric_limits<double>::infinity();
    double min2 = std::numeric_limits<double>::infinity();
    bool has_switch_guard = false;

    for (int v = 0; v < num_variants; ++v) {
        const double* p = params + static_cast<size_t>(v) * kCoeffStride;
        const int32_t* m = meta + static_cast<size_t>(v) * kMetaStride;
        const int c1 = 2 + static_cast<int>(m[0]);
        const int c2 = 2 + static_cast<int>(m[1]);
        const int bm = static_cast<int>(m[2]);
        const int64_t qw = static_cast<int64_t>(m[3]);
        const int32_t flags = m[4];
        const bool use_plan = (flags & kFlagAdaptivePlan) != 0;
        const bool sub64 = (flags & kFlagAdaptiveSub64) != 0;
        const bool sep = (flags & kFlagGemm2Separate) != 0;
        const bool use_mean_comm = (flags & kFlagCommMeanRows) != 0;

        if (narrow_only and bm > 32) {
            totals[v] = std::numeric_limits<double>::infinity();
            continue;
        }

        const double t0 = p[0];
        const double tau = p[1];
        const double tx1 = p[2];
        const double tx2 = p[3];
        const double gam = p[4];
        const double psi = p[5];
        const double dup = p[6];
        const double inv_p = p[7];
        const double hot_c = p[8];
        const double flat_c = p[9];
        const double imb_c = p[10];
        const double comp_r = p[11];
        const double span_c = p[12];
        const double span_cap = p[13];
        const double reg_cut = p[14];
        const double t0_low = p[15];
        const double tau_low = p[16];
        if (v != default_idx and p[17] > 0.0)
            has_switch_guard = true;

        const bool p_add = inv_p >= 0.999;
        const bool p_max = inv_p <= 0.02;
        const double pwr = (p_add or p_max) ? 0.0 : (1.0 / inv_p);

        double worst = 0.0;
        for (int j = 0; j < world; ++j) {
            const int64_t* row = feat_rows + static_cast<size_t>(j) * static_cast<size_t>(row_stride);
            const int64_t n_act = row[0];
            const int64_t r_rows = row[1];
            int64_t kx1 = 0;
            int64_t kx2 = 0;
            int64_t flat_v = 0;
            if (sub64) {
                const int64_t k1 = quant_tiles_i64(row[c1], qw);
                kx1 = k1 > n_act ? (k1 - n_act) : 0;
                const int64_t pt = has_ext ? row[tile_col] : 0;
                kx2 = pt > n_act ? (pt - n_act) : 0;
            } else if (use_plan) {
                const int64_t k1 = has_ext ? row[tile_col] : 0;
                kx1 = k1 > n_act ? (k1 - n_act) : 0;
                flat_v = has_ext ? row[pad_col] : 0;
            } else {
                const int64_t k1 = quant_tiles_i64(row[c1], qw);
                kx1 = k1 > n_act ? (k1 - n_act) : 0;
                if (sep) {
                    const int64_t k2 = quant_tiles_i64(row[c2], qw);
                    kx2 = k2 > n_act ? (k2 - n_act) : 0;
                }
                flat_v = has_flat ? row[flat_col] : 0;
            }
            const double d_act = static_cast<double>(n_act);
            const double d_rows = static_cast<double>(r_rows);
            const double d_rin = static_cast<double>(row[r_col]);
            const double d_uin = static_cast<double>(row[u_col]);
            const double d_hot = static_cast<double>(row[h_col]);
            const double excess = d_rows > mean_rows ? (d_rows - mean_rows) : 0.0;
            const bool use_low = reg_cut > 0.0 and n_act > 0 and (d_rows / d_act) <= reg_cut;
            const double t0_e = use_low ? t0_low : t0;
            const double tau_e = use_low ? tau_low : tau;

            double comp = tau_e * d_act + tx1 * static_cast<double>(kx1) + tx2 * static_cast<double>(kx2);
            if (flat_c != 0.0 and flat_v != 0)
                comp += flat_c * static_cast<double>(flat_v);
            if (comp_r != 0.0 and d_rows > 0.0)
                comp += comp_r * d_rows;
            if (span_c > 0.0 and d_hot > 0.0 and d_rows > 0.0) {
                const double h_cap = d_hot < span_cap ? d_hot : span_cap;
                const double strag = span_c * h_cap * (d_hot / d_rows);
                if (strag > comp)
                    comp = strag;
            }
            const double dup_in = d_rin > d_uin ? (d_rin - d_uin) : 0.0;
            const double c_rows = use_mean_comm ? mean_rows : d_rows;
            double comm = gam * c_rows + psi * d_uin + dup * dup_in;
            if (imb_c != 0.0 and excess > 0.0)
                comm += imb_c * excess;

            double c;
            if (p_add or comp <= 0.0 or comm <= 0.0) {
                c = comp + comm;
            } else if (p_max) {
                c = comp >= comm ? comp : comm;
            } else {
                const double mx = comp >= comm ? comp : comm;
                c = mx * std::pow(std::pow(comp / mx, pwr) + std::pow(comm / mx, pwr), inv_p);
            }
            if (hot_c > 0.0 and d_hot > 0.0)
                c += hot_c * d_hot;
            const double total_j = t0_e + c;
            if (total_j > worst)
                worst = total_j;
        }
        totals[v] = worst;
        if (worst < best_us) {
            best_us = worst;
            best_idx = v;
        }
        if (default_block_m > 0 and bm == default_block_m and worst < ref_us) {
            ref_us = worst;
            ref_idx = v;
        }
        if (worst < min1) {
            min2 = min1;
            min1 = worst;
        } else if (worst < min2) {
            min2 = worst;
        }
    }

    const bool default_excluded =
        narrow_only and default_idx >= 0 and default_idx < num_variants and
        meta[static_cast<size_t>(default_idx) * kMetaStride + 2] > 32;
    if (has_switch_guard and default_idx >= 0 and default_idx < num_variants and not default_excluded) {
        int order_stack[64];
        std::vector<int> order_heap;
        int* order = order_stack;
        if (num_variants > 64) {
            order_heap.resize(static_cast<size_t>(num_variants));
            order = order_heap.data();
        }
        for (int v = 0; v < num_variants; ++v)
            order[v] = v;
        std::stable_sort(order, order + num_variants,
                         [totals](int a, int b) { return totals[a] < totals[b]; });
        const double dcost = totals[default_idx];
        for (int k = 0; k < num_variants; ++k) {
            const int v = order[k];
            if (narrow_only and meta[static_cast<size_t>(v) * kMetaStride + 2] > 32)
                continue;
            if (v == default_idx) {
                best_idx = v;
                best_us = totals[v];
                break;
            }
            const double mg = params[static_cast<size_t>(v) * kCoeffStride + 17];
            if (mg <= 0.0 or totals[v] <= dcost * (1.0 - mg)) {
                best_idx = v;
                best_us = totals[v];
                break;
            }
        }
    }

    if (default_block_m > 0 and ref_idx >= 0
            and static_cast<int>(meta[static_cast<size_t>(best_idx) * kMetaStride + 2]) != default_block_m
            and ref_us > 0.0) {
        double mg = min_gain;
        if (mg < 0.0) {
            mg = params[static_cast<size_t>(best_idx) * kCoeffStride + 18]
                 + params[static_cast<size_t>(ref_idx) * kCoeffStride + 18];
            if (mg <= 0.0)
                mg = 0.03;
        }
        if (not (best_us <= ref_us * (1.0 - mg))) {
            best_idx = ref_idx;
            best_us = ref_us;
        }
    }

    const double margin = (num_variants > 1)
        ? (best_us > 0.0 ? (min2 - best_us) / best_us : std::numeric_limits<double>::infinity())
        : std::numeric_limits<double>::infinity();
    return std::make_tuple(best_idx, best_us, margin);
}

static std::tuple<int, double, double> select_variant_from_rows(
        const std::vector<std::vector<int64_t>>& rows,
        const py::buffer& params_buf,
        const py::buffer& meta_buf,
        int num_variants,
        int n_bm,
        int default_idx,
        int default_block_m,
        double min_gain) {
    DG_HOST_ASSERT(not rows.empty());
    const int world = static_cast<int>(rows.size());
    const int row_stride = static_cast<int>(rows[0].size());
    DG_HOST_ASSERT(row_stride >= 5 + n_bm);

    const py::buffer_info pinfo = params_buf.request();
    const py::buffer_info minfo = meta_buf.request();
    DG_HOST_ASSERT(pinfo.ndim == 1 and pinfo.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(pinfo.strides[0] == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(pinfo.size >= static_cast<py::ssize_t>(num_variants) * kCoeffStride);
    DG_HOST_ASSERT(minfo.ndim == 1 and minfo.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(minfo.strides[0] == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(minfo.size >= static_cast<py::ssize_t>(num_variants) * kMetaStride);

    int64_t flat_stack[64 * 24];
    std::vector<int64_t> flat_heap;
    int64_t* flat = flat_stack;
    if (world > 64 or row_stride > 24) {
        flat_heap.resize(static_cast<size_t>(world) * static_cast<size_t>(row_stride));
        flat = flat_heap.data();
    }
    for (int j = 0; j < world; ++j) {
        DG_HOST_ASSERT(static_cast<int>(rows[static_cast<size_t>(j)].size()) == row_stride);
        std::copy(rows[static_cast<size_t>(j)].begin(), rows[static_cast<size_t>(j)].end(),
                  flat + static_cast<size_t>(j) * static_cast<size_t>(row_stride));
    }
    return select_variant_core(
        flat, world, row_stride, n_bm,
        static_cast<const double*>(pinfo.ptr),
        static_cast<const int32_t*>(minfo.ptr),
        num_variants, default_idx, default_block_m, min_gain);
}

static std::tuple<int, double, double> select_variant_from_vec(
        const torch::Tensor& cpu_vec,
        int num_experts,
        int world,
        const std::vector<int>& bms,
        const py::buffer& params_buf,
        const py::buffer& meta_buf,
        int num_variants,
        int default_idx,
        int default_block_m,
        double min_gain,
        double scale = 1.0) {
    DG_HOST_ASSERT(cpu_vec.dim() == 1 and cpu_vec.is_cpu() and cpu_vec.is_contiguous());
    DG_HOST_ASSERT(num_experts > 0 and world > 0 and (num_experts % world == 0));
    const int vec_len = num_experts + 2 * world;
    DG_HOST_ASSERT(cpu_vec.numel() >= vec_len);
    const bool is_i32 = cpu_vec.scalar_type() == torch::kInt32;
    const bool is_i64 = cpu_vec.scalar_type() == torch::kInt64;
    DG_HOST_ASSERT(is_i32 or is_i64);
    const int n_bm = static_cast<int>(bms.size());
    for (int bm : bms)
        DG_HOST_ASSERT(bm > 0);

    const py::buffer_info pinfo = params_buf.request();
    const py::buffer_info minfo = meta_buf.request();
    DG_HOST_ASSERT(pinfo.ndim == 1 and pinfo.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(pinfo.strides[0] == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(pinfo.size >= static_cast<py::ssize_t>(num_variants) * kCoeffStride);
    DG_HOST_ASSERT(minfo.ndim == 1 and minfo.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(minfo.strides[0] == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(minfo.size >= static_cast<py::ssize_t>(num_variants) * kMetaStride);

    const int epr = num_experts / world;
    const int row_stride = 8 + n_bm;
    int64_t flat_stack[64 * 24];
    std::vector<int64_t> flat_heap;
    int64_t* flat = flat_stack;
    if (world > 64 or row_stride > 24) {
        flat_heap.resize(static_cast<size_t>(world) * static_cast<size_t>(row_stride));
        flat = flat_heap.data();
    }

    const int32_t* p32 = is_i32 ? cpu_vec.data_ptr<int32_t>() : nullptr;
    const int64_t* p64 = is_i64 ? cpu_vec.data_ptr<int64_t>() : nullptr;
    const bool do_scale = (scale != 1.0);
    auto at_idx = [p32, p64, do_scale, scale](int i) -> int64_t {
        const int64_t raw = p32 != nullptr ? static_cast<int64_t>(p32[i]) : p64[i];
        if (not do_scale)
            return raw;
        return static_cast<int64_t>(static_cast<double>(raw) * scale + 0.5);
    };

    for (int j = 0; j < world; ++j) {
        int64_t* out = flat + static_cast<size_t>(j) * static_cast<size_t>(row_stride);
        for (int b = 0; b < n_bm; ++b)
            out[2 + b] = 0;
        int64_t experts = 0;
        int64_t total_rows = 0;
        int64_t hot_rows = 0;
        int64_t plan_pad = 0;
        int64_t plan_tiles = 0;
        const int base = j * epr;
        for (int e = 0; e < epr; ++e) {
            const int64_t m = at_idx(base + e);
            if (m > 0) {
                ++experts;
                total_rows += m;
                if (m > hot_rows)
                    hot_rows = m;
                for (int b = 0; b < n_bm; ++b) {
                    const int64_t bm = static_cast<int64_t>(bms[static_cast<size_t>(b)]);
                    out[2 + b] += (m + bm - 1) / bm;
                }
                const int64_t q = (m + 15) / 16;
                const int64_t qbase = q / 16;
                const int64_t rem = q % 16;
                const int64_t n256 = qbase + (rem >= 12 ? 1 : 0);
                const int64_t n128 = (rem >= 6 && rem <= 11) ? 1 : 0;
                const int64_t n64 = (rem == 3 || rem == 4 || rem == 5 || rem == 11) ? 1 : 0;
                const int64_t n32 = (rem == 2 || rem == 10) ? 1 : 0;
                const int64_t n16 = (rem == 1 || rem == 5 || rem == 9) ? 1 : 0;
                plan_tiles += n256 + n128 + n64 + n32 + n16;
                plan_pad += 256 * n256 + 128 * n128 + 64 * n64 + 32 * n32 + 16 * n16;
            }
        }
        const int64_t denom = std::max<int64_t>(1, experts * hot_rows);
        out[0] = experts;
        out[1] = total_rows;
        out[2 + n_bm] = at_idx(num_experts + j);
        out[3 + n_bm] = at_idx(num_experts + world + j);
        out[4 + n_bm] = hot_rows;
        out[5 + n_bm] = (total_rows * total_rows) / denom;
        out[6 + n_bm] = plan_pad;
        out[7 + n_bm] = plan_tiles;
    }

    return select_variant_core(
        flat, world, row_stride, n_bm,
        static_cast<const double*>(pinfo.ptr),
        static_cast<const int32_t*>(minfo.ptr),
        num_variants, default_idx, default_block_m, min_gain);
}

static void register_apis(py::module_& m) {
    m.def("extract_routing_vec", &extract_routing_vec,
          py::arg("topk_idx"),
          py::arg("num_tokens"),
          py::arg("num_experts"),
          py::arg("world"),
          py::arg("rank"),
          py::arg("out_vec"));
    m.def("reduce_routing_vec", &reduce_routing_vec,
          py::arg("cpu_vec"),
          py::arg("num_experts"),
          py::arg("world"),
          py::arg("bms"));
    m.def("select_variant_from_rows", &select_variant_from_rows,
          py::arg("rows"),
          py::arg("params_buf"),
          py::arg("meta_buf"),
          py::arg("num_variants"),
          py::arg("n_bm"),
          py::arg("default_idx") = -1,
          py::arg("default_block_m") = -1,
          py::arg("min_gain") = -1.0);
    m.def("select_variant_from_vec", &select_variant_from_vec,
          py::arg("cpu_vec"),
          py::arg("num_experts"),
          py::arg("world"),
          py::arg("bms"),
          py::arg("params_buf"),
          py::arg("meta_buf"),
          py::arg("num_variants"),
          py::arg("default_idx") = -1,
          py::arg("default_block_m") = -1,
          py::arg("min_gain") = -1.0,
          py::arg("scale") = 1.0);
}

}  // namespace deep_gemm::routing_features
