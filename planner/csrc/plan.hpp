#pragma once
// C++ mirror of planner/plan.py: the same five knobs, the same seven derived parameters.
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace weave {

enum class Platform : int { Sm103 = 0, Sm90 = 1, Gfx942 = 2 };
enum class ScatterOwner : int { EpilogueOnly = 0, CommOnly = 1 };

struct GemmConfig {
    int bn = 128;
    int bk = 128;
    int main_stages = 2;
    int epi_stages = 2;
    int epi_m = 32;
    int epi_n = 128;
    int epi_k = 32;
};

struct WeavePlan {
    Platform platform = Platform::Sm103;
    int bm = 128;
    int dispatch_active_sms = 0;
    int comm_ratio = 4;                 // 4|8 on NVIDIA, 0 ("0-8") or 4 ("4-4") on AMD
    int v_head = 0;
    ScatterOwner scatter_owner = ScatterOwner::EpilogueOnly;
    int dedup_mode = 0;                 // cost-model provenance only
    std::string debug_override;
    std::string source = "hwmodel";
};

inline const char* platform_name(Platform p) {
    switch (p) {
        case Platform::Sm103: return "sm103";
        case Platform::Sm90: return "sm90";
        case Platform::Gfx942: return "gfx942";
    }
    throw std::invalid_argument("unknown platform");
}

inline Platform parse_platform(const char* raw) {
    const std::string text(raw ? raw : "");
    if (text == "sm103") return Platform::Sm103;
    if (text == "sm90") return Platform::Sm90;
    if (text == "gfx942") return Platform::Gfx942;
    throw std::invalid_argument("invalid platform=" + text);
}

inline int store_block_m(int bm, bool is_l2 = false) {
    if (bm <= 16) return 8;
    if (bm <= 64) return 16;
    if (bm == 80) return 8;
    if (bm == 96 || bm == 160) return 16;
    if (bm <= 128) return 32;
    if (bm <= 192) return 48;
    if (bm == 256) return is_l2 ? 8 : 32;
    return is_l2 ? 8 : 24;
}

inline int align_up(int value, int unit = 1024) {
    return (value + unit - 1) / unit * unit;
}

inline int smem_capacity(Platform p) {
    return p == Platform::Gfx942 ? 65536 : 232448;
}

inline int main_stages(Platform p, int bm, int bn, int bk, int epi_stages) {
    const int load_block_m = bm / 2 > 0 ? bm / 2 : 1;
    const int store_l1 = store_block_m(bm);
    const int store_l2 = store_block_m(bm, true);
    const int expert_count = align_up(64 * 4);
    const int send_buffers = 0;                    // reg_pull_bytes=2048 > 0
    const int dispatch_smem = expert_count > send_buffers ? expert_count : send_buffers;
    const int groups = 2;
    const int cd_l1 = groups * store_l1 * (bn / 2) * 2 + groups * store_l1 * 2;
    const int cd_l2 = groups * store_l2 * bn * 2;
    const int cd_smem = align_up(cd_l1 > cd_l2 ? cd_l1 : cd_l2);
    const int task_info = 2 * 32;
    const int barriers = (4 + epi_stages * 2 + 8 * 2 + 2 * 2) * 8;
    const int amax = store_l1 * 8 * 4;
    const int sf = align_up(bm, 128) * (bk / 32) + bn * (bk / 32);
    const int per_stage = load_block_m * bk + bn * bk + sf + 2 * 8;
    const int fixed = dispatch_smem + cd_smem + amax + barriers + task_info + 4;
    int stages = (smem_capacity(p) - fixed) / per_stage;
    const int cap = p == Platform::Gfx942 ? 4 : 12;
    if (stages > cap) stages = cap;
    if (stages < 2) stages = 2;
    return stages;
}

inline bool bm_legal(Platform p, int bm) {
    if (p == Platform::Gfx942) {
        const int legal[] = {16, 32, 64, 128, 192, 256};
        for (int v : legal) if (v == bm) return true;
        return false;
    }
    if (bm == 80 || bm == 96 || bm == 160) return true;
    const int legal[] = {16, 32, 64, 128, 192, 240, 256};
    for (int v : legal) if (v == bm) return true;
    return false;
}

inline GemmConfig derive_gemm_config(Platform platform, int bm) {
    if (!bm_legal(platform, bm)) throw std::invalid_argument("illegal WEAVE_BM");
    GemmConfig cfg;
    cfg.bn = 128;
    cfg.epi_n = cfg.bn;
    cfg.epi_k = platform == Platform::Sm90 ? 16 : 32;
    cfg.bk = (platform == Platform::Sm103 && bm <= 32) ? 256 : 128;
    cfg.epi_stages = (platform == Platform::Sm103 && bm > 240) ? 1 : 2;
    cfg.epi_m = store_block_m(bm);
    cfg.main_stages = main_stages(platform, bm, cfg.bn, cfg.bk, cfg.epi_stages);
    return cfg;
}

inline int parse_int(const char* key, const char* raw, int lo, int hi) {
    const std::string text(raw ? raw : "");
    std::size_t used = 0;
    int value = 0;
    try {
        value = std::stoi(text, &used, 10);
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string("invalid ") + key + "=" + text);
    }
    if (used != text.size() || value < lo || value > hi)
        throw std::invalid_argument(std::string("invalid ") + key + "=" + text);
    return value;
}

inline WeavePlan parse_plan_from_env(Platform platform) {
    WeavePlan plan;
    plan.platform = platform;
    bool used = false;
    auto read = [&used](const char* key) -> const char* {
        const char* value = std::getenv(key);
        if (value != nullptr) used = true;
        return value;
    };
    const bool amd = platform == Platform::Gfx942;
    const char* comm_key = amd ? "WEAVE_CU_WAVE_SPLIT" : "WEAVE_DISPATCH_WARPS";
    const char* other_key = amd ? "WEAVE_DISPATCH_WARPS" : "WEAVE_CU_WAVE_SPLIT";
    if (std::getenv(other_key) != nullptr)
        throw std::invalid_argument(std::string(other_key) + " does not apply to this platform");
    const char* v = nullptr;
    if ((v = read("WEAVE_BM")) != nullptr) plan.bm = parse_int("WEAVE_BM", v, 16, 1024);
    if ((v = read("WEAVE_DISPATCH_ACTIVE_SMS")) != nullptr)
        plan.dispatch_active_sms = parse_int("WEAVE_DISPATCH_ACTIVE_SMS", v, 0, 1024);
    if ((v = read(comm_key)) != nullptr) {
        const std::string text(v);
        if (amd) {
            if (text == "0-8") plan.comm_ratio = 0;
            else if (text == "4-4") plan.comm_ratio = 4;
            else throw std::invalid_argument("invalid WEAVE_CU_WAVE_SPLIT=" + text);
        } else {
            plan.comm_ratio = parse_int(comm_key, v, 4, 8);
            if (plan.comm_ratio != 4 && plan.comm_ratio != 8)
                throw std::invalid_argument("WEAVE_DISPATCH_WARPS must be 4 or 8");
        }
    } else {
        plan.comm_ratio = amd ? 4 : 4;
    }
    if ((v = read("WEAVE_V_HEAD")) != nullptr)
        plan.v_head = parse_int("WEAVE_V_HEAD", v, 0, 64);
    if ((v = read("WEAVE_SCATTER_OWNER")) != nullptr) {
        const std::string text(v);
        if (text == "epilogue_only") plan.scatter_owner = ScatterOwner::EpilogueOnly;
        else if (text == "comm_only") plan.scatter_owner = ScatterOwner::CommOnly;
        else throw std::invalid_argument("invalid WEAVE_SCATTER_OWNER=" + text);
    } else {
        plan.scatter_owner = amd ? ScatterOwner::CommOnly : ScatterOwner::EpilogueOnly;
    }
    if ((v = read("WEAVE_DEDUP_MODE")) != nullptr)
        plan.dedup_mode = parse_int("WEAVE_DEDUP_MODE", v, 0, 1);
    if ((v = read("WEAVE_DEBUG_OVERRIDE")) != nullptr) {
        const std::string text(v);
        if (!text.empty() && (text.front() != '{' || text.back() != '}'))
            throw std::invalid_argument("invalid WEAVE_DEBUG_OVERRIDE: expected a JSON object");
        plan.debug_override = text;
    }
    if (!bm_legal(platform, plan.bm))
        throw std::invalid_argument("WEAVE_BM is not legal on " + std::string(platform_name(platform)));
    plan.source = used ? "env" : "hwmodel";
    return plan;
}

}  // namespace weave