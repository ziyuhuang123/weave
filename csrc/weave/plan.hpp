#pragma once
// Single C++ mirror of weave/plan.py: same field order, same 7 public knobs.
#include <cstdlib>
#include <stdexcept>
#include <string>
namespace weave {
enum class WarpSplit : int { Auto = 0, D4N8E = 1, D8N8E = 2, Split0_8 = 3, Split4_4 = 4, Split8_0 = 5 };
enum class ScatterOwner : int { Auto = 0, EpilogueOnly = 1, CommOnly = 2 };
struct WeavePlan {
    int dedup_mode = 0;
    int reg_pull_bytes = 2048;
    WarpSplit warp_split = WarpSplit::Auto;
    int comm_sms = 0;
    int v_head = 0;
    ScatterOwner scatter_owner = ScatterOwner::Auto;
    std::string debug_override;
    std::string source = "hwmodel";
};
static_assert(sizeof(WarpSplit) == sizeof(int), "WarpSplit must have int layout");
static_assert(sizeof(ScatterOwner) == sizeof(int), "ScatterOwner must have int layout");
inline int parse_plan_int(const char* key, const char* raw, int lo, int hi,
                          const int* allowed, int n_allowed) {
    std::string text(raw);
    std::size_t used = 0;
    int value = 0;
    try {
        value = std::stoi(text, &used, 10);
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string("invalid ") + key + "=" + text);
    }
    if (used != text.size() || value < lo || value > hi) {
        throw std::invalid_argument(std::string("invalid ") + key + "=" + text);
    }
    if (allowed != nullptr) {
        bool hit = false;
        for (int i = 0; i < n_allowed; ++i) hit = hit || allowed[i] == value;
        if (!hit) throw std::invalid_argument(std::string("invalid ") + key + "=" + text);
    }
    return value;
}
inline WarpSplit parse_warp_split(const char* raw) {
    const std::string text(raw);
    if (text == "auto") return WarpSplit::Auto;
    if (text == "4d4n8e") return WarpSplit::D4N8E;
    if (text == "8d4n8e") return WarpSplit::D8N8E;
    if (text == "0-8") return WarpSplit::Split0_8;
    if (text == "4-4") return WarpSplit::Split4_4;
    if (text == "8-0") return WarpSplit::Split8_0;
    throw std::invalid_argument("invalid WEAVE_WARP_SPLIT=" + text);
}
inline ScatterOwner parse_scatter_owner(const char* raw) {
    const std::string text(raw);
    if (text == "auto") return ScatterOwner::Auto;
    if (text == "epilogue_only") return ScatterOwner::EpilogueOnly;
    if (text == "comm_only") return ScatterOwner::CommOnly;
    throw std::invalid_argument("invalid WEAVE_SCATTER_OWNER=" + text);
}
inline WeavePlan parse_plan_from_env() {
    WeavePlan plan;
    bool used = false;
    auto read = [&used](const char* key) -> const char* {
        const char* value = std::getenv(key);
        if (value != nullptr) used = true;
        return value;
    };
    const int reg_allowed[] = {1024, 2048, 4096};
    const char* v = nullptr;
    if ((v = read("WEAVE_DEDUP_MODE")) != nullptr)
        plan.dedup_mode = parse_plan_int("WEAVE_DEDUP_MODE", v, 0, 1, nullptr, 0);
    if ((v = read("WEAVE_REG_PULL_BYTES")) != nullptr)
        plan.reg_pull_bytes = parse_plan_int("WEAVE_REG_PULL_BYTES", v, 1024, 4096, reg_allowed, 3);
    if ((v = read("WEAVE_WARP_SPLIT")) != nullptr) plan.warp_split = parse_warp_split(v);
    if ((v = read("WEAVE_COMM_SMS")) != nullptr)
        plan.comm_sms = parse_plan_int("WEAVE_COMM_SMS", v, 0, 148, nullptr, 0);
    if ((v = read("WEAVE_V_HEAD")) != nullptr)
        plan.v_head = parse_plan_int("WEAVE_V_HEAD", v, 0, 64, nullptr, 0);
    if ((v = read("WEAVE_SCATTER_OWNER")) != nullptr) plan.scatter_owner = parse_scatter_owner(v);
    if ((v = read("WEAVE_DEBUG_OVERRIDE")) != nullptr) {
        const std::string text(v);
        if (!text.empty() && (text.front() != '{' || text.back() != '}'))
            throw std::invalid_argument("invalid WEAVE_DEBUG_OVERRIDE: expected JSON object");
        plan.debug_override = text;
    }
    plan.source = used ? "env" : "hwmodel";
    return plan;
}
}  // namespace weave