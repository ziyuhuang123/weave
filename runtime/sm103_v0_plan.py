"""V0 host arithmetic for SM103: ``WeavePlan`` -> the 30 template arguments of the port.

Every helper mirrors one V0 host function (``csrc/apis/mega_moe_v2.cpp`` and
``layout/mega_moe_inference.cuh``) and keeps the V0 name in its docstring.  The five-knob
plan drives BLOCK_M, the dispatch SM count, the dispatch warp count and the scatter owner;
the seven derived parameters (``derive_gemm_config``) drive BLOCK_K, MAIN_STAGES and the
epilogue geometry.  Nothing here reads the environment.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from planner.plan import GemmConfig, WeavePlan, derive_gemm_config

SMEM_CAPACITY = 232448
CANDIDATE_BLOCK_M = (16, 32, 64, 80, 96, 128, 160, 192, 240)
MIN_CANDIDATE_BLOCK_M = 16
MAX_CANDIDATE_BLOCK_M = 240
LCM_CANDIDATE_BLOCK_M = 1920
BLOCK_N = 128
GRAN_K = 32
MAX_SWIZZLE_GROUP_M = 4
CTAS_PER_CLUSTER = 2


def align(value: int, unit: int) -> int:
    return (value + unit - 1) // unit * unit


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


@dataclass(frozen=True)
class Geometry:
    """One MoE layer plus the launch shape."""
    num_ranks: int
    num_experts: int
    num_topk: int
    hidden: int
    intermediate_hidden: int
    num_sms: int = 148
    num_shared_experts: int = 0
    mma: str = "fp8xfp4"

    @property
    def experts_per_rank(self) -> int:
        return self.num_experts // self.num_ranks

    @property
    def mma_elem_bytes(self) -> int:
        return 2 if self.mma == "bf16xbf16" else 1

    @property
    def with_sf(self) -> bool:
        return self.mma != "bf16xbf16"


def token_capacity(num_tokens: int, num_ranks: int = 2) -> int:
    """V0 ``get_token_alignment`` rounding of a per-rank token count."""
    return align(max(ceil_div(num_tokens, num_ranks), MIN_CANDIDATE_BLOCK_M),
                 LCM_CANDIDATE_BLOCK_M)


def num_l1_warmup_waves(num_total_m_blocks: int, num_clusters: int, num_l1_n_clusters: int,
                        num_l2_n_clusters: int,
                        max_group_m: int = MAX_SWIZZLE_GROUP_M) -> int:
    """``mega_moe::inference::get_num_l1_warmup_waves``."""
    first_l2 = ceil_div(num_clusters, num_l2_n_clusters) + (max_group_m - 1)
    warm_first = ceil_div(first_l2 * num_l1_n_clusters, num_clusters)
    interleave = num_l1_n_clusters - num_l2_n_clusters if num_l1_n_clusters > num_l2_n_clusters else 0
    trailing = num_total_m_blocks - 1 if num_total_m_blocks > 0 else 0
    warm_interleave = ceil_div(max_group_m * num_l1_n_clusters + trailing * interleave,
                               num_clusters) + 1
    return max(warm_first, warm_interleave)


def max_live_pool_blocks(num_total_m_blocks: int, num_sms: int, hidden: int,
                         intermediate_hidden: int) -> int:
    """``mega_moe::inference::get_num_max_live_pool_blocks`` (2 CTAs/cluster, 128 N)."""
    if (intermediate_hidden * 2) % (CTAS_PER_CLUSTER * BLOCK_N):
        raise ValueError("intermediate_hidden*2 must tile 2x128 columns")
    if hidden % (CTAS_PER_CLUSTER * BLOCK_N):
        raise ValueError("hidden must tile 2x128 columns")
    clusters = num_sms // CTAS_PER_CLUSTER
    l1_n = intermediate_hidden * 2 // (CTAS_PER_CLUSTER * BLOCK_N)
    l2_n = hidden // (CTAS_PER_CLUSTER * BLOCK_N)
    l1_clusters = num_total_m_blocks * l1_n
    l1_waves = ceil_div(l1_clusters, clusters)
    warmup = min(num_l1_warmup_waves(num_total_m_blocks, clusters, l1_n, l2_n), l1_waves)
    warmed = min(warmup * clusters, l1_clusters)
    live_after = ceil_div(warmed, l1_n)
    growth = ceil_div(num_total_m_blocks * (l2_n - l1_n), l2_n) if l2_n > l1_n else 0
    margin = ceil_div(clusters, min(l1_n, l2_n)) + (MAX_SWIZZLE_GROUP_M - 1)
    return min(num_total_m_blocks, live_after + growth + margin)


def sf_ring_tokens(num_ring_tokens: int, block_m: int) -> int:
    return (num_ring_tokens // block_m) * align(block_m, 128)


def ring_tokens(geometry: Geometry, num_max_tokens_per_rank: int):
    """``get_symm_buffer_size``: worst-case live pool over every candidate BLOCK_M."""
    active_topk = min(geometry.num_topk, geometry.experts_per_rank)
    max_routed = num_max_tokens_per_rank * geometry.num_ranks * active_topk
    ring = 0
    for block_m in CANDIDATE_BLOCK_M:
        pool = ceil_div(max_routed, block_m) + geometry.experts_per_rank
        live = max_live_pool_blocks(pool, geometry.num_sms, geometry.hidden,
                                    geometry.intermediate_hidden)
        ring = max(ring, live * block_m)
    ring = align(ring, LCM_CANDIDATE_BLOCK_M)
    if not geometry.with_sf:
        return ring, 0
    return ring, max(sf_ring_tokens(ring, bm) for bm in CANDIDATE_BLOCK_M)


def default_store_block_m(block_m: int, is_l2: bool = False) -> int:
    """``default_store_block_m_v2`` (the planner's closed form owns L1; L2 only differs at 256)."""
    from planner.plan import store_block_m
    return store_block_m(block_m, is_l2)


def block_config(geometry: Geometry, num_tokens: int):
    """``get_block_config_v2``: (BLOCK_M, STORE_BLOCK_M, STORE_BLOCK_M_L2, BLOCK_K, threads)."""
    expected = num_tokens * geometry.num_ranks * geometry.num_topk / geometry.num_experts
    covered = expected + (3.0 if expected >= 240.0 else 1.0) * math.sqrt(expected)
    block_m = 16 if expected <= 10 else 32
    if expected > 24:
        pool = int(math.ceil(covered / 240))
        if pool == 1 and covered > 192 and geometry.experts_per_rank < 14:
            pool = 2
        for candidate in (64, 128, 192, 240):
            block_m = candidate
            if pool * candidate >= covered:
                break
    block_k = 128 // geometry.mma_elem_bytes
    return (block_m, default_store_block_m(block_m, False),
            default_store_block_m(block_m, True), block_k, 2 * 128)


def pull_config(hidden_bytes: int):
    """``get_pull_config_v2``: (kNumBytesPerPull, kNumPullTokens)."""
    if hidden_bytes <= 0 or hidden_bytes > 16384 or hidden_bytes % 128:
        raise ValueError(f"hidden bytes {hidden_bytes} outside V0's pull table")
    table = {512: (512, 8), 768: (768, 5), 1024: (1024, 4), 1536: (1536, 3), 2048: (2048, 2),
             2304: (2304, 2), 3072: (3072, 1), 3584: (3584, 1), 4096: (4096, 1),
             4608: (4608, 1), 5120: (5120, 1), 6144: (3072, 1), 7168: (3584, 1),
             8192: (4096, 1), 10240: (2560, 1), 14336: (3584, 1)}
    if hidden_bytes in table:
        return table[hidden_bytes]
    if hidden_bytes <= 4096:
        return hidden_bytes, 4096 // hidden_bytes
    per_pull = hidden_bytes
    while per_pull > 4096 and per_pull % 32 == 0:
        per_pull //= 2
    return per_pull, 1


def pipeline_config(geometry: Geometry, *, block_m: int, store_bm_l1: int, store_bm_l2: int,
                    sf_block_m: int, sf_block_n: int, num_bytes_per_pull: int,
                    num_pull_tokens: int, num_dispatch_warps: int, num_epilogue_warps: int,
                    reg_pull_bytes: int, num_epilogue_stages: int = 2,
                    stages_override: int = 0, block_k: int = 0):
    """``get_pipeline_config_v2``: (kNumStages, smem_size) for the derived BLOCK_K."""
    smem_unit = 1024
    tma_store_stages = 2
    elem = geometry.mma_elem_bytes
    block_k = int(block_k) if block_k else block_k_of(geometry)
    load_block_m = block_m // 2
    expert_count = align(geometry.num_experts * 4, smem_unit)
    send_buffers = 0 if reg_pull_bytes > 0 else align(
        num_dispatch_warps * (num_bytes_per_pull * num_pull_tokens), smem_unit)
    dispatch_smem = max(expert_count, send_buffers)
    groups = num_epilogue_warps // 4
    cd_l1 = (groups * store_bm_l1 * (BLOCK_N // 2) * tma_store_stages * elem
             + (groups * store_bm_l1 * 2 if geometry.with_sf else 0))
    cd_l2 = groups * store_bm_l2 * BLOCK_N * 2
    cd_smem = align(max(cd_l1, cd_l2), smem_unit)
    task_info = 2 * 32
    barriers = (num_dispatch_warps + num_epilogue_stages * 2 + num_epilogue_warps * 2
                + 2 * 2) * 8
    amax = store_bm_l1 * num_epilogue_warps * 4 if geometry.with_sf else 0
    sf_m = sf_block_m * (block_k // GRAN_K) if geometry.with_sf else 0
    sf_n = sf_block_n * (block_k // GRAN_K) if geometry.with_sf else 0
    per_stage = (load_block_m * block_k * elem + BLOCK_N * block_k * elem
                 + sf_m + sf_n + 2 * 8)
    if (load_block_m * block_k * elem) % smem_unit or (BLOCK_N * block_k * elem) % smem_unit:
        raise ValueError("V0 needs 1KB-aligned activation/weight stages")
    fixed = dispatch_smem + cd_smem + amax + barriers + task_info + 4
    max_stages = (SMEM_CAPACITY - fixed) // per_stage
    if max_stages < 2:
        raise ValueError(f"V0 pipeline needs at least 2 stages, got {max_stages}")
    stages = stages_override or max_stages
    if stages_override and not 2 <= stages_override <= max_stages:
        raise ValueError(f"stage override {stages_override} outside [2, {max_stages}]")
    return stages, fixed + stages * per_stage


def block_k_of(geometry: Geometry) -> int:
    return 128 // geometry.mma_elem_bytes


TEMPLATE_ARG_NAMES = (
    "num_max_tokens_per_rank", "hidden", "intermediate_hidden", "num_experts",
    "num_shared_experts", "num_topk", "block_m", "block_n", "block_k", "store_block_m",
    "sf_block_m", "sf_block_n", "num_ring_tokens", "num_sf_ring_tokens", "num_stages",
    "num_bytes_per_pull", "num_pull_tokens", "num_dispatch_threads",
    "num_non_epilogue_threads", "num_epilogue_threads", "num_sms", "num_ranks",
    "activation_clamp", "fast_math", "with_rms_norm", "weight_dtype", "output_dtype",
    "reg_pull_bytes", "dispatch_active_sms", "store_block_m_l2",
)
WEIGHT_DTYPE = "cutlass::detail::float_e2m1_unpacksmem_t"
OUTPUT_DTYPE = "nv_bfloat16"

#: ``WeavePlan`` knob -> the V0 parameter it drives.  Knobs with no gear are refused.
KNOB_TO_V0 = {
    "WEAVE_BM": "BLOCK_M / STORE_BLOCK_M / BLOCK_K / MAIN_STAGES / EPI geometry",
    "WEAVE_DISPATCH_ACTIVE_SMS": "kDispatchActiveSMS (0 = every SM)",
    "WEAVE_DISPATCH_WARPS": "kNumDispatchThreads (4 or 8 dispatch warps)",
    "WEAVE_V_HEAD": "refused: the V0 v2 fp8xfp4 body carries no V-head parameter",
    "WEAVE_SCATTER_OWNER": "epilogue_only accepted; comm_only refused (the L2 epilogue owns stores)",
    "WEAVE_DEDUP_MODE": "cost-model provenance only: the V0 body keeps per-expert publish",
}


def clamp_literal(value: float) -> str:
    """V0 ``to_string_float_v2``: ``std::format("{}0x{:a}f", sign, abs)``."""
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError("NaN/inf activation clamp is not a V0 gear")
    mantissa, exponent = float.hex(abs(value)).split("p")
    mantissa = mantissa[2:].rstrip("0").rstrip(".") or "0"
    return ("-" if math.copysign(1.0, value) < 0 else "") + "0x" + mantissa + f"p{int(exponent):+d}f"


def dispatch_threads(comm_ratio: str) -> int:
    if comm_ratio == "4":
        return 128
    if comm_ratio == "8":
        return 256
    raise ValueError(f"WEAVE_DISPATCH_WARPS={comm_ratio!r} has no V0 gear (4|8)")


def weave_plan_to_v0(plan: WeavePlan, geometry: Geometry, *, num_max_tokens_per_rank: int,
                     activation_clamp: float = 10.0, fast_math: bool = True,
                     derived: GemmConfig | None = None) -> dict:
    """Pack ``WeavePlan`` + geometry into V0's 30 template arguments (as strings)."""
    if geometry.mma != "fp8xfp4":
        raise ValueError("the ported V0 body hardcodes with_sf=true and fp8 activation")
    if int(plan.v_head):
        raise ValueError("WEAVE_V_HEAD has no gear in V0's v2 fp8xfp4 body")
    if int(plan.dedup_mode):
        raise ValueError("WEAVE_DEDUP_MODE has no kernel gear in V0's v2 fp8xfp4 body")
    if plan.scatter_owner != "epilogue_only":
        raise ValueError("WEAVE_SCATTER_OWNER=comm_only is not supported by the V0 v2 body")
    config = derived or derive_gemm_config("sm103", plan.bm)
    block_m, block_k = int(plan.bm), int(config.bk)
    if geometry.hidden % block_k or geometry.intermediate_hidden % block_k:
        raise ValueError("hidden and intermediate_hidden must be multiples of BLOCK_K")
    if num_max_tokens_per_rank <= 0 or num_max_tokens_per_rank % block_m:
        raise ValueError(f"num_max_tokens_per_rank={num_max_tokens_per_rank} must be a positive "
                         f"multiple of BLOCK_M={block_m}")
    threads = dispatch_threads(plan.comm_ratio)
    dispatch_warps = threads // 32
    epi_threads = 2 * 128
    epilogue_warps = epi_threads // 32
    active = int(plan.dispatch_active_sms)
    if not 0 <= active < geometry.num_sms:
        raise ValueError(f"WEAVE_DISPATCH_ACTIVE_SMS={active} outside [0, {geometry.num_sms})")
    hidden_bytes = geometry.hidden * geometry.mma_elem_bytes
    reg_pull = 2048
    if hidden_bytes % reg_pull:
        reg_pull = 0
    bytes_per_pull, pull_tokens = pull_config(hidden_bytes) if reg_pull == 0 else (reg_pull, 1)
    store_l1 = default_store_block_m(block_m, False)
    store_l2 = default_store_block_m(block_m, True)
    sf_block_m = align(block_m, 128)
    sf_block_n = align(BLOCK_N, 128)
    stages, smem_size = pipeline_config(
        geometry, block_m=block_m, store_bm_l1=store_l1, store_bm_l2=store_l2,
        sf_block_m=sf_block_m, sf_block_n=sf_block_n, num_bytes_per_pull=bytes_per_pull,
        num_pull_tokens=pull_tokens, num_dispatch_warps=dispatch_warps,
        num_epilogue_warps=epilogue_warps, reg_pull_bytes=reg_pull,
        num_epilogue_stages=config.epi_stages, stages_override=config.main_stages,
        block_k=block_k)
    if stages != config.main_stages:
        raise ValueError(f"derived main_stages={config.main_stages} but V0 budgets {stages}")
    ring, sf_ring = ring_tokens(geometry, num_max_tokens_per_rank)
    values = {
        "activation_clamp": clamp_literal(activation_clamp),
        "fast_math": "true" if fast_math else "false",
        "with_rms_norm": "false",
        "weight_dtype": WEIGHT_DTYPE,
        "output_dtype": OUTPUT_DTYPE,
        "num_max_tokens_per_rank": num_max_tokens_per_rank,
        "hidden": geometry.hidden, "intermediate_hidden": geometry.intermediate_hidden,
        "num_experts": geometry.num_experts, "num_shared_experts": geometry.num_shared_experts,
        "num_topk": geometry.num_topk,
        "block_m": block_m, "block_n": BLOCK_N, "block_k": block_k,
        "store_block_m": store_l1,
        "sf_block_m": sf_block_m, "sf_block_n": sf_block_n,
        "num_ring_tokens": ring, "num_sf_ring_tokens": sf_ring,
        "num_stages": stages,
        "num_bytes_per_pull": bytes_per_pull, "num_pull_tokens": pull_tokens,
        "num_dispatch_threads": threads,
        "num_non_epilogue_threads": 128,
        "num_epilogue_threads": epi_threads,
        "num_sms": geometry.num_sms, "num_ranks": geometry.num_ranks,
        "reg_pull_bytes": reg_pull, "dispatch_active_sms": active,
        "store_block_m_l2": store_l2,
    }
    args = [str(values[name]) for name in TEMPLATE_ARG_NAMES]
    return {"values": values, "args": args, "smem_size": smem_size, "block_m": block_m,
            "stages": stages, "ring_tokens": ring, "sf_ring_tokens": sf_ring,
            "gemm": config.as_dict()}