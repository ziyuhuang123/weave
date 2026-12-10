import math

import pytest

from weave.costmodel.physical import (CostBreakdown, PhysicalCostModel, Workload,
                                      amd_wave_efficiency, task_geometry)
from weave.plan import WeavePlan
from weave.profiles.loader import load_profile_by_hw

B300 = load_profile_by_hw("sm103_nvidia_b300_148sm_ep2")
H20 = load_profile_by_hw("sm90_nvidia_h20_78sm_ep8")
MI308X = load_profile_by_hw("gfx942_amd_instinct_mi308x_80cu_ep8")


def zipf_rows(total: int, experts: int, s: float = 1.1) -> list[int]:
    weights = [1.0 / (i + 1) ** s for i in range(experts)]
    scale = total / sum(weights)
    raw = [w * scale for w in weights]
    rows = [int(x) for x in raw]
    order = sorted(range(experts), key=lambda i: raw[i] - rows[i], reverse=True)
    for i in order[:total - sum(rows)]:
        rows[i] += 1
    return rows


def test_profiles_match_v0_verified_physical_constants():
    assert B300.b_mem_gbps == pytest.approx(6456.346135655149, rel=1e-12)
    assert B300.b_combine_gbps == pytest.approx(20000.0)
    assert B300.t0_us == pytest.approx(39.38063293350554, rel=1e-12)
    assert B300.rho0 == pytest.approx(0.13743687711711514, rel=1e-12)
    assert B300.kappa_l2 == pytest.approx(4.0)
    assert B300.s_sm == pytest.approx(0.08)
    assert H20.b_mem_gbps == pytest.approx(3228.96, rel=1e-12)
    assert H20.t0_us == pytest.approx(21.764773140710965, rel=1e-12)
    assert H20.kappa_l2 == pytest.approx(16.503729582850063, rel=1e-12)
    assert MI308X.b_mem_gbps == pytest.approx(4392.34, rel=1e-12)
    assert MI308X.b_combine_gbps == pytest.approx(289.2099573821204, rel=1e-12)
    assert MI308X.t0_us == pytest.approx(161.72082410126652, rel=1e-12)


def test_breakdown_identity_and_component_signs():
    model = PhysicalCostModel(B300)
    workload = Workload(8192, 2048, 64, tuple([96] * 64), 6144)
    breakdown = model.predict(workload, WeavePlan(), block_m=128)
    assert isinstance(breakdown, CostBreakdown)
    assert breakdown.total_us == pytest.approx(
        breakdown.t0_us + breakdown.dispatch_us + breakdown.gemm_us
        + breakdown.scatter_us + breakdown.combine_us)
    assert all(getattr(breakdown, f) > 0 for f in
               ("total_us", "dispatch_us", "gemm_us", "scatter_us", "combine_us"))
    assert breakdown.total_tiles == 64
    assert breakdown.wave_factor >= 1.0


def test_same_tokens_uniform_vs_zipf_changes_prediction_and_choice():
    model = PhysicalCostModel(B300)
    experts, total = 16, 4096
    uniform = Workload(8192, 2048, experts, tuple([total // experts] * experts), total)
    skew = Workload(8192, 2048, experts, tuple(zipf_rows(total, experts)), total)
    uniform_plan, uniform_cost = model.recommend(uniform)
    skew_plan, skew_cost = model.recommend(skew)
    assert sum(skew.rows_per_expert) == sum(uniform.rows_per_expert) == total
    assert uniform_cost.gemm_us != pytest.approx(skew_cost.gemm_us, rel=0.01)
    assert uniform_cost.total_us != pytest.approx(skew_cost.total_us, rel=0.01)
    assert uniform_plan.debug_override != skew_plan.debug_override


def test_per_expert_exact_sum_beats_mean_field_on_zipf():
    model = PhysicalCostModel(B300)
    experts, total, bm = 64, 6144, 128
    workload = Workload(8192, 2048, experts, tuple(zipf_rows(total, experts)), total)
    exact_raw, tiles = model.gemm_exact_us(workload, bm)
    mean_m = total / experts
    mean_raw = experts * math.ceil(mean_m / bm) * B300.tau(bm, round(mean_m))
    assert exact_raw > mean_raw * 1.05
    n1, n2 = task_geometry(workload.hidden, workload.inter)
    shape = (n1 + n2) / model.parallel_units
    wave = model.wave_factor(tiles)
    breakdown = model.predict(workload, WeavePlan(), block_m=bm)
    active = sum(m > 0 for m in workload.rows_per_expert)
    weight_bytes = 3 * workload.hidden * workload.inter * workload.token_bytes_in
    wpass = weight_bytes / (B300.b_mem_gbps * 1e3)
    w_act = active * weight_bytes
    rho = B300.rho0 * w_act / (w_act + B300.kappa_l2 * B300.l2_bytes)
    reload = (tiles - active) * rho * wpass
    base_mem = (active * wpass + total * (workload.hidden + workload.inter) *
                workload.token_bytes_in / (B300.b_mem_gbps * 1e3))
    assert breakdown.gemm_us == pytest.approx(max(exact_raw * shape * wave + reload, base_mem))
    assert breakdown.total_tiles == tiles


def test_dedup_reduces_only_dispatch_never_scatter_or_combine():
    model = PhysicalCostModel(B300)
    workload = Workload(8192, 2048, 4, (512, 256, 128, 64), 600)
    plain = model.predict(workload, WeavePlan(dedup_mode=0), block_m=64)
    dedup = model.predict(workload, WeavePlan(dedup_mode=1), block_m=64)
    assert dedup.dispatch_us < plain.dispatch_us
    assert dedup.dispatch_us == pytest.approx(plain.dispatch_us * 600 / 960)
    assert dedup.gemm_us == plain.gemm_us
    assert dedup.scatter_us == plain.scatter_us
    assert dedup.combine_us == plain.combine_us


def test_amd_five_wave_buckets_are_monotone_and_in_physical_range():
    values = [amd_wave_efficiency(MI308X, w) for w in (8, 24, 48, 100, 200, 9999)]
    assert values == [0.4, 0.44, 0.49, 0.53, 0.57, 0.57]
    assert all(0.4 <= v <= 0.57 for v in values)
    assert all(a <= b for a, b in zip(values, values[1:]))
    assert amd_wave_efficiency(B300, 32) == 1.0


def test_amd_gemm_monotone_and_comp_eff_only_on_compute():
    model = PhysicalCostModel(MI308X)
    small = Workload(8192, 2048, 64, tuple([64] * 64), 4096)
    large = Workload(8192, 2048, 64, tuple([128] * 64), 8192)
    a = model.predict(small, WeavePlan(), block_m=64)
    b = model.predict(large, WeavePlan(), block_m=64)
    assert b.gemm_us > a.gemm_us
    assert a.comp_eff == b.comp_eff == 0.4
    assert 4392.0 < MI308X.b_mem_gbps < 4393.0
    assert 289.0 < MI308X.b_combine_gbps < 290.0
    expected_dispatch = 4096 * 8192 / (MI308X.b_combine_gbps * 1e9) * 1e6
    assert a.dispatch_us == pytest.approx(expected_dispatch)


def test_wave_quantization_and_tiles_are_explicit():
    model = PhysicalCostModel(B300)
    workload = Workload(8192, 2048, 512, tuple([512] * 512), 512 * 512)
    breakdown = model.predict(workload, WeavePlan(), block_m=16)
    assert breakdown.total_tiles == 512 * 32
    waves = math.ceil(breakdown.total_tiles / model.parallel_units)
    assert breakdown.wave_factor == pytest.approx(
        1.0 + B300.alpha_wave * (model.parallel_units * waves / breakdown.total_tiles - 1.0))


@pytest.mark.parametrize("args", [
    (8192, 2048, 2, (10,), 10),
    (8192, 2048, 2, (10, -1), 9),
    (8192, 2048, 2, (10, 10), 21),
    (0, 2048, 2, (10, 10), 20),
])
def test_invalid_workloads_raise(args):
    with pytest.raises(ValueError):
        Workload(*args)


def test_unknown_block_m_and_bad_debug_override():
    model = PhysicalCostModel(B300)
    workload = Workload(8192, 2048, 2, (10, 10), 20)
    with pytest.raises(KeyError):
        model.gemm_exact_us(workload, 48)
    plan = WeavePlan(debug_override='{"block_m": 48}')
    assert model.predict(workload, plan).total_tiles == 2  # falls back to first legal BM


def test_breakdown_is_frozen():
    breakdown = CostBreakdown(1.0, 0.2, 0.3, 0.2, 0.2)
    with pytest.raises(Exception):
        breakdown.total_us = 2.0