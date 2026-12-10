from pathlib import Path

import numpy as np
import pytest
import yaml

from weave.testing.abba import analyze_abba, exit_code, run_abba
from weave.testing.oracle import (fake_quantize, moe_forward, moe_forward_quantized,
                                   moe_forward_staged, quantization_error, silu)
from weave.testing.routing import expert_histogram, generate_routing

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("spec", ["uniform", "zipf:1.1", "empty_experts", "odd_tail_m",
                                  "hot_expert_512"])
def test_routing_generator_boundaries(spec):
    ids = generate_routing(4096, 32, spec, seed=5)
    assert ids.shape == (4096,)
    assert ids.dtype == np.int32
    assert int(ids.min()) >= 0 and int(ids.max()) < 32
    hist = expert_histogram(ids, 32)
    assert int(hist.sum()) == 4096
    if spec == "empty_experts":
        assert int((hist == 0).sum()) >= 16
    if spec == "hot_expert_512":
        assert int(hist[0]) == 512
    if spec == "odd_tail_m":
        assert int(hist[-1]) == 1
    if spec == "zipf:1.1":
        assert int(hist[0]) > int(hist[-1])


def test_routing_is_deterministic_and_seed_sensitive():
    a = generate_routing(512, 16, "uniform", seed=11)
    b = generate_routing(512, 16, "uniform", seed=11)
    c = generate_routing(512, 16, "uniform", seed=12)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("args", [
    (0, 8, "uniform"), (8, 0, "uniform"), (8, 4, "nope"),
    (8, 4, "zipf:0"), (100, 4, "hot_expert_512"), (8, 1, "odd_tail_m"),
])
def test_routing_invalid_inputs_raise(args):
    with pytest.raises(ValueError):
        generate_routing(*args)


def small_problem():
    rng = np.random.default_rng(7)
    tokens, hidden, inter, experts = 9, 4, 3, 4
    x = rng.normal(size=(tokens, hidden))
    w1 = rng.normal(scale=0.1, size=(experts, hidden, inter))
    w3 = rng.normal(scale=0.1, size=(experts, hidden, inter))
    w2 = rng.normal(scale=0.1, size=(experts, inter, hidden))
    ids = np.array([0, 1, 0, 2, 3, 1, 2, 0, 3], dtype=np.int32)
    return x, ids, w1, w3, w2


def test_oracle_matches_explicit_per_token_reference():
    x, ids, w1, w3, w2 = small_problem()
    got = moe_forward(x, ids, w1, w3, w2)
    expected = np.zeros_like(got)
    for token, expert in enumerate(ids):
        hidden = silu(x[token] @ w1[expert]) * (x[token] @ w3[expert])
        expected[token] = hidden @ w2[expert]
    assert np.allclose(got, expected, atol=1e-12, rtol=0.0)


def test_oracle_dispatch_to_scatter_stages_reconstruct_end_to_end():
    x, ids, w1, w3, w2 = small_problem()
    gates = np.linspace(0.5, 1.0, len(ids))
    stages = moe_forward_staged(x, ids, w1, w3, w2, gates)
    assert len(stages.dispatched) == 4
    assert sum(len(rows) for rows in stages.dispatched) == len(ids)
    assert all(a.shape[1] == 3 for a in stages.gemm1)
    assert all(a.shape[1] == 4 for a in stages.gemm2)
    rebuilt = np.zeros_like(stages.combined)
    for expert, rows in enumerate(stages.gemm2):
        rebuilt[ids == expert] = rows
    rebuilt *= gates.reshape(-1, 1)
    assert np.allclose(stages.combined, rebuilt, atol=1e-12)
    assert np.allclose(stages.combined, moe_forward(x, ids, w1, w3, w2, gates), atol=1e-12)


def test_oracle_handles_empty_experts():
    x = np.ones((5, 4))
    w1 = np.ones((3, 4, 3)) * 0.1
    w3 = np.ones((3, 4, 3)) * 0.2
    w2 = np.ones((3, 3, 4)) * 0.3
    ids = np.zeros(5, dtype=np.int32)
    out = moe_forward(x, ids, w1, w3, w2)
    assert out.shape == (5, 4)
    assert np.all(np.isfinite(out))
    stages = moe_forward_staged(x, ids, w1, w3, w2)
    assert stages.dispatched[1].shape == (0, 4)


def test_fp8_and_fp4_simulated_quantization_error():
    rng = np.random.default_rng(3)
    weights = rng.normal(size=(8, 16))
    for kind in ("fp8", "fp4"):
        quantized = fake_quantize(weights, kind)
        error = quantization_error(weights, quantized)
        assert error["max_rel"] > 0.0
        assert error["max_rel"] < (0.02 if kind == "fp8" else 0.2)
        assert error["mean_abs"] < (0.01 if kind == "fp8" else 0.2)
    with pytest.raises(ValueError):
        fake_quantize(weights, "fp16")


def test_quantized_moe_oracle_stays_within_bounds():
    x, ids, w1, w3, w2 = small_problem()
    reference = moe_forward(x, ids, w1, w3, w2)
    for kind, bound in (("fp8", 0.05), ("fp4", 0.35)):
        got = moe_forward_quantized(x, ids, w1, w3, w2, kind)
        error = quantization_error(reference, got)
        assert error["max_rel"] < bound
        assert np.allclose(got, got)  # finite


def test_abba_detects_three_percent_regression_and_fails_exit_code():
    result = analyze_abba([100.0] * 8, [103.0] * 8, threshold_pct=2.0)
    assert result.degradation_pct == pytest.approx(3.0)
    assert result.regressed is True
    assert result.ci_low_pct <= result.degradation_pct <= result.ci_high_pct
    assert exit_code(result) == 1


def test_abba_does_not_flag_point_two_percent_noise():
    a = [100.0, 100.1, 99.9, 100.0] * 2
    b = [100.2, 100.3, 100.1, 100.2] * 2
    result = analyze_abba(a, b, threshold_pct=2.0)
    assert abs(result.degradation_pct) < 0.5
    assert result.regressed is False
    assert exit_code(result) == 0


def test_abba_round_order_is_a_b_b_a():
    order = []
    def a():
        order.append("A")
    def b():
        order.append("B")
    result = run_abba(a, b, rounds=3)
    assert order == ["A", "B", "B", "A"] * 3
    assert result.rounds == 6
    assert result.a_median_us > 0 and result.b_median_us > 0


@pytest.mark.parametrize("a,b", [([1.0], [1.0, 2.0]), ([1.0, 2.0], [1.0]),
                                 ([1.0, 0.0], [1.0, 1.0])])
def test_abba_invalid_samples_raise(a, b):
    with pytest.raises(ValueError):
        analyze_abba(a, b)


def test_both_ci_workflows_are_valid_yaml():
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    gpu = yaml.safe_load((ROOT / ".github" / "workflows" / "gpu-gates.yml").read_text(encoding="utf-8"))
    assert set(ci["jobs"]) == {"l0-mechanical", "l1-cpu"}
    assert set(gpu["jobs"]) == {"l2-single-card", "l3-multi-card"}
    matrix = gpu["jobs"]["l3-multi-card"]["strategy"]["matrix"]["include"]
    assert {(row["platform"], row["cards"]) for row in matrix} == {
        ("b300", 4), ("h20", 8), ("mi308x", 8)}
    assert any("sha256sum" in step.get("run", "") for step in gpu["jobs"]["l2-single-card"]["steps"])
    assert any("git bisect" in step.get("run", "") for step in gpu["jobs"]["l3-multi-card"]["steps"])