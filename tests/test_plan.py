"""The five-knob contract and the seven closed-form GEMM parameters."""
import itertools
import os

import pytest

from planner.plan import (AMD_COMM_KNOB, BM_CHOICES, COMM_RATIOS, GEMM_PARAM_NAMES,
                          NVIDIA_COMM_KNOB, PUBLIC_KNOBS, SCATTER_OWNERS, WeavePlan,
                          comm_warps, default_comm_ratio, default_scatter_owner,
                          derive_gemm_config, parse_plan_from_env, resolved_active_sms,
                          store_block_m)


def test_default_plan_comes_from_the_hardware_model():
    plan = parse_plan_from_env("sm103", {})
    assert plan.source == "hwmodel"
    assert plan.bm == 128 and plan.dispatch_active_sms == 0 and plan.v_head == 0
    assert plan.comm_ratio == "4" and plan.scatter_owner == "epilogue_only"
    assert plan.gemm.bn == 128


def test_platform_defaults_for_amd_are_the_cdna_gears():
    plan = parse_plan_from_env("gfx942", {})
    assert plan.comm_ratio == "4-4"
    assert plan.scatter_owner == "comm_only"
    assert comm_warps(plan) == 4
    assert comm_warps(plan.evolve(comm_ratio="0-8")) == 8


def test_every_knob_round_trips_through_its_environment_names():
    for platform in ("sm103", "sm90", "gfx942"):
        ratio_key = AMD_COMM_KNOB if platform == "gfx942" else NVIDIA_COMM_KNOB
        plan = WeavePlan(platform=platform, bm=BM_CHOICES[platform][1],
                         dispatch_active_sms=64, comm_ratio=COMM_RATIOS[platform][1],
                         v_head=2, scatter_owner="comm_only")
        env = plan.env()
        assert env["WEAVE_BM"] == str(plan.bm)
        assert env[ratio_key] == plan.comm_ratio
        assert env["WEAVE_DISPATCH_ACTIVE_SMS"] == "64"
        assert env["WEAVE_V_HEAD"] == "2"
        assert env["WEAVE_SCATTER_OWNER"] == "comm_only"
        assert parse_plan_from_env(platform, env) == plan.evolve(source="env")


def test_unknown_environment_variables_are_refused():
    with pytest.raises(ValueError, match="unregistered"):
        parse_plan_from_env("sm103", {"WEAVE_REG_PULL_BYTES": "2048"})
    with pytest.raises(ValueError, match="unregistered"):
        parse_plan_from_env("sm103", {"WEAVE_TURBO": "1"})


def test_wrong_platform_ratio_knob_is_refused():
    with pytest.raises(ValueError, match="does not apply"):
        parse_plan_from_env("sm103", {AMD_COMM_KNOB: "4-4"})
    with pytest.raises(ValueError, match="does not apply"):
        parse_plan_from_env("gfx942", {NVIDIA_COMM_KNOB: "8"})


def test_invalid_values_are_refused():
    with pytest.raises(ValueError, match="WEAVE_BM"):
        parse_plan_from_env("sm103", {"WEAVE_BM": "48"})
    with pytest.raises(ValueError, match="WEAVE_DISPATCH_WARPS"):
        parse_plan_from_env("sm103", {NVIDIA_COMM_KNOB: "6"})
    with pytest.raises(ValueError, match="WEAVE_CU_WAVE_SPLIT"):
        parse_plan_from_env("gfx942", {AMD_COMM_KNOB: "8-0"})
    with pytest.raises(ValueError, match="WEAVE_SCATTER_OWNER"):
        parse_plan_from_env("sm103", {"WEAVE_SCATTER_OWNER": "auto"})
    with pytest.raises(ValueError, match="WEAVE_V_HEAD"):
        parse_plan_from_env("sm103", {"WEAVE_V_HEAD": "65"})
    with pytest.raises(ValueError, match="WEAVE_DEBUG_OVERRIDE"):
        parse_plan_from_env("sm103", {"WEAVE_DEBUG_OVERRIDE": "not-json"})


def test_debug_override_is_normalised_and_never_a_kernel_knob():
    plan = parse_plan_from_env("sm103", {"WEAVE_DEBUG_OVERRIDE": '{"block_m": 64}'})
    assert plan.debug_override == '{"block_m":64}'
    assert "WEAVE_DEBUG_OVERRIDE" in plan.env()
    assert len(plan.knobs()) == 5


def test_five_knobs_and_seven_derived_parameters():
    assert len(PUBLIC_KNOBS) == 7          # five knobs + the two ratio spellings
    assert GEMM_PARAM_NAMES == ("bn", "bk", "main_stages", "epi_stages",
                                "epi_m", "epi_n", "epi_k")
    assert not hasattr(derive_gemm_config("sm103", 128), "bm")


def test_derivation_matches_the_blackwell_rules():
    for bm in BM_CHOICES["sm103"]:
        config = derive_gemm_config("sm103", bm)
        assert config.bn == 128 and config.epi_n == 128 and config.epi_k == 32
        assert config.bk == (256 if bm <= 32 else 128)
        assert config.epi_stages == (1 if bm == 256 else 2)
        assert config.epi_m == store_block_m(bm)
        assert 2 <= config.main_stages <= 12
    assert derive_gemm_config("sm103", 240).epi_stages == 2
    assert derive_gemm_config("sm103", 256).epi_stages == 1


def test_derivation_matches_the_sm90_and_cdna_atoms():
    for bm in BM_CHOICES["sm90"]:
        config = derive_gemm_config("sm90", bm)
        assert config.bk == 128 and config.epi_k == 16 and config.epi_stages == 2
    for bm in BM_CHOICES["gfx942"]:
        config = derive_gemm_config("gfx942", bm)
        assert config.bk == 128 and config.epi_k == 32
        assert 2 <= config.main_stages <= 4


def test_derivation_is_total_and_deterministic():
    for platform, bm in itertools.product(BM_CHOICES, (16, 128)):
        first = derive_gemm_config(platform, bm)
        assert derive_gemm_config(platform, bm) == first
    with pytest.raises(ValueError, match="WEAVE_BM"):
        derive_gemm_config("sm103", 48)
    with pytest.raises(ValueError, match="platform"):
        derive_gemm_config("sm80", 128)


def test_store_block_m_is_the_closed_v0_table():
    expected = {16: 8, 32: 16, 64: 16, 80: 8, 96: 16, 128: 32, 160: 16,
                192: 48, 240: 24, 256: 32}
    assert {bm: store_block_m(bm) for bm in expected} == expected
    assert store_block_m(256, is_l2=True) == 8
    assert store_block_m(240, is_l2=True) == 8


def test_active_sm_resolution_is_physical():
    plan = WeavePlan(platform="sm103", dispatch_active_sms=0)
    assert resolved_active_sms(plan, 148) == 148
    assert resolved_active_sms(plan.evolve(dispatch_active_sms=96), 148) == 96
    assert resolved_active_sms(plan.evolve(dispatch_active_sms=512), 148) == 148


def test_scatter_defaults_follow_the_architecture():
    assert default_scatter_owner("sm103") == "epilogue_only"
    assert default_scatter_owner("sm90") == "comm_only"
    assert default_scatter_owner("gfx942") == "comm_only"
    assert set(SCATTER_OWNERS) == {"epilogue_only", "comm_only"}
    assert default_comm_ratio("sm90") == "4"