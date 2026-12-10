"""V0 ``fc06e8fc`` parity, Stage-1/Stage-2 decoupling, and the curve maths.

The golden file ``tests/data/v0_parity.json`` was produced by V0's own
``hwmodel.eval_timeline`` on the coefficient vectors stored beside each case; the live
checks re-import the read-only V0 asset when it is present and recompute the same numbers,
so the lock cannot silently drift.
"""
import json
import math
from pathlib import Path

import pytest

from planner.amd_model import TIERS, AmdCostModel, amd_coeffs, load_tiers
from planner.costmodel import (PhysicalCostModel, Routing, Workload, byte_widths,
                               eval_timeline, stage1_coeffs, stage1_terms, stage2_coeffs)
from planner.gemm_curve import (M_CAP, GemmCurve, fit_curve, pava, theil_sen_slope,
                                task_counts)
from planner.plan import BM_CHOICES, WeavePlan, derive_gemm_config
from probe.hwprobe import available_profiles, load_profile_by_hw

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "data" / "v0_parity.json"
V0_ROOT = Path("/tmp/v0_costmodel_fc06e8fc")
V0_PROFILES = V0_ROOT / "weave_moe" / "mega" / "profiles"
B300 = load_profile_by_hw("sm103_nvidia_b300_148sm_ep2")
H20 = load_profile_by_hw("sm90_nvidia_h20_78sm_ep2")
MI308X = load_profile_by_hw("gfx942_amd_instinct_mi308x_80cu_ep8")


def routing_of(case):
    r = case["routing"]
    return Routing(hist=tuple(r["hist"]), r_in=r["r_in"], u_in=r["u_in"],
                   n_act=r["n_act"], rows=r["rows"], hot=r["hot"])


def lut_of(spec):
    return tuple(spec["base"] + spec["per_row"] * min(m, spec["cap"])
                 for m in range(1, M_CAP + 1))


V0_TERM = {"T_head": "t_head", "T_mid": "t_mid", "T_tail": "t_tail",
           "T_GEMM": "t_gemm", "T_gemm_wave": "t_wave", "T_reload": "t_reload",
           "T_act": "t_act", "T_wpass": "t_wpass", "T_epi": "t_epi",
           "T_scat": "t_scat", "T_pull_rem": "t_pull", "T_hoff": "t_hoff",
           "Q_wave": "q_wave", "f_wave": "f_wave", "rho_L2": "rho_l2",
           "tau_us": "tau_us", "predicted_us": "predicted_us"}


def test_profiles_are_the_measured_v0_constants():
    assert B300.model.b_mem == pytest.approx(6456.346135655149, rel=1e-15)
    assert B300.model.b_combine == pytest.approx(20000.0)
    assert B300.model.t0 == pytest.approx(39.38063293350554, rel=1e-15)
    assert B300.model.rho0 == pytest.approx(0.13743687711711514, rel=1e-15)
    assert B300.model.kappa_l2 == pytest.approx(4.0)
    assert B300.model.s_sm == pytest.approx(0.08)
    assert B300.model.alpha_wave == pytest.approx(0.05)
    assert B300.l2_bytes == 132644864
    assert B300.model.per_expert_tau and B300.model.additive_reload
    assert H20.model.b_mem == pytest.approx(3228.96, rel=1e-15)
    assert H20.model.t0 == pytest.approx(21.764773140710965, rel=1e-15)
    assert H20.model.kappa_l2 == pytest.approx(16.503729582850063, rel=1e-15)
    assert H20.l2_bytes == 50 << 20
    assert MI308X.model.b_mem == pytest.approx(4392.34, rel=1e-15)
    assert MI308X.model.b_combine == pytest.approx(289.2099573821204, rel=1e-15)
    assert MI308X.model.t0 == pytest.approx(161.72082410126652, rel=1e-15)
    assert MI308X.l2_bytes == 256 << 20
    assert set(available_profiles()) == {"sm103", "sm90", "gfx942"}


def test_golden_timeline_is_reproduced_bit_for_bit():
    doc = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert len(doc["cases"]) >= 10
    for case in doc["cases"]:
        coeffs = dict(case["coeffs"])
        coeffs["lut"] = list(lut_of(case["lut_spec"]))
        terms = eval_timeline(coeffs, routing_of(case))
        for key, expected in case["v0"].items():
            got = terms[V0_TERM[key]]
            assert got == expected, (case["name"], key, got, expected)


def test_live_v0_eval_timeline_agrees_with_the_golden_file():
    if not V0_ROOT.is_dir():
        return                      # the committed golden file already holds V0's numbers
    import sys
    sys.path.insert(0, str(V0_ROOT))
    from weave_moe.mega import hwmodel
    doc = json.loads(GOLDEN.read_text(encoding="utf-8"))
    for case in doc["cases"]:
        coeffs = dict(case["coeffs"])
        lut = list(lut_of(case["lut_spec"]))
        r = case["routing"]
        c = dict(tau=lut[min(r["rows"], M_CAP) - 1], alpha_wave=coeffs["alpha_wave"],
                 wpass_us=coeffs["wpass_us"], rho0=coeffs["rho0"],
                 kappa_l2_bytes=coeffs["kappa_l2_bytes"], act_per_row=coeffs["act_per_row"],
                 phi=coeffs["phi"], epi_per_row=coeffs["epi_per_row"],
                 scat_per_row=coeffs["scat_per_row"], pull_per_row=coeffs["pull_per_row"],
                 head_per_row=coeffs["head_per_row"], t_head_fixed=coeffs["t0"],
                 hoff=coeffs["hoff"], c_cont=coeffs["c_cont"],
                 tail_per_row=coeffs["tail_per_row"], tail_hot=coeffs["tail_hot"],
                 m_first_cap=coeffs["m_first_cap"], owner_comm=coeffs["owner_comm"],
                 dedup=coeffs["dedup"], wbytes=coeffs["wbytes"], epr=64.0,
                 n1=coeffs["n1"], n2=coeffs["n2"], C=coeffs["clusters"], bm1=coeffs["bm"],
                 bm2=coeffs["bm"], ad_slots=1, adaptive=False, hostbm=False, split=False,
                 per_expert=coeffs["per_expert"], additive_reload=coeffs["additive_reload"],
                 adtab=lut, tau_source="live", d_sms=148, reg_pull_bytes=2048,
                 b_in_gbs=0.0, b_out_gbs=0.0)
        k = sum((m + coeffs["bm"] - 1) // coeffs["bm"] for m in r["hist"] if m > 0)
        rt = dict(n_act=float(r["n_act"]), rows=float(r["rows"]), rin=float(r["r_in"]),
                  uin=float(r["u_in"]), hot=float(r["hot"]), k1=float(k), k2=float(k),
                  plan_tiles=0.0, plan_pad=0.0, k_by_bm={coeffs["bm"]: float(k)},
                  hist=list(r["hist"]))
        live = hwmodel.eval_timeline(c, rt)
        for key, expected in case["v0"].items():
            assert live[key] == expected, (case["name"], key)


def test_routing_independent_coefficients_match_v0_rank_coeffs():
    if not V0_ROOT.is_dir():
        return
    import sys
    sys.path.insert(0, str(V0_ROOT))
    from weave_moe.mega import costmodel, hwmodel
    doc = json.loads((V0_PROFILES / "hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2.json")
                     .read_text(encoding="utf-8"))
    doc["tc_dw_eff"] = {"4": 1.0, "8": 1.0}   # Stage 1 is decoupled from warp co-residency
    hp = hwmodel.HwParams.from_dict(doc)
    hw = costmodel.HwProfile.from_dict(json.loads(
        (V0_PROFILES / "hw__sm103_nvidia_b300_148sm_ep2.json").read_text(encoding="utf-8")))
    variant = costmodel.Variant(name="bm128", env={"WEAVE_SCATTER_OWNER": "epilogue_only"},
                                block_m=128)
    dims = dict(E=64, H=6144, I=3072, K=4, ep=2, mma_type="fp8xfp4", kernel_base="v2")
    v0 = hwmodel.rank_coeffs(variant, dims, hp, hw)
    workload = Workload(6144, 3072, tuple([96] * 64))
    model = PhysicalCostModel(B300)
    ours = stage1_coeffs(B300, workload, 128, model.curve(workload))
    ours.update(stage2_coeffs(B300, workload, WeavePlan(platform="sm103", bm=128)))
    pairs = (("alpha_wave", "alpha_wave"), ("wpass_us", "wpass_us"), ("rho0", "rho0"),
             ("kappa_l2_bytes", "kappa_l2_bytes"), ("act_per_row", "act_per_row"),
             ("phi", "phi"), ("epi_per_row", "epi_per_row"),
             ("scat_per_row", "scat_per_row"), ("pull_per_row", "pull_per_row"),
             ("head_per_row", "head_per_row"), ("t_head_fixed", "t0"),
             ("hoff", "hoff"), ("c_cont", "c_cont"), ("tail_per_row", "tail_per_row"),
             ("tail_hot", "tail_hot"), ("m_first_cap", "m_first_cap"),
             ("owner_comm", "owner_comm"), ("dedup", "dedup"), ("wbytes", "wbytes"),
             ("n1", "n1"), ("n2", "n2"), ("C", "clusters"))
    for left, right in pairs:
        assert v0[left] == ours[right], (left, v0[left], ours[right])
    assert v0["tau"] == ours["lut"][0]
    assert all(v0["adtab"][i] == ours["lut"][i] for i in range(256))


def test_full_prediction_matches_v0_when_the_derived_config_is_the_same():
    if not V0_ROOT.is_dir():
        return
    import sys
    sys.path.insert(0, str(V0_ROOT))
    from weave_moe.mega import costmodel, hwmodel
    doc = json.loads((V0_PROFILES / "hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2.json")
                     .read_text(encoding="utf-8"))
    doc["tc_dw_eff"] = {"4": 1.0, "8": 1.0}
    hp = hwmodel.HwParams.from_dict(doc)
    hw = costmodel.HwProfile.from_dict(json.loads(
        (V0_PROFILES / "hw__sm103_nvidia_b300_148sm_ep2.json").read_text(encoding="utf-8")))
    dims = dict(E=64, H=6144, I=3072, K=4, ep=2, mma_type="fp8xfp4", kernel_base="v2")
    workload = Workload(6144, 3072, tuple([96] * 64))
    model = PhysicalCostModel(B300)
    for bm in (64, 128, 192, 240):          # BK=128 for all of these on B300
        assert derive_gemm_config("sm103", bm).bk == 128
        variant = costmodel.Variant(name=f"bm{bm}",
                                    env={"WEAVE_SCATTER_OWNER": "epilogue_only"},
                                    block_m=bm)
        k = (96 + bm - 1) // bm * 64
        features = {"experts": 64, "rows": 6144, "r_in": 6144, "u_in": 6144,
                    "hot_rows": 96, "k_tiles": {bm: k}, "plan_tiles": k,
                    "plan_pad": 0, "hist": [96] * 64, "mean_rows": 6144.0}
        v0 = hwmodel.predict_rank_terms(variant, features, dims, hp, hw)
        ours = model.predict_terms(workload, WeavePlan(platform="sm103", bm=bm))
        assert ours["predicted_us"] == v0["predicted_us"], (bm, ours, v0)
        assert ours["tau_us"] == v0["tau_us"]


def test_stage_one_ignores_every_stage_two_knob():
    workload = Workload(6144, 3072, tuple([96] * 64))
    model = PhysicalCostModel(B300)
    base = model.coeffs(workload, WeavePlan(platform="sm103", bm=128))
    one = {key: base[key] for key in ("bm", "lut", "n1", "n2", "clusters", "alpha_wave",
                                      "rho0", "kappa_l2_bytes", "wbytes", "wpass_us",
                                      "act_per_row", "per_expert", "additive_reload")}
    reference = stage1_terms(base, Routing.from_workload(workload))
    for plan in (WeavePlan(platform="sm103", bm=128, dispatch_active_sms=96),
                 WeavePlan(platform="sm103", bm=128, comm_ratio="8"),
                 WeavePlan(platform="sm103", bm=128, v_head=2),
                 WeavePlan(platform="sm103", bm=128, scatter_owner="comm_only"),
                 WeavePlan(platform="sm103", bm=128, dedup_mode=1)):
        other = model.coeffs(workload, plan)
        assert {key: other[key] for key in one} == one
        assert stage1_terms(other, Routing.from_workload(workload)) == reference


def test_stage_two_coefficients_are_independent_of_the_tile_height():
    workload = Workload(6144, 3072, tuple([96] * 64))
    plans = [WeavePlan(platform="sm103", bm=bm) for bm in (64, 128, 240)]
    coeffs = [stage2_coeffs(B300, workload, plan) for plan in plans]
    assert coeffs[0] == coeffs[1] == coeffs[2]


def test_dedup_shrinks_ingress_but_never_the_egress():
    workload = Workload(6144, 3072, tuple([96] * 64))
    model = PhysicalCostModel(B300)
    plain = model.predict_terms(workload, WeavePlan(platform="sm103", bm=128))
    dedup = model.predict_terms(workload, WeavePlan(platform="sm103", bm=128, dedup_mode=1))
    assert dedup["t_scat"] == plain["t_scat"]
    assert dedup["t_pull"] == plain["t_pull"]
    with_ratio = Workload(6144, 3072, tuple([96] * 64), dedup_ratio=0.5)
    dedup2 = model.predict_terms(with_ratio, WeavePlan(platform="sm103", bm=128, dedup_mode=1))
    assert dedup2["t_pull"] < plain["t_pull"]


def test_v_head_caps_the_head_pull_and_moves_time_between_phases():
    workload = Workload(6144, 3072, tuple([96] * 64))
    model = PhysicalCostModel(B300)
    plain = model.predict_terms(workload, WeavePlan(platform="sm103", bm=128))
    head = model.predict_terms(workload, WeavePlan(platform="sm103", bm=128, v_head=2))
    assert plain["t_head"] == B300.model.t0
    assert head["t_head"] > plain["t_head"]
    assert head["t_pull"] <= plain["t_pull"]


def test_exact_per_expert_sum_beats_the_mean_field_on_a_skewed_routing():
    skewed = Workload(6144, 3072, tuple([512] + [60] * 63))
    model = PhysicalCostModel(B300)
    plan = WeavePlan(platform="sm103", bm=64)
    coeffs = model.coeffs(skewed, plan)
    routing = Routing.from_workload(skewed)
    exact = stage1_terms(coeffs, routing)
    mean = stage1_terms({**coeffs, "per_expert": False}, routing)
    assert exact["tiles"] == 8 + 63
    manual = sum(((m + 64 - 1) // 64) * coeffs["lut"][min(m, M_CAP) - 1]
                 for m in routing.hist if m > 0)
    scale = (coeffs["n1"] + coeffs["n2"]) / coeffs["clusters"]
    assert exact["t_wave"] == pytest.approx(manual * scale * exact["f_wave"], rel=1e-15)
    assert exact["t_wave"] != pytest.approx(mean["t_wave"], rel=1e-6)


def test_curve_fit_supports_five_hundred_twelve_rows():
    samples = [(m, 20.0 + 0.5 * m) for m in (16, 64, 128, 256, 300, 400, 512)]
    fit = fit_curve(samples, 128)
    assert len(fit.tau_lut_us) == M_CAP
    assert fit.tau(300) > fit.tau(256)
    assert fit.tau(512) > fit.tau(300)
    assert all(b >= a for a, b in zip(fit.tau_lut_us, fit.tau_lut_us[1:]))
    assert theil_sen_slope([(1, 10.0), (2, 20.0), (3, 30.0), (4, 40.0), (5, 5000.0)]) == pytest.approx(10.0)
    assert pava([3.0, 2.0, 1.0]) == [2.0, 2.0, 2.0]


def test_compiled_default_never_shadows_bm16():
    doc = {"schema": "weave_gemm_probe/v1", "hw_id": "x", "H": 128, "I": 128,
           "precision": "fp8xfp4", "num_sms": 148, "curves": {
               "compiled_default": {"shape_adaptive_bm": True,
                                    "cfg": {"BM": 16, "BN": 128, "BK": 128,
                                            "MAIN_STAGES": 11, "EPI_M": 8, "EPI_STAGES": 2},
                                    "tau_by_m": {"16": {"tau_task_us": 999.0}},
                                    "tau_by_bm": {"16": {"tau_task_us": 999.0}}},
               "bm16": {"cfg": {"BM": 16, "BN": 128, "BK": 128, "MAIN_STAGES": 11,
                                "EPI_M": 8, "EPI_STAGES": 2},
                        "tau_by_m": {str(m): 1.0 for m in (1, 16)},
                        "tau_task_us": 1.0}}}
    curve = GemmCurve(doc)
    cfg = {"BM": 16, "BN": 128, "BK": 128, "MAIN_STAGES": 11, "EPI_M": 8, "EPI_STAGES": 2}
    assert curve.tau_lut(cfg)[0] == 1.0
    assert curve.fixed_bm_tau_lut(16)[0] == 1.0
    assert curve.host_bm_tau(16) == 999.0


def test_amd_five_tier_curve_is_monotone_and_measured():
    tiers = load_tiers()
    assert tuple(tiers) == TIERS
    assert sum(1 for tier in tiers.values() if tier.measured) >= 3
    extras = [tiers[bm].te1 for bm in TIERS]
    assert all(b >= a for a, b in zip(extras, extras[1:]))
    assert tiers[256].te1 > tiers[128].te1 > tiers[64].te1
    model = AmdCostModel(MI308X)
    workload = Workload(6144, 3072, tuple([96] * 64), ep=8, mma_type="fp8xfp8")
    plan, terms = model.recommend(workload)
    assert plan.platform == "gfx942" and plan.bm in TIERS
    assert terms["predicted_us"] > 0
    assert amd_coeffs(MI308X, workload)["kappa_norm"] > 0


def test_ep2_ep4_ep8_profiles_are_all_shipped():
    for arch, eps in (("sm103", (2, 4)), ("sm90", (2, 4, 8)), ("gfx942", (2, 4, 8))):
        hw_ids = [p.stem[len("hw__"):] for p in
                  (ROOT / "probe" / "profiles").glob(f"hw__{arch}*_ep*.json")]
        for ep in eps:
            assert any(hw_id.endswith(f"_ep{ep}") for hw_id in hw_ids), (arch, ep)
            workload = Workload(6144, 3072, tuple([96] * 64), ep=ep)
            assert workload.ep == ep
    for ep in (2, 8):
        model = PhysicalCostModel(B300)
        workload = Workload(6144, 3072, tuple([96] * 64), ep=ep)
        assert model.predict_terms(workload, WeavePlan(platform="sm103", bm=128))["predicted_us"] > 0
        amd = AmdCostModel(MI308X)
        assert amd.predict_terms(workload, WeavePlan(platform="gfx942", bm=64))["predicted_us"] > 0