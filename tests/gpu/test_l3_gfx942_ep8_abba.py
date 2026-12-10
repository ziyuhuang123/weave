"""L3 EP8 eight-card gfx942 ABBA gate; CPU-only hosts skip the card checks."""
import ctypes

import pytest

from backends.gfx942.launcher import Gfx942Launcher, cost_model

pytestmark = pytest.mark.gpu8


def _device_count():
    try:
        lib = ctypes.CDLL("libamdhip64.so")
    except OSError:
        return 0
    count = ctypes.c_int(0)
    if lib.hipGetDeviceCount(ctypes.byref(count)) != 0:
        return 0
    return count.value


def test_eight_mi308x_cards_are_visible():
    if _device_count() < 8:
        pytest.importorskip("weave.testing.gfx942_gpu8_cards_required")
    assert _device_count() >= 8


def test_ep8_profile_is_pinned_to_the_mi308x_anchors():
    profile = cost_model().profile
    assert profile.ep == 8
    assert profile.num_sms_or_cus == 80
    assert profile.b_mem_gbps == pytest.approx(4392.34)
    assert profile.b_combine_gbps == pytest.approx(289.2099573821204)


def test_abba_gate_accepts_matching_arms_and_flags_regression():
    from weave.testing.abba import analyze_abba, exit_code, run_abba

    same = analyze_abba([100.0] * 8, [100.0] * 8, threshold_pct=2.0)
    assert same.degradation_pct == 0.0 and same.regressed is False
    assert exit_code(same) == 0
    slow = analyze_abba([100.0] * 8, [104.0] * 8, threshold_pct=2.0)
    assert slow.regressed is True and exit_code(slow) == 1
    order = []
    result = run_abba(lambda: order.append("A"), lambda: order.append("B"), rounds=1)
    assert result.rounds == 2 and order == ["A", "B", "B", "A"]


def test_full_megakernel_compiles_offline_for_gfx942(tmp_path):
    launcher = Gfx942Launcher(cache_dir=tmp_path / "gfx942")
    result = launcher.compile()
    assert launcher.verify(result)
    assert result["arch"] == "gfx942"
    assert result["entry"] == "weave_gfx942_megakernel"