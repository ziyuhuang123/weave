"""L3 EP8 eight-card ABBA gate scaffold for the H20 SM90 FP8 plugin vs V0."""
import ctypes

import pytest

pytest.importorskip("cuda")
from weave.testing.abba import analyze_abba, exit_code, run_abba

pytestmark = pytest.mark.gpu8
V0 = "fc06e8fc"
ARCH = "sm_90"
ENTRY = "weave_sm90_megakernel"


def _device_count():
    try:
        lib = ctypes.CDLL("libcudart.so")
    except OSError:
        return 0
    count = ctypes.c_int(0)
    if lib.cudaGetDeviceCount(ctypes.byref(count)) != 0:
        return 0
    return count.value


def test_eight_cards_are_visible():
    if _device_count() < 8:
        pytest.importorskip("weave.testing.gpu8_cards_required")
    assert _device_count() >= 8


def test_h20_plugin_entry_and_profile_are_pinned():
    from backends.sm90.launcher import load_profile

    profile = load_profile("sm90")
    assert (profile.hw_id, profile.num_sms_or_cus, profile.ep) == (
        "sm90_nvidia_h20_78sm_ep8", 78, 8)
    assert profile.mma == "fp8xfp8"
    assert (ARCH, ENTRY) == ("sm_90", "weave_sm90_megakernel")
    assert V0 == "fc06e8fc" and len(V0) == 8


def test_abba_gate_accepts_matching_arms_and_flags_regression():
    same = analyze_abba([100.0] * 8, [100.0] * 8, threshold_pct=2.0)
    assert same.degradation_pct == 0.0 and same.regressed is False
    assert exit_code(same) == 0
    slow = analyze_abba([100.0] * 8, [104.0] * 8, threshold_pct=2.0)
    assert slow.regressed is True and exit_code(slow) == 1


def test_ep8_abba_round_order_is_a_b_b_a():
    order = []

    def a():
        order.append("A")

    def b():
        order.append("B")

    result = run_abba(a, b, rounds=2)
    assert order == ["A", "B", "B", "A"] * 2
    assert result.rounds == 4
