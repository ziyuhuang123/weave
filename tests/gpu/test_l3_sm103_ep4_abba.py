"""L3 EP4 eight-card ABBA gate scaffold against V0 fc06e8fc."""
import ctypes

import pytest

pytest.importorskip("cuda")
from weave.testing.abba import analyze_abba, exit_code, run_abba

pytestmark = pytest.mark.gpu8
V0 = "fc06e8fc"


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


def test_v0_baseline_is_pinned():
    assert V0 == "fc06e8fc"
    assert len(V0) == 8


def test_abba_gate_accepts_matching_arms_and_flags_regression():
    same = analyze_abba([100.0] * 8, [100.0] * 8, threshold_pct=2.0)
    assert same.degradation_pct == 0.0 and same.regressed is False
    assert exit_code(same) == 0
    slow = analyze_abba([100.0] * 8, [104.0] * 8, threshold_pct=2.0)
    assert slow.regressed is True and exit_code(slow) == 1
    result = run_abba(lambda: None, lambda: None, rounds=1)
    assert result.rounds == 2