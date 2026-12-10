import math
import statistics

import pytest

from weave.costmodel.gemm_curve import (M_CAP, CurveFit, fit_curve, fit_curves, pava,
                                        theil_sen_slope)


def ols_slope(points):
    xs = [float(x) for x, _ in points]
    ys = [float(y) for _, y in points]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def test_theil_sen_ignores_one_intercept_outlier():
    points = [(m, 2.0 * m + 40.0) for m in range(8, 513, 8)]
    points.append((509, 5000.0))
    assert theil_sen_slope(points) == pytest.approx(2.0, abs=0.02)
    assert ols_slope(points) > 2.4
    fit = fit_curve(points, 16)
    assert fit.slope_us_per_row == pytest.approx(2.0, abs=0.02)
    assert fit.intercept_us == pytest.approx(40.0, abs=0.5)
    assert fit.tau(100) == pytest.approx(240.0, rel=0.005)
    assert fit.tau(512) == pytest.approx(1064.0, rel=0.005)


def test_pava_is_monotone_and_least_squares_pooling():
    fitted = pava([10.0, 12.0, 9.0, 15.0])
    assert fitted == pytest.approx([10.0, 10.5, 10.5, 15.0])
    assert all(a <= b for a, b in zip(fitted, fitted[1:]))
    flat = pava([3.0] * 7)
    assert flat == [3.0] * 7


def test_lut_is_nonnegative_and_monotone_on_noisy_samples():
    samples = [(m, max(0.05, 1.5 * m + 20.0 + (-1) ** m * (0.1 * m % 3)))
               for m in range(1, 513)]
    fit = fit_curve(samples, 64)
    assert len(fit.tau_lut_us) == M_CAP + 1
    assert all(x >= 0.0 for x in fit.tau_lut_us)
    assert all(a <= b for a, b in zip(fit.tau_lut_us[1:], fit.tau_lut_us[2:]))


def test_lut_supports_m_1_to_512_without_truncation():
    fit = fit_curve([(1, 5.0), (64, 100.0), (256, 330.0), (512, 650.0)], 64)
    assert len(fit.tau_lut_us) == 513
    assert fit.tau(1) == fit.tau_lut_us[1]
    assert fit.tau(512) == fit.tau_lut_us[512]
    assert fit.tau(512) > fit.tau(256) > fit.tau(64) > fit.tau(1)
    assert fit.tau(9999) == fit.tau(512)
    assert fit.tau(0) == fit.tau(1)


def test_bm16_and_bm192_are_fitted_independently():
    slow = [(m, 1.0 * m + 10.0) for m in (1, 16, 64, 128, 192)]
    fast = [(m, 0.25 * m + 10.0) for m in (1, 16, 64, 128, 192)]
    curves = fit_curves({16: slow, 192: fast})
    assert sorted(curves) == [16, 192]
    assert curves[16].block_m == 16 and curves[192].block_m == 192
    assert curves[16].tau(128) > curves[192].tau(128)
    assert curves[16].tau_lut_us is not curves[192].tau_lut_us


def test_single_point_curve_is_constant():
    fit = fit_curve([(512, 123.0)], 64)
    assert fit.n_samples == 1
    assert fit.tau_lut_us == (123.0,) * (M_CAP + 1)
    assert fit.tau(1) == fit.tau(512) == 123.0
    assert fit.tiles(513) == 9


def test_negative_measurements_are_clamped_to_zero():
    fit = fit_curve([(1, -5.0), (2, -1.0), (3, 0.0)], 16)
    assert all(x >= 0.0 for x in fit.tau_lut_us)


@pytest.mark.parametrize("samples,block_m", [
    ([], 16),
    ([(1, 1.0)], 0),
    ([(0, 1.0), (2, 2.0)], 16),
    ([(1, math.inf)], 16),
])
def test_invalid_inputs_raise(samples, block_m):
    with pytest.raises(ValueError):
        fit_curve(samples, block_m)


def test_fit_curves_requires_mapping():
    with pytest.raises(ValueError):
        fit_curves({})


def test_curve_fit_is_frozen():
    fit = CurveFit(16, (0.0,) * 513, 0.0, 0.0, 1)
    with pytest.raises(Exception):
        fit.block_m = 32