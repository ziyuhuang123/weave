"""ABBA timing: paired arms, alternating order, bootstrap CI on the relative delta."""
from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class AbbaResult:
    a_median_us: float
    b_median_us: float
    degradation_pct: float
    ci_low_pct: float
    ci_high_pct: float
    regressed: bool
    rounds: int


def _relative(reference: float, candidate: float) -> float:
    return (candidate - reference) / reference * 100.0


def analyze_abba(a_samples: Sequence[float], b_samples: Sequence[float],
                 threshold_pct: float = 2.0, seed: int = 0,
                 bootstrap: int = 2000) -> AbbaResult:
    a = [float(x) for x in a_samples]
    b = [float(x) for x in b_samples]
    if len(a) < 2 or len(b) < 2:
        raise ValueError("ABBA needs at least two samples per arm")
    if any(x <= 0 for x in a + b):
        raise ValueError("timing samples must be positive")
    a_median, b_median = statistics.median(a), statistics.median(b)
    degradation = _relative(a_median, b_median)
    rng = np.random.default_rng(seed)
    boot = np.array([_relative(float(np.median(rng.choice(a, len(a)))),
                               float(np.median(rng.choice(b, len(b)))))
                     for _ in range(bootstrap)])
    low, high = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return AbbaResult(a_median, b_median, degradation, low, high,
                      degradation > threshold_pct, len(a))


def run_abba(fn_a: Callable[[], object], fn_b: Callable[[], object], rounds: int = 6,
             threshold_pct: float = 2.0, bootstrap: int = 2000) -> AbbaResult:
    if rounds < 1:
        raise ValueError("rounds must be positive")
    a_times, b_times = [], []
    for _ in range(rounds):
        for fn, sink in ((fn_a, a_times), (fn_b, b_times), (fn_b, b_times), (fn_a, a_times)):
            start = time.perf_counter_ns()
            fn()
            sink.append((time.perf_counter_ns() - start) / 1000.0)
    return analyze_abba(a_times, b_times, threshold_pct, bootstrap=bootstrap)


def exit_code(result: AbbaResult) -> int:
    return 1 if result.regressed else 0