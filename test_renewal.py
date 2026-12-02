from __future__ import annotations

import numpy as np

import renewal

GI = renewal.generation_interval(3.5, 2.5)


def synthetic_weekly(level: float, trend: float, fit_weeks: int = 8, history_weeks: int = 40) -> np.ndarray:
    history = np.full(history_weeks, 100.0)
    history_daily = renewal.daily_incidence(history)
    future = renewal.simulate_weekly(history_daily, GI, renewal.rt_path(level, trend, fit_weeks))
    return np.concatenate([history, future])


def unit_of(level: float, trend: float) -> np.ndarray:
    return np.array(
        [
            (level - renewal.LEVEL_BOUNDS[0]) / (renewal.LEVEL_BOUNDS[1] - renewal.LEVEL_BOUNDS[0]),
            (trend - renewal.TREND_BOUNDS[0]) / (renewal.TREND_BOUNDS[1] - renewal.TREND_BOUNDS[0]),
        ]
    )


def test_refine_recovers_known_level_and_trend():
    level, trend = 1.1, 0.03
    objective = renewal.renewal_objective(synthetic_weekly(level, trend), GI, fit_weeks=8)
    best_x, best_value = renewal.refine_maximise(objective, [unit_of(1.0, 0.0)])
    fitted_level, fitted_trend = renewal.scale_params(best_x)
    assert abs(fitted_level - level) < 0.01
    assert abs(fitted_trend - trend) < 0.005
    assert best_value > -1e-3


def test_refine_is_never_worse_than_its_starts():
    objective = renewal.renewal_objective(synthetic_weekly(0.8, -0.05), GI, fit_weeks=8)
    starts = [unit_of(1.9, 0.14), unit_of(0.6, -0.1)]
    start_best = max(objective(start) for start in starts)
    _, best_value = renewal.refine_maximise(objective, starts)
    assert best_value >= start_best
