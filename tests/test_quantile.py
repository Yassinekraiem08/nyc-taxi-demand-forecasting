# small checks for the quantile scores
import numpy as np

from src.quantile import pinball, quantile_scores


def test_pinball_punishes_low_guesses_more_for_high_quantiles():
    # real = 10. guessing 8 (too low by 2) vs 12 (too high by 2) for q = 0.9
    assert np.isclose(pinball(np.array([10.0]), np.array([8.0]), 0.9), 0.9 * 2)
    assert np.isclose(pinball(np.array([10.0]), np.array([12.0]), 0.9), 0.1 * 2)


def test_coverage_and_crossing():
    pickups = np.array([0, 5, 10, 50])
    y = np.log1p(pickups)
    # ranges (in pickups): [0,2] [3,8] [12,20] [40,60] -> 3 of 4 contain the real value
    lo, mid, hi = np.array([0, 3, 12, 40]), np.array([1, 5, 15, 50]), np.array([2, 8, 20, 60])
    q = np.log1p(np.column_stack([lo, mid, hi]).astype(float))
    s = quantile_scores(y, pickups, q, naive_log=y)
    assert np.isclose(s["coverage_80"], 0.75)
    assert s["crossing_share"] == 0
