"""Verify the published forecasts without accessing the raw panels or running training."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import dst_hours
from src.evaluate import to_pickups
from src.tree_handoff import COUNTS, KEYS, check_grid, forecast_counts
from src.tree_selection import selection

RESULTS = Path(__file__).resolve().parents[1] / "results"
ROOT = RESULTS / "section3"
BASELINES = {
    "seasonal_naive": "seasonal_naive",
    "historical_mean": "historical_mean",
    "linear": "linear_regression_yellow_only",
    "lasso": "lasso_yellow_only",
}


def test_count_export_excludes_labels_and_checks_units():
    data = pd.DataFrame(
        {
            "service": ["yellow"],
            "zone": [1],
            "forecast_origin": [0],
            "hour": [0],
            "fold": ["fold1"],
            "y": [9],
            "pickups": [200],
            "busy": [True],
            "rf": [np.log1p(5)],
            "xgb": [0.0],
            "rf_pickups": [5.0],
            "xgb_pickups": [0.0],
        }
    )
    out = forecast_counts(data)
    assert list(out) == KEYS + COUNTS
    assert out.rf_pickups.iloc[0] == 5
    with pytest.raises(ValueError, match="wrong scale"):
        forecast_counts(data.assign(rf_pickups=data.rf))
    with pytest.raises(ValueError, match="Invalid pickup"):
        forecast_counts(data.assign(xgb_pickups=-1))
    with pytest.raises(ValueError, match="grid"):
        check_grid(data)


def check_scores(pred, actual, metrics):
    assert len(pred) == metrics.n
    assert np.isfinite(pred).all() and (pred >= 0).all()
    for scale, error in [
        ("pickups", pred - actual),
        ("log", np.log1p(pred) - np.log1p(actual)),
    ]:
        # Forecast files use float32, while some published scores use full precision.
        np.testing.assert_allclose(
            [np.abs(error).mean(), np.sqrt(np.mean(error**2))],
            [metrics["mae_" + scale], metrics["rmse_" + scale]],
            atol=1e-6,
            rtol=1e-5,
        )


def test_validation_exports_match_every_fold():
    trees = pd.read_parquet(ROOT / "demand_validation.parquet")
    assert list(trees) == KEYS + COUNTS
    check_grid(trees)
    chosen = selection(ROOT)["models"]
    bases = pd.read_parquet(RESULTS / "predictions_validation.parquet")
    for key in ("zone", "hour", "fold"):
        np.testing.assert_array_equal(trees[key].to_numpy(), bases[key].to_numpy())
    tree_scores = pd.read_csv(ROOT / "by_fold.csv").set_index(["fold", "candidate"])
    base_scores = pd.read_csv(RESULTS / "validation_by_fold.csv").set_index(
        ["fold", "model"]
    )
    for fold, idx in bases.groupby("fold").indices.items():
        actual = bases.pickups.to_numpy(dtype=float)[idx]
        for name, spec in chosen.items():
            check_scores(
                trees[name + "_pickups"].to_numpy(dtype=float)[idx],
                actual,
                tree_scores.loc[(fold, spec["candidate"])],
            )
        for name, model in BASELINES.items():
            check_scores(
                to_pickups(bases[name].to_numpy(dtype=float)[idx]),
                actual,
                base_scores.loc[(fold, model)],
            )


def test_section_two_published_test_export():
    # Only the fixed Section 2 predictions from PR #7. No tree runs or raw 2024 inputs.
    bases = pd.read_parquet(RESULTS / "predictions_test.parquet")
    hours = pd.date_range("2024-01-01", "2025-01-01", inclusive="left", freq="h")
    hours = hours.difference(dst_hours(hours))
    assert np.array_equal(bases.hour, hours.repeat(263))
    assert np.array_equal(bases.zone, np.tile(np.arange(1, 264), len(hours)))
    scores = pd.read_csv(RESULTS / "test_metrics.csv").set_index("model")
    actual = bases.pickups.to_numpy(dtype=float)
    for name, model in BASELINES.items():
        check_scores(
            to_pickups(bases[name].to_numpy(dtype=float)), actual, scores.loc[model]
        )
