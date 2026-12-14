"""Check the saved Poisson comparison without fitting the annual panels."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from poisson import FORECASTS, point, scores


RESULTS = Path(__file__).resolve().parents[1] / "results" / "poisson"


def test_poisson_median_and_weekly_error_ratio():
    forecast = point(np.array([0.2, 1.0, 3.0]), "median")
    np.testing.assert_allclose(forecast, np.log1p([0, 1, 3]))
    metrics = scores(np.log1p([1, 1, 1]), forecast, np.zeros(3))
    # Two log(2) errors for the model, three for the weekly forecast.
    np.testing.assert_allclose(metrics["MAE"], np.log(2) * 2 / 3)
    np.testing.assert_allclose(metrics["RMSE"], np.log(2) * np.sqrt(2 / 3))
    np.testing.assert_allclose(metrics["MASE"], 2 / 3)


def test_validation_grid_and_selection():
    cv = pd.read_csv(RESULTS / "poisson_cv.csv")
    saved = pd.read_csv(RESULTS / "poisson_results.csv").set_index("features")
    grid = {"yellow_only": [0.0001, 0.01], "all_services": [saved.loc["yellow_only", "alpha"]]}
    assert set(saved.index) == set(cv.features) == set(grid)
    for features, alphas in grid.items():
        folds = cv.loc[cv.features == features]
        keys = list(zip(folds.alpha, folds.forecast, folds.val_month))
        assert sorted(keys) == sorted(product(alphas, FORECASTS, range(7, 12)))
        means = folds.groupby(["alpha", "forecast"]).MASE.mean()
        winner = saved.loc[features]
        assert means.idxmin() == (winner.alpha, winner.forecast)
        np.testing.assert_allclose(means.min(), winner.cv_MASE)


def test_annual_fits_use_the_same_weekly_baseline():
    saved = pd.read_csv(RESULTS / "poisson_results.csv")
    assert saved.features.is_unique and saved.converged.all()
    assert (saved.RMSE >= saved.MAE).all() and (saved.MAE > 0).all()
    weekly_mae = saved.MAE / saved.MASE
    np.testing.assert_allclose(weekly_mae, weekly_mae.iloc[0])
