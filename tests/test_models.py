import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso

from src import models
from src.data import feature_columns
from src.evaluate import score, seasonal_naive
from src.models import Design, LinearFit, NotConverged, historical_mean
from src.run import EXPORTED, choose, forecasts, table


def make_frame(weeks=3, zones=(1, 2, 3), seed=0):
    """Small panel-like frame with the yellow_only inputs, y and pickups."""
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2023-03-06", periods=24 * 7 * weeks, freq="h")
    df = pd.DataFrame([(z, h) for h in hours for z in zones], columns=["zone", "hour"])
    numeric, _ = feature_columns("yellow_only")
    for c in numeric:
        df[c] = rng.poisson(5, len(df)).astype(np.float32)
    df["trend_yellow"] = rng.normal(0, 2, len(df)).astype(np.float32)
    for c in ("minutes_roll_3_yellow", "mph_roll_3_yellow"):
        df[c] = rng.uniform(5, 30, len(df)).astype(np.float32)
        df.loc[rng.random(len(df)) < 0.3, c] = np.nan
    df["is_holiday"] = 0
    df["borough"] = df.zone.map({1: "Manhattan", 2: "Queens", 3: "Bronx"})
    df["hour_of_day"] = df.hour.dt.hour
    df["day_of_week"] = df.hour.dt.day_of_week + 1
    df["month"] = df.hour.dt.month
    df["pickups"] = rng.poisson(1 + df.lag_1_yellow + 3 * (df.zone == 1))
    df["y"] = np.log1p(df.pickups)
    return df


def design(transform="log1p"):
    return Design(*feature_columns("yellow_only"), transform)


def test_blank_minutes_and_mph_get_the_training_median_and_a_flag():
    df = make_frame()
    train, evr = df.iloc[:1000], df.iloc[1000:]
    d = design().fit(train)
    assert "blank_minutes_roll_3_yellow" in d.names
    assert "blank_mph_roll_3_yellow" in d.names
    raw = d._raw(evr)
    col = d.names.index("minutes_roll_3_yellow")
    flag = d.names.index("blank_minutes_roll_3_yellow")
    blank = evr.minutes_roll_3_yellow.isna().to_numpy()
    median = np.nanmedian(train.minutes_roll_3_yellow)     # training rows only
    assert np.allclose(raw[blank, col], median)
    assert np.array_equal(raw[:, flag], blank.astype(np.float32))
    assert not np.isnan(raw).any()


def test_count_features_take_log1p_and_trend_keeps_its_sign():
    df = make_frame()
    d = design("log1p").fit(df)
    raw = d._raw(df)
    lag = df.lag_1_yellow.to_numpy(np.float64)
    trend = df.trend_yellow.to_numpy(np.float64)
    assert np.allclose(raw[:, d.names.index("lag_1_yellow")], np.log1p(lag))
    assert np.allclose(raw[:, d.names.index("trend_yellow")],
                       np.sign(trend) * np.log1p(np.abs(trend)), atol=1e-6)
    assert np.allclose(raw[:, d.names.index("temp_c_prev")], df.temp_c_prev)


def test_scaling_comes_from_training_rows_and_unseen_zones_get_zeros():
    df = make_frame()
    train = df[df.zone != 3]
    d = design().fit(train)
    x = d.transform(train)
    assert np.allclose(x.mean(axis=0), 0, atol=1e-4)
    assert "zone_3" not in d.names
    zone_cols = [i for i, n in enumerate(d.names) if n.startswith("zone_")]
    raw = d._raw(df[df.zone == 3])
    assert (raw[:, zone_cols] == 0).all()


def test_least_squares_from_the_gram_matrix_matches_lstsq():
    df = make_frame()
    lf = LinearFit(df, design())
    x = np.column_stack([np.ones(len(df)), lf.design.transform(df).astype(np.float64)])
    b = np.linalg.lstsq(x, df.y.to_numpy(), rcond=None)[0]
    assert np.allclose(lf.predict(df, lf.ols()), np.maximum(x @ b, 0), atol=1e-6)


def test_lasso_matches_sklearn_on_the_full_design():
    df = make_frame()
    lf = LinearFit(df, design())
    x = lf.design.transform(df).astype(np.float64)
    yc = df.y.to_numpy() - df.y.mean()
    for alpha in (1e-3, 1e-2, 0.1):
        ref = Lasso(alpha=alpha, fit_intercept=False, tol=1e-12, max_iter=100_000).fit(x, yc)
        ours = lf.lasso([alpha])[:, 0]
        assert np.allclose(x @ ours, x @ ref.coef_, atol=1e-4)
    path = lf.lasso([1.0, 1e-6])
    assert (path[:, 0] == 0).all()                   # a large alpha keeps no column
    assert np.allclose(lf.predict(df, path[:, 1]), lf.predict(df, lf.ols()), atol=1e-3)


def test_lasso_raises_when_it_cannot_reach_the_tolerance(monkeypatch):
    lf = LinearFit(make_frame(), design())
    monkeypatch.setattr(models, "MAX_ITER", 1)
    monkeypatch.setattr(models, "MAX_ROUNDS", 0)
    with pytest.raises(NotConverged), pytest.warns(ConvergenceWarning):
        lf.lasso([1e-6])     # one pass per call cannot converge, so sklearn warns


def test_historical_mean_and_seasonal_naive():
    df = make_frame()
    train, evr = df[df.hour < "2023-03-20"], df[df.hour >= "2023-03-20"]
    pred = historical_mean(train, evr)
    row = evr.iloc[5]
    cell = train[(train.zone == row.zone) & (train.day_of_week == row.day_of_week)
                 & (train.hour_of_day == row.hour_of_day)]
    assert pred[5] == pytest.approx(cell.y.mean())
    assert np.allclose(seasonal_naive(evr), np.log1p(evr.lag_168_yellow))


def test_mase_divides_by_the_seasonal_naive_on_the_same_rows():
    df = make_frame()
    assert score(df, seasonal_naive(df))["mase_log"] == 1
    s = score(df, df.y.to_numpy())
    assert s["mae_log"] == 0 and s["mase_pickups"] < 1e-12   # expm1(log1p(k)) is not exact


def test_choose_takes_the_lowest_mean_error_and_the_one_se_alpha():
    rows = []
    for fold, shift in enumerate([-0.01, 0, 0.01]):
        for alpha, mae in ((1e-3, 0.200), (1e-2, 0.204), (1e-1, 0.230)):
            rows.append({"fold": fold, "model": "lasso", "feature_set": "combined",
                         "count_transform": "log1p", "alpha": alpha, "mae_log": mae + shift})
            rows.append({"fold": fold, "model": "lasso", "feature_set": "combined",
                         "count_transform": "raw", "alpha": alpha, "mae_log": mae + 0.05})
        rows.append({"fold": fold, "model": "linear_regression", "feature_set": "combined",
                     "count_transform": "raw", "alpha": np.nan, "mae_log": 0.21 + shift})
    choice = choose(pd.DataFrame(rows)).set_index("model")
    assert choice.loc["lasso", "count_transform"] == "log1p"
    assert choice.loc["lasso", "alpha"] == 1e-3
    assert choice.loc["lasso", "alpha_1se"] == 1e-2      # 0.204 < 0.200 + se of 0.0058
    assert np.isnan(choice.loc["linear_regression", "alpha_1se"])


def test_exported_forecasts_keep_the_rows_and_match_the_path_lasso():
    df = make_frame()
    train, evr = df[df.hour < "2023-03-20"], df[df.hour >= "2023-03-20"]
    choice = pd.DataFrame({"model": ["lasso", "linear_regression", "lasso"],
                           "feature_set": ["yellow_only", "yellow_only", "combined"],
                           "count_transform": ["log1p", "log1p", "raw"],
                           "alpha": [1e-3, np.nan, 1e-2]})
    out = table(evr, forecasts(train, evr, choice, path=True), fold="fold1")
    assert list(out.columns) == ["zone", "hour", "fold", "y", "pickups", *EXPORTED]
    assert (out[EXPORTED].dtypes == np.float32).all() and out.y.dtype == np.float32
    assert out[["zone", "hour"]].equals(evr[["zone", "hour"]].reset_index(drop=True))
    assert not out[EXPORTED].isna().any().any()
    single = forecasts(train, evr, choice, path=False)["lasso"]
    assert np.allclose(out.lasso, single, atol=1e-4)
