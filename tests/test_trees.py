"""Synthetic contract checks for the 2023 tree experiments."""

import numpy as np
import pandas as pd
import pytest

from src.tree_run import run, run_model
from src.trees import (
    BOROUGHS,
    SPECS,
    get_split,
    inputs,
    matrix,
    read_training,
    reference,
    sample_train,
)


def frame(n):
    values = np.arange(n)
    d = pd.DataFrame({col: values % 5 for col in inputs("combined")})
    d["zone"] = values + 1
    d["borough"] = np.resize(BOROUGHS, n)
    return d


@pytest.mark.parametrize("scope", ["yellow_only", "combined", "yellow_fhvhv"])
def test_only_permitted_history_and_static_inputs(scope):
    services = ("yellow", "green", "fhvhv", "total")
    columns = inputs(scope)
    assert (
        len(set(columns))
        == len(columns)
        == {"yellow_only": 21, "combined": 60, "yellow_fhvhv": 34}[scope]
    )
    for service in services:
        active = (
            scope == "combined"
            or service == "yellow"
            or (scope == "yellow_fhvhv" and service == "fhvhv")
        )
        assert (f"lag_1_{service}" in columns) == active
    d = frame(4)
    before = matrix(d, scope)
    excluded = ["y", "pickups", "busy", "future"]
    for service in services:
        excluded.extend(
            f"{name}_{service}"
            for name in (
                "minutes_roll_3",
                "mph_roll_3",
                "target",
                "pickups",
                "blank_minutes_roll_3",
            )
        )
    if scope != "combined":
        excluded.extend(set(inputs("combined")) - set(columns))
    assert set(columns).isdisjoint(excluded)
    for col in excluded:
        d[col] = 999
    np.testing.assert_array_equal(before, matrix(d, scope))


def test_geography_is_unique_and_independent_of_present_categories():
    d = frame(263)
    x = matrix(d, "yellow_only")
    assert x.dtype == np.float32
    np.testing.assert_array_equal(x[:, -15:-6] @ (2 ** np.arange(9)), d.zone)
    np.testing.assert_array_equal(x[:, -6:].sum(axis=1), np.ones(263))
    np.testing.assert_array_equal(x[[262]], matrix(d.iloc[[262]], "yellow_only"))


def test_expanding_windows_and_nested_samples():
    d = pd.DataFrame({"hour": pd.date_range("2023-01-01", "2023-12-01", freq="h")})
    for k in range(1, 6):
        train, valid = get_split(d, k)
        assert train.hour.min() == pd.Timestamp("2023-01-01")
        assert train.hour.max() < valid.hour.min()
        assert valid.hour.dt.month.eq(k + 6).all()
        assert len(valid) == valid.hour.dt.days_in_month.iloc[0] * 24 - int(k == 5)
        assert not valid.hour.eq(pd.Timestamp("2023-11-05 01:00")).any()
        sample = sample_train(train, k, 100)
        pd.testing.assert_frame_equal(sample, sample_train(train, k, 100))
        assert sample.index.is_unique and sample.hour.is_monotonic_increasing
        assert sample_train(train, k, 25).index.isin(sample.index).all()
        assert sample.hour.max() < valid.hour.min()


def test_busy_cutoff_and_baselines_ignore_validation_labels():
    d = frame(6)
    d["hour"] = pd.date_range("2023-06-19", periods=3, freq="7D").repeat(2)
    d["day_of_week"], d["hour_of_day"] = 1, 0
    d["zone"] = [1, 2] * 3
    d["pickups"] = [3, 7, 9, 11, 2, 2]
    d["y"] = np.log1p(d.pickups)
    train, valid = d.iloc[:4], d.iloc[4:]
    small, threshold = reference(train, valid, 1)
    large, changed = reference(train, valid.assign(pickups=12, y=np.log1p(12)), 1)
    assert threshold == changed == 19.5
    assert not small.busy.any() and large.busy.all()
    for col in ("seasonal_naive", "historical_mean"):
        np.testing.assert_array_equal(small[col], large[col])


def test_holdout_rejected_before_io(tmp_path, monkeypatch):
    monkeypatch.setattr(
        pd, "read_parquet", lambda *a, **kw: pytest.fail("holdout read")
    )
    path = tmp_path / "panel_2024-01_2024-12.parquet"
    with pytest.raises(ValueError, match="2023"):
        read_training(path)
    with pytest.raises(ValueError, match="2023"):
        run(path, tmp_path / "output", "paired")
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("spec", ["rf_a", "xgb_b"])
def test_tree_fit(spec, monkeypatch):
    monkeypatch.setitem(SPECS[spec], "n_estimators", 3)
    x = matrix(frame(128), "combined")
    pred, stats = run_model(spec, 1, x[:100], np.log1p(np.arange(100) % 5), x[100:])
    assert pred.shape == (28,) and np.isfinite(pred).all() and (pred >= 0).all()
    assert stats["fit_s"] >= 0 and stats["predict_s"] >= 0
