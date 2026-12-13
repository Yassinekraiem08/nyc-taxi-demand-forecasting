"""Section 3. Forecast yellow pickups using only pre-hour signals from the 2023 panel."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from .data import FOLDS, SERVICES, WEATHER, drop_dst, folds
from .evaluate import seasonal_naive
from .models import historical_mean

# Explicit allowlist: speed, duration, their missingness and new fields stay out.
HISTORY = (
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_24",
    "lag_168",
    "roll_3",
    "roll_24",
    "same_hour_4wk",
    "trend",
    "nbr_lag_1",
    "nbr_roll_3",
    "dropoffs_lag_1",
    "dropoffs_roll_3",
)
COMMON = (*WEATHER, "is_holiday", "hour_of_day", "day_of_week", "month")
BOROUGHS = ("Bronx", "Brooklyn", "EWR", "Manhattan", "Queens", "Staten Island")
SEED = 4525
SAMPLE = 100_000
SETS = ("yellow_only", "combined")
# Fixed candidates for preliminary comparison. No early stopping on the scored rows.
SPECS = {
    "xgb_a": {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.10,
        "min_child_weight": 10,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0,
        "reg_lambda": 1,
    },
    "xgb_b": {
        "n_estimators": 180,
        "max_depth": 8,
        "learning_rate": 0.065,
        "min_child_weight": 25,
        "subsample": 0.9,
        "colsample_bytree": 0.75,
        "reg_alpha": 0.05,
        "reg_lambda": 5,
    },
    "rf_a": {
        "n_estimators": 40,
        "max_depth": 14,
        "min_samples_leaf": 6,
        "max_features": 0.4,
    },
    "rf_b": {
        "n_estimators": 72,
        "max_depth": 19,
        "min_samples_leaf": 3,
        "max_features": 0.3,
    },
}


def inputs(feature_set):
    if feature_set == "yellow_fhvhv":
        return [*inputs("yellow_only"), *(f"{f}_fhvhv" for f in HISTORY)]
    if feature_set not in SETS:
        raise ValueError(feature_set)
    services = SERVICES if feature_set == "combined" else ("yellow",)
    return [*COMMON, *(f"{f}_{s}" for s in services for f in HISTORY)]


def read_training(path):
    """Load only 2023. Reject partial, duplicated or misaligned panels."""
    if "2024" in Path(path).name:
        raise ValueError("This validation pipeline accepts only 2023")
    cols = [
        "zone",
        "hour",
        "borough",
        "pickups_yellow",
        "target_yellow",
        *inputs("combined"),
    ]
    d = pd.read_parquet(path, columns=cols).rename(
        columns={"pickups_yellow": "pickups", "target_yellow": "y"}
    )
    d = d.sort_values(["hour", "zone"], ignore_index=True)
    expected = pd.date_range("2023-01-01", "2024-01-01", freq="h", inclusive="left")
    if not (
        np.array_equal(d.hour, expected.repeat(263))
        and np.array_equal(d.zone, np.tile(np.arange(1, 264), len(expected)))
    ):
        raise ValueError("Expected the complete 2023 zone-hour grid")
    if not d.borough.isin(BOROUGHS).all() or not np.allclose(
        np.log1p(d.pickups), d.y, atol=1e-8, rtol=0
    ):
        raise ValueError("Unexpected zone mapping or incorrect target")
    for c in inputs("combined"):
        if not np.isfinite(d[c]).all():
            raise ValueError(f"Unexpected missing/nonfinite value in {c}")
        d[c] = d[c].astype("float32")
    return d


def matrix(d, feature_set):
    """Fixed geographic encoding needs no fitted encoder or validation statistics."""
    # Nine bits identify all 263 zones without a 263-column dense one-hot expansion.
    zone = d.zone.to_numpy(dtype=np.int32)
    borough = d.borough.to_numpy()
    data = {c: d[c].to_numpy() for c in inputs(feature_set)}
    data.update({f"zone_bit_{k}": (zone >> k) & 1 for k in range(9)})
    data.update({f"borough_{b}": borough == b for b in BOROUGHS})
    return pd.DataFrame(data, dtype=np.float32).to_numpy(copy=False)


def get_split(d, k):
    """Return one full training window and every eligible validation observation."""
    if not 1 <= k <= len(FOLDS):
        raise ValueError(k)
    _, train, valid = next(x for i, x in enumerate(folds(d), 1) if i == k)
    if train.empty or valid.empty or train.hour.max() >= valid.hour.min():
        raise ValueError("Invalid time split")
    return train, valid


def sample_train(train, k, size):
    """Nested random subsets *inside* a past-only training window, never validation."""
    if size is None:
        return train
    if not 0 < size <= len(train):
        raise ValueError(size)
    idx = np.random.default_rng(SEED + k).permutation(len(train))[:size]
    return train.iloc[np.sort(idx)]


def estimator(spec, workers):
    kwargs = dict(n_jobs=workers, random_state=SEED, **SPECS[spec])
    if spec.startswith("rf_"):
        return RandomForestRegressor(**kwargs)
    return XGBRegressor(tree_method="hist", objective="reg:squarederror", **kwargs)


def reference(train, valid, k):
    # Busy is a retrospective evaluation stratum, never a feature.
    total = train.groupby("hour").pickups.sum().reset_index()
    normal_hours, _ = drop_dst(total)
    cutoff = normal_hours.pickups.quantile(0.95)
    out = valid[["zone", "hour", "borough", "pickups", "y"]].reset_index(drop=True)
    out["busy"] = out.groupby("hour").pickups.transform("sum") >= cutoff
    out["fold"] = f"fold{k}"
    out["seasonal_naive"] = seasonal_naive(valid)
    out["historical_mean"] = historical_mean(train, valid)
    if out.isna().any().any():
        raise ValueError("Missing reference forecast")
    return out, float(cutoff)
