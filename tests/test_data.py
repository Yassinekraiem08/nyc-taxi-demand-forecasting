import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import (
    drop_dst,
    dst_hours,
    feature_columns,
    folds,
    hours_between,
    read_panel,
)

PANEL_DIR = os.environ.get("TAXI_PANEL_DIR")


def tiny_panel(start, hours, zones=(2, 1), seed=0):
    """Every column read_panel reads, for a few zones and hours, in shuffled order."""
    rng = np.random.default_rng(seed)
    h = pd.date_range(start, periods=hours, freq="h")
    df = pd.DataFrame([(z, t) for t in h for z in zones], columns=["zone", "hour"])
    numeric, _ = feature_columns("combined")
    for c in numeric:
        df[c] = rng.poisson(3, len(df)).astype(np.float64)
    for s in ("yellow", "green", "fhvhv", "total"):
        df[f"pickups_{s}"] = rng.poisson(3, len(df))
        df[f"target_{s}"] = np.log1p(df[f"pickups_{s}"])
    df["borough"] = "Queens"
    df["hour_of_day"], df["day_of_week"], df["month"] = df.hour.dt.hour, 1, df.hour.dt.month
    return df.sample(frac=1, random_state=seed)


def test_feature_sets_hold_no_answer_columns():
    for fs, n in (("yellow_only", 15), ("combined", 60)):
        numeric, categorical = feature_columns(fs)
        assert len(numeric) == n + 5                       # plus weather and holiday
        assert not [c for c in numeric + categorical
                    if c.startswith(("target_", "pickups_")) or c in ("y", "pickups")]
    assert feature_columns("combined")[0][:15] == feature_columns("yellow_only")[0][:15]


def test_read_panel_joins_files_sorts_and_renames(tmp_path):
    for i, start in enumerate(("2023-12-31 22:00", "2024-01-01 00:00")):
        tiny_panel(start, 2, seed=i).to_parquet(tmp_path / f"p{i}.parquet", index=False)
    df = read_panel([tmp_path / "p0.parquet", tmp_path / "p1.parquet"])
    assert len(df) == 8
    assert df.hour.is_monotonic_increasing
    assert list(df.zone[:2]) == [1, 2]
    assert df.y.dtype == np.float64 and df.pickups.dtype == np.int64
    assert df.lag_1_yellow.dtype == np.float32
    assert not [c for c in df if c.startswith(("target_", "pickups_"))]
    assert np.allclose(df.y, np.log1p(df.pickups))
    assert len(hours_between(df, "2024-01-01", "2024-01-02")) == 4


def test_daylight_saving_hours_in_new_york():
    for year, spring, fall in ((2023, "03-12", "11-05"), (2024, "03-10", "11-03")):
        hours = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
        assert list(dst_hours(hours)) == [pd.Timestamp(f"{year}-{spring} 02:00"),
                                          pd.Timestamp(f"{year}-{fall} 01:00")]


def test_drop_dst_leaves_out_the_repeated_hour_only():
    evr = tiny_panel("2023-11-05 00:00", 4).sort_values(["hour", "zone"])
    kept, dropped = drop_dst(evr)
    assert dropped == 2
    assert pd.Timestamp("2023-11-05 01:00") not in set(kept.hour)
    assert len(kept) == 6
    same, none = drop_dst(tiny_panel("2023-11-06 00:00", 4))
    assert none == 0 and len(same) == 8


def test_five_expanding_folds_without_the_fall_back_hour():
    df = tiny_panel("2023-01-01", 24 * 334).sort_values(["hour", "zone"], ignore_index=True)
    out = list(folds(df))
    assert [name for name, _, _ in out] == [f"fold{k}" for k in range(1, 6)]
    for (name, train, evr), month in zip(out, range(7, 12)):
        assert train.hour.min() == pd.Timestamp("2023-01-01")
        assert train.hour.max() < evr.hour.min()
        assert set(evr.hour.dt.month) == {month}
    assert len(out[4][2]) == 2 * (30 * 24 - 1)          # November less 01:00 on the 5th


@pytest.mark.skipif(PANEL_DIR is None, reason="TAXI_PANEL_DIR is not set")
def test_stephens_2023_file():
    df = read_panel([Path(PANEL_DIR) / "panel_2023-01_2023-12.parquet"])
    assert len(df) == 263 * 8760
    blank = df.columns[df.isna().any()]
    assert all(c.startswith(("minutes_roll_3_", "mph_roll_3_")) for c in blank)
    assert df.minutes_roll_3_yellow.isna().mean() == pytest.approx(0.511, abs=5e-4)
    assert (df.minutes_roll_3_yellow.isna() == df.mph_roll_3_yellow.isna()).all()
    nov = hours_between(df, "2023-11-01", "2023-12-01")
    assert drop_dst(nov)[1] == 263
    assert sum(len(evr) for _, _, evr in folds(df)) == 965_473
