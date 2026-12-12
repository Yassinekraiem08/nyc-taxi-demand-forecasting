"""Read Stephen's panel, pick the model columns, cut the five validation folds, and
find the daylight-saving hours left out of scoring.

The panel has one row per zone and hour. For the target service the reader renames
target_<service> to y (log(1 + pickups)) and pickups_<service> to pickups. No other
target_ or pickups_ column is read, and neither y nor pickups is a model input.
"""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SERVICES = ("yellow", "green", "fhvhv", "total")
BASE_FEATURES = ("lag_1", "lag_2", "lag_3", "lag_24", "lag_168", "roll_3", "roll_24",
                 "same_hour_4wk", "trend", "nbr_lag_1", "nbr_roll_3", "dropoffs_lag_1",
                 "dropoffs_roll_3", "minutes_roll_3", "mph_roll_3")
WEATHER = ("temp_c_prev", "precip_mm_prev", "snow_cm_prev", "wind_kmh_prev")
CATEGORICAL = ("zone", "borough", "hour_of_day", "day_of_week", "month")
START = "2023-01-01"                      # every training window starts here
FOLDS = [("2023-07-01", "2023-08-01"), ("2023-08-01", "2023-09-01"),
         ("2023-09-01", "2023-10-01"), ("2023-10-01", "2023-11-01"),
         ("2023-11-01", "2023-12-01")]    # (end of training, end of validation month)


def feature_columns(feature_set, service="yellow"):
    """(numeric, categorical) inputs. yellow_only uses the target service's own
    features; combined adds the same features for the other three services."""
    services = [service] if feature_set == "yellow_only" else [
        service, *(s for s in SERVICES if s != service)]
    numeric = [f"{b}_{s}" for s in services for b in BASE_FEATURES]
    return numeric + [*WEATHER, "is_holiday"], list(CATEGORICAL)


def read_panel(paths, service="yellow"):
    """Read the needed columns of one or more panel files into one frame sorted by
    hour and zone, with features as float32."""
    numeric, categorical = feature_columns("combined", service)
    columns = list(dict.fromkeys(["zone", "hour", *categorical, *numeric,
                                  f"target_{service}", f"pickups_{service}"]))
    floats = {f"{b}_{s}" for s in SERVICES for b in BASE_FEATURES} | set(WEATHER)
    files = [pq.ParquetFile(p) for p in paths]
    n, pos, out = sum(f.metadata.num_rows for f in files), 0, {}
    # Fill preallocated arrays one row group at a time: reading two years at once
    # as float64 uses too much memory on a laptop.
    for f in files:
        for rg in range(f.num_row_groups):
            t = f.read_row_group(rg, columns=columns)
            for c in columns:
                arr = t.column(c)
                arr = (arr.cast(pa.float32()) if c in floats else arr).to_numpy()
                out.setdefault(c, np.empty(n, dtype=arr.dtype))[pos:pos + t.num_rows] = arr
            pos += t.num_rows
    order = np.lexsort((out["zone"], out["hour"]))
    if not (order == np.arange(n)).all():
        out = {c: v[order] for c, v in out.items()}
    df = pd.DataFrame(out, copy=False)
    df = df.rename(columns={f"target_{service}": "y", f"pickups_{service}": "pickups"})
    df["y"] = df["y"].astype(np.float64)
    df["pickups"] = df["pickups"].astype(np.int64)
    return df


def hours_between(df, start, end):
    """Rows with start <= hour < end. df is sorted by hour, so this is a slice and
    not a copy."""
    i, j = df["hour"].searchsorted([pd.Timestamp(start), pd.Timestamp(end)])
    return df.iloc[i:j]


def dst_hours(hours, timezone="America/New_York"):
    """Wall-clock hours that a daylight-saving change skips (2:00 in March) or
    repeats (1:00 in November)."""
    h = pd.DatetimeIndex(pd.unique(pd.DatetimeIndex(hours)))
    local = h.tz_localize(timezone, ambiguous="NaT", nonexistent="NaT")
    return h[local.isna()].sort_values()


def drop_dst(evr, timezone="America/New_York"):
    """(evr without the daylight-saving hours, number of rows left out). Scoring
    leaves these hours out; training keeps them."""
    mask = evr["hour"].isin(dst_hours(evr["hour"], timezone)).to_numpy()
    return (evr[~mask] if mask.any() else evr), int(mask.sum())


def folds(df):
    """The dataset guide's five expanding folds on the 2023 panel, as (name, training
    rows, scored rows). Scored rows leave out the daylight-saving hours."""
    for k, (train_end, eval_end) in enumerate(FOLDS, 1):
        evr, _ = drop_dst(hours_between(df, train_end, eval_end))
        yield f"fold{k}", hours_between(df, START, train_end), evr
