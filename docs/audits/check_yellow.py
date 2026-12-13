"""Reconstruct January 2023 yellow taxi speed and trip duration from raw completed trips."""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HOURS, ZONES = 31 * 24, 263
START = np.datetime64("2023-01-01")
FIELDS = [
    "minutes_roll_3_yellow",
    "mph_roll_3_yellow",
    "roll_3_yellow",
    "pickups_yellow",
    "zone",
    "hour",
]


def panel(path):
    f = pq.ParquetFile(path)
    n = HOURS * ZONES
    tab = next(f.iter_batches(batch_size=n, columns=FIELDS))
    minutes, mph, lag, pickups, z, hour = (
        tab.column(i).to_numpy(zero_copy_only=False).reshape(HOURS, ZONES)
        for i in range(6)
    )
    assert (z == np.arange(1, ZONES + 1)).all()
    assert (hour == START + np.arange(HOURS)[:, None] * np.timedelta64(1, "h")).all()
    return minutes, mph, lag, pickups


def rolling(a):
    return a[:-3] + a[1:-2] + a[2:-1]


def aggregate(ids, values=None):
    n = HOURS * ZONES
    return np.bincount(ids, weights=values, minlength=n)[:n].reshape(HOURS, ZONES)


def equal(a, b):
    return np.isclose(a, b, equal_nan=True, atol=1e-7, rtol=0)


def audit(raw, old, new):
    cols = [
        "PULocationID",
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "trip_distance",
    ]
    d = pq.read_table(raw, columns=cols)
    z, a, b, miles = [d.column(i).to_numpy() for i in range(4)]
    start = (a - START) / np.timedelta64(1, "s")
    end = (b - START) / np.timedelta64(1, "s")
    # The sample contains trips that started in January. A three-hour maximum
    # ride plus a three-hour rolling window leaves the first six hours untestable.
    original = panel(old)
    updated = panel(new)
    inside = (z >= 1) & (z <= ZONES) & (start >= 0) & (start < 3600 * HOURS)
    valid = (
        inside & (end > start) & (end - start <= 10800) & (miles > 0) & (miles < 100)
    )

    def ids(t, keep):
        return (t[keep] // 3600).astype(np.int64) * ZONES + z[keep] - 1

    # Conservative evidence requires exactly one raw pickup in the window,
    # an end after the forecast, and both trip statistics reproduced.
    pickup_ids = ids(start, inside)
    singles = rolling(aggregate(pickup_ids)) == 1
    duration = (end[inside] - start[inside]) / 60
    potential = (
        singles
        & equal(original[2][3:], 1 / 3)
        & (
            rolling(aggregate(pickup_ids, end[inside]))
            > np.arange(3, HOURS)[:, None] * 3600
        )
    )
    mins = rolling(aggregate(pickup_ids, duration))
    speed = rolling(
        aggregate(pickup_ids, miles[inside] * 60 / np.maximum(duration, 1e-9))
    )
    exposed = potential & equal(original[0][3:], mins) & equal(original[1][3:], speed)
    residual = exposed & equal(updated[0][3:], mins) & equal(updated[1][3:], speed)
    results = {
        "reconstructed_zone_hours": int((HOURS - 6) * ZONES),
        "old_matches_unfinished": int(exposed.sum()),
        "old_zones": int(exposed.any(axis=0).sum()),
        "remaining_same_pairs": int(residual.sum()),
        "cleaned_raw": int(valid.sum()),
        "pickups_mismatch": int((aggregate(ids(start, valid)) != updated[3]).sum()),
    }
    mins = (end[valid] - start[valid]) / 60
    speed = miles[valid] * 60 / mins
    for label, t, compare in [("old", start, original), ("new", end, updated)]:
        ix = ids(t, valid)
        n = aggregate(ix)
        for k, name, values in [(0, "duration", mins), (1, "speed", speed)]:
            expected = compare[k][6:]
            sums = aggregate(ix, values)
            with np.errstate(invalid="ignore"):
                by_trip = rolling(sums) / rolling(n)
                # Every nonempty hour gets equal weight regardless of its volume.
                by_hour = rolling(np.nan_to_num(sums / n)) / rolling(
                    (n > 0).astype(float)
                )
            for rule, est in [("trip", by_trip), ("hour", by_hour)]:
                matched = equal(expected, est[3:])
                results[f"{label}_{name}_{rule}_mismatch"] = int((~matched).sum())
            results[f"{label}_{name}_nonempty"] = int(np.isfinite(expected).sum())
    return results


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument(
        "--raw", type=Path, default=Path("upload/yellow_tripdata_2023-01.parquet")
    )
    ap.add_argument(
        "--old", type=Path, default=Path("upload/panel_2023-01_2023-12(1).parquet")
    )
    ap.add_argument(
        "--new", type=Path, default=Path("upload/panel_2023-01_2023-12(2).parquet")
    )
    print(json.dumps(audit(**vars(ap.parse_args())), indent=2))
