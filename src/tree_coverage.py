"""Check the September count anomaly against TLC's original yellow taxi records."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .tree_run import digest
from .tree_traffic import TRAIN_SHA


def compare(trips, panel):
    start = pd.Timestamp("2023-09-01")
    end = pd.Timestamp("2023-10-01")
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    zone = trips.PULocationID
    pu = trips.tpep_pickup_datetime
    duration = trips.tpep_dropoff_datetime - pu
    inside = (pu >= start) & (pu < end)
    keep = (
        inside
        & zone.between(1, 263)
        & trips.trip_distance.between(0, 100, inclusive="neither")
        & (duration > pd.Timedelta(0))
        & (duration <= pd.Timedelta(hours=3))
    )
    indices = ((pu[keep] - start) // pd.Timedelta(hours=1)) * 263 + zone[keep] - 1
    counts = np.bincount(indices.to_numpy(dtype=int), minlength=len(hours) * 263)
    rows = panel[(panel.hour >= start) & (panel.hour < end)].sort_values(
        ["hour", "zone"]
    )
    if not (
        np.array_equal(rows.hour, hours.repeat(263))
        and np.array_equal(rows.zone, np.tile(np.arange(1, 264), len(hours)))
    ):
        raise ValueError("Expected the complete September panel")
    actual = rows.pickups_yellow.to_numpy()
    dates = pd.DatetimeIndex(hours.normalize().unique(), name="date")
    return pd.DataFrame(
        {
            "raw_trips": pu[inside]
            .dt.normalize()
            .value_counts()
            .reindex(dates, fill_value=0),
            "filtered_trips": counts.reshape(-1, 24 * 263).sum(axis=1),
            "panel_trips": actual.reshape(-1, 24 * 263).sum(axis=1),
            "mismatched_zone_hours": (counts != actual)
            .reshape(-1, 24 * 263)
            .sum(axis=1),
        },
        index=dates,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw", type=Path)
    ap.add_argument("panel", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/section3/september.csv"))
    args = ap.parse_args()
    if digest(args.panel) != TRAIN_SHA:
        raise ValueError("Expected the corrected 2023 panel")
    print("Raw file SHA-256", digest(args.raw))
    raw = pd.read_parquet(
        args.raw,
        columns=[
            "PULocationID",
            "tpep_pickup_datetime",
            "tpep_dropoff_datetime",
            "trip_distance",
        ],
    )
    panel = pd.read_parquet(args.panel, columns=["zone", "hour", "pickups_yellow"])
    report = compare(raw, panel)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    report.to_csv(args.out)
    print(report.loc["2023-09-15":"2023-09-25"].to_string())
    print("September mismatches", report.mismatched_zone_hours.sum())
