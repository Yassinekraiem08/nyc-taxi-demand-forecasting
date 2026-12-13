"""Check revised FHV three-hour trip features against raw January 2023 completions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HOURS, ZONES = 31 * 24, 263
START = np.datetime64("2023-01-01T00:00:00", "s").astype("int64")
FIELDS = [
    "pickup_datetime",
    "dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_miles",
]
FEATURES = ["minutes_roll_3_fhvhv", "mph_roll_3_fhvhv"]
KEYS = ["completion_at_origin", "completion_at_destination", "pickup_at_origin"]


def build(raw):
    sums = {k: np.zeros((4, HOURS * ZONES)) for k in KEYS}
    file = pq.ParquetFile(raw)
    for batch in file.iter_batches(200_000, columns=FIELDS, use_threads=False):
        p, d, origin, dest, miles = [
            a.to_numpy(zero_copy_only=False) for a in batch.columns
        ]
        p = p.astype("datetime64[s]").astype("int64") - START
        d = d.astype("datetime64[s]").astype("int64") - START
        secs = d - p
        keep = (
            (secs > 0)
            & (secs <= 10800)
            & (miles > 0)
            & (miles < 100)
            & (p >= 0)
            & (p < HOURS * 3600)
        )
        for k, t, z in zip(KEYS, [d, d, p], [origin, dest, origin]):
            good = keep & (t < HOURS * 3600) & (z >= 1) & (z <= ZONES)
            i = (t[good] // 3600) * ZONES + z[good].astype("int64") - 1
            s, m = secs[good], miles[good]
            for acc, w in zip(sums[k], (None, s, m, m * 3600 / s)):
                acc += np.bincount(i, weights=w, minlength=HOURS * ZONES)
    return file.metadata.num_rows, sums


def compare(raw, panel):
    num_trips, sums = build(raw)
    rows = pq.ParquetFile(panel)
    table = next(
        rows.iter_batches(
            HOURS * ZONES, columns=["hour", "zone", *FEATURES], use_threads=False
        )
    )
    hours = table.column("hour").to_numpy().astype("datetime64[s]").astype("int64")
    assert np.array_equal(hours, START + 3600 * np.arange(HOURS).repeat(ZONES))
    assert np.array_equal(
        table.column("zone").to_numpy(), np.tile(np.arange(1, 264), HOURS)
    )
    # First six hours require previous-month records given the three-hour trip limit.
    actual = [
        table.column(f).to_numpy(zero_copy_only=False).reshape(HOURS, ZONES)[6:]
        for f in FEATURES
    ]
    out = {
        "raw": raw.name,
        "panel": panel.name,
        "raw_rows": num_trips,
        "period": "[2023-01-01 06:00, 2023-02-01 00:00)",
        "rows": int(actual[0].size),
        "abs_tolerance": 1e-7,
    }
    for name, data in sums.items():
        v = data.reshape(4, HOURS, ZONES)
        count, seconds, miles, mph = v[:, 3:-3] + v[:, 4:-2] + v[:, 5:-1]
        with np.errstate(invalid="ignore", divide="ignore"):
            mins = seconds / 60 / count
            ratio = miles * 3600 / seconds
            avg = mph / count

        def matches(a, b):
            return np.isclose(a, b, atol=out["abs_tolerance"], rtol=0, equal_nan=True)

        def mean_of_hours(numer, v=v):
            with np.errstate(invalid="ignore", divide="ignore"):
                hourly = numer / v[0]
                x = np.array([hourly[3:-3], hourly[4:-2], hourly[5:-1]])
                return np.nansum(x, axis=0) / np.isfinite(x).sum(axis=0)

        hmins = mean_of_hours(v[1] / 60)
        hspeed = mean_of_hours(v[3])
        both = matches(hmins, actual[0]) & matches(hspeed, actual[1])
        matched = matches(mins, actual[0])
        out[name] = {
            "raw_selected": int(v[0].sum()),
            "hour_average_minutes": int(matches(hmins, actual[0]).sum()),
            "hour_average_speed": int(matches(hspeed, actual[1]).sum()),
            "both_hour_averages": int(both.sum()),
            "minutes_matches": int(matched.sum()),
            "both_ratio_of_sums": int((matched & matches(ratio, actual[1])).sum()),
            "both_mean_of_speeds": int((matched & matches(avg, actual[1])).sum()),
            "both_missing_matched": int(
                (np.isnan(mins) & np.isnan(actual[0]) & np.isnan(actual[1])).sum()
            ),
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--raw", type=Path, default=Path("upload/fhvhv_tripdata_2023-01.parquet")
    )
    ap.add_argument(
        "--panel", type=Path, default=Path("upload/panel_2023-01_2023-12(2).parquet")
    )
    ap.add_argument("--out", type=Path, default=Path("check_fhv.json"))
    args = ap.parse_args()
    result = json.dumps(compare(args.raw, args.panel), indent=2)
    args.out.write_text(result + "\n")
    print(result)
