"""Independent input audit. Only compares hours whose source history is inside 2023."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .data import SERVICES
from .trees import inputs


def audit(path, out):
    if "2024" in path.name:
        raise ValueError("Use the 2023 training panel")
    f = pq.ParquetFile(path)

    def load(col):
        return f.read(columns=[col]).column(0).to_numpy().reshape(-1, 263)

    hours = pd.date_range("2023-01-01", "2024-01-01", freq="h", inclusive="left")
    if not (
        np.array_equal(hours.repeat(263), load("hour").ravel())
        and np.array_equal(np.tile(np.arange(1, 264), len(hours)), load("zone").ravel())
    ):
        raise ValueError("Not the sorted 2023 grid")
    checks = []

    def check(s, c, a, b):
        if a.shape != b.shape:
            raise ValueError(c)
        mismatches = np.count_nonzero(~np.isclose(a, b, rtol=0, atol=1e-7))
        checks.append(
            {"service": s, "field": c, "compared": a.size, "mismatches": mismatches}
        )

    daily = pd.DataFrame(index=hours)
    for s in SERVICES:

        def col(c, service=s):
            return load(f"{c}_{service}")

        pk = col("pickups")
        if (pk < 0).any() or not np.isfinite(pk).all():
            raise ValueError("Bad counts")
        daily[s] = pk.sum(axis=1)
        check(s, "target", col("target"), np.log1p(pk))
        for lag in [1, 2, 3, 24, 168]:
            check(s, f"lag_{lag}", col(f"lag_{lag}")[lag:], pk[:-lag])
        for name, values in [("roll", pk), ("dropoffs_roll", col("dropoffs_lag_1"))]:
            cum = np.vstack([np.zeros(263), values.cumsum(axis=0)])
            for n in [3, 24] if name == "roll" else [3]:
                exp = (cum[n:] - cum[:-n]) / n
                if name == "roll":
                    check(s, f"roll_{n}", col(f"roll_{n}")[n:], exp[:-1])
                else:
                    check(s, "dropoffs_roll_3", col("dropoffs_roll_3")[2:], exp)
        check(s, "trend", col("trend"), col("roll_3") - col("roll_24"))
        check(
            s,
            "same_hour_4wk",
            col("same_hour_4wk")[672:],
            sum(pk[672 - lag : -lag] for lag in [168, 336, 504, 672]) / 4,
        )
    check(
        "total",
        "pickups_sum",
        daily.total.to_numpy(),
        daily[["yellow", "green", "fhvhv"]].sum(axis=1).to_numpy(),
    )
    if any(
        c.startswith(("minutes_", "mph_", "target_", "pickups_"))
        for c in inputs("combined")
    ):
        raise ValueError("Unapproved model inputs")
    out.mkdir(exist_ok=True, parents=True)
    result = pd.DataFrame(checks)
    result.to_csv(out / "alignment.csv", index=False)
    daily.resample("D").sum().to_csv(out / "city_daily_2023.csv", index_label="date")
    if result.mismatches.sum():
        raise ValueError(result[result.mismatches > 0].to_string())
    print(f"All {len(checks)} checks passed.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("panel", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/section3"))
    args = ap.parse_args()
    audit(args.panel, args.out)
