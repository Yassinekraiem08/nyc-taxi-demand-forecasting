"""Export only out-of-fold count forecasts for the operations team."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import FOLDS, dst_hours

KEYS = ["service", "zone", "forecast_origin", "hour", "fold"]
COUNTS = ["rf_pickups", "xgb_pickups"]


def check_grid(df):
    """Require every eligible validation zone-hour in forecast order."""
    if (
        df.empty
        or not df.service.eq("yellow").all()
        or not df.forecast_origin.equals(df.hour)
    ):
        raise ValueError("Expected yellow forecasts issued at the target hour boundary")
    expected = 0
    for i, (start, end) in enumerate(FOLDS, 1):
        hours = pd.date_range(start, end, freq="h", inclusive="left")
        hours = hours.difference(dst_hours(hours))
        n = 263 * len(hours)
        part = df.iloc[expected : expected + n]
        if not (
            np.array_equal(part.hour, hours.repeat(263))
            and np.array_equal(part.zone, np.tile(np.arange(1, 264), len(hours)))
            and part.fold.eq(f"fold{i}").all()
        ):
            raise ValueError(f"Incomplete or unordered validation grid in fold {i}")
        expected += n
    if len(df) != expected:
        raise ValueError("Unexpected rows beyond 2023 validation")


def forecast_counts(rows):
    """Keep the two model outputs in pickups, without observed values or busy flags."""
    out = rows[KEYS + COUNTS].copy()
    for name in COUNTS:
        values = out[name].to_numpy()
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid pickup forecast in {name}")
        log = rows[name.removesuffix("_pickups")].to_numpy()
        if not np.allclose(values, np.expm1(log), rtol=1e-10, atol=1e-10):
            raise ValueError(f"Forecast is on the wrong scale in {name}")
        out[name] = values.astype("float32")
    return out


def export(root):
    rows = pd.read_parquet(root / "predictions_validation.parquet")
    check_grid(rows)
    out = forecast_counts(rows)
    path = root / "demand_validation.parquet"
    out.to_parquet(
        path,
        compression="zstd",
        index=False,
        use_dictionary=KEYS,
        use_byte_stream_split=COUNTS,
    )
    pd.testing.assert_frame_equal(out, pd.read_parquet(path))
    print(f"Wrote {len(out):,} forecasts per model to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/section3"))
    export(parser.parse_args().out)
