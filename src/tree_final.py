"""Score the saved, frozen 2024 forecasts. This module never fits a model."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .data import drop_dst
from .evaluate import score, seasonal_naive
from .tree_groups import grouped_scores
from .tree_handoff import COUNTS
from .tree_holdout import KEYS, LOCK_SHA, ROOT, TEST, check_hours, frozen
from .tree_run import TRAIN, digest
from .tree_summary import METRICS

BASE = {
    "seasonal_naive": "seasonal_naive",
    "historical_mean": "historical_mean",
    "linear": "linear_regression_yellow_only",
    "lasso": "lasso_yellow_only",
}
TREES = ["rf", "xgb"]
MODELS = [*BASE, *TREES]
RESULTS = ROOT / "results"
HANDOFF = ["service", "zone", "forecast_origin", "hour", *COUNTS]


def align(actual, trees, bases):
    for frame in (trees, bases):
        for key in KEYS:
            if not np.array_equal(actual[key], frame[key]):
                raise ValueError(f"Misaligned {key}")
    if not np.array_equal(actual.pickups, bases.pickups):
        raise ValueError("Section 2 pickup labels differ from the corrected panel")
    np.testing.assert_allclose(
        np.log1p(actual.pickups.astype(float)), actual.y, atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(actual.y, bases.y, atol=1e-6, rtol=0)
    for m in MODELS:
        vals = (trees if m in TREES else bases)[m].to_numpy(dtype=float)
        if not np.isfinite(vals).all() or (vals < 0).any():
            raise ValueError(f"Invalid log predictions for {m}")
        actual[m] = vals
    weekly = seasonal_naive(actual)
    np.testing.assert_allclose(actual.seasonal_naive, weekly, atol=1e-6, rtol=0)
    actual["seasonal_naive"] = weekly
    return actual


def counts(rows):
    # No labels, realized volumes or diagnostic flags are used in the simulation input.
    out = rows[KEYS].copy()
    out["service"] = "yellow"
    out["forecast_origin"] = out.hour
    for m in TREES:
        values = np.expm1(rows[m].to_numpy(dtype=float)).astype("float32")
        if (values < 0).any() or not np.isfinite(values).all():
            raise ValueError("Invalid predicted pickup counts")
        out[m + "_pickups"] = values
    return out[HANDOFF]


def comparison(rows, cfg):
    val = pd.read_csv(RESULTS / "validation_summary.csv").set_index("model")
    budget = pd.read_csv(RESULTS / "study/budget_summary.csv").set_index("candidate")
    published = pd.read_csv(RESULTS / "test_metrics.csv").set_index("model")
    combined = []
    for name in MODELS:
        test = score(rows, rows[name].to_numpy())
        if name in BASE:
            initial = val.loc[BASE[name]]
            official = published.loc[BASE[name]]
            # Section 2 exports log forecasts at float32 precision.
            np.testing.assert_allclose(
                [test[k] for k in METRICS],
                official[METRICS].to_numpy(float),
                atol=1e-6,
                rtol=1e-6,
            )
            if official.n != len(rows):
                raise ValueError("Section 2 test coverage differs")
            test.update(official[METRICS].to_dict())
        else:
            initial = budget.loc[cfg["models"][name]["candidate"]]
        if initial.n != 965473:
            raise ValueError("Incomplete validation")
        combined.append(
            {
                "period": "validation",
                "model": name,
                "n": int(initial.n),
                **initial[METRICS].to_dict(),
            }
        )
        combined.append({"period": "test", "model": name, **test})
    return pd.DataFrame(combined)


def write_quarters(export, folder):
    """Keep each quarter independently downloadable. The folder is a Parquet dataset."""
    folder.mkdir(exist_ok=False)
    for quarter, part in export.groupby(export.hour.dt.quarter):
        part.to_parquet(
            folder / f"2024-Q{quarter}.parquet",
            compression="zstd",
            index=False,
            use_dictionary=HANDOFF[:-2],
            use_byte_stream_split=COUNTS,
        )
    pd.testing.assert_frame_equal(export, pd.read_parquet(folder))


def file_hashes(out):
    return {
        p.relative_to(out).as_posix(): digest(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }


def report(panels, work, out):
    cfg = frozen()
    run = json.loads((work / "fit.json").read_text())
    saved = work / "tree_logs.parquet"
    if (
        run["config_sha256"] != LOCK_SHA
        or run["forecasts_sha256"] != digest(saved)
        or run["runner_sha256"] != digest(ROOT / "src/tree_holdout.py")
    ):
        raise ValueError("Inconsistent forecast provenance")
    if (
        digest(panels / TRAIN) != cfg["train_sha256"]
        or digest(panels / TEST) != cfg["test_sha256"]
    ):
        raise ValueError("Incorrect panel revision")
    if out.exists():
        raise FileExistsError("Refusing to overwrite the previous evaluation")
    train = pd.read_parquet(panels / TRAIN, columns=["hour", "pickups_yellow"])
    totals, _ = drop_dst(train.groupby("hour").pickups_yellow.sum().reset_index())
    cutoff = float(totals.pickups_yellow.quantile(0.95))
    del train
    actual = pd.read_parquet(
        panels / TEST,
        columns=[*KEYS, "borough", "pickups_yellow", "target_yellow", "lag_168_yellow"],
    ).rename(columns={"pickups_yellow": "pickups", "target_yellow": "y"})
    actual, omitted = drop_dst(actual)
    actual = actual.reset_index(drop=True)
    check_hours(actual)
    rows = align(
        actual,
        pd.read_parquet(saved),
        pd.read_parquet(RESULTS / "predictions_test.parquet"),
    )
    rows["busy"] = rows.groupby("hour").pickups.transform("sum") >= cutoff
    summary = comparison(rows, cfg)
    months = []
    for month, part in rows.groupby(rows.hour.dt.month):
        for m in MODELS:
            months.append(
                {"month": month, "model": m, **score(part, part[m].to_numpy())}
            )
    groups = grouped_scores(rows, MODELS)
    export = counts(rows)
    out.mkdir(parents=True, exist_ok=False)
    write_quarters(export, out / "demand_test")
    summary.to_csv(out / "comparison.csv", index=False)
    pd.DataFrame(months).to_csv(out / "monthly.csv", index=False)
    groups.to_csv(out / "subgroups.csv", index=False)
    run.update(
        eligible=len(rows),
        excluded=omitted,
        busy_threshold=cutoff,
        score_code_sha256=digest(Path(__file__)),
        files=file_hashes(out),
    )
    (out / "manifest.json").write_text(json.dumps(run, indent=2) + "\n")
    print(summary.loc[summary.period == "test"].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report(Path(os.environ["TAXI_PANEL_DIR"]), args.work, args.out)
