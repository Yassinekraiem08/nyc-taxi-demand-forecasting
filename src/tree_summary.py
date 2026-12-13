"""Reconcile saved forecasts, score subgroups, and export the 2023 validation handoff."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import FOLDS, dst_hours
from .evaluate import to_pickups
from .tree_groups import grouped_scores
from .tree_run import schedule

METRICS = [
    "mae_log",
    "rmse_log",
    "mase_log",
    "mae_pickups",
    "rmse_pickups",
    "mase_pickups",
]
KEYS = [
    "zone",
    "hour",
    "borough",
    "pickups",
    "y",
    "busy",
    "fold",
    "seasonal_naive",
    "historical_mean",
]


def audit_fold(rows, scores, k):
    start, end = FOLDS[k - 1]
    hours = pd.date_range(start, end, inclusive="left", freq="h")
    hours = hours.difference(dst_hours(hours))
    if (
        not np.array_equal(rows.hour, hours.repeat(263))
        or not np.array_equal(rows.zone, np.tile(np.arange(1, 264), len(hours)))
        or not rows.fold.eq(f"fold{k}").all()
        or not scores.n.eq(len(rows)).all()
        or not (pd.to_datetime(scores.train_end) < pd.Timestamp(start)).all()
        or scores.candidate.duplicated().any()
        or not np.allclose(rows.y, np.log1p(rows.pickups), rtol=0, atol=1e-8)
    ):
        raise ValueError(f"Unaligned forecasts or split in fold {k}")
    y, counts = rows.y.to_numpy(), rows.pickups.to_numpy()
    naive = rows.seasonal_naive.to_numpy()
    den = [np.abs(y - naive).mean(), np.abs(counts - np.rint(np.expm1(naive))).mean()]
    for row in scores.itertuples():
        p = rows[row.candidate].to_numpy()
        if not np.isfinite(p).all() or np.any(p < 0):
            raise ValueError("Invalid forecast")
        values = []
        for err, ref in zip((p - y, np.expm1(p) - counts), den):
            mae = np.abs(err).mean()
            values.extend([mae, np.sqrt(np.mean(err**2)), mae / ref])
        np.testing.assert_allclose(
            values, [getattr(row, c) for c in METRICS], rtol=1e-8
        )


def sensitivity(rows, names):
    """Post-hoc diagnostics only. Models stay fixed, no date removed from main scores."""
    out = []
    month = rows.hour.dt.month
    event = rows.hour.ge("2023-09-21") & rows.hour.lt("2023-09-25")
    lag_week = rows.hour.ge("2023-09-28") & rows.hour.lt("2023-10-02")
    windows = {
        "all": np.ones(len(rows), bool),
        "Sep21-24": event,
        "excluding_Sep21-24": ~event,
        "excluding_event_and_lag_week": ~(event | lag_week),
        "September": month == 9,
        "other_September": (month == 9) & ~event,
    }
    for label, mask in windows.items():
        eval_rows = rows.loc[mask]
        for name in names:
            log = eval_rows[name].to_numpy()
            err = to_pickups(log) - eval_rows.pickups.to_numpy()
            out.append(
                {
                    "window": label,
                    "candidate": name,
                    "n": len(log),
                    "mae_log": np.abs(log - eval_rows.y.to_numpy()).mean(),
                    "mae_pickups": np.abs(err).mean(),
                    "rmse_pickups": np.sqrt((err**2).mean()),
                }
            )
    return pd.DataFrame(out)


def summarize(root):
    stages = ["paired", "full", "scaling"]
    records = {}
    metadata = [json.loads((root / s / "manifest.json").read_text()) for s in stages]
    for field in ["seed", "specs", "source_sha256"]:
        if any(m[field] != metadata[0][field] for m in metadata):
            raise ValueError("Incompatible runs")
    for s in stages:
        df = pd.read_csv(root / s / "metrics.csv")
        df["stage"] = s
        records[s] = df
    combined = pd.concat(list(records.values()), ignore_index=True)
    main = combined[combined.stage != "scaling"].copy()
    summary = (
        main.groupby(["candidate", "model", "features"], as_index=False)
        .agg(
            **{c: (c, "mean") for c in METRICS},
            folds=("fold", "nunique"),
            n=("n", "sum"),
            mae_log_sd=("mae_log", "std"),
            train_n_min=("train_n", "min"),
            train_n_max=("train_n", "max"),
            mean_fit_s=("fit_s", "mean"),
            mean_predict_s=("predict_s", "mean"),
            peak_rss_mib=("rss_mib", "max"),
        )
        .sort_values("mae_log")
    )
    if not (summary.folds.eq(5).all() and summary.n.eq(965473).all()):
        raise ValueError("Incomplete experiment")
    frames = []
    for k in range(1, 6):
        rows = None
        for stage in stages:
            tasks = list(schedule(stage, k))
            if not tasks:
                continue
            frame = pd.read_parquet(root / stage / f"fold{k}.parquet")
            part = records[stage].loc[records[stage].fold.eq(f"fold{k}")]
            expected = {
                f"{spec}_{fs}_{size or 'full'}"
                for fs, size, specs in tasks
                for spec in specs
            }
            if stage == "paired":
                expected.update(["seasonal_naive", "historical_mean"])
            if set(part.candidate) != expected:
                raise ValueError(f"Incorrect {stage} candidate list")
            audit_fold(frame, part, k)
            if rows is None:
                rows = frame
            else:
                pd.testing.assert_frame_equal(rows[KEYS], frame[KEYS])
                if stage == "full":
                    for col in part.candidate:
                        rows[col] = frame[col]
        frames.append(rows)
    joined = pd.concat(frames, ignore_index=True)
    names = summary.candidate.tolist()
    groups = grouped_scores(joined, names)
    diagnostic = sensitivity(joined, names)
    scale = combined.loc[
        combined.fold.eq("fold1")
        & combined.features.eq("yellow_only")
        & combined.candidate.str.startswith(("rf_a_", "xgb_b_"))
    ].copy()
    scale = scale.sort_values(["model", "train_n"])
    # Use one named column per model in the validation export, as in the team runner.
    selected = summary.loc[summary.model.isin(["rf", "xgb"])].drop_duplicates("model")
    selected_map = selected.set_index("model").candidate.to_dict()
    out = joined[KEYS].copy()
    out.insert(0, "service", "yellow")
    out["forecast_origin"] = out.hour
    for key, name in selected_map.items():
        out[key] = joined[name]
    for key in ["seasonal_naive", "historical_mean", "rf", "xgb"]:
        out[key + "_pickups"] = to_pickups(out[key])
    out.to_parquet(
        root / "predictions_validation.parquet", index=False, compression="zstd"
    )
    daily = out.groupby(out.hour.dt.date)[
        [
            "pickups",
            "xgb_pickups",
            "rf_pickups",
            "seasonal_naive_pickups",
            "historical_mean_pickups",
        ]
    ].sum()
    daily.index.name = "date"
    daily.to_csv(root / "daily_totals.csv")
    for name, frame in {
        "summary": summary,
        "by_fold": main,
        "selected": selected,
        "scaling_july": scale,
        "subgroups": groups,
        "sensitivity": diagnostic,
    }.items():
        frame.to_csv(root / (name + ".csv"), index=False)
    print(
        summary[
            ["candidate", "mae_log", "mae_pickups", "rmse_pickups", "mase_pickups"]
        ].to_string(index=False)
    )
    print("Verified", len(out), "unique rows.", selected_map)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/section3"))
    summarize(parser.parse_args().out)
