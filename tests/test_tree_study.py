"""Independently check the published study tables and validation-only export."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.tree_confirm import select_challenger
from src.tree_cross import paired_stats
from src.tree_handoff import COUNTS, KEYS, check_grid
from src.tree_refine import summarize
from src.tree_run import digest
from src.tree_sweep import candidates
from src.tree_traffic import TRAIN_SHA

ROOT = Path(__file__).resolve().parents[1] / "results"
STUDY = ROOT / "study"


def test_both_directions_match_reported_months_and_resampling():
    monthly = pd.read_csv(STUDY / "cross_by_fold.csv")
    daily = pd.read_csv(
        STUDY / "cross_daily.csv", index_col="date", parse_dates=["date"]
    )
    report = pd.read_csv(STUDY / "cross_summary.csv").set_index(["target", "scale"])
    assert set(monthly.target) == {"yellow", "fhvhv"} and len(monthly) == 20
    for target in ["fhvhv", "yellow"]:
        days = daily[daily.target == target]
        assert np.array_equal(days.index, pd.date_range("2023-07-01", "2023-11-30"))
        for scale in ["log", "pickups"]:
            part = monthly[monthly.target == target]
            p = part.pivot(index="fold", columns="scope", values="mae_" + scale)
            assert len(p) == 5
            record = report.loc[(target, scale)]
            np.testing.assert_allclose(
                [p.own.mean(), p.both.mean(), (p.both - p.own).mean()],
                record[["own_mae", "both_mae", "delta"]].to_numpy(dtype=float),
            )
            recomputed = paired_stats(days, scale)
            for key in record.index:
                np.testing.assert_allclose(record[key], recomputed[key], atol=1e-11)


def test_confirmed_settings_and_predictions():
    screen = pd.read_csv(STUDY / "screen_folds.csv")
    finalists = pd.read_csv(STUDY / "budget_folds.csv")
    summary = summarize(finalists)
    report = json.loads((STUDY / "recommended.json").read_text())
    assert report["train_sha256"] == TRAIN_SHA and report["target"] == "yellow"
    assert set(report["models"]) == {"rf", "xgb"}
    assert report["full_comparison"] == select_challenger(screen)
    for filename, sha in report["files"].items():
        assert sha == digest(STUDY / filename)
    y = pd.read_parquet(
        ROOT / "predictions_validation.parquet",
        columns=["zone", "hour", "fold", "pickups"],
    )
    pred = pd.read_parquet(STUDY / "demand_validation.parquet")
    check_grid(pred)
    assert list(pred) == KEYS + COUNTS
    for key in ["zone", "hour", "fold"]:
        np.testing.assert_array_equal(y[key].to_numpy(), pred[key].to_numpy())
    for family, model in report["models"].items():
        tag = model["candidate"]
        assert model["settings"] == candidates()[tag]["settings"]
        assert tag == summary[summary.model == family].iloc[0].candidate
        subset = finalists[finalists.candidate == tag].set_index("fold")
        assert (
            (subset.train_n == 100000).all()
            if family == "rf"
            else (subset.train_n > 1000000).all()
        )
        for fold, idx in y.groupby("fold").indices.items():
            forecast = pred[family + "_pickups"].to_numpy(dtype=float)[idx]
            actual = y.pickups.to_numpy(dtype=float)[idx]
            assert np.isfinite(forecast).all() and (forecast >= 0).all()
            row = subset.loc[fold]
            for err, scale in [
                (forecast - actual, "pickups"),
                (np.log1p(forecast) - np.log1p(actual), "log"),
            ]:
                np.testing.assert_allclose(
                    [np.abs(err).mean(), np.sqrt((err**2).mean())],
                    [row["mae_" + scale], row["rmse_" + scale]],
                    atol=1e-6,
                )
