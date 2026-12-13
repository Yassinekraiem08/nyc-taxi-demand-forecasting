"""Check the test release against the shared repository without rerunning the trees."""

import json

import numpy as np
import pandas as pd
import pytest

from src.tree_final import BASE, HANDOFF, MODELS, RESULTS, TREES, align, file_hashes
from src.tree_holdout import LOCK, LOCK_SHA, ROOT, check_hours, frozen
from src.tree_run import digest

FINAL = RESULTS / "final"


def test_frozen_choice_and_release():
    cfg = frozen()
    plan = json.loads((FINAL / "manifest.json").read_text())
    assert plan["config_sha256"] == LOCK_SHA
    assert plan["runner_sha256"] == digest(ROOT / "src/tree_holdout.py")
    assert plan["score_code_sha256"] == digest(ROOT / "src/tree_final.py")
    assert plan["files"] == file_hashes(FINAL)
    assert plan["eligible"] == cfg["test_rows"] == 2309666
    assert plan["excluded"] == 526
    assert {r["model"]: r["train_n"] for r in plan["fits"]} == {
        "rf": 100000,
        "xgb": 2303880,
    }
    budget = pd.read_csv(RESULTS / "study/budget_folds.csv")
    for family, spec in cfg["models"].items():
        rows = budget[budget.model == family]
        assert rows.groupby("candidate").fold.nunique().eq(5).all()
        assert rows.groupby("candidate").mae_log.mean().idxmin() == spec["candidate"]


def test_reject_modified_lock(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(LOCK.read_text().replace('"max_depth": 14', '"max_depth": 19'))
    with pytest.raises(ValueError, match="configuration"):
        frozen(path)


def test_alignment_rejects_wrong_hour_or_counts():
    actual = pd.DataFrame(
        {
            "zone": [1],
            "hour": [0],
            "pickups": [4],
            "y": [np.log1p(4)],
            "lag_168_yellow": [4],
        }
    )
    base = actual.assign(**{m: np.log1p(4) for m in BASE})
    trees = actual.assign(rf=0.0, xgb=np.log1p(4))
    with pytest.raises(ValueError, match="hour"):
        align(actual, trees.assign(hour=1), base)
    with pytest.raises(ValueError, match="labels"):
        align(actual, trees, base.assign(pickups=5))
    with pytest.raises(ValueError, match="Invalid log"):
        align(actual, trees.assign(rf=np.inf), base)


def test_export_matches_published_section_two_rows_and_scores():
    forecasts = pd.read_parquet(FINAL / "demand_test")
    assert forecasts.columns.tolist() == HANDOFF
    assert forecasts.service.eq("yellow").all()
    assert forecasts.hour.equals(forecasts.forecast_origin)
    check_hours(forecasts)
    base = pd.read_parquet(RESULTS / "predictions_test.parquet")
    for key in ("zone", "hour"):
        np.testing.assert_array_equal(forecasts[key], base[key])
    comparison = pd.read_csv(FINAL / "comparison.csv")
    scores = comparison.loc[comparison.period == "test"].set_index("model")
    actual = base.pickups.to_numpy(dtype=float)
    naive = np.rint(np.expm1(base.seasonal_naive.to_numpy(dtype=float)))
    for model in TREES:
        count = forecasts[model + "_pickups"].to_numpy(dtype=float)
        assert np.isfinite(count).all() and (count >= 0).all()
        for scale, transform in (("log", np.log1p), ("pickups", np.asarray)):
            error = transform(count) - transform(actual)
            mae = np.abs(error).mean()
            ref = np.abs(transform(naive) - transform(actual)).mean()
            np.testing.assert_allclose(
                [mae, np.sqrt(np.mean(error**2)), mae / ref],
                scores.loc[
                    model, [f"{k}_{scale}" for k in ("mae", "rmse", "mase")]
                ].to_numpy(float),
                rtol=1e-6,
                atol=1e-7,
            )


def test_group_and_month_summaries_reconcile():
    comparison = pd.read_csv(FINAL / "comparison.csv")
    test = comparison[comparison.period == "test"].set_index("model")
    assert set(test.index) == set(MODELS)
    monthly = pd.read_csv(FINAL / "monthly.csv")
    groups = pd.read_csv(FINAL / "subgroups.csv")
    assert set(monthly.month) == set(range(1, 13))
    assert set(groups.dimension) == {"busy", "hour", "borough", "demand"}
    for part in [monthly, *(d for _, d in groups.groupby("dimension"))]:
        for m in MODELS:
            rows = part[part.model == m]
            assert rows.n.sum() == test.loc[m, "n"]
            for scale in ("log", "pickups"):
                col = f"mae_{scale}"
                np.testing.assert_allclose(
                    np.average(rows[col], weights=rows.n), test.loc[m, col], atol=1e-6
                )
