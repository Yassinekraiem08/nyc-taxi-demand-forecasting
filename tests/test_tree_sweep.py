"""One-at-a-time controls and restart behavior on a synthetic one-hour fold."""

import numpy as np
import pandas as pd
import pytest

from src import data, tree_summary, tree_sweep, trees
from src.tree_traffic import traffic_columns


def test_only_one_setting_changes_per_candidate():
    jobs = tree_sweep.candidates()
    for family, scope, count in [("xgb", "yellow_fhvhv", 10), ("rf", "combined", 5)]:
        base = trees.SPECS[f"{family}_b"]
        other = trees.SPECS[f"{family}_a"]
        tags = [name for name, job in jobs.items() if job["model"] == family]
        assert len(tags) == count and tags[0] == f"{family}_base"
        assert jobs[tags[0]]["settings"] == base
        for name in tags[1:]:
            job = jobs[name]
            key = job["parameter"]
            expected = 260 if name == "xgb_n_estimators_260" else other[key]
            assert job["features"] == scope and job["value"] == expected != base[key]
            assert job["settings"] == {**base, key: expected}


def test_sweep_rejects_holdout_and_unverified_inputs(tmp_path):
    with pytest.raises(ValueError, match="2023"):
        tree_sweep.run(tmp_path / "2024.parquet", tmp_path)
    stale = tmp_path / tree_sweep.TRAIN
    stale.write_bytes(b"not the corrected data")
    with pytest.raises(ValueError, match="verified"):
        tree_sweep.run(stale, tmp_path)


def test_resume_checks_manifest_and_rescores_forecasts(monkeypatch, tmp_path):
    # One training hour and one matching weekday/hour a week later.
    windows = [("2023-07-01", "2023-07-01 01:00")]
    for module in (data, trees, tree_summary, tree_sweep):
        monkeypatch.setattr(module, "FOLDS", windows)
    hours = pd.DatetimeIndex(["2023-06-24", "2023-07-01"]).repeat(263)
    zone = np.tile(np.arange(1, 264), 2)
    pickups = zone % 9 + (hours.month == 7) * 2
    frame = pd.DataFrame({key: np.ones(len(hours)) for key in trees.inputs("combined")})
    frame = frame.assign(
        hour=hours,
        zone=zone,
        borough="Queens",
        pickups=pickups,
        y=np.log1p(pickups),
        lag_168_yellow=zone % 9,
    )
    for key in traffic_columns("combined"):
        frame[key] = np.where(zone % 2 == 0, np.nan, 1.0)
    monkeypatch.setattr(tree_sweep, "read_revision", lambda _: frame)
    monkeypatch.setattr(tree_sweep, "SAMPLE", 100)
    tree_sweep.run(None, tmp_path, workers=1)
    metrics = tmp_path / "metrics.csv"
    saved = metrics.read_bytes()
    table = pd.read_csv(metrics)
    assert table.candidate.tolist() == list(tree_sweep.candidates())
    assert table.n.eq(263).all() and table.train_n.eq(100).all()
    assert table.groupby("model").n_features.first().to_dict() == {"xgb": 53, "rf": 91}

    def no_retrain(*args):
        pytest.fail("Resuming a verified fold should not invoke training")

    monkeypatch.setattr(tree_sweep, "train_fold", no_retrain)
    metrics.unlink()
    tree_sweep.run(None, tmp_path, workers=1)
    assert metrics.read_bytes() == saved
    with pytest.raises(ValueError, match="Configuration changed"):
        tree_sweep.run(None, tmp_path, workers=2)
    frame.loc[263, "pickups"] += 1
    with pytest.raises(AssertionError):
        tree_sweep.run(None, tmp_path, workers=1)
