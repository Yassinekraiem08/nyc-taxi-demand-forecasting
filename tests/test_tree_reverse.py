"""Guard the direction of the forecast, feature scope and experimental controls."""

import numpy as np
import pandas as pd
import pytest

from src.tree_confirm import select_challenger
from src.tree_reverse import BOTH, OWN, attach_target, matrices, run
from src.tree_summary import METRICS
from src.tree_sweep import candidates
from src.tree_traffic import traffic_columns
from src.trees import FOLDS, inputs


def frame():
    rows = pd.DataFrame(
        {
            col: np.arange(1.0, 7.0)
            for col in [*inputs("combined"), *traffic_columns("combined")]
        }
    )
    rows["zone"] = 3
    rows["hour"] = pd.date_range("2023-01-01", periods=6, freq="h")
    rows["borough"] = "Queens"
    rows["pickups"] = 1
    rows["y"] = np.log(2)
    return rows


def test_reverse_only_uses_known_history():
    a = frame()
    b = a.copy()
    for c in a.columns:
        if c.endswith(("_yellow", "_green", "_total")) or c in ("pickups", "y"):
            b[c] = 77
    own, _ = matrices(a, a, OWN)
    both, _ = matrices(a, a, BOTH)
    own_b, _ = matrices(b, b, OWN)
    both_b, _ = matrices(b, b, BOTH)
    assert own.shape == (6, 38) and both.shape == (6, 53)
    np.testing.assert_array_equal(own, own_b)
    assert (both != both_b).all(axis=0).sum() == 15
    c = a.assign(pickups=99, y=2.0, lag_1_total=500, mph_roll_3_green=0)
    np.testing.assert_array_equal(both, matrices(c, c, BOTH)[0])
    c["lag_1_fhvhv"] = 88
    assert not np.array_equal(own, matrices(c, c, OWN)[0])


def test_target_replacement_and_guard(tmp_path):
    data = frame()
    labels = data[["zone", "hour"]].assign(
        pickups_fhvhv=25, target_fhvhv=np.log1p(25.0)
    )
    replaced = attach_target(data, labels)
    assert replaced.pickups.eq(25).all() and replaced.y.eq(np.log1p(25.0)).all()
    with pytest.raises(ValueError, match="identical"):
        attach_target(data, labels.iloc[::-1])
    with pytest.raises(ValueError, match="outcome"):
        attach_target(data, labels.assign(target_fhvhv=0))
    with pytest.raises(ValueError, match="2023"):
        run(tmp_path / "2024.parquet", tmp_path, 1)


def fixture_scores():
    rows = []
    for name, spec in candidates().items():
        for k, (start, end) in enumerate(FOLDS, 1):
            rows.append(
                {
                    "fold": f"fold{k}",
                    "train_n": 100000,
                    "train_end": pd.Timestamp(start) - pd.Timedelta(hours=1),
                    "validation_start": pd.Timestamp(start),
                    "validation_end": pd.Timestamp(end) - pd.Timedelta(hours=1),
                    "n": [195672, 195672, 189360, 195672, 189097][k - 1],
                    "candidate": name,
                    **spec,
                    **dict.fromkeys(METRICS, 1.0),
                }
            )
    return pd.DataFrame(rows)


def test_only_complete_alternatives_and_log_scale():
    s = fixture_scores()
    s.loc[s.parameter == "base", "mae_log"] = 0.1
    s.loc[s.candidate == "xgb_max_depth_6", "mae_log"] = 0.4
    s.loc[s.candidate == "xgb_reg_lambda_1", "mae_pickups"] = 0.05
    assert select_challenger(s) == "xgb_max_depth_6"
    with pytest.raises(ValueError, match="Incomplete"):
        select_challenger(s.iloc[1:])
    with pytest.raises(ValueError, match="dates"):
        select_challenger(s.assign(validation_start="2024-01-01"))
    with pytest.raises(ValueError, match="budgets"):
        select_challenger(s.assign(train_n=5000))
