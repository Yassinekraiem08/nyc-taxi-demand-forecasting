import numpy as np
import pandas as pd
import pytest

from src.evaluate import score
from src.tree_groups import grouped_scores


def sample():
    return pd.DataFrame({
        "hour": pd.date_range("2023-07-01 21:00", periods=5, freq="h"),
        "borough": ["A", "A", "B", "B", "B"],
        "busy": [False, False, True, True, True],
        "pickups": [0, 9, 10, 49, 50],
        "seasonal_naive": np.log1p([1, 6, 10, 45, 50]),
        "forest": np.log1p([2, 11, 9, 40, 47]),
    }, index=[10, 20, 30, 40, 50])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_groups_partition_same_rows_and_match_shared_scorer(dtype):
    rows = sample()
    rows["seasonal_naive"] = rows["seasonal_naive"].astype(dtype)
    out = grouped_scores(rows, ["forest", "seasonal_naive"])
    assert out.groupby(["dimension", "model"]).n.sum().eq(len(rows)).all()
    tree = out[out.model == "forest"].set_index(["dimension", "group"])
    assert tree.loc["demand"].n.to_dict() == {"0": 1, "1-9": 1, "10-49": 2, "50+": 1}
    assert tree.loc["hour", "0"].n == 1
    assert tree.loc["borough", "A"].bias_pickups == pytest.approx(2)
    assert tree.loc["busy", "busy"].bias_pickups == pytest.approx(-13 / 3)
    rows["y"] = np.log1p(rows.pickups)
    rows["lag_168_yellow"] = [1, 6, 10, 45, 50]
    for name, subset in rows.groupby("borough"):
        expected = score(subset, subset.forest.to_numpy())
        for key, value in expected.items():
            assert tree.loc["borough", name][key] == pytest.approx(value)
    assert np.isnan(tree.loc["demand", "50+"].mase_pickups)
    assert np.isnan(tree.loc["demand", "50+"].mase_log)


def test_group_scoring_rejects_incomplete_comparisons():
    rows = sample()
    with pytest.raises(ValueError, match="seasonal_naive"):
        grouped_scores(rows, ["forest"])
    rows.loc[20, "forest"] = np.nan
    with pytest.raises(ValueError, match="forest"):
        grouped_scores(rows, ["forest", "seasonal_naive"])
