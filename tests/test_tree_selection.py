"""Selection rules must never use 2024, pooled counts or pickup-scale ranking."""

import pandas as pd
import pytest

from src.tree_selection import select
from src.tree_summary import METRICS


def scores():
    rows = []
    for spec, err in [("xgb_a", 0.25), ("xgb_b", 0.22), ("rf_a", 0.20), ("rf_b", 0.22)]:
        for k, n in enumerate([195672, 195672, 189360, 195672, 189097], 1):
            vals = {c: 1 - err for c in METRICS}
            vals.update(
                mae_log=err,
                validation_start=f"2023-{6 + k:02d}-01",
                validation_end=f"2023-{6 + k:02d}-28",
                train_end=f"2023-{5 + k:02d}-28",
                model=spec.split("_")[0],
                candidate=f"{spec}_yellow_only_100000",
                features="yellow_only",
                train_n=100000,
                fold=f"fold{k}",
                n=n,
            )
            rows.append(vals)
    return pd.DataFrame(rows)


def test_validation_only_ranking():
    s = scores()
    models = select(s)
    assert models["rf"]["spec"] == "rf_a"
    assert models["xgb"]["spec"] == "xgb_b"
    assert models["rf"]["sample_size"] == 100000
    assert "mph_roll_3_yellow" in models["rf"]["feature_inputs"]
    assert "target_yellow" not in models["rf"]["feature_inputs"]
    with pytest.raises(ValueError, match="Incomplete"):
        select(s.iloc[1:])
    with pytest.raises(ValueError, match="Repeated"):
        select(pd.concat([s, s]))
    with pytest.raises(ValueError, match="2023"):
        select(s.assign(validation_start="2024-01-01"))
