"""Reject invalid forecast handoffs even when their headline score looks plausible."""

import numpy as np
import pandas as pd
import pytest

from src.evaluate import score
from src.tree_summary import audit_fold


def test_reconcile_oof_counts_alignment_and_numerics():
    dates = pd.date_range("2023-07-01", "2023-08-01", inclusive="left", freq="h")
    rows = pd.DataFrame(
        {
            "zone": np.tile(np.arange(1, 264), len(dates)),
            "hour": dates.repeat(263),
            "pickups": 3,
            "fold": "fold1",
            "y": np.log1p(3),
            "lag_168_yellow": 1,
            "seasonal_naive": np.log1p(1),
            "xgb": np.log1p(2),
        }
    )
    metrics = pd.DataFrame(
        [
            {
                "candidate": "xgb",
                "train_end": "2023-06-30 23:00",
                **score(rows, rows.xgb.to_numpy()),
            }
        ]
    )
    audit_fold(rows, metrics, 1)
    with pytest.raises(AssertionError):
        audit_fold(rows, metrics.assign(mae_log=0), 1)
    with pytest.raises(ValueError):
        audit_fold(rows, metrics.assign(train_end="2023-07-01"), 1)
    rows.at[0, "zone"] = 2
    with pytest.raises(ValueError):
        audit_fold(rows, metrics, 1)
