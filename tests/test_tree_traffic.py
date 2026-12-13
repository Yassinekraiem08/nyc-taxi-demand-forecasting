"""Regression tests for Stephen's completed-trip panels."""

import numpy as np
import pandas as pd
import pytest

from src.tree_traffic import build_pair, read_revision, traffic_columns
from src.trees import inputs


def tiny():
    data = {c: np.arange(6, dtype=np.float32) for c in inputs("combined")}
    for c in traffic_columns("combined"):
        data[c] = np.array([3, np.nan, 7, 9, np.nan, 9999], dtype=np.float32)
    return pd.DataFrame(data).assign(zone=1, borough="Queens", y=0, pickups=0)


@pytest.mark.parametrize(
    ("scope", "services"),
    [
        ("yellow_only", ["yellow"]),
        ("yellow_fhvhv", ["yellow", "fhvhv"]),
        ("combined", ["yellow", "green", "fhvhv", "total"]),
    ],
)
def test_scope_and_imputation(scope, services):
    cols = traffic_columns(scope)
    assert cols == [f"{c}_roll_3_{s}" for s in services for c in ("minutes", "mph")]
    data = tiny()
    n = len(cols)
    x, v = build_pair(data[:4], data[4:], scope, forest=True)
    assert np.isfinite(x).all() and np.isfinite(v).all()
    np.testing.assert_array_equal(v[0, -2 * n : -n], np.repeat(7, n))
    np.testing.assert_array_equal(v[:, -n:], np.array([[1] * n, [0] * n]))
    x2, v2 = build_pair(data[:4], data[4:], scope, forest=False)
    assert x.shape[1] == x2.shape[1] + n
    assert np.isnan(v2[0, -n:]).all()
    assert (v2[1, -n:] == 9999).all()
    changed = data[4:].assign(y=100, pickups=200, target_yellow=300, busy=True)
    if scope != "combined":
        changed["minutes_roll_3_green"] = 1000
    np.testing.assert_array_equal(build_pair(data[:4], changed, scope, True)[1], v)


def test_wrong_revision_fails(tmp_path):
    path = tmp_path / "panel_2023-01_2023-12.parquet"
    path.write_bytes(b"stale")
    with pytest.raises(ValueError, match="verified"):
        read_revision(path)
    with pytest.raises(ValueError, match="2023"):
        read_revision(tmp_path / "panel_2024-01_2024-12.parquet")
