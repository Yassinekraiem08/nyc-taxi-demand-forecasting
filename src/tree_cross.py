"""Pair forecasts on every zone-hour before measuring transfer between services."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .tree_reverse import BOTH, OWN
from .tree_summary import METRICS, audit_fold
from .tree_traffic import TRAIN_SHA
from .trees import SEED, SPECS

YELLOW = "xgb_b_yellow_only_full"
MIX = "xgb_b_yellow_fhvhv_full"


def daily(rows, own, both):
    """Keep all zones and hours together when measuring day-to-day variability."""
    y = rows.y.to_numpy()
    n = rows.pickups.to_numpy()
    frame = pd.DataFrame({"date": rows.hour.dt.normalize(), "rows": 1})
    for scope, name in [("own", own), ("both", both)]:
        pred = rows[name].to_numpy()
        frame[scope + "_log"] = np.abs(pred - y)
        frame[scope + "_pickups"] = np.abs(np.expm1(pred) - n)
    return frame.groupby("date").sum()


def paired_stats(days, scale, seed=SEED, draws=10000):
    """Equal-month score changes, with a descriptive paired week-block bootstrap."""
    rng = np.random.default_rng(seed)
    stats = []
    boot = np.zeros(draws)
    for _, part in days.groupby(days.index.month):
        if (part.index.to_series().diff().dropna() != pd.Timedelta(days=1)).any():
            raise ValueError("Days must be consecutive within a month")
        a, b, w = [
            part[key].to_numpy() for key in ["own_" + scale, "both_" + scale, "rows"]
        ]
        n = len(part)
        stats.append((a.sum() / w.sum(), b.sum() / w.sum()))
        starts = rng.integers(n, size=(draws, (n + 6) // 7))
        idx = ((starts[:, :, None] + np.arange(7)) % n).reshape(draws, -1)[:, :n]
        boot += (b - a)[idx].sum(axis=1) / w[idx].sum(axis=1)
    if len(stats) != 5:
        raise ValueError("Require five validation months")
    own, both = np.array(stats).T
    differences = both - own
    low, high = np.quantile(boot / 5, [0.025, 0.975])
    excluded = days.index.to_series().between(
        "2023-09-21", "2023-09-24"
    ) | days.index.to_series().between("2023-09-28", "2023-10-01")
    filtered = days.loc[~excluded]
    month = filtered.groupby(filtered.index.month).sum()
    return {
        "scale": scale,
        "n": int(days.rows.sum()),
        "own_mae": own.mean(),
        "both_mae": both.mean(),
        "delta": differences.mean(),
        "improvement_pct": 100 * (1 - both.mean() / own.mean()),
        "months_improved": int((differences < 0).sum()),
        "week_bootstrap_low": low,
        "week_bootstrap_high": high,
        "delta_without_september": np.delete(differences, 2).mean(),
        "delta_without_drop_and_lag_week": (
            (month["both_" + scale] - month["own_" + scale]) / month.rows
        ).mean(),
    }


def compare(original, reverse, output):
    """Read the full-window yellow and FHV runs, using separate labels and baselines."""
    specs = [
        json.loads((root / "manifest.json").read_text())
        for root in [original / "full", reverse]
    ]
    if not (
        all(
            meta["source_sha256"] == TRAIN_SHA and meta["seed"] == SEED
            for meta in specs
        )
        and specs[0]["specs"]["xgb_b"] == specs[1]["settings"] == SPECS["xgb_b"]
        and specs[0]["inputs"][BOTH] == specs[1]["features"][BOTH]
        and specs[1]["target"] == "fhvhv"
    ):
        raise ValueError("Incompatible input settings")
    summary = []
    pieces = []
    daily_tables = []
    for target, root, own, both in [
        ("yellow", original / "full", YELLOW, MIX),
        ("fhvhv", reverse, OWN, BOTH),
    ]:
        scores = pd.read_csv(root / "metrics.csv")
        scores = scores[scores.candidate.isin([own, both])].copy()
        if len(scores) != 10 or scores.duplicated(["fold", "candidate"]).any():
            raise ValueError("Expected two candidates for each of five months")
        scores["target"] = target
        scores["scope"] = np.where(scores.candidate == own, "own", "both")
        columns = [
            "target",
            "scope",
            "fold",
            "train_n",
            "n",
            "n_features",
            *METRICS,
            "fit_s",
            "predict_s",
        ]
        pieces.append(scores[columns])
        days = []
        for k in range(1, 6):
            part = scores[scores.fold == f"fold{k}"]
            rows = pd.read_parquet(root / f"fold{k}.parquet")
            audit_fold(rows, part, k)
            if not (
                len(part) == 2
                and part.train_n.nunique() == 1
                and set(part.n_features) == {38, 53}
            ):
                raise ValueError("Mismatched training windows or scopes")
            days.append(daily(rows, own, both))
        d = pd.concat(days).sort_index()
        if not (
            np.array_equal(d.index, pd.date_range("2023-07-01", "2023-11-30"))
            and d.rows.sum() == 965473
        ):
            raise ValueError("Incomplete daily coverage")
        daily_tables.append(d.assign(target=target))
        for scale in ["pickups", "log"]:
            stats = paired_stats(d, scale)
            for scope in ("own", "both"):
                np.testing.assert_allclose(
                    stats[scope + "_mae"],
                    scores.loc[scores.scope == scope, "mae_" + scale].mean(),
                    rtol=1e-8,
                )
            summary.append({"target": target, **stats})
    by_fold = pd.concat(pieces, ignore_index=True)
    if not by_fold.groupby("fold").train_n.nunique().eq(1).all():
        raise ValueError("Mismatched full windows across services")
    output.mkdir(parents=True, exist_ok=True)
    by_fold.to_csv(output / "cross_by_fold.csv", index=False)
    pd.concat(daily_tables).to_csv(output / "cross_daily.csv")
    pd.DataFrame(summary).to_csv(output / "cross_summary.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--original", type=Path, required=True)
    ap.add_argument("--reverse", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    compare(args.original, args.reverse, args.out)
