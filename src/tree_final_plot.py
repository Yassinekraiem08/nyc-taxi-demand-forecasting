"""Compare yellow taxi forecast errors within validation and held-out periods."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .tree_plots import GRAY, INK, MUTED, RULE, TEAL

LABELS = {
    "xgb": "XGBoost",
    "rf": "Random Forest",
    "linear": "Linear regression",
    "lasso": "Lasso",
    "historical_mean": "Historical mean",
    "seasonal_naive": "Same hour last week",
}
METRICS = ["mae_pickups", "mae_log"]


def read_pairs(source):
    """Require one finite, nonnegative MAE per model, period and scale."""
    scores = pd.read_csv(source, usecols=["model", "period", *METRICS])
    if (
        scores.empty
        or not scores.model.isin(LABELS).all()
        or not scores.period.isin(["validation", "test"]).all()
        or scores.duplicated(["model", "period"]).any()
        or not scores.groupby("model").size().eq(2).all()
    ):
        raise ValueError("Expected one validation and one test row per model")
    values = scores[METRICS].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Both MAEs must be finite and nonnegative")
    pairs = scores.pivot(index="model", columns="period", values=METRICS)
    return pairs.loc[[name for name in LABELS if name in pairs.index]]


def draw(source, out):
    pairs = read_pairs(source)
    n = len(pairs)
    height = 2.65 + 0.72 * n
    fig = Figure(figsize=(13, height), facecolor="white")

    def heading(left, top, label, size, color=INK, weight="normal"):
        fig.text(
            left,
            1 - top / height,
            label,
            color=color,
            size=size,
            weight=weight,
            va="center",
        )

    heading(0.04, 0.38, "Next-hour yellow taxi forecasts", 21, INK, "bold")
    heading(
        0.04, 0.83, "Mean absolute error per zone-hour. Lower is better.", 12, MUTED
    )
    for x, color, label in [
        (0.04, GRAY, "Validation   /   Jul–Nov 2023, equal weight per month"),
        (0.54, TEAL, "Test   /   Jan–Dec 2024, pooled eligible zone-hours"),
    ]:
        fig.add_artist(
            Rectangle(
                (x, 1 - 1.32 / height),
                0.017,
                0.14 / height,
                transform=fig.transFigure,
                facecolor=color,
            )
        )
        heading(x + 0.026, 1.25, label, 11)

    heading(0.04, 1.78, "Model", 12, INK, "bold")
    for i, name in enumerate(pairs.index):
        heading(0.04, 2.36 + 0.72 * i, LABELS[name], 11)
    for left, key, title, digits in [
        (0.225, "mae_pickups", "MAE in pickups", 3),
        (0.61, "mae_log", "MAE in log(1 + pickups)", 5),
    ]:
        heading(left, 1.78, title, 12, INK, "bold")
        ax = fig.add_axes([left, 0.65 / height, 0.35, 0.72 * n / height])
        ax.set_axis_off()
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_xlim(0, 1.29 * (pairs[key].max().max() or 1))
        ax.axvline(0, color=RULE, lw=1.5)
        for period, offset, color, ink in [
            ("validation", -0.16, GRAY, MUTED),
            ("test", 0.16, TEAL, TEAL),
        ]:
            bars = ax.barh(
                np.arange(n) + offset, pairs[key, period], height=0.245, color=color
            )
            ax.bar_label(bars, fmt=f"%.{digits}f", padding=6, color=ink, size=10.5)
    heading(
        0.04,
        height - 0.29,
        "Compare models within each period. The two periods cover different dates and weight the observations differently.",
        10.5,
        MUTED,
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(out, dpi=155)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    draw(args.input, args.out)
