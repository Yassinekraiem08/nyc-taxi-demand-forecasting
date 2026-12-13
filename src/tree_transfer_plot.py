"""Plot the effect of adding a second service's history to each XGBoost forecast."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .tree_plots import INK, MUTED, RULE, RUST, TEAL

MONTHS = ["July", "August", "September", "October", "November"]


def monthly_effects(folds, summary):
    """Check matched samples and the five reported monthly MAEs in pickup units."""
    pair = folds[folds.target == summary.name].pivot(
        index="fold", columns="scope", values=["n", "train_n", "mae_pickups"]
    )
    if (
        pair.index.tolist() != [f"fold{k}" for k in range(1, 6)]
        or pair.isna().any().any()
        or not pair.n.own.equals(pair.n.both)
        or not pair.train_n.own.equals(pair.train_n.both)
        or pair.n.own.sum() != summary.n
    ):
        raise ValueError("Expected five complete pairs of 2023 validation scores")
    errors = pair.mae_pickups
    delta = errors.both - errors.own
    np.testing.assert_allclose(
        [errors.own.mean(), errors.both.mean(), delta.mean()],
        [summary.own_mae, summary.both_mae, summary.delta],
        rtol=1e-8,
        atol=1e-12,
    )
    return delta.to_numpy()


def panel(fig, x, title, summary, deltas, extent):
    fig.text(x, 0.77, title, size=14, color=INK, weight="bold")
    fig.text(
        x,
        0.712,
        f"Own history   {summary.own_mae:.4f}      Both services   {summary.both_mae:.4f}",
        size=11,
        color=MUTED,
    )
    fig.text(
        x,
        0.647,
        f"{summary.delta:+.4f}",
        color=TEAL if summary.delta < 0 else RUST,
        size=18,
        weight="bold",
    )
    fig.text(x + 0.108, 0.65, "change in five-month MAE", color=INK, size=11)
    ax = fig.add_axes([x + 0.093, 0.215, 0.35, 0.395])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=10)
    ax.set_xlim(*extent)
    ax.set_ylim(5.95, -0.5)
    ax.set_yticks([0, 1, 2, 3, 4, 5.4], [*MONTHS, "Mean"], color=INK)
    ax.set_xticks([-0.2, -0.1, 0, 0.1], ["−0.2", "−0.1", "0", "+0.1"])
    ax.axvline(0, color=MUTED, lw=1)
    ax.axhline(4.69, color=RULE, lw=0.9)
    for y, change in enumerate(deltas):
        color = TEAL if change < 0 else RUST
        ax.barh(y, change, height=0.52, color=color)
        ax.annotate(
            f"{change:+.4f}",
            (change, y),
            va="center",
            xytext=(-5 if change < 0 else 5, 0),
            textcoords="offset points",
            ha="right" if change < 0 else "left",
            color=color,
            size=10.5,
        )
    lo, hi = summary.week_bootstrap_low, summary.week_bootstrap_high
    ax.hlines(5.4, lo, hi, color=INK, lw=2)
    ax.vlines([lo, hi], 5.25, 5.55, color=INK, lw=1.4)
    ax.scatter(summary.delta, 5.4, color=INK, marker="D", s=43, zorder=4)
    fig.text(
        x,
        0.125,
        f"95% interval for the mean change     [{lo:+.4f}, {hi:+.4f}]",
        size=10.5,
        color=INK,
    )


def plot(results, out):
    folds = pd.read_csv(results / "cross_by_fold.csv")
    scores = pd.read_csv(results / "cross_summary.csv")
    scores = scores[scores.scale == "pickups"].set_index(
        "target", verify_integrity=True
    )
    deltas = {t: monthly_effects(folds, scores.loc[t]) for t in ("yellow", "fhvhv")}
    # Both plots share a scale, with space for the signed labels on either side.
    all_changes = np.concatenate(
        [*deltas.values(), scores.week_bootstrap_low, scores.week_bootstrap_high]
    )
    extent = (min(-0.2, all_changes.min()) - 0.105, max(0.1, all_changes.max()) + 0.105)
    fig = Figure(figsize=(13, 7.3), facecolor="white")
    fig.text(
        0.04,
        0.925,
        "How much does the other service’s history help?",
        color=INK,
        size=19,
        weight="bold",
    )
    fig.text(
        0.96,
        0.931,
        "JUL–NOV 2023   /   VALIDATION",
        color=TEAL,
        size=10.5,
        weight="bold",
        ha="right",
    )
    fig.text(
        0.04,
        0.861,
        "Change in mean absolute error (MAE) per zone-hour, in pickups. Negative values mean smaller forecast errors.",
        color=MUTED,
        size=11.5,
    )
    panel(
        fig,
        0.04,
        "Forecasting yellow taxi pickups",
        scores.loc["yellow"],
        deltas["yellow"],
        extent,
    )
    panel(
        fig,
        0.53,
        "Forecasting high-volume FHV pickups",
        scores.loc["fhvhv"],
        deltas["fhvhv"],
        extent,
    )
    fig.text(
        0.04,
        0.062,
        "Each month has equal weight. Diamonds show the mean change. Lines show descriptive 95% paired weekly bootstrap intervals.",
        color=MUTED,
        size=10,
    )
    fig.text(
        0.04,
        0.028,
        "XGBoost forecasts cover the same 965,473 zone-hours for each target. FHV means for-hire vehicle.",
        color=MUTED,
        size=10,
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(out, dpi=155)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/study"))
    parser.add_argument("--out", type=Path, default=Path("docs/section3-transfer.png"))
    args = parser.parse_args()
    plot(args.results, args.out)
