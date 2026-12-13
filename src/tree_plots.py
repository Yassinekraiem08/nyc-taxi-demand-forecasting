"""Render the Section 3 validation comparison from the checked CSVs."""

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, RULE = "#142F43", "#435D72", "#D9E3E9"
TEAL, RUST, GRAY = "#00746E", "#AE4C19", "#869BAE"


def main():
    folder = ROOT / "results" / "section3"
    scores = pd.read_csv(folder / "model_comparison.csv").set_index("candidate")
    selected = pd.read_csv(folder / "selected.csv").set_index("model").candidate
    groups = pd.read_csv(folder / "subgroups.csv")
    hourly = groups[(groups.dimension == "hour") & groups.model.isin(selected)].copy()
    hourly["group"] = hourly["group"].astype(int)
    errors = hourly.pivot(index="group", columns="model", values="mae_pickups")
    counts = hourly.pivot(index="group", columns="model", values="n")
    n = scores.n.iloc[0]
    if (
        not scores.n.eq(n).all()
        or errors.index.tolist() != list(range(24))
        or errors.isna().any().any()
        or not counts[selected.rf].equals(counts[selected.xgb])
        or counts[selected.rf].sum() != n
    ):
        raise ValueError("Inconsistent validation coverage across score tables")

    labels = {
        selected.xgb: "XGBoost",
        selected.rf: "Random Forest",
        "linear_regression_yellow_only": "Linear regression",
        "lasso_yellow_only": "Lasso",
        "historical_mean": "Historical mean",
        "seasonal_naive": "Same hour last week",
    }
    colors = {selected.xgb: TEAL, selected.rf: RUST}
    overall = scores.loc[list(labels), "mae_pickups"].sort_values()
    fig = Figure(figsize=(13, 6.2), facecolor="white")
    fig.text(
        0.04, 0.92, "Next-hour yellow taxi demand", color=INK, size=21, weight="bold"
    )
    fig.text(
        0.96,
        0.925,
        "JUL–NOV 2023   /   VALIDATION",
        color=TEAL,
        size=11,
        weight="bold",
        ha="right",
    )
    fig.text(
        0.04,
        0.855,
        f"Mean absolute error (MAE) in pickups per zone-hour   ·   {n:,} zone-hours   ·   Lower is better",
        color=MUTED,
        size=12,
    )
    for x, title, subtitle in [
        (
            0.04,
            "Comparison across models",
            "Each validation month receives equal weight.",
        ),
        (
            0.565,
            "Tree models by hour",
            "Errors are pooled by local hour across all five months.",
        ),
    ]:
        fig.text(x, 0.745, title, weight="bold", color=INK, size=14)
        fig.text(x, 0.696, subtitle, color=MUTED, size=10.5)

    left = fig.add_axes([0.195, 0.21, 0.315, 0.43])
    right = fig.add_axes([0.585, 0.21, 0.375, 0.43])
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=10, pad=8, colors=MUTED)
        ax.set_axisbelow(True)
    left.axvline(0, color=RULE, linewidth=1)
    left.set_xlim(0, overall.max() * 1.19)
    left.set_yticks(range(len(overall)), [labels[m] for m in overall.index], color=INK)
    left.set_ylim(len(overall) - 0.5, -0.5)
    for i, (model, value) in enumerate(overall.items()):
        left.barh(i, value, color=colors.get(model, GRAY), height=0.56)
        left.text(value + 0.09, i, f"{value:.3f}", color=INK, va="center", size=10.5)
    left.set_xlabel("MAE in pickups", color=MUTED, labelpad=9)

    right.grid(axis="y", color=RULE, linewidth=0.8)
    for model, style in [(selected.rf, "s--"), (selected.xgb, "o-")]:
        right.plot(
            errors.index,
            errors[model],
            style,
            color=colors[model],
            markersize=4.5,
            linewidth=2,
            label=labels[model],
        )
    right.set_xlim(-0.3, 23.3)
    right.set_ylim(0, errors.max().max() * 1.13)
    right.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ticks = [0, 4, 8, 12, 16, 20, 23]
    right.set_xticks(ticks, [f"{h:02d}" for h in ticks])
    right.set_xlabel("Hour of day in New York", color=MUTED, labelpad=9)
    right.legend(loc="upper left", frameon=False, labelcolor=INK, fontsize=10.5)
    fig.text(
        0.04,
        0.045,
        "Model settings were selected on mean log MAE. Both panels show errors in pickup counts.",
        color=MUTED,
        size=10.5,
    )
    path = ROOT / "docs" / "section3-comparison.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=155)


if __name__ == "__main__":
    main()
