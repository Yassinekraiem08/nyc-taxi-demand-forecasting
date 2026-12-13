"""Plot the saved 2024 hourly errors and retrospective busy-hour bias."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .tree_plots import GRAY, INK, MUTED, RULE, RUST, TEAL


def draw(source, out):
    rows = pd.read_csv(source)
    hour = rows[rows.dimension == "hour"].pivot(
        index="group", columns="model", values="mae_pickups"
    )
    hour.index = hour.index.astype(int)
    hour = hour.sort_index()
    if hour.index.tolist() != list(range(24)):
        raise ValueError("Missing hour of day")
    busy = rows[rows.dimension == "busy"].pivot(
        index="model", columns="group", values="bias_pickups"
    )
    busy = busy.loc[["xgb", "rf", "lasso", "seasonal_naive"], ["normal", "busy"]]
    fig = Figure(figsize=(13, 5.7), facecolor="white")
    fig.text(
        0.04,
        0.904,
        "Where do the forecasts fall short?",
        color=INK,
        weight="bold",
        size=20,
    )
    fig.text(
        0.04,
        0.825,
        "Yellow taxis, 2024   /   Errors are in pickups per zone-hour. Negative bias means demand exceeded the forecast.",
        color=MUTED,
        size=11.5,
    )
    left = fig.add_axes([0.073, 0.22, 0.415, 0.45])
    right = fig.add_axes([0.688, 0.22, 0.258, 0.45])
    for ax, title in [
        (left, "Absolute error by local hour"),
        (right, "Average forecast minus actual"),
    ]:
        ax.set_title(title, loc="left", color=INK, weight="bold", size=12, pad=34)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=MUTED, length=0, pad=7, labelsize=10)
        ax.set_axisbelow(True)
    left.grid(axis="y", color=RULE, lw=0.85)
    for model, label, color in [
        ("xgb", "XGBoost", TEAL),
        ("rf", "Random Forest", INK),
        ("seasonal_naive", "Last week", GRAY),
    ]:
        left.plot(hour.index, hour[model], color=color, linewidth=2.3, label=label)
    left.set(xticks=[0, 4, 8, 12, 16, 20, 23], xlim=(0, 23), ylim=(0, None))
    left.legend(
        frameon=False,
        ncol=3,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.01),
        fontsize=9.5,
        borderaxespad=0,
        labelcolor=INK,
    )
    right.axvline(0, color=INK, lw=0.8)
    yy = np.arange(4)
    right.set(
        ylim=(3.55, -0.55),
        yticks=yy,
        yticklabels=["XGBoost", "Random Forest", "Lasso", "Last week"],
        xlim=(-3.4, 1.12),
        xticks=[-3, -2, -1, 0, 1],
    )
    right.grid(axis="x", color=RULE, lw=0.85)
    for offset, col, label, color in [
        (-0.157, "normal", "Other hours", GRAY),
        (0.157, "busy", "Busy hours", RUST),
    ]:
        bars = right.barh(
            yy + offset, busy[col], height=0.235, color=color, label=label
        )
        right.bar_label(bars, fmt="%.2f", padding=4, color=INK, fontsize=9.5)
    right.legend(
        frameon=False,
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(-0.04, 1.01),
        fontsize=9.5,
        borderaxespad=0,
        labelcolor=INK,
    )
    fig.text(
        0.04,
        0.067,
        "Busy hours had at least 7,656 citywide pickups, above the 2023 95th percentile. Actual demand was used only for this breakdown.",
        color=MUTED,
        size=10.5,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=155)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    draw(args.input, args.out)
