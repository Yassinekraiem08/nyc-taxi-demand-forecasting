"""Show the 100k one-factor study in log and count units, on separate scales."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .tree_plots import INK, MUTED, RUST, TEAL
from .tree_sweep import candidates
from .trees import SPECS

LABELS = {
    "n_estimators": "Trees",
    "max_depth": "Max depth",
    "learning_rate": "Learning rate",
    "min_child_weight": "Child weight",
    "subsample": "Row fraction",
    "colsample_bytree": "Column fraction",
    "reg_alpha": "L1 penalty",
    "reg_lambda": "L2 penalty",
    "min_samples_leaf": "Min. leaf size",
    "max_features": "Feature fraction",
}


def draw(source, path):
    df = pd.read_csv(source).set_index("candidate")
    grid = candidates()
    if set(df.index) != set(grid) or not df.n.eq(965473).all():
        raise ValueError("Expected all configurations over the five validation months")
    fig = Figure(figsize=(12.5, 8.6), facecolor="white")

    def text(x, y, s, size=10, color=INK, weight="normal", align="left"):
        fig.text(
            x, y, s, fontsize=size, color=color, weight=weight, ha=align, va="center"
        )

    text(0.04, 0.949, "Which settings changed yellow taxi accuracy?", 19, weight="bold")
    text(0.96, 0.949, "JUL–NOV 2023", 10, TEAL, "bold", "right")
    text(
        0.04,
        0.894,
        "Changes in mean absolute error from configuration B, with 100,000 training rows per fold. Negative values indicate improvement.",
        10.6,
        MUTED,
    )
    for x, s in [
        (0.045, "Single change"),
        (0.47, "Log MAE"),
        (0.71, "Pickup MAE"),
        (0.92, "Log wins"),
    ]:
        text(x, 0.835, s, 10, MUTED, "bold", "left" if x < 0.1 else "center")
    cols = [(0.47, "change_log", 5), (0.71, "change_pickups", 4)]
    for model, top, title in [
        ("xgb", 0.793, "XGBoost  /  Yellow and high-volume FHV history"),
        ("rf", 0.312, "Random Forest  /  All services"),
    ]:
        tags = [
            t
            for t, c in grid.items()
            if c["model"] == model and c["parameter"] != "base"
        ]
        tags.sort(key=lambda t: df.loc[t, "change_log"])
        ref = df.loc[model + "_base"]
        fig.add_artist(
            Rectangle(
                (0.037, top - 0.0175),
                0.926,
                0.035,
                color="#EAF1F3",
                transform=fig.transFigure,
            )
        )
        text(0.045, top, title, 10.8, INK, "bold")
        text(
            0.952,
            top,
            f"Base log MAE  {ref.mae_log:.5f}      Pickup MAE  {ref.mae_pickups:.4f}",
            9.5,
            MUTED,
            "normal",
            "right",
        )
        for i, tag in enumerate(tags, 1):
            y = top - 0.046 * i
            job = grid[tag]
            key = job["parameter"]
            prev = SPECS[model + "_b"][key]
            text(0.045, y, LABELS[key], 10)
            text(0.202, y, f"{prev}  →  {job['value']}", 10, MUTED)
            text(
                0.92,
                y,
                f"{int(df.loc[tag, 'wins_log'])} / 5",
                10,
                INK,
                "normal",
                "center",
            )
            for x, col, precision in cols:
                v = df.loc[tag, col]
                shade = TEAL if v < 0 else RUST
                width = 0.045 * v / max(np.abs(df[col]).max(), 1e-10)
                center = x - 0.045
                fig.add_artist(
                    Rectangle(
                        (center, y - 0.009),
                        width,
                        0.018,
                        color=shade,
                        transform=fig.transFigure,
                    )
                )
                fig.add_artist(
                    Rectangle(
                        (center, y - 0.017),
                        0.0007,
                        0.034,
                        color=MUTED,
                        transform=fig.transFigure,
                    )
                )
                text(x + 0.087, y, f"{v:+.{precision}f}", 10, shade, "normal", "right")
    text(
        0.04,
        0.068,
        "Log wins count months with lower log MAE than B. Every month receives equal weight. The two metrics use different scales.",
        9.6,
        MUTED,
    )
    text(
        0.04,
        0.036,
        "The strongest XGBoost alternative is checked again with the full training history. The forest uses the same 100,000-row budget throughout.",
        9.6,
        MUTED,
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path, dpi=144)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/study"))
    parser.add_argument(
        "--out", type=Path, default=Path("docs/section3-parameters.png")
    )
    args = parser.parse_args()
    draw(args.results / "screen_summary.csv", args.out)
