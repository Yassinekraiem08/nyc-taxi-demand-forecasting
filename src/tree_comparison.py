"""Build the 2023 comparison only after reconciling both teams' baseline folds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .tree_summary import METRICS


def comparison(root, baseline):
    fields = ["n", *METRICS]
    refs = ["seasonal_naive", "historical_mean"]

    def references(df):
        return df[df.model.isin(refs)].set_index(["fold", "model"])[fields].sort_index()

    scores = pd.read_csv(baseline / "validation_by_fold.csv")
    summary = pd.read_csv(baseline / "validation_summary.csv").set_index("model")
    tree_scores = pd.read_csv(root / "by_fold.csv")
    pd.testing.assert_frame_equal(references(scores), references(tree_scores))
    chosen = ["linear_regression_yellow_only", "lasso_yellow_only"]
    for model in chosen:
        part = scores[scores.model == model]
        if len(part) != 5 or part.fold.nunique() != 5 or part.n.sum() != 965473:
            raise ValueError(f"Incomplete validation for {model}")
        np.testing.assert_allclose(
            part[METRICS].mean(), summary.loc[model, METRICS].astype(float)
        )
    linear = summary.loc[chosen, fields].assign(source="PR7 metrics")
    trees = pd.read_csv(root / "summary.csv").set_index("candidate")
    winners = pd.read_csv(root / "selected.csv").candidate.tolist()
    local = trees.loc[refs + winners, fields].assign(source="local")
    return pd.concat([local, linear]).sort_values("mae_log").rename_axis("candidate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/section3"))
    args = parser.parse_args()
    comparison(args.out, Path("results")).to_csv(args.out / "model_comparison.csv")
