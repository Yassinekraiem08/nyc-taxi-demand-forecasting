"""Prepare auditable 2023 model choices without loading any holdout observations."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .tree_run import digest
from .tree_summary import METRICS
from .tree_traffic import TRAIN_SHA, traffic_columns
from .trees import SAMPLE, SEED, SPECS, inputs


def select(folds):
    """Rank only complete candidates by equally weighted monthly log MAE."""
    if not np.isfinite(folds[METRICS]).all().all():
        raise ValueError("Nonfinite score")
    if folds.duplicated(["candidate", "fold"]).any():
        raise ValueError("Repeated score")
    models = {}
    for family in ("rf", "xgb"):
        scores = folds.loc[folds.model == family].copy()
        if scores.empty:
            raise ValueError("Missing model family")
        if not (
            scores.validation_start.str.startswith("2023-").all()
            and scores.validation_end.str.startswith("2023-").all()
            and (
                pd.to_datetime(scores.train_end)
                < pd.to_datetime(scores.validation_start)
            ).all()
        ):
            raise ValueError("Expected only 2023 chronological validation")
        for _, chunk in scores.groupby("candidate"):
            if not (
                set(chunk.fold) == {f"fold{k}" for k in range(1, 6)}
                and chunk.n.sum() == 965473
            ):
                raise ValueError("Incomplete fold coverage")
        means = scores.groupby("candidate").mae_log.mean()
        tag = means.idxmin()
        best = scores[scores.candidate == tag]
        scope = best.features.iloc[0]
        spec = tag.split("_" + scope + "_")[0]
        if spec not in SPECS or not spec.startswith(family + "_"):
            raise ValueError("Unknown configuration")
        cap = None if tag.endswith("_full") else SAMPLE
        if not best.train_n.eq(best.window_n if cap is None else cap).all():
            raise ValueError("Training window differs from configuration")
        models[family] = {
            "candidate": tag,
            "spec": spec,
            "settings": SPECS[spec],
            "feature_set": scope,
            "sample_size": cap,
            "feature_inputs": [
                *inputs(scope),
                "zone",
                "borough",
                *traffic_columns(scope),
            ],
            "mean_log_mae": float(means.loc[tag]),
        }
    return models


def selection(root):
    folds = root / "by_fold.csv"
    for stage in ("paired", "full"):
        meta = json.loads((root / stage / "manifest.json").read_text())
        if (
            meta["source_sha256"] != TRAIN_SHA
            or meta["seed"] != SEED
            or meta["specs"] != SPECS
        ):
            raise ValueError("Configuration changed since validation")
        for filename, recorded in meta["code"].items():
            if digest(Path(__file__).with_name(filename)) != recorded:
                raise ValueError(f"Training source changed: {filename}")
    models = select(pd.read_csv(folds))
    exported = pd.read_csv(root / "selected.csv")
    if exported.set_index("model").candidate.to_dict() != {
        k: v["candidate"] for k, v in models.items()
    }:
        raise ValueError("Validation handoff mismatch")
    return {
        "rule": "minimum equal-fold mean absolute log1p error by model family",
        "validation_sha256": digest(folds),
        "train_sha256": TRAIN_SHA,
        "seed": SEED,
        "refit_subset_seed": SEED + 6,
        "target": "yellow",
        "train": "2023",
        "evaluation": "2024",
        "models": models,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/section3"))
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    result = json.dumps(selection(args.out), indent=2, sort_keys=True)
    if args.freeze:
        with (args.out / "frozen.json").open("x") as handle:
            handle.write(result + "\n")
    print(result)
