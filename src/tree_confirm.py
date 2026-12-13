"""Re-evaluate the strongest sampled XGBoost alternative at full training size."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow

from .data import FOLDS
from .evaluate import score
from .tree_run import TRAIN, digest, measure
from .tree_summary import METRICS, audit_fold
from .tree_sweep import candidates, load_fold, manifest, save_fold
from .tree_traffic import build_pair, read_revision
from .trees import SAMPLE, estimator, get_split, reference


def check_scores(scores):
    """Each setting needs all five past-only windows and all eligible rows."""
    configs = candidates()
    if (
        not np.isfinite(scores[METRICS]).all().all()
        or (scores[METRICS] < 0).any().any()
    ):
        raise ValueError("Invalid scores")
    expected = {(name, f"fold{k}") for name in configs for k in range(1, 6)}
    if (
        len(scores) != len(expected)
        or set(zip(scores.candidate, scores.fold)) != expected
    ):
        raise ValueError("Incomplete or repeated candidate/fold")
    if not scores.train_n.eq(SAMPLE).all():
        raise ValueError("Unequal training budgets")
    for k, ((start, end), n) in enumerate(
        zip(FOLDS, [195672, 195672, 189360, 195672, 189097]), 1
    ):
        rows = scores[scores.fold == f"fold{k}"]
        if not (
            rows.n.eq(n).all()
            and pd.to_datetime(rows.validation_start).eq(pd.Timestamp(start)).all()
            and pd.to_datetime(rows.validation_end)
            .eq(pd.Timestamp(end) - pd.Timedelta(hours=1))
            .all()
            and pd.to_datetime(rows.train_end)
            .eq(pd.Timestamp(start) - pd.Timedelta(hours=1))
            .all()
        ):
            raise ValueError("Unexpected validation dates or row counts")
    for key, parts in scores.groupby("candidate"):
        spec = configs[key]
        correct_value = (
            parts.value.isna()
            if spec["value"] is None
            else parts.value.eq(spec["value"])
        )
        if not (
            parts.model.eq(spec["model"]).all()
            and parts.features.eq(spec["features"]).all()
            and parts.parameter.eq(spec["parameter"]).all()
            and correct_value.all()
        ):
            raise ValueError("Unexpected parameter or feature scope")


def select_challenger(scores):
    check_scores(scores)
    other = scores.loc[(scores.model == "xgb") & (scores.parameter != "base")]
    return other.groupby("candidate").mae_log.mean().idxmin()


def run(panel, sweep, out, workers):
    screen = json.loads((sweep / "manifest.json").read_text())
    if screen != manifest(workers):
        raise ValueError("Mismatched sampling design or training sources")
    scores = pd.read_csv(sweep / "metrics.csv")
    name = select_challenger(scores)
    settings = candidates()[name]
    print(f"Confirming {name} on five full windows", flush=True)
    meta = {
        **screen,
        "stage": "full_confirmation_2023",
        "sample_size": None,
        "candidates": {name: settings},
        "screen_sha256": digest(sweep / "metrics.csv"),
    }
    meta["code"]["tree_confirm.py"] = digest(Path(__file__))
    data = read_revision(panel)
    pyarrow.default_memory_pool().release_unused()
    out.mkdir(parents=True, exist_ok=True)
    fingerprint = out / "manifest.json"
    if fingerprint.exists():
        if json.loads(fingerprint.read_text()) != meta:
            raise ValueError("Output already belongs to a different configuration")
    else:
        if any(out.iterdir()):
            raise ValueError("Provide a fresh output directory")
        fingerprint.write_text(json.dumps(meta, indent=2) + "\n")
    sha = digest(fingerprint)
    parts = []
    for k in range(1, 6):
        train, valid = get_split(data, k)
        rows, _ = reference(train, valid, k)
        path = out / f"fold{k}.parquet"
        if not path.exists():
            x, v = build_pair(train, valid, settings["features"], False)
            model = estimator("xgb_b", workers).set_params(**settings["settings"])
            with measure() as stats:
                start = time.perf_counter()
                model.fit(x, train.y.to_numpy())
                fit = time.perf_counter()
                pred = model.predict(v).astype(np.float64).clip(min=0)
                end = time.perf_counter()
            rows[name] = pred
            metrics = pd.DataFrame(
                [
                    {
                        "fold": f"fold{k}",
                        "candidate": name,
                        "model": "xgb",
                        "features": settings["features"],
                        "parameter": settings["parameter"],
                        "value": settings["value"],
                        "train_n": len(train),
                        "train_end": str(train.hour.max()),
                        "validation_start": str(valid.hour.min()),
                        "validation_end": str(valid.hour.max()),
                        "n_features": x.shape[1],
                        "fit_s": fit - start,
                        "predict_s": end - fit,
                        **stats,
                        **score(valid, pred),
                    }
                ]
            )
            del model, x, v, pred
            audit_fold(rows, metrics, k)
            save_fold(path, rows, metrics, sha)
        # The checkpoint validator also handles a full-window budget per fold.
        parts.append(load_fold(path, sha, rows, k, {**meta, "sample_size": len(train)}))
        pd.concat(parts, ignore_index=True).to_csv(out / "metrics.csv", index=False)
        print(k, parts[-1][["mae_log", "mae_pickups"]].values.tolist(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    run(Path(os.environ["TAXI_PANEL_DIR"]) / TRAIN, args.sweep, args.out, args.workers)
