"""One-parameter sensitivity checks for the 2023 tree models on matched samples.

Run python -m src.tree_sweep --out PATH. Repeating the command verifies completed
folds and resumes at the first missing fold. No holdout fitting or model selection.
"""

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn
import xgboost

from .data import FOLDS
from .evaluate import score
from .tree_run import TRAIN, digest, measure
from .tree_summary import KEYS, audit_fold
from .tree_traffic import TRAIN_SHA, build_pair, read_revision, traffic_columns
from .trees import (
    SAMPLE,
    SEED,
    SPECS,
    estimator,
    get_split,
    inputs,
    reference,
    sample_train,
)

SCOPES = {"xgb": "yellow_fhvhv", "rf": "combined"}


def candidates():
    """Hold all B settings fixed except the single named parameter."""
    jobs = {}
    for model, scope in SCOPES.items():
        base = SPECS[f"{model}_b"]
        changes = [("base", None), *SPECS[f"{model}_a"].items()]
        if model == "xgb":
            changes.append(("n_estimators", 260))
        for parameter, value in changes:
            name = f"{model}_base" if value is None else f"{model}_{parameter}_{value}"
            jobs[name] = {
                "model": model,
                "features": scope,
                "parameter": parameter,
                "value": value,
                "settings": base.copy()
                if value is None
                else {**base, parameter: value},
            }
    return jobs


def manifest(workers):
    if workers < 1:
        raise ValueError("Use a positive worker count")
    sources = (
        "tree_sweep",
        "tree_summary",
        "tree_run",
        "tree_traffic",
        "trees",
        "evaluate",
        "data",
        "models",
    )
    return {
        "stage": "sensitivity_2023",
        "source_sha256": TRAIN_SHA,
        "target": "yellow",
        "sample_size": SAMPLE,
        "seed": SEED,
        "workers": workers,
        "candidates": candidates(),
        "inputs": {
            scope: [*inputs(scope), "zone", "borough", *traffic_columns(scope)]
            for scope in SCOPES.values()
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pa.__version__,
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "code": {
            f"{name}.py": digest(Path(__file__).with_name(f"{name}.py"))
            for name in sources
        },
    }


def train_fold(train, valid, k, rows, config):
    past = sample_train(train, k, config["sample_size"])
    y = past.y.to_numpy()
    metrics = []
    for family, scope in SCOPES.items():
        x, vx = build_pair(past, valid, scope, forest=family == "rf")
        for tag, job in config["candidates"].items():
            if job["model"] != family:
                continue
            model = estimator(f"{family}_b", config["workers"]).set_params(
                **job["settings"]
            )
            with measure() as stats:
                start = time.perf_counter()
                model.fit(x, y)
                fitted = time.perf_counter()
                pred = model.predict(vx).astype(np.float64).clip(min=0)
                end = time.perf_counter()
            del model
            if not np.isfinite(pred).all():
                raise ValueError(f"Invalid predictions for {tag}")
            rows[tag] = pred
            values = score(valid, pred)
            metrics.append(
                dict(
                    fold=f"fold{k}",
                    candidate=tag,
                    model=family,
                    features=scope,
                    parameter=job["parameter"],
                    value=job["value"],
                    train_n=len(past),
                    train_end=str(train.hour.max()),
                    validation_start=str(valid.hour.min()),
                    validation_end=str(valid.hour.max()),
                    n_features=x.shape[1],
                    fit_s=fitted - start,
                    predict_s=end - fitted,
                    **stats,
                    **values,
                )
            )
            print(
                f"fold{k} {tag} log MAE {values['mae_log']:.6f}, "
                f"pickup MAE {values['mae_pickups']:.4f}",
                flush=True,
            )
        del x, vx
    return pd.DataFrame(metrics)


def save_fold(path, rows, scores, fingerprint):
    # One atomic file per fold keeps metrics and predictions together on restart.
    table = pa.Table.from_pandas(rows, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[b"sweep_manifest"] = fingerprint.encode()
    metadata[b"sweep_scores"] = json.dumps(
        scores.astype(object).where(scores.notna(), None).to_dict("records"),
        allow_nan=False,
    ).encode()
    temporary = path.with_suffix(".part")
    pq.write_table(
        table.replace_schema_metadata(metadata), temporary, compression="zstd"
    )
    temporary.replace(path)


def load_fold(path, fingerprint, baseline, k, config):
    table = pq.read_table(path)
    metadata = table.schema.metadata or {}
    if metadata.get(b"sweep_manifest") != fingerprint.encode():
        raise ValueError("Checkpoint configuration differs")
    rows = table.to_pandas()
    pd.testing.assert_frame_equal(rows[KEYS], baseline[KEYS])
    scores = pd.DataFrame(json.loads(metadata[b"sweep_scores"]))
    if (
        scores.candidate.tolist() != list(config["candidates"])
        or not scores.fold.eq(f"fold{k}").all()
        or not scores.train_n.eq(config["sample_size"]).all()
    ):
        raise ValueError("Incomplete checkpoint")
    audit_fold(rows, scores, k)
    return scores


def run(panel, out, workers=7):
    config = manifest(workers)
    data = read_revision(panel)
    pa.default_memory_pool().release_unused()
    out.mkdir(parents=True, exist_ok=True)
    fingerprint = out / "manifest.json"
    if fingerprint.exists():
        if json.loads(fingerprint.read_text()) != config:
            raise ValueError("Configuration changed. Use a fresh output directory.")
    elif any(out.iterdir()):
        raise ValueError("Expected an empty directory or a matching manifest")
    else:
        fingerprint.write_text(json.dumps(config, indent=2) + "\n")
    sha = digest(fingerprint)
    parts = []
    for k in range(1, len(FOLDS) + 1):
        train, valid = get_split(data, k)
        rows, _ = reference(train, valid, k)
        path = out / f"fold{k}.parquet"
        if not path.exists():
            scores = train_fold(train, valid, k, rows, config)
            audit_fold(rows, scores, k)
            save_fold(path, rows, scores, sha)
        parts.append(load_fold(path, sha, rows, k, config))
        tmp = out / "metrics.tmp"
        pd.concat(parts, ignore_index=True).to_csv(tmp, index=False)
        tmp.replace(out / "metrics.csv")
        print(f"Verified fold{k}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    run(Path(os.environ["TAXI_PANEL_DIR"]) / TRAIN, args.out, args.workers)
