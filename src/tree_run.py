"""Train candidates on five expanding 2023 folds. No holdout mode by design."""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread

import numpy as np
import pandas as pd
import pyarrow
import sklearn
import xgboost

from .evaluate import score
from .tree_traffic import build_pair, read_revision, traffic_columns
from .trees import (
    SAMPLE,
    SEED,
    SETS,
    SPECS,
    estimator,
    get_split,
    inputs,
    reference,
    sample_train,
)

TRAIN = "panel_2023-01_2023-12.parquet"


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@contextmanager
def measure():
    """Sample process RSS on Linux, including loaded data. Missing on other systems."""
    result = {"rss_mib": None}
    stop = Event()

    def sample():
        if not Path("/proc/self/statm").exists():
            return
        page_mib = os.sysconf("SC_PAGE_SIZE") / 2**20
        while True:
            pages = int(Path("/proc/self/statm").read_text().split()[1])
            result["rss_mib"] = max(result["rss_mib"] or 0, pages * page_mib)
            if stop.wait(0.05):
                return

    thread = Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield result
    finally:
        stop.set()
        thread.join()


def run_model(spec, workers, x, y, val_x):
    model = estimator(spec, workers)
    with measure() as stats:
        start = time.perf_counter()
        model.fit(x, y)
        fit_end = time.perf_counter()
        pred = model.predict(val_x).astype(np.float64).clip(min=0)
        end = time.perf_counter()
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite model predictions")
    stats.update(fit_s=fit_end - start, predict_s=end - fit_end)
    return pred, stats


def schedule(stage, k):
    if stage == "paired":
        for fs in SETS:
            yield fs, SAMPLE, list(SPECS)
    elif stage == "full":
        for fs in (*SETS, "yellow_fhvhv"):
            yield fs, None, ["xgb_b"]
    elif stage == "scaling" and k == 1:
        for n in (25_000, 50_000, 200_000):
            yield "yellow_only", n, ["rf_a", "xgb_b"]


def run(path, output, stage, workers=7):
    if "2024" in path.name:
        raise ValueError("Only a 2023 input is allowed")
    output.mkdir(parents=True, exist_ok=False)
    d = read_revision(path)
    pyarrow.default_memory_pool().release_unused()
    meta = {
        "stage": stage,
        "seed": SEED,
        "workers": workers,
        "specs": SPECS,
        "source_sha256": digest(path),
        "python": sys.version.split()[0],
        "system": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "code": {
            f.name: digest(f)
            for f in Path(__file__).parent.glob("*.py")
            if f.stem
            in ("tree_traffic", "trees", "tree_run", "data", "evaluate", "models")
        },
        "inputs": {
            fs: inputs(fs) + ["zone", "borough"] + traffic_columns(fs)
            for fs in (*SETS, "yellow_fhvhv")
        },
    }
    (output / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    scores = []
    for k in range(1, 6):
        jobs = list(schedule(stage, k))
        if not jobs:
            continue
        train, valid = get_split(d, k)
        rows, cutoff = reference(train, valid, k)
        info = {
            "fold": f"fold{k}",
            "train_end": str(train.hour.max()),
            "window_n": len(train),
            "validation_start": str(valid.hour.min()),
            "validation_end": str(valid.hour.max()),
            "busy_cutoff": cutoff,
        }
        if stage == "paired":
            for base in ("seasonal_naive", "historical_mean"):
                scores.append(
                    dict(
                        **info,
                        model=base,
                        candidate=base,
                        features="reference",
                        train_n=len(train) if base == "historical_mean" else 0,
                        **score(valid, rows[base].to_numpy()),
                    )
                )
        for fs, size, specs in jobs:
            past = sample_train(train, k, size)
            last_family = None
            for spec in specs:
                family = spec.split("_")[0]
                if family != last_family:
                    x, val_x = build_pair(past, valid, fs, forest=family == "rf")
                    last_family = family
                tag = f"{spec}_{fs}_{size or 'full'}"
                pred, stats = run_model(spec, workers, x, past.y.to_numpy(), val_x)
                vals = score(valid, pred)
                scores.append(
                    dict(
                        **info,
                        model=spec.split("_")[0],
                        candidate=tag,
                        features=fs,
                        train_n=len(past),
                        n_features=x.shape[1],
                        **stats,
                        **vals,
                    )
                )
                rows[tag] = pred
                print(
                    f"fold{k} {tag}: log MAE {vals['mae_log']:.5f}, "
                    f"pickup MAE {vals['mae_pickups']:.4f}, fit {stats['fit_s']:.2f}s",
                    flush=True,
                )
            del x, val_x, past
        rows.to_parquet(output / f"fold{k}.parquet", index=False, compression="zstd")
        pd.DataFrame(scores).to_csv(output / "metrics.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("paired", "full", "scaling"))
    ap.add_argument("--panel", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/section3"))
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    path = args.panel or Path(os.environ["TAXI_PANEL_DIR"]) / TRAIN
    run(path, args.out / args.stage, args.stage, args.workers)
