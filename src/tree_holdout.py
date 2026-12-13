"""Fit the two frozen trees once. Save log forecasts before looking up 2024 outcomes."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .data import drop_dst, dst_hours
from .tree_run import TRAIN, digest, measure
from .tree_sweep import manifest
from .tree_traffic import TRAIN_SHA, build_pair, read_revision, traffic_columns
from .trees import BOROUGHS, SEED, estimator, inputs, sample_train

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "configs/section3_frozen.json"
LOCK_SHA = "2ae80a00fc80a5cbb38652bb2f06bb19f896d83a0805cb55813d308bdd49c65a"
TEST = "panel_2024-01_2024-12.parquet"
KEYS = ["zone", "hour"]


def frozen(path=LOCK):
    if digest(path) != LOCK_SHA:
        raise ValueError("The pre-test configuration has changed")
    cfg = json.loads(path.read_text())
    rec = ROOT / "results/study/recommended.json"
    if (
        digest(rec) != cfg["recommendation_sha256"]
        or json.loads(rec.read_text())["models"] != cfg["models"]
    ):
        raise ValueError("Settings differ from the recorded validation winners")
    for name, sha in cfg["code_sha256"].items():
        if digest(ROOT / "src" / name) != sha:
            raise ValueError(f"Source differs from validation: {name}")
    if (
        cfg["seed"] != SEED
        or cfg["refit_subset_seed"] != SEED + 6
        or cfg["train_sha256"] != TRAIN_SHA
        or cfg["inputs"] != manifest(cfg["workers"])["inputs"]
    ):
        raise ValueError("Training specification changed")
    return cfg


def check_hours(rows, scored=True):
    hours = pd.date_range("2024-01-01", "2025-01-01", freq="h", inclusive="left")
    if scored:
        hours = hours.difference(dst_hours(hours))
    if not (
        len(rows) == 263 * len(hours)
        and np.array_equal(rows.hour, hours.repeat(263))
        and np.array_equal(rows.zone, np.tile(np.arange(1, 264), len(hours)))
    ):
        raise ValueError("Expected the ordered 2024 zone-hour grid")


def test_inputs(path, cfg):
    if digest(path) != cfg["test_sha256"]:
        raise ValueError("Use the corrected 2024 test panel")
    # Never load the 2024 target or actual pickups at prediction time.
    cols = [*KEYS, *cfg["inputs"]["combined"]]
    cols = list(dict.fromkeys(cols))
    # Cast and fill one row group at a time to keep both years within memory.
    source = pq.ParquetFile(path)
    arrays = {}
    pos = 0
    for i in range(source.num_row_groups):
        block = source.read_row_group(i, columns=cols)
        for col in cols:
            values = block.column(col).to_numpy()
            dtype = values.dtype if col in (*KEYS, "borough") else np.float32
            if col not in arrays:
                arrays[col] = np.empty(source.metadata.num_rows, dtype=dtype)
            arrays[col][pos : pos + len(values)] = values
        pos += block.num_rows
    data = pd.DataFrame(arrays, copy=False)
    check_hours(data, scored=False)
    if not data.borough.isin(BOROUGHS).all():
        raise ValueError("Unexpected borough")
    for name in [*inputs("combined"), *traffic_columns("combined")]:
        if np.isinf(data[name]).any() or (
            name in inputs("combined") and data[name].isna().any()
        ):
            raise ValueError(f"Invalid inputs in {name}")
    excluded = dst_hours(data.hour)
    if not np.array_equal(excluded, pd.to_datetime(cfg["exclude_hours"])):
        raise ValueError("Unexpected daylight-saving exclusions")
    data, n = drop_dst(data)
    if n != 526 or len(data) != cfg["test_rows"]:
        raise ValueError("Unexpected eligible row count")
    check_hours(data)
    return data


def predict(train, future, family, cfg):
    spec = cfg["models"][family]
    cap = spec["train_rows"]
    past = sample_train(train, 6, None if cap == "full" else cap)
    model = estimator(f"{family}_b", cfg["workers"]).set_params(**spec["settings"])
    with measure() as stats:
        start = time.perf_counter()
        x, z = build_pair(past, future, spec["features"], forest=family == "rf")
        prepared = time.perf_counter()
        model.fit(x, past.y.to_numpy())
        fitted = time.perf_counter()
        pred = model.predict(z).astype(np.float64).clip(min=0)
        end = time.perf_counter()
    if not np.isfinite(pred).all():
        raise ValueError("Invalid forecast")
    stats.update(
        model=family,
        train_n=len(past),
        features=x.shape[1],
        prepare_s=prepared - start,
        fit_s=fitted - prepared,
        predict_s=end - fitted,
    )
    return pred, stats


def run(panels, work):
    cfg = frozen()
    if work.exists():
        raise FileExistsError(
            "Use saved predictions for scoring. Refusing to overwrite this run."
        )
    train = read_revision(panels / TRAIN)
    future = test_inputs(panels / TEST, cfg)
    if len(train) != cfg["train_rows"] or train.hour.max() >= future.hour.min():
        raise ValueError("Unexpected training window")
    versions = manifest(cfg["workers"])["versions"]
    if versions != cfg["versions"]:
        print("Runtime versions differ from validation:", versions)
    work.mkdir(parents=True, exist_ok=False)
    log = {
        "config_sha256": LOCK_SHA,
        "runner_sha256": digest(Path(__file__)),
        "versions": versions,
        "workers": cfg["workers"],
        "fits": [],
    }
    result = future[KEYS].reset_index(drop=True)
    print(
        f"Refit on 2023 only. Forecasting {len(result):,} eligible 2024 rows.",
        flush=True,
    )
    for family in ("rf", "xgb"):
        result[family], stats = predict(train, future, family, cfg)
        log["fits"].append(stats)
        print(stats, flush=True)
    saved = work / "tree_logs.parquet"
    result.to_parquet(saved, compression="zstd", index=False)
    log["forecasts_sha256"] = digest(saved)
    (work / "fit.json").write_text(json.dumps(log, indent=2) + "\n")
    print("Saved forecasts without outcomes.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    run(Path(os.environ["TAXI_PANEL_DIR"]), args.work)
