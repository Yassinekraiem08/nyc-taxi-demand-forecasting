"""Does yellow-taxi history help predict high-volume FHV pickups? 2023 only."""

import argparse
import json
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import xgboost

from .evaluate import score, seasonal_naive
from .tree_run import TRAIN, digest, run_model
from .tree_summary import audit_fold
from .tree_traffic import TRAIN_SHA, build_pair, read_revision, traffic_columns
from .trees import COMMON, HISTORY, SEED, SPECS, get_split, inputs

OWN = "fhvhv_only"
BOTH = "yellow_fhvhv"
CANDIDATES = (OWN, BOTH)


def attach_target(data, target):
    """Replace both outcome fields together, after checking keys and log units."""
    if not target[["zone", "hour"]].equals(data[["zone", "hour"]]):
        raise ValueError("FHV labels must have identical keys")
    counts = target.pickups_fhvhv.to_numpy()
    logs = target.target_fhvhv.to_numpy()
    if not (
        np.isfinite(counts).all()
        and (counts >= 0).all()
        and np.allclose(np.log1p(counts), logs, atol=1e-8, rtol=0)
    ):
        raise ValueError("Invalid FHV outcome")
    data = data.drop(columns=["pickups", "y"])
    data["pickups"] = counts
    data["y"] = logs
    return data


def own_frame(frame):
    """Pass only FHV-derived predictors into the existing single-service encoder."""
    base = [*HISTORY, "minutes_roll_3", "mph_roll_3"]
    mapping = {f"{field}_fhvhv": f"{field}_yellow" for field in base}
    return frame[[*COMMON, "zone", "borough", *mapping]].rename(columns=mapping)


def matrices(train, valid, scope):
    if scope == OWN:
        return build_pair(own_frame(train), own_frame(valid), "yellow_only", False)
    if scope == BOTH:
        return build_pair(train, valid, BOTH, False)
    raise ValueError("Unknown FHV comparison")


def run(panel, out, workers):
    data = read_revision(panel)
    labels = pd.read_parquet(
        panel, columns=["zone", "hour", "pickups_fhvhv", "target_fhvhv"]
    )
    data = attach_target(data, labels)
    del labels
    pyarrow.default_memory_pool().release_unused()
    out.mkdir(parents=True, exist_ok=True)
    fields = [*inputs(BOTH), "zone", "borough", *traffic_columns(BOTH)]
    run_info = {
        "target": "fhvhv",
        "source_sha256": TRAIN_SHA,
        "seed": SEED,
        "workers": workers,
        "features": {
            BOTH: fields,
            OWN: [s for s in fields if not s.endswith("_yellow")],
        },
        "training": "full expanding 2023 windows",
        "spec": "xgb_b",
        "settings": SPECS["xgb_b"],
        "python": platform.python_version(),
        "xgboost": xgboost.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pyarrow.__version__,
        "code": {
            s: digest(Path(__file__).with_name(s + ".py"))
            for s in [
                "tree_reverse",
                "tree_run",
                "trees",
                "tree_traffic",
                "evaluate",
                "data",
                "tree_summary",
            ]
        },
    }
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != run_info:
        raise ValueError("Output folder belongs to another experiment")
    manifest.write_text(json.dumps(run_info, indent=2) + "\n")
    records = []
    for k in range(1, 6):
        train, valid = get_split(data, k)
        key = f"fold{k}"
        path = out / f"{key}.parquet"
        note = out / f"{key}.json"
        rows = valid[["zone", "hour", "pickups", "y"]].reset_index(drop=True)
        rows["fold"] = key
        rows["seasonal_naive"] = seasonal_naive(valid, "fhvhv")
        if note.exists():
            checkpoint = json.loads(note.read_text())
            if digest(path) != checkpoint["sha256"]:
                raise ValueError("Damaged prediction file")
            stored = pd.read_parquet(path)
            pd.testing.assert_frame_equal(rows, stored[rows.columns])
            rows = stored
            log = checkpoint["metrics"]
        else:
            log = []
            for scope in CANDIDATES:
                x, v = matrices(train, valid, scope)
                pred, stats = run_model("xgb_b", workers, x, train.y.to_numpy(), v)
                rows[scope] = pred
                record = dict(
                    fold=key,
                    train_end=str(train.hour.max()),
                    train_n=len(train),
                    target="fhvhv",
                    candidate=scope,
                    n_features=x.shape[1],
                    **score(valid, pred, service="fhvhv"),
                    **stats,
                )
                log.append(record)
                print(
                    key,
                    scope,
                    record["mae_log"],
                    record["mae_pickups"],
                    stats["fit_s"],
                    flush=True,
                )
                del x, v, pred
            rows.to_parquet(path, index=False, compression="zstd")
            note.write_text(
                json.dumps({"sha256": digest(path), "metrics": log}, indent=2) + "\n"
            )
        if [m["candidate"] for m in log] != list(CANDIDATES):
            raise ValueError("Incomplete model pair")
        audit_fold(rows, pd.DataFrame(log), k)
        records.extend(log)
        pd.DataFrame(records).to_csv(out / "metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    run(Path(os.environ["TAXI_PANEL_DIR"]) / TRAIN, args.out, args.workers)
