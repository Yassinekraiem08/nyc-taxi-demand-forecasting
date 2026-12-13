"""Pooled subgroup metrics for forecasts on the same held-out zone-hours."""

import numpy as np
import pandas as pd

from .evaluate import to_pickups


def grouped_scores(rows, models):
    """Score log1p forecast columns by borough, clock hour, actual volume and busy flag.

    The caller defines busy hours using a training-only threshold. Actual demand
    buckets are diagnostic only. Positive bias indicates overprediction. MASE is
    relative to same-group seasonal MAE and undefined for a perfect reference.
    """
    models = list(models)
    if "seasonal_naive" not in models or len(set(models)) != len(models):
        raise ValueError("Pass distinct model columns including seasonal_naive")
    if rows.empty or rows[["borough", "hour", "busy"]].isna().any().any():
        raise ValueError("Supply nonempty rows with complete subgroup keys")
    actual = rows["pickups"].to_numpy(dtype=float)
    if not np.isfinite(actual).all() or (actual < 0).any():
        raise ValueError("Invalid pickup counts")
    y = np.log1p(actual)
    groups = {
        "borough": rows["borough"],
        "hour": rows["hour"].dt.hour,
        "demand": pd.cut(actual, [-1, 0, 9, 49, np.inf], labels=["0", "1-9", "10-49", "50+"]),
        "busy": rows["busy"].map({False: "normal", True: "busy"}),
    }
    if groups["busy"].isna().any():
        raise ValueError("Invalid busy flag")
    # Each dimension is one partition. Avoid expanding the full panel by model.
    partitions = {dim: pd.factorize(keys, sort=True) for dim, keys in groups.items()}
    parts = []
    for model in models:
        pred = rows[model].to_numpy(dtype=float)
        if not np.isfinite(pred).all():
            raise ValueError(f"Non-finite predictions for {model}")
        # A float32 export of the seasonal baseline still represents integer counts.
        # Rebuild its log values at full precision before testing for perfect hits.
        if model == "seasonal_naive" and rows[model].dtype == np.float32:
            pred = np.log1p(np.rint(to_pickups(pred)))
        errors = {"log": pred - y, "pickups": to_pickups(pred) - actual}
        for dim, (codes, labels) in partitions.items():
            n = np.bincount(codes)
            data = {"dimension": dim, "group": labels.astype(str), "model": model, "n": n}
            for scale, err in errors.items():
                data[f"mae_{scale}"] = np.bincount(codes, np.abs(err)) / n
                data[f"rmse_{scale}"] = np.sqrt(np.bincount(codes, err * err) / n)
            data["bias_pickups"] = np.bincount(codes, errors["pickups"]) / n
            parts.append(pd.DataFrame(data))
    out = pd.concat(parts, ignore_index=True)
    for scale in ("log", "pickups"):
        mae = out[f"mae_{scale}"]
        reference = mae.where(out.model == "seasonal_naive").groupby(
            [out.dimension, out.group]
        ).transform("max")
        # The inverse of log1p can leave floating-point residue on exact hits.
        out[f"mase_{scale}"] = mae / reference.where(reference > 1e-12)
    return out[["dimension", "group", "model", "n", "mae_log", "rmse_log", "mase_log",
                "mae_pickups", "rmse_pickups", "mase_pickups", "bias_pickups"]]
