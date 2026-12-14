# Section 5 ML experiment - quantile regression for next-hour yellow taxi demand.
#
# A normal model gives one number per zone-hour. A quantile model gives a range:
#   q0.1 = "low guess"   -> real demand should be below this only 10% of the time
#   q0.5 = "middle guess" (the median)
#   q0.9 = "high guess"  -> real demand should be below this 90% of the time
# so [q0.1, q0.9] should catch the real value about 80% of the time.
#
# Model: XGBoost with the quantile (pinball) loss. One model gives all 3 quantiles.
# I reuse Section 3's feature set (yellow_fhvhv) and its tuned tree settings, so the only
# thing I tune is the learning rate.
# Target is y = log(1 + pickups), same as everyone. Quantiles don't change under an
# increasing function, so exp(q) - 1 is the same quantile but in pickups.
#
# Run (TAXI_PANEL_DIR = folder with the two panel files):
#   python -m src.quantile validate   -> 5 time folds of 2023, picks the learning rate
#   python -m src.quantile test       -> refit on 2023, score 2024 once, save the forecasts

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from .data import FOLDS, drop_dst
from .evaluate import seasonal_naive
from .trees import SEED, get_split, inputs, matrix, read_training, sample_train

QUANTILES = np.array([0.1, 0.5, 0.9])
FEATURES = "yellow_fhvhv"  # Section 3 picked this feature set for XGBoost

# Section 3's tuned XGBoost settings (configs/section3_frozen.json), minus the learning rate
BASE = {
    "n_estimators": 260,
    "max_depth": 8,
    "min_child_weight": 25,
    "subsample": 0.9,
    "colsample_bytree": 0.75,
    "reg_alpha": 0.05,
    "reg_lambda": 5,
}
# the pinball loss has small, flat gradients, so it might want bigger steps than
# Section 3's model. the folds decide between these two.
GRID = {"lr_0.065": 0.065, "lr_0.15": 0.15}

# training budget: the quantile model is ~3x the work of one XGBoost (3 outputs), so like
# Section 3 did for random forest, I train on a random 300k rows from the past window
TRAIN_ROWS = 300_000

RESULTS = Path(__file__).resolve().parents[1] / "results" / "quantile"
WORKERS = os.cpu_count()


def model(learning_rate):
    # objective reg:quantileerror = pinball loss, quantile_alpha = which quantiles we want
    return XGBRegressor(
        tree_method="hist",
        objective="reg:quantileerror",
        quantile_alpha=QUANTILES,
        learning_rate=learning_rate,
        n_jobs=WORKERS,
        random_state=SEED,
        **BASE,
    )


def pinball(y, pred, q):
    # pinball loss for quantile q:
    #   if we guessed too LOW  (y > pred) we pay q * (y - pred)
    #   if we guessed too HIGH (y < pred) we pay (1 - q) * (pred - y)
    # so for q = 0.9 guessing too low hurts 9x more than too high -> pushes the guess up
    diff = y - pred
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def quantile_scores(y_log, pickups, q_log, naive_log):
    # all the numbers Notion asks for: pinball loss, coverage, width, crossing,
    # plus how good the median is as a normal point forecast (MAE, MASE)
    q_log = np.asarray(q_log, dtype=np.float64)
    q_pk = np.maximum(np.expm1(q_log), 0)          # back to pickups
    lo, med, hi = q_pk[:, 0], q_pk[:, 1], q_pk[:, 2]
    naive_pk = np.maximum(np.expm1(naive_log), 0)  # "same as last week" in pickups

    out = {"n": len(y_log)}
    for j, q in enumerate(QUANTILES):
        out[f"pinball_log_q{q}"] = pinball(y_log, q_log[:, j], q)
        out[f"pinball_pickups_q{q}"] = pinball(pickups, q_pk[:, j], q)
        # should be close to q (e.g. ~0.9 for q0.9). zero-ride hours push it up, because
        # 0 <= anything, so lots of quiet zones count as "below"
        out[f"share_below_q{q}"] = float(np.mean(pickups <= q_pk[:, j]))
    out["pinball_log_mean"] = float(np.mean([out[f"pinball_log_q{q}"] for q in QUANTILES]))

    # coverage: how often the real value is inside [q0.1, q0.9]. target = 80%
    out["coverage_80"] = float(np.mean((pickups >= lo) & (pickups <= hi)))
    # width: how wide that range is on average (narrow + right coverage = good)
    out["width_80_pickups"] = float(np.mean(hi - lo))
    # crossing: rows where the quantiles come out in the wrong order (q0.1 > q0.5 etc)
    out["crossing_share"] = float(np.mean((np.diff(q_log, axis=1) < 0).any(axis=1)))

    # the median used as a normal forecast, to compare with Sections 2 and 3
    out["median_mae_pickups"] = float(np.mean(np.abs(pickups - med)))
    out["median_mase_pickups"] = out["median_mae_pickups"] / float(np.mean(np.abs(pickups - naive_pk)))
    out["median_mae_log"] = float(np.mean(np.abs(y_log - q_log[:, 1])))
    return out


def fit_predict(train, rows, learning_rate):
    # train on `train`, predict the 3 quantiles for `rows`. also time both steps
    t = time.time()
    m = model(learning_rate).fit(matrix(train, FEATURES), train.y.to_numpy())
    fit_s = time.time() - t
    t = time.time()
    raw = m.predict(matrix(rows, FEATURES))  # shape (rows, 3)
    pred_s = time.time() - t
    # if quantiles cross, sorting each row fixes the order (standard fix).
    # we keep `raw` too so we can report how often crossing happened before the fix
    return raw, np.sort(raw, axis=1), fit_s, pred_s


def validate():
    d = read_training(Path(os.environ["TAXI_PANEL_DIR"]) / "panel_2023-01_2023-12.parquet")
    rows = []
    for k in range(1, len(FOLDS) + 1):
        # same 5 expanding folds as everyone: train Jan..Jun -> check Jul, ..., Jan..Oct -> Nov
        train, valid = get_split(d, k)
        train = sample_train(train, k, min(TRAIN_ROWS, len(train)))  # only rows from the past
        y, pk, naive = valid.y.to_numpy(), valid.pickups.to_numpy(), seasonal_naive(valid)
        for name, lr in GRID.items():
            raw, q, fit_s, pred_s = fit_predict(train, valid, lr)
            s = quantile_scores(y, pk, q, naive)
            s["crossing_share"] = quantile_scores(y, pk, raw, naive)["crossing_share"]
            rows.append({"fold": f"fold{k}", "candidate": name, "learning_rate": lr,
                         "train_n": len(train), "fit_s": fit_s, "predict_s": pred_s, **s})
            print(f"fold{k} {name}: pinball {s['pinball_log_mean']:.4f}, "
                  f"coverage {s['coverage_80']:.3f}, fit {fit_s:.0f}s", flush=True)

    by_fold = pd.DataFrame(rows)
    by_fold.to_csv(RESULTS / "validation_by_fold.csv", index=False)
    summary = by_fold.groupby(["candidate", "learning_rate"]).mean(numeric_only=True).reset_index()
    summary.to_csv(RESULTS / "validation_summary.csv", index=False)

    # pick the learning rate with the lowest average pinball loss over the 5 folds
    best = summary.loc[summary.pinball_log_mean.idxmin()]
    choice = {
        "candidate": best.candidate,
        "learning_rate": float(best.learning_rate),
        "rule": "lowest mean pinball loss (log scale) over the 5 folds",
        "quantiles": QUANTILES.tolist(),
        "features": FEATURES,
        "train_rows": TRAIN_ROWS,
        "settings": BASE,
    }
    (RESULTS / "selected.json").write_text(json.dumps(choice, indent=2))
    print(summary[["candidate", "pinball_log_mean", "coverage_80", "width_80_pickups",
                   "crossing_share", "median_mae_pickups", "median_mase_pickups"]].round(4))


def read_test(path):
    # 2024 rows with the same columns read_training uses for 2023
    cols = ["zone", "hour", "borough", "pickups_yellow", "target_yellow", *inputs("combined")]
    d = pd.read_parquet(path, columns=cols)
    d = d.rename(columns={"pickups_yellow": "pickups", "target_yellow": "y"})
    d = d.sort_values(["hour", "zone"], ignore_index=True)
    for c in inputs("combined"):
        d[c] = d[c].astype("float32")
    return d


def test():
    # 2024 is touched ONCE, with the learning rate the folds picked. no going back after this.
    choice = json.loads((RESULTS / "selected.json").read_text())
    folder = Path(os.environ["TAXI_PANEL_DIR"])
    train = read_training(folder / "panel_2023-01_2023-12.parquet")
    train = sample_train(train, 0, TRAIN_ROWS)
    # the 2 daylight-saving hours are left out of scoring, like the rest of the team
    rows, dropped = drop_dst(read_test(folder / "panel_2024-01_2024-12.parquet"))

    raw, q, fit_s, pred_s = fit_predict(train, rows, choice["learning_rate"])
    y, pk, naive = rows.y.to_numpy(), rows.pickups.to_numpy(), seasonal_naive(rows)
    s = quantile_scores(y, pk, q, naive)
    s["crossing_share"] = quantile_scores(y, pk, raw, naive)["crossing_share"]
    s.update(fit_s=fit_s, predict_s=pred_s, dst_rows_left_out=dropped)
    pd.DataFrame([s]).to_csv(RESULTS / "test_metrics.csv", index=False)

    # same scores by borough and by hour of day: is the 80% range honest everywhere?
    groups = []
    for col in ["borough", "hour_of_day"]:
        for key, idx in rows.groupby(col).indices.items():
            groups.append({"group_by": col, "group": key,
                           **quantile_scores(y[idx], pk[idx], q[idx], naive[idx])})
    pd.DataFrame(groups).to_csv(RESULTS / "test_by_group.csv", index=False)

    # save the forecasts in the format from Notion: one row per zone, hour and quantile,
    # in pickups (not log). Section 5's LP reads this file.
    n = len(rows)
    out = pd.DataFrame({
        "service": "yellow",
        "zone": np.tile(rows.zone.to_numpy(), 3),
        "forecast_origin": np.tile(rows.hour.to_numpy(), 3),  # forecast made right at the hour boundary
        "hour": np.tile(rows.hour.to_numpy(), 3),
        "model_id": f"xgb_quantile_{choice['candidate']}",
        "quantile": np.repeat(QUANTILES, n),
        "pickups": np.maximum(np.expm1(q.T.ravel()), 0).astype("float32"),
    })
    out.to_parquet(RESULTS / "demand_test_quantiles.parquet", index=False)
    print(pd.Series(s).round(4).to_string())


if __name__ == "__main__":
    stages = {"validate": validate, "test": test}
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit("usage: python -m src.quantile validate|test")
    RESULTS.mkdir(parents=True, exist_ok=True)
    stages[sys.argv[1]]()
