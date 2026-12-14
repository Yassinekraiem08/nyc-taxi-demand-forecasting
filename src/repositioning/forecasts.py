# Section 5 - collect everyone's demand forecasts for the test hours, one column per model.
# The LP needs PICKUPS (counts). Section 2 saved log(1 + pickups), so we undo the log with
# pickups = exp(y) - 1 (np.expm1). Section 3 and my quantile model already save pickups.
#
# Models we compare:
#   perfect          -> the real pickups (zero error, the best a forecast could ever do)
#   seasonal_naive   -> same zone, same hour, last week (lag_168). the baseline everyone uses
#   historical_mean, linear, lasso -> Section 2 (results/predictions_test.parquet)
#   rf, xgb          -> Section 3 (results/final/demand_test/)
#   quantile_q50, quantile_q90 -> my quantile model (results/quantile/), median and high guess
#   noisy_0.25/0.5/1.0 -> real pickups + random error I add on purpose. it's an "accuracy
#                       ladder": same everything, only the error size changes
#   gnn_PLACEHOLDER  -> slot for Section 4 until Jeanne's forecasts are in. it's a COPY of
#                       lasso, so never report its numbers

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
PART2 = REPO / "results" / "predictions_test.parquet"                   # log(1 + pickups)
PART3 = REPO / "results" / "final" / "demand_test"                       # pickups
QUANT = REPO / "results" / "quantile" / "demand_test_quantiles.parquet"  # pickups

# the panel columns part 5 needs
COLS = ["zone", "borough", "zone_name", "hour", "pickups_yellow",
        "lag_168_yellow", "dropoffs_lag_1_yellow"]


def read(path, hours):
    # only the test hours, sorted so every hour is 263 rows in zone order
    df = pd.read_parquet(path, columns=COLS, filters=[("hour", "in", list(hours))])
    return df.sort_values(["hour", "zone"]).reset_index(drop=True)


def team_forecasts(hours):
    # Section 2 + Section 3 (+ my quantiles if they exist) for the test hours, all as log(1 + pickups)
    hours = list(hours)
    p2 = pd.read_parquet(PART2, columns=["zone", "hour", "historical_mean", "linear", "lasso"],
                         filters=[("hour", "in", hours)])
    p3 = pd.read_parquet(PART3, columns=["zone", "hour", "rf_pickups", "xgb_pickups"],
                         filters=[("hour", "in", hours)])
    # Section 3 saved pickups, so put them on the log scale like the others
    p3["rf"] = np.log1p(p3.pop("rf_pickups").astype(np.float64))
    p3["xgb"] = np.log1p(p3.pop("xgb_pickups").astype(np.float64))
    out = p2.merge(p3, on=["zone", "hour"], how="outer")

    if QUANT.is_file():
        q = pd.read_parquet(QUANT, columns=["zone", "hour", "quantile", "pickups"],
                            filters=[("hour", "in", hours)])
        # long -> wide: one column per quantile we use
        for qq, name in [(0.5, "quantile_q50"), (0.9, "quantile_q90")]:
            part = q[np.isclose(q["quantile"], qq)][["zone", "hour", "pickups"]]
            part = part.rename(columns={"pickups": name})
            part[name] = np.log1p(part[name].astype(np.float64))
            out = out.merge(part, on=["zone", "hour"], how="left")
    return out


def make_forecasts(test, team, noise_levels=(0.25, 0.5, 1.0), seed=0):
    rng = np.random.default_rng(seed)
    frame = test.merge(team, on=["zone", "hour"], how="left")
    models = [c for c in team.columns if c not in ("zone", "hour")]
    if frame[models].isna().any().any():
        raise ValueError("a team forecast is missing for some zone-hours of the test weeks")

    y = np.log1p(frame.pickups_yellow.to_numpy(np.float64))  # real value, log scale
    logs = {"perfect": y,
            "seasonal_naive": np.log1p(frame.lag_168_yellow.to_numpy(np.float64))}
    for m in models:
        logs[m] = frame[m].to_numpy(np.float64)
    for k in noise_levels:
        # real value + random noise with size k (on the log scale), can't go below 0
        logs[f"noisy_{k}"] = np.maximum(y + rng.normal(0, k, len(y)), 0)

    out = frame[["hour", "zone", "borough", "zone_name", "pickups_yellow",
                 "dropoffs_lag_1_yellow"]].copy()
    for m, v in logs.items():
        v = np.maximum(v, 0)
        out[f"pred_{m}"] = np.expm1(v)                 # what the LP uses (pickups)
        out[f"abs_err_log_{m}"] = np.abs(v - y)        # error, to put accuracy next to decisions
    return out


def make_placeholders(frame, folder, models=("gnn",)):
    # write a fake forecast file for models that don't exist yet, so the charts and the
    # dashboard already have a slot for them. it's a copy of lasso + a "placeholder" column.
    # when the real file shows up with the same name, it just replaces this one.
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pred = np.log1p(frame["pred_lasso"].to_numpy(np.float64))
    for m in models:
        f = folder / f"{m}.parquet"
        if not f.is_file():
            pd.DataFrame({"zone": frame.zone, "hour": frame.hour, "pred": pred,
                          "placeholder": True}).to_parquet(f, index=False)


def load_extra_models(frame, folder):
    # any other model (e.g. Section 4's GNN): drop <model>.parquet in `folder` with columns
    # zone, hour, pred (= predicted log(1 + pickups) for 2024) and it shows up everywhere
    y = np.log1p(frame.pickups_yellow.to_numpy(np.float64))
    for f in sorted(Path(folder).glob("*.parquet")):
        p = pd.read_parquet(f)
        # placeholders get "_PLACEHOLDER" in their name so nobody mistakes them for results
        m = f.stem + ("_PLACEHOLDER" if "placeholder" in p.columns else "")
        p = p[["zone", "hour", "pred"]].rename(columns={"pred": "_p"})
        frame = frame.merge(p, on=["zone", "hour"], how="left")
        if frame["_p"].isna().any():
            raise ValueError(f"{f.name} is missing some zone-hours of the test weeks")
        logp = np.maximum(frame.pop("_p").to_numpy(np.float64), 0)
        frame[f"pred_{m}"] = np.expm1(logp)
        frame[f"abs_err_log_{m}"] = np.abs(logp - y)
    return frame
