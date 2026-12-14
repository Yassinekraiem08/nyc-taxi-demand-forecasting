# Section 5 - runs the whole thing:
#   python -m src.repositioning.run forecasts  -> gather every model's forecasts for the test hours
#   python -m src.repositioning.run evaluate   -> solve the LP for every hour x model x scenario
#   python -m src.repositioning.run plots      -> charts + summary table for the report
# PANEL_DIR = folder with panel_2024-01_2024-12.parquet (and taxi_zones.zip for real distances)

import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from .costs import cost_matrix
from .forecasts import (
    load_extra_models,
    make_forecasts,
    make_placeholders,
    read,
    team_forecasts,
)
from .lp import operational_score, solve_hour

PANEL_DIR = Path(os.environ.get("PANEL_DIR", "."))
RESULTS = Path(__file__).resolve().parents[2] / "results" / "repositioning"
EXTRA_DIR = RESULTS / "extra_models"  # where the GNN (or any other model) file goes

# 4 test weeks of 2024, one per season (Monday 00:00 -> Sunday 23:00). 4 x 168 = 672 hours.
# none of them has a daylight-saving switch in it, so no hour needs to be dropped.
WEEKS = ["2024-01-08", "2024-04-08", "2024-07-08", "2024-10-07"]

# scenarios = different assumptions we try, all with the same forecasts:
#   rho    = how many empty miles one served ride is worth
#   supply = multiply the free cars by this (0.8 = fewer cars out, 1.2 = more)
SCENARIOS = [
    {"rho": 2.0, "supply": 1.0},
    {"rho": 5.0, "supply": 1.0},   # the main one
    {"rho": 10.0, "supply": 1.0},
    {"rho": 5.0, "supply": 0.8},
    {"rho": 5.0, "supply": 1.2},
]


def test_hours():
    return pd.DatetimeIndex(np.concatenate(
        [pd.date_range(w, periods=168, freq="h") for w in WEEKS]))


def forecasts():
    t = time.time()
    hours = test_hours()
    test = read(PANEL_DIR / "panel_2024-01_2024-12.parquet", hours)
    fc = make_forecasts(test, team_forecasts(hours))
    make_placeholders(fc, EXTRA_DIR)  # only writes a placeholder if there's no real file
    fc = load_extra_models(fc, EXTRA_DIR)
    fc.to_parquet(RESULTS / "forecasts.parquet", index=False)
    print(f"forecasts for {fc.hour.nunique()} hours x {fc.zone.nunique()} zones "
          f"in {time.time() - t:.0f}s")


def models_in(fc):
    return [c[5:] for c in fc.columns if c.startswith("pred_")]


def one_hour(args):
    # everything for ONE hour: every scenario, every model. runs in its own process.
    hour, h, cost, models = args
    actual = h.pickups_yellow.to_numpy(float)  # the real pickups, only used for scoring
    rows = []
    for sc in SCENARIOS:
        # supply = cars that dropped someone off in the zone in the last hour (x scenario factor)
        supply = sc["supply"] * h.dropoffs_lag_1_yellow.to_numpy(float)
        base = {"hour": hour, "rho": sc["rho"], "supply_factor": sc["supply"]}

        # "do nothing" = no car moves. x is diagonal: every car stays in its zone
        rows.append({**base, "model": "do_nothing", "mae_log": np.nan,
                     **operational_score(np.diag(supply), supply, actual, cost, sc["rho"])})

        for m in models:
            # 1) plan with the PREDICTED demand ...
            x, _, _ = solve_hour(h[f"pred_{m}"].to_numpy(), supply, cost, sc["rho"])
            # 2) ... then check the plan with the REAL demand
            rows.append({**base, "model": m, "mae_log": h[f"abs_err_log_{m}"].mean(),
                         **operational_score(x, supply, actual, cost, sc["rho"])})
    return rows


def evaluate():
    fc = pd.read_parquet(RESULTS / "forecasts.parquet")
    boroughs = fc.drop_duplicates("zone").set_index("zone").borough.astype(str)
    cost, how = cost_matrix(boroughs, PANEL_DIR / "taxi_zones.zip")
    print("cost =", how)
    models = models_in(fc)

    jobs = [(hour, h.sort_values("zone"), cost, models) for hour, h in fc.groupby("hour", sort=True)]
    rows, t = [], time.time()
    with Pool() as pool:  # hours are independent, so we spread them over all CPU cores
        for k, r in enumerate(pool.imap(one_hour, jobs, chunksize=4)):
            rows += r
            if k % 96 == 95:
                print(f"{k + 1} of {len(jobs)} hours done, {time.time() - t:.0f}s", flush=True)

    out = pd.DataFrame(rows)
    out["cost_source"] = how
    out.to_parquet(RESULTS / "ops_results.parquet", index=False)
    summarize(out)


def summarize(out):
    # add up all 672 hours for each scenario + model
    s = (out.groupby(["rho", "supply_factor", "model"])
         .agg(mae_log=("mae_log", "mean"), rides=("rides", "sum"), unmet=("unmet", "sum"),
              empty_miles=("empty_miles", "sum"), total_cost=("total_cost", "sum"))
         .reset_index())
    s["service_rate"] = 1 - s.unmet / s.rides
    s.to_csv(RESULTS / "ops_summary.csv", index=False)
    print(s.round(3).to_string(index=False))


def plots():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = pd.read_parquet(RESULTS / "ops_results.parquet")
    s = pd.read_csv(RESULTS / "ops_summary.csv")
    (RESULTS / "plots").mkdir(exist_ok=True)
    main = s[(s.rho == 5) & (s.supply_factor == 1)]

    # chart 1 - the main question: smaller forecast error -> fewer unmet rides?
    pts = main[main.model != "do_nothing"]
    ph = pts.model.str.endswith("PLACEHOLDER")
    nothing = main[main.model == "do_nothing"].unmet.iloc[0]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.scatter(pts.mae_log[~ph], pts.unmet[~ph] / 1000, color="#2f6fb0", zorder=3)
    ax.scatter(pts.mae_log[ph], pts.unmet[ph] / 1000, facecolors="none", edgecolors="#c0392b",
               zorder=3, label="PLACEHOLDER (copy of lasso, not a real result)")
    for r in pts.itertuples():
        ax.annotate(r.model, (r.mae_log, r.unmet / 1000), xytext=(5, 4),
                    textcoords="offset points", fontsize=7)
    ax.axhline(nothing / 1000, color="#8c8c8c", ls="--", lw=1)
    ax.annotate("do nothing (no repositioning)", (pts.mae_log.max(), nothing / 1000),
                xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8, color="#555")
    ax.set(xlabel="forecast error: MAE of log(1 + pickups)",
           ylabel="unmet rides with REAL demand (thousands)",
           title="Better forecasts -> fewer unmet rides? (rho = 5 miles, normal supply)")
    if ph.any():
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(RESULTS / "plots" / "accuracy_vs_unmet.png", dpi=150)
    plt.close(fig)

    # chart 2 - picking rho: fewer unmet rides vs more empty miles
    pick = [m for m in ["perfect", "xgb", "quantile_q90", "lasso", "seasonal_naive"] if m in set(s.model)]
    r = s[(s.supply_factor == 1) & s.model.isin(pick)]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for m, g in r.groupby("model"):
        axs[0].plot(g.rho, g.unmet / 1000, marker="o", label=m)
        axs[1].plot(g.rho, g.empty_miles / 1000, marker="o", label=m)
    axs[0].set(xlabel="rho (miles one ride is worth)", ylabel="unmet rides (thousands)")
    axs[1].set(xlabel="rho (miles one ride is worth)", ylabel="empty miles driven (thousands)")
    axs[0].legend(fontsize=8)
    fig.suptitle("Choosing rho: a trade-off between unmet rides and empty driving")
    fig.tight_layout()
    fig.savefig(RESULTS / "plots" / "rho_tradeoff.png", dpi=150)
    plt.close(fig)

    # chart 3 - share of real rides served at each hour of the day
    d = out[(out.rho == 5) & (out.supply_factor == 1)].copy()
    d["hod"] = pd.to_datetime(d.hour).dt.hour
    g = d.groupby(["hod", "model"])[["served", "rides"]].sum().reset_index()
    g["rate"] = g.served / g.rides
    fig, ax = plt.subplots(figsize=(8, 4))
    for m in [m for m in ["perfect", "xgb", "quantile_q90", "lasso", "seasonal_naive", "do_nothing"]
              if m in set(g.model)]:
        gg = g[g.model == m]
        ax.plot(gg.hod, gg.rate, marker=".", label=m)
    ax.set(xlabel="hour of day", ylabel="share of real rides served",
           title="Service rate over the day (rho = 5, normal supply)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "plots" / "service_by_hour.png", dpi=150)
    plt.close(fig)
    print("plots in", RESULTS / "plots")


if __name__ == "__main__":
    stages = {"forecasts": forecasts, "evaluate": evaluate, "plots": plots}
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit("usage: python -m src.repositioning.run forecasts|evaluate|plots")
    RESULTS.mkdir(parents=True, exist_ok=True)
    stages[sys.argv[1]]()
