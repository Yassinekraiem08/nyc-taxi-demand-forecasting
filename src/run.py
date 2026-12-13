"""Validation on 2023, the 2024 test, and the month-by-month refit.

    python -m src.run validate   five expanding folds on 2023; fixes every choice
    python -m src.run test       refit on all of 2023 with those choices; score 2024 once
    python -m src.run monthly    refit before each 2024 month; reported apart from the test
    python -m src.run predict    per-row forecasts on the folds and on 2024, at those choices

The two panel files are read from the folder named by TAXI_PANEL_DIR. Tables and
plots go to results/.
"""
import os
import sys
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import START, drop_dst, feature_columns, folds, hours_between, read_panel
from .evaluate import by_group, score, seasonal_naive
from .models import Design, LinearFit, historical_mean

RESULTS = Path(__file__).resolve().parents[1] / "results"
TRAIN_FILE = "panel_2023-01_2023-12.parquet"
TEST_FILE = "panel_2024-01_2024-12.parquet"
FEATURE_SETS = ("yellow_only", "combined")
TRANSFORMS = ("raw", "log1p")
ALPHAS = np.logspace(-6, 0, 31)
METRICS = ["mae_log", "rmse_log", "mase_log", "mae_pickups", "rmse_pickups", "mase_pickups"]
MODELS = ["seasonal_naive", "historical_mean"] + [
    f"{m}_{fs}" for m in ("linear_regression", "lasso", "lasso_1se") for fs in FEATURE_SETS]


def panel(*names):
    return read_panel([Path(os.environ["TAXI_PANEL_DIR"]) / n for n in names])


def fit(train, feature_set, transform):
    return LinearFit(train, Design(*feature_columns(feature_set), transform))


def label(name):
    for a, b in (("linear_regression", "linear regression"), ("lasso_1se", "Lasso one-SE"),
                 ("lasso", "Lasso"), ("_yellow_only", ", yellow only"),
                 ("_combined", ", combined"), ("_", " ")):
        name = name.replace(a, b)
    return name


def save(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS / "plots" / name, dpi=150)
    plt.close(fig)


# ---- validation ------------------------------------------------------------------

def choose(sweep):
    """For each model and feature set, the count transform (and Lasso alpha) with the
    lowest mean validation MAE of log(1 + pickups). The one-SE alpha is the largest
    alpha, same transform, whose mean MAE is within one standard error of that minimum."""
    mean = (sweep.groupby(["model", "feature_set", "count_transform", "alpha"], dropna=False)
            .mae_log.agg(["mean", "std", "size"]).reset_index())
    mean["se"] = mean["std"] / np.sqrt(mean["size"])
    rows = []
    for (m, fs), g in mean.groupby(["model", "feature_set"]):
        best = g.loc[g["mean"].idxmin()]
        same = g[g.count_transform == best.count_transform]
        rows.append({"model": m, "feature_set": fs, "count_transform": best.count_transform,
                     "alpha": best.alpha,
                     "alpha_1se": (same[same["mean"] <= best["mean"] + best.se].alpha.max()
                                   if m == "lasso" else np.nan),
                     "cv_mae_log": best["mean"], "cv_mae_log_se": best.se})
    return pd.DataFrame(rows)


def validate():
    df = panel(TRAIN_FILE)
    sweep, done = [], []
    for name, train, evr in folds(df):
        preds = {"seasonal_naive": seasonal_naive(evr),
                 "historical_mean": historical_mean(train, evr)}
        fits = {}
        for fs in FEATURE_SETS:
            for tr in TRANSFORMS:
                lf = fit(train, fs, tr)
                ols, path = lf.ols(), lf.lasso(ALPHAS)
                base = {"fold": name, "feature_set": fs, "count_transform": tr}
                sweep.append({**base, "model": "linear_regression", "alpha": np.nan,
                              "nonzero": len(ols), **score(evr, lf.predict(evr, ols))})
                p = lf.predict(evr, path, dtype=np.float32)
                for j, a in enumerate(ALPHAS):
                    sweep.append({**base, "model": "lasso", "alpha": a,
                                  "nonzero": int((path[:, j] != 0).sum()),
                                  **score(evr, p[:, j].astype(np.float64))})
                fits[(fs, tr)] = (lf, ols, path)
        done.append((name, evr, preds, fits))
        print(f"{name}: train {len(train):,} rows, validate {len(evr):,}", flush=True)

    sweep = pd.DataFrame(sweep)
    choice = choose(sweep)
    choice.to_csv(RESULTS / "selection.csv", index=False)
    means = (sweep.groupby(["model", "feature_set", "count_transform", "alpha"], dropna=False)
             .agg(**{c: (c, "mean") for c in [*METRICS, "nonzero"]},
                  mae_log_se=("mae_log", lambda v: v.std() / np.sqrt(len(v))))
             .reset_index())
    means.to_csv(RESULTS / "validation_sweep.csv", index=False)

    rows = []
    for name, evr, preds, fits in done:
        for r in choice.itertuples():
            lf, ols, path = fits[(r.feature_set, r.count_transform)]
            if r.model == "linear_regression":
                preds[f"linear_regression_{r.feature_set}"] = lf.predict(evr, ols)
                continue
            for model, a in (("lasso", r.alpha), ("lasso_1se", r.alpha_1se)):
                j = np.flatnonzero(np.isclose(ALPHAS, a))[0]
                preds[f"{model}_{r.feature_set}"] = lf.predict(evr, path[:, j])
        rows += [{"fold": name, "model": m, **score(evr, preds[m])} for m in MODELS]
    by_fold = pd.DataFrame(rows)
    by_fold.to_csv(RESULTS / "validation_by_fold.csv", index=False)
    summary = (by_fold.groupby("model", sort=False)
               .agg(**{c: (c, "mean") for c in METRICS}, mae_log_sd=("mae_log", "std"),
                    mae_pickups_sd=("mae_pickups", "std"), n=("n", "sum")).reset_index())
    summary.to_csv(RESULTS / "validation_summary.csv", index=False)
    print(choice.to_string(index=False), summary[["model", "mae_log", "mae_pickups"]]
          .round(4).to_string(index=False), sep="\n")
    plot_alpha(means, choice, summary)
    plot_models(summary, by_fold)


# ---- test ------------------------------------------------------------------------

def test():
    if not (RESULTS / "selection.csv").is_file():
        sys.exit("run validate first: the test only uses choices fixed on the folds")
    choice = pd.read_csv(RESULTS / "selection.csv")
    train = panel(TRAIN_FILE)
    evr, dropped = drop_dst(panel(TEST_FILE))
    print(f"train {len(train):,} rows (2023), test {len(evr):,} rows (2024, "
          f"{dropped} daylight-saving rows left out)", flush=True)
    preds = {"seasonal_naive": seasonal_naive(evr),
             "historical_mean": historical_mean(train, evr)}
    fits = {}
    for r in choice.itertuples():
        key = (r.feature_set, r.count_transform)
        if key not in fits:                       # LR and Lasso share one design
            fits[key] = fit(train, *key)
        lf = fits[key]
        if r.model == "linear_regression":
            preds[f"linear_regression_{r.feature_set}"] = lf.predict(evr, lf.ols())
            continue
        b, b_1se = lf.lasso([r.alpha])[:, 0], lf.lasso([r.alpha_1se])[:, 0]
        preds[f"lasso_{r.feature_set}"] = lf.predict(evr, b)
        preds[f"lasso_1se_{r.feature_set}"] = lf.predict(evr, b_1se)
        if r.cv_mae_log == choice[choice.model == "lasso"].cv_mae_log.min():
            pd.DataFrame({"column": lf.design.names, "lasso": b, "lasso_1se": b_1se,
                          "ols": lf.ols()}).sort_values("lasso", key=abs, ascending=False) \
                .to_csv(RESULTS / f"lasso_coefficients_{r.feature_set}.csv", index=False)
    metrics = pd.DataFrame([{"model": m, **score(evr, preds[m])} for m in MODELS])
    metrics.to_csv(RESULTS / "test_metrics.csv", index=False)
    print(metrics[["model", "mae_log", "mase_log", "mae_pickups", "mase_pickups"]]
          .round(4).to_string(index=False), flush=True)
    preds = {m: preds[m] for m in MODELS}
    by_group(evr, preds, evr.hour_of_day.to_numpy()).to_csv(
        RESULTS / "test_error_by_hour.csv", index=False)
    by_group(evr, preds, evr.borough.astype(str).to_numpy()).to_csv(
        RESULTS / "test_error_by_borough.csv", index=False)
    plot_hour(pd.read_csv(RESULTS / "test_error_by_hour.csv"))


# ---- month-by-month refit ----------------------------------------------------------

def monthly():
    """Linear regression and the Lasso at the chosen settings, refit at the start of
    each 2024 month on every row before it, next to the single fit on 2023."""
    if not (RESULTS / "test_metrics.csv").is_file():
        sys.exit("run test first: the monthly refit is reported after the main result")
    choice = pd.read_csv(RESULTS / "selection.csv")
    df = panel(TRAIN_FILE, TEST_FILE)
    rows, single, pooled, scored = [], {}, {}, []
    for start, end in pairwise(pd.date_range("2024-01-01", "2025-01-01", freq="MS")):
        train = hours_between(df, START, start)
        evr, _ = drop_dst(hours_between(df, start, end))
        scored.append(evr[["y", "pickups", "lag_168_yellow"]])
        month = f"{start:%Y-%m}"
        rows.append({"month": month, "model": "seasonal_naive", "fit": "none", "n_train": 0,
                     **score(evr, seasonal_naive(evr))})
        fits = {}
        for r in choice.itertuples():
            key, name = (r.feature_set, r.count_transform), f"{r.model}_{r.feature_set}"
            if key not in fits:
                fits[key] = fit(train, *key)
            lf = fits[key]
            b = lf.ols() if r.model == "linear_regression" else lf.lasso([r.alpha])[:, 0]
            single.setdefault(name, (lf, b))      # January's fit is the fit on all of 2023
            for how, (f, coef) in (("single", single[name]), ("monthly", (lf, b))):
                p = f.predict(evr, coef)
                pooled.setdefault((name, how), []).append(p)
                rows.append({"month": month, "model": name, "fit": how, "n_train": f.n,
                             **score(evr, p)})
        print(f"{month}: train {len(train):,} rows, scored {len(evr):,}", flush=True)
    year = pd.concat(scored, ignore_index=True)
    for (name, how), parts in pooled.items():
        rows.append({"month": "all", "model": name, "fit": how,
                     **score(year, np.concatenate(parts))})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "monthly_refit.csv", index=False)
    plot_monthly(table)


# ---- per-row predictions -----------------------------------------------------------

EXPORTED = ["seasonal_naive", "historical_mean", "linear", "lasso"]


def forecasts(train, evr, choice, path):
    """Log-scale forecasts for the rows evr, with the yellow-only linear regression and
    Lasso at the settings in choice. path=True takes the Lasso from the full alpha path,
    as the folds were scored."""
    out = {"seasonal_naive": seasonal_naive(evr),
           "historical_mean": historical_mean(train, evr)}
    fits = {}
    for r in choice[choice.feature_set == "yellow_only"].itertuples():
        if r.count_transform not in fits:
            fits[r.count_transform] = fit(train, "yellow_only", r.count_transform)
        lf = fits[r.count_transform]
        if r.model == "linear_regression":
            out["linear"] = lf.predict(evr, lf.ols())
        else:
            b = lf.lasso(ALPHAS)[:, np.isclose(ALPHAS, r.alpha)] if path else lf.lasso([r.alpha])
            out["lasso"] = lf.predict(evr, b[:, 0])
    return out


def table(evr, preds, **key):
    out = pd.DataFrame({"zone": evr.zone.to_numpy(), "hour": evr.hour.to_numpy(), **key,
                        "y": evr.y.to_numpy(np.float32), "pickups": evr.pickups.to_numpy()})
    for m in EXPORTED:
        out[m] = preds[m].astype(np.float32)
    return out


def predict():
    """Per-row forecasts for joining with other models: out of fold on the five folds,
    and from the fit on all of 2023 for the 2024 test rows."""
    if not (RESULTS / "selection.csv").is_file():
        sys.exit("run validate first: predictions use the choices fixed on the folds")
    choice = pd.read_csv(RESULTS / "selection.csv")
    train = panel(TRAIN_FILE)
    parts = []
    for name, tr, evr in folds(train):
        parts.append(table(evr, forecasts(tr, evr, choice, path=True), fold=name))
        print(f"{name}: {len(evr):,} rows", flush=True)
    pd.concat(parts, ignore_index=True).to_parquet(
        RESULTS / "predictions_validation.parquet", index=False)
    evr, _ = drop_dst(panel(TEST_FILE))
    table(evr, forecasts(train, evr, choice, path=False)).to_parquet(
        RESULTS / "predictions_test.parquet", index=False)
    print(f"test: {len(evr):,} rows", flush=True)


# ---- plots -------------------------------------------------------------------------

def plot_alpha(means, choice, summary):
    lasso = means[means.model == "lasso"]
    base = summary.set_index("model").mae_log
    low = lasso[lasso.alpha <= 1e-5].mae_log
    lo, hi = min(low.min(), base.historical_mean), max(low.max(), base.seasonal_naive)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, fs in zip(axs, FEATURE_SETS):
        c = choice[(choice.model == "lasso") & (choice.feature_set == fs)].iloc[0]
        for tr, ls in zip(TRANSFORMS, ["--", "-"]):
            s = lasso[(lasso.feature_set == fs) & (lasso.count_transform == tr)]
            ax.plot(s.alpha, s.mae_log, ls=ls, marker="o", ms=2.5, color="#2a8a57",
                    label=f"count features {tr}")
            if tr == c.count_transform:
                ax.fill_between(s.alpha, s.mae_log - s.mae_log_se, s.mae_log + s.mae_log_se,
                                color="#2a8a57", alpha=0.15, lw=0, label="one standard error")
        ax.axvline(c.alpha, color="k", lw=0.8, label="chosen alpha")
        ax.axvline(c.alpha_1se, color="k", lw=0.8, ls=":", label="one-SE alpha")
        ax.axhline(base.historical_mean, color="#c77c2e", ls="-.", lw=1, label="historical mean")
        ax.axhline(base.seasonal_naive, color="#8c8c8c", ls="-.", lw=1, label="seasonal naive")
        ax.set(xscale="log", xlabel="Lasso alpha", title=f"{label(fs)} features",
               ylim=(lo - 0.15 * (hi - lo), hi + 0.15 * (hi - lo)))
    axs[0].set_ylabel("validation MAE of log(1 + pickups)")
    axs[0].legend(fontsize=7, loc="center left", handlelength=3.5)
    save(fig, "validation_alpha.png")


def plot_models(summary, by_fold):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, metric in zip(axs, ["mae_log", "mae_pickups"]):
        for k, m in enumerate(MODELS):
            colour = "#8c8c8c" if k < 2 else "#2f6fb0"
            folds = by_fold[by_fold.model == m][metric]
            ax.scatter(folds, [k] * len(folds), s=20, facecolors="none", edgecolors=colour)
            mean = summary.set_index("model").loc[m, metric]
            ax.scatter([mean], [k], s=38, color=colour, zorder=3)
            ax.annotate(f"{mean:.4f}", (mean, k), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=7)
        ax.set_xlabel(f"validation MAE, {'log(1 + pickups)' if metric == 'mae_log' else 'pickups'}")
    axs[0].set_yticks(range(len(MODELS)), [label(m) for m in MODELS], fontsize=8)
    axs[0].set_ylim(len(MODELS) - 0.4, -0.9)
    fig.suptitle("Five validation folds (dot: mean, circles: each fold)", fontsize=11)
    save(fig, "validation_models.png")


def plot_hour(table):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for ax, metric in zip(axs, ["mase_log", "mase_pickups"]):
        for m in MODELS[1:6]:
            s = table[table.model == m]
            ax.plot(s.group, s[metric], ls="--" if m.endswith("combined") else "-",
                    color="#c77c2e" if m == "historical_mean" else
                    "#2f6fb0" if m.startswith("linear") else "#2a8a57", label=label(m))
        ax.axhline(1, color="#8c8c8c", lw=0.8)
        ax.set(xlabel="hour of day",
               ylabel=f"MASE, {'log scale' if metric == 'mase_log' else 'pickups'} (1 = seasonal naive)")
    axs[0].legend(fontsize=7)
    fig.suptitle("2024 test error by hour of day (linear regression, yellow only, lies "
                 "under the Lasso, yellow only)", fontsize=11)
    save(fig, "test_mase_by_hour.png")


def plot_monthly(table):
    fig, ax = plt.subplots(figsize=(7, 4))
    for fs, colour in zip(FEATURE_SETS, ["#2a8a57", "#2f6fb0"]):
        for how, ls in (("single", "-"), ("monthly", "--")):
            s = table[(table.model == f"lasso_{fs}") & (table.fit == how)
                      & (table.month != "all")]
            ax.plot(pd.to_datetime(s.month).dt.strftime("%b"), s.mae_log, ls=ls, marker="o",
                    ms=3, color=colour, label=f"Lasso{label('_' + fs)}, "
                    + ("fit once on 2023" if how == "single" else "refit each month"))
    ax.set(xlabel="2024 month", ylabel="test MAE of log(1 + pickups)")
    ax.legend(fontsize=7, handlelength=3.5)
    save(fig, "monthly_refit.png")


if __name__ == "__main__":
    stages = {"validate": validate, "test": test, "monthly": monthly, "predict": predict}
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit("usage: python -m src.run validate|test|monthly|predict")
    (RESULTS / "plots").mkdir(parents=True, exist_ok=True)
    stages[sys.argv[1]]()
