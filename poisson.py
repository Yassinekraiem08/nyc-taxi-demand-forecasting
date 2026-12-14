"""Poisson regression for next-hour yellow pickups. Run: python poisson.py
CV picks the L2 strength on the project's 5 expanding folds (2023); the winner is refit on all of 2023
and scored once on 2024. Metrics are on the project's target scale, ln(1 + pickups)."""
import time

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

OUT = "data/output"
SERVICES = {"yellow_only": ["yellow"], "all_services": ["yellow", "green", "fhvhv", "total"]}
COUNTS = ["lag_1", "lag_2", "lag_3", "lag_24", "lag_168", "roll_3", "roll_24", "same_hour_4wk",
          "dropoffs_lag_1", "dropoffs_roll_3", "nbr_lag_1", "nbr_roll_3"]
CATS = ["zone", "hour_of_day", "day_of_week", "month", "is_holiday"]
WEATHER = ["temp_c_prev", "precip_mm_prev", "snow_cm_prev", "wind_kmh_prev"]
ALPHAS = {"yellow_only": [1e-4, 1e-2], "all_services": None}  # None: reuse yellow_only's pick (each fit ~10-25 min)


def load(path, services):
    df = pd.read_parquet(path)
    X = df[CATS + WEATHER].copy()
    for s in services:
        for c in COUNTS:
            X[f"{c}_{s}"] = np.log1p(df[f"{c}_{s}"])  # log link: log of past counts = multiplicative effect
        X[f"trend_{s}"] = X[f"roll_3_{s}"] - X[f"roll_24_{s}"]  # trend on the log scale, so it stays signed
        X[f"minutes_roll_3_{s}"] = df[f"minutes_roll_3_{s}"]
        X[f"mph_roll_3_{s}"] = df[f"mph_roll_3_{s}"]
    return X, df["pickups_yellow"], df["target_yellow"], df["lag_168_yellow"], df["month"], df["borough"]


def model(X, alpha):
    num = [c for c in X.columns if c not in CATS]
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATS),
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num)])
    # lbfgs stalls at 1000 iterations here; Newton converges in ~10
    return make_pipeline(prep, PoissonRegressor(alpha=alpha, solver="newton-cholesky", max_iter=100))


def point(mu, how):
    """Turn predicted mean pickups into one number on the ln(1 + pickups) scale."""
    if how == "mean":  # ln(1 + expected pickups)
        return np.log1p(mu)
    if how == "median":  # ln(1 + median pickups): MAE-optimal if the counts really are Poisson
        return np.log1p(poisson.median(mu))
    # expected ln(1 + pickups) under Poisson(mu); 2nd-order approximation where the sum would be long
    k = np.arange(200)[:, None]
    small = (poisson.pmf(k, np.minimum(mu, 50)) * np.log1p(k)).sum(0)
    return np.where(mu < 50, small, np.log1p(mu) - mu / (2 * (1 + mu) ** 2))


FORECASTS = ["mean", "expected_log", "median"]


def scores(target, pred, lag168):
    base_mae = np.abs(target - np.log1p(lag168)).mean()
    mae = np.abs(target - pred).mean()
    return dict(MAE=mae, RMSE=np.sqrt(((target - pred) ** 2).mean()), MASE=mae / base_mae)


def main():
    rows, folds, best_alpha = [], [], None
    for name, services in SERVICES.items():
        X, y, target, lag168, month, _ = load(f"{OUT}/panel_2023-01_2023-12.parquet", services)
        for alpha in ALPHAS[name] or [best_alpha]:
            for k in range(7, 12):  # validate Jul..Nov, train on every earlier 2023 month
                tr, va = month < k, month == k
                t0 = time.time()
                m = model(X, alpha).fit(X[tr], y[tr])
                mu = m.predict(X[va])
                for how in FORECASTS:
                    folds.append(dict(features=name, alpha=alpha, val_month=k, forecast=how,
                                      **scores(target[va], point(mu, how), lag168[va])))
                print(f"{name} alpha={alpha:g} val month {k}: {time.time() - t0:.0f}s, MASE "
                      + ", ".join(f"{f['forecast']} {f['MASE']:.4f}" for f in folds[-3:]), flush=True)
        cv = pd.DataFrame(folds).query("features == @name").groupby(["alpha", "forecast"]).MASE.mean()
        alpha, how = cv.idxmin()
        best_alpha = best_alpha or alpha

        t0 = time.time()
        m = model(X, alpha).fit(X, y)
        train_s = time.time() - t0
        del X
        Xt, _, tt, lt, _, borough = load(f"{OUT}/panel_2024-01_2024-12.parquet", services)
        t0 = time.time()
        pred = point(m.predict(Xt), how)
        pred_s = time.time() - t0
        rows.append(dict(features=name, alpha=alpha, forecast=how, cv_MASE=cv.min(), **scores(tt, pred, lt),
                         train_s=round(train_s), predict_s=round(pred_s, 1),
                         converged=m[-1].n_iter_ < m[-1].max_iter))
        err = pd.DataFrame({"borough": borough, "abs_err": np.abs(tt - pred),
                            "base_err": np.abs(tt - np.log1p(lt))}).groupby("borough").mean()
        err["MASE"] = err.abs_err / err.base_err
        print(f"\n{name}: 2024 test by borough\n{err.round(3)}\n", flush=True)
        pd.DataFrame(folds).to_csv(f"{OUT}/poisson_cv.csv", index=False)

    res = pd.DataFrame(rows)
    print(res.round(4).to_string(index=False))
    res.to_csv(f"{OUT}/poisson_results.csv", index=False)


if __name__ == "__main__":
    # self-checks: the baseline scored against itself is MASE 1; the 3 forecasts agree for large counts
    assert scores(pd.Series([0.0, 1.0, 2.0]), np.log1p([1, 0, 3]), pd.Series([1, 0, 3]))["MASE"] == 1
    big = np.array([500.0])
    assert all(abs(point(big, h)[0] - np.log1p(500)) < 0.01 for h in FORECASTS)
    assert point(np.array([0.2]), "median")[0] == 0 and point(np.array([0.2]), "expected_log")[0] < np.log1p(0.2)
    main()
