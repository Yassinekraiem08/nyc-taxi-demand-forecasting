"""Error measures for any model on the panel, so every workstream scores alike.

A forecast is on the log scale, like y = log(1 + pickups); a model that predicts
pickups passes np.log1p(forecast). Pickup-scale errors use max(exp(forecast) - 1, 0).
MASE divides a model's MAE by the MAE of the seasonal naive forecast,
log(1 + lag_168_yellow), on the same rows: below 1 beats last week's count.

    from src.data import read_panel, folds
    from src.evaluate import score
    for name, train, evr in folds(read_panel([path_2023])):
        print(name, score(evr, my_model(train, evr)))
"""
import numpy as np
import pandas as pd


def seasonal_naive(df, service="yellow"):
    """Same zone and hour one week earlier."""
    return np.log1p(df[f"lag_168_{service}"].to_numpy(np.float64))


def to_pickups(y_log):
    return np.maximum(np.expm1(y_log), 0)


def mae(actual, pred):
    return float(np.mean(np.abs(actual - pred)))


def rmse(actual, pred):
    return float(np.sqrt(np.mean((actual - pred) ** 2)))


def mase(actual, pred, naive):
    return mae(actual, pred) / mae(actual, naive)


def score(evr, pred, service="yellow"):
    """MAE, RMSE and MASE on the log scale and in pickups for log-scale forecasts
    pred of the rows evr (which need y, pickups and lag_168_<service>)."""
    y, pk = evr.y.to_numpy(), evr.pickups.to_numpy()
    naive = seasonal_naive(evr, service)
    p, r = to_pickups(pred), to_pickups(naive)
    return {"mae_log": mae(y, pred), "rmse_log": rmse(y, pred),
            "mase_log": mase(y, pred, naive),
            "mae_pickups": mae(pk, p), "rmse_pickups": rmse(pk, p),
            "mase_pickups": mase(pk, p, r), "n": len(y)}


def by_group(evr, preds, groups):
    """MAE and MASE of every model in preds (which includes "seasonal_naive") within
    each group of rows."""
    y, pk, rows = evr.y.to_numpy(), evr.pickups.to_numpy(), []
    for key, idx in pd.Series(groups).groupby(groups).indices.items():
        for m, p in preds.items():
            rows.append({"group": key, "model": m, "n": len(idx),
                         "mean_pickups": pk[idx].mean(),
                         "mae_log": np.abs(y[idx] - p[idx]).mean(),
                         "mae_pickups": np.abs(pk[idx] - to_pickups(p[idx])).mean()})
    out = pd.DataFrame(rows)
    naive = out[out.model == "seasonal_naive"].set_index("group")
    out["mase_log"] = out.mae_log / out.group.map(naive.mae_log)
    out["mase_pickups"] = out.mae_pickups / out.group.map(naive.mae_pickups)
    return out
