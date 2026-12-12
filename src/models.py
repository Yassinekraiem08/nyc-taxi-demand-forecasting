"""Historical mean, linear regression and the Lasso, with the preprocessing for the
linear models. Every model predicts y = log(1 + pickups). The seasonal naive lives in
evaluate.py, since MASE is measured against it.
"""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import lasso_path
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import WEATHER

CHUNK = 50_000
SPEED = ("minutes_roll_3_", "mph_roll_3_")
MAX_ITER = 100_000   # coordinate-descent passes per call to lasso_path
TOL = 1e-6           # duality gap tolerance, relative to ||z||^2 as in sklearn
MAX_ROUNDS = 50


def historical_mean(train, evr):
    """Training mean of y for each zone, day of week and hour of day."""
    cell = ["zone", "day_of_week", "hour_of_day"]
    table = train.groupby(cell).y.mean().rename("pred").reset_index()
    return evr[cell].merge(table, on=cell, how="left").pred.to_numpy(np.float64)


class Design:
    """Turns panel rows into the scaled matrix X. Everything is learned on the
    training rows only: the medians for blank minutes and mph, the one-hot
    categories and the column means and standard deviations."""

    def __init__(self, numeric, categorical, count_transform):
        self.numeric, self.categorical = list(numeric), list(categorical)
        self.count_transform = count_transform
        self.speed = [c for c in self.numeric if c.startswith(SPEED)]
        # weather, holiday and the minutes/mph columns are not counts
        self.counts = [c for c in self.numeric if c not in self.speed
                       and c not in WEATHER and c != "is_holiday"]

    def fit(self, train):
        self.imputer = SimpleImputer(strategy="median", add_indicator=True)
        self.imputer.fit(train[self.speed])
        blank = [f"blank_{self.speed[i]}" for i in self.imputer.indicator_.features_]
        self.enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                 dtype=np.float32).fit(train[self.categorical])
        self.names = (self.numeric + blank
                      + list(self.enc.get_feature_names_out(self.categorical)))
        self.scaler = StandardScaler()
        for i in range(0, len(train), CHUNK):
            self.scaler.partial_fit(self._raw(train.iloc[i:i + CHUNK]))
        return self

    def _raw(self, df):
        filled = self.imputer.transform(df[self.speed]).astype(np.float64).T
        speed = dict(zip(self.speed, filled))
        cols = []
        for c in self.numeric:
            v = speed[c] if c in speed else df[c].to_numpy(np.float64)
            if self.count_transform == "log1p" and c.startswith("trend_"):
                v = np.sign(v) * np.log1p(np.abs(v))   # trend can be negative
            elif self.count_transform == "log1p" and c in self.counts:
                v = np.log1p(v)
            cols.append(v)
        cols += list(filled[len(self.speed):])          # the 0/1 was-blank columns
        num = np.column_stack(cols)
        return np.hstack([num, self.enc.transform(df[self.categorical])]).astype(np.float32)

    def transform(self, df):
        return self.scaler.transform(self._raw(df)).astype(np.float32)


class NotConverged(RuntimeError):
    pass


def lasso_gap(R, z, w, alpha):
    """Duality gap of 0.5 ||z - Rw||^2 + alpha ||w||_1, the number sklearn's
    coordinate descent compares with TOL * ||z||^2."""
    r = z - R @ w
    r2 = r @ r
    dual_norm = np.abs(R.T @ r).max()
    scale = alpha / dual_norm if dual_norm > alpha else 1.0
    primal = 0.5 * r2 + alpha * np.abs(w).sum()
    dual = -0.5 * scale ** 2 * r2 + scale * (r @ z)
    return primal - dual


class LinearFit:
    """Least squares and the Lasso on one Design, solved from X'X and X'y. The
    columns of X are centered, so the intercept is the training mean of y."""

    def __init__(self, train, design):
        self.design = design.fit(train)
        self.n = len(train)
        self.y_mean = float(train.y.mean())
        yc = train.y.to_numpy(np.float64) - self.y_mean
        p = len(self.design.names)
        self.G, self.Xy = np.zeros((p, p)), np.zeros(p)
        # Accumulate X'X block by block: the full design matrix (2.3 million rows,
        # up to 400 columns) does not fit in memory.
        for i in range(0, len(train), CHUNK):
            x = self.design.transform(train.iloc[i:i + CHUNK]).astype(np.float64)
            self.G += x.T @ x
            self.Xy += x.T @ yc[i:i + CHUNK]

    def ols(self):
        # Some columns are sums of others (roll_3, trend, the _total features, each
        # one-hot block), so X'X is singular; lstsq gives the minimum-norm solution.
        return np.linalg.lstsq(self.G, self.Xy, rcond=1e-10)[0]

    def lasso(self, alphas):
        """Coefficients, shape (p, len(alphas)), for sklearn's objective
        (1 / 2n)||y - Xb||^2 + alpha ||b||_1. With X'X = V diag(l) V', the rows
        R = diag(sqrt(l)) V' and z = V'X'y / sqrt(l) give the same objective up to a
        constant, so lasso_path runs on k <= p rows instead of n."""
        lam, V = np.linalg.eigh(self.G)
        pos = lam > lam.max() * 1e-12
        R = np.sqrt(lam[pos])[:, None] * V[:, pos].T
        z = (V[:, pos].T @ self.Xy) / np.sqrt(lam[pos])
        k = R.shape[0]
        alphas = np.asarray(alphas, dtype=float)
        order = np.argsort(alphas)[::-1]
        scaled = alphas[order] * self.n / k
        _, coefs, _ = lasso_path(R, z, alphas=scaled, tol=TOL, max_iter=MAX_ITER)
        # lasso_path stops at max_iter without failing. Check each alpha's duality
        # gap and keep going from its own solution until it meets the tolerance.
        tol = TOL * (z @ z)
        for j, a in enumerate(scaled):
            w, rounds = coefs[:, j], 0
            while lasso_gap(R, z, w, a * k) > tol:
                if rounds == MAX_ROUNDS:
                    raise NotConverged(f"alpha {alphas[order][j]:g} did not converge")
                w = lasso_path(R, z, alphas=[a], coef_init=w, tol=TOL,
                               max_iter=MAX_ITER)[1][:, 0]
                rounds += 1
            coefs[:, j] = w
        out = np.zeros((len(self.Xy), len(alphas)))
        out[:, order] = coefs
        return out

    def predict(self, df, coef, dtype=np.float64):
        coef = np.asarray(coef, dtype=np.float64)
        out = np.empty((len(df), *coef.shape[1:]), dtype=dtype)
        for i in range(0, len(df), CHUNK):
            block = self.design.transform(df.iloc[i:i + CHUNK]).astype(np.float64) @ coef
            out[i:i + CHUNK] = np.maximum(block + self.y_mean, 0)   # y cannot be negative
        return out

