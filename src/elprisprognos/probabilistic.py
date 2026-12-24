"""Probabilistic (quantile) forecasts built on top of point forecasts.

All methods are *post-processing*: they take the out-of-sample point forecasts
of a model and learn the error distribution from a rolling calibration window
of the last ``window`` delivery days before D. Those days' actual prices are
all public before gate closure on D-1 (prices for D-1 are published on D-2),
so no future information is used.

Methods
-------
``empirical``        point + empirical quantiles of past errors for the same
                     hour (historical simulation / split conformal).
``empirical_asinh``  as above, but errors are measured on an asinh scale, so
                     the interval widens when prices are high and narrows near
                     zero (price errors are strongly heteroscedastic).
``qra``              Quantile Regression Averaging (Nowotarski & Weron 2015):
                     per hour and quantile, a linear quantile regression of the
                     actual price on one or more point forecasts.

Quantiles are sorted per row afterwards (rearrangement), so they never cross.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

QUANTILES = np.round(np.arange(1, 20) / 20, 2)    # 0.05, 0.10, ..., 0.95


def _wide(fc: pd.DataFrame, col: str) -> pd.DataFrame:
    return fc.pivot(index="delivery_day", columns="hour", values=col).sort_index()


def _scale(actual: np.ndarray) -> float:
    """Robust price scale of the calibration window (median absolute deviation)."""
    med = np.nanmedian(actual)
    return max(float(np.nanmedian(np.abs(actual - med))), 1.0)


def _day_quantiles(method, y, X, x_new, taus):
    """Quantiles (24 x len(taus)) for one day.

    y: (window, 24) actuals, X: (window, 24, k) point forecasts, x_new: (24, k).
    """
    out = np.empty((24, len(taus)))
    if method == "empirical":
        err = y - X[..., 0]
        out[:] = x_new[:, [0]] + np.nanquantile(err, taus, axis=0).T
    elif method == "empirical_asinh":
        s = _scale(y)
        err = np.arcsinh(y / s) - np.arcsinh(X[..., 0] / s)
        q = np.nanquantile(err, taus, axis=0).T
        out[:] = s * np.sinh(np.arcsinh(x_new[:, [0]] / s) + q)
    elif method == "qra":
        from sklearn.linear_model import QuantileRegressor
        for h in range(24):
            A = X[:, h, :]
            ok = ~np.isnan(A).any(axis=1) & ~np.isnan(y[:, h])
            for j, t in enumerate(taus):
                qr = QuantileRegressor(quantile=t, alpha=0.0, solver="highs").fit(A[ok], y[ok, h])
                out[h, j] = qr.predict(x_new[[h]])[0]
    else:
        raise ValueError(method)
    return np.sort(out, axis=1)


def quantile_forecasts(fc: pd.DataFrame, inputs: list[str], method: str, start: str, end: str,
                       window: int = 182, taus: np.ndarray = QUANTILES,
                       n_jobs: int = -1, horizon: int = 1) -> pd.DataFrame:
    """Quantile forecasts for every delivery day in [start, end].

    ``fc`` is a long frame (delivery_day, hour, actual, <model columns>) that
    must also contain at least ``window`` days *before* ``start`` (burn-in).
    For a forecast issued ``horizon`` days ahead, the calibration window ends at
    D-horizon: later days' prices are not yet known when the forecast is made.
    Returns a long frame: delivery_day, hour, actual, q0.05, ..., q0.95.
    """
    y = _wide(fc, "actual")
    X = np.stack([_wide(fc, c).reindex(y.index).to_numpy() for c in inputs], axis=-1)
    days = y.index
    targets = [i for i, d in enumerate(days) if pd.Timestamp(start) <= d <= pd.Timestamp(end)]
    if targets and targets[0] < window + horizon - 1:
        raise ValueError(f"need {window} burn-in days before {start}, have {targets[0]}")
    Y = y.to_numpy()

    def one(i):
        # calibration = the `window` days ending at D-horizon
        lo, hi = i - horizon + 1 - window, i - horizon + 1
        return _day_quantiles(method, Y[lo:hi], X[lo:hi], X[i], taus)

    res = Parallel(n_jobs=n_jobs)(delayed(one)(i) for i in targets)
    rows = []
    for i, q in zip(targets, res):
        df = pd.DataFrame(q, columns=[f"q{t:.2f}" for t in taus])
        df.insert(0, "actual", Y[i])
        df.insert(0, "hour", np.arange(24))
        df.insert(0, "delivery_day", days[i])
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def _qcols(q: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    cols = [c for c in q.columns if c.startswith("q0.")]
    return cols, np.array([float(c[1:]) for c in cols])


def pinball(q: pd.DataFrame) -> pd.Series:
    """Pinball loss per row, averaged over all quantiles (EUR/MWh).

    Averaged over a dense, symmetric grid of quantiles it approximates half
    the CRPS, so it rewards both calibration and sharpness.
    """
    cols, taus = _qcols(q)
    diff = q["actual"].to_numpy()[:, None] - q[cols].to_numpy()
    return pd.Series(np.mean(np.maximum(taus * diff, (taus - 1) * diff), axis=1), index=q.index)


def kupiec(hits: np.ndarray, nominal: float) -> float:
    """p-value of Kupiec's unconditional coverage test (LR test, chi2(1)).

    Hours of the same day are correlated, so this is optimistic: treat small
    p-values as indicative only."""
    n, x = len(hits), int(hits.sum())
    p_hat = min(max(x / n, 1e-9), 1 - 1e-9)
    lr = -2 * (x * np.log(nominal / p_hat) + (n - x) * np.log((1 - nominal) / (1 - p_hat)))
    return float(stats.chi2.sf(lr, 1))


def interval_metrics(q: pd.DataFrame) -> dict:
    """Pinball loss, and coverage/width of the central 50 % and 90 % intervals."""
    y = q["actual"]
    out = {"pinball": pinball(q).mean()}
    for lo, hi, nom in [("q0.25", "q0.75", 0.5), ("q0.05", "q0.95", 0.9)]:
        hit = ((y >= q[lo]) & (y <= q[hi])).to_numpy()
        tag = f"{int(nom * 100)}"
        out[f"cover{tag}"] = hit.mean()
        out[f"width{tag}"] = (q[hi] - q[lo]).mean()
        out[f"kupiec{tag}_p"] = kupiec(hit, nom)
    return out


def dm_pinball(qa: pd.DataFrame, qb: pd.DataFrame) -> tuple[float, float]:
    """DM test on daily mean pinball loss. Negative statistic => qa better."""
    da = pinball(qa).groupby(qa["delivery_day"]).mean()
    db = pinball(qb).groupby(qb["delivery_day"]).mean()
    d = (da - db).dropna().to_numpy()
    n = len(d)
    # Newey-West variance with lag 7 (weekly pattern in daily losses)
    dc = d - d.mean()
    var = dc @ dc / n
    for k in range(1, 8):
        var += 2 * (1 - k / 8) * (dc[k:] @ dc[:-k]) / n
    stat = d.mean() / np.sqrt(var / n)
    return float(stat), float(2 * stats.norm.sf(abs(stat)))
