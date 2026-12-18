"""Walk-forward backtest and error metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from .models import Model


def forecast_day(models: list[Model], matrix: pd.DataFrame, day: pd.Timestamp,
                 horizon: int = 1) -> pd.DataFrame:
    """Forecast one delivery day, issued ``horizon`` days ahead.

    The models only receive prices up to D-horizon (for the day-ahead case,
    horizon = 1: everything strictly before D)."""
    history = matrix.loc[: day - pd.Timedelta(days=horizon)]
    rec = {"delivery_day": np.repeat(day, 24), "hour": np.arange(24),
           "actual": matrix.loc[day].to_numpy()}
    for m in models:
        rec[m.name] = m.predict(history, day)
    return pd.DataFrame(rec)


def backtest(models: list[Model], matrix: pd.DataFrame, start: str, end: str,
             n_jobs: int = -1, horizon: int = 1) -> pd.DataFrame:
    """Walk-forward backtest: forecast each delivery day in [start, end].

    Days are independent (each model is re-estimated from scratch on its own
    history slice), so they can be run in parallel without leakage.
    Returns a long frame: delivery_day, hour, actual, <one column per model>.
    """
    days = matrix.loc[start:end].index
    rows = Parallel(n_jobs=n_jobs)(delayed(forecast_day)(models, matrix, d, horizon) for d in days)
    return pd.concat(rows, ignore_index=True)


def metrics(fc: pd.DataFrame, reference: str = "naive_weekday") -> pd.DataFrame:
    """MAE, RMSE and rMAE (MAE relative to the reference naive model).

    MAPE is deliberately not reported: it explodes for prices near zero,
    which are common in SE3.
    """
    models = [c for c in fc.columns if c not in ("delivery_day", "hour", "actual")]
    ref_mae = (fc[reference] - fc["actual"]).abs().mean()
    out = []
    for m in models:
        e = fc[m] - fc["actual"]
        out.append({"model": m,
                    "MAE": e.abs().mean(),
                    "RMSE": np.sqrt((e ** 2).mean()),
                    "rMAE": e.abs().mean() / ref_mae,
                    "bias": e.mean()})
    return pd.DataFrame(out).set_index("model").sort_values("MAE")


def diebold_mariano(fc: pd.DataFrame, model_a: str, model_b: str) -> tuple[float, float]:
    """Multivariate DM test on daily mean absolute errors (Ziel & Weron 2018).

    H0: equal accuracy. Negative statistic => model_a is more accurate.
    Returns (statistic, two-sided p-value). Daily aggregation removes most of the
    intra-day error correlation; remaining autocorrelation is handled with a
    Newey-West variance (lag 7).
    """
    g = fc.groupby("delivery_day")
    la = g.apply(lambda x: (x[model_a] - x["actual"]).abs().mean())
    lb = g.apply(lambda x: (x[model_b] - x["actual"]).abs().mean())
    d = (la - lb).to_numpy()
    n, mean = len(d), d.mean()
    dc = d - mean
    var = dc @ dc / n
    for k in range(1, 8):
        w = 1 - k / 8
        var += 2 * w * (dc[k:] @ dc[:-k]) / n
    stat = mean / np.sqrt(var / n)
    return float(stat), float(2 * (1 - stats.norm.cdf(abs(stat))))
