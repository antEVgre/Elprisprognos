"""Uncertainty bands that react faster when the market changes.

The published bands are quantiles of the forecast's own errors over the last 182 days, all weighted
the same. After a calm summer they are too narrow for a restless autumn until the window has
filled with new errors. The settings in ``Bands`` treat those past errors differently and can be
combined; the point forecast is never changed:

``window``     how many days of errors are used. 182 and nothing else is the published method.
``half_life``  fresh errors count more: an error loses half its weight every ``half_life`` days.
``size_half_life``  each error is divided by the typical error size at the time it was made and
               multiplied by today's. The size is an average over all hours of the day in which a day
               loses half its weight every ``size_half_life`` days (filtered historical simulation).
``step``       the quantile that is read off moves: if too many prices fell above the 95 % line
               lately, a higher quantile is used next time. A larger step corrects faster (adaptive
               conformal inference, Gibbs & Candes 2021).

Errors are measured on the asinh scale of ``probabilistic.py``. A band issued ``horizon`` days ahead
uses outcomes up to D-horizon only, for the errors, the error size and the hits alike.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .probabilistic import QUANTILES, _scale

MIN_DAYS = 30            # fewer past errors than this: no band
WARM_UP = 14             # days needed before an error size is trusted


@dataclass(frozen=True)
class Bands:
    window: int = 182
    half_life: float | None = None
    size_half_life: float | None = None
    step: float = 0.0


def weighted_quantiles(x: np.ndarray, w: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Quantiles of the sample ``x`` with weights ``w``. Equal weights give ``np.quantile``."""
    ok = ~np.isnan(x)
    order = np.argsort(x[ok])
    x, w = x[ok][order], w[ok][order]
    mid = np.cumsum(w) - w / 2
    return np.interp(taus, (mid - mid[0]) / (mid[-1] - mid[0]), x)


def error_size(err: np.ndarray, half_life: float, horizon: int) -> np.ndarray:
    """Typical absolute error known when each day was forecast, one value per row plus one for the
    day now being forecast. Entry i uses rows up to i - horizon; NaN until ``WARM_UP`` rows exist."""
    n = len(err)
    day = np.array([np.nanmean(np.abs(e)) if not np.isnan(e).all() else np.nan for e in err])
    ok = ~np.isnan(day)
    out = np.full(n + 1, np.nan)
    for i in [*range(n), n + horizon - 1]:      # the new day is `horizon` rows after the last one
        known = np.arange(max(i - horizon + 1, 0))
        known = known[ok[known]]
        if len(known) >= WARM_UP:
            w = 0.5 ** ((known[-1] - known) / half_life)
            out[min(i, n)] = w @ day[known] / w.sum()
    return out


def error_quantiles(err: np.ndarray, b: Bands, horizon: int = 1,
                    taus: np.ndarray = QUANTILES) -> np.ndarray:
    """Quantiles (24, len(taus)) of past errors ``err`` (days, 24, samples per hour), oldest first and
    ending at the issue day, for the day ``horizon`` days after the last row."""
    days, hours, k = err.shape
    weight = np.ones(days) if b.half_life is None else 0.5 ** (np.arange(days)[::-1] / b.half_life)
    size = np.ones(days + 1) if b.size_half_life is None else error_size(err, b.size_half_life, horizon)
    z = err / size[:-1, None, None]
    w = np.repeat(weight, k)
    return size[-1] * np.array([weighted_quantiles(z[:, h].ravel(), w, taus) for h in range(hours)])


def bands(hourly_actual: np.ndarray, actual: np.ndarray, point: np.ndarray, b: Bands,
          horizon: int = 1, first: int = 0, taus: np.ndarray = QUANTILES) -> np.ndarray:
    """Bands (days, 24, samples per hour, len(taus)) for every day from row ``first`` on.

    ``hourly_actual``: (days, 24), sets the price scale. ``actual`` and ``point``: (days, 24, k),
    outcomes and the forecasts made for them; k is 1 for hours and 4 for quarters, whose errors are
    then shared within the hour. Rows are consecutive days. The live forecast is the last row, with
    unknown outcomes left as NaN, so back-test and live run share this code."""
    n = len(point)
    out = np.full((*point.shape, len(taus)), np.nan)
    level = np.array(taus, dtype=float)
    for i in range(horizon, n):
        known = i - horizon                      # newest day whose prices are public
        if not b.step and i < first:
            continue
        if b.step:
            seen = ~np.isnan(actual[known]) & ~np.isnan(out[known, ..., 0])
            if seen.any():
                below = (actual[known][seen][:, None] <= out[known][seen]).mean(axis=0)
                level = np.clip(level + b.step * (taus - below), 0.0, 1.0)
        past = slice(max(known + 1 - b.window, 0), known + 1)
        a, p = actual[past], point[past]
        if (~np.isnan(a - p).all(axis=(1, 2))).sum() < MIN_DAYS:
            continue
        s = _scale(hourly_actual[past])
        err = np.arcsinh(a / s) - np.arcsinh(p / s)
        q = error_quantiles(err, b, horizon, np.sort(level))
        out[i] = np.sort(s * np.sinh(np.arcsinh(point[i] / s)[..., None] + q[:, None, :]), axis=-1)
    out[:first] = np.nan
    return out
