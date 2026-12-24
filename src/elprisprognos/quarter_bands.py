"""Uncertainty bands for the 15-minute forecast.

The error of a 15-minute forecast has two parts: the hourly level is wrong, and the shape within
the hour is wrong. The hourly part has years of history, the shape only exists since 2025-10-01.
The methods differ in how they use that:

``hourly``    the published hourly band, the same for all four quarters (what a reader had before).
``shifted``   the hourly band moved by the forecast shape; ignores that the shape can be wrong.
``own``       past errors of the 15-minute forecast itself, per quarter of the day.
``pooled``    as ``own``, but the four quarters of an hour share their errors (4 x the sample).
``combined``  every past hourly error paired with every past shape error of the same quarter,
              i.e. the two parts are treated as independent.

All are measured on the asinh scale of the hourly bands (``probabilistic.py``) and use the last
``WINDOW`` delivery days before D, or as many as exist. Prices up to D-1 are public before gate
closure on D-1, so nothing from the future is used.
"""

from __future__ import annotations

import numpy as np

from .probabilistic import QUANTILES, _scale

WINDOW = 182
METHODS = ("hourly", "shifted", "own", "pooled", "combined")
LIVE_METHOD = "pooled"      # chosen in scripts/run_quarter_bands_experiment.py


def day_bands(method: str, hourly_actual: np.ndarray, hourly_point: np.ndarray,
              quarter_actual: np.ndarray, quarter_point: np.ndarray,
              new_hourly: np.ndarray, new_quarter: np.ndarray,
              taus: np.ndarray = QUANTILES) -> np.ndarray:
    """Quantiles (96, len(taus)) for one delivery day.

    ``hourly_*``: (days, 24) and ``quarter_*``: (days, 24, 4), past outcomes and the forecasts
    made for them, each already cut to its calibration window. ``new_*``: (24,) and (24, 4),
    the forecast for the day itself."""
    s = _scale(hourly_actual)
    level = np.arcsinh(hourly_actual / s) - np.arcsinh(hourly_point / s)        # (days, 24)
    if method in ("hourly", "shifted"):
        q = np.nanquantile(level, taus, axis=0).T
        band = s * np.sinh(np.arcsinh(new_hourly[:, None] / s) + q)             # (24, taus)
        out = np.repeat(band, 4, axis=0)
        if method == "shifted":
            out = out + (new_quarter - new_hourly[:, None]).reshape(96, 1)
        return np.sort(out, axis=1)
    if method in ("own", "pooled"):
        err = np.arcsinh(quarter_actual / s) - np.arcsinh(quarter_point / s)    # (days, 24, 4)
        if method == "own":
            q = np.nanquantile(err, taus, axis=0).transpose(1, 2, 0).reshape(96, -1)
        else:
            q = np.repeat(np.nanquantile(err.transpose(0, 2, 1).reshape(-1, 24), taus, axis=0).T, 4, axis=0)
    elif method == "combined":
        # the shape error given the right hourly level: actual quarter against actual hour + shape
        mean = quarter_actual.mean(axis=2, keepdims=True)
        shape = quarter_point - quarter_point.mean(axis=2, keepdims=True)
        within = np.arcsinh(quarter_actual / s) - np.arcsinh((mean + shape) / s)
        q = np.empty((96, len(taus)))
        for i in range(96):
            a, b = level[:, i // 4], within[:, i // 4, i % 4]
            q[i] = np.quantile(np.add.outer(a[~np.isnan(a)], b[~np.isnan(b)]), taus)
    else:
        raise ValueError(method)
    return np.sort(s * np.sinh(np.arcsinh(new_quarter.reshape(96, 1) / s) + q), axis=1)
