"""What is a price forecast worth? A battery that trades on it in the day-ahead auction.

The battery is a price taker. Before gate closure on D-1 it picks the 24 hourly volumes for
day D that maximise profit *at the forecast prices*; the volumes are then settled at the
prices the auction actually gave. The gap to the same battery with perfect foresight is the
cost of forecast errors.

Only price *differences* within the day matter to a battery: adding a constant to every
hour's forecast barely changes the plan. A forecast can therefore improve in MAE without
earning more, and the other way round.

Which forecast should the battery use? Its profit is linear in price once the volumes are
fixed, so a risk-neutral owner needs the *expected* price of each hour, and nothing else
about the distribution. The production forecast is closer to the median; when a spike is
possible the expected price is higher. ``mean_from_errors`` turns the one into the other.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp


@dataclass(frozen=True)
class Battery:
    """Power is measured at the grid connection, energy inside the battery."""

    power: float = 1.0          # MW, both directions
    energy: float = 2.0         # MWh usable
    efficiency: float = 0.85    # round trip, split equally between charging and discharging
    wear: float = 10.0          # EUR per MWh discharged: cost of using up cycle life


def optimise(prices: np.ndarray, b: Battery = Battery(), dt: float = 1.0) -> np.ndarray:
    """Profit-maximising net volumes (MWh to the grid per step, negative = charging).

    ``dt`` is the step in hours. The battery starts and ends empty, so days are independent.
    Linear programme; with prices at or below zero it could pay to charge and discharge at
    the same time (burning energy in losses), which a battery cannot do, so then a binary
    variable per step picks the direction."""
    p = np.asarray(prices, dtype=float)
    n, eta, cap = len(p), np.sqrt(b.efficiency), b.power * dt
    binary = int(p.min() <= 0)
    # x = [charge, discharge, (1 = charging)], MWh at the grid connection
    cost = np.concatenate([p, b.wear - p, np.zeros(n * binary)])
    tri = sparse.csr_matrix(np.tril(np.ones((n, n))))
    zero = [sparse.csr_matrix((n, n))] * binary
    lo = np.zeros(n)
    hi = np.full(n, b.energy)
    hi[-1] = 0.0                # empty at the end of the day
    cons = [LinearConstraint(sparse.hstack([eta * tri, -tri / eta, *zero]), lo, hi)]
    if binary:
        eye, nil = sparse.identity(n), sparse.csr_matrix((n, n))
        cons += [LinearConstraint(sparse.hstack([eye, nil, -cap * eye]), -np.inf, 0),
                 LinearConstraint(sparse.hstack([nil, eye, cap * eye]), -np.inf, cap)]
    upper = np.concatenate([np.full(2 * n, cap), np.ones(n * binary)])
    integrality = np.concatenate([np.zeros(2 * n), np.ones(n * binary)])
    res = milp(cost, constraints=cons, bounds=Bounds(0, upper), integrality=integrality)
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[n:2 * n] - res.x[:n]


def settle(volumes: np.ndarray, actual: np.ndarray, b: Battery = Battery()) -> dict:
    """Cash flow of a plan at the auction's prices, in EUR."""
    sold = np.clip(volumes, 0, None)
    revenue = float(volumes @ actual)
    return {"revenue": revenue, "profit": revenue - b.wear * sold.sum(), "discharged": sold.sum()}


def trade(forecast: pd.DataFrame, actual: pd.DataFrame, b: Battery = Battery(),
          n_jobs: int = -1) -> pd.DataFrame:
    """One row per delivery day: plan on ``forecast`` (day x hour), settle on ``actual``."""
    f, a = forecast.reindex(actual.index).to_numpy(dtype=float), actual.to_numpy(dtype=float)
    if np.isnan(f).any():
        raise ValueError("forecast is missing for some delivery days")
    rows = Parallel(n_jobs=n_jobs, batch_size=32)(
        delayed(lambda x, y: settle(optimise(x, b), y, b))(x, y) for x, y in zip(f, a))
    return pd.DataFrame(rows, index=actual.index)


def mean_from_errors(point: pd.DataFrame, actual: pd.DataFrame, days: pd.DatetimeIndex,
                     window: int = 182) -> pd.DataFrame:
    """Expected price per hour: the point forecast averaged over its own past errors.

    Same error model as the published quantiles (``empirical_asinh``), but the mean of the
    resulting distribution instead of its quantiles. Uses days before D only."""
    y = actual.reindex(point.index)
    out = {}
    for d in days:
        i = point.index.get_loc(d)
        if i < window:
            raise ValueError(f"need {window} days of forecasts before {d.date()}, have {i}")
        a, x = y.to_numpy()[i - window:i], point.to_numpy()[i - window:i]
        s = max(float(np.nanmedian(np.abs(a - np.nanmedian(a)))), 1.0)
        err = np.arcsinh(a / s) - np.arcsinh(x / s)
        out[d] = np.nanmean(s * np.sinh(np.arcsinh(point.loc[d].to_numpy() / s) + err), axis=0)
    return pd.DataFrame.from_dict(out, orient="index", columns=point.columns)


def rank_correlation(forecast: pd.DataFrame, actual: pd.DataFrame) -> float:
    """Mean over days of the Spearman correlation between forecast and actual hours:
    does the forecast know which hours are cheap and which are expensive?"""
    f = forecast.reindex(actual.index).rank(axis=1)
    return float(f.corrwith(actual.rank(axis=1), axis=1).mean())


def capture_interval(profit: pd.Series, perfect: pd.Series, block: int = 7, draws: int = 5000,
                     seed: int = 0) -> tuple[float, float]:
    """95 % bootstrap interval for sum(profit) / sum(perfect), resampling whole weeks."""
    n = len(profit) // block
    p = profit.to_numpy()[:n * block].reshape(n, block).sum(1)
    q = perfect.to_numpy()[:n * block].reshape(n, block).sum(1)
    pick = np.random.default_rng(seed).integers(0, n, (draws, n))
    lo, hi = np.quantile(p[pick].sum(1) / q[pick].sum(1), [0.025, 0.975])
    return float(lo), float(hi)
