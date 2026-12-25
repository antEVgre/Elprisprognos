"""Price scenarios for a whole day: how uncertain is a battery's daily profit?

The 15-minute bands (``quarter_bands.py``) describe one quarter at a time. A battery's profit adds
up 96 prices, so its spread depends on how their errors move *together*. If the whole day turns out
50 EUR/MWh dearer than forecast, a battery that buys and sells the same day hardly notices; if only
the evening does, it earns more. A scenario is one possible price path for the day. The profit of a
fixed plan in many scenarios is a sample of the possible profits.

``independent``  every quarter drawn on its own from its band: what adding up the bands assumes.
``comonotone``   the opposite extreme: all quarters at the same quantile, the whole day high or low.
``paths``        the forecast plus the error path of one past day, for each past day in the window.
``schaake``      the published bands, with the rank order of past error paths (Schaake shuffle,
                 Clark et al. 2004): the marginals of the bands and the dependence of ``paths``.
``copula``       the published bands, joined by a Gaussian copula whose correlation matrix is
                 estimated from past errors and shrunk (Ledoit-Wolf): 96 quarters, 182 days.

``history`` is no scenario method but the direct alternative: the plan's expected profit plus how
far past plans ended from theirs. It answers one question for one battery; scenarios answer any.

Errors are measured on the asinh scale of the bands, over the same window of days before D.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm, rankdata

from .battery import Battery, settle
from .probabilistic import QUANTILES, _scale

METHODS = ("independent", "comonotone", "paths", "schaake", "copula")
LIVE_METHOD = "copula"      # chosen in scripts/run_scenario_experiment.py
DRAWS = 1000        # for the methods that sample; the others give one scenario per past day


def day_scenarios(method: str, hourly_actual: np.ndarray, quarter_actual: np.ndarray,
                  quarter_point: np.ndarray, new_quarter: np.ndarray, seed: int = 0) -> np.ndarray:
    """Price paths (scenarios, 96) for one delivery day.

    ``hourly_actual``: (days, 24), sets the price scale as in the bands. ``quarter_*``:
    (past days, 96), outcomes and the forecasts made for them. ``new_quarter``: (96,)."""
    s = _scale(hourly_actual)
    err = np.arcsinh(quarter_actual / s) - np.arcsinh(quarter_point / s)
    n = len(err)
    if method == "paths":
        draw = err
    else:
        rng = np.random.default_rng(seed)
        if method == "independent":
            u = rng.random((DRAWS, 96))
        elif method == "comonotone":
            u = np.repeat((np.arange(DRAWS)[:, None] + 0.5) / DRAWS, 96, axis=1)
        elif method in ("schaake", "copula"):
            u = (rankdata(err, axis=0) - 0.5) / n
            if method == "copula":
                from sklearn.covariance import ledoit_wolf
                cov = ledoit_wolf(norm.ppf(u))[0]
                sd = np.sqrt(np.diag(cov))
                u = norm.cdf(rng.multivariate_normal(np.zeros(96), cov / np.outer(sd, sd), DRAWS,
                                                     method="cholesky"))
        else:
            raise ValueError(method)
        # the marginals of the published bands: the four quarters of an hour share their errors
        pooled = err.reshape(n, 24, 4).transpose(0, 2, 1).reshape(-1, 24)
        draw = np.column_stack([np.quantile(pooled[:, i // 4], u[:, i]) for i in range(96)])
    return s * np.sinh(np.arcsinh(new_quarter / s) + draw)


def plan_profit(volumes: np.ndarray, prices: np.ndarray, b: Battery = Battery()) -> np.ndarray:
    """Profit after wear of a fixed plan (96,) at each price path (n, 96), EUR."""
    return prices @ volumes - settle(volumes, np.zeros(len(volumes)), b)["discharged"] * b.wear


def profit_quantiles(volumes: np.ndarray, scenarios: np.ndarray, b: Battery = Battery(),
                     taus: np.ndarray = QUANTILES) -> np.ndarray:
    """Quantiles of the plan's profit over the scenarios."""
    return np.quantile(plan_profit(volumes, scenarios, b), taus)


def history_quantiles(planned: np.ndarray, realised: np.ndarray, new_planned: float,
                      taus: np.ndarray = QUANTILES) -> np.ndarray:
    """The direct alternative: expected profit plus quantiles of past (realised - expected)."""
    return new_planned + np.quantile(realised - planned, taus)


def variogram_score(scenarios: np.ndarray, actual: np.ndarray, p: float = 0.5) -> float:
    """Variogram score (Scheuerer & Hamill 2015): are the differences *between* quarters right?
    Lower is better. Unlike the pinball loss of each quarter, it punishes a wrong dependence."""
    x = scenarios.astype(np.float32)
    total = 0.0
    for lag in range(1, x.shape[1]):
        expected = (np.abs(x[:, lag:] - x[:, :-lag]) ** p).mean(axis=0)
        total += ((np.abs(actual[lag:] - actual[:-lag]) ** p - expected) ** 2).sum()
    return float(total / (len(actual) * (len(actual) - 1) / 2))
