"""Day-ahead trading or FCR-D? One battery, two markets and three gate closures.

FCR-D is the reserve that catches a large frequency disturbance. The provider is paid for
standing ready (EUR per MW and hour), upwards (deliver when the frequency drops below 49.9 Hz)
and downwards (absorb above 50.1 Hz). Sweden and eastern Denmark buy it in a joint
auction with one marginal price, in two rounds. For delivery day D the order is

    D-1 00:30  first FCR auction ("D-1 early")   before the day-ahead auction
    D-1 12:00  day-ahead auction                 the first FCR result is known
    D-1 18:00  second FCR auction ("D-1 late")   the day-ahead result is known

so the choice is made three times, each time with more information. ``run_day`` follows that
order: every stage optimises the whole day on what is known or expected at that moment, and
then only the volumes of the market that closes are locked.

What FCR-D takes from the battery (Nordic technical requirements, limited energy reservoirs):
  * power: 1 MW of FCR-D up also needs 0.2 MW free in the charging direction, to restore the
    state of charge, and the other way round. A 1 MW battery can sell at most 0.83 + 0.83 MW;
  * energy: 20 minutes at full activation, in the direction sold, at any time.
Day-ahead trades move the baseline that FCR-D is delivered from, so both can run in the same
hour as long as power and energy are enough for both.

Simplifications: price taker, bids are always accepted, activation is an average cost and not
simulated, and no penalties or prequalification costs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from joblib import Parallel, delayed
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from .battery import Battery
from .data import API, to_daily_matrix

PRODUCTS = {"up": "FCR-D upp", "down": "FCR-D ned"}
AUCTIONS = {"early": "D-1 early", "late": "D-1 late"}
MARKETS = [(a, p) for a in AUCTIONS for p in PRODUCTS]      # order of the volumes in a plan
FIRST_DAY = "2024-02-01"        # marginal pricing; before this the data hold average prices


@dataclass(frozen=True)
class Reserve:
    """Rules and running cost of FCR-D for a battery."""

    recovery: float = 0.2       # MW free in the opposite direction per MW sold
    endurance: float = 1 / 3    # hours at full activation
    cost: float = 0.07          # EUR per MW and hour: 0.3 % activation x (wear + energy lost)
    netting: bool = True        # charging makes room for FCR-D up (and selling for down)


# --------------------------------------------------------------------------- #
# Prices
# --------------------------------------------------------------------------- #
def download_fcr(start: str = FIRST_DAY, end: str | None = None) -> pd.DataFrame:
    """FCR-D prices per UTC hour, columns ``early_up`` ... ``late_down`` (EUR per MW and hour)."""
    params = {"start": start, "sort": "HourUTC", "limit": 0, "timezone": "utc",
              "filter": json.dumps({"PriceArea": ["SE3"], "ProductName": list(PRODUCTS.values()),
                                    "AuctionType": list(AUCTIONS.values())})}
    if end:
        params["end"] = end
    r = requests.get(f"{API}/FcrNdDK2", params=params, timeout=300)
    r.raise_for_status()
    d = pd.DataFrame(r.json()["records"])
    names = {(AUCTIONS[a], PRODUCTS[p]): f"{a}_{p}" for a, p in MARKETS}
    d["market"] = [names[k] for k in zip(d.AuctionType, d.ProductName)]
    out = d.pivot(index="HourUTC", columns="market", values="PriceTotalEUR").astype(float)
    out.index = pd.to_datetime(out.index).tz_localize("UTC")
    return out[list(names.values())]


def load_fcr(cache_dir: Path | str = "data", refresh: bool = False) -> dict[tuple, pd.DataFrame]:
    """{(auction, product): day x hour matrix}, with the clock-change rules of the price matrix."""
    path = Path(cache_dir) / "fcr_d_prices.parquet"
    if refresh or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        download_fcr().to_parquet(path)
    raw = pd.read_parquet(path)
    # single missing hours (one in the source, 2026-03-29 21:00 UTC) are interpolated
    raw = raw.resample("1h").mean().interpolate(limit=2)
    return {(a, p): to_daily_matrix(raw[f"{a}_{p}"]) for a, p in MARKETS}


def expected_fcr(prices: dict, days: pd.DatetimeIndex, window: int, how: str) -> dict:
    """Expected FCR-D prices per hour of day from the last ``window`` delivery days before D.

    Both auctions for D-1 closed on D-2, so everything up to D-1 is known at 00:30 on D-1."""
    out = {}
    for k, m in prices.items():
        r = m.asfreq("D").rolling(window, min_periods=1)
        out[k] = getattr(r, how)().shift(1, freq="D").reindex(days)
        if out[k].isna().any(axis=None):
            raise ValueError(f"no FCR-D history for some days ({k})")
    return out


# --------------------------------------------------------------------------- #
# Planning
# --------------------------------------------------------------------------- #
def plan(spot: np.ndarray, fcr: np.ndarray, b: Battery = Battery(), r: Reserve = Reserve(),
         soc0: float = 0.0, trade: np.ndarray | None = None, early: np.ndarray | None = None,
         sell_fcr: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Most profitable day at the given prices.

    ``spot`` has 24 prices, ``fcr`` is 4 x 24 in the order of ``MARKETS``. ``trade`` (net MWh to
    the grid per hour) and ``early`` (2 x 24 MW) are volumes already sold and therefore fixed.
    The state of charge starts and ends the day at ``soc0`` MWh. Returns (trade, fcr volumes)."""
    n, eta = len(spot), np.sqrt(b.efficiency)
    cost = np.concatenate([spot, b.wear - spot, (r.cost - fcr).ravel()])
    lower, upper = np.zeros(6 * n), np.full(6 * n, b.power)
    if not sell_fcr:
        upper[2 * n:] = 0
    if trade is not None:
        lower[:2 * n] = upper[:2 * n] = np.concatenate([np.clip(-trade, 0, None), np.clip(trade, 0, None)])
    if early is not None:
        lower[2 * n:4 * n] = upper[2 * n:4 * n] = early.ravel()

    # columns: charge, discharge, early up, early down, late up, late down
    eye, nil = sparse.identity(n, format="csr"), sparse.csr_matrix((n, n))
    end = sparse.csr_matrix(np.tril(np.ones((n, n))))           # state of charge after each hour
    start = sparse.csr_matrix(np.tril(np.ones((n, n)), -1))     # and before it
    up = lambda x: [x * eye, nil, x * eye, nil]                 # noqa: E731
    down = lambda x: [nil, x * eye, nil, x * eye]               # noqa: E731
    both = lambda x, y: [x * eye, y * eye, x * eye, y * eye]    # noqa: E731
    # locked volumes carry the solver's rounding errors, so each stage gets a little more room
    slack, rows = 1e-7 * 30 ** ((trade is not None) + (early is not None)), []
    other = -1 if r.netting else 1              # does a trade the other way free power or use it?
    rows.append(([other * eye, eye, *both(1, r.recovery)], -np.inf, b.power + slack))
    rows.append(([eye, other * eye, *both(r.recovery, 1)], -np.inf, b.power + slack))
    rows.append(([nil, nil, *up(1)], -np.inf, b.power + slack))         # never more than rated power
    rows.append(([nil, nil, *down(1)], -np.inf, b.power + slack))
    for soc in (start, end):
        rows.append(([eta * soc, -soc / eta, *up(-r.endurance / eta)], -soc0 - slack, np.inf))
        rows.append(([eta * soc, -soc / eta, *down(r.endurance * eta)], -np.inf, b.energy - soc0 + slack))
    last = sparse.csr_matrix(np.ones((1, n)))
    A = sparse.vstack([sparse.hstack(x) for x, _, _ in rows]
                      + [sparse.hstack([eta * last, -last / eta, sparse.csr_matrix((1, 4 * n))])], format="csr")
    lo = np.concatenate([np.full(n, x, dtype=float) for _, x, _ in rows] + [[-slack]])
    hi = np.concatenate([np.full(n, x, dtype=float) for _, _, x in rows] + [[slack]])

    res = milp(cost, constraints=LinearConstraint(A, lo, hi), bounds=Bounds(lower, upper))
    if res.success and trade is None and np.minimum(res.x[:n], res.x[n:2 * n]).max() > 1e-6:
        # charging and discharging at once burns energy, which a battery cannot do:
        # solve again with one binary per hour for the direction
        A2 = sparse.vstack([sparse.hstack([A, sparse.csr_matrix((A.shape[0], n))]),
                            sparse.hstack([eye, nil, nil, nil, nil, nil, -b.power * eye]),
                            sparse.hstack([nil, eye, nil, nil, nil, nil, b.power * eye])])
        res = milp(np.concatenate([cost, np.zeros(n)]), integrality=np.r_[np.zeros(6 * n), np.ones(n)],
                   constraints=LinearConstraint(A2, np.r_[lo, np.full(2 * n, -np.inf)],
                                                np.r_[hi, np.zeros(n), np.full(n, b.power)]),
                   bounds=Bounds(np.r_[lower, np.zeros(n)], np.r_[upper, np.ones(n)]))
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[n:2 * n] - res.x[:n], res.x[2 * n:6 * n].reshape(4, n)


def settle(trade: np.ndarray, volumes: np.ndarray, spot: np.ndarray, fcr: np.ndarray,
           b: Battery = Battery(), r: Reserve = Reserve()) -> dict:
    """Income at the actual prices, EUR."""
    da = float(trade @ spot - b.wear * np.clip(trade, 0, None).sum())
    paid = (volumes * (fcr - r.cost)).sum(axis=1)
    return {"profit": da + paid.sum(), "day_ahead": da, "fcr_early": paid[:2].sum(),
            "fcr_late": paid[2:].sum(), "up_mw": volumes[[0, 2]].sum() / len(spot),
            "down_mw": volumes[[1, 3]].sum() / len(spot), "discharged": np.clip(trade, 0, None).sum()}


def run_day(night: np.ndarray, noon: np.ndarray, fcr_expected: np.ndarray, spot: np.ndarray,
            fcr: np.ndarray, strategy: str, soc0: float, b: Battery = Battery(),
            r: Reserve = Reserve(), fcr_noon: np.ndarray | None = None,
            fcr_evening: np.ndarray | None = None, limits: bool = False) -> dict:
    """One delivery day through the three gate closures, settled at actual prices.

    ``night`` and ``noon`` are the day-ahead forecasts available at 00:30 and 12:00 on D-1.
    ``fcr_expected`` is the view of FCR-D prices at 00:30; ``fcr_noon`` and ``fcr_evening`` are
    updated views for the two later closures (default: unchanged).

    ``limits``: bids in the first auction carry a price limit, the price expected for the same hour
    in the second. An hour that clears below it is not sold, and its capacity is planned again."""
    fcr_noon = fcr_expected if fcr_noon is None else fcr_noon
    fcr_evening = fcr_noon if fcr_evening is None else fcr_evening
    if strategy == "day-ahead":
        trade, _ = plan(noon, fcr_expected, b, r, soc0, sell_fcr=False)
        return settle(trade, np.zeros((4, len(spot))), spot, fcr, b, r)
    idle = np.zeros(len(spot)) if strategy == "fcr" else None
    if limits:      # offer wherever either auction pays; the limit decides which one it becomes
        limit = fcr_expected[2:]
        offer = np.concatenate([np.maximum(fcr_expected[:2], limit) + 1e-3, limit])
        _, v = plan(night, offer, b, r, soc0, trade=idle)                           # 00:30
        v = np.concatenate([np.where(fcr[:2] >= limit, v[:2], 0), v[2:]])
    else:
        _, v = plan(night, fcr_expected, b, r, soc0, trade=idle)                    # 00:30
    trade = idle
    if trade is None:
        trade, _ = plan(noon, fcr_noon, b, r, soc0, early=v[:2])                    # 12:00
    _, v = plan(spot, fcr_evening, b, r, soc0, trade=trade, early=v[:2])            # 18:00
    return settle(trade, v, spot, fcr, b, r)


def run(night: pd.DataFrame, noon: pd.DataFrame, fcr_expected: dict, spot: pd.DataFrame, fcr: dict,
        strategy: str = "both", soc0: float = 1.0, b: Battery = Battery(), r: Reserve = Reserve(),
        n_jobs: int = -1, fcr_noon: dict | None = None, fcr_evening: dict | None = None,
        limits: bool = False) -> pd.DataFrame:
    """``run_day`` for every day of ``spot``; one row per delivery day.

    ``fcr_noon`` and ``fcr_evening`` only need the second auction: the first is already settled."""
    days = spot.index

    def stack(d: dict) -> np.ndarray:
        return np.stack([d[k].reindex(days).to_numpy() for k in MARKETS], axis=1)

    views = [stack(fcr_expected)]
    for later in (fcr_noon, fcr_evening):
        views.append(views[-1] if later is None else stack({**fcr_expected, **later}))
    args = [night.reindex(days).to_numpy(), noon.reindex(days).to_numpy(), views[0],
            spot.to_numpy(), stack(fcr), *views[1:]]
    if any(np.isnan(x).any() for x in args):
        raise ValueError("prices or forecasts are missing for some delivery days")
    rows = Parallel(n_jobs=n_jobs, batch_size=16)(
        delayed(run_day)(*x[:5], strategy, soc0, b, r, *x[5:], limits) for x in zip(*args))
    return pd.DataFrame(rows, index=days)
