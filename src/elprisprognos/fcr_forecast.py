"""Forecast of the FCR-D price, updated at each gate closure of the delivery day.

The two FCR-D auctions and the day-ahead auction for day D close one after the other, and each
result says something about the prices that are still open (see ``fcr.py`` for the order):

    stage      made at     forecasts             new information
    night      D-1 00:30   both FCR-D auctions   everything up to delivery day D-1
    noon       D-1 12:00   the second auction    first auction for D: prices and volumes
    evening    D-1 18:00   the second auction    day-ahead prices for D

The first auction's volume matters because the two auctions share one requirement: the less
that was bought in the first, the more is left for the second.

Models are pooled over the 24 hours, fitted on log(1 + price) and re-estimated every week on the
last year. The log keeps rare spikes (up to 10,000 EUR) from deciding the fit, but a forecast made
there is close to a median, and a battery that maximises profit needs the mean. ``to_mean`` moves it
up by the ratio of actual to forecast prices over the last half year of real forecasts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from joblib import Parallel, delayed

from .calendar_features import calendar_features
from .data import API, to_daily_matrix
from .fcr import AUCTIONS, FIRST_DAY, MARKETS

PRODUCTS = {"up": "FCR-D upp", "down": "FCR-D ned", "n": "FCR-N"}
FIELDS = {"price": "PriceTotalEUR", "volume": "PurchasedVolumeTotal"}
STAGES = {"night": MARKETS, "noon": MARKETS[2:], "evening": MARKETS[2:]}     # what is still open
WINDOW, REFIT, MIN_DAYS = 365, 7, 150
GBM = dict(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=100, subsample=0.8,
           subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, n_jobs=1, verbose=-1, random_state=0)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def download_market(start: str = FIRST_DAY, end: str | None = None) -> pd.DataFrame:
    """Prices (EUR per MW and hour) and purchased volumes (MW) of all FCR auctions, per UTC hour."""
    params = {"start": start, "sort": "HourUTC", "limit": 0, "timezone": "utc",
              "filter": json.dumps({"PriceArea": ["SE3"], "AuctionType": list(AUCTIONS.values())})}
    if end:
        params["end"] = end
    r = requests.get(f"{API}/FcrNdDK2", params=params, timeout=300)
    r.raise_for_status()
    d = pd.DataFrame(r.json()["records"])
    auction = d.AuctionType.map({v: k for k, v in AUCTIONS.items()})
    d["market"] = auction + "_" + d.ProductName.map({v: k for k, v in PRODUCTS.items()})
    out = d.pivot(index="HourUTC", columns="market", values=list(FIELDS.values())).astype(float)
    names = {v: k for k, v in FIELDS.items()}
    out.columns = [f"{names[f]}_{market}" for f, market in out.columns]
    out.index = pd.to_datetime(out.index).tz_localize("UTC")
    return out


def load_market(cache_dir: Path | str = "data", refresh: bool = False) -> dict[str, pd.DataFrame]:
    """{"price_early_up": day x hour matrix, ...} for both auctions and all three products."""
    path = Path(cache_dir) / "fcr_market.parquet"
    if refresh or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        download_market().to_parquet(path)
    raw = pd.read_parquet(path).resample("1h").mean().interpolate(limit=2)
    return {c: to_daily_matrix(raw[c]) for c in raw}


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def features(market: dict, spot: pd.DataFrame, days: pd.DatetimeIndex, stage: str) -> pd.DataFrame:
    """One row per (delivery day, hour) with what is known at ``stage``.

    Every matrix is used with a lag of at least one delivery day, except the first auction from
    noon on and the day-ahead price in the evening."""
    log = {k: np.log1p(v.asfreq("D")) if k.startswith("price") else v.asfreq("D") for k, v in market.items()}
    s = spot.asfreq("D")
    cols = {}

    def add(name: str, m: pd.DataFrame, lag: int, daily: bool = False) -> None:
        x = m.shift(lag, freq="D").reindex(index=days, columns=range(24))
        cols[f"{name}_d-{lag}"] = x.to_numpy().ravel()
        if daily:
            cols[f"{name}_d-{lag}_mean"] = np.repeat(x.mean(axis=1).to_numpy(), 24)

    for k, m in log.items():
        add(k, m, 1, daily=True)
        if k.startswith("price") and not k.endswith("_n"):
            add(k, m, 7)
            add(f"{k}_week", m.rolling(7, min_periods=4).mean(), 1)
    add("spot", s, 1, daily=True)
    add("spot_week", s.rolling(7, min_periods=4).mean(), 1)
    if stage in ("noon", "evening"):
        for k, m in log.items():
            if "_early_" in k:
                add(k, m, 0, daily=True)
    if stage == "evening":
        add("spot", s, 0, daily=True)
    cal = calendar_features(days)[["holiday", "bridge_day", "christmas_period"]]
    for c in cal:
        cols[c] = np.repeat(cal[c].to_numpy(), 24)
    cols["saturday"] = np.repeat(days.dayofweek == 5, 24).astype(float)
    cols["sunday"] = np.repeat(days.dayofweek == 6, 24).astype(float)
    cols["hour"] = np.tile(np.arange(24.0), len(days))
    return pd.DataFrame(cols, index=pd.MultiIndex.from_product([days, range(24)], names=["day", "hour"]))


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def _ridge(X: pd.DataFrame, y: np.ndarray, new: pd.DataFrame) -> np.ndarray:
    from sklearn.linear_model import Ridge
    hours = lambda d: np.eye(24)[d.hour.astype(int)]                                    # noqa: E731
    mean, std = X.mean(), X.std().replace(0, 1).fillna(1)
    # inputs are kept inside four standard deviations: one extreme day should not steer the next
    z = lambda d: np.c_[((d - mean) / std).clip(-4, 4).fillna(0).to_numpy(), hours(d)]  # noqa: E731
    return Ridge(alpha=100.0).fit(z(X), y).predict(z(new))


def _gbm(X: pd.DataFrame, y: np.ndarray, new: pd.DataFrame) -> np.ndarray:
    import lightgbm as lgb
    return lgb.LGBMRegressor(**GBM).fit(X.to_numpy(), y).predict(new.to_numpy())


MODELS = {"ridge": _ridge, "gbm": _gbm}


def _block(X: pd.DataFrame, y: pd.Series, block: pd.DatetimeIndex, window: int,
           models: tuple = tuple(MODELS)) -> pd.DataFrame:
    """Forecasts for the days in ``block``, fitted on delivery days before the first of them."""
    day = X.index.get_level_values(0)
    train = (day < block[0]) & (day >= block[0] - pd.Timedelta(days=window)) & y.notna().to_numpy()
    new = X[day.isin(block)]
    return pd.DataFrame({k: MODELS[k](X[train], y[train].to_numpy(), new) for k in models}, index=new.index)


def walk_forward(market: dict, spot: pd.DataFrame, days: pd.DatetimeIndex, window: int = WINDOW,
                 refit: int = REFIT, n_jobs: int = -1, models: tuple = tuple(MODELS),
                 stages: tuple = tuple(STAGES)) -> dict[tuple, dict[tuple, pd.DataFrame]]:
    """{(model, stage): {market: day x hour forecasts in EUR}} for ``models`` and their ``mean``.

    A model used for delivery day D has only seen outcomes up to D-1, which are known at 00:30 on D-1."""
    first = pd.Timestamp(FIRST_DAY) + pd.Timedelta(days=7)
    if days[0] - first < pd.Timedelta(days=MIN_DAYS):
        raise ValueError(f"at least {MIN_DAYS} days of history are needed before {days[0].date()}")
    every = pd.date_range(first, days[-1])
    X = {s: features(market, spot, every, s) for s in stages}
    y = {k: pd.Series(np.log1p(market[f"price_{k[0]}_{k[1]}"].reindex(every)).to_numpy().ravel(), X[stages[0]].index)
         for k in MARKETS}
    blocks = [days[i:i + refit] for i in range(0, len(days), refit)]
    jobs = [(s, k, b) for s in stages for k in STAGES[s] for b in blocks]
    parts = Parallel(n_jobs=n_jobs)(delayed(_block)(X[s], y[k], b, window, models) for s, k, b in jobs)
    out = {}
    for s in stages:
        for k in STAGES[s]:
            f = pd.concat([p for (s_, k_, _), p in zip(jobs, parts) if (s_, k_) == (s, k)])
            f["mean"] = f[list(models)].mean(axis=1)
            for name in f:
                out.setdefault((name, s), {})[k] = np.expm1(f[name]).clip(lower=0).unstack("hour")
    return out


def to_mean(forecast: pd.DataFrame, actual: pd.DataFrame, window: int = 182, min_days: int = 60,
            cap: float = 50.0) -> pd.DataFrame:
    """Forecast times the ratio of mean actual to mean forecast price over the ``window`` days before D.

    Actual prices are capped, or a single spike would set the level for half a year. Days without
    ``min_days`` of earlier forecasts are dropped."""
    a = actual.reindex(forecast.index).clip(upper=cap).mean(axis=1)
    roll = lambda s: s.rolling(window, min_periods=min_days).mean().shift(1)            # noqa: E731
    return forecast.mul(roll(a) / roll(forecast.mean(axis=1)), axis=0).dropna(how="all")


def second_auction(market: dict, spot: pd.DataFrame, day: pd.Timestamp, n_jobs: int = -1) -> pd.DataFrame:
    """The live forecast: what the second auction for ``day`` will pay, made on the morning before.

    Same model as in the back-test (ridge, moved to the mean) at the noon stage. One row per hour with
    the known first-auction prices and the forecasts."""
    first = market["price_early_up"].index
    if day not in first:
        raise RuntimeError(f"first FCR-D auction for {day:%Y-%m-%d} not published")
    days = pd.date_range(end=day, periods=26 * REFIT + 1)       # half a year for ``to_mean``; day is refitted last
    f = walk_forward(market, spot, days, n_jobs=n_jobs, models=("ridge",), stages=("noon",))["ridge", "noon"]
    out = {f"early_{p}": market[f"price_early_{p}"].loc[day] for p in ("up", "down")}
    out |= {f"late_{p}": to_mean(f["late", p], market[f"price_late_{p}"]).loc[day] for p in ("up", "down")}
    return pd.DataFrame(out).rename_axis("hour").reset_index()
