"""Daily live forecast: tomorrow's SE3 prices, point + quantiles.

Run on D-1 before gate closure (12:00 CET):
  1. refresh the last weeks of every data source (incremental, ~2 minutes);
  2. fit the LEAR + LightGBM ensemble on data up to D-1 and forecast D;
  3. add quantiles with the method chosen in stage 3 (errors on asinh scale,
     calibrated on the ensemble's own errors over the last 182 days);
  4. append to ``live/forecasts.parquet`` together with the issue time, so that
     every forecast can later be checked against the auction it was meant for.

``live/forecasts.parquet`` is seeded with the test-year backtest (source
"backtest"); forecasts made after gate closure for a past day are marked
"backfill", and only those issued before gate closure count as "live".
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_matrix, update_prices
from .pipeline import NEIGHBOURS, build_models
from .probabilistic import QUANTILES, _day_quantiles

MEMBERS = ("lear_full_umm_wx", "gbm_full_umm_wx")
WINDOW = 182
QCOLS = [f"q{t:.2f}" for t in QUANTILES]
TZ = "Europe/Stockholm"


def gate_closure(day: pd.Timestamp) -> pd.Timestamp:
    """SDAC gate closure for delivery day D: 12:00 CET/CEST on D-1, in UTC."""
    return (pd.Timestamp(day).normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=12)) \
        .tz_localize("Europe/Brussels").tz_convert("UTC")


def update_all(data_dir: Path, today: pd.Timestamp, days_back: int = 21) -> None:
    """Incremental refresh of every cache the models read."""
    from .weather import update_weather
    start = (today - pd.Timedelta(days=days_back)).strftime("%Y-%m-%d")
    end = (today + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    for area in ["SE3", *NEIGHBOURS]:
        update_prices(area, start, data_dir)
    update_weather(start, end, data_dir)
    if os.environ.get("ENTSOE_API_KEY"):
        from .entsoe_data import update_entsoe
        from .outages import update_nuclear_umm
        update_entsoe(start, end, data_dir)
        update_nuclear_umm((today - pd.Timedelta(days=31)).strftime("%Y-%m-%d"),
                           (today + pd.Timedelta(days=62)).strftime("%Y-%m-%d"), data_dir)


def _load(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame(columns=["delivery_day", "hour", "point", *QCOLS, "issued_at", "source"])


def forecast(day: pd.Timestamp, data_dir: Path, live_dir: Path, update: bool = True,
             now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Forecast delivery day ``day`` and append it to ``live_dir/forecasts.parquet``."""
    now = now or pd.Timestamp.now(tz="UTC")
    day = pd.Timestamp(day).normalize()
    if update:
        update_all(data_dir, now.tz_convert(TZ).tz_localize(None).normalize())
    m, models = build_models("SE3", data_dir)
    members = [mod for mod in models if mod.name in MEMBERS]
    if len(members) != len(MEMBERS):
        raise RuntimeError("ensemble members missing: is ENTSOE_API_KEY set?")
    history = m.loc[: day - pd.Timedelta(days=1)]
    if history.index.max() != day - pd.Timedelta(days=1):
        raise RuntimeError(f"prices for {day - pd.Timedelta(days=1):%Y-%m-%d} not available yet")
    point = np.mean([mod.predict(history, day) for mod in members], axis=0)

    path = live_dir / "forecasts.parquet"
    past = _load(path)
    past = past[past.delivery_day != day]
    # calibration: the ensemble's own forecasts for the WINDOW days before D, all
    # of whose actual prices are known by now (prices for D-1 were published on D-2)
    cal_days = pd.date_range(day - pd.Timedelta(days=WINDOW), day - pd.Timedelta(days=1))
    cal = past[past.delivery_day.isin(cal_days)].pivot(index="delivery_day", columns="hour",
                                                       values="point").reindex(cal_days)
    actual = m.reindex(cal_days)
    if cal.isna().all(axis=1).sum() > 30:
        raise RuntimeError("fewer than 152 of the last 182 days have a stored forecast")
    q = _day_quantiles("empirical_asinh", actual.to_numpy(), cal.to_numpy()[..., None],
                       point[:, None], QUANTILES)

    gc = gate_closure(day)
    row = pd.DataFrame(q, columns=QCOLS)
    row.insert(0, "point", point)
    row.insert(0, "hour", np.arange(24))
    row.insert(0, "delivery_day", day)
    row["issued_at"] = now
    row["source"] = "live" if now < gc else "backfill"
    out = pd.concat([past, row], ignore_index=True).sort_values(["delivery_day", "hour"])
    live_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return row


def scorecard(fc: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    """Join actual prices and the weekday-naive benchmark to stored forecasts."""
    d = fc.copy()
    d["actual"] = [m.at[dd, h] if dd in m.index else np.nan for dd, h in zip(d.delivery_day, d.hour)]
    lag = d.delivery_day.dt.dayofweek.map(lambda w: 7 if w in (0, 5, 6) else 1)
    ref = d.delivery_day - pd.to_timedelta(lag, unit="D")
    d["naive"] = [m.at[r, h] if r in m.index else np.nan for r, h in zip(ref, d.hour)]
    return d


def seed_from_backtest(reports: Path, live_dir: Path) -> None:
    """Initialise the store with the test-year backtest (plus its burn-in)."""
    burn = pd.read_parquet(reports / "forecasts_burnin_test.parquet")
    burn["point"] = burn[list(MEMBERS)].mean(axis=1)
    test = pd.read_parquet(reports / "forecasts_test.parquet")
    test["point"] = test["ens_full_umm_wx"]
    q = pd.read_parquet(reports / "quantiles_test_ens_empirical_asinh.parquet")
    pts = pd.concat([burn[["delivery_day", "hour", "point"]], test[["delivery_day", "hour", "point"]]])
    df = pts.merge(q.drop(columns="actual"), on=["delivery_day", "hour"], how="left")
    df["issued_at"] = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    df["source"] = "backtest"
    live_dir.mkdir(parents=True, exist_ok=True)
    df.sort_values(["delivery_day", "hour"]).to_parquet(live_dir / "forecasts.parquet", index=False)


__all__ = ["forecast", "scorecard", "seed_from_backtest", "gate_closure", "update_all", "load_matrix"]
