"""Out-of-sample evaluation of the live forecasts.

Every forecast in ``live/forecasts.parquet`` that was finished before gate
closure is scored against the published auction price once it is known, per
horizon (1-7 days ahead), together with simple benchmarks that only use prices
known on the same issue day:

``naive``  the best naive forecast in the backtest: for h = 1 the weekday rule
           (D-7 on Mon/Sat/Sun, else D-1); for h > 1 the hour-wise mean of the
           7 days up to the issue day.
``week``   the same weekday one week back (D-7), known for every h <= 7.
``last``   the latest known day (the issue day itself).

The point forecasts are compared on MAE. For the intervals the benchmark is
``naive`` with empirical quantiles of its own errors over the last 182 delivery
days whose prices were known on the issue day, so the model's quantiles face a
probabilistic benchmark on the same pinball loss.

This is the only evaluation that no modelling choice can have been tuned on.
With few days, differences between models are mostly noise: the Diebold-Mariano
p-value is only reported from ``MIN_DAYS_DM`` settled days per horizon.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import diebold_mariano
from .live import QCOLS, WINDOW, gate_closure
from .probabilistic import QUANTILES, _day_quantiles, pinball

MIN_DAYS_DM = 30
BENCHMARKS = ("naive", "week", "last")


def benchmark_matrix(m: pd.DataFrame, horizon: int, kind: str = "naive") -> pd.DataFrame:
    """Benchmark forecast for every delivery day (rows) and hour, issued ``horizon`` days ahead.

    Row D only uses prices of days <= D - horizon, i.e. what is public before
    gate closure on the issue day."""
    if not 1 <= horizon <= 7:
        raise ValueError("benchmarks are defined for horizons 1..7")
    # calendar days (so shifts are in days), extended to cover forecasts not yet settled
    m = m.reindex(pd.date_range(m.index.min(), m.index.max() + pd.Timedelta(days=7), name=m.index.name))
    if kind == "last":
        return m.shift(horizon)
    if kind == "week":
        return m.shift(7)
    if kind != "naive":
        raise ValueError(kind)
    if horizon == 1:
        nv = m.shift(1)
        weekend = m.index.dayofweek.isin([0, 5, 6])     # Mon, Sat, Sun: D-7
        nv[weekend] = m.shift(7)[weekend]
        return nv
    return m.rolling(7, min_periods=7).mean().shift(horizon)


def naive_quantiles(m: pd.DataFrame, horizon: int, days, window: int = WINDOW) -> pd.DataFrame:
    """Quantiles of the ``naive`` benchmark: point + empirical quantiles of its own
    errors over the ``window`` delivery days ending at the issue day (D - horizon)."""
    y = m.asfreq("D")
    nv = benchmark_matrix(m, horizon, "naive")
    rows = []
    for day in pd.DatetimeIndex(days):
        cal = pd.date_range(day - pd.Timedelta(days=horizon + window - 1), day - pd.Timedelta(days=horizon))
        if day not in nv.index or nv.loc[day].isna().any():
            continue
        q = _day_quantiles("empirical", y.reindex(cal).to_numpy(), nv.reindex(cal).to_numpy()[..., None],
                           nv.loc[day].to_numpy()[:, None], QUANTILES)
        df = pd.DataFrame(q, columns=QCOLS)
        df.insert(0, "hour", np.arange(24))
        df.insert(0, "delivery_day", day)
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["delivery_day", "hour", *QCOLS])


def live_only(fc: pd.DataFrame) -> pd.DataFrame:
    """Forecasts labelled live *and* finished before the gate closure of the issue
    day's auction (re-checked here, so the label alone is not trusted)."""
    d = fc[fc.source == "live"].copy()
    issue = d.delivery_day - pd.to_timedelta(d.horizon, unit="D")
    deadline = pd.Series([gate_closure(i + pd.Timedelta(days=1)) for i in issue], index=d.index)
    return d[d.issued_at < deadline]


def score_hourly(fc: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    """Settled live forecasts, one row per delivery hour, with the actual price,
    every benchmark and the naive benchmark's quantiles (columns ``naive_q0.05`` ...)."""
    d = live_only(fc)
    out = []
    for h, g in d.groupby("horizon"):
        g = g[g.delivery_day.isin(m.index)].copy()
        if g.empty:
            continue
        key = list(zip(g.delivery_day, g.hour))
        g["actual"] = [m.at[k] for k in key]
        for kind in BENCHMARKS:
            b = benchmark_matrix(m, int(h), kind).stack()
            g[kind] = b.reindex(key).to_numpy()
        nq = naive_quantiles(m, int(h), g.delivery_day.unique())
        g = g.merge(nq.rename(columns={c: f"naive_{c}" for c in QCOLS}),
                    on=["delivery_day", "hour"], how="left")
        out.append(g)
    if not out:
        return pd.DataFrame(columns=[*fc.columns, "actual", *BENCHMARKS])
    return pd.concat(out, ignore_index=True)


def _pinball(g: pd.DataFrame, prefix: str = "") -> pd.Series:
    q = g[[prefix + c for c in QCOLS]].set_axis(QCOLS, axis=1)
    q.insert(0, "actual", g.actual)
    return pinball(q)


def score_daily(hourly: pd.DataFrame) -> pd.DataFrame:
    """One row per settled live forecast (delivery day x horizon)."""
    if hourly.empty:
        return pd.DataFrame()
    h = hourly.assign(
        err=(hourly.point - hourly.actual).abs(),
        **{f"err_{k}": (hourly[k] - hourly.actual).abs() for k in BENCHMARKS},
        pinball=_pinball(hourly),
        pinball_naive=_pinball(hourly, "naive_"),
        in50=(hourly.actual >= hourly["q0.25"]) & (hourly.actual <= hourly["q0.75"]),
        in90=(hourly.actual >= hourly["q0.05"]) & (hourly.actual <= hourly["q0.95"]))
    g = h.groupby(["delivery_day", "horizon"])
    daily = g.agg(issued_at=("issued_at", "first"), actual_mean=("actual", "mean"),
                  point_mean=("point", "mean"), mae=("err", "mean"),
                  **{f"mae_{k}": (f"err_{k}", "mean") for k in BENCHMARKS},
                  pinball=("pinball", "mean"), pinball_naive=("pinball_naive", "mean"),
                  cover50=("in50", "mean"), cover90=("in90", "mean")).reset_index()
    return daily.sort_values(["delivery_day", "horizon"]).reset_index(drop=True)


def scoreboard(hourly: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Running live accuracy per horizon. ``skill`` = 1 - MAE / naive MAE
    (positive = better than the naive benchmark)."""
    rows = []
    for h, dd in daily.groupby("horizon"):
        r = {"horizon": h, "days": len(dd), "first_day": dd.delivery_day.min(),
             "last_day": dd.delivery_day.max(),
             **dd[["mae", *[f"mae_{k}" for k in BENCHMARKS], "pinball", "pinball_naive",
                   "cover50", "cover90"]].mean().to_dict()}
        r["skill"] = 1 - r["mae"] / r["mae_naive"]
        r["dm_p"] = np.nan
        if len(dd) >= MIN_DAYS_DM:
            r["dm_p"] = diebold_mariano(hourly[hourly.horizon == h], "point", "naive")[1]
        rows.append(r)
    return pd.DataFrame(rows)


def update_scores(live_dir: Path, m: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every settled live forecast; write ``scores.csv`` (one row per delivery
    day and horizon) to ``live_dir`` and return (daily scores, scoreboard)."""
    fc = pd.read_parquet(Path(live_dir) / "forecasts.parquet")
    hourly = score_hourly(fc, m)
    daily = score_daily(hourly)
    if not daily.empty:
        daily.assign(issued_at=daily.issued_at.dt.floor("s")) \
            .to_csv(Path(live_dir) / "scores.csv", index=False, float_format="%.3f")
    board = scoreboard(hourly, daily) if not daily.empty else pd.DataFrame()
    return daily, board


# --------------------------------------------------------------------------- #
# Shadow models: same day-ahead model, fresher weather (pre-registered test)
# --------------------------------------------------------------------------- #
SHADOW_MIN_DAYS = 90   # decision rule, fixed 2026-12-19 before any shadow forecast:
SHADOW_ALPHA = 0.05    # a variant replaces the weather of the live day-ahead model once
#                        it has >= 90 settled days and beats it with DM p < 0.05.


def shadow_board(live_dir: Path, m: pd.DataFrame) -> pd.DataFrame:
    """Each shadow variant against the live day-ahead forecast, on the delivery
    days where both were finished before gate closure and the price is known.
    Writes ``shadow_scores.csv`` (one row per day and variant)."""
    path = Path(live_dir) / "shadow.parquet"
    if not path.exists():
        return pd.DataFrame()
    sh = pd.read_parquet(path)
    sh = sh[(sh.source == "live") &
            (sh.issued_at < [gate_closure(d) for d in sh.delivery_day])]
    prod = live_only(pd.read_parquet(Path(live_dir) / "forecasts.parquet"))
    prod = prod[prod.horizon == 1][["delivery_day", "hour", "point"]] \
        .rename(columns={"point": "production"})
    d = sh.merge(prod, on=["delivery_day", "hour"])
    d = d[d.delivery_day.isin(m.index)]
    if d.empty:
        return pd.DataFrame()
    d["actual"] = [m.at[k] for k in zip(d.delivery_day, d.hour)]
    rows, daily = [], []
    for v, g in d.groupby("variant"):
        g = g.rename(columns={"point": "shadow"})
        e = g.assign(err=(g.shadow - g.actual).abs(), err_prod=(g.production - g.actual).abs())
        day = e.groupby("delivery_day")[["err", "err_prod"]].mean().reset_index()
        daily.append(day.assign(variant=v))
        n = len(day)
        p = diebold_mariano(g, "shadow", "production")[1] if n >= MIN_DAYS_DM else np.nan
        rows.append({"variant": v, "days": n, "mae": day.err.mean(),
                     "mae_production": day.err_prod.mean(), "dm_p": p,
                     "switch": bool(n >= SHADOW_MIN_DAYS and p < SHADOW_ALPHA
                                    and day.err.mean() < day.err_prod.mean())})
    pd.concat(daily).rename(columns={"err": "mae", "err_prod": "mae_production"}) \
        .to_csv(Path(live_dir) / "shadow_scores.csv", index=False, float_format="%.3f")
    return pd.DataFrame(rows)


def spike_board(live_dir: Path, m: pd.DataFrame) -> dict | None:
    """Live score of the spike probabilities against the probability implied by the
    price forecast: Brier score over settled hours issued before gate closure."""
    from .spikes import brier, dm_daily
    path = Path(live_dir) / "spikes.parquet"
    if not path.exists():
        return None
    s = pd.read_parquet(path)
    s = s[(s.source == "live") & (s.issued_at < [gate_closure(d) for d in s.delivery_day])
          & s.delivery_day.isin(m.index)]
    if s.empty:
        return None
    y = pd.Series([m.at[k] for k in zip(s.delivery_day, s.hour)], index=s.index) > s.threshold
    s = s.assign(y=y.astype(float)).set_index(["delivery_day", "hour"])
    a, b = brier(s.p_spike, s.y), brier(s.p_implied, s.y)
    days = s.index.get_level_values(0).nunique()
    return {"days": days, "spike_hours": int(s.y.sum()), "expected": float(s.p_spike.sum()),
            "brier": a.mean(), "brier_implied": b.mean(),
            "dm_p": dm_daily(a, b)[1] if days >= MIN_DAYS_DM else np.nan}


def quarter_board(live_dir: Path, quarters: pd.DataFrame, fc: pd.DataFrame) -> dict | None:
    """Live score of the 15-minute forecast: MAE per quarter against the published hourly
    forecast ``fc`` held flat over the hour, and for days with bands their coverage and pinball
    loss against the hourly band used for all four quarters. Settled days issued before gate closure only."""
    from .spikes import dm_daily
    path = Path(live_dir) / "quarters.parquet"
    if not path.exists():
        return None
    s = pd.read_parquet(path)
    s = s[(s.source == "live") & (s.issued_at < [gate_closure(d) for d in s.delivery_day])
          & s.delivery_day.isin(quarters.index)]
    if s.empty:
        return None
    flat = fc[fc.horizon == 1].set_index(["delivery_day", "hour"]).point
    actual = np.array([quarters.at[d, (h, q)] for d, h, q in zip(s.delivery_day, s.hour, s.quarter)])
    hour = flat.reindex(pd.MultiIndex.from_frame(s[["delivery_day", "hour"]])).to_numpy()
    a = pd.Series(np.abs(s.price.to_numpy() - actual), index=s.delivery_day)
    b = pd.Series(np.abs(hour - actual), index=s.delivery_day)
    days = s.delivery_day.nunique()
    board = {"days": days, "mae": a.mean(), "mae_flat": b.mean(),
             "dm_p": dm_daily(a, b)[1] if days >= MIN_DAYS_DM else np.nan, "band_days": 0}
    if not set(QCOLS) <= set(s) or not set(QCOLS) <= set(fc):
        return board
    s = s.assign(actual=actual).dropna(subset=QCOLS)
    if not s.empty:
        flat_band = fc[fc.horizon == 1].set_index(["delivery_day", "hour"])[QCOLS] \
            .reindex(pd.MultiIndex.from_frame(s[["delivery_day", "hour"]])).reset_index(drop=True)
        flat_band.insert(0, "actual", s.actual.to_numpy())
        board |= {"band_days": s.delivery_day.nunique(),
                  "cover50": s.actual.between(s["q0.25"], s["q0.75"]).mean(),
                  "cover90": s.actual.between(s["q0.05"], s["q0.95"]).mean(),
                  "pinball": _pinball(s).mean(), "pinball_hourly": pinball(flat_band).mean()}
    return board


def battery_board(live_dir: Path, quarters: pd.DataFrame) -> dict | None:
    """Live score of the battery's profit range: the stored plans settled at the actual 15-minute
    prices. Settled days issued before gate closure only."""
    from .scenarios import plan_profit
    path = Path(live_dir) / "battery.parquet"
    if not path.exists():
        return None
    s = pd.read_parquet(path)
    s = s[(s.source == "live") & (s.issued_at < [gate_closure(d) for d in s.delivery_day])
          & s.delivery_day.isin(quarters.index)]
    if s.empty:
        return None
    s = s.assign(actual=[float(plan_profit(np.asarray(v, dtype=float), quarters.loc[d].to_numpy()))
                         for d, v in zip(s.delivery_day, s.volumes)])
    return {"days": len(s), "profit": s.actual.mean(), "median": s["q0.50"].mean(),
            "cover50": s.actual.between(s["q0.25"], s["q0.75"]).mean(),
            "cover90": s.actual.between(s["q0.05"], s["q0.95"]).mean(), "pinball": pinball(s).mean()}


def fcr_board(live_dir: Path, market: dict) -> dict | None:
    """Live error of the forecast for the second FCR-D auction, against two rules that need no model:
    it pays what it paid the day before, or what the first auction paid. Mean over up and down."""
    path = Path(live_dir) / "fcr.parquet"
    if not path.exists():
        return None
    s = pd.read_parquet(path)
    settled = market["price_late_up"].index.intersection(market["price_late_down"].index)
    s = s[(s.source == "live") & (s.issued_at < [gate_closure(d) for d in s.delivery_day])
          & s.delivery_day.isin(settled)]
    if s.empty:
        return None
    miss = {"mae": [], "last_day": [], "first_auction": []}
    for p in ("up", "down"):
        late = market[f"price_late_{p}"].asfreq("D")
        at = pd.MultiIndex.from_arrays([s.delivery_day, s.hour])
        actual, before = (x.stack().reindex(at).to_numpy() for x in (late, late.shift(1)))
        for k, guess in {"mae": s[f"late_{p}"], "last_day": before, "first_auction": s[f"early_{p}"]}.items():
            miss[k].append(np.abs(np.asarray(guess, dtype=float) - actual))
    return {"days": s.delivery_day.nunique(), **{k: float(np.nanmean(v)) for k, v in miss.items()}}
