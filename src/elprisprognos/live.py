"""Daily live forecast: SE3 prices for the next 7 days, point + quantiles.

Run every morning before gate closure (12:00 CET):
  1. refresh the last weeks of every data source (incremental, a few minutes);
  2. for each horizon h = 1..7, fit the direct LEAR + LightGBM ensemble on data
     known today and forecast today + h (h = 1 is tomorrow's auction);
  3. add quantiles with the method chosen in stage 3 (errors on asinh scale,
     calibrated on that horizon's own errors over the last 182 days);
  4. append to ``live/forecasts.parquet`` together with the issue time, so that
     every forecast can later be checked against the auction it was meant for.

``live/forecasts.parquet`` is seeded with the test-year backtest (source
"backtest"); forecasts made after gate closure for a past day are marked
"backfill", and only those issued before gate closure count as "live".
"""

from __future__ import annotations

import copy
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_matrix, update_prices
from .pipeline import MAX_HORIZON, NEIGHBOURS, build_horizon_models
from .probabilistic import QUANTILES, _day_quantiles

MEMBERS = ("lear_full_umm_wx", "gbm_full_umm_wx")     # day-ahead members in the stage-3 backtest
WINDOW = 182
ENTSOE_MINUTES = 45       # on a bad day ENTSO-E answers so slowly that gate closure would pass
QCOLS = [f"q{t:.2f}" for t in QUANTILES]
TZ = "Europe/Stockholm"


def gate_closure(day: pd.Timestamp) -> pd.Timestamp:
    """SDAC gate closure for delivery day D: 12:00 CET/CEST on D-1, in UTC."""
    return (pd.Timestamp(day).normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=12)) \
        .tz_localize("Europe/Brussels").tz_convert("UTC")


def _try(label: str, fn, *args, **kwargs) -> None:
    """Run one cache refresh; on failure warn and keep the cached data.

    A single flaky API (ENTSO-E 504s, an Open-Meteo hiccup) should give a
    forecast on slightly older inputs rather than no forecast at all. Missing
    SE3 prices are still caught later, because the models need them."""
    try:
        fn(*args, **kwargs)
    except Exception as err:
        warnings.warn(f"{label} refresh failed, using cached data: {err}")


def update_all(data_dir: Path, today: pd.Timestamp, days_back: int = 21) -> None:
    """Incremental refresh of every cache the models read."""
    from .weather import update_weather
    start = (today - pd.Timedelta(days=days_back)).strftime("%Y-%m-%d")
    for area in ["SE3", *NEIGHBOURS]:
        _try(f"prices {area}", update_prices, area, start, data_dir)
    end = (today + pd.Timedelta(days=MAX_HORIZON + 2)).strftime("%Y-%m-%d")
    for lead in range(2, MAX_HORIZON + 1):
        _try(f"weather lead {lead}", update_weather, start, end, data_dir, lead=lead)
    if os.environ.get("ENTSOE_API_KEY"):
        from .entsoe_data import update_entsoe
        from .outages import update_nuclear_umm
        stop = time.monotonic() + 60 * ENTSOE_MINUTES
        _try("ENTSO-E", update_entsoe, start, end, data_dir, deadline=stop)
        from .renewables import update_entsoe_res, update_res_weather
        _try("ENTSO-E wind/solar/DE load", update_entsoe_res, start, end, data_dir, deadline=stop)
        _try("weather wind/solar", update_res_weather, start, end, data_dir)
        _try("nuclear UMM", update_nuclear_umm,
             (today - pd.Timedelta(days=31)).strftime("%Y-%m-%d"),
             (today + pd.Timedelta(days=62)).strftime("%Y-%m-%d"), data_dir, deadline=stop)
    _try("shadow weather runs", update_shadow_runs, data_dir, today)


def update_shadow_runs(data_dir: Path, today: pd.Timestamp) -> None:
    """00 UTC runs for the shadow forecasts: the last few days of every blend
    model (today's run is the fresh one for tomorrow), plus a capped backfill of
    the other models' archive so the blend's training history grows daily."""
    from .weather_runs import (BLEND_MODELS, BLEND_START, MODEL, START, download_runs,
                               ensure_seed)
    ensure_seed(data_dir)
    recent = (today - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    for model in BLEND_MODELS:
        first = START if model == MODEL else BLEND_START
        download_runs(recent, today.strftime("%Y-%m-%d"), data_dir, model=model)
        download_runs(first, today.strftime("%Y-%m-%d"), data_dir, model=model, max_new=12)


def without_missing(model, day: pd.Timestamp) -> tuple:
    """(model, names of dropped inputs): ``model`` without the inputs that have no value for
    delivery day ``day``. It is then estimated on the rest, which costs some accuracy, where
    LEAR would otherwise stop and leave the day without a forecast."""
    known = day - pd.Timedelta(days=model.horizon)      # newest day with published prices
    gone = {k for k, f in model.hourly_exog.items() if f.reindex([day]).isna().any(axis=None)}
    gone_price = {k for k, f in model.price_exog.items() if f.reindex([known]).isna().any(axis=None)}
    daily = model.daily_exog
    gone_daily = [] if daily is None else list(daily.columns[daily.reindex([day]).isna().iloc[0]])
    dropped = sorted(gone) + sorted(f"price_{k}" for k in gone_price) + gone_daily
    if not dropped:
        return model, []
    model = copy.copy(model)
    model.hourly_exog = {k: f for k, f in model.hourly_exog.items() if k not in gone}
    model.price_exog = {k: f for k, f in model.price_exog.items() if k not in gone_price}
    if gone_daily:
        model.daily_exog = daily.drop(columns=gone_daily)
    return model, dropped


def note_missing(live_dir: Path, day: pd.Timestamp, horizon: int, dropped: list[str]) -> None:
    """Warn, and log in ``live/missing_inputs.csv`` which forecasts were made without which inputs."""
    warnings.warn(f"{day:%Y-%m-%d} (h={horizon}) forecast without missing inputs: {', '.join(dropped)}")
    path = live_dir / "missing_inputs.csv"
    row = pd.DataFrame([{"logged_at": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}",
                         "delivery_day": f"{day:%Y-%m-%d}", "horizon": horizon, "dropped": " ".join(dropped)}])
    live_dir.mkdir(parents=True, exist_ok=True)
    row.to_csv(path, mode="a", header=not path.exists(), index=False)


def _load(path: Path) -> pd.DataFrame:
    if path.exists():
        df = pd.read_parquet(path)
        if "horizon" not in df:          # stores written before multi-day forecasts
            df.insert(2, "horizon", 1)
        return df
    return pd.DataFrame(columns=["delivery_day", "hour", "horizon", "point", *QCOLS,
                                 "issued_at", "source"])


BACKTEST = Path(__file__).resolve().parents[2] / "seed" / "backtest_horizons.parquet"


def with_current_backtest(store: pd.DataFrame, path: Path = BACKTEST) -> pd.DataFrame:
    """``store`` with its back-tested rows for days 2-7 replaced by those of the present models
    (``seed/backtest_horizons.parquet``, written by ``scripts/run_horizons.py``). The quantiles
    then calibrate on errors of the model that makes the forecast, and the dashboard shows
    its accuracy. Live and backfilled rows are a record of what was forecast: never touched."""
    if not path.exists() or not len(store):
        return store
    new = pd.read_parquet(path)
    old = (store.source == "backtest") & store.horizon.isin(new.horizon.unique())
    keys = ["horizon", "delivery_day", "hour"]
    new = new.merge(store.loc[old, keys], on=keys).assign(
        issued_at=pd.Series(pd.NaT, dtype=store.issued_at.dtype), source="backtest")
    if len(new) != old.sum():       # another period than the stored one: leave the store alone
        warnings.warn("back-tested forecasts in seed/ do not match the store, keeping the stored ones")
        return store
    return pd.concat([store[~old], new[store.columns]], ignore_index=True).sort_values(keys, ignore_index=True)


def forecast(issue_day: pd.Timestamp, data_dir: Path, live_dir: Path, update: bool = True,
             now: pd.Timestamp | None = None, horizons=range(1, MAX_HORIZON + 1)) -> pd.DataFrame:
    """Forecasts issued on ``issue_day`` for the next ``horizons`` days, appended to
    ``live_dir/forecasts.parquet`` (one direct model per horizon)."""
    issue_day = pd.Timestamp(issue_day).normalize()
    if update:
        update_all(data_dir, issue_day)
    path = live_dir / "forecasts.parquet"
    store = with_current_backtest(_load(path))
    new = []
    for h in horizons:
        day = issue_day + pd.Timedelta(days=h)
        m, models = build_horizon_models(h, "SE3", data_dir)
        members = [mod for mod in models if mod.name in (f"lear_h{h}", f"gbm_h{h}")]
        history = m.loc[:issue_day]
        if history.index.max() != issue_day:
            raise RuntimeError(f"prices for {issue_day:%Y-%m-%d} not available yet")
        members, dropped = zip(*(without_missing(mod, day) for mod in members))
        if dropped[0]:
            note_missing(live_dir, day, h, dropped[0])
        point = np.mean([mod.predict(history, day) for mod in members], axis=0)

        # calibration: this horizon's own forecasts for the WINDOW delivery days
        # up to the issue day, all of whose prices are known now
        cal_days = pd.date_range(issue_day - pd.Timedelta(days=WINDOW - 1), issue_day)
        mine = store[store.horizon == h]
        cal = mine[mine.delivery_day.isin(cal_days)].pivot(index="delivery_day", columns="hour",
                                                          values="point").reindex(cal_days)
        if cal.isna().all(axis=1).sum() > 30:
            raise RuntimeError(f"h={h}: fewer than {WINDOW - 30} calibration days stored")
        q = _day_quantiles("empirical_asinh", m.reindex(cal_days).to_numpy(),
                           cal.to_numpy()[..., None], point[:, None], QUANTILES)
        row = pd.DataFrame(q, columns=QCOLS)
        row.insert(0, "point", point)
        row.insert(0, "horizon", h)
        row.insert(0, "hour", np.arange(24))
        row.insert(0, "delivery_day", day)
        new.append(row)
    new = pd.concat(new, ignore_index=True)
    # issue time = when the forecasts are finished, not when the run started, so a
    # slow run that ends after gate closure can never be labelled live
    done = pd.Timestamp.now(tz="UTC") if now is None else now
    new["issued_at"] = done
    new["source"] = "live" if done < gate_closure(issue_day + pd.Timedelta(days=1)) else "backfill"
    out = merge_into_store(store, new)
    live_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    if 1 in horizons:
        _try("spike risk", spike_risk, issue_day, data_dir, live_dir, now)
        _try("15-minute forecast", quarter_forecast, issue_day, data_dir, live_dir, now)
        _try("battery profit", battery_forecast, issue_day, data_dir, live_dir, now)
        _try("FCR-D forecast", fcr_forecast, issue_day, data_dir, live_dir, now, update=update)
        _try("shadow forecasts", shadow_forecast, issue_day, data_dir, live_dir, now)
    return new


def update_members(issue_day: pd.Timestamp, data_dir: Path, live_dir: Path, m: pd.DataFrame,
                   members: list) -> dict[str, pd.DataFrame]:
    """Out-of-sample day-ahead forecasts of LEAR and LightGBM up to tomorrow, one
    (day x hour) matrix each: the spike model learns from their past errors.

    Starts from the back-tested history in ``seed/spike_members.parquet`` and keeps
    the days after it in ``live/members.parquet``. Missing days (at most 30) are
    forecast now from the prices known at the time, so a skipped run heals itself."""
    seed = pd.read_parquet(Path(__file__).resolve().parents[2] / "seed" / "spike_members.parquet")
    path = live_dir / "members.parquet"
    tomorrow = issue_day + pd.Timedelta(days=1)
    own = pd.read_parquet(path) if path.exists() else seed.iloc[:0]
    own = own[own.delivery_day < tomorrow]         # tomorrow is always forecast afresh
    first = max(seed.delivery_day.max() + pd.Timedelta(days=1), tomorrow - pd.Timedelta(days=29))
    todo = pd.date_range(first, tomorrow).difference(pd.DatetimeIndex(own.delivery_day.unique()))
    new = [pd.DataFrame({"delivery_day": day, "hour": np.arange(24),
                         **{mod.name.removesuffix("_h1"):
                            without_missing(mod, day)[0].predict(m.loc[:day - pd.Timedelta(days=1)], day)
                            for mod in members}})
           for day in todo]
    own = pd.concat([own, *new], ignore_index=True).sort_values(["delivery_day", "hour"])
    own.to_parquet(path, index=False)
    both = pd.concat([seed, own], ignore_index=True)
    return {k: both.pivot(index="delivery_day", columns="hour", values=k).astype(float)
            for k in ("lear", "gbm")}


def spike_risk(issue_day: pd.Timestamp, data_dir: Path, live_dir: Path,
               now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Tomorrow's probability of a price spike per hour (``spikes.py``), stored in
    ``live/spikes.parquet`` with the same issue-time rules as the live store. It is
    published next to the price forecast and never changes it."""
    from .spikes import spike_forecast
    day = issue_day + pd.Timedelta(days=1)
    m, models = build_horizon_models(1, "SE3", data_dir)
    lear, gbm = (next(x for x in models if x.name == n) for n in ("lear_h1", "gbm_h1"))
    m = m.loc[:issue_day]
    members = update_members(issue_day, data_dir, live_dir, m, [lear, gbm])
    r = spike_forecast(m, gbm.hourly_exog, gbm.daily_exog, gbm.price_exog, members, day, day, n_jobs=1)
    new = r[["threshold", "p_implied", "p_spike"]].reset_index(names=["delivery_day", "hour"])
    return store_day(new, live_dir / "spikes.parquet", day, now)


def quarter_forecast(issue_day: pd.Timestamp, data_dir: Path, live_dir: Path,
                     now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Tomorrow's price per 15 minutes: the published hourly forecast plus the shape within
    the hour (``quarters.py``), stored in ``live/quarters.parquet`` with the same issue-time
    rules as the live store. The mean of every hour equals the published forecast."""
    from .quarters import (START, add_shape, clock_change, forecast_shapes, live_model,
                           quarter_matrix, shape_inputs, shape_of)
    day = issue_day + pd.Timedelta(days=1)
    m, models = build_horizon_models(1, "SE3", data_dir)
    lear, gbm = (next(x for x in models if x.name == n) for n in ("lear_h1", "gbm_h1"))
    m = m.loc[:issue_day]
    members = update_members(issue_day, data_dir, live_dir, m, [lear, gbm])
    hourly = (members["lear"] + members["gbm"]) / 2
    published = _load(live_dir / "forecasts.parquet")
    published = published[(published.delivery_day == day) & (published.horizon == 1)]
    hourly.loc[day] = published.set_index("hour").point

    quarters = quarter_matrix(pd.read_parquet(data_dir / "prices_SE3_raw.parquet").iloc[:, 0])
    past = quarters.index[(quarters.index >= START) & (quarters.index <= issue_day)]
    past = past[~clock_change(past)].intersection(hourly.dropna().index)
    days = past.append(pd.DatetimeIndex([day]))
    x = shape_inputs(hourly, m, gbm.hourly_exog, days)
    shapes = shape_of(quarters.loc[past].to_numpy().reshape(-1, 24, 4))
    shape = forecast_shapes([live_model()], x, shapes, days, days[-1:], n_jobs=1).popitem()[1]
    point = add_shape(hourly, shape).loc[day]
    new = point.rename("price").reset_index()
    new.insert(0, "delivery_day", day)
    new[QCOLS] = quarter_quantiles(issue_day, live_dir, m, hourly, quarters, point)
    return store_day(new, live_dir / "quarters.parquet", day, now)


def quarter_history(issue_day: pd.Timestamp, live_dir: Path,
                    quarters: pd.DataFrame) -> tuple[pd.DatetimeIndex, pd.DataFrame, pd.DataFrame]:
    """(window, 15-minute forecasts, outcomes) for the ``WINDOW`` days up to the issue day: back-tested
    forecasts in ``seed/quarter_points.parquet``, then those stored day by day. Days without a stored
    forecast are skipped."""
    from .quarters import clock_change
    path = live_dir / "quarters.parquet"
    keys = ["delivery_day", "hour", "quarter"]
    parts = [pd.read_parquet(Path(__file__).resolve().parents[2] / "seed" / "quarter_points.parquet")]
    if path.exists():
        parts.append(pd.read_parquet(path)[[*keys, "price"]])
    past = pd.concat(parts).drop_duplicates(keys, keep="last") \
        .pivot(index="delivery_day", columns=["hour", "quarter"], values="price")
    window = pd.date_range(end=issue_day, periods=WINDOW)
    days = past.index.intersection(window).intersection(quarters.index)
    days = days[~clock_change(days)]
    return window, past.loc[days], quarters.loc[days]


def quarter_quantiles(issue_day: pd.Timestamp, live_dir: Path, m: pd.DataFrame, hourly: pd.DataFrame,
                      quarters: pd.DataFrame, point: pd.Series) -> np.ndarray:
    """Quantiles (96 x 19) around tomorrow's 15-minute forecast ``point`` (``quarter_bands.py``),
    from the errors of the forecasts made for the ``WINDOW`` days up to the issue day. With fewer
    than ``WINDOW - 30`` stored forecasts the bands are left empty."""
    from .quarter_bands import LIVE_METHOD, day_bands
    window, past, actual = quarter_history(issue_day, live_dir, quarters)
    if len(past) < WINDOW - 30:
        warnings.warn(f"15-minute bands left out: only {len(past)} past forecasts stored")
        return np.full((96, len(QCOLS)), np.nan)
    return day_bands(LIVE_METHOD, m.reindex(window).to_numpy(), hourly.reindex(window).to_numpy(),
                     actual.to_numpy().reshape(-1, 24, 4), past.to_numpy().reshape(-1, 24, 4),
                     hourly.loc[issue_day + pd.Timedelta(days=1)].to_numpy(dtype=float),
                     point.to_numpy().reshape(24, 4))


def battery_forecast(issue_day: pd.Timestamp, data_dir: Path, live_dir: Path,
                     now: pd.Timestamp | None = None) -> pd.DataFrame:
    """What a 1 MW / 2 MWh battery planned on tomorrow's 15-minute forecast may earn, from price
    scenarios for the whole day (``scenarios.py``). One row per day in ``live/battery.parquet``: the
    plan (96 volumes, MWh), its profit at the forecast prices and the profit quantiles. Same issue-time rules as the live store."""
    from .battery import optimise
    from .quarters import quarter_matrix
    from .scenarios import LIVE_METHOD, day_scenarios, plan_profit, profit_quantiles
    day = issue_day + pd.Timedelta(days=1)
    fc = pd.read_parquet(live_dir / "quarters.parquet")
    point = fc[fc.delivery_day == day].sort_values(["hour", "quarter"]).price.to_numpy(float)
    if len(point) != 96:
        raise RuntimeError(f"no 15-minute forecast stored for {day:%Y-%m-%d}")
    quarters = quarter_matrix(pd.read_parquet(data_dir / "prices_SE3_raw.parquet").iloc[:, 0])
    window, past, actual = quarter_history(issue_day, live_dir, quarters)
    if len(past) < WINDOW - 30:
        raise RuntimeError(f"only {len(past)} past 15-minute forecasts stored")
    volumes = optimise(point, dt=0.25)
    prices = day_scenarios(LIVE_METHOD, load_matrix("SE3", data_dir).reindex(window).to_numpy(),
                           actual.to_numpy(), past.to_numpy(), point)
    new = pd.DataFrame({"delivery_day": [day], "planned": float(plan_profit(volumes, point)),
                        "volumes": [volumes.round(6).tolist()]})
    new[QCOLS] = profit_quantiles(volumes, prices)
    return store_day(new, live_dir / "battery.parquet", day, now)


def fcr_forecast(issue_day: pd.Timestamp, data_dir: Path, live_dir: Path,
                 now: pd.Timestamp | None = None, update: bool = True) -> pd.DataFrame:
    """What tomorrow's second FCR-D auction (closes 18:00 today) is expected to pay per hour, next to the
    first auction's known prices (``fcr_forecast.py``). Stored in ``live/fcr.parquet`` with the same
    issue-time rules as the live store: finished before 12:00, so the day-ahead result is not in it."""
    from .fcr_forecast import load_market, second_auction
    if update:
        _try("FCR prices", load_market, data_dir, refresh=True)
    day = issue_day + pd.Timedelta(days=1)
    known = {k: v.loc[:day if "_early_" in k else issue_day] for k, v in load_market(data_dir).items()}
    new = second_auction(known, load_matrix("SE3", data_dir).loc[:issue_day], day)
    new.insert(0, "delivery_day", day)
    return store_day(new, live_dir / "fcr.parquet", day, now)


def store_day(new: pd.DataFrame, path: Path, day: pd.Timestamp,
              now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Stamp ``new`` (all rows for delivery day ``day``) with its issue time and save it in the
    store at ``path``. A late run never replaces a live one; returns the rows that stand."""
    done = pd.Timestamp.now(tz="UTC") if now is None else now
    new = new.assign(issued_at=done, source="live" if done < gate_closure(day) else "backfill")
    store = pd.read_parquet(path) if path.exists() else new.iloc[:0]
    old = store[store.delivery_day == day]
    if (old.source == "live").any() and new.source.iloc[0] != "live":
        return old
    keys = [c for c in ("delivery_day", "hour", "quarter") if c in new]
    pd.concat([store[store.delivery_day != day], new], ignore_index=True) \
        .sort_values(keys).to_parquet(path, index=False)
    return new


SHADOW_VARIANTS = ("ecmwf_fresh", "blend_fresh")


def shadow_forecast(issue_day: pd.Timestamp, data_dir: Path, live_dir: Path,
                    now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Day-ahead point forecasts of the shadow models (same model, fresher weather;
    see ``weather_runs.py``), stored in ``live/shadow.parquet`` with the same
    issue-time rules as the live store. They never feed the published forecast:
    they are scored against it on live data (``live_eval.shadow_board``)."""
    day = issue_day + pd.Timedelta(days=1)
    rows = []
    for variant in SHADOW_VARIANTS:
        m, models = build_horizon_models(1, "SE3", data_dir, weather_variant=variant)
        members = [mod for mod in models if mod.name.startswith(("lear_h1_", "gbm_h1_"))]
        point = np.mean([mod.predict(m.loc[:issue_day], day) for mod in members], axis=0)
        rows.append(pd.DataFrame({"delivery_day": day, "hour": np.arange(24),
                                  "variant": variant, "point": point}))
    new = pd.concat(rows, ignore_index=True)
    done = pd.Timestamp.now(tz="UTC") if now is None else now
    new["issued_at"] = done
    new["source"] = "live" if done < gate_closure(day) else "backfill"
    path = live_dir / "shadow.parquet"
    store = pd.read_parquet(path) if path.exists() else new.iloc[:0]
    live = set(zip(store.delivery_day[store.source == "live"], store.variant[store.source == "live"]))
    new = new[[s == "live" or k not in live
               for s, k in zip(new.source, zip(new.delivery_day, new.variant))]]
    keys = set(zip(new.delivery_day, new.variant))
    keep = [k not in keys for k in zip(store.delivery_day, store.variant)]
    pd.concat([store[keep], new], ignore_index=True) \
        .sort_values(["variant", "delivery_day", "hour"]).to_parquet(path, index=False)
    return new


def merge_into_store(store: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Replace stored rows that have the same (delivery day, horizon) as ``new``.

    Exception: a live forecast is never overwritten by a backfill one, so a late
    run (e.g. a delayed cron after gate closure) cannot erase the record of what
    was actually forecast in time."""
    live = set(zip(store.delivery_day[store.source == "live"], store.horizon[store.source == "live"]))
    new = new[[s == "live" or k not in live
               for s, k in zip(new.source, zip(new.delivery_day, new.horizon))]]
    keys = set(zip(new.delivery_day, new.horizon))
    keep = [k not in keys for k in zip(store.delivery_day, store.horizon)]
    return (pd.concat([store[keep], new], ignore_index=True)
            .sort_values(["horizon", "delivery_day", "hour"]))


def scorecard(fc: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    """Join actual prices and a naive benchmark to stored forecasts.

    Naive for h = 1: the weekday rule (D-7 on Mon/Sat/Sun, else D-1). For h > 1:
    the hour-wise mean of the 7 days up to the issue day, the best of the naive
    forecasts at those horizons in the backtest."""
    from .live_eval import benchmark_matrix   # here: live_eval imports this module
    d = fc.copy()
    if "horizon" not in d:
        d["horizon"] = 1
    d["actual"] = [m.at[dd, h] if dd in m.index else np.nan for dd, h in zip(d.delivery_day, d.hour)]
    d["naive"] = np.nan
    for h in d.horizon.unique():
        sel = d.horizon == h
        b = benchmark_matrix(m, int(h)).stack()
        d.loc[sel, "naive"] = b.reindex(list(zip(d.delivery_day[sel], d.hour[sel]))).to_numpy()
    return d


def seed_from_backtest(reports: Path, live_dir: Path) -> None:
    """Initialise the store with the back-tested forecasts of every horizon
    (``scripts/run_horizons.py``), so the quantiles have 182 days to calibrate on."""
    parts = []
    for h in range(1, MAX_HORIZON + 1):
        fc = pd.read_parquet(reports / f"forecasts_h{h}.parquet")
        fc["point"] = (fc[f"lear_h{h}"] + fc[f"gbm_h{h}"]) / 2
        q = pd.read_parquet(reports / f"quantiles_h{h}.parquet").drop(columns="actual")
        df = fc[["delivery_day", "hour", "point"]].merge(q, on=["delivery_day", "hour"], how="left")
        df.insert(2, "horizon", h)
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    df["issued_at"] = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    df["source"] = "backtest"
    live_dir.mkdir(parents=True, exist_ok=True)
    df.sort_values(["horizon", "delivery_day", "hour"]).to_parquet(live_dir / "forecasts.parquet",
                                                                   index=False)


__all__ = ["forecast", "scorecard", "seed_from_backtest", "gate_closure", "update_all", "load_matrix"]
