"""Fundamental data from the ENTSO-E Transparency Platform.

Requires an API token in the environment variable ``ENTSOE_API_KEY``.

Every series is returned *aligned to what is known at gate closure* (12:00 CET
on D-1) for delivery day D. The publication deadlines come from Commission
Regulation (EU) 543/2013:

| Data                         | Deadline (Reg. 543/2013)        | What we use for day D          |
|------------------------------|---------------------------------|--------------------------------|
| Day-ahead load forecast      | 2 h before DA gate closure      | the forecast for D             |
| Day-ahead prices, neighbours | after the same auction as SE3   | D-1 (handled by the model)     |
| Actual generation per type   | ~1 h after real time            | daily mean of D-2              |
| Hydro reservoir filling      | weekly, 3rd working day after   | latest week ending >= 10 d ago |
| Wind/solar DA forecast       | 18:00 on D-1, *after* gate close| NOT USED (would leak)          |

The wind and solar day-ahead forecasts are deliberately left out: they are only
guaranteed to be published after the auction has closed. Wind enters the model
through our own lead >= 48 h weather forecasts instead, and since stage 2d as
our own wind/solar generation forecasts (``renewables.py``).
"""

from __future__ import annotations

import os
import time
import warnings
from pathlib import Path

import pandas as pd

from .data import to_daily_matrix

LOAD_AREAS = ["SE_3"]
PRICE_AREAS = ["SE_2", "NO_1", "FI"]
NUCLEAR_AREAS = ["SE_3", "FI"]   # Swedish nuclear is all in SE3; Finland's Olkiluoto matters too
RESERVOIR_AREAS = ["SE", "NO"]


def _client():
    from entsoe import EntsoePandasClient  # optional dependency
    key = os.environ.get("ENTSOE_API_KEY")
    if not key:
        raise RuntimeError("Set the ENTSOE_API_KEY environment variable (see README).")
    return EntsoePandasClient(api_key=key, retry_count=1, timeout=120)  # retries: _with_retry


def _cached(path: Path, refresh: bool, fetch) -> pd.Series:
    if refresh or not path.exists():
        s = fetch()
        s = s.squeeze() if isinstance(s, pd.DataFrame) else s
        s.rename("value").to_frame().to_parquet(path)
    return pd.read_parquet(path)["value"]


def _with_retry(fetch, tries: int = 3, wait: float = 30.0):
    """Call ``fetch`` and retry on transient HTTP/network errors (ENTSO-E answers
    504 Gateway Time-out now and then, especially in the afternoon)."""
    import requests
    for attempt in range(tries):
        try:
            return fetch()
        except (requests.exceptions.HTTPError, requests.exceptions.ConnectionError,
                requests.exceptions.Timeout):
            if attempt == tries - 1:
                raise
            time.sleep(wait * (attempt + 1))


def _queries(client, s: pd.Timestamp, e: pd.Timestamp) -> dict:
    """{cache file stem: zero-argument fetch} for every ENTSO-E series we use."""
    q = {}
    for a in LOAD_AREAS:
        q[f"entsoe_load_fc_{a}"] = lambda a=a: client().query_load_forecast(a, start=s, end=e,
                                                                           process_type="A01")
    for a in PRICE_AREAS:
        q[f"entsoe_price_{a}"] = lambda a=a: client().query_day_ahead_prices(a, start=s, end=e)
    for a in NUCLEAR_AREAS:
        q[f"entsoe_nuclear_{a}"] = lambda a=a: client().query_generation(a, start=s, end=e,
                                                                        psr_type="B14")
    for a in RESERVOIR_AREAS:
        q[f"entsoe_reservoir_{a}"] = lambda a=a: client().query_aggregate_water_reservoirs_and_hydro_storage(
            a, start=s, end=e)
    return q


def update_entsoe(start: str, end: str, cache_dir: Path | str = "data",
                  deadline: float | None = None) -> None:
    """Re-download [start, end) of every cached series and merge it into the cache.

    Used by the daily live run: a full download takes about an hour, the last
    few weeks take a minute. Newer values overwrite older ones (e.g. a revised
    load forecast for the same hour). Nothing new is started after ``deadline``
    (``time.monotonic()``); what is left keeps its cached values."""
    from entsoe.exceptions import NoMatchingDataError
    cache = Path(cache_dir)
    c = _client()
    s, e = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    for stem, fetch in _queries(lambda: c, s, e).items():
        path = cache / f"{stem}.parquet"
        if not path.exists():   # first run: load_entsoe downloads the full history
            continue
        if deadline is not None and time.monotonic() > deadline:
            warnings.warn(f"no time left to refresh {stem}, using cached data")
            continue
        try:
            new = _with_retry(fetch)
        except NoMatchingDataError:
            continue
        except Exception as err:  # keep the cached series; the forecast still runs
            warnings.warn(f"ENTSO-E refresh of {stem} failed, using cached data: {err}")
            continue
        new = (new.squeeze() if isinstance(new, pd.DataFrame) else new).rename("value")
        old = pd.read_parquet(path)["value"] if path.exists() else new.iloc[:0]
        new = new.tz_convert(old.index.tz) if len(old) else new
        merged = pd.concat([old[~old.index.isin(new.index)], new]).sort_index()
        merged.to_frame().to_parquet(path)


def load_entsoe(start: str, end: str, cache_dir: Path | str = "data", refresh: bool = False) -> dict:
    """Download (or read cached) ENTSO-E series and align them to gate closure.

    Returns a dict with keys
      * ``hourly``: {name: (day x hour) matrix}, value valid for delivery day D
      * ``daily``:  DataFrame (day x feature), value known before gate closure on D-1
      * ``prices``: {area: (day x hour) price matrix}; the model may only use D-1
    """
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    s, e = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    c = None

    def client():
        nonlocal c
        c = c or _client()
        return c

    hourly, daily, prices = {}, {}, {}
    q = _queries(client, s, e)

    for a in LOAD_AREAS:
        ser = _cached(cache / f"entsoe_load_fc_{a}.parquet", refresh, q[f"entsoe_load_fc_{a}"])
        mat = to_daily_matrix(ser.tz_convert("UTC"))
        # A few whole days are missing at the source (e.g. 2025-12-04). Fill them
        # with the forecast for the same weekday one week earlier, which is also
        # known at gate closure, rather than dropping the forecast day.
        # +2 days: if tomorrow's forecast is not published yet when the live run
        # starts, it gets the same week-old fill instead of a missing row
        full = pd.date_range(mat.index.min(), mat.index.max() + pd.Timedelta(days=2), freq="D",
                             name=mat.index.name)
        mat = mat.reindex(full)
        for _ in range(4):  # chained fill for gaps longer than a week
            mat = mat.fillna(mat.shift(7, freq="D").reindex(full))
        hourly[f"load_fc_{a}"] = mat

    for a in PRICE_AREAS:
        ser = _cached(cache / f"entsoe_price_{a}.parquet", refresh, q[f"entsoe_price_{a}"])
        prices[a] = to_daily_matrix(ser.tz_convert("UTC"))

    for a in NUCLEAR_AREAS:
        ser = _cached(cache / f"entsoe_nuclear_{a}.parquet", refresh, q[f"entsoe_nuclear_{a}"])
        day_mean = to_daily_matrix(ser.tz_convert("UTC")).mean(axis=1)
        daily[f"nuclear_d-2_{a}"] = day_mean.shift(2, freq="D")

    for a in RESERVOIR_AREAS:
        ser = _cached(cache / f"entsoe_reservoir_{a}.parquet", refresh, q[f"entsoe_reservoir_{a}"])
        weekly = ser.tz_convert("Europe/Stockholm").tz_localize(None)
        # value stamped at week start; treat it as known 10 days after the week *began* + 7
        known_from = weekly.index.normalize() + pd.Timedelta(days=17)
        daily[f"reservoir_{a}"] = pd.Series(weekly.values, index=known_from)

    # a few days past `end` so the live run gets rows for tomorrow (reservoirs are
    # carried forward; everything else is NaN unless known)
    days = pd.date_range(s.tz_localize(None).normalize(),
                         e.tz_localize(None).normalize() + pd.Timedelta(days=3), freq="D")
    daily_df = pd.DataFrame({k: v.reindex(days, method="ffill") if k.startswith("reservoir")
                             else v.reindex(days) for k, v in daily.items()})
    return {"hourly": hourly, "daily": daily_df, "prices": prices}
