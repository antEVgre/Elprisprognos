"""Download and prepare day-ahead prices for a Nordic bidding zone.

Source: Energinet's open data service (api.energidataservice.dk), which
republishes Nord Pool / SDAC day-ahead results for DK1, DK2, SE3, SE4, NO2, DE ...
No API key is needed.

Two datasets are stitched together:
  * ``Elspotprices``   hourly prices, up to delivery day 2025-09-30
  * ``DayAheadPrices`` 15-minute prices, from 2025-10-01 when SDAC moved to a
                       15-minute market time unit (MTU)

The modelling target is the *hourly average* day-ahead price in EUR/MWh,
indexed by the local delivery day (Europe/Stockholm) and hour 0-23.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

API = "https://api.energidataservice.dk/dataset"
TZ = "Europe/Stockholm"


def _fetch(dataset: str, area: str, start: str, end: str, time_col: str) -> pd.DataFrame:
    params = {
        "start": start,
        "end": end,
        "filter": json.dumps({"PriceArea": [area]}),
        "sort": f"{time_col} asc",
        "timezone": "utc",
        "limit": 0,  # 0 = all rows
    }
    for attempt in range(6):  # the API rate-limits bursts with HTTP 429
        r = requests.get(f"{API}/{dataset}", params=params, timeout=120)
        if r.status_code != 429:
            break
        time.sleep(int(r.headers.get("Retry-After", 10 * 2 ** attempt)))
    r.raise_for_status()
    return pd.DataFrame(r.json()["records"])


def download_prices(area: str = "SE3", start: str = "2016-01-01", end: str | None = None) -> pd.Series:
    """Return a UTC-indexed series of day-ahead prices (EUR/MWh) at native resolution."""
    end = end or (pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    cutover = "2025-09-30T22:00"  # = 2025-10-01 00:00 CEST, first 15-min delivery day

    hourly = _fetch("Elspotprices", area, start, cutover, "HourUTC")
    hourly = pd.Series(
        hourly["SpotPriceEUR"].astype(float).values,
        index=pd.to_datetime(hourly["HourUTC"]).dt.tz_localize("UTC"),
    )
    qh = _fetch("DayAheadPrices", area, cutover, end, "TimeUTC")
    qh = pd.Series(
        qh["DayAheadPriceEUR"].astype(float).values,
        index=pd.to_datetime(qh["TimeUTC"]).dt.tz_localize("UTC"),
    )
    s = pd.concat([hourly, qh]).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    s.name = f"price_{area}_eur_mwh"
    return s


def to_daily_matrix(prices: pd.Series) -> pd.DataFrame:
    """Reshape prices to a (delivery_day x hour 0..23) matrix in local time.

    * 15-min prices are averaged to hourly values.
    * DST: the 25-hour autumn day averages the duplicated hour; the 23-hour
      spring day gets the missing hour linearly interpolated. This is the
      convention used in most of the EPF literature (e.g. Lago et al., 2021).
    """
    hourly_utc = prices.resample("1h").mean()
    local = hourly_utc.tz_convert(TZ)
    df = pd.DataFrame({
        "day": local.index.tz_localize(None).normalize(),
        "hour": local.index.hour,
        "price": local.values,
    })
    m = df.groupby(["day", "hour"])["price"].mean().unstack("hour")
    m = m.reindex(columns=range(24))
    m = m.interpolate(axis=1, limit_area="inside")
    m.index.name = "delivery_day"
    # drop incomplete first/last days and anything without data
    return m.dropna(how="any")


def load_matrix(area: str = "SE3", cache_dir: Path | str = "data", refresh: bool = False) -> pd.DataFrame:
    """Load the daily price matrix, downloading and caching it if needed."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw_path = cache_dir / f"prices_{area}_raw.parquet"
    if refresh or not raw_path.exists():
        download_prices(area).to_frame().to_parquet(raw_path)
    raw = pd.read_parquet(raw_path).iloc[:, 0]
    return to_daily_matrix(raw)


def update_prices(area: str, start: str, cache_dir: Path | str = "data") -> None:
    """Fetch 15-min prices from ``start`` (after 2025-10-01) and merge them into the cache."""
    path = Path(cache_dir) / f"prices_{area}_raw.parquet"
    if not path.exists():   # first run: load_matrix downloads the full history
        return
    end = (pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    qh = _fetch("DayAheadPrices", area, start, end, "TimeUTC")
    if qh.empty:
        return
    new = pd.Series(qh["DayAheadPriceEUR"].astype(float).values,
                    index=pd.to_datetime(qh["TimeUTC"]).dt.tz_localize("UTC"),
                    name=f"price_{area}_eur_mwh")
    old = pd.read_parquet(path).iloc[:, 0]
    merged = pd.concat([old[~old.index.isin(new.index)], new]).sort_index()
    merged.rename(old.name).to_frame().to_parquet(path)


def data_quality_report(m: pd.DataFrame) -> dict:
    full = pd.date_range(m.index.min(), m.index.max(), freq="D")
    return {
        "first_day": str(m.index.min().date()),
        "last_day": str(m.index.max().date()),
        "n_days": int(len(m)),
        "missing_days": [str(d.date()) for d in full.difference(m.index)],
        "min_price": float(np.nanmin(m.values)),
        "max_price": float(np.nanmax(m.values)),
        "share_negative_hours": float((m.values < 0).mean()),
    }
