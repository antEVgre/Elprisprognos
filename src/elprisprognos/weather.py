"""Leakage-free weather forecast features from Open-Meteo's Previous Runs API.

Why this API: the usual "historical forecast" archive stitches together the
*most recent* model run for every hour, i.e. forecasts issued only a few hours
before delivery. At gate closure (12:00 CET on D-1) those runs did not exist yet.

The Previous Runs API instead exposes ``<variable>_previous_dayN``: the value
forecast by the run issued N days before the valid time. We use N = 2: for every
hour of delivery day D, the forecast is at least 48 hours old, so it comes from a
run that was available before gate closure on D-1. This is conservative (the
real trader would have a run up to ~1.5 days fresher), so results slightly
understate what weather information is worth.

Points are chosen for what drives SE3 prices:
  * temperature where SE3 demand is (Stockholm, Gothenburg): heating load
  * 100 m wind where Nordic wind power is (SE2 Norrland, SE3 west coast)
    and in Denmark/northern Germany, which is coupled to SE3 through SE4/DK1
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

from .data import to_daily_matrix

API = "https://previous-runs-api.open-meteo.com/v1/forecast"
LEAD = 2  # days between forecast issue and valid time (see module docstring)

POINTS = {
    "stockholm": (59.33, 18.07),
    "gothenburg": (57.71, 11.97),
    "se2_wind": (62.60, 16.50),
    "se3_wind": (58.40, 13.00),
    "dk_de_wind": (55.50, 9.00),
}
FEATURES = {
    "temp_se3": ("temperature_2m", ["stockholm", "gothenburg"]),
    "wind_se2": ("wind_speed_100m", ["se2_wind"]),
    "wind_se3": ("wind_speed_100m", ["se3_wind"]),
    "wind_dk_de": ("wind_speed_100m", ["dk_de_wind"]),
}


def _download(start: str, end: str, chunk_days: int = 90, lead: int = LEAD) -> pd.DataFrame:
    """Download in chunks; long multi-location responses tend to get cut off."""
    edges = list(pd.date_range(start, end, freq=f"{chunk_days}D")) + [pd.Timestamp(end) + pd.Timedelta(days=1)]
    parts = [_download_chunk(a.strftime("%Y-%m-%d"), (b - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), lead)
             for a, b in zip(edges[:-1], edges[1:])]
    return pd.concat(parts).sort_index()


def _download_chunk(start: str, end: str, lead: int = LEAD) -> pd.DataFrame:
    names = list(POINTS)
    variables = sorted({v for v, _ in FEATURES.values()})
    params = {
        "latitude": ",".join(str(POINTS[n][0]) for n in names),
        "longitude": ",".join(str(POINTS[n][1]) for n in names),
        "hourly": ",".join(f"{v}_previous_day{lead}" for v in variables),
        "start_date": start,
        "end_date": end,
        "timezone": "GMT",
        "wind_speed_unit": "ms",
    }
    for attempt in range(5):
        try:
            r = requests.get(API, params=params, timeout=120)
            if r.status_code not in (429, 502, 503):
                break
        except requests.exceptions.RequestException:
            if attempt == 4:
                raise
        time.sleep(5 * 2 ** attempt)
    r.raise_for_status()
    payload = r.json()
    if isinstance(payload, dict):  # a single location comes back as an object
        payload = [payload]
    cols = {}
    for name, loc in zip(names, payload):
        h = loc["hourly"]
        idx = pd.to_datetime(h["time"]).tz_localize("UTC")
        for v in variables:
            cols[(name, v)] = pd.Series(h[f"{v}_previous_day{lead}"], index=idx, dtype=float)
    return pd.DataFrame(cols)


def load_weather(start: str, end: str, cache_dir: Path | str = "data",
                 refresh: bool = False, lead: int = LEAD) -> dict[str, pd.DataFrame]:
    """Return {feature name: (delivery day x hour) matrix} of forecasts issued
    ``lead`` days before the valid time (2 for day-ahead; up to 7 for week-ahead)."""
    path = Path(cache_dir) / f"weather_lead{lead}.parquet"
    if refresh or not path.exists():
        raw = _download(start, end, lead=lead)
        raw.columns = [f"{a}|{b}" for a, b in raw.columns]
        raw.to_parquet(path)
    raw = pd.read_parquet(path)
    out = {}
    for feat, (var, pts) in FEATURES.items():
        s = raw[[f"{p}|{var}" for p in pts]].mean(axis=1)
        out[feat] = to_daily_matrix(s.dropna())
    return out


def update_weather(start: str, end: str, cache_dir: Path | str = "data", lead: int = LEAD) -> None:
    """Fetch [start, end] (end may be in the future) and merge into the cache."""
    path = Path(cache_dir) / f"weather_lead{lead}.parquet"
    if not path.exists():   # first run: load_weather downloads the full history
        return
    new = _download(start, end, lead=lead)
    new.columns = [f"{a}|{b}" for a, b in new.columns]
    old = pd.read_parquet(path)
    new = new.dropna(how="all")
    merged = pd.concat([old[~old.index.isin(new.index)], new]).sort_index()
    merged.to_parquet(path)
