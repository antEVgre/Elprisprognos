"""Weather forecasts from the freshest model run available at gate closure.

``weather.py`` uses Open-Meteo's Previous Runs API, which only offers values
predicted a whole number of days before each valid hour. Lead 1 (24 h) would
leak for the evening hours of D (the run 24 h before 22:00 on D starts at
22:00 on D-1, after gate closure), so the model used lead 2 (48 h): safe, but
on average about a day staler than what a trader had.

Here we instead take one specific run, ECMWF IFS HRES (9 km) initialised at
00 UTC on D-1, from Open-Meteo's Single Runs API (archived since March 2024).
Open-Meteo reports it complete at about 06:30 UTC (checked 2026-12-19:
06:32 UTC), well before gate closure at 11:00 UTC (10:00 UTC in summer). The
next run, 06 UTC, arrives around 12:30 UTC, after gate closure, so 00 UTC on
D-1 is the freshest run a forecaster could use. Lead times for D are 23-47 h
instead of 48 h and more.

Each run is downloaded once with three days of hours, which also gives, for
the same delivery day, the run from 00 UTC on D-2 (``old``): the same model
one day staler. Comparing the two separates the value of freshness from the
switch of weather model.
"""

from __future__ import annotations

import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from .data import to_daily_matrix
from .renewables import SOLAR_POINTS, WIND_POINTS
from .weather import FEATURES as BASE_FEATURES
from .weather import POINTS as BASE_POINTS

API = "https://single-runs-api.open-meteo.com/v1/forecast"
MODEL = "ecmwf_ifs"
START = "2024-03-15"  # first 00 UTC run in the archive used here
VARIABLES = ["temperature_2m", "wind_speed_100m", "shortwave_radiation"]
TZ = "Europe/Stockholm"


def all_points() -> dict[str, tuple[float, float]]:
    """Base weather points (``weather.py``) and the wind/solar fleet points."""
    pts = {name: ll for name, ll in BASE_POINTS.items()}
    for area, ll in WIND_POINTS.items():
        pts.update({f"{area}|wind|{i}": p for i, p in enumerate(ll)})
    for area, ll in SOLAR_POINTS.items():
        pts.update({f"{area}|solar|{i}": p for i, p in enumerate(ll)})
    return pts


def fetch_run(run_day: pd.Timestamp, tries: int = 8) -> pd.DataFrame | None:
    """All points and variables of the 00 UTC run of ``run_day`` (72 hours), or
    None if Open-Meteo does not have that run."""
    pts = all_points()
    params = {
        "latitude": ",".join(str(v[0]) for v in pts.values()),
        "longitude": ",".join(str(v[1]) for v in pts.values()),
        "hourly": ",".join(VARIABLES), "models": MODEL,
        "run": f"{run_day:%Y-%m-%d}T00:00", "forecast_days": 3,
        "timezone": "GMT", "wind_speed_unit": "ms",
    }
    for attempt in range(tries):
        try:
            r = requests.get(API, params=params, timeout=120)
            if r.status_code == 400 and "not available" in r.text:
                return None
            if r.status_code not in (429, 500, 502, 503, 504):
                break
        except requests.exceptions.RequestException:
            pass
        time.sleep(min(10 * 2 ** attempt, 600))
    r.raise_for_status()
    payload = r.json()
    payload = payload if isinstance(payload, list) else [payload]
    cols = {}
    for name, loc in zip(pts, payload):
        h = loc["hourly"]
        idx = pd.to_datetime(h["time"]).tz_localize("UTC")
        for v in VARIABLES:
            cols[f"{name}|{v}"] = pd.Series(h[v], index=idx, dtype=float)
    df = pd.DataFrame(cols)
    df.index.name = "valid_utc"
    return df


def _split(run_day: pd.Timestamp, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Hours of local delivery day run_day+1 ('fresh') and run_day+2 ('old')."""
    local = df.index.tz_convert(TZ).tz_localize(None).normalize()
    return {"fresh": df[local == run_day + pd.Timedelta(days=1)],
            "old": df[local == run_day + pd.Timedelta(days=2)]}


def _path(data_dir: Path, kind: str) -> Path:
    return Path(data_dir) / f"weather_{MODEL}_{kind}.parquet"


def download_runs(start: str, end: str, data_dir: Path | str = "data", workers: int = 3) -> None:
    """Fetch every 00 UTC run in [start, end] not yet cached and merge into
    ``weather_ecmwf_ifs_fresh.parquet`` / ``..._old.parquet``."""
    data_dir = Path(data_dir)
    have = set()
    if _path(data_dir, "fresh").exists():
        idx = pd.read_parquet(_path(data_dir, "fresh"), columns=[]).index
        have = set(idx.tz_convert(TZ).tz_localize(None).normalize() - pd.Timedelta(days=1))
    days = [d for d in pd.date_range(start, end, freq="D") if d not in have]
    if not days:
        return
    out = {"fresh": [], "old": []}

    def one(d):
        try:
            return d, fetch_run(d)
        except Exception as err:  # keep going; the gap is retried next time
            warnings.warn(f"ECMWF run {d:%Y-%m-%d} failed: {err}")
            return d, None

    with ThreadPoolExecutor(workers) as ex:
        for i, (d, df) in enumerate(ex.map(one, days)):
            if df is not None:
                for k, v in _split(d, df).items():
                    out[k].append(v)
            if (i + 1) % 50 == 0 or i + 1 == len(days):  # checkpoint
                for k in out:
                    if out[k]:
                        _merge(_path(data_dir, k), pd.concat(out[k]))
                        out[k] = []


def _merge(path: Path, new: pd.DataFrame) -> None:
    if path.exists():
        old = pd.read_parquet(path)
        new = pd.concat([old[~old.index.isin(new.index)], new])
    new.sort_index().to_parquet(path)


def load_runs(data_dir: Path | str = "data", kind: str = "fresh"
              ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """(base weather features as in ``weather.load_weather``, wind/solar point
    frame as in ``renewables.load_res_weather``) from the cached runs."""
    raw = pd.read_parquet(_path(data_dir, kind))
    base = {}
    for feat, (var, pts) in BASE_FEATURES.items():
        s = raw[[f"{p}|{var}" for p in pts]].mean(axis=1)
        base[feat] = to_daily_matrix(s.dropna())
    res = {}
    for c in raw:
        name, var = c.rsplit("|", 1)
        if name.count("|") == 2:  # area|tech|i
            tech = name.split("|")[1]
            if (tech == "wind" and var == "wind_speed_100m") or \
                    (tech == "solar" and var == "shortwave_radiation"):
                res[name] = raw[c]
    return base, pd.DataFrame(res)

