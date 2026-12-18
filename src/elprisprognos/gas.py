"""TTF natural-gas price as a daily input, aligned to what is known at gate closure.

Source: Yahoo Finance ticker ``TTF=F`` (ICE Endex Dutch TTF front-month future,
EUR/MWh), via the ``yfinance`` package. It is free and has daily closes from
October 2017, but it is unofficial: no SLA, about nine missing trading days a
year (ICE holidays) and the series is a *rolled front-month contract*, so it
jumps at month-end when the next contract takes over (e.g. +37 % on
2019-09-30, when October became front month and the winter premium entered).
Paid alternatives with a cleaner day-ahead gas price (EEX/PEGAS spot, ICE
directly, Trading Economics API) were left out because of cost or licence.

Raw Yahoo data is cached locally in ``data/`` (git-ignored) and is not
redistributed in the repository.

Information set: the forecast for delivery day D is made on D-1 before 12:00
CET. The futures settlement for D-1 is published in the evening of D-1, so the
latest close we may use is the last trading day **on or before D-2**. On a
Monday delivery (forecast on Sunday) that is Friday's close; after a holiday it
is the close before it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TICKER = "TTF=F"
START = "2017-01-01"
CACHE = "gas_ttf_yahoo.parquet"


def download_ttf(start: str = START, end: str | None = None) -> pd.Series:
    """Daily TTF front-month closes (EUR/MWh) indexed by trading day."""
    import yfinance as yf  # optional dependency

    end = end or (pd.Timestamp.now() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    d = yf.download(TICKER, start=start, end=end, progress=False, auto_adjust=False)
    if d.empty:
        raise RuntimeError(f"No data for {TICKER} from Yahoo Finance")
    close = d["Close"]
    close = close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    return close.dropna().rename("ttf").sort_index()


def load_ttf(data_dir: Path | str = "data", refresh: bool = False) -> pd.Series:
    path = Path(data_dir) / CACHE
    if refresh or not path.exists():
        download_ttf().to_frame().to_parquet(path)
    return pd.read_parquet(path)["ttf"]


def update_ttf(data_dir: Path | str = "data", days_back: int = 30) -> None:
    """Merge the last weeks into the cache (the daily live run)."""
    path = Path(data_dir) / CACHE
    if not path.exists():
        load_ttf(data_dir, refresh=True)
        return
    old = pd.read_parquet(path)["ttf"]
    start = (pd.Timestamp.now() - pd.Timedelta(days=days_back)).strftime("%Y-%m-%d")
    new = download_ttf(start)
    merged = pd.concat([old[~old.index.isin(new.index)], new]).sort_index()
    merged.to_frame().to_parquet(path)


def gas_features(ttf: pd.Series, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily gas features for each delivery day, using only closes up to D-2.

    * ``ttf_d2``        last close on or before D-2 (EUR/MWh)
    * ``ttf_chg5_d2``   log change of that close vs the close 5 trading days
                        earlier (the gas *trend*, which the level of D-1 power
                        prices only partly shows)
    """
    ttf = ttf.sort_index()
    logret5 = np.log(ttf).diff(5)
    cutoff = pd.DatetimeIndex(days) - pd.Timedelta(days=2)
    # last trading day <= cutoff
    pos = ttf.index.searchsorted(cutoff, side="right") - 1
    ok = pos >= 0
    out = pd.DataFrame(index=pd.DatetimeIndex(days), columns=["ttf_d2", "ttf_chg5_d2"], dtype=float)
    out.loc[ok, "ttf_d2"] = ttf.to_numpy()[pos[ok]]
    out.loc[ok, "ttf_chg5_d2"] = logret5.to_numpy()[pos[ok]]
    return out
