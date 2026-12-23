"""Decide what a morning slot of the daily workflow should do: ``forecast`` or ``skip``.

GitHub starts scheduled jobs hours late and drops most of them: of 26 slots on
2026-12-23 only two started, at 01:23 and 05:57 UTC. A run that starts too early
therefore waits for the weather runs instead of giving up its turn. The clock and the
store decide, not the cron time:

  * tomorrow already has a live forecast            -> skip
  * before 07:00 UTC (weather runs not in yet)      -> wait until then, then forecast;
                                                       skip if that is over 4.5 hours away
                                                       (GitHub stops a job after 6 hours)
  * before gate closure                             -> forecast
  * after gate closure                              -> forecast only if tomorrow has none at
                                                       all (stored as backfill, never live)

Prints ``mode=...`` and ``wait=<seconds>`` in the format of $GITHUB_OUTPUT.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elprisprognos.live import TZ, gate_closure  # noqa: E402

EARLIEST = pd.Timedelta(hours=7)      # UTC time of day when the 00 UTC weather runs are in
MAX_WAIT = pd.Timedelta(hours=4.5)   # leaves about 1.5 hours of the 6 for the forecast


def plan(store: pd.DataFrame, now: pd.Timestamp) -> tuple[str, int]:
    """(mode, seconds to wait first). ``now`` is timezone-aware; ``store`` is
    live/forecasts.parquet."""
    utc = now.tz_convert("UTC")
    wait = max(utc.normalize() + EARLIEST - utc, pd.Timedelta(0))
    if wait > MAX_WAIT:
        return "skip", 0
    tomorrow = now.tz_convert(TZ).tz_localize(None).normalize() + pd.Timedelta(days=1)
    mine = store[(store.delivery_day == tomorrow) & (store.horizon == 1)]
    if (mine.source == "live").any() or (now >= gate_closure(tomorrow) and not mine.empty):
        return "skip", 0
    return "forecast", int(wait.total_seconds())


if __name__ == "__main__":
    mode, seconds = plan(pd.read_parquet(ROOT / "live" / "forecasts.parquet"), pd.Timestamp.now(tz="UTC"))
    print(f"mode={mode}\nwait={seconds}")
