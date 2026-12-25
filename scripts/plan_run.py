"""Decide what a morning slot of the daily workflow should do: ``forecast`` or ``skip``.

GitHub starts scheduled jobs hours late and drops most of them: on each of the nights to
23, 24 and 25 December 2026 only two of the slots started, around 01:20 and 05:57 UTC. A run
that starts too early therefore waits for the weather runs instead of giving up its turn. The
clock and the store decide, not the cron time. "Today" is the Swedish date:

  * tomorrow already has a live forecast            -> skip
  * before 07:00 UTC (weather runs not in yet)      -> wait until then, then forecast
  * before gate closure                             -> forecast
  * after gate closure                              -> forecast only if tomorrow has none at
                                                       all (stored as backfill, never live)

Prints ``mode=...`` and ``start=<epoch seconds, when to forecast>`` in the format of
$GITHUB_OUTPUT. The wait can be up to 9 hours; the workflow splits it over two jobs, because
GitHub stops a job after 6 hours.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elprisprognos.live import TZ, gate_closure  # noqa: E402

EARLIEST = pd.Timedelta(hours=7)      # UTC time of day when the 00 UTC weather runs are in


def plan(store: pd.DataFrame, now: pd.Timestamp) -> tuple[str, int]:
    """(mode, seconds to wait first). ``now`` is timezone-aware; ``store`` is
    live/forecasts.parquet."""
    today = now.tz_convert(TZ).tz_localize(None).normalize()
    tomorrow = today + pd.Timedelta(days=1)
    wait = max(today.tz_localize("UTC") + EARLIEST - now, pd.Timedelta(0))
    mine = store[(store.delivery_day == tomorrow) & (store.horizon == 1)]
    if (mine.source == "live").any() or (now >= gate_closure(tomorrow) and not mine.empty):
        return "skip", 0
    return "forecast", int(wait.total_seconds())


if __name__ == "__main__":
    clock = pd.Timestamp.now(tz="UTC")
    mode, seconds = plan(pd.read_parquet(ROOT / "live" / "forecasts.parquet"), clock)
    print(f"mode={mode}\nstart={int(clock.timestamp()) + seconds}")
