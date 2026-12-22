"""Decide what a morning slot of the daily workflow should do: ``forecast`` or ``skip``.

GitHub starts scheduled jobs hours late (5-9 hours in December 2026), so the workflow has
many slots through the night and the morning, and this script looks at the clock and the
store instead of trusting the cron time:

  * tomorrow already has a live forecast            -> skip
  * before 07:00 UTC (weather runs not in yet)      -> skip
  * before gate closure                             -> forecast
  * after gate closure                              -> forecast only if tomorrow has none at
                                                       all (stored as backfill, never live)

Prints ``mode=...`` in the format of $GITHUB_OUTPUT.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elprisprognos.live import TZ, gate_closure  # noqa: E402

EARLIEST_UTC_HOUR = 7


def plan(store: pd.DataFrame, now: pd.Timestamp) -> str:
    """``now`` is timezone-aware; ``store`` is live/forecasts.parquet."""
    tomorrow = now.tz_convert(TZ).tz_localize(None).normalize() + pd.Timedelta(days=1)
    mine = store[(store.delivery_day == tomorrow) & (store.horizon == 1)]
    if (mine.source == "live").any() or now.tz_convert("UTC").hour < EARLIEST_UTC_HOUR:
        return "skip"
    return "forecast" if now < gate_closure(tomorrow) or mine.empty else "skip"


if __name__ == "__main__":
    print("mode=" + plan(pd.read_parquet(ROOT / "live" / "forecasts.parquet"), pd.Timestamp.now(tz="UTC")))
