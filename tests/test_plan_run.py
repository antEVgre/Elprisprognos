"""The workflow's slots forecast once before gate closure, however late GitHub starts them."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from plan_run import plan  # noqa: E402


def _store(source=None):
    rows = [] if source is None else [(pd.Timestamp("2026-12-23"), 1, source)]
    return pd.DataFrame(rows, columns=["delivery_day", "horizon", "source"])


@pytest.mark.parametrize("now, stored, expected", [
    ("2026-12-21 23:17", None, ("forecast", 463 * 60)),     # 00:17 CET: waits, never forecasts on old weather
    ("2026-12-22 01:23", None, ("forecast", 337 * 60)),
    ("2026-12-22 05:57", None, ("forecast", 63 * 60)),      # waits for the weather runs
    ("2026-12-22 05:57", "live", ("skip", 0)),
    ("2026-12-22 08:00", None, ("forecast", 0)),
    ("2026-12-22 08:00", "backfill", ("forecast", 0)),      # a live forecast is still possible
    ("2026-12-22 09:00", "live", ("skip", 0)),
    ("2026-12-22 11:30", None, ("forecast", 0)),            # late: backfill keeps the series complete
    ("2026-12-22 13:00", "backfill", ("skip", 0)),
    ("2026-12-22 21:45", "backfill", ("skip", 0)),          # 22:45 CET, still the same day
])
def test_plan(now, stored, expected):
    assert plan(_store(stored), pd.Timestamp(now, tz="UTC")) == expected


def test_plan_in_summer_time():
    """00:10 CEST is 22:10 UTC the day before: the longest wait, just under 9 hours."""
    store = _store().astype({"delivery_day": "datetime64[ns]"})
    assert plan(store, pd.Timestamp("2027-07-01 22:10", tz="UTC")) == ("forecast", 530 * 60)
