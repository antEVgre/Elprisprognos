"""Live forecast helpers."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos.live import gate_closure, merge_into_store  # noqa: E402


def test_gate_closure_is_noon_cet_on_previous_day():
    assert gate_closure(pd.Timestamp("2026-01-15")) == pd.Timestamp("2026-01-14 11:00", tz="UTC")  # CET
    assert gate_closure(pd.Timestamp("2026-07-15")) == pd.Timestamp("2026-07-14 10:00", tz="UTC")  # CEST


def _rows(day, h, point, source):
    return pd.DataFrame({"delivery_day": pd.Timestamp(day), "hour": range(24), "horizon": h,
                         "point": point, "source": source})


def test_backfill_never_overwrites_live_forecast():
    store = pd.concat([_rows("2026-12-18", 1, 50.0, "live"), _rows("2026-12-19", 2, 60.0, "backfill")])
    late = pd.concat([_rows("2026-12-18", 1, 99.0, "backfill"), _rows("2026-12-19", 2, 70.0, "backfill")])
    out = merge_into_store(store, late)
    assert len(out) == 48
    assert (out[out.horizon == 1].point == 50.0).all()      # live row kept
    assert (out[out.horizon == 2].point == 70.0).all()      # backfill replaced by newer backfill
    newer_live = merge_into_store(out, _rows("2026-12-18", 1, 55.0, "live"))
    assert (newer_live[newer_live.horizon == 1].point == 55.0).all()
