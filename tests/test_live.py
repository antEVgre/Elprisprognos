"""Live forecast helpers."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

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


def test_new_backtest_replaces_only_backtest_rows(tmp_path):
    from elprisprognos.live import with_current_backtest
    days = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"])
    store = pd.DataFrame({"delivery_day": np.tile(days, 2), "hour": 0, "horizon": np.repeat([1, 2], 3),
                          "point": 1.0, "q0.50": 1.0,
                          "issued_at": pd.to_datetime([None, None, "2026-01-02"] * 2, utc=True),
                          "source": ["backtest", "backtest", "live"] * 2})
    new = pd.DataFrame({"horizon": 2, "delivery_day": days[:2], "hour": 0, "point": 9.0, "q0.50": 8.0})
    new.to_parquet(tmp_path / "b.parquet")
    out = with_current_backtest(store, tmp_path / "b.parquet")
    assert list(out.point) == [1, 1, 1, 9, 9, 1] and list(out.source) == list(store.source)
    pd.testing.assert_frame_equal(with_current_backtest(out, tmp_path / "b.parquet"), out)
    new.iloc[:1].to_parquet(tmp_path / "b.parquet")
    with pytest.warns(UserWarning, match="do not match"):
        pd.testing.assert_frame_equal(with_current_backtest(store, tmp_path / "b.parquet"), store)
