"""Live evaluation: benchmarks use only prices known on the issue day, and only
forecasts finished before gate closure are scored."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos.live import QCOLS  # noqa: E402
from elprisprognos.live_eval import (BENCHMARKS, benchmark_matrix, live_only,  # noqa: E402
                                     naive_quantiles, score_daily, score_hourly)

DAYS = pd.date_range("2026-01-01", "2026-12-31", name="delivery_day")


def _matrix(seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(50 + 20 * rng.standard_normal((len(DAYS), 24)), index=DAYS, columns=range(24))


@pytest.mark.parametrize("h", range(1, 8))
@pytest.mark.parametrize("kind", BENCHMARKS)
def test_benchmarks_ignore_prices_after_issue_day(h, kind):
    m = _matrix()
    day = pd.Timestamp("2026-09-10")
    m2 = m.copy()
    m2.loc[day - pd.Timedelta(days=h - 1):] = 1e6       # everything not yet known on the issue day
    pd.testing.assert_series_equal(benchmark_matrix(m, h, kind).loc[day],
                                   benchmark_matrix(m2, h, kind).loc[day])


@pytest.mark.parametrize("h", [1, 4, 7])
def test_naive_quantiles_ignore_prices_after_issue_day(h):
    m = _matrix()
    day = pd.Timestamp("2026-09-10")
    m2 = m.copy()
    m2.loc[day - pd.Timedelta(days=h - 1):] = 1e6
    pd.testing.assert_frame_equal(naive_quantiles(m, h, [day]), naive_quantiles(m2, h, [day]))


def test_weekday_rule():
    m = _matrix()
    nv = benchmark_matrix(m, 1, "naive")
    mon, wed = pd.Timestamp("2026-09-07"), pd.Timestamp("2026-09-09")
    assert (nv.loc[mon] == m.loc[mon - pd.Timedelta(days=7)]).all()
    assert (nv.loc[wed] == m.loc[wed - pd.Timedelta(days=1)]).all()


def _fc(day, h, issued_at, source="live", point=50.0):
    df = pd.DataFrame({"delivery_day": pd.Timestamp(day), "hour": range(24), "horizon": h,
                       "point": point, "issued_at": pd.Timestamp(issued_at, tz="UTC"), "source": source})
    for i, c in enumerate(QCOLS):
        df[c] = point - 45 + 5 * i
    return df


def test_only_forecasts_before_gate_closure_count():
    fc = pd.concat([
        _fc("2026-09-10", 1, "2026-09-09 09:00"),               # live, in time
        _fc("2026-09-10", 2, "2026-09-08 09:59"),               # 1 min before 12:00 CEST
        _fc("2026-09-10", 3, "2026-09-07 10:01"),               # labelled live but too late
        _fc("2026-09-11", 1, "2026-09-10 08:00", "backfill")])  # backfill never counts
    kept = live_only(fc)
    assert sorted(kept.horizon.unique()) == [1, 2]
    assert (kept.delivery_day == "2026-09-10").all()


def test_scores_match_hand_computation():
    m = _matrix()
    fc = pd.concat([_fc("2026-09-10", 1, "2026-09-09 09:00"),
                    _fc("2027-01-05", 1, "2027-01-04 09:00")])   # not settled yet: skipped
    daily = score_daily(score_hourly(fc, m))
    assert len(daily) == 1
    actual = m.loc["2026-09-10"].to_numpy()
    r = daily.iloc[0]
    assert r.mae == pytest.approx(np.abs(50 - actual).mean())
    assert r.mae_week == pytest.approx(np.abs(m.loc["2026-09-03"].to_numpy() - actual).mean())
    assert r.mae_last == pytest.approx(np.abs(m.loc["2026-09-09"].to_numpy() - actual).mean())
    lo, hi = 50 - 45 + 5 * 4, 50 - 45 + 5 * 14                  # q0.25, q0.75
    assert r.cover50 == pytest.approx(((actual >= lo) & (actual <= hi)).mean())
