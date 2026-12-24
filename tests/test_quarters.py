"""15-minute forecast: no leakage, the hourly forecast is preserved, clock changes."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos.live import store_day  # noqa: E402
from elprisprognos.live_eval import quarter_board  # noqa: E402
from elprisprognos.quarters import (OFFSETS, RAMPS, BoostedShape, Flat, Interpolated,  # noqa: E402
                                    MeanOf, RecentMean, RidgeShape, add_shape,
                                    clock_change, COLUMNS, forecast_shapes, quarter_matrix, shape_inputs, shape_of)

MODELS = [Flat(), Interpolated(), RecentMean(14), RidgeShape(), BoostedShape(),
          MeanOf([RidgeShape(), BoostedShape()], "both")]
DAYS = pd.date_range("2025-11-01", periods=60, freq="D")


@pytest.fixture
def world():
    """Hourly prices with a daily cycle, and shapes that follow the slope of the price."""
    rng = np.random.default_rng(1)
    days = pd.date_range(DAYS[0] - pd.Timedelta(days=1), DAYS[-1])
    level = 50 + 30 * np.sin(np.arange(24) / 24 * 4 * np.pi) + rng.normal(0, 8, (len(days), 24))
    hourly = pd.DataFrame(level, days, range(24))
    ramps = {k: hourly * (i + 1) + rng.normal(0, 1, hourly.shape) for i, k in enumerate(RAMPS)}
    slope = np.gradient(level[1:], axis=1)
    shapes = shape_of(slope[..., None] * OFFSETS + rng.normal(0, 1, (len(DAYS), 24, 4)))
    return hourly, ramps, shapes


def run(hourly, actual, ramps, shapes, target):
    x = shape_inputs(hourly, actual, ramps, DAYS)
    return forecast_shapes(MODELS, x, shapes, DAYS, pd.DatetimeIndex([target]), n_jobs=1)


def test_forecast_ignores_prices_of_the_target_day_and_later(world):
    hourly, ramps, shapes = world
    target = DAYS[50]
    before = run(hourly, hourly, ramps, shapes, target)
    poisoned, actual = shapes.copy(), hourly.copy()
    poisoned[50:] = 1e6
    actual.loc[target:] = 1e6
    after = run(hourly, actual, ramps, poisoned, target)
    for name in before:
        np.testing.assert_array_equal(before[name], after[name])
    # and the check has teeth: poisoning the day before must change the learnt models
    poisoned[49] = 1e3
    assert not np.allclose(before["ridge"], run(hourly, actual, ramps, poisoned, target)["ridge"])


def test_inputs_of_later_days_are_not_used(world):
    hourly, ramps, shapes = world
    target = DAYS[50]
    before = run(hourly, hourly, ramps, shapes, target)

    def later(f):
        f = f.copy()
        f.loc[f.index > target] = 1e6
        return f

    after = run(later(hourly), hourly, {k: later(v) for k, v in ramps.items()}, shapes, target)
    for name in before:
        np.testing.assert_array_equal(before[name], after[name])


def test_hourly_mean_is_unchanged(world):
    hourly, ramps, shapes = world
    target = DAYS[50]
    for shape in run(hourly, hourly, ramps, shapes, target).values():
        q = add_shape(hourly, shape).to_numpy().reshape(24, 4)
        np.testing.assert_allclose(q.mean(axis=1), hourly.loc[target])


def test_learnt_shape_beats_flat_when_there_is_one(world):
    hourly, ramps, shapes = world
    x = shape_inputs(hourly, hourly, ramps, DAYS)
    fc = forecast_shapes(MODELS, x, shapes, DAYS, DAYS[45:], n_jobs=1)
    err = {k: np.abs(f.to_numpy() - shapes[45:].reshape(-1, 96)).mean() for k, f in fc.items()}
    assert err["both"] < 0.8 * err["flat (hourly forecast)"]


def test_missing_history_is_an_error(world):
    hourly, ramps, shapes = world
    with pytest.raises(ValueError, match="missing before"):
        run(hourly, hourly, ramps, shapes[:49], DAYS[50])


def test_quarter_matrix_on_clock_change_days():
    idx = pd.date_range("2025-09-29", "2026-04-02", freq="15min", tz="Europe/Stockholm", inclusive="left")
    q = quarter_matrix(pd.Series(np.arange(len(idx), dtype=float), idx.tz_convert("UTC")))
    assert q.index[0] == pd.Timestamp("2025-10-01") and q.shape[1] == 96
    assert not q.isna().any().any()
    changed = q.index[clock_change(q.index)]
    assert list(changed) == [pd.Timestamp("2025-10-26"), pd.Timestamp("2026-03-29")]


def _day_rows(day, price):
    return pd.DataFrame({"delivery_day": day, "hour": np.repeat(range(24), 4),
                         "quarter": np.tile(range(4), 24), "price": price})


def test_late_run_never_replaces_a_live_forecast(tmp_path):
    day, path = pd.Timestamp("2026-12-20"), tmp_path / "quarters.parquet"
    morning, evening = pd.Timestamp("2026-12-19 08:00", tz="UTC"), pd.Timestamp("2026-12-19 18:00", tz="UTC")
    store_day(_day_rows(day, 1.0), path, day, morning)
    kept = store_day(_day_rows(day, 2.0), path, day, evening)
    stored = pd.read_parquet(path)
    assert (kept.price == 1.0).all() and (stored.price == 1.0).all() and len(stored) == 96
    assert set(stored.source) == {"live"}
    store_day(_day_rows(day + pd.Timedelta(days=1), 3.0), path, day + pd.Timedelta(days=1), evening)
    assert len(pd.read_parquet(path)) == 192


def test_quarter_board_scores_live_days_only(tmp_path):
    days = [pd.Timestamp("2026-12-20"), pd.Timestamp("2026-12-21")]
    path = tmp_path / "quarters.parquet"
    store_day(_day_rows(days[0], 12.0), path, days[0], pd.Timestamp("2026-12-19 08:00", tz="UTC"))
    store_day(_day_rows(days[1], 99.0), path, days[1], pd.Timestamp("2026-12-20 18:00", tz="UTC"))
    actual = pd.DataFrame(10.0, index=days, columns=COLUMNS)
    hourly = pd.DataFrame({"delivery_day": np.repeat(days, 24), "hour": np.tile(range(24), 2),
                           "horizon": 1, "point": 15.0})
    b = quarter_board(tmp_path, actual, hourly)
    assert (b["days"], b["mae"], b["mae_flat"]) == (1, 2.0, 5.0)
