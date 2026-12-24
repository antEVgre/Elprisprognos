"""15-minute bands: no crossing, honest coverage, and the live version uses past days only."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos.live import QCOLS, quarter_quantiles, store_day  # noqa: E402
from elprisprognos.live_eval import quarter_board  # noqa: E402
from elprisprognos.quarter_bands import METHODS, day_bands  # noqa: E402
from elprisprognos.quarters import COLUMNS  # noqa: E402

ISSUE = pd.Timestamp("2026-06-30")


def simulate(n, rng):
    """Hourly and 15-minute forecasts with independent level (sd 10) and shape errors (sd 4)."""
    hourly = 80 + rng.normal(0, 20, (n, 24))
    noise = rng.normal(0, 4, (n, 24, 4))
    point = np.repeat(hourly[..., None], 4, axis=2)
    actual = point + rng.normal(0, 10, (n, 24, 1)) + noise - noise.mean(axis=2, keepdims=True)
    return actual.mean(axis=2), hourly, actual, point


@pytest.mark.parametrize("method", METHODS)
def test_quantiles_do_not_cross_and_cover(method):
    ha, hp, qa, qp = simulate(400, np.random.default_rng(1))
    hits = []
    for i in range(182, 400, 4):
        w = slice(i - 182, i)
        q = day_bands(method, ha[w], hp[w], qa[w], qp[w], hp[i], qp[i])
        assert q.shape == (96, 19) and (np.diff(q, axis=1) >= 0).all()
        hits.append((qa[i].ravel() >= q[:, 0]) & (qa[i].ravel() <= q[:, -1]))
    assert abs(np.mean(hits) - 0.9) < 0.04


def test_shifted_band_moves_with_the_shape():
    ha, hp, qa, qp = simulate(182, np.random.default_rng(2))
    shape = np.tile([-6.0, -2.0, 2.0, 6.0], (24, 1))
    new = hp[0], hp[0][:, None] + shape
    base, moved = (day_bands(k, ha, hp, qa, qp, *new) for k in ("hourly", "shifted"))
    np.testing.assert_allclose(moved - base, np.repeat(shape.reshape(96, 1), 19, axis=1))


def live_world(tmp_path):
    """Forecasts stored day by day after the seed, and prices running past the issue day."""
    ha, hp, qa, qp = simulate(300, np.random.default_rng(3))
    days = pd.date_range(end=ISSUE + pd.Timedelta(days=5), periods=300)
    stored = pd.DataFrame(qp.reshape(300, 96), days, COLUMNS).rename_axis("delivery_day")
    stored.stack([0, 1], future_stack=True).rename("price").reset_index() \
        .to_parquet(tmp_path / "quarters.parquet", index=False)
    return (pd.DataFrame(ha, days, range(24)), pd.DataFrame(hp, days, range(24)),
            pd.DataFrame(qa.reshape(300, 96), days, COLUMNS), stored)


def test_live_bands_ignore_prices_after_the_issue_day(tmp_path):
    m, hourly, quarters, stored = live_world(tmp_path)
    point = stored.loc[ISSUE + pd.Timedelta(days=1)]
    before = quarter_quantiles(ISSUE, tmp_path, m, hourly, quarters, point)
    m2, q2 = m.copy(), quarters.copy()
    m2.loc[m2.index > ISSUE] = 1e6
    q2.loc[q2.index > ISSUE] = 1e6
    np.testing.assert_array_equal(before, quarter_quantiles(ISSUE, tmp_path, m2, hourly, q2, point))
    q2.loc[ISSUE - pd.Timedelta(days=20):] = 1e6      # and the check has teeth
    assert not np.allclose(before, quarter_quantiles(ISSUE, tmp_path, m2, hourly, q2, point))


def test_live_bands_are_left_out_without_history(tmp_path):
    m, hourly, quarters, stored = live_world(tmp_path)
    late = pd.Timedelta(days=1000)                    # nothing stored near this issue day
    for f in (m, hourly, quarters):
        f.index = f.index + late
    with pytest.warns(UserWarning, match="bands left out"):
        q = quarter_quantiles(ISSUE + late, tmp_path, m, hourly, quarters, stored.iloc[-1])
    assert np.isnan(q).all()


def test_quarter_board_scores_bands(tmp_path):
    day = pd.Timestamp("2026-12-20")
    rows = pd.DataFrame({"delivery_day": day, "hour": np.repeat(range(24), 4),
                         "quarter": np.tile(range(4), 24), "price": 12.0})
    rows[QCOLS] = np.linspace(3, 21, 19)
    store_day(rows, tmp_path / "quarters.parquet", day, pd.Timestamp("2026-12-19 08:00", tz="UTC"))
    fc = pd.DataFrame({"delivery_day": day, "hour": range(24), "horizon": 1, "point": 15.0})
    fc[QCOLS] = np.linspace(13, 31, 19)
    b = quarter_board(tmp_path, pd.DataFrame(10.0, index=[day], columns=COLUMNS), fc)
    assert (b["band_days"], b["cover50"], b["cover90"]) == (1, 1.0, 1.0)
    assert b["pinball"] < b["pinball_hourly"]
