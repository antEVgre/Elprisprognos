"""Price scenarios: right marginals, right dependence, and the live range uses past days only."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos import live  # noqa: E402
from elprisprognos.battery import Battery, optimise, settle  # noqa: E402
from elprisprognos.live_eval import battery_board  # noqa: E402
from elprisprognos.quarter_bands import day_bands  # noqa: E402
from elprisprognos.quarters import COLUMNS  # noqa: E402
from elprisprognos.scenarios import (METHODS, day_scenarios, plan_profit, profit_quantiles,  # noqa: E402
                                     variogram_score)

SHAPE = np.repeat(80 + 40 * np.sin(np.arange(24) / 24 * 2 * np.pi), 4)
ISSUE = pd.Timestamp("2026-06-30")


def world(n, rng, common=8.0, own=20.0):
    """Forecasts, and outcomes whose errors share a whole-day part and an evening part."""
    point = SHAPE + rng.normal(0, 5, (n, 1))
    err = rng.normal(0, common, (n, 1)) + rng.normal(0, 2, (n, 96))
    err[:, 64:84] += rng.normal(0, own, (n, 1))
    actual = point + err
    return actual.reshape(n, 24, 4).mean(axis=2), actual, point


@pytest.mark.parametrize("method", ["comonotone", "schaake", "copula"])
def test_scenarios_keep_the_published_bands(method):
    ha, qa, qp = world(182, np.random.default_rng(0))
    x = day_scenarios(method, ha, qa, qp, SHAPE)
    band = day_bands("pooled", ha, qp.reshape(-1, 24, 4).mean(axis=2), qa.reshape(-1, 24, 4),
                     qp.reshape(-1, 24, 4), SHAPE[::4], SHAPE.reshape(24, 4))
    assert x.shape[1] == 96
    assert np.abs(np.quantile(x, [0.25, 0.5, 0.75], axis=0).T - band[:, [4, 9, 14]]).mean() < 1.5


def test_only_scenarios_with_dependence_cover_the_daily_profit():
    ha, qa, qp = world(382, np.random.default_rng(1))
    hits = {k: [] for k in METHODS if k != "comonotone"}
    for i in range(182, 382, 2):
        w, v = slice(i - 182, i), optimise(qp[i], dt=0.25)
        for k in hits:
            q = profit_quantiles(v, day_scenarios(k, ha[w], qa[w], qp[w], qp[i]))
            hits[k].append(q[0] <= plan_profit(v, qa[i]) <= q[-1])
    cover = {k: np.mean(h) for k, h in hits.items()}
    assert min(cover[k] for k in ("paths", "schaake", "copula")) > 0.8
    assert cover["independent"] < 0.7


def test_plan_profit_matches_the_settlement():
    rng, b = np.random.default_rng(2), Battery(wear=7.0)
    v, prices = optimise(SHAPE, b, 0.25), rng.normal(60, 30, (5, 96))
    np.testing.assert_allclose(plan_profit(v, prices, b), [settle(v, p, b)["profit"] for p in prices])


def test_variogram_score_punishes_missing_dependence():
    ha, qa, qp = world(183, np.random.default_rng(3), common=30.0)
    good, bad = (np.mean([variogram_score(day_scenarios(k, ha[:182], qa[:182], qp[:182], qp[i]), qa[i])
                          for i in range(0, 183, 10)]) for k in ("schaake", "independent"))
    assert good < bad


@pytest.fixture
def stored(tmp_path, monkeypatch):
    """A live folder with 15-minute forecasts day by day, and prices running past the issue day."""
    ha, qa, qp = world(200, np.random.default_rng(4))
    days = pd.date_range(end=ISSUE + pd.Timedelta(days=5), periods=200, name="delivery_day")
    pd.DataFrame(qp, days, COLUMNS).stack([0, 1], future_stack=True).rename("price").reset_index() \
        .to_parquet(tmp_path / "quarters.parquet", index=False)
    frames = {"m": pd.DataFrame(ha, days, range(24)), "quarters": pd.DataFrame(qa, days, COLUMNS)}
    pd.DataFrame({"price": [0.0]}).to_parquet(tmp_path / "prices_SE3_raw.parquet")
    monkeypatch.setattr(live, "load_matrix", lambda *_: frames["m"])
    monkeypatch.setattr("elprisprognos.quarters.quarter_matrix", lambda *_: frames["quarters"])
    return tmp_path, frames


def test_live_profit_range_ignores_prices_after_the_issue_day(stored):
    folder, frames = stored
    now = pd.Timestamp("2026-06-30 08:00", tz="UTC")
    run = lambda: live.battery_forecast(ISSUE, folder, folder, now)[live.QCOLS].to_numpy(float)  # noqa: E731
    before = run()
    assert (np.diff(before) >= 0).all()
    for f in frames.values():
        f.loc[f.index > ISSUE] = 1e6
    np.testing.assert_array_equal(before, run())
    for f in frames.values():
        f.loc[ISSUE - pd.Timedelta(days=20):ISSUE] = 1e6       # and the check has teeth
    assert not np.allclose(before, run())


def test_battery_board_scores_live_plans_only(stored):
    folder, frames = stored
    live.battery_forecast(ISSUE, folder, folder, pd.Timestamp("2026-06-30 08:00", tz="UTC"))
    live.battery_forecast(ISSUE + pd.Timedelta(days=1), folder, folder, pd.Timestamp("2026-07-01 15:00", tz="UTC"))
    b = battery_board(folder, frames["quarters"])
    row = pd.read_parquet(folder / "battery.parquet").iloc[0]
    day = ISSUE + pd.Timedelta(days=1)
    assert b["days"] == 1
    assert b["profit"] == pytest.approx(settle(np.asarray(row.volumes), frames["quarters"].loc[day].to_numpy())["profit"])
