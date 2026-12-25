"""Day-ahead + FCR-D: plans respect the reserve rules, and no stage sees the future."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos import battery  # noqa: E402
from elprisprognos.battery import Battery  # noqa: E402
from elprisprognos.fcr import MARKETS, Reserve, expected_fcr, plan, run_day, settle  # noqa: E402

B, R = Battery(), Reserve()


def _check(trade, v, soc0, b=B, r=R):
    eta = np.sqrt(b.efficiency)
    up, down = v[0] + v[2], v[1] + v[3]
    soc = soc0 + np.r_[0, np.cumsum(np.where(trade < 0, -trade * eta, -trade / eta))]
    assert (trade + up + r.recovery * down).max() <= b.power + 1e-5
    assert (-trade + down + r.recovery * up).max() <= b.power + 1e-5
    for s in (soc[:-1], soc[1:]):       # 20 minutes of energy and room, all through the hour
        assert (s - up * r.endurance / eta).min() >= -1e-5
        assert (b.energy - s - down * r.endurance * eta).min() >= -1e-5
    assert soc[-1] == pytest.approx(soc0, abs=1e-5)


@pytest.mark.parametrize("level", [60, 0])      # 0: many negative prices
@pytest.mark.parametrize("soc0", [0.0, 1.0])
def test_plan_respects_power_and_energy(level, soc0):
    rng = np.random.default_rng(1)
    for _ in range(15):
        _check(*plan(rng.normal(level, 40, 24), rng.exponential(4, (4, 24)), soc0=soc0), soc0)


def test_without_netting_trades_and_reserve_share_the_power():
    rng, r = np.random.default_rng(2), Reserve(netting=False)
    for _ in range(10):
        trade, v = plan(rng.normal(60, 40, 24), rng.exponential(4, (4, 24)), r=r, soc0=1.0)
        up, down = v[0] + v[2], v[1] + v[3]
        assert (np.abs(trade) + np.maximum(up + 0.2 * down, down + 0.2 * up)).max() <= 1 + 1e-5


def test_reserve_only_sells_five_sixths_in_each_direction():
    trade, v = plan(np.full(24, 50.0), np.full((4, 24), 3.0), soc0=1.0)
    assert np.abs(trade).max() == pytest.approx(0, abs=1e-6)
    assert (v[0] + v[2]) == pytest.approx(1 / 1.2, abs=1e-5)
    assert (v[1] + v[3]) == pytest.approx(1 / 1.2, abs=1e-5)


def test_without_reserve_it_is_the_day_ahead_battery():
    rng = np.random.default_rng(3)
    for level in (60, 0):
        p = rng.normal(level, 40, 24)
        trade, v = plan(p, np.full((4, 24), 5.0), soc0=0.0, sell_fcr=False)
        old = battery.settle(battery.optimise(p), p)["profit"]
        assert v.sum() == pytest.approx(0)
        assert settle(trade, v, p, np.zeros((4, 24)))["profit"] == pytest.approx(old, abs=1e-3)


def test_perfect_foresight_is_an_upper_bound():
    rng = np.random.default_rng(4)
    for _ in range(10):
        spot, fcr = rng.normal(60, 40, 24), rng.exponential(5, (4, 24))
        guess, fcr_guess = spot + rng.normal(0, 30, 24), rng.exponential(5, (4, 24))
        best = run_day(spot, spot, fcr, spot, fcr, "both", 1.0)["profit"]
        for strategy in ("day-ahead", "fcr", "both"):
            assert run_day(guess, guess, fcr_guess, spot, fcr, strategy, 1.0)["profit"] <= best + 1e-3


def test_actual_prices_only_move_what_is_decided_after_them():
    """New FCR prices change no volume, and a new day-ahead price cannot change the trades."""
    rng = np.random.default_rng(5)
    guess, exp = rng.normal(60, 40, 24), rng.exponential(5, (4, 24))
    a = run_day(guess, guess, exp, rng.normal(60, 40, 24), np.zeros((4, 24)), "both", 1.0)
    b = run_day(guess, guess, exp, rng.normal(60, 40, 24), np.full((4, 24), 9.0), "both", 1.0)
    for k in ("discharged", "up_mw", "down_mw"):
        assert a[k] == pytest.approx(b[k], abs=1e-6)


def test_expected_reserve_price_uses_earlier_days_only():
    days = pd.date_range("2026-01-01", periods=20)
    m = pd.DataFrame(np.arange(20.0)[:, None] * np.ones(24), index=days)
    e = expected_fcr({k: m for k in MARKETS}, days[10:12], 3, "mean")
    assert e[MARKETS[0]].iloc[0, 0] == pytest.approx(8)         # days 7, 8, 9
