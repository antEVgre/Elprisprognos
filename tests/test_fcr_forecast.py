"""FCR-D price forecast: every stage sees only closed auctions, and price limits do what they say."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos.fcr import MARKETS, run_day  # noqa: E402
from elprisprognos.fcr_forecast import STAGES, features, to_mean, walk_forward  # noqa: E402

DAYS = pd.date_range("2024-02-01", periods=190)
D = DAYS[180]


def _data(seed=0):
    rng = np.random.default_rng(seed)
    mat = lambda scale: pd.DataFrame(rng.exponential(scale, (len(DAYS), 24)), index=DAYS)   # noqa: E731
    market = {f"{f}_{a}_{p}": mat(5 if f == "price" else 200)
              for f in ("price", "volume") for a in ("early", "late") for p in ("up", "down", "n")}
    return market, mat(50)


def _change(m, first):
    """The same matrix with other values from delivery day ``first`` on."""
    m = m.copy()
    m.loc[first:] = m.loc[first:] * 3 + 7
    return m


def _open(name, stage, spot=False):
    """First delivery day whose value is still unknown at ``stage`` for delivery day D."""
    known = stage == "evening" if spot else stage != "night" and "_early_" in name
    return D + pd.Timedelta(days=1) if known else D


@pytest.mark.parametrize("stage", STAGES)
def test_features_do_not_see_open_auctions(stage):
    market, spot = _data()
    a = features(market, spot, DAYS[7:], stage).loc[D]
    later = {k: _change(v, _open(k, stage)) for k, v in market.items()}
    pd.testing.assert_frame_equal(a, features(later, _change(spot, _open("", stage, True)), DAYS[7:], stage).loc[D])


def test_each_result_is_used_once_it_is_known():
    market, spot = _data()
    early = {k: _change(v, D) if "_early_" in k else v for k, v in market.items()}
    same = lambda stage, mk, s: features(market, spot, DAYS[7:], stage).loc[D].equals(     # noqa: E731
        features(mk, s, DAYS[7:], stage).loc[D])
    assert same("night", early, spot) and not same("noon", early, spot)
    assert same("noon", market, _change(spot, D)) and not same("evening", market, _change(spot, D))


def test_forecasts_do_not_change_with_the_outcome():
    market, spot = _data()
    days = DAYS[178:181]                        # D is the last of them
    a = walk_forward(market, spot, days, n_jobs=1)
    for stage in STAGES:
        later = {k: _change(v, _open(k, stage)) for k, v in market.items()}
        b = walk_forward(later, _change(spot, _open("", stage, True)), days, n_jobs=1)
        for name in ("ridge", "gbm", "mean"):
            for k in STAGES[stage]:
                pd.testing.assert_frame_equal(a[name, stage][k], b[name, stage][k])


def test_forecast_needs_history():
    market, spot = _data()
    with pytest.raises(ValueError):
        walk_forward(market, spot, DAYS[100:101])


def test_to_mean_uses_earlier_days_and_caps_spikes():
    f = pd.DataFrame(2.0, index=DAYS, columns=range(24))
    a = f * 3
    assert to_mean(f, a).loc[D].to_numpy() == pytest.approx(6)
    assert to_mean(f, _change(a, D)).loc[D].to_numpy() == pytest.approx(6)
    assert to_mean(f, a * 1000).loc[D].to_numpy() == pytest.approx(50)
    assert to_mean(f, a).index[0] == DAYS[60]


def _day(expected, actual, **kw):
    x = np.full(24, 50.0)
    e, a = (np.repeat(np.array(v, float)[:, None], 24, axis=1) for v in (expected, actual))
    return run_day(x, x, e, x, a, "fcr", 1.0, **kw)


def test_price_limit_keeps_capacity_for_the_second_auction():
    expected = [6, 6, 4, 4]                             # first auction expected to pay more
    low, high = [2, 2, 5, 5], [7, 7, 5, 5]
    assert _day(expected, low)["fcr_late"] == pytest.approx(0, abs=1e-3)
    assert _day(expected, low, limits=True)["fcr_early"] == pytest.approx(0, abs=1e-3)
    assert _day(expected, low, limits=True)["profit"] > _day(expected, low)["profit"]
    assert _day(expected, high, limits=True)["profit"] == pytest.approx(_day(expected, high)["profit"], abs=1e-3)
    # expected to pay less, but a bid with a limit still takes a high price
    assert _day([3, 3, 4, 4], high, limits=True)["fcr_early"] > _day([3, 3, 4, 4], high)["fcr_early"] + 1


def test_updated_view_moves_only_the_open_markets():
    rng = np.random.default_rng(1)
    guess, spot = rng.normal(60, 30, 24), rng.normal(60, 30, 24)
    e, new, a = (rng.exponential(5, (len(MARKETS), 24)) for _ in range(3))
    x = run_day(guess, guess, e, spot, a, "both", 0.5)
    y = run_day(guess, guess, e, spot, a, "both", 0.5, fcr_noon=new)
    z = run_day(guess, guess, e, spot, a, "both", 0.5, fcr_noon=e, fcr_evening=new)
    assert x["fcr_early"] == pytest.approx(y["fcr_early"]) == pytest.approx(z["fcr_early"])
    assert x["day_ahead"] == pytest.approx(z["day_ahead"]) != pytest.approx(y["day_ahead"])
    assert x["fcr_late"] != pytest.approx(z["fcr_late"])
