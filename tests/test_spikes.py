"""Spike model: threshold, implied probability, features and training use the past only."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos.live import gate_closure  # noqa: E402
from elprisprognos.live_eval import spike_board  # noqa: E402
from elprisprognos.spikes import (LogisticClassifier, corrected_point, implied_probability,  # noqa: E402
                                  spike_features, spike_threshold, walk_forward)


@pytest.fixture
def world():
    rng = np.random.default_rng(3)
    days = pd.date_range("2024-01-01", periods=260, freq="D")
    frame = lambda a: pd.DataFrame(a, index=days, columns=range(24))  # noqa: E731
    load = frame(rng.normal(9000, 1500, (260, 24)))
    price = frame(50 + (load.to_numpy() - 9000) / 40 + rng.normal(0, 10, (260, 24)))
    point = frame(price.to_numpy() + rng.normal(0, 8, (260, 24)))
    return days, price, point, load


def _features(days, price, point, load, use):
    thr = spike_threshold(price, use)
    imp = implied_probability(price, point, thr)
    X = spike_features(price, thr, {"load_fc_SE_3": load}, pd.DataFrame(index=days),
                       {"DE": price * 1.1}, {"ens": point}, imp)
    return thr, imp, X


def test_nothing_from_delivery_day_or_later_is_used(world):
    days, price, point, load = world
    use, day = days[95:], days[220]
    thr, imp, X = _features(days, price, point, load, use)
    poisoned = price.copy()
    poisoned.loc[day:] = 1e6
    thr2, imp2, X2 = _features(days, poisoned, point, load, use)
    assert thr[day] == thr2[day]
    np.testing.assert_allclose(imp.loc[day], imp2.loc[day])
    pd.testing.assert_frame_equal(X.loc[[day]], X2.loc[[day]])


def test_walk_forward_trains_on_the_past_only(world):
    days, price, point, load = world
    thr, _, X = _features(days, price, point, load, days[95:])
    y = pd.Series((price.loc[thr.index].gt(thr, axis=0)).to_numpy().ravel().astype(float), index=X.index)
    day = days[220]
    make = lambda: LogisticClassifier(["load_fc_SE_3", "fc_ens"])  # noqa: E731
    p1 = walk_forward(make, X, y, day, day, n_jobs=1)
    y2 = y.copy()
    y2[y2.index.get_level_values(0) >= day] = 1 - y2[y2.index.get_level_values(0) >= day]
    np.testing.assert_allclose(p1, walk_forward(make, X, y2, day, day, n_jobs=1))


def test_threshold_is_the_quantile_of_the_known_window(world):
    days, price, *_ = world
    d = days[150]
    expected = np.quantile(price.loc[d - pd.Timedelta(days=90):d - pd.Timedelta(days=1)], 0.95)
    assert spike_threshold(price, pd.DatetimeIndex([d]))[d] == pytest.approx(expected)


def test_implied_probability_rises_with_the_forecast(world):
    days, price, point, _ = world
    thr = spike_threshold(price, days[95:])
    d = days[230]
    p = implied_probability(price, point, thr).loc[d]
    higher = point.copy()
    higher.loc[d] += 60
    assert (implied_probability(price, higher, thr).loc[d] >= p).all()
    assert p.between(0, 1, inclusive="neither").all()


def test_correction_never_lowers_the_forecast():
    point, p = pd.Series([50.0, 200.0]), pd.Series([0.5, 0.9])
    assert corrected_point(point, p, pd.Series([150.0, 150.0])).tolist() == [100.0, 200.0]


def test_live_board_counts_only_forecasts_made_before_gate_closure(tmp_path):
    days = pd.date_range("2027-01-01", periods=2)
    m = pd.DataFrame(100.0, index=days, columns=range(24))
    s = pd.DataFrame({"delivery_day": np.repeat(days, 24), "hour": np.tile(np.arange(24), 2),
                      "threshold": 90.0, "p_implied": 0.5, "p_spike": 0.8, "source": "live"})
    # the second day's forecast was finished after gate closure and must not count
    s["issued_at"] = [gate_closure(d) + pd.Timedelta(hours=-1 if d == days[0] else 1) for d in s.delivery_day]
    s.to_parquet(tmp_path / "spikes.parquet")
    b = spike_board(tmp_path, m)
    assert b["days"] == 1 and b["spike_hours"] == 24
    assert b["brier"] == pytest.approx(0.04) and b["brier_implied"] == pytest.approx(0.25)


def test_late_run_never_replaces_a_live_spike_forecast(tmp_path, monkeypatch, world):
    from types import SimpleNamespace

    from elprisprognos import live, spikes
    issue, day = pd.Timestamp("2026-12-20"), pd.Timestamp("2026-12-21")
    stub = [SimpleNamespace(name=n, hourly_exog={}, daily_exog=None, price_exog={}) for n in ("lear_h1", "gbm_h1")]
    monkeypatch.setattr(live, "build_horizon_models", lambda *a: (world[1], stub))
    monkeypatch.setattr(live, "update_members", lambda *a: {})
    idx = pd.MultiIndex.from_product([[day], range(24)])
    value = {"p": 0.1}
    monkeypatch.setattr(spikes, "spike_forecast", lambda *a, **k: pd.DataFrame(
        {"threshold": 100.0, "p_implied": 0.1, "p_spike": value["p"]}, index=idx))
    live.spike_risk(issue, tmp_path, tmp_path, now=gate_closure(day) - pd.Timedelta(hours=1))
    value["p"] = 0.9
    live.spike_risk(issue, tmp_path, tmp_path, now=gate_closure(day) + pd.Timedelta(hours=1))
    stored = pd.read_parquet(tmp_path / "spikes.parquet")
    assert len(stored) == 24 and (stored.p_spike == 0.1).all() and (stored.source == "live").all()
