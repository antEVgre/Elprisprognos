"""Shadow forecasts: the weather blend and the scoring against the live model."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos.live import gate_closure  # noqa: E402
from elprisprognos.live_eval import shadow_board  # noqa: E402
from elprisprognos.weather_runs import _path, blend_raw  # noqa: E402


def test_blend_skips_missing_models_and_values(tmp_path):
    idx = pd.date_range("2026-05-01", periods=3, freq="h", tz="UTC")
    pd.DataFrame({"a|wind_speed_100m": [1.0, 2.0, 3.0]}, index=idx) \
        .to_parquet(_path(tmp_path, "fresh", "ecmwf_ifs"))
    pd.DataFrame({"a|wind_speed_100m": [3.0, np.nan]}, index=idx[:2]) \
        .to_parquet(_path(tmp_path, "fresh", "gfs_global"))
    out = blend_raw(tmp_path, "fresh", ["ecmwf_ifs", "gfs_global", "icon_eu"])  # no icon cached
    assert out["a|wind_speed_100m"].tolist() == [2.0, 2.0, 3.0]


def _store(days, value, issued):
    return pd.DataFrame({"delivery_day": np.repeat(days, 24), "hour": np.tile(np.arange(24), len(days)),
                         "point": value, "issued_at": issued, "source": "live"})


def test_shadow_board_counts_only_forecasts_made_before_gate_closure(tmp_path):
    days = pd.date_range("2027-01-01", periods=40)
    m = pd.DataFrame(100.0, index=days, columns=range(24))
    early = [gate_closure(d) - pd.Timedelta(hours=2) for d in np.repeat(days, 24)]
    prod = _store(days, 110.0, early).assign(horizon=1)
    prod.to_parquet(tmp_path / "forecasts.parquet")
    sh = _store(days, 104.0, early).assign(variant="ecmwf_fresh")
    late = sh.copy().assign(variant="blend_fresh", point=100.0,
                            issued_at=[gate_closure(d) + pd.Timedelta(hours=1) for d in sh.delivery_day])
    pd.concat([sh, late]).to_parquet(tmp_path / "shadow.parquet")
    board = shadow_board(tmp_path, m)
    assert set(board.variant) == {"ecmwf_fresh"}        # the late one never counts
    r = board.iloc[0]
    assert r.days == 40 and np.isclose(r.mae, 4.0) and np.isclose(r.mae_production, 10.0)
    assert not r.switch                                  # fewer than 90 days
