"""The 00 UTC run of day R may only feed delivery day R+1 ('fresh') and R+2 ('old')."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos.live import gate_closure  # noqa: E402
from elprisprognos.weather_runs import _split  # noqa: E402

PUBLISHED_UTC_HOURS = 7  # Open-Meteo has the 00 UTC ECMWF run at about 06:30 UTC


def _run(day):
    idx = pd.date_range(day, periods=72, freq="h", tz="UTC")
    return pd.DataFrame({"x": np.arange(72.0)}, index=idx)


def test_split_assigns_whole_local_days():
    for day in ["2025-01-15", "2025-07-15", "2025-03-29", "2025-10-25"]:  # incl. DST eves
        run = pd.Timestamp(day)
        parts = _split(run, _run(day))
        for k, offset in (("fresh", 1), ("old", 2)):
            local = parts[k].index.tz_convert("Europe/Stockholm").tz_localize(None).normalize()
            assert (local == run + pd.Timedelta(days=offset)).all()
            assert len(parts[k]) in (23, 24, 25)


def test_fresh_run_is_published_before_gate_closure():
    for day in ["2025-01-15", "2025-07-15"]:  # CET and CEST
        run = pd.Timestamp(day)
        published = run.tz_localize("UTC") + pd.Timedelta(hours=PUBLISHED_UTC_HOURS)
        assert published < gate_closure(run + pd.Timedelta(days=1))
