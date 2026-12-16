"""Live forecast helpers."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos.live import gate_closure  # noqa: E402


def test_gate_closure_is_noon_cet_on_previous_day():
    assert gate_closure(pd.Timestamp("2026-01-15")) == pd.Timestamp("2026-01-14 11:00", tz="UTC")  # CET
    assert gate_closure(pd.Timestamp("2026-07-15")) == pd.Timestamp("2026-07-14 10:00", tz="UTC")  # CEST
