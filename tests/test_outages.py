"""Nuclear outage features must only use UMM revisions published before the cutoff."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos.outages import known_unavailability  # noqa: E402

T = lambda s: pd.Timestamp(s, tz="UTC")  # noqa: E731


def _row(mrid, rev, created, start, end, mw, status="A05", unit="G1", nominal=1000.0):
    return dict(mrid=mrid, revision=rev, doc_type="A77", created=T(created), status=status,
                plant=unit, unit_name=unit, nominal=nominal, business_type="A53", start=T(start),
                end=T(end), unavailable=mw, area="SE3")


def test_extension_published_after_cutoff_is_not_used():
    # Planned outage until 2025-04-10; extended to 2025-05-01 by a revision
    # published at 14:00 CEST on 2025-04-10, i.e. *after* gate closure for 04-11.
    umm = pd.DataFrame([
        _row("a", 1, "2024-12-01 08:00", "2025-03-29 22:00", "2025-04-10 22:00", 1000),
        _row("a", 2, "2025-04-10 12:00", "2025-03-29 22:00", "2025-05-01 22:00", 1000),
    ])
    days = pd.DatetimeIndex(["2025-04-10", "2025-04-11", "2025-04-12"])
    out = known_unavailability(umm, days, "SE3")
    assert (out.loc["2025-04-10"] == 1000).all()   # revision 1 covers all of 04-10 (local)
    assert (out.loc["2025-04-11"] == 0).all()      # rev 2 not known at 11:00 CEST on 04-10
    assert (out.loc["2025-04-12"] == 1000).all()   # rev 2 known by 04-11


def test_cancellation_and_unit_cap():
    umm = pd.DataFrame([
        _row("a", 1, "2025-01-01", "2025-02-01", "2025-03-01", 800),
        _row("b", 1, "2025-01-01", "2025-02-01", "2025-03-01", 800),   # overlaps 'a', same unit
        _row("c", 1, "2025-01-01", "2025-02-01", "2025-03-01", 300, unit="G2"),
        _row("c", 2, "2025-01-20", "2025-02-01", "2025-03-01", 300, unit="G2", status="A09"),
    ])
    out = known_unavailability(umm, pd.DatetimeIndex(["2025-02-10"]), "SE3")
    np.testing.assert_allclose(out.iloc[0], 1000)  # G1 capped at nominal, G2 cancelled
