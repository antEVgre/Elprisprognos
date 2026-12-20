"""Transmission outage features use only revisions published before the cutoff."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elprisprognos.transmission import (NOMINAL, known_capacity, parse_document,  # noqa: E402
                                        transmission_features)

XML = """<?xml version="1.0" encoding="utf-8"?>
<Unavailability_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-6:outagedocument:3:0">
  <mRID>abc</mRID><revisionNumber>2</revisionNumber><type>A78</type>
  <createdDateTime>2025-05-12T05:51:20Z</createdDateTime>
  <TimeSeries>
    <businessType>A53</businessType>
    <in_Domain.mRID codingScheme="A01">10Y1001A1001A46L</in_Domain.mRID>
    <out_Domain.mRID codingScheme="A01">10Y1001A1001A45N</out_Domain.mRID>
    <Available_Period>
      <timeInterval><start>2025-06-01T00:00Z</start><end>2025-06-03T00:00Z</end></timeInterval>
      <resolution>PT1M</resolution>
      <Point><position>1</position><quantity>6700</quantity></Point>
      <Point><position>1441</position><quantity>5700</quantity></Point>
    </Available_Period>
  </TimeSeries>
</Unavailability_MarketDocument>"""


def _umm(created, available=5700, status="A05", revision=1):
    return pd.DataFrame([dict(mrid="m", revision=revision, created=pd.Timestamp(created, tz="UTC"),
                              status=status, frm="SE_2", to="SE_3", business_type="A53",
                              start=pd.Timestamp("2025-06-10T00:00Z"),
                              end=pd.Timestamp("2025-06-12T00:00Z"), available=available)])


def test_parse_direction_and_steps():
    rows = parse_document(XML.encode())
    assert [(r["frm"], r["to"]) for r in rows] == [("SE_2", "SE_3")] * 2
    assert [r["available"] for r in rows] == [6700, 5700]
    assert rows[0]["end"] == rows[1]["start"] == pd.Timestamp("2025-06-02T00:00Z")


def test_message_after_cutoff_is_ignored():
    day = pd.DatetimeIndex(["2025-06-11"])
    # created 11:30 CEST on D-1 = after the 11:00 cutoff: not known yet
    late = _umm("2025-06-10T09:30Z")
    assert (known_capacity(late, day)[("SE_2", "SE_3")] == NOMINAL[("SE_2", "SE_3")]).all()
    # created 10:30 CEST on D-1: known
    early = _umm("2025-06-10T08:30Z")
    assert (known_capacity(early, day)[("SE_2", "SE_3")] == 5700).all()
    # a week-ahead forecast issued on D-7 does not see it either
    assert (known_capacity(early, day, lead_days=7)[("SE_2", "SE_3")] == 7300).all()


def test_latest_known_revision_wins_and_cancel_restores_nominal():
    day = pd.DatetimeIndex(["2025-06-11"])
    umm = pd.concat([_umm("2025-06-01T00:00Z", 5700, revision=1),
                     _umm("2025-06-05T00:00Z", 4000, revision=2),
                     _umm("2025-06-10T12:00Z", 0, status="A09", revision=3)])
    feat = transmission_features(umm, day)["tx_red_SE2_SE3"]
    assert (feat.to_numpy() == NOMINAL[("SE_2", "SE_3")] - 4000).all()
    umm.loc[umm.revision == 3, "created"] = pd.Timestamp("2025-06-09T00:00Z", tz="UTC")
    assert (transmission_features(umm, day)["tx_red_SE2_SE3"].to_numpy() == 0).all()
