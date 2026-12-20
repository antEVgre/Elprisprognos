"""Planned transmission outages (REMIT UMMs) as they were known at gate closure.

Why this matters
----------------
SE3 is a transit zone. Its price is set by how much cheap power can come in
from the north (the SE2->SE3 cut, "snitt 2", ~7 GW) and how much SE3 and SE4
can export to the more expensive continent (Germany, Poland, Lithuania,
Denmark). When a cut towards the north is reduced, SE3 decouples from the
cheap hydro zones; when the export links to the continent are reduced, SE3
decouples from German prices in the other direction. Both effects show up as
price spikes (or as missing spikes) that a model which only sees prices,
weather, load and nuclear cannot anticipate.

What is known before the auction
--------------------------------
Since 30 October 2024 the Nordic day-ahead market uses flow-based market
coupling: there is no longer one NTC value per border, and the Nordic TSOs
stopped publishing day-ahead NTCs on ENTSO-E (the API answers "no matching
data" for every SE3 border, before and after the switch). The flow-based
parameters (PTDFs, RAMs, max net positions) are published by JAO each morning
before gate closure, but JAO only starts at go-live in October 2024, which
leaves less than half of a 728-day training window.

What *is* published on ENTSO-E for the whole period is the TSOs' REMIT
outage messages for transmission ("Unavailability of transmission
infrastructure", document type A78). Svenska kraftnät reports every planned
reduction of a corridor as the *remaining available capacity* in MW per
direction, e.g. "SE2->SE3: 5,700 MW from 19 April to 17 September 2025".
They are published days to months in advance, so they are a forward-looking
capacity signal with a clean timestamp.

Leakage control
---------------
Exactly as for nuclear outages (``outages.py``): the list query only returns
the latest revision, and these messages are revised often (the example above
went through six revisions, the last one three days before it ended). We
download the full revision history of every message and, for delivery day D,
use for each message only the latest revision created before 11:00
Europe/Brussels on D-h.

Output: for each corridor direction the *reduction* of available capacity
(MW, nominal minus the lowest announced value) per delivery hour, aggregated
into four features fixed before any price result was seen (see ``FEATURES``).
"""

from __future__ import annotations

import io
import os
import time
import zipfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

API = "https://web-api.tp.entsoe.eu/api"
CUTOFF_HOUR = 11           # local time Europe/Brussels on D-h, as for nuclear UMMs
_NS = {"n": "urn:iec62325.351:tc57wg16:451-6:outagedocument:3:0"}

EIC = {"SE_2": "10Y1001A1001A45N", "SE_3": "10Y1001A1001A46L", "SE_4": "10Y1001A1001A47J",
       "NO_1": "10YNO-1--------2", "FI": "10YFI-1--------U", "DK_1": "10YDK-1--------W",
       "DK_2": "10YDK-2--------M", "DE_LU": "10Y1001A1001A82H", "PL": "10YPL-AREA-----S",
       "LT": "10YLT-1001A0008Q"}
ZONE = {v: k for k, v in EIC.items()}

# Nominal capacity (MW) per direction: the maximum day-ahead capacity of each
# corridor before reductions, i.e. the value an outage message reduces. These
# are the maximum NTCs of the pre-flow-based market (Nord Pool / Svenska
# kraftnät), fixed grid properties that were known in advance. They agree with
# the highest values the TSOs report in the A78 messages for most directions;
# the few messages that report more (e.g. SE3->SE4 up to 6,200 MW on single
# days) are clipped to zero reduction. Directions are (from, to); SE3->SE2 has
# no messages in 2022-2026 and is listed only for completeness.
NOMINAL = {
    ("SE_2", "SE_3"): 7300, ("SE_3", "SE_2"): 7300,
    ("NO_1", "SE_3"): 2145, ("SE_3", "NO_1"): 2095,
    ("FI", "SE_3"): 1200, ("SE_3", "FI"): 1200,
    ("DK_1", "SE_3"): 715, ("SE_3", "DK_1"): 715,
    ("SE_4", "SE_3"): 2000, ("SE_3", "SE_4"): 5400,
    ("SE_4", "DE_LU"): 615, ("SE_4", "PL"): 600, ("SE_4", "LT"): 700, ("SE_4", "DK_2"): 1300,
}
CORRIDORS = list(NOMINAL)

# Four hourly features, fixed before the experiment was run:
FEATURES = {
    # the north-south cut: imports of cheap hydro power into SE3
    "tx_red_SE2_SE3": [("SE_2", "SE_3")],
    # every other import route into SE3
    "tx_red_imp_other": [("NO_1", "SE_3"), ("FI", "SE_3"), ("DK_1", "SE_3"), ("SE_4", "SE_3")],
    # exports out of SE3 to its neighbours (SE4 is the route to the continent)
    "tx_red_exp_SE3": [("SE_3", "NO_1"), ("SE_3", "FI"), ("SE_3", "DK_1"), ("SE_3", "SE_4")],
    # SE4's links to the continent and Baltics, which couple SE3/SE4 to German prices
    "tx_red_exp_SE4_cont": [("SE_4", "DE_LU"), ("SE_4", "PL"), ("SE_4", "LT"), ("SE_4", "DK_2")],
}

CACHE = "entsoe_transmission_umm.parquet"
THREADS = 16   # the API takes ~25 s per query but allows 400 requests a minute


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def _get(params: dict, tries: int = 6) -> list[bytes]:
    """One API page as a list of XML documents ([] if nothing matches).

    The API answers busy periods with JSON gateway errors or 5xx; retry those."""
    import requests
    key = os.environ.get("ENTSOE_API_KEY")
    if not key:
        raise RuntimeError("Set the ENTSOE_API_KEY environment variable (see README).")
    for attempt in range(tries):
        try:
            r = requests.get(API, params={"securityToken": key, **params}, timeout=120)
        except requests.exceptions.RequestException:
            r = None
        if r is not None:
            ct = r.headers.get("content-type", "")
            if "zip" in ct:
                z = zipfile.ZipFile(io.BytesIO(r.content))
                return [z.read(n) for n in z.namelist()]
            if "xml" in ct and "No matching data" in r.text:
                return []
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"ENTSO-E A78 query failed after {tries} tries: {params}")


def _query(frm: str, to: str, start: pd.Timestamp, end: pd.Timestamp, **kw) -> list[bytes]:
    """All documents for one direction and window, following 200-document pages."""
    out, offset = [], 0
    while True:
        docs = _get({"documentType": "A78", "In_Domain": EIC[to], "Out_Domain": EIC[frm],
                     "periodStart": start.strftime("%Y%m%d%H%M"),
                     "periodEnd": end.strftime("%Y%m%d%H%M"), "offset": offset,
                     **{k: v for k, v in kw.items() if v is not None}})
        out += docs
        if len(docs) < 200:
            return out
        offset += 200


def parse_document(xml: bytes) -> list[dict]:
    """One A78 document (one revision) -> rows of available MW per time block and direction.

    ``Available_Period`` points (curveType A03) hold the remaining available
    capacity in the direction out_Domain -> in_Domain until the next point."""
    root = ET.fromstring(xml)
    g = lambda el, tag: el.findtext(f"n:{tag}", namespaces=_NS)  # noqa: E731
    head = dict(mrid=g(root, "mRID"), revision=int(g(root, "revisionNumber")),
                created=pd.Timestamp(g(root, "createdDateTime")),
                status=g(root, "docStatus/n:value") or "A05")
    rows = []
    for ts in root.findall("n:TimeSeries", _NS):
        frm, to = ZONE.get(g(ts, "out_Domain.mRID")), ZONE.get(g(ts, "in_Domain.mRID"))
        if (frm, to) not in NOMINAL:
            continue
        btype = g(ts, "businessType")   # A53 planned, A54 unplanned
        for per in ts.findall("n:Available_Period", _NS):
            p0 = pd.Timestamp(per.findtext("n:timeInterval/n:start", namespaces=_NS))
            p1 = pd.Timestamp(per.findtext("n:timeInterval/n:end", namespaces=_NS))
            res = pd.Timedelta(per.findtext("n:resolution", namespaces=_NS))
            pts = sorted((int(p.findtext("n:position", namespaces=_NS)),
                          float(p.findtext("n:quantity", namespaces=_NS)))
                         for p in per.findall("n:Point", _NS))
            for i, (pos, q) in enumerate(pts):
                b0 = p0 + (pos - 1) * res
                b1 = p0 + (pts[i + 1][0] - 1) * res if i + 1 < len(pts) else p1
                if b1 > b0:
                    rows.append(dict(head, frm=frm, to=to, business_type=btype,
                                     start=b0, end=min(b1, p1), available=q))
    return rows


def download_transmission_umm(start: str, end: str, cache_dir: Path | str = "data",
                              refresh: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Full revision history of all transmission outages on the corridors in ``NOMINAL``.

    Same two steps as ``outages.download_nuclear_umm``: yearly list queries per
    direction (active and cancelled) give every message in its latest
    revision; a query by mRID then returns all revisions of messages that were
    revised."""
    path = Path(cache_dir) / CACHE
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    s, e = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    windows = []
    a = s
    while a < e:
        windows.append((a, min(a + pd.DateOffset(years=1), e)))
        a = windows[-1][1]

    def listing(job):
        (frm, to), (w0, w1), status = job
        return [r for d in _query(frm, to, w0, w1, docStatus=status) for r in parse_document(d)]

    jobs = [(c, w, st) for c in CORRIDORS for w in windows for st in (None, "A09")]
    latest: dict[tuple, list[dict]] = {}
    # the listing alone takes a while: keep it so an interrupted download resumes
    part = path.with_suffix(".listing.parquet")
    if part.exists() and not refresh:
        listed = pd.read_parquet(part)
        rows_by_job = [(((f, t), None, None), g.to_dict("records"))
                       for (f, t), g in listed.groupby(["frm", "to"])]
    else:
        with ThreadPoolExecutor(THREADS) as pool:
            rows_by_job = list(zip(jobs, pool.map(listing, jobs)))
        pd.DataFrame([r for _, rows in rows_by_job for r in rows]).to_parquet(part)
    for job, rows in rows_by_job:
        for r in rows:
            latest.setdefault((job[0], r["mrid"], r["revision"]), []).append(r)
    # keep the newest revision per (corridor, mrid)
    newest: dict[tuple, list[dict]] = {}
    for (c, mrid, rev), rows in sorted(latest.items(), key=lambda kv: kv[0][2]):
        newest[(c, mrid)] = rows
    if verbose:
        print(f"  transmission UMMs: {len(newest)} messages, "
              f"{sum(r[0]['revision'] > 1 for r in newest.values())} revised", flush=True)

    def history(key):
        (frm, to), mrid = key
        rows = newest[key]
        if rows[0]["revision"] == 1:
            return rows
        w0 = (min(r["start"] for r in rows) - pd.Timedelta(days=182)).floor("D")
        w1 = w0 + pd.Timedelta(days=364)
        docs = _query(frm, to, w0, w1, mRID=mrid)
        return [r for d in docs for r in parse_document(d)] or rows

    keys = sorted(newest)
    with ThreadPoolExecutor(THREADS) as pool:
        rows = [r for res in pool.map(history, keys) for r in res]
    df = (pd.DataFrame(rows)
          .drop_duplicates(["mrid", "revision", "frm", "to", "start"])
          .reset_index(drop=True))
    df.to_parquet(path)
    part.unlink(missing_ok=True)
    return df


def update_transmission_umm(start: str, end: str, cache_dir: Path | str = "data") -> None:
    """Add the current revision of every message overlapping [start, end) to the cache,
    so that a daily run records each revision as it is published."""
    path = Path(cache_dir) / CACHE
    if not path.exists():
        return
    s, e = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    rows = [r for c in CORRIDORS for st in (None, "A09")
            for d in _query(*c, s, e, docStatus=st) for r in parse_document(d)]
    old = pd.read_parquet(path)
    df = (pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
          .drop_duplicates(["mrid", "revision", "frm", "to", "start"]).reset_index(drop=True))
    df.to_parquet(path)


# --------------------------------------------------------------------------- #
# Point-in-time features
# --------------------------------------------------------------------------- #
def known_capacity(umm: pd.DataFrame, days: pd.DatetimeIndex, lead_days: int = 1,
                   cutoff_hour: int = CUTOFF_HOUR) -> dict[tuple, np.ndarray]:
    """{direction: (day x 24) available MW} as known at the cutoff on D-``lead_days``.

    Hours not covered by any active message get the nominal capacity. Where
    messages overlap, the lowest announced capacity applies (each message
    describes the corridor's remaining capacity given one set of outages; the
    TSO's aggregated message already combines simultaneous ones). Hours follow
    the project's 24-local-hours convention (see ``outages.known_unavailability``).
    """
    out = {c: np.full((len(days), 24), float(NOMINAL[c])) for c in CORRIDORS}
    if umm.empty:
        return out
    rev = (umm[["mrid", "revision", "created", "status"]].drop_duplicates(["mrid", "revision"])
           .sort_values(["mrid", "created"]))
    created = rev.created.values.astype("datetime64[ns]")
    blocks = {}
    for (mrid, r), g in umm.groupby(["mrid", "revision"]):
        blocks[(mrid, r)] = [(c, gc.start.dt.tz_convert("UTC").dt.tz_localize(None).values,
                              gc.end.dt.tz_convert("UTC").dt.tz_localize(None).values,
                              gc.available.values)
                             for c, gc in g.groupby(["frm", "to"])]
    for i, d in enumerate(days):
        cutoff = (pd.Timestamp(d) - pd.Timedelta(days=lead_days) + pd.Timedelta(hours=cutoff_hour)) \
            .tz_localize("Europe/Brussels").tz_convert("UTC").tz_localize(None)
        hours = pd.date_range(pd.Timestamp(d).tz_localize("Europe/Stockholm"), periods=24, freq="h")
        h0 = hours.tz_convert("UTC").tz_localize(None).values.astype("datetime64[ns]")
        h1 = h0 + np.timedelta64(1, "h")
        known = rev[created <= np.datetime64(cutoff)].groupby("mrid").tail(1)
        known = known[known.status == "A05"]           # cancelled -> no reduction
        for mrid, r in zip(known.mrid, known.revision):
            for c, s, e, cap in blocks[(mrid, r)]:
                # an hour counts as reduced if any part of it is reduced (the
                # auction clears the whole hour against the tightest capacity)
                hit = (s[:, None] < h1[None, :]) & (e[:, None] > h0[None, :])
                if hit.any():
                    capm = np.where(hit, cap[:, None], np.inf).min(axis=0)
                    out[c][i] = np.minimum(out[c][i], capm)
    return out


def transmission_features(umm: pd.DataFrame, days: pd.DatetimeIndex,
                          lead_days: int = 1) -> dict[str, pd.DataFrame]:
    """{feature: (day x hour) MW of announced capacity reduction} for ``FEATURES``."""
    cap = known_capacity(umm, days, lead_days)
    idx = pd.DatetimeIndex(days, name="delivery_day")
    return {name: pd.DataFrame(sum(np.clip(NOMINAL[c] - cap[c], 0, None) for c in dirs),
                               index=idx, columns=range(24))
            for name, dirs in FEATURES.items()}
