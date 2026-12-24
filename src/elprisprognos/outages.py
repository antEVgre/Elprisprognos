"""Nuclear outages (REMIT UMMs) as they were known at day-ahead gate closure.

Why this matters
----------------
Swedish nuclear (Forsmark, Ringhals, Oskarshamn, all in SE3) is ~6.9 GW of
must-run base load, a large share of SE3 supply. When a reactor is off, SE3
has to import from the north (bounded by the SE2->SE3 cut) or from the
continent, and the price moves towards the more expensive neighbours. Finnish
nuclear (Olkiluoto 1-3, Loviisa 1-2, ~4.4 GW) matters for the same reason via
the SE3-FI link.

Under REMIT (EU 1227/2011), producers must publish every planned or unplanned
unavailability of >= 100 MW as an Urgent Market Message (UMM), usually within
an hour. ENTSO-E republishes them as "Unavailability of generation units"
(document type A80). Every update of an outage (extension, changed capacity,
cancellation) is a new *revision* of the same document mRID, stamped with
``createdDateTime``.

Leakage control
---------------
The list query of the ENTSO-E API only returns the *latest* revision. Using it
directly would leak: e.g. Oskarshamn 3's 2025 annual outage was announced in
2021 for three weeks and was then extended 13 times to seven months. A model
trained on the final revision would "know" in April that the unit stays off
until November. We therefore download the complete revision history of every
nuclear outage (querying the API by mRID) and, for delivery day D, use for each
outage only the latest revision created before ``CUTOFF`` on D-1 (11:00
Europe/Brussels, one hour before gate closure as a safety margin for
publication delay).

Output: the unavailable nuclear capacity (MW) per delivery hour, per area, as
known at the cutoff. Overlapping messages for the same plant are capped at its
nominal capacity.
"""

from __future__ import annotations

import io
import os
import time
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

NUCLEAR = "B14"
AREAS = {"SE_3": "SE3", "FI": "FI"}
CUTOFF_HOUR = 11          # local time Europe/Brussels on D-1
_NS = {"n": "urn:iec62325.351:tc57wg16:451-6:outagedocument:3:0"}


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def _client():
    from entsoe import EntsoeRawClient
    key = os.environ.get("ENTSOE_API_KEY")
    if not key:
        raise RuntimeError("Set the ENTSOE_API_KEY environment variable (see README).")
    return EntsoeRawClient(api_key=key, retry_count=1, timeout=120)  # retries: _query


def _query(client, doc_type, area, start, end, **kw) -> list[bytes]:
    """All documents for one query, following the API's 200-document pages."""
    from entsoe.exceptions import NoMatchingDataError
    out, offset = [], 0
    while True:
        for attempt in range(4):
            try:
                # entsoe-py's generic method; its A77 wrapper does not expose offset/mRID
                raw = client._query_unavailability(area, start, end, doctype=doc_type,
                                                   offset=offset, **kw)
                break
            except NoMatchingDataError:
                return out
            except Exception:  # transient HTTP errors; the API is often busy
                if attempt == 3:
                    raise
                time.sleep(10 * (attempt + 1))
        z = zipfile.ZipFile(io.BytesIO(raw))
        docs = [z.read(n) for n in z.namelist()]
        out += docs
        if len(docs) < 200:
            return out
        offset += 200


def parse_document(xml: bytes) -> list[dict]:
    """One A77/A80 document (one revision) -> rows of unavailable MW per time block.

    A77 documents describe a whole production unit (Vattenfall reports Forsmark
    and Ringhals this way), A80 documents a single generator (OKG reports
    Oskarshamn 3 this way; Ringhals sometimes reports single turbines). Both
    carry the plant id in ``production_RegisteredResource.mRID``, which we use
    to avoid double counting.
    """
    root = ET.fromstring(xml)
    g = lambda el, tag: el.findtext(f"n:{tag}", namespaces=_NS)
    head = dict(mrid=g(root, "mRID"), revision=int(g(root, "revisionNumber")),
                doc_type=g(root, "type"), created=pd.Timestamp(g(root, "createdDateTime")),
                status=g(root, "docStatus/n:value") or "A05")
    rows = []
    for ts in root.findall("n:TimeSeries", _NS):
        psr = g(ts, "production_RegisteredResource.pSRType.psrType")
        if psr != NUCLEAR:
            continue
        plant = g(ts, "production_RegisteredResource.mRID")
        name = (g(ts, "production_RegisteredResource.pSRType.powerSystemResources.name")
                or g(ts, "production_RegisteredResource.name"))
        nominal = float(g(ts, "production_RegisteredResource.pSRType.powerSystemResources.nominalP"))
        btype = g(ts, "businessType")   # A53 planned maintenance, A54 unplanned outage
        for per in ts.findall("n:Available_Period", _NS):
            p0 = pd.Timestamp(per.findtext("n:timeInterval/n:start", namespaces=_NS))
            p1 = pd.Timestamp(per.findtext("n:timeInterval/n:end", namespaces=_NS))
            res = pd.Timedelta(per.findtext("n:resolution", namespaces=_NS))
            pts = sorted((int(p.findtext("n:position", namespaces=_NS)),
                          float(p.findtext("n:quantity", namespaces=_NS)))
                         for p in per.findall("n:Point", _NS))
            # curveType A03: each point holds until the next point (or period end)
            for i, (pos, q) in enumerate(pts):
                b0 = p0 + (pos - 1) * res
                b1 = p0 + (pts[i + 1][0] - 1) * res if i + 1 < len(pts) else p1
                rows.append(dict(head, plant=plant, unit_name=name, nominal=nominal,
                                 business_type=btype, start=b0, end=min(b1, p1),
                                 unavailable=max(nominal - q, 0.0)))
    return rows


def download_nuclear_umm(start: str, end: str, cache_dir: Path | str = "data",
                         refresh: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Full revision history of all nuclear outages in SE3 and FI.

    1. List queries per year (active and cancelled documents, production and
       generation units) give every outage overlapping the period, but only in
       its latest revision.
    2. For every outage with more than one revision, a query by mRID returns
       all revisions whose outage interval overlaps the query window (the API
       allows at most one year). The window is centred on the latest
       revision's start, which in practice covers every revision: outages are
       mostly extended or shortened, rarely moved by more than months.
    """
    from concurrent.futures import ThreadPoolExecutor

    path = Path(cache_dir) / "entsoe_nuclear_umm.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    client = _client()
    s, e = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    windows = [(a, min(a + pd.DateOffset(years=1), e)) for a in pd.date_range(s, e, freq="YS")
               if a < e] or [(s, e)]
    if windows[0][0] > s:
        windows.insert(0, (s, windows[0][0]))
    latest: dict[tuple, list[dict]] = {}
    for area in AREAS:
        for doc_type in ("A77", "A80"):
            for w0, w1 in windows:
                for status in (None, "A09"):     # A09 = cancelled
                    for doc in _query(client, doc_type, area, w0, w1, docstatus=status):
                        rows = parse_document(doc)
                        if rows:
                            latest[(area, doc_type, rows[0]["mrid"])] = rows
                if verbose:
                    print(f"  UMM list {area} {doc_type} {w0:%Y-%m}: {len(latest)} outages", flush=True)

    def history(key):
        area, doc_type, mrid = key
        rows = latest[key]
        if rows[0]["revision"] == 1:
            return [dict(r, area=AREAS[area]) for r in rows]
        w0 = (min(r["start"] for r in rows) - pd.Timedelta(days=182)).floor("D")
        docs = _query(client, doc_type, area, w0, w0 + pd.Timedelta(days=364), mRID=mrid)
        out = [r for d in docs for r in parse_document(d)] or rows
        return [dict(r, area=AREAS[area]) for r in out]

    keys = sorted(latest)
    if verbose:
        print(f"  downloading revision histories of {len(keys)} outages", flush=True)
    with ThreadPoolExecutor(4) as pool:
        rows = [r for res in pool.map(history, keys) for r in res]
    df = (pd.DataFrame(rows)
          .drop_duplicates(["mrid", "revision", "unit_name", "start"])
          .reset_index(drop=True))
    df.to_parquet(path)
    return df


def update_nuclear_umm(start: str, end: str, cache_dir: Path | str = "data",
                       deadline: float | None = None) -> None:
    """Add the current revision of every outage overlapping [start, end) to the cache.

    Run daily, this records each revision as it is published, so the
    point-in-time history keeps growing without re-downloading everything. Stops
    without changing the cache if ``deadline`` (``time.monotonic()``) passes."""
    path = Path(cache_dir) / "entsoe_nuclear_umm.parquet"
    if not path.exists():   # first run: download_nuclear_umm fetches the full history
        return
    client = _client()
    s, e = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    rows = []
    for area in AREAS:
        for doc_type in ("A77", "A80"):
            for status in (None, "A09"):
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError("no time left for the nuclear outages")
                for doc in _query(client, doc_type, area, s, e, docstatus=status):
                    rows += [dict(r, area=AREAS[area]) for r in parse_document(doc)]
    old = pd.read_parquet(path)
    df = (pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
          .drop_duplicates(["mrid", "revision", "unit_name", "start"]).reset_index(drop=True))
    df.to_parquet(path)


# --------------------------------------------------------------------------- #
# Point-in-time features
# --------------------------------------------------------------------------- #
def plant_capacity(umm: pd.DataFrame) -> pd.Series:
    """Nominal MW per plant: the larger of the plant-level (A77) value and the
    sum of its generators' (A80) values. Used to cap overlapping messages."""
    a77 = umm[umm.doc_type == "A77"].groupby("plant").nominal.max()
    a80 = (umm[umm.doc_type == "A80"].drop_duplicates(["plant", "unit_name"])
           .groupby("plant").nominal.sum())
    return pd.concat([a77, a80], axis=1).max(axis=1)


def known_unavailability(umm: pd.DataFrame, days: pd.DatetimeIndex, area: str,
                         cutoff_hour: int = CUTOFF_HOUR, lead_days: int = 1) -> pd.DataFrame:
    """(delivery day x hour 0..23) unavailable nuclear MW as known at the cutoff on
    D-``lead_days`` (1 for day-ahead; h for a forecast issued h days ahead).

    ``days`` are local (Europe/Stockholm) delivery days. Hours follow the
    project's convention of 24 local hours per day (DST: the 02:00 hour of the
    spring day repeats 01:00's value, the extra autumn hour is ignored).
    """
    u = umm[umm.area == area]
    out = np.zeros((len(days), 24))
    # revisions sorted so that for each mRID we can pick the latest before cutoff
    rev = (u[["mrid", "revision", "created", "status"]].drop_duplicates(["mrid", "revision"])
           .sort_values(["mrid", "created"]))
    cap = plant_capacity(u)
    blocks = {k: (g.start.values, g.end.values, g.unavailable.values, g.plant.values)
              for k, g in u.groupby(["mrid", "revision"])}
    for i, d in enumerate(days):
        cutoff = (pd.Timestamp(d) - pd.Timedelta(days=lead_days) + pd.Timedelta(hours=cutoff_hour)) \
            .tz_localize("Europe/Brussels").tz_convert("UTC")
        hours = pd.date_range(pd.Timestamp(d).tz_localize("Europe/Stockholm"), periods=24, freq="h")
        h_utc = hours.tz_convert("UTC").tz_localize(None).values.astype("datetime64[ns]")
        known = rev[rev.created <= cutoff].groupby("mrid").tail(1)
        known = known[known.status == "A05"]           # cancelled -> no outage
        per_plant: dict[str, np.ndarray] = {}
        for mrid, r in zip(known.mrid, known.revision):
            s, e, mw, plant = blocks[(mrid, r)]
            s = s.astype("datetime64[ns]")
            e = e.astype("datetime64[ns]")
            # hour h is affected by a block if it overlaps [h, h+1h); weight by overlap
            h1 = h_utc + np.timedelta64(1, "h")
            ov = (np.minimum(e[:, None], h1[None, :]) - np.maximum(s[:, None], h_utc[None, :]))
            frac = np.clip(ov / np.timedelta64(1, "h"), 0, 1)
            for j in range(len(mw)):
                if frac[j].any():
                    per_plant.setdefault(plant[j], np.zeros(24))
                    per_plant[plant[j]] += frac[j] * mw[j]
        if per_plant:
            out[i] = sum(np.minimum(v, cap[k]) for k, v in per_plant.items())
    return pd.DataFrame(out, index=pd.DatetimeIndex(days, name="delivery_day"), columns=range(24))


def nuclear_outage_features(umm: pd.DataFrame, days: pd.DatetimeIndex,
                            lead_days: int = 1) -> dict[str, pd.DataFrame]:
    """{f'nuclear_out_{area}': (day x hour) MW} for every area in the UMM table."""
    return {f"nuclear_out_{a}": known_unavailability(umm, days, a, lead_days=lead_days)
            for a in sorted(umm.area.unique())}
