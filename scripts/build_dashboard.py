"""Build live/dashboard.html: tomorrow's forecast, the coming week and the track record.

The page is written for two readers. The top half answers the questions anyone
has (what will the price be, when is it cheap, how far can I trust it) in plain
words. Everything an analyst needs to judge the model (live scoreboard per
horizon, interval scores, the shadow test, method) follows in collapsible
sections further down.

A single self-contained HTML file (inline SVG and a few lines of vanilla
JavaScript for the hover tooltips, no libraries), so it can be opened locally,
committed, or served by GitHub Pages as is.

Usage: python scripts/build_dashboard.py
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elprisprognos.data import load_matrix  # noqa: E402
from elprisprognos.live import TZ, scorecard  # noqa: E402
from elprisprognos.fcr_forecast import load_market  # noqa: E402
from elprisprognos.live_eval import (MIN_DAYS_DM, SHADOW_MIN_DAYS, battery_board, fcr_board, shadow_board,  # noqa: E402
                                     quarter_board, spike_board, update_scores)
from elprisprognos.quarters import quarter_matrix  # noqa: E402
from elprisprognos.scenarios import plan_profit  # noqa: E402

TEST_START = pd.Timestamp("2025-12-15")      # first day of the out-of-sample test year
TEST_LABEL = "15 Dec 2025 – 14 Dec 2026"
REPO = "https://github.com/antEVgre/Elprisprognos"

W, H, PAD_L, PAD_R, PAD_T, PAD_B = 760, 270, 46, 12, 14, 30
esc = html.escape


# --------------------------------------------------------------------------- #
# SVG helpers
# --------------------------------------------------------------------------- #
def _scale(lo, hi, a, b):
    span = (hi - lo) or 1.0
    return lambda v: a + (np.asarray(v, float) - lo) / span * (b - a)


def _ticks(lo, hi, n=5):
    step = 10 ** np.floor(np.log10((hi - lo) / n or 1))
    for m in (1, 2, 5, 10):
        if (hi - lo) / (step * m) <= n:
            step *= m
            break
    return np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)


def _fmt(v: float, nd: int = 0) -> str:
    """Number without a minus sign on zero."""
    s = f"{v:.{nd}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def fan_svg(x_labels, tips, q05, q25, point, q75, q95, actual=None, *, label_at=None,
            day_starts=(), marks=(), title=""):
    """Forecast line with 50 % and 90 % bands, optional actual price.

    ``label_at``: indices that get an x-axis label; ``day_starts``: indices where
    a new day begins (a light vertical divider); ``marks``: (index, value, text,
    above) tuples drawn as a dot with a direct label; ``tips``: tooltip text per
    point (shown by the script at the end of the page)."""
    n = len(point)
    vals = np.concatenate([q05, q95, point] + ([actual[~np.isnan(actual)]] if actual is not None else []))
    lo, hi = min(0.0, np.nanmin(vals)), np.nanmax(vals) * 1.08
    sx = _scale(0, n - 1, PAD_L, W - PAD_R)
    sy = _scale(lo, hi, H - PAD_B, PAD_T)
    xs = sx(np.arange(n))

    def band(a, b):
        return " ".join([f"{x:.1f},{y:.1f}" for x, y in zip(xs, sy(b))] +
                        [f"{x:.1f},{y:.1f}" for x, y in zip(xs[::-1], sy(a)[::-1])])

    def line(v, cls):
        segs, cur = [], []
        for x, y in zip(xs, v):
            if np.isnan(y):
                segs, cur = (segs + [cur]) if cur else segs, []
            else:
                cur.append(f"{x:.1f},{sy(y):.1f}")
        segs += [cur] if cur else []
        return [f'<polyline points="{" ".join(s)}" class="{cls}"/>' for s in segs]

    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="{esc(title)}">']
    for t in _ticks(lo, hi):
        y = sy(t)
        out.append(f'<line x1="{PAD_L}" x2="{W - PAD_R}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        out.append(f'<text x="{PAD_L - 6}" y="{y + 4:.1f}" class="tick" text-anchor="end">{_fmt(t)}</text>')
    out.append(f'<text x="{PAD_L - 6}" y="{PAD_T - 3}" class="tick" text-anchor="end">€/MWh</text>')
    for i in day_starts:
        if i > 0:
            x = (xs[i - 1] + xs[i]) / 2
            out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{PAD_T}" y2="{H - PAD_B}" class="divider"/>')
    for i in (label_at if label_at is not None else range(n)):
        out.append(f'<text x="{xs[i]:.1f}" y="{H - 10}" class="tick" text-anchor="middle">'
                   f'{esc(x_labels[i])}</text>')
    out.append(f'<polygon points="{band(q05, q95)}" class="b90"/>')
    out.append(f'<polygon points="{band(q25, q75)}" class="b50"/>')
    out += line(point, "fc")
    if actual is not None:
        out += line(actual, "actual")
    for i, v, text, above in marks:
        x, y = xs[i], float(sy(v))
        anchor = "start" if i < n * 0.15 else ("end" if i > n * 0.85 else "middle")
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" class="mark"/>')
        out.append(f'<text x="{x:.1f}" y="{y + (-11 if above else 19):.1f}" class="mlabel" '
                   f'text-anchor="{anchor}">{esc(text)}</text>')
    # hover layer: crosshair + one hit column per point
    out.append(f'<line class="xhair" x1="0" x2="0" y1="{PAD_T}" y2="{H - PAD_B}" visibility="hidden"/>')
    wcol = (W - PAD_L - PAD_R) / max(n - 1, 1)
    for i in range(n):
        out.append(f'<rect x="{xs[i] - wcol / 2:.1f}" y="{PAD_T}" width="{wcol:.1f}" '
                   f'height="{H - PAD_T - PAD_B}" class="hit" data-x="{xs[i]:.1f}" '
                   f'data-tip="{esc(tips[i])}"/>')
    out.append("</svg>")
    return '<div class="chartwrap">' + "\n".join(out) + '<div class="tip" hidden></div></div>'


def bars_svg(rows, title=""):
    """Grouped horizontal bars: (label, model, naive) per row."""
    bh, gap, top, left, right = 11, 2, 4, 118, 60
    row_h = 2 * bh + gap + 10
    h = top + row_h * len(rows)
    hi = max(max(r[1], r[2]) for r in rows) * 1.02
    sx = _scale(0, hi, left, W - right)
    out = [f'<svg viewBox="0 0 {W} {h}" role="img" aria-label="{esc(title)}">']
    for k, (label, model, naive) in enumerate(rows):
        y = top + k * row_h
        out.append(f'<text x="{left - 10}" y="{y + bh + 5}" class="rowlabel" text-anchor="end">{esc(label)}</text>')
        for j, (v, cls, who) in enumerate([(model, "bm", "Model"), (naive, "bn", "Rule of thumb")]):
            yy = y + j * (bh + gap)
            x1 = float(sx(v))
            out.append(f'<path d="M{left},{yy} H{x1 - 4:.1f} a4,4 0 0 1 4,4 V{yy + bh - 4} '
                       f'a4,4 0 0 1 -4,4 H{left} Z" class="{cls}"><title>{who}: {v:.1f} €/MWh</title></path>')
            out.append(f'<text x="{x1 + 6:.1f}" y="{yy + bh - 2}" class="vlabel">{v:.1f}</text>')
    out.append(f'<line x1="{left}" x2="{left}" y1="0" y2="{h}" class="axis"/>')
    out.append("</svg>")
    return "\n".join(out)


def risk_svg(p, tips, title=""):
    """Columns with the spike probability per hour, 0-100 %, the highest one labelled."""
    h, base, top = 150, 120, 20
    sx = _scale(0, len(p), PAD_L, W - PAD_R)
    sy = _scale(0, 1, base, top)
    out = [f'<svg viewBox="0 0 {W} {h}" class="chart" role="img" aria-label="{esc(title)}">']
    for t in (0, 0.5, 1):
        out.append(f'<line x1="{PAD_L}" x2="{W - PAD_R}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" class="grid"/>')
        out.append(f'<text x="{PAD_L - 6}" y="{sy(t) + 4:.1f}" class="tick" text-anchor="end">{t:.0%}</text>')
    out.append(f'<line class="xhair" x1="0" x2="0" y1="{top}" y2="{base}" visibility="hidden"/>')
    step, k = (W - PAD_R - PAD_L) / len(p), int(np.argmax(p))
    for i, v in enumerate(p):
        x, mid, y = float(sx(i)), float(sx(i + 0.5)), float(sy(v))
        r = min(4.0, base - y)
        out.append(f'<path d="M{x + 3:.1f},{base} V{y + r:.1f} q0,-{r:.1f} {r:.1f},-{r:.1f} '
                   f'H{x + step - 3 - r:.1f} q{r:.1f},0 {r:.1f},{r:.1f} V{base} Z" class="bm"/>')
        if i % 3 == 0:
            out.append(f'<text x="{mid:.1f}" y="{base + 18}" class="tick" text-anchor="middle">{i:02d}</text>')
        if i == k:
            out.append(f'<text x="{mid:.1f}" y="{y - 6:.1f}" class="mlabel" text-anchor="middle">{v:.0%}</text>')
    for i in range(len(p)):
        out.append(f'<rect x="{sx(i):.1f}" y="{top}" width="{step:.1f}" height="{base - top}" class="hit" '
                   f'data-x="{sx(i + 0.5):.1f}" data-tip="{esc(tips[i])}"/>')
    out.append("</svg>")
    return '<div class="chartwrap">' + "\n".join(out) + '<div class="tip" hidden></div></div>'


def steps_svg(quarter, hour, tips, actual=None, title="", bands=None):
    """96 quarter-hour prices as steps, over the hourly forecast (and the actual price if known).
    ``bands``: (q05, q25, q75, q95), 96 values each."""
    vals = np.concatenate([quarter, hour] + ([actual] if actual is not None else []) + list(bands or ()))
    lo, hi = min(0.0, vals.min()), vals.max() * 1.08
    sx, sy = _scale(0, 96, PAD_L, W - PAD_R), _scale(lo, hi, H - PAD_B, PAD_T)
    xs = sx(np.arange(97))

    def path(v, cls):
        d = f"M{xs[0]:.1f},{sy(v[0]):.1f}" + "".join(
            f"V{sy(y):.1f}H{xs[i + 1]:.1f}" for i, y in enumerate(v))
        return f'<path d="{d}" class="{cls}"/>'

    def band(a, b, cls):
        up = "".join(f"V{sy(y):.1f}H{xs[i + 1]:.1f}" for i, y in enumerate(b))
        down = "".join(f"V{sy(a[i]):.1f}H{xs[i]:.1f}" for i in range(95, -1, -1))
        return f'<path d="M{xs[0]:.1f},{sy(b[0]):.1f}{up}{down}Z" class="{cls}"/>'

    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="{esc(title)}">']
    for t in _ticks(lo, hi):
        y = sy(t)
        out.append(f'<line x1="{PAD_L}" x2="{W - PAD_R}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        out.append(f'<text x="{PAD_L - 6}" y="{y + 4:.1f}" class="tick" text-anchor="end">{_fmt(t)}</text>')
    out.append(f'<text x="{PAD_L - 6}" y="{PAD_T - 3}" class="tick" text-anchor="end">€/MWh</text>')
    for h in range(0, 25, 3):
        out.append(f'<text x="{xs[4 * h]:.1f}" y="{H - 10}" class="tick" text-anchor="middle">{h:02d}</text>')
    if bands:
        out += [band(bands[0], bands[3], "b90"), band(bands[1], bands[2], "b50")]
    out += [path(hour, "hourly")] + ([path(actual, "actual")] if actual is not None else []) + [path(quarter, "fc")]
    out.append(f'<line class="xhair" x1="0" x2="0" y1="{PAD_T}" y2="{H - PAD_B}" visibility="hidden"/>')
    for i, tip in enumerate(tips):
        out.append(f'<rect x="{xs[i]:.1f}" y="{PAD_T}" width="{xs[1] - xs[0]:.1f}" height="{H - PAD_T - PAD_B}" '
                   f'class="hit" data-x="{(xs[i] + xs[i + 1]) / 2:.1f}" data-tip="{esc(tip)}"/>')
    out.append("</svg>")
    return '<div class="chartwrap">' + "\n".join(out) + '<div class="tip" hidden></div></div>'


def range_svg(q05, q25, mid, q75, q95, actual=None, title=""):
    """One horizontal range: 90 % and 50 % bands, the middle value and the outcome if known."""
    h, top, bot = 92, 34, 58
    ends = [0.0, q05, q95] + ([actual] if actual is not None else [])
    pad = 0.06 * (max(ends) - min(ends) or 1.0)
    lo, hi = min(ends) - pad, max(ends) + pad
    sx = _scale(lo, hi, PAD_L, W - PAD_R)
    out = [f'<svg viewBox="0 0 {W} {h}" role="img" aria-label="{esc(title)}">']
    for t in _ticks(lo, hi, 7):
        out.append(f'<line x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{top - 6}" y2="{bot + 6}" class="{"axis" if abs(t) < 1e-9 else "grid"}"/>')
        out.append(f'<text x="{sx(t):.1f}" y="{bot + 24}" class="tick" text-anchor="middle">{_fmt(t)} €</text>')
    for a, b, cls in ((q05, q95, "b90"), (q25, q75, "b50")):
        out.append(f'<rect x="{sx(a):.1f}" y="{top}" width="{max(sx(b) - sx(a), 1):.1f}" height="{bot - top}" rx="4" class="{cls}"/>')
    out.append(f'<circle cx="{sx(mid):.1f}" cy="{(top + bot) / 2}" r="5.5" class="mark"/>')
    out.append(f'<text x="{sx(mid):.1f}" y="{top - 12}" class="mlabel" text-anchor="middle">{_fmt(mid)} €</text>')
    if actual is not None:
        out.append(f'<line x1="{sx(actual):.1f}" x2="{sx(actual):.1f}" y1="{top - 5}" y2="{bot + 5}" class="actual" style="stroke-width:3"/>')
    return "\n".join(out) + "</svg>"


def _clock_ranges(on: np.ndarray) -> str:
    """'02:15–04:30 and 13:00–14:00' for the quarters where ``on`` is true."""
    edge = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
    t = [f"{i // 4:02d}:{15 * (i % 4):02d}" for i in edge]
    parts = [f"{a}–{b}" for a, b in zip(t[::2], t[1::2])]
    return " and ".join([", ".join(parts[:-1]), parts[-1]] if len(parts) > 1 else parts)


# --------------------------------------------------------------------------- #
# Numbers
# --------------------------------------------------------------------------- #
def _metrics(d):
    d = d.dropna(subset=["actual"])
    if d.empty:
        return None
    return {"days": d.delivery_day.nunique(),
            "mae": (d.point - d.actual).abs().mean(),
            "naive": (d.naive - d.actual).abs().mean(),
            "c50": ((d.actual >= d["q0.25"]) & (d.actual <= d["q0.75"])).mean(),
            "c90": ((d.actual >= d["q0.05"]) & (d.actual <= d["q0.95"])).mean()}


def _cheapest_block(prices: np.ndarray, length: int = 3) -> int:
    """Start hour of the cheapest run of ``length`` consecutive hours."""
    sums = np.convolve(prices, np.ones(length), "valid")
    return int(np.argmin(sums))


def _tips(frame, with_day: bool):
    """Tooltip text per hour of ``frame``."""
    tips = []
    for r in frame.to_dict("records"):
        when = (f"{r['delivery_day']:%a %d %b} " if with_day else "") + f"{r['hour']:02d}:00–{r['hour'] + 1:02d}:00"
        t = (f"{when}\nForecast: {r['point']:.1f} €/MWh\n"
             f"Likely range: {r['q0.25']:.0f}–{r['q0.75']:.0f}\n"
             f"Wide range: {r['q0.05']:.0f}–{r['q0.95']:.0f}")
        if not np.isnan(r["actual"]):
            t += f"\nActual: {r['actual']:.1f} €/MWh"
        tips.append(t)
    return tips


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def build(root: Path = ROOT) -> Path:
    fc = pd.read_parquet(root / "live" / "forecasts.parquet")
    m = load_matrix("SE3", root / "data")
    d_all = scorecard(fc, m)
    d = d_all[d_all.horizon == 1]
    q = lambda frame, c: frame[c].to_numpy(float)  # noqa: E731

    # ---- backtest accuracy per horizon (test year, never used for fitting)
    bt = {}
    for h in sorted(d_all.horizon.unique()):
        dh = d_all[d_all.horizon == h]
        bt[h] = _metrics(dh[(dh.source == "backtest") & (dh.delivery_day >= TEST_START)])
    bt1 = bt.get(1)

    # ---- tomorrow (the latest day-ahead forecast)
    last_day = d.delivery_day.max()
    tom = d[d.delivery_day == last_day].sort_values("hour")
    issued = tom.issued_at.iloc[0]
    issued_txt = issued.tz_convert(TZ).strftime("%a %d %b %H:%M") if pd.notna(issued) else "in the backtest"
    src = tom.source.iloc[0]
    status = {
        "live": ("ok", "✓", f"Made {issued_txt}, before the auction closed. Counts in the live track record."),
        "backfill": ("warn", "!", f"Made {issued_txt}, after the auction had closed (for example because the "
                                  "morning run was late). Shown for reference only; it does not count in the live track record."),
        "backtest": ("warn", "!", "Backtest value, not a live forecast."),
    }[src]

    pt = q(tom, "point")
    peak_h = int(np.argmax(pt))
    cheap_h = _cheapest_block(pt, 3)
    low_h = int(np.argmin(pt))
    have_actual = tom.actual.notna().all()
    typical = f"{bt1['mae']:.0f}" if bt1 else "–"

    tiles = [
        (f"{pt.mean():.0f}", "€/MWh, expected average",
         f"= {pt.mean() / 10:.1f} euro cent per kWh, before grid fees and taxes"),
        (f"{cheap_h:02d}–{cheap_h + 3:02d}", "cheapest 3 hours",
         f"about {pt[cheap_h:cheap_h + 3].mean():.0f} €/MWh on average"),
        (f"{peak_h:02d}–{peak_h + 1:02d}", "most expensive hour", f"about {pt[peak_h]:.0f} €/MWh"),
    ]
    if have_actual:
        err = (tom.point - tom.actual).abs().mean()
        tiles.append((f"{tom.actual.mean():.0f}", "€/MWh, actual average",
                      f"the auction result; the forecast was off by {err:.0f} €/MWh per hour on average"))
    else:
        tiles.append(("13:00", "actual price published",
                      f"by Nord Pool today; a typical miss is ±{typical} €/MWh per hour"))
    tiles_html = "".join(f'<div class="tile"><div class="v">{v}</div><div class="k">{k}</div>'
                         f'<div class="l">{esc(l)}</div></div>' for v, k, l in tiles)

    act_tom = q(tom, "actual")
    marks = [(peak_h, pt[peak_h], f"Peak {pt[peak_h]:.0f}", True)]
    if abs(low_h - peak_h) > 2:
        marks.append((low_h, pt[low_h], f"Low {pt[low_h]:.0f}", False))
    chart_tom = fan_svg([f"{h:02d}" for h in tom.hour], _tips(tom, False), q(tom, "q0.05"), q(tom, "q0.25"),
                        pt, q(tom, "q0.75"), q(tom, "q0.95"),
                        actual=act_tom if not np.isnan(act_tom).all() else None,
                        label_at=range(0, 24, 3), marks=marks, title=f"Forecast for {last_day:%Y-%m-%d}")
    hourly = "".join(f"<tr><td>{h:02d}–{h + 1:02d}</td><td>{p:.1f}</td><td>{a:.0f}–{b:.0f}</td>"
                     f"<td>{c:.0f}–{e:.0f}</td><td>{'' if np.isnan(x) else f'{x:.1f}'}</td></tr>"
                     for h, p, a, b, c, e, x in zip(tom.hour, tom.point, tom["q0.25"], tom["q0.75"],
                                                    tom["q0.05"], tom["q0.95"], tom.actual))

    # ---- risk of a price spike tomorrow (only if it was computed for this day)
    risk_html, path = "", root / "live" / "spikes.parquet"
    risk = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["delivery_day"])
    risk = risk[risk.delivery_day == last_day]
    if len(risk) == 24:
        risk = risk.sort_values("hour")
        pr, thr = q(risk, "p_spike"), risk.threshold.iloc[0]
        k = int(np.argmax(pr))
        head = (f"The highest risk is <b>{pr[k]:.0%}</b>, at {k:02d}–{k + 1:02d}." if pr[k] >= 0.05
                else "No hour has a risk above 5 %.")
        tips = [f"{h:02d}:00–{h + 1:02d}:00\nRisk of a spike: {v:.0%}" for h, v in enumerate(pr)]
        risk_html = (f'<h3>Risk of a price spike</h3><p>Chance that an hour costs more than <b>{thr:.0f} €/MWh</b>, '
                     f'the level only 5 % of the hours in the last 90 days have passed. {head}</p>'
                     + risk_svg(pr, tips, f"Risk of a price spike per hour, {last_day:%Y-%m-%d}")
                     + '<details><summary>Risk per hour, as a table</summary><table><tr><th>Hour</th><th>Risk</th></tr>'
                     + "".join(f"<tr><td>{h:02d}–{h + 1:02d}</td><td>{v:.0%}</td></tr>" for h, v in enumerate(pr))
                     + "</table></details>")
    sb = spike_board(root / "live", m)
    if sb:
        dm = f"{sb['dm_p']:.2f}" if pd.notna(sb["dm_p"]) else f"shown from {MIN_DAYS_DM} days"
        spike_live = (f"Live so far: {sb['days']} days, {sb['spike_hours']} spike hours (expected "
                      f"{sb['expected']:.1f}), Brier {sb['brier']:.4f} against {sb['brier_implied']:.4f}, DM p {dm}.")
    else:
        spike_live = "No settled live day yet."

    # ---- tomorrow per 15 minutes (only if it was computed for this day)
    quarter_html, path = "", root / "live" / "quarters.parquet"
    qm = quarter_matrix(pd.read_parquet(root / "data" / "prices_SE3_raw.parquet").iloc[:, 0])
    qf = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["delivery_day"])
    qf = qf[qf.delivery_day == last_day]
    if len(qf) == 96:
        qf = qf.sort_values(["hour", "quarter"])
        v = qf.price.to_numpy(float)
        cols = ["q0.05", "q0.25", "q0.75", "q0.95"]
        qbands = [qf[c].to_numpy(float) for c in cols] if set(cols) <= set(qf) and qf[cols].notna().all(axis=None) else None
        act = qm.loc[last_day].to_numpy() if last_day in qm.index else None
        clock = [f"{i // 4:02d}:{15 * (i % 4):02d}" for i in range(96)] + ["24:00"]
        tips = [f"{clock[i]}–{clock[i + 1]}\nForecast: {v[i]:.1f} €/MWh\nHourly forecast: {pt[i // 4]:.1f}"
                + (f"\nLikely range: {qbands[1][i]:.0f}–{qbands[2][i]:.0f}\nWide range: {qbands[0][i]:.0f}–{qbands[3][i]:.0f}" if qbands else "")
                + (f"\nActual: {act[i]:.1f} €/MWh" if act is not None else "") for i in range(96)]
        change = v[3::4] - v[::4]
        k = int(np.argmax(np.abs(change)))
        word = "rises" if change[k] > 0 else "falls"
        rows = "".join(f"<tr><td>{h:02d}–{h + 1:02d}</td>" + "".join(f"<td>{x:.1f}</td>" for x in v[4 * h:4 * h + 4])
                       + "</tr>" for h in range(24))
        quarter_html = (
            '<h3>Price per 15 minutes</h3><p>The auction sets a price for every quarter of an hour. The largest '
            f'expected change within an hour is at {k:02d}–{k + 1:02d}, where the price {word} from '
            f'<b>{v[4 * k]:.0f}</b> to <b>{v[4 * k + 3]:.0f} €/MWh</b>.</p>'
            '<div class="legend"><span><i class="sw ln" style="background:var(--series-1)"></i>15-minute forecast</span>'
            '<span><i class="sw ln" style="background:var(--series-2)"></i>Hourly forecast</span>'
            + ('<span><i class="sw" style="background:var(--series-1);opacity:.42"></i>Likely range (1 quarter in 2)</span>'
               '<span><i class="sw" style="background:var(--series-1);opacity:.16"></i>Wide range (9 in 10)</span>'
               if qbands else "")
            + ('<span><i class="sw ln" style="background:var(--ink)"></i>Actual price</span>' if act is not None else "")
            + '</div>' + steps_svg(v, np.repeat(pt, 4), tips, act, f"Forecast per 15 minutes, {last_day:%Y-%m-%d}", qbands)
            + '<details><summary>Price per 15 minutes, as a table</summary><table><tr><th>Hour</th><th>:00</th>'
              f'<th>:15</th><th>:30</th><th>:45</th></tr>{rows}</table></details>')
    qb = quarter_board(root / "live", qm, fc)
    if qb:
        dm = f"{qb['dm_p']:.2f}" if pd.notna(qb["dm_p"]) else f"shown from {MIN_DAYS_DM} days"
        band_live = (f" Ranges, {qb['band_days']} day{'s' if qb['band_days'] != 1 else ''}: {qb['cover50']:.0%} and {qb['cover90']:.0%} of "
                     f"the quarters inside, pinball loss {qb['pinball']:.1f} against {qb['pinball_hourly']:.1f} for the "
                     "hourly ranges." if qb["band_days"] else "")
        quarter_live = (f"Live so far: {qb['days']} day{'s' if qb['days'] != 1 else ''}, MAE {qb['mae']:.1f} against {qb['mae_flat']:.1f} "
                        f"for the hourly forecast, DM p {dm}.{band_live}")
    else:
        quarter_live = "No settled live day yet."

    # ---- what a battery may earn tomorrow (only if it was computed for this day)
    battery_html, path = "", root / "live" / "battery.parquet"
    bat = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["delivery_day"])
    bat = bat[bat.delivery_day == last_day]
    if len(bat) == 1:
        b = bat.iloc[0]
        vol = np.asarray(b.volumes, dtype=float)
        intro = ("A battery of 1 MW / 2 MWh buys power when it is cheap and sells it when it is dear. Its plan for the day has "
                 "to be made before the auction, on the 15-minute forecast. ")
        if np.abs(vol).max() < 1e-4:
            battery_html = (f'<h3>What a battery could earn</h3><p>{intro}Tomorrow the expected price differences do not '
                            'cover losses and wear, so the plan is to stand still.</p>')
        else:
            earned = float(plan_profit(vol, qm.loc[last_day].to_numpy())) if last_day in qm.index else None
            battery_html = (
                f'<h3>What a battery could earn</h3><p>{intro}It charges {_clock_ranges(vol < -1e-4)} and '
                f'discharges {_clock_ranges(vol > 1e-4)}. The middle outcome is a profit of <b>{_fmt(b["q0.50"])} €</b>, likely '
                f'{_fmt(b["q0.25"])} to {_fmt(b["q0.75"])} €.'
                + (f' At the actual prices the plan earned <b>{_fmt(earned)} €</b>.' if earned is not None else "") + '</p>'
                '<div class="legend"><span><i class="sw" style="background:var(--series-1);opacity:.42"></i>Likely range (1 day in 2)</span>'
                '<span><i class="sw" style="background:var(--series-1);opacity:.16"></i>Wide range (9 in 10)</span>'
                + ('<span><i class="sw ln" style="background:var(--ink)"></i>Actual profit</span>' if earned is not None else "")
                + '</div>' + range_svg(b["q0.05"], b["q0.25"], b["q0.50"], b["q0.75"], b["q0.95"], earned,
                                       f"Range of the battery's profit, {last_day:%Y-%m-%d}")
                + '<p class="note">After losses (85 % round trip) and 10 €/MWh for wear; grid fees, taxes and the investment '
                  'are not included.</p>')
    bb = battery_board(root / "live", qm)
    if bb:
        battery_live = (f"Live so far: {bb['days']} day{'s' if bb['days'] != 1 else ''}, average profit {bb['profit']:.0f} € against "
                        f"{bb['median']:.0f} € in the middle of the range; {bb['cover50']:.0%} and {bb['cover90']:.0%} of the days inside the ranges.")
    else:
        battery_live = "No settled live day yet."

    # ---- the frequency reserve FCR-D: first auction known, second forecast
    fcr_html, path = "", root / "live" / "fcr.parquet"
    fcr = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["delivery_day"])
    fcr = fcr[fcr.delivery_day == last_day]
    if len(fcr) == 24:
        cols = ["early_up", "late_up", "early_down", "late_down"]
        blocks = fcr.groupby(fcr.hour // 4)[cols].mean()
        cells = "".join(f"<tr><td>{4 * i:02d}–{4 * i + 4:02d}</td>" + "".join(f"<td>{v:.1f}</td>" for v in r) + "</tr>"
                        for i, r in zip(blocks.index, blocks.to_numpy()))
        fcr_html = (
            '<h3>What the frequency reserve FCR-D pays</h3><p>A battery can also be paid for standing ready to steady the grid '
            'after a large disturbance. The reserve is bought in two auctions the day before: the first closes at 00:30 and its '
            'prices are known, the second closes at 18:00 and is forecast here.</p>'
            '<div class="scroll"><table><tr><th>Hours</th><th>Up, 1st auction</th><th>Up, 2nd (forecast)</th>'
            f'<th>Down, 1st auction</th><th>Down, 2nd (forecast)</th></tr>{cells}</table></div>'
            '<p class="note">€ per MW and hour, average per four hours. Up = deliver power when the frequency drops, down = absorb it '
            'when the frequency rises. Sudden price spikes in the second auction are mostly missed.</p>')
    fcr_live = "No settled live day yet."
    if (root / "data" / "fcr_market.parquet").exists():
        fb = fcr_board(root / "live", load_market(root / "data"))
        if fb:
            fcr_live = (f"Live so far: {fb['days']} day{'s' if fb['days'] != 1 else ''}, MAE {fb['mae']:.1f} against "
                        f"{fb['last_day']:.1f} for the day before's prices and {fb['first_auction']:.1f} for the first auction's.")

    # ---- the coming week: every horizon from the latest issue day
    issue_day = last_day - pd.Timedelta(days=1)
    week = d_all[d_all.delivery_day - pd.to_timedelta(d_all.horizon, unit="D") == issue_day] \
        .sort_values(["delivery_day", "hour"]).reset_index(drop=True)
    wmax = week.groupby("delivery_day").point.mean().max()
    cards, week_rows = [], []
    for (dd, h), g in week.groupby(["delivery_day", "horizon"]):
        mean = g.point.mean()
        miss = f"±{bt[h]['mae']:.0f}" if bt.get(h) else ""
        act = (f'<div class="l">actual {g.actual.mean():.0f}</div>' if g.actual.notna().all() else "")
        cards.append(f'<div class="day"><div class="dn">{dd:%a}</div><div class="dd">{dd:%d %b}</div>'
                     f'<div class="dv">{mean:.0f}</div>'
                     f'<div class="meter"><i style="width:{100 * mean / wmax:.0f}%"></i></div>'
                     f'<div class="l">typical miss {miss}</div>{act}</div>')
        week_rows.append(f"<tr><td>{dd:%a %d %b}</td><td>{h}</td><td>{mean:.1f}</td>"
                         f"<td>{g['q0.05'].mean():.0f}–{g['q0.95'].mean():.0f}</td>"
                         f"<td>{g.point.max():.0f} at {int(g.loc[g.point.idxmax(), 'hour']):02d}:00</td>"
                         f"<td>{bt[h]['mae']:.1f}</td>"
                         f"<td>{f'{g.actual.mean():.1f}' if g.actual.notna().all() else '–'}</td></tr>")
    starts = list(week.index[week.hour == 0])
    chart_week = fan_svg([f"{dd:%a %d}" for dd in week.delivery_day], _tips(week, True),
                         q(week, "q0.05"), q(week, "q0.25"), q(week, "point"), q(week, "q0.75"),
                         q(week, "q0.95"), actual=q(week, "actual"),
                         label_at=[i + 12 for i in starts if i + 12 < len(week)], day_starts=starts,
                         title=f"Forecasts issued {issue_day:%Y-%m-%d} for the next 7 days")

    # ---- last 14 delivery days, forecast against outcome
    recent = d[d.delivery_day > last_day - pd.Timedelta(days=14)] \
        .sort_values(["delivery_day", "hour"]).reset_index(drop=True)
    rs = list(recent.index[recent.hour == 0])
    chart_recent = fan_svg([f"{dd:%d %b}" for dd in recent.delivery_day], _tips(recent, True),
                           q(recent, "q0.05"), q(recent, "q0.25"), q(recent, "point"), q(recent, "q0.75"),
                           q(recent, "q0.95"), actual=q(recent, "actual"),
                           label_at=[i + 12 for i in rs[::2] if i + 12 < len(recent)], day_starts=rs,
                           title="Day-ahead forecast and actual price, last 14 delivery days")

    # ---- accuracy: test year, per horizon
    acc_rows = [(("Tomorrow" if h == 1 else f"{h} days ahead"), r["mae"], r["naive"])
                for h, r in bt.items() if r]
    chart_acc = bars_svg(acc_rows, "Average error per hour in the test year, model vs rule of thumb")
    if bt1:
        gain = 1 - bt1["mae"] / bt1["naive"]
        acc_headline = (f"For tomorrow's prices the model missed by <b>{bt1['mae']:.1f} €/MWh</b> per hour on "
                        f"average, against {bt1['naive']:.1f} for a simple rule of thumb: "
                        f"<b>{gain:.0%} smaller errors</b>.")
        calib = (f"The bands are honest too: the dark band held the real price {bt1['c50']:.0%} of the hours "
                 f"(target 50 %) and the light band {bt1['c90']:.0%} (target 90 %).")
    else:
        acc_headline = calib = ""

    # ---- live scoreboard (writes live/scores.csv) next to the test-year backtest
    _, board = update_scores(root / "live", m)
    board = board.set_index("horizon") if not board.empty else board
    pt_rows, iv_rows = [], []
    for h in sorted(d_all.horizon.unique()):
        b = bt.get(h)
        bt_pt = f"<td>{b['mae']:.1f}</td><td>{b['naive']:.1f}</td>" if b else "<td colspan='2'>–</td>"
        bt_iv = f"<td>{b['c90']:.0%}</td>" if b else "<td>–</td>"
        if h in board.index:
            r = board.loc[h]
            dm = f"{r.dm_p:.2f}" if pd.notna(r.dm_p) else "–"
            pt_rows.append(f"<tr><td>{h}</td><td>{r.days:.0f}</td><td>{r.mae:.1f}</td><td>{r.mae_naive:.1f}</td>"
                           f"<td>{r.mae_week:.1f}</td><td>{r.mae_last:.1f}</td><td>{r.skill:+.0%}</td>"
                           f"<td>{dm}</td>{bt_pt}</tr>")
            iv_rows.append(f"<tr><td>{h}</td><td>{r.days:.0f}</td><td>{r.pinball:.1f}</td>"
                           f"<td>{r.pinball_naive:.1f}</td><td>{r.cover50:.0%}</td><td>{r.cover90:.0%}</td>"
                           f"{bt_iv}</tr>")
        else:
            pt_rows.append(f"<tr><td>{h}</td><td>0</td><td colspan='6'>no settled live forecast yet</td>{bt_pt}</tr>")
            iv_rows.append(f"<tr><td>{h}</td><td>0</td><td colspan='4'>–</td>{bt_iv}</tr>")
    live1 = board.loc[1] if 1 in board.index else None
    if live1 is not None:
        live_line = (f"<b>{live1.days:.0f} settled day{'s' if live1.days != 1 else ''}</b> so far for tomorrow's "
                     f"forecast: average miss {live1.mae:.1f} €/MWh against {live1.mae_naive:.1f} for the rule "
                     f"of thumb. ")
    else:
        live_line = "<b>No settled live day yet.</b> "
    live_line += (f"A handful of days says little; the comparison gets a significance test from "
                  f"{MIN_DAYS_DM} days.")

    # ---- track record by source, day-ahead
    rows = []
    for label, sel in [("Live, made before the auction closed", d.source == "live"),
                       ("Backfilled, made after the auction closed", d.source == "backfill"),
                       (f"Backtest, test year {TEST_LABEL}",
                        (d.source == "backtest") & (d.delivery_day >= TEST_START))]:
        r = _metrics(d[sel])
        if r:
            rows.append(f"<tr><td>{label}</td><td>{r['days']}</td><td>{r['mae']:.1f}</td>"
                        f"<td>{r['naive']:.1f}</td><td>{r['c50']:.0%}</td><td>{r['c90']:.0%}</td></tr>")
        else:
            rows.append(f"<tr><td>{label}</td><td>0</td><td colspan='4'>no settled days yet</td></tr>")

    # ---- shadow models (fresher weather), scored against the live day-ahead forecast
    shadow = shadow_board(root / "live", m)
    names = {"ecmwf_fresh": "ECMWF, 00 UTC run of the issue day",
             "blend_fresh": "Blend of 5 models, 00 UTC runs of the issue day"}
    sh_rows = []
    for v, label in names.items():
        r = shadow[shadow.variant == v].iloc[0] if not shadow.empty and v in set(shadow.variant) else None
        if r is None:
            sh_rows.append(f"<tr><td>{label}</td><td>0</td><td colspan='4'>no settled shadow forecast yet</td></tr>")
            continue
        dm = f"{r.dm_p:.2f}" if pd.notna(r.dm_p) else "–"
        verdict = "switch" if r.switch else ("keep testing" if r.days < SHADOW_MIN_DAYS else "no gain")
        sh_rows.append(f"<tr><td>{label}</td><td>{r.days:.0f}</td><td>{r.mae:.1f}</td>"
                       f"<td>{r.mae_production:.1f}</td><td>{dm}</td><td>{verdict}</td></tr>")

    legend = ('<div class="legend">'
              '<span><i class="sw ln" style="background:var(--series-1)"></i>Forecast</span>'
              '<span><i class="sw" style="background:var(--series-1);opacity:.42"></i>Likely range '
              '(1 hour in 2 lands here)</span>'
              '<span><i class="sw" style="background:var(--series-1);opacity:.16"></i>Wide range '
              '(9 hours in 10)</span>'
              '<span><i class="sw ln" style="background:var(--ink)"></i>Actual price</span></div>')

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SE3 electricity price forecast</title>
<style>
:root {{ color-scheme: light; --surface-1:#ffffff; --surface-2:#f6f6f4; --text-primary:#191919;
  --text-secondary:#666666; --grid:#e4e4e4; --series-1:#257de0; --series-2:#f47230; --ink:#191919;
  --ok:#008a17; --warn:#b26b00; }}
@media (prefers-color-scheme: dark) {{ :root {{ color-scheme: dark; --surface-1:#191919;
  --surface-2:#232323; --text-primary:#efefef; --text-secondary:#9c9c9c; --grid:#333333;
  --series-1:#338ced; --series-2:#e76624; --ink:#efefef; --ok:#0aac23; --warn:#d28e05; }} }}
body {{ margin:0; background:var(--surface-1); }}
.viz-root {{ background:var(--surface-1); color:var(--text-primary); font:15px/1.55 system-ui,
  -apple-system, "Segoe UI", sans-serif; max-width:840px; margin:0 auto; padding:28px 20px 56px; }}
h1 {{ font-size:24px; margin:0 0 6px; }}
h2 {{ font-size:19px; margin:44px 0 4px; padding-top:20px; border-top:1px solid var(--grid); }}
h3 {{ font-size:15px; margin:24px 0 6px; }}
p {{ margin:6px 0 10px; }}
.lead {{ color:var(--text-secondary); margin:0 0 14px; max-width:680px; }}
.note {{ color:var(--text-secondary); font-size:13px; }}
a {{ color:var(--series-1); }}
.status {{ display:flex; gap:8px; align-items:flex-start; font-size:13px; padding:8px 12px;
  border-radius:8px; background:var(--surface-2); margin:12px 0 4px; }}
.status b {{ display:inline-grid; place-items:center; width:18px; height:18px; border-radius:50%;
  color:#fff; font-size:12px; flex:none; margin-top:1px; }}
.status.ok b {{ background:var(--ok); }} .status.warn b {{ background:var(--warn); }}
.tiles {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:10px; margin:16px 0 14px; }}
.tile {{ background:var(--surface-2); border-radius:10px; padding:12px 14px; }}
.tile .v {{ font-size:28px; font-weight:650; line-height:1.15; font-variant-numeric:tabular-nums; }}
.tile .k {{ font-size:13px; font-weight:600; }}
.tile .l, .day .l {{ color:var(--text-secondary); font-size:12px; line-height:1.35; margin-top:2px; }}
.week {{ display:grid; grid-template-columns:repeat(7, 1fr); gap:6px; margin:14px 0 6px; }}
.day {{ background:var(--surface-2); border-radius:10px; padding:10px 8px; text-align:center; }}
.day .dn {{ font-weight:600; font-size:13px; }} .day .dd {{ color:var(--text-secondary); font-size:12px; }}
.day .dv {{ font-size:22px; font-weight:650; margin:4px 0; font-variant-numeric:tabular-nums; }}
.meter {{ height:4px; background:var(--grid); border-radius:2px; margin:0 4px 6px; }}
.meter i {{ display:block; height:100%; background:var(--series-1); border-radius:2px; }}
@media (max-width:640px) {{ .week {{ grid-template-columns:repeat(4, 1fr); }} }}
.chartwrap {{ position:relative; }}
svg {{ width:100%; height:auto; display:block; overflow:visible; }}
.grid {{ stroke:var(--grid); stroke-width:1; }} .divider {{ stroke:var(--grid); stroke-width:1; }}
.axis {{ stroke:var(--text-secondary); stroke-width:1; }}
.tick {{ fill:var(--text-secondary); font-size:11px; }}
.b90 {{ fill:var(--series-1); opacity:.16; }} .b50 {{ fill:var(--series-1); opacity:.42; }}
.fc {{ fill:none; stroke:var(--series-1); stroke-width:2; stroke-linejoin:round; }}
.hourly {{ fill:none; stroke:var(--series-2); stroke-width:1.5; }}
.actual {{ fill:none; stroke:var(--ink); stroke-width:1.5; stroke-linejoin:round; }}
.mark {{ fill:var(--series-1); stroke:var(--surface-1); stroke-width:2; }}
.mlabel {{ fill:var(--text-primary); font-size:12px; font-weight:600; paint-order:stroke;
  stroke:var(--surface-1); stroke-width:4px; stroke-linejoin:round; }}
.xhair {{ stroke:var(--text-secondary); stroke-width:1; stroke-dasharray:3 3; }}
.hit {{ fill:transparent; }}
.tip {{ position:absolute; top:4px; pointer-events:none; background:var(--surface-1); color:var(--text-primary);
  border:1px solid var(--grid); border-radius:8px; padding:6px 9px; font-size:12px; line-height:1.45;
  white-space:pre-line; box-shadow:0 2px 8px rgba(0,0,0,.12); font-variant-numeric:tabular-nums; }}
.tip::first-line {{ font-weight:600; }}
.bm {{ fill:var(--series-1); }} .bn {{ fill:var(--series-2); }}
.rowlabel {{ fill:var(--text-primary); font-size:12px; }} .vlabel {{ fill:var(--text-primary); font-size:12px;
  font-variant-numeric:tabular-nums; }}
.legend {{ margin:4px 0 6px; }}
.legend span {{ margin-right:14px; font-size:12px; color:var(--text-secondary); white-space:nowrap; }}
.sw {{ display:inline-block; width:14px; height:10px; margin-right:5px; vertical-align:-1px; border-radius:2px; }}
.sw.ln {{ height:2px; vertical-align:3px; }}
table {{ border-collapse:collapse; width:100%; font-size:13px; font-variant-numeric:tabular-nums; margin:6px 0; }}
th, td {{ text-align:right; padding:4px 8px; border-bottom:1px solid var(--grid); }}
th:first-child, td:first-child {{ text-align:left; }}
th {{ color:var(--text-secondary); font-weight:500; }}
details {{ margin:10px 0; border:1px solid var(--grid); border-radius:10px; padding:4px 14px; }}
details[open] {{ padding-bottom:12px; }}
summary {{ cursor:pointer; font-weight:600; padding:8px 0; }}
summary .note {{ font-weight:400; }}
dl {{ margin:6px 0; font-size:13px; }} dt {{ font-weight:600; margin-top:8px; }}
dd {{ margin:0; color:var(--text-secondary); }}
.scroll {{ overflow-x:auto; }}
</style></head>
<body><main class="viz-root">

<h1>Electricity price forecast for central Sweden (SE3)</h1>
<p class="lead">Every morning, before the Nord Pool day-ahead auction closes at 12:00, a model forecasts the
wholesale electricity price in SE3 (Stockholm, Gothenburg and the area between) for each hour of the next seven
days. The auction result is published around 13:00, and every forecast is then scored against it.</p>

<h2 style="border:0;margin-top:20px;padding-top:0">Tomorrow, {last_day:%A %d %B}</h2>
<div class="status {status[0]}"><b>{status[1]}</b><span>{esc(status[2])}</span></div>
<div class="tiles">{tiles_html}</div>
{legend}
{chart_tom}
<p class="note">Hover over the chart for hourly values. Prices are hourly averages in euro per megawatt-hour
(€/MWh); divide by 10 for euro cent per kWh.</p>
{quarter_html}
{battery_html}
{fcr_html}
{risk_html}

<h2>The coming week</h2>
<p class="lead">Average price per day. Tomorrow's prices are set in today's auction; the later days are forecasts of
auctions that have not happened yet, so they are less certain. "Typical miss" is how far off the forecast for
that many days ahead was on average, per hour, during the test year.</p>
<div class="week">{''.join(cards)}</div>
{chart_week}

<h2>How good is the model?</h2>
<p class="lead">Tested on a full year it never saw during development ({TEST_LABEL}), each day using only
information available before that day's auction. {acc_headline}</p>
<div class="legend"><span><i class="sw" style="background:var(--series-1)"></i>Model</span>
<span><i class="sw" style="background:var(--series-2)"></i>Rule of thumb: tomorrow = today (Mon, Sat, Sun:
same day last week); further ahead: average of the last 7 days</span></div>
{chart_acc}
<p class="note">Average absolute error per hour, €/MWh, lower is better. Every horizon has its own model.</p>

<h3>Forecast against the actual price, last 14 days</h3>
<p class="note" style="margin-top:0">{calib}</p>
{legend}
{chart_recent}

<h3>Live track record</h3>
<p>The test year above is a backtest. The real test is the forecasts made live, before each auction closed.
{live_line} Daily scores: <a href="{REPO}/blob/main/live/scores.csv">live/scores.csv</a>.</p>

<h2>For analysts</h2>
<p class="lead">The full scoring, the running experiments and the method.</p>

<details><summary>Tomorrow, hour by hour</summary>
<table><tr><th>Hour</th><th>Forecast</th><th>Likely range (50 %)</th><th>Wide range (90 %)</th><th>Actual</th></tr>
{hourly}</table></details>

<details><summary>The coming week, as a table</summary>
<table><tr><th>Delivery day</th><th>Days ahead</th><th>Mean</th><th>90 % band, avg</th><th>Peak</th>
<th>Backtest MAE</th><th>Actual</th></tr>{''.join(week_rows)}</table>
<p class="note">Issued {issue_day:%A %d %B}. Days 2–7 come from separate models that only use what is known on the
issue day: weather forecasts with the matching lead time, announced nuclear outages, prices up to that day.</p>
</details>

<details><summary>Track record by source, day-ahead</summary>
<table><tr><th></th><th>Days</th><th>MAE</th><th>Naive MAE</th><th>50 % cover</th><th>90 % cover</th></tr>
{''.join(rows)}</table>
<p class="note">MAE in €/MWh. Naive = the weekday rule (D-7 on Mon/Sat/Sun, else D-1). A well calibrated
forecast covers 50 % and 90 % of outcomes with its 50 % and 90 % intervals.</p></details>

<details><summary>Live scoreboard, all horizons</summary>
<p class="note">Out-of-sample: only forecasts finished before gate closure on the issue day, scored once the
auction price is published. With few days the differences are mostly noise; the Diebold-Mariano p-value
(model vs naive, daily MAE) is shown from {MIN_DAYS_DM} days per horizon.</p>
<div class="scroll"><table><tr><th>Days ahead</th><th>Days</th><th>MAE</th><th>Naive</th><th>Same day last week</th>
<th>Latest known day</th><th>Skill vs naive</th><th>DM p</th><th>Backtest MAE</th><th>Backtest naive</th></tr>
{''.join(pt_rows)}</table></div>
<p class="note">MAE in €/MWh. Naive = weekday rule for 1 day ahead (D-7 on Mon/Sat/Sun, else D-1), hour-wise
mean of the last 7 known days for 2+ days ahead: the best naive forecast in the backtest. Skill = 1 − MAE / naive MAE.
Backtest = test year {TEST_LABEL}.</p>
<table><tr><th>Days ahead</th><th>Days</th><th>Pinball</th><th>Naive pinball</th><th>50 % cover</th>
<th>90 % cover</th><th>Backtest 90 % cover</th></tr>
{''.join(iv_rows)}</table>
<p class="note">Pinball loss averaged over the 5–95 % quantiles (lower is better). The benchmark is the naive forecast
with empirical quantiles of its own errors over the last 182 known days.</p></details>

<details><summary>Shadow test: fresher weather forecasts</summary>
<p class="note">The live model uses weather forecasts at least 48 hours old. Two shadow versions of the same
day-ahead model use the 00 UTC weather runs of the issue day instead, published around 06:30 UTC, before gate
closure. They run every morning next to the live model but never feed the published forecast. Rule fixed in
advance: a version replaces the live weather after at least {SHADOW_MIN_DAYS} settled days if it is better with
Diebold-Mariano p &lt; 0.05. Backtest (test year): ECMWF 17.15 vs live model 17.44 €/MWh, p = 0.064.</p>
<table><tr><th>Shadow version</th><th>Days</th><th>MAE</th><th>Live model MAE</th><th>DM p</th><th>Status</th></tr>
{''.join(sh_rows)}</table></details>

<details><summary>Price-spike model</summary>
<p class="note">A separate model for the hours the price forecast misses most. It averages three probabilities: the one
implied by the price forecast and its past errors, a gradient-boosted classifier on load, wind, solar, German residual
load and their change since yesterday, and a small logistic regression. Test year: Brier score 0.0376 against 0.0399
for the price forecast alone (lower is better), p = 0.02. Alarms above 50 % were right 74 % of the time and caught 56 % of the
spike hours. Using it to adjust the price forecast did not help enough (17.16 vs 17.39 €/MWh, p = 0.24), so the price
forecast is unchanged. {spike_live}</p></details>

<details><summary>15-minute model</summary>
<p class="note">Adds the shape within each hour to the hourly forecast; the hourly average is unchanged. The shape is the
mean of a ridge regression and LightGBM, re-estimated daily on the 15-minute prices since 1 October 2025, from the
steps between hours in the price, load, wind and solar forecasts and the shapes of recent days. Backtest (15 June –
14 December 2026): MAE per quarter 21.5 against 22.0 €/MWh for the hourly forecast (p &lt; 0.001); a 1 MW / 2 MWh
battery planning on it earned 5.5 % more (p &lt; 0.001). The ranges come from the model's own 15-minute errors over the
last 182 days, shared by the four quarters of each hour. Same backtest: 46 % and 89 % of the quarters fell inside the
50 % and 90 % ranges, so the likely range is slightly too narrow; pinball loss 7.86 against 8.07 for the hourly ranges
(p &lt; 0.001). {quarter_live}</p></details>

<details><summary>Battery profit range</summary>
<p class="note">The 15-minute ranges cannot be added up to a range for the day, because the errors of different quarters move
together. The profit range therefore comes from 1,000 price scenarios for the whole day: every quarter follows its published range, and a
Gaussian copula estimated on the forecast errors of the last 182 days decides how the quarters move together. Backtest
(15 June – 14 December 2026): the 50 % and 90 % ranges held 49 % and 86 % of the days. Had the quarters been treated as
independent, the 90 % range would have held 51 %. A simpler range built on how far past plans ended from their expected profit does as well
(pinball loss 24.2 against 24.5 €, p = 0.43); scenarios are used because they work for any battery and plan.
The middle of the range was on average 11 € a day too high. {battery_live}</p></details>

<details><summary>FCR-D price model</summary>
<p class="note">A ridge regression on recent prices and volumes in both auctions, the first auction's result for the day and
recent day-ahead prices, re-estimated weekly in the backtest and daily here. Backtest ({TEST_LABEL}): a 1 MW / 2 MWh battery trading both markets earned
19 % more with this forecast, updated at each auction, and price limits on its first-auction bids than when it planned on
the day before's prices (p = 0.005). More than half of that gain came from three days with price spikes. The page shows
only the morning update for the second auction. {fcr_live}</p></details>

<details><summary>Method</summary>
<p class="note">Mean of LEAR (a regularised linear model on many lagged prices) and LightGBM (gradient-boosted
trees), re-estimated every day on two years of data, one model per horizon (1–7 days ahead). Inputs are only
what is known on the issue day: SE3 and neighbouring prices up to that day, weather forecasts issued at least
horizon + 1 days before delivery (Open-Meteo), our own wind and solar forecasts for five
zones built from them, German demand minus wind and solar, the TSO load forecast for SE3 (day-ahead only), hydro reservoir levels and
nuclear outages as announced in REMIT UMMs (ENTSO-E). The ranges come from each horizon's own errors over the
last 182 days, measured on an asinh scale. Code and full write-up: <a href="{REPO}">github.com/antEVgre/Elprisprognos</a>.</p>
</details>

<details><summary>Glossary</summary><dl>
<dt>Day-ahead auction</dt><dd>Nord Pool's daily auction that sets one price per bidding zone for each period of
the next day. Bids close at 12:00 CET (gate closure); results come around 13:00.</dd>
<dt>SE3</dt><dd>One of Sweden's four bidding zones, covering the middle of the country. Prices differ between
zones when the transmission lines between them are full.</dd>
<dt>€/MWh</dt><dd>Euro per megawatt-hour, the unit of the wholesale market. 100 €/MWh = 10 euro cent per kWh,
before grid fees, taxes and VAT.</dd>
<dt>MAE</dt><dd>Mean absolute error: the average size of the miss per hour, in €/MWh.</dd>
<dt>Naive forecast</dt><dd>A rule of thumb with no model behind it. A forecast is only worth something if it
beats one.</dd>
<dt>Likely and wide range</dt><dd>The 25–75 % and 5–95 % quantiles of the forecast. A well calibrated forecast
has the real price inside them 50 % and 90 % of the time ("cover").</dd>
<dt>Pinball loss</dt><dd>A score for the whole set of quantiles at once; lower is better.</dd>
<dt>Diebold-Mariano test</dt><dd>Tests whether one forecast's errors are significantly smaller than
another's; p &lt; 0.05 is the usual bar.</dd>
<dt>Backfilled</dt><dd>A forecast made after gate closure, for example because the morning run was late. It is
shown but never counted as live.</dd>
</dl></details>

<p class="note" style="margin-top:28px">Built {pd.Timestamp.now(tz=TZ):%Y-%m-%d %H:%M} (Swedish time).
Prices: Nord Pool auction results via Energinet's open data service; fundamentals: ENTSO-E. Weather: Open-Meteo.</p>
</main>
<script>
document.querySelectorAll('.chartwrap').forEach(function (wrap) {{
  var svg = wrap.querySelector('svg'), tip = wrap.querySelector('.tip'), xh = svg.querySelector('.xhair');
  var vbw = svg.viewBox.baseVal.width;
  svg.querySelectorAll('.hit').forEach(function (r) {{
    r.addEventListener('mouseenter', function () {{
      var x = +r.dataset.x;
      xh.setAttribute('x1', x); xh.setAttribute('x2', x); xh.setAttribute('visibility', 'visible');
      tip.textContent = r.dataset.tip; tip.hidden = false;
      var px = x / vbw * wrap.clientWidth, w = tip.offsetWidth;
      tip.style.left = (px + 12 + w > wrap.clientWidth ? px - 12 - w : px + 12) + 'px';
    }});
  }});
  svg.addEventListener('mouseleave', function () {{ tip.hidden = true; xh.setAttribute('visibility', 'hidden'); }});
}});
</script>
</body></html>"""
    out = root / "live" / "dashboard.html"
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    build()
