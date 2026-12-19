"""Build live/dashboard.html: tomorrow's forecast and the live track record.

A single self-contained HTML file (inline SVG, no JavaScript libraries), so it
can be opened locally, committed, or served by GitHub Pages as is.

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
from elprisprognos.live_eval import MIN_DAYS_DM, SHADOW_MIN_DAYS, shadow_board, update_scores  # noqa: E402

W, H, PAD_L, PAD_R, PAD_T, PAD_B = 760, 260, 48, 12, 12, 28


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


def fan_svg(x_labels, q05, q25, q50, q75, q95, actual=None, every=1, title=""):
    """Interval fan: 90 % and 50 % bands, median line, optional actual line."""
    n = len(q50)
    vals = np.concatenate([q05, q95] + ([actual[~np.isnan(actual)]] if actual is not None else []))
    lo, hi = min(0.0, np.nanmin(vals)), np.nanmax(vals) * 1.05
    sx = _scale(0, n - 1, PAD_L, W - PAD_R)
    sy = _scale(lo, hi, H - PAD_B, PAD_T)
    xs = sx(np.arange(n))

    def band(a, b):
        pts = [f"{x:.1f},{y:.1f}" for x, y in zip(xs, sy(b))] + \
              [f"{x:.1f},{y:.1f}" for x, y in zip(xs[::-1], sy(a)[::-1])]
        return " ".join(pts)

    def line(v):
        segs, cur = [], []
        for x, y in zip(xs, v):
            if np.isnan(y):
                if cur:
                    segs.append(cur)
                cur = []
            else:
                cur.append(f"{x:.1f},{sy(y):.1f}")
        if cur:
            segs.append(cur)
        return segs

    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}">']
    for t in _ticks(lo, hi):
        y = sy(t)
        out.append(f'<line x1="{PAD_L}" x2="{W - PAD_R}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        out.append(f'<text x="{PAD_L - 6}" y="{y + 4:.1f}" class="tick" text-anchor="end">{t:.0f}</text>')
    for i in range(0, n, every):
        out.append(f'<text x="{xs[i]:.1f}" y="{H - 8}" class="tick" text-anchor="middle">'
                   f'{html.escape(x_labels[i])}</text>')
    out.append(f'<polygon points="{band(q05, q95)}" class="b90"/>')
    out.append(f'<polygon points="{band(q25, q75)}" class="b50"/>')
    for seg in line(q50):
        out.append(f'<polyline points="{" ".join(seg)}" class="median"/>')
    if actual is not None:
        for seg in line(actual):
            out.append(f'<polyline points="{" ".join(seg)}" class="actual"/>')
    # hover targets: one invisible column per point with a native tooltip
    wcol = (W - PAD_L - PAD_R) / max(n - 1, 1)
    for i in range(n):
        tip = (f"{x_labels[i]}: median {q50[i]:.1f}, 50 % {q25[i]:.1f}–{q75[i]:.1f}, "
               f"90 % {q05[i]:.1f}–{q95[i]:.1f} EUR/MWh")
        if actual is not None and not np.isnan(actual[i]):
            tip += f", actual {actual[i]:.1f}"
        out.append(f'<rect x="{xs[i] - wcol / 2:.1f}" y="{PAD_T}" width="{wcol:.1f}" '
                   f'height="{H - PAD_T - PAD_B}" class="hit"><title>{html.escape(tip)}</title></rect>')
    out.append("</svg>")
    return "\n".join(out)


def _metrics(d):
    d = d.dropna(subset=["actual"])
    if d.empty:
        return None
    return {"days": d.delivery_day.nunique(),
            "mae": (d.point - d.actual).abs().mean(),
            "naive": (d.naive - d.actual).abs().mean(),
            "c50": ((d.actual >= d["q0.25"]) & (d.actual <= d["q0.75"])).mean(),
            "c90": ((d.actual >= d["q0.05"]) & (d.actual <= d["q0.95"])).mean()}


def build(root: Path = ROOT) -> Path:
    fc = pd.read_parquet(root / "live" / "forecasts.parquet")
    m = load_matrix("SE3", root / "data")
    d_all = scorecard(fc, m)
    d = d_all[d_all.horizon == 1]
    last_day = d.delivery_day.max()
    tom = d[d.delivery_day == last_day].sort_values("hour")
    issued = tom.issued_at.iloc[0]
    issued_txt = issued.tz_convert(TZ).strftime("%Y-%m-%d %H:%M") if pd.notna(issued) else "backtest"

    # track record rows
    rows = []
    for label, sel in [("Live, issued before gate closure", d.source == "live"),
                       ("Backfilled after gate closure", d.source == "backfill"),
                       ("Backtest, test year 2025-12-15 – 2026-12-14",
                        (d.source == "backtest") & (d.delivery_day >= "2025-12-15"))]:
        r = _metrics(d[sel])
        if r:
            rows.append(f"<tr><td>{label}</td><td>{r['days']}</td><td>{r['mae']:.1f}</td>"
                        f"<td>{r['naive']:.1f}</td><td>{r['c50']:.0%}</td><td>{r['c90']:.0%}</td></tr>")
        else:
            rows.append(f"<tr><td>{label}</td><td>0</td><td colspan='4'>no settled days yet</td></tr>")

    # charts
    q = lambda frame, c: frame[c].to_numpy(float)  # noqa: E731
    act_tom = q(tom, "actual")
    chart1 = fan_svg([f"{h:02d}" for h in tom.hour], q(tom, "q0.05"), q(tom, "q0.25"), q(tom, "q0.50"),
                     q(tom, "q0.75"), q(tom, "q0.95"),
                     actual=act_tom if not np.isnan(act_tom).all() else None, every=2,
                     title=f"Forecast for {last_day:%Y-%m-%d}")
    recent = d[d.delivery_day > last_day - pd.Timedelta(days=14)].sort_values(["delivery_day", "hour"])
    labels = [f"{dd:%d %b}" if h == 0 else "" for dd, h in zip(recent.delivery_day, recent.hour)]
    chart2 = fan_svg(labels, q(recent, "q0.05"), q(recent, "q0.25"), q(recent, "q0.50"),
                     q(recent, "q0.75"), q(recent, "q0.95"), actual=q(recent, "actual"), every=48,
                     title="Last 14 delivery days")
    hourly = "".join(f"<tr><td>{h:02d}–{h + 1:02d}</td><td>{p:.1f}</td><td>{a:.1f}–{b:.1f}</td>"
                     f"<td>{c:.1f}–{e:.1f}</td></tr>"
                     for h, p, a, b, c, e in zip(tom.hour, tom.point, tom["q0.25"], tom["q0.75"],
                                                 tom["q0.05"], tom["q0.95"]))
    if tom.actual.notna().all():
        err = (tom.point - tom.actual).abs().mean()
        actual_tile = (f'<div class="tile"><div class="v">{tom.actual.mean():.1f}</div><div class="l">'
                       f'published price, daily mean (forecast error {err:.1f} per hour)</div></div>')
    else:
        actual_tile = ('<div class="tile"><div class="v">–</div><div class="l">published price: '
                       'after the auction, about 13:00</div></div>')
    src = tom.source.iloc[0]
    badge = {"live": "issued before gate closure", "backfill": "backfilled after gate closure",
             "backtest": "backtest"}[src]

    # ---- next 7 days: every horizon from the latest issue day
    issue_day = last_day - pd.Timedelta(days=1)
    week = d_all[d_all.delivery_day - pd.to_timedelta(d_all.horizon, unit="D") == issue_day] \
        .sort_values(["delivery_day", "hour"])
    wl = [f"{dd:%a %d %b}" if h == 0 else "" for dd, h in zip(week.delivery_day, week.hour)]
    chart_week = fan_svg(wl, q(week, "q0.05"), q(week, "q0.25"), q(week, "q0.50"), q(week, "q0.75"),
                         q(week, "q0.95"), actual=q(week, "actual"), every=24,
                         title=f"Forecasts issued {issue_day:%Y-%m-%d} for the next 7 days")
    week_rows = []
    for (dd, h), g in week.groupby(["delivery_day", "horizon"]):
        act = f"{g.actual.mean():.1f}" if g.actual.notna().all() else "–"
        week_rows.append(f"<tr><td>{dd:%a %d %b}</td><td>{h}</td><td>{g.point.mean():.1f}</td>"
                         f"<td>{g['q0.05'].mean():.0f}–{g['q0.95'].mean():.0f}</td>"
                         f"<td>{g.point.max():.0f} at {int(g.loc[g.point.idxmax(), 'hour']):02d}:00</td>"
                         f"<td>{act}</td></tr>")

    # ---- live scoreboard (writes live/scores.csv) next to the test-year backtest
    _, board = update_scores(root / "live", m)
    board = board.set_index("horizon") if not board.empty else board
    pt_rows, iv_rows = [], []
    for h in sorted(d_all.horizon.unique()):
        dh = d_all[d_all.horizon == h]
        bt = _metrics(dh[(dh.source == "backtest") & (dh.delivery_day >= "2025-12-15")])
        bt_pt = f"<td>{bt['mae']:.1f}</td><td>{bt['naive']:.1f}</td>" if bt else "<td colspan='2'>–</td>"
        bt_iv = f"<td>{bt['c90']:.0%}</td>" if bt else "<td>–</td>"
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
    n_live = int(board.days.sum()) if not board.empty else 0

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

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SE3 day-ahead price forecast</title>
<style>
.viz-root {{ color-scheme: light; --surface-1:#ffffff; --surface-2:#f6f6f4; --text-primary:#191919;
  --text-secondary:#666666; --grid:#e4e4e4; --series-1:#257de0; --ink:#191919; }}
@media (prefers-color-scheme: dark) {{ .viz-root {{ color-scheme: dark; --surface-1:#191919;
  --surface-2:#232323; --text-primary:#efefef; --text-secondary:#9c9c9c; --grid:#333333;
  --series-1:#338ced; --ink:#efefef; }} }}
body {{ margin:0; }}
.viz-root {{ background:var(--surface-1); color:var(--text-primary); font:15px/1.5 system-ui,
  -apple-system, "Segoe UI", sans-serif; max-width:820px; margin:0 auto; padding:28px 20px 48px; }}
h1 {{ font-size:22px; margin:0 0 4px; }} h2 {{ font-size:16px; margin:32px 0 8px; }}
.sub, .note {{ color:var(--text-secondary); font-size:13px; }}
.tiles {{ display:flex; gap:12px; flex-wrap:wrap; margin:20px 0 8px; }}
.tile {{ background:var(--surface-2); border-radius:8px; padding:12px 16px; flex:1 1 150px; }}
.tile .v {{ font-size:26px; font-weight:600; }} .tile .l {{ color:var(--text-secondary); font-size:12px; }}
svg {{ width:100%; height:auto; display:block; }}
.grid {{ stroke:var(--grid); stroke-width:1; }} .tick {{ fill:var(--text-secondary); font-size:11px; }}
.b90 {{ fill:var(--series-1); opacity:.16; }} .b50 {{ fill:var(--series-1); opacity:.38; }}
.median {{ fill:none; stroke:var(--series-1); stroke-width:2; }}
.actual {{ fill:none; stroke:var(--ink); stroke-width:1.5; }}
.hit {{ fill:transparent; }} .hit:hover {{ fill:var(--text-secondary); opacity:.08; }}
.legend span {{ margin-right:16px; font-size:12px; color:var(--text-secondary); }}
.sw {{ display:inline-block; width:14px; height:10px; margin-right:5px; vertical-align:-1px; border-radius:2px; }}
table {{ border-collapse:collapse; width:100%; font-size:13px; font-variant-numeric:tabular-nums; }}
th, td {{ text-align:right; padding:4px 8px; border-bottom:1px solid var(--grid); }}
th:first-child, td:first-child {{ text-align:left; }}
th {{ color:var(--text-secondary); font-weight:500; }}
details {{ margin-top:8px; }}
</style></head>
<body><main class="viz-root">
<h1>SE3 day-ahead price forecast for {last_day:%A %d %B %Y}</h1>
<div class="sub">Issued {issued_txt} ({badge}). Hourly average price, EUR/MWh. Gate closure is 12:00 CET the day before.</div>
<div class="tiles">
 <div class="tile"><div class="v">{tom.point.mean():.1f}</div><div class="l">forecast daily mean, EUR/MWh</div></div>
 {actual_tile}
 <div class="tile"><div class="v">{tom['q0.05'].mean():.0f}–{tom['q0.95'].mean():.0f}</div><div class="l">90 % band of hourly prices, day average</div></div>
 <div class="tile"><div class="v">{int(tom.loc[tom.point.idxmax(), 'hour']):02d}:00</div><div class="l">most expensive hour ({tom.point.max():.1f})</div></div>
</div>
<div class="legend"><span><i class="sw" style="background:var(--series-1);opacity:.16"></i>90 % interval</span>
<span><i class="sw" style="background:var(--series-1);opacity:.38"></i>50 % interval</span>
<span><i class="sw" style="background:var(--series-1);height:2px"></i>median</span>
<span><i class="sw" style="background:var(--ink);height:2px"></i>actual</span></div>
{chart1}
<details><summary class="note">Hourly values</summary>
<table><tr><th>Hour</th><th>Point</th><th>50 % interval</th><th>90 % interval</th></tr>{hourly}</table></details>

<h2>Next 7 days</h2>
<p class="note">Issued {issue_day:%A %d %B} ({badge}). Day 1 is tomorrow's auction; days 2–7 are not traded yet and
come from separate models that only use what is known today (weather forecasts with the matching lead time,
announced nuclear outages, prices up to today).</p>
{chart_week}
<table><tr><th>Delivery day</th><th>Days ahead</th><th>Mean</th><th>90 % band</th><th>Peak</th><th>Published</th></tr>
{''.join(week_rows)}</table>

<h2>Last 14 delivery days (day-ahead)</h2>
{chart2}

<h2>Track record, day-ahead</h2>
<table><tr><th></th><th>Days</th><th>MAE</th><th>Naive MAE</th><th>50 % cover</th><th>90 % cover</th></tr>
{''.join(rows)}</table>
<p class="note">MAE in EUR/MWh. Naive = the weekday rule (D-7 on Mon/Sat/Sun, else D-1). A well calibrated
forecast covers 50 % and 90 % of outcomes with its 50 % and 90 % intervals.</p>

<h2>Live scoreboard</h2>
<p class="note">Out-of-sample: only forecasts finished before gate closure on the issue day, scored once the
auction price is published. Settled forecasts so far: {n_live}. With few days the differences are mostly noise;
the Diebold-Mariano p-value (model vs naive, daily MAE) is shown from {MIN_DAYS_DM} days per horizon.
Daily scores: <a href="https://github.com/antEVgre/Elprisprognos/blob/main/live/scores.csv">live/scores.csv</a>.</p>
<table><tr><th>Days ahead</th><th>Days</th><th>MAE</th><th>Naive</th><th>Same day last week</th>
<th>Latest known day</th><th>Skill vs naive</th><th>DM p</th><th>Backtest MAE</th><th>Backtest naive</th></tr>
{''.join(pt_rows)}</table>
<p class="note">MAE in EUR/MWh. Naive = weekday rule for 1 day ahead (D-7 on Mon/Sat/Sun, else D-1), hour-wise
mean of the last 7 known days for 2+ days ahead: the best naive forecast in the backtest. Skill = 1 − MAE / naive MAE.
Backtest = test year 2025-12-15 – 2026-12-14.</p>
<table><tr><th>Days ahead</th><th>Days</th><th>Pinball</th><th>Naive pinball</th><th>50 % cover</th>
<th>90 % cover</th><th>Backtest 90 % cover</th></tr>
{''.join(iv_rows)}</table>
<p class="note">Pinball loss averaged over the 5–95 % quantiles (lower is better). The benchmark is the naive forecast
with empirical quantiles of its own errors over the last 182 known days.</p>

<h2>Shadow test: fresher weather</h2>
<p class="note">The live model uses weather forecasts at least 48 hours old. Two shadow versions of the same
day-ahead model use the 00 UTC weather runs of the issue day instead, published around 06:30 UTC, before gate
closure. They run every morning next to the live model but never feed the published forecast. Rule fixed in
advance: a version replaces the live weather after at least {SHADOW_MIN_DAYS} settled days if it is better with
Diebold-Mariano p &lt; 0.05. Backtest (test year): ECMWF 17.15 vs live model 17.44 EUR/MWh, p = 0.064.</p>
<table><tr><th>Shadow version</th><th>Days</th><th>MAE</th><th>Live model MAE</th><th>DM p</th><th>Status</th></tr>
{''.join(sh_rows)}</table>

<h2>Method</h2>
<p class="note">Mean of LEAR and LightGBM, re-estimated every day on two years of data, one model per horizon
(1–7 days ahead). Inputs are only what is known on the issue day: SE3 and neighbouring prices up to that day,
weather forecasts issued at least horizon + 1 days before delivery (Open-Meteo), the TSO load forecast
(day-ahead only), hydro reservoir levels and nuclear outages as announced in REMIT UMMs (ENTSO-E).
Quantiles come from each horizon's own errors over the last 182 days, measured on an asinh scale.
Code: <a href="https://github.com/antEVgre/Elprisprognos">github.com/antEVgre/Elprisprognos</a>. Built {pd.Timestamp.now(tz=TZ):%Y-%m-%d %H:%M}.</p>
</main></body></html>"""
    out = root / "live" / "dashboard.html"
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    build()
