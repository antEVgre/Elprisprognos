"""Figure and correlations: Nordic hydro balance vs the SE3 price level, 2016-2026.

Usage:
    python scripts/plot_hydro.py

Descriptive only (no forecasting): uses the reservoir deviation as stamped,
without the publication delay, to show how the two move together.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elprisprognos.data import load_matrix  # noqa: E402
from elprisprognos.hydro import AREAS, deviation_from_normal, weekly_filling  # noqa: E402

WET, DRY, TEXT, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def main() -> None:
    data_dir = ROOT / "data"
    dev = sum(deviation_from_normal(weekly_filling(a, data_dir)) for a in AREAS)
    dev_m = dev.resample("MS").mean()
    price_m = load_matrix("SE3", data_dir).mean(axis=1).resample("MS").mean()
    df = pd.concat({"dev": dev_m, "price": price_m}, axis=1).dropna()
    df = df[df.index < "2026-12-01"]

    r_level = df.dev.corr(df.price)
    r_log = df.dev.corr(np.log(df.price.clip(lower=1)))
    yoy = df.diff(12).dropna()
    r_yoy = yoy.dev.corr(yoy.price)
    print(f"months {df.index.min():%Y-%m}..{df.index.max():%Y-%m}, n={len(df)}")
    print(f"corr(deviation, price)          {r_level:+.2f}")
    print(f"corr(deviation, log price)      {r_log:+.2f}")
    print(f"corr(12-month changes)          {r_yoy:+.2f}")
    by_year = df.groupby(df.index.year).mean().round(1)
    print(by_year.to_string())

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True,
                                   gridspec_kw={"hspace": 0.12})
    colors = np.where(df.dev >= 0, WET, DRY)
    ax1.bar(df.index, df.dev, width=26, color=colors, linewidth=0)
    ax1.axhline(0, color=MUTED, linewidth=0.8)
    ax1.set_ylabel("TWh vs normal", color=TEXT)
    ax1.set_title("Nordic hydro balance (reservoirs SE + NO, deviation from normal) and the SE3 price",
                  loc="left", fontsize=11, color=TEXT)
    ax1.text(pd.Timestamp("2023-02-01"), 16, "wetter than normal", color=WET, fontsize=9)
    ax1.text(pd.Timestamp("2023-02-01"), -15, "drier than normal", color=DRY, fontsize=9)
    ax2.plot(df.index, df.price, color=TEXT, linewidth=1.6)
    ax2.set_ylabel("SE3, EUR/MWh\n(monthly mean)", color=TEXT)
    ax2.text(0.01, 0.9, f"Correlation of monthly levels: {r_level:+.2f}; of 12-month changes: {r_yoy:+.2f}",
             transform=ax2.transAxes, fontsize=9, color=MUTED)
    for ax in (ax1, ax2):
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.7)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED)
    fig.savefig(ROOT / "reports" / "hydro_balance.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
