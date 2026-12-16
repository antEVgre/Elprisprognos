"""Figure: how nuclear outage information evolves, and what the model sees.

Usage: python scripts/plot_outages.py   (needs data/entsoe_nuclear_umm.parquet,
written by run_backtest.py, and data/entsoe_nuclear_SE_3.parquet)
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elprisprognos.data import to_daily_matrix  # noqa: E402
from elprisprognos.outages import nuclear_outage_features, plant_capacity  # noqa: E402

umm = pd.read_parquet(ROOT / "data" / "entsoe_nuclear_umm.parquet")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1.6]})

# Left: announced end of Oskarshamn 3's 2025 annual outage, by publication time
o3 = (umm[umm.mrid == "Nilntk4-ZifAIdxNM5sUkA"].groupby("revision")
      .agg(created=("created", "first"), end=("end", "max")).sort_values("created"))
o3 = o3[o3.created >= "2024-12-01"]
a1.step(o3.created.dt.tz_localize(None), o3.end.dt.tz_localize(None), where="post", color="#4C72B0")
a1.plot(o3.created.dt.tz_localize(None), o3.end.dt.tz_localize(None), "o", ms=3, color="#4C72B0")
a1.set_title("Oskarshamn 3, 2025 outage: announced restart date", fontsize=10)
a1.set_xlabel("UMM published")
a1.set_ylabel("announced end of outage")
fig.autofmt_xdate()

# Right: available SE3 nuclear as known at gate closure vs realised
days = pd.date_range("2023-01-01", pd.Timestamp.now().normalize() - pd.Timedelta(days=3))
out = nuclear_outage_features(umm, days)["nuclear_out_SE3"].mean(axis=1)
cap = plant_capacity(umm[umm.area == "SE3"]).sum()
real = to_daily_matrix(pd.read_parquet(ROOT / "data" / "entsoe_nuclear_SE_3.parquet")["value"]
                       .tz_convert("UTC")).mean(axis=1).reindex(days)
a2.plot(days, real / 1e3, color="black", lw=0.8, label="realised output")
a2.plot(days, (cap - out) / 1e3, color="#DD8452", lw=1, label="available per UMMs known at D-1 11:00")
a2.set_ylabel("GW")
a2.set_title("Swedish nuclear (SE3), daily mean", fontsize=10)
a2.legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(ROOT / "reports" / "nuclear_umm.png", dpi=120)
print("wrote reports/nuclear_umm.png")
