"""EPA values for each segment's representative vehicle.

Trim: the base (standard-range) configuration; mean over every EPA row for that trim in
MY2020-2025, matching the CEC sales window. Years with no base trim are skipped.
Charger energy rate, `kwh_per_mile` = combE/100 includes charging losses.
recharge_kwh_cap = EPA range x combE/100 (charger energy to recharge from empty).

Reads EPA vehicles.csv from --raw (default data/; not in git, see SOURCES) and
classify_segments.py's data/cec_bev_segments_2020_2025.csv; writes data/ev_segments.csv,
which smartds_ev_hc.ev_fleet.SegmentVehicleModel reads.
"""

import argparse
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
SOURCES = {
    "sales_source": "https://www.energy.ca.gov/files/zev-and-infrastructure-stats-data",
    "epa_source": "https://www.fueleconomy.gov/feg/download.shtml",
}
_args = argparse.ArgumentParser(description="Representative EPA values per segment.")
_args.add_argument("--raw", type=Path, default=DATA, help="directory of vehicles.csv")
v = pd.read_csv(_args.parse_args().raw / "vehicles.csv", low_memory=False)
t = v[(v.atvType == "EV") & (v.make == "Tesla") & v.year.between(2020, 2025)]
REP = {  # segment -> (model, exact EPA model strings for the volume trim in each year)
    "small_suv": (
        "Tesla Model Y",
        ["Model Y Standard Range RWD", "Model Y RWD", "Model Y AWD"],
    ),
    "passenger": (
        "Tesla Model 3",
        [
            "Model 3 Standard Range",
            "Model 3 Standard Range Plus",
            "Model 3 Standard Range Plus RWD",
            "Model 3 RWD",
        ],
    ),
    "large": ("Tesla Model X", ["Model X Standard Range", "Model X"]),
}
seg = pd.read_csv(DATA / "cec_bev_segments_2020_2025.csv")
seg = seg[seg.segment != "excluded_commercial"]
share = seg.groupby("segment").sales_2020_2025.sum()
share = share / share.sum()
rows = []
for s, (name, models) in REP.items():
    r = t[t.model.isin(models)].copy()
    r = r.sort_values(["year", "model"])
    r["cap"] = r["range"] * r.combE / 100
    rows.append(
        {
            "segment": s,
            "share": round(share[s], 4),
            "vehicle": name,
            "epa_rows": "; ".join(f"MY{y} {m}" for y, m in zip(r.year, r.model)),
            "kwh_per_mile": round(r.combE.mean() / 100, 4),
            "recharge_kwh_cap": round(r.cap.mean(), 1),
            "range_mi_mean": round(r["range"].mean(), 1),
            **SOURCES,
        }
    )
out = pd.DataFrame(rows)
out.to_csv(DATA / "ev_segments.csv", index=False)
print(out.to_string(index=False))
