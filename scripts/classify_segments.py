"""Classify CEC California BEV sales (2020-2025) into three segments via EPA VClass.

Segments:
  large     : Standard SUVs, pickups (small and standard), Large Cars
  small_suv : Small SUVs, Small Station Wagons
  passenger : all other EPA classes

Reads the raw downloads from --raw (default data/), which are not in git:
  CEC New ZEV Sales (last updated 07-17-2026)
      https://www.energy.ca.gov/files/zev-and-infrastructure-stats-data
  EPA vehicles.csv   https://www.fueleconomy.gov/feg/download.shtml
Writes data/cec_bev_segments_2020_2025.csv.
"""

import argparse
import re
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
_args = argparse.ArgumentParser(description="Classify CEC BEV sales by EPA VClass.")
_args.add_argument(
    "--raw", type=Path, default=DATA, help="directory of the raw downloads"
)
RAW = _args.parse_args().raw
CEC = RAW / "New_ZEV_Sales_Last_updated_07-17-2026_ada.xlsx"
EPA = RAW / "vehicles.csv"
OUT = DATA / "cec_bev_segments_2020_2025.csv"


def segment_of(vclass: str) -> str:
    v = vclass.lower()
    if v.startswith("standard sport utility") or "pickup" in v or v == "large cars":
        return "large"
    if v.startswith("small sport utility") or v == "small station wagons":
        return "small_suv"
    return "passenger"


# Manual decisions where name matching fails or EPA has no row.
OVERRIDE_VCLASS = {
    (
        "Audi",
        "e-tron",
    ): "Standard Sport Utility Vehicle 4WD",  # name match also caught e-tron GT
    (
        "Mercedes-Benz",
        "G-Class",
    ): "Standard Sport Utility Vehicle 4WD",  # EPA: 'G 580 with EQ Technology'
    ("Mazda", "MX-30 EV"): "Midsize Cars",  # EPA: 'MX-30'
    ("Cadillac", "Escalade IQ"): "NO_EPA_ROW:Standard Sport Utility Vehicle",
    ("Cadillac", "Escalade IQL"): "NO_EPA_ROW:Standard Sport Utility Vehicle",
    ("Audi", "A6 Sportback e-tron"): "NO_EPA_ROW:Midsize Cars",
    ("Audi", "S6 Sportback e-tron"): "NO_EPA_ROW:Midsize Cars",
    ("Lotus", "Eletre"): "NO_EPA_ROW:Standard Sport Utility Vehicle",
}
COMMERCIAL_VANS = {  # no EPA label (commercial / heavy); not home-charged light-duty
    ("Ford", "E-Transit"),
    ("Rivian", "EDV 700"),
    ("Rivian", "EDV 500"),
    ("Rivian", "RCV 500"),
    ("BrightDrop", "Zevo 600"),
    ("BrightDrop", "Zevo 400"),
    ("Chevrolet", "BrightDrop 400"),
    ("Chevrolet", "BrightDrop 600"),
    ("Mercedes-Benz", "eSprinter"),
    ("Ram", "ProMaster EV"),
    ("Mullen", "ONE"),
}

norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())

epa = pd.read_csv(EPA, low_memory=False)
epa = epa[(epa.atvType == "EV") & epa.year.between(2018, 2026)].copy()
epa["mk"], epa["md"] = epa.make.map(norm), epa.model.map(norm)

cec = pd.read_excel(CEC, sheet_name="County")
cec = cec[(cec.FUEL_TYPE == "Electric") & cec["Data Year"].between(2020, 2025)]
cec["MAKE"], cec["MODEL"] = cec.MAKE.astype(str), cec.MODEL.astype(str)
# Make and model break ties in sales, so the output is the same on every run.
sales = (
    cec.groupby(["MAKE", "MODEL"])["Number of Vehicles"]
    .sum()
    .reset_index()
    .sort_values(
        ["Number of Vehicles", "MAKE", "MODEL"],
        ascending=[False, True, True],
        ignore_index=True,
    )
)

rows = []
for _, r in sales.iterrows():
    key = (r.MAKE, r.MODEL)
    if key in COMMERCIAL_VANS:
        rows.append(
            {
                **r,
                "vclass": "",
                "segment": "excluded_commercial",
                "basis": "commercial van, no EPA label",
                "classes_seen": "",
            }
        )
        continue
    if key in OVERRIDE_VCLASS:
        vc = OVERRIDE_VCLASS[key]
        rows.append(
            {
                **r,
                "vclass": vc.replace("NO_EPA_ROW:", ""),
                "segment": segment_of(vc.replace("NO_EPA_ROW:", "")),
                "basis": (
                    "manual (no EPA row)"
                    if vc.startswith("NO_EPA_ROW")
                    else "manual (name mismatch)"
                ),
                "classes_seen": "",
            }
        )
        continue
    mk, md = norm(r.MAKE.split("/")[0]), norm(r.MODEL.split("/")[0])
    m = epa[epa.mk.str.startswith(mk[:4]) & epa.md.str.startswith(md)]
    if m.empty:
        m = epa[epa.mk.str.startswith(mk[:4]) & epa.md.str.contains(md[:5])]
    counts = m.VClass.value_counts()
    segs = m.VClass.map(segment_of).value_counts()
    vc = counts.index[0] if len(counts) else ""
    seg = segs.index[0] if len(segs) else "UNMATCHED"
    tie = len(segs) > 1 and segs.iloc[0] == segs.iloc[1]
    rows.append(
        {
            **r,
            "vclass": vc,
            "segment": seg,
            "basis": (
                "EPA, TIE between segments"
                if tie
                else "EPA, mixed segments" if len(segs) > 1 else "EPA"
            ),
            "classes_seen": "; ".join(f"{k} ({v})" for k, v in counts.items()),
        }
    )

out = pd.DataFrame(rows).rename(columns={"Number of Vehicles": "sales_2020_2025"})
out.to_csv(OUT, index=False)
print(f"wrote {OUT} ({len(out)} models)")
