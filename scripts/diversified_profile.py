#!/usr/bin/env python3
"""Diversified EV charging profile.

Draws one large fleet (every customer owns an EV) from the CHTS person-day pool and
the segment table, builds its unmanaged and TOU charging profiles over the
simulation window, and averages kW over every EV owned (including those that do not plug
in).

Writes ``diversified_profile.png`` and ``diversified_profile.csv`` (kW per EV per
15-minute step) to ``--output``, and prints the peak, the energy, and the session
counts (truncations, sessions crossing the window's edges).
The figure is drawn at the paper's column width in its style (``plot_style``);
``--matplotlib-default`` draws it larger in matplotlib's default style.

    diversified_profile.py --output results/ev_profiles
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from smartds_ev_hc.ev_fleet import (
    CHTSTravelSampler,
    FleetModel,
    SegmentVehicleModel,
    sample_fleet,
)
from smartds_ev_hc.ev_profiles import TimeOfUse, Unmanaged, charging_profiles
from smartds_ev_hc.plot_style import COLUMN_W, PAPER_DPI, PAPER_RC

#: The simulation window.
WINDOW = pd.date_range("2018-07-09 12:00", periods=96, freq="15min")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evs", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--matplotlib-default", action="store_true")
    args = parser.parse_args(argv)

    model = FleetModel(
        travel=CHTSTravelSampler.from_parquet(),
        vehicles=SegmentVehicleModel.from_csv(),
        seed=args.seed,
    )
    customers = pd.DataFrame(
        {"customer_id": [f"ev{i:05d}" for i in range(args.evs)], "feeder": "fleet"}
    )
    fleet = sample_fleet(customers, 0, model)

    per_ev, reports = {}, {}
    for strategy in (Unmanaged(), TimeOfUse()):
        profiles = charging_profiles(fleet, fleet.evs.index, WINDOW, strategy)
        per_ev[strategy.name] = profiles.kw.sum(axis=1) / args.evs
        reports[strategy.name] = profiles.summary()
    frame = pd.DataFrame(per_ev).rename_axis("timestamp")

    paper = not args.matplotlib_default
    args.output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output / "diversified_profile.csv", float_format="%.5f")
    with plt.rc_context(PAPER_RC if paper else {}):
        fig, ax = plt.subplots(figsize=(COLUMN_W, 2.6) if paper else (10, 5))
        ax.plot(frame.index, frame.unmanaged, label="Unmanaged", linewidth=2)
        # Wrapped at column width so the legend clears the TOU peak.
        sep = "\n" if paper else " "
        tou_label = f"TOU (EV2-A,{sep}off-peak{sep}00:00-15:00)"
        ax.plot(frame.index, frame.tou, label=tou_label, linewidth=2)
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M\n%m-%d"))
        ax.set_xlim(WINDOW[0], WINDOW[-1] + pd.Timedelta(minutes=15))
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Average kW per EV")
        if not paper:  # a paper figure is titled by its caption
            ax.set_title(
                f"Diversified EV charging, {args.evs:,} EVs (CHTS weekday travel, "
                f"plug-in probability {model.plug_in_probability})",
                fontsize="medium",
            )
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left" if paper else "best")
        fig.tight_layout()
        fig.savefig(
            args.output / "diversified_profile.png", dpi=PAPER_DPI if paper else 150
        )

    for name, series in per_ev.items():
        report = reports[name]
        peak_at = f"{series.idxmax():%m-%d %H:%M}"
        print(
            f"{name:9s} peak {series.max():.3f} kW/EV at {peak_at}; "
            f"{series.sum() * 0.25:.2f} kWh/EV in the window; "
            f"{report['truncated']:,} of {report['sessions']:,} sessions truncated "
            f"({report['truncated_kwh'] / args.evs:.3f} kWh/EV short); charging "
            f"across the window's start {report['charging_at_window_start']:,}, "
            f"end {report['charging_at_window_end']:,}"
        )
    print(f"wrote {args.output / 'diversified_profile.png'} and the CSV")
    return 0


if __name__ == "__main__":
    sys.exit(main())
