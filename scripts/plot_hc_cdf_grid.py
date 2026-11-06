#!/usr/bin/env python3
"""One metric's CDF for the four substations' feeders X, as one 2x2 figure.

Reads ``<results-root>/<substation>/<scenario>/<config>/hc_*.parquet`` for every
substation in ``study.SUBSTATIONS`` (in that order, row by row) and draws, per
substation, each configuration's CDF of ``--metric`` on the substation's feeder X for
one charging scenario. The configurations share one legend and the panels one y axis;
each panel keeps its own x range, since the feeders differ in size. kW metrics are
plotted in MW. Prints each panel's n per configuration, for the caption.

Drawn at the paper's column width in its style (``plot_style``), to be included at
``width=\\columnwidth``; ``--matplotlib-default`` draws it larger in matplotlib's
default style.

    plot_hc_cdf_grid.py --results-root /path/to/hc --output hc_cdf_installed_kw.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_hc import CONFIG_COLORS, DEFAULT_RESULTS, LABELS, _ecdf
from smartds_ev_hc import aggregation, study
from smartds_ev_hc.plot_style import COLUMN_W, PAPER_DPI, PAPER_RC

#: x labels in place of plot_hc's; other kW metrics have "kW" swapped for "MW".
MW_LABELS = {"installed_kw": "Hosting Capacity (MW)"}
#: The two EV kW measures the convergence diagnostics follow.
KW_METRICS = ["installed_kw", "coincident_peak_kw"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--metric", choices=aggregation.METRICS, default="installed_kw")
    parser.add_argument("--scenario", default="unmanaged")
    parser.add_argument(
        "--output", type=Path, help="default: <results-root>/hc_cdf_<metric>.png"
    )
    parser.add_argument("--matplotlib-default", action="store_true")
    args = parser.parse_args(argv)
    args.output = args.output or args.results_root / f"hc_cdf_{args.metric}.png"
    paper = not args.matplotlib_default
    mw = args.metric in KW_METRICS
    label = LABELS[args.metric]
    if mw:
        label = MW_LABELS.get(args.metric, label.replace("kW", "MW"))

    with plt.rc_context(PAPER_RC if paper else {}):
        fig, axes = plt.subplots(
            2,
            2,
            figsize=(COLUMN_W, 3.2) if paper else (10, 8),
            sharey=True,
            layout="constrained",
        )
        for letter, substation, ax in zip("abcd", study.SUBSTATIONS, axes.flat):
            hc = aggregation.load(args.results_root / substation)
            feeder = study.SUBJECT_FEEDERS[substation]
            own = hc[(hc.feeder == feeder) & (hc.scenario == args.scenario)]
            if own.empty:
                raise SystemExit(f"no {args.scenario} results for feeder {feeder}")
            counts = []
            for config in sorted(own.config.unique()):
                values = own[own.config == config][args.metric].to_numpy(float)
                x, y = _ecdf(values / 1000 if mw else values)
                ax.step(x, y, where="post", color=CONFIG_COLORS[config], label=config)
                counts.append(f"{config} n = {len(values)}")
            print(f"({letter}) {substation}, {feeder}: {', '.join(counts)}")
            ax.set_title(f"({letter}) {substation}", loc="left", fontsize="medium")
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=0.3)
        fig.supxlabel(label, fontsize="medium")
        fig.supylabel("Cumulative share of realizations", fontsize="medium")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if paper:  # a paper figure is titled by its caption
            fig.legend(handles, labels, loc="outside upper center", ncol=len(labels))
        else:  # beside the axes, clear of the title
            fig.legend(handles, labels, loc="outside right upper")
            fig.suptitle(f"{label}, {args.scenario}, feeder X")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=PAPER_DPI if paper else 150)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
