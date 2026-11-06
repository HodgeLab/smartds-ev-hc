#!/usr/bin/env python3
"""Mean installed EV charger kW at HC, and its coefficient of variation, on feeder X:
printed as a table and drawn as bar charts.

A row, and a bar, per substation and configuration, a column of panels per charging scenario, over
every substation in ``study.SUBSTATIONS`` with ``hc_*.parquet`` files under
``--results``. Writes ``--output`` (default ``<results>/hc_summary.png``).

Figures are drawn at the paper's text width in its style (``plot_style``);
``--matplotlib-default`` draws them larger in matplotlib's default style.

    summarize_hc.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from smartds_ev_hc import aggregation, study
from smartds_ev_hc.plot_style import PAPER_DPI, PAPER_RC, TEXT_W

DEFAULT_RESULTS = Path(__file__).resolve().parents[1] / "results" / "hc"
#: As plot_hc.py: a configuration keeps its colour whichever configurations are plotted.
CONFIG_COLORS = {"A": "tab:blue", "B": "tab:orange", "C": "tab:green"}
LABELS = {
    "mean_installed_kw": "Mean installed charger kW at HC",
    "cv": "Coefficient of variation",
}


def figure(summary: pd.DataFrame, paper: bool) -> plt.Figure:
    scenarios = sorted(summary.scenario.unique())
    configs = sorted(summary.config.unique())
    substations = [s for s in study.SUBSTATIONS if s in set(summary.substation)]
    fig, axes = plt.subplots(
        len(LABELS),
        len(scenarios),
        figsize=(
            (TEXT_W, 2 * len(LABELS))
            if paper
            else (8 * len(scenarios), 3.5 * len(LABELS))
        ),
        squeeze=False,
        sharex=True,
    )
    x = np.arange(len(substations))
    width = 0.8 / len(configs)
    for col, scenario in enumerate(scenarios):
        own = summary[summary.scenario == scenario].set_index(["substation", "config"])
        for row, metric in enumerate(LABELS):
            ax = axes[row, col]
            for i, config in enumerate(configs):
                values = [own[metric].get((s, config), np.nan) for s in substations]
                ax.bar(
                    x + (i - (len(configs) - 1) / 2) * width,
                    values,
                    width * 0.9,
                    color=CONFIG_COLORS[config],
                    label=config,
                )
            ax.set_ylabel(LABELS[metric])
            ax.grid(alpha=0.3, axis="y")
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(scenario)
                ax.legend(title="Configuration", ncols=len(configs))
        axes[-1, col].set_xticks(x, substations)
    fig.tight_layout()
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--matplotlib-default", action="store_true")
    args = parser.parse_args(argv)
    args.output = args.output or args.results / "hc_summary.png"

    frames = []
    for substation in study.SUBSTATIONS:
        try:
            hc = aggregation.load(args.results / substation)
        except FileNotFoundError:
            print(f"{substation}: no HC results, skipped")
            continue
        hc = hc[hc.feeder == study.SUBJECT_FEEDERS[substation]]
        frames.append(hc.assign(substation=substation))

    summary = (
        pd.concat(frames)
        .groupby(["substation", "config", "scenario"])
        .installed_kw.agg(n="size", mean_installed_kw="mean", sd="std")
        .reset_index()
    )
    summary["cv"] = summary.sd / summary.mean_installed_kw
    print(summary.drop(columns="sd").round(3).to_string(index=False))

    paper = not args.matplotlib_default
    with plt.rc_context(PAPER_RC if paper else {}):
        fig = figure(summary, paper)
        fig.savefig(args.output, dpi=PAPER_DPI if paper else 150)
        plt.close(fig)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
