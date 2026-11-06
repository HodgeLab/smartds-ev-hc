#!/usr/bin/env python3
"""Plot PDFs and CDFs from the HC results.

Reads every ``<results>/<scenario>/<config>/hc_*.parquet`` for one substation (as
``aggregate_hc.py`` does; ``--results`` defaults to ``results/hc/<substation>``) and,
for one feeder (the substation's feeder X by default), draws two figures per metric --
HC, and EV count, installed charger kW and coincident peak EV kW at HC:

- ``<metric>_by_config.png``: a row per configuration and a column per charging
  scenario; each panel a histogram (share of realizations, left axis) and the CDF
  (right axis) on one x axis, with n, the median and the count censored at 100%;
- ``<metric>_cdf.png``: a panel per scenario with each configuration's CDF overlaid,
  in a fixed colour per configuration.

and three figures of what bound HC, a row per configuration and a column per scenario:

- ``binding_element.png``: share of realizations bound by each element (the most
  frequent ten, the rest as "other") and censored;
- ``binding_index.png``: share bound by each index, and censored;
- ``binding_timestamp.png``: share bound at each time step; censored counted in the
  title.

Figures are drawn at the paper's text width in its style (``plot_style``);
``--matplotlib-default`` draws them larger in matplotlib's default style.

    plot_hc.py --substation p15uhs26_1247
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
from smartds_ev_hc.plot_style import COLUMN_W, PAPER_DPI, PAPER_RC, TEXT_W

DEFAULT_RESULTS = Path(__file__).resolve().parents[1] / "results" / "hc"
LABELS = {
    "hc_pct": "HC: adoption level (% of eligible buildings)",
    "ev_count": "EVs on the feeder at HC",
    "installed_kw": "Installed charger kW at HC",
    "coincident_peak_kw": "Coincident peak EV kW at HC",
}
BINDING_LABELS = {
    "binding_element": "Binding element",
    "binding_index": "Binding index",
    "binding_timestamp": "Binding timestamp",
}
#: Elements shown by name per panel; the rest are summed as "other".
TOP_ELEMENTS = 10
#: A configuration keeps its colour whichever configurations are plotted.
CONFIG_COLORS = {"A": "tab:blue", "B": "tab:orange", "C": "tab:green"}
PDF_COLOR, CDF_COLOR = "tab:blue", "tab:orange"


def _ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distinct values and the share at or below each, starting from 0 so that tied
    values (e.g. many realizations at HC = 0) show as one step."""
    distinct, counts = np.unique(values, return_counts=True)
    shares = np.cumsum(counts) / len(values)
    return np.concatenate(([distinct[0]], distinct)), np.concatenate(([0.0], shares))


def _bins(metric: str, values: np.ndarray) -> np.ndarray:
    """5% grid steps for HC; a shared automatic binning for the EV figures."""
    if metric == "hc_pct":
        return np.arange(-2.5, 103, 5)
    edges = np.histogram_bin_edges(values, bins="auto")
    if len(edges) > 2:
        return edges
    return np.linspace(values.min() - 1, values.max() + 1, 3)  # all values equal


def _paper_width(scenarios: list[str]) -> float:
    """A column of panels per scenario: one fits the paper's column, more its text."""
    return COLUMN_W if len(scenarios) == 1 else TEXT_W


def by_config(own: pd.DataFrame, metric: str, feeder: str, paper: bool) -> plt.Figure:
    configs = sorted(own.config.unique())
    scenarios = sorted(own.scenario.unique())
    fig, axes = plt.subplots(
        len(configs),
        len(scenarios),
        figsize=(
            (_paper_width(scenarios), 2 * len(configs))
            if paper
            else (6 * len(scenarios), 3 * len(configs))
        ),
        squeeze=False,
        sharex="col",
    )
    for col, scenario in enumerate(scenarios):
        bins = _bins(metric, own[own.scenario == scenario][metric].to_numpy(float))
        for row, config in enumerate(configs):
            ax = axes[row, col]
            group = own[(own.config == config) & (own.scenario == scenario)]
            values = group[metric].to_numpy(float)
            if len(values) == 0:
                ax.set_axis_off()
                continue
            weights = np.full(len(values), 1 / len(values))
            ax.hist(values, bins=bins, weights=weights, color=PDF_COLOR, label="PDF")
            cdf_ax = ax.twinx()
            x, y = _ecdf(values)
            cdf_ax.step(x, y, where="post", color=CDF_COLOR, linewidth=2, label="CDF")
            cdf_ax.set_ylim(0, 1.02)
            cdf_ax.set_ylabel("Cumulative share")
            ax.set_ylabel("Share of realizations")
            ax.set_title(
                f"{config}, {scenario}: n = {len(values)}, median "
                f"{np.median(values):,.0f}, censored {int(group.censored.sum())}",
                fontsize="medium",
            )
            if row == len(configs) - 1:
                ax.set_xlabel(LABELS[metric])
    if not paper:  # a paper figure is titled by its caption
        fig.suptitle(f"{LABELS[metric]} — {feeder}", fontsize="large")
    fig.tight_layout()
    return fig


def cdf_overlay(own: pd.DataFrame, metric: str, feeder: str, paper: bool) -> plt.Figure:
    scenarios = sorted(own.scenario.unique())
    figsize = (_paper_width(scenarios), 2.6) if paper else (6 * len(scenarios), 4.5)
    fig, axes = plt.subplots(
        1, len(scenarios), figsize=figsize, squeeze=False, sharey=True
    )
    for ax, scenario in zip(axes[0], scenarios):
        for config in sorted(own.config.unique()):
            values = own[(own.config == config) & (own.scenario == scenario)][metric]
            if values.empty:
                continue
            x, y = _ecdf(values.to_numpy(float))
            ax.step(
                x,
                y,
                where="post",
                color=CONFIG_COLORS[config],
                linewidth=2,
                label=f"{config} (n = {len(values)})",
            )
        ax.set_title(scenario)
        ax.set_xlabel(LABELS[metric])
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0, 0].set_ylabel("Cumulative share of realizations")
    if not paper:  # a paper figure is titled by its caption
        fig.suptitle(f"{LABELS[metric]} — {feeder}", fontsize="large")
    fig.tight_layout()
    return fig


def _bars(group: pd.DataFrame, attribute: str, order: list[str]) -> pd.Series:
    """Share per value, in ``order`` (the index's), or most frequent first with the
    tail beyond :data:`TOP_ELEMENTS` as "other" (elements); censored last."""
    shares = group.set_index("value").share
    censored = shares.pop(aggregation.CENSORED) if aggregation.CENSORED in shares else 0
    if attribute == "binding_index":
        shares = shares.reindex(order, fill_value=0.0)
    elif len(shares) > TOP_ELEMENTS:
        other = shares.iloc[TOP_ELEMENTS:].sum()
        shares = pd.concat([shares.iloc[:TOP_ELEMENTS], pd.Series({"other": other})])
    return pd.concat([shares, pd.Series({aggregation.CENSORED: censored})])


def binding_figure(
    table: pd.DataFrame, attribute: str, feeder: str, paper: bool
) -> plt.Figure:
    """A panel per config and scenario: the share of realizations bound by each value
    of ``attribute`` (one row of :func:`aggregation.binding` per value)."""
    own = table[table.attribute == attribute]
    configs = sorted(own.config.unique())
    scenarios = sorted(own.scenario.unique())
    timestamps = attribute == "binding_timestamp"
    # Every panel lists the indices in one order: most frequent overall first.
    order = (
        own[own.value != aggregation.CENSORED]
        .groupby("value")["count"]
        .sum()
        .sort_values(ascending=False)
        .index.tolist()
    )
    fig, axes = plt.subplots(
        len(configs),
        len(scenarios),
        figsize=(
            (_paper_width(scenarios), (2 if timestamps else 2.4) * len(configs))
            if paper
            else (6 * len(scenarios), (3 if timestamps else 3.5) * len(configs))
        ),
        squeeze=False,
        sharex=True,
    )
    for col, scenario in enumerate(scenarios):
        for row, config in enumerate(configs):
            ax = axes[row, col]
            group = own[(own.config == config) & (own.scenario == scenario)]
            if group.empty:
                ax.set_axis_off()
                continue
            n = int(group["count"].sum())
            censored = int(group[group.value == aggregation.CENSORED]["count"].sum())
            if timestamps:
                bound = group[group.value != aggregation.CENSORED]
                ax.bar(
                    pd.to_datetime(bound.value),
                    bound.share,
                    width=pd.Timedelta("15min"),
                    align="edge",
                    color=PDF_COLOR,
                )
                ax.set_ylabel("Share of realizations")
                ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
                if row == len(configs) - 1:
                    ax.set_xlabel(f"{BINDING_LABELS[attribute]} (start of step)")
            else:
                shares = _bars(group, attribute, order)
                ax.barh(shares.index[::-1], shares.to_numpy()[::-1], color=PDF_COLOR)
                ax.tick_params(axis="y", labelsize="small")
                if row == len(configs) - 1:
                    ax.set_xlabel("Share of realizations")
            ax.grid(alpha=0.3, axis="y" if timestamps else "x")
            # Right-aligned in the paper: long element names push the axes right.
            ax.set_title(
                f"{config}, {scenario}: n = {n}, censored {censored}",
                fontsize="medium",
                loc="right" if paper else "center",
            )
    if timestamps and paper:  # clock times run together at the paper's width
        fig.autofmt_xdate(rotation=45)
    if not paper:  # a paper figure is titled by its caption
        fig.suptitle(f"{BINDING_LABELS[attribute]} — {feeder}", fontsize="large")
    fig.tight_layout()
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--substation", choices=study.SUBSTATIONS, required=True)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--feeder", help="default: the substation's feeder X")
    parser.add_argument("--matplotlib-default", action="store_true")
    args = parser.parse_args(argv)
    args.results = args.results or DEFAULT_RESULTS / args.substation
    args.output = args.output or args.results / "aggregate" / "figures"
    args.feeder = args.feeder or study.SUBJECT_FEEDERS[args.substation]

    hc = aggregation.load(args.results)
    own = hc[hc.feeder == args.feeder]
    if own.empty:
        raise SystemExit(f"no results for feeder {args.feeder}")

    args.output.mkdir(parents=True, exist_ok=True)
    paper = not args.matplotlib_default
    written = []
    with plt.rc_context(PAPER_RC if paper else {}):
        figures = {
            f"{metric}_{name}": draw(own, metric, args.feeder, paper)
            for metric in aggregation.METRICS
            for name, draw in (("by_config", by_config), ("cdf", cdf_overlay))
        }
        binding = aggregation.binding(own)
        for attribute in aggregation.BINDING:
            figures[attribute] = binding_figure(binding, attribute, args.feeder, paper)
        for name, fig in figures.items():
            path = args.output / f"{name}.png"
            fig.savefig(path, dpi=PAPER_DPI if paper else 150)
            plt.close(fig)
            written.append(path.name)
    print(f"wrote {len(written)} figures to {args.output}: {', '.join(written)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
