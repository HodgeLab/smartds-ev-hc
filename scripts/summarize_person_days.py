#!/usr/bin/env python3
"""Distributions of the CHTS person-day pool: daily driver miles, arrival, departure.

Reads ``data/chts_person_days.parquet`` (``build_person_days.py``) and writes, to
``--output``:

- ``distance.png``, ``arrival.png``, ``departure.png``: one figure per variable, its
  probability density (histogram, left axis) and cumulative distribution (right
  axis) over one x axis, with the median marked;
- ``person_day_summary.csv``: mean and percentiles of each variable.

Everything is weighted by ``perwgt``, as the EV travel sampler draws person-days
(``--unweighted`` counts every person-day equally). Times are hours after midnight of
the travel day, which in the CHTS runs 03:00-03:00, so a late arrival sits at the
right-hand end rather than wrapping to the start. Figures are drawn at the paper's
column width in its style (``plot_style``); ``--matplotlib-default`` draws them larger
in matplotlib's default style.

    summarize_person_days.py --output results/person_days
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

from smartds_ev_hc.plot_style import COLUMN_W, PAPER_DPI, PAPER_RC

POOL = Path(__file__).resolve().parents[1] / "data" / "chts_person_days.parquet"

PDF_COLOR, CDF_COLOR = "tab:blue", "tab:orange"
PERCENTILES = [5, 10, 25, 50, 75, 90, 95, 99]
#: Distance bins and plotting range: the long tail beyond is in the summary table.
DISTANCE_BIN_MI, DISTANCE_MAX_MI = 2.5, 150.0
TIME_BIN_H = 0.25


def weighted_quantiles(values: np.ndarray, weights: np.ndarray, q: np.ndarray):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return np.interp(q * cumulative[-1], cumulative, values[order])


def summary(pool: pd.DataFrame, weights: np.ndarray) -> pd.DataFrame:
    rows = {}
    for column in ("distance_mi", "arrival_h", "departure_h"):
        values = pool[column].to_numpy(float)
        quantiles = weighted_quantiles(values, weights, np.array(PERCENTILES) / 100)
        rows[column] = {
            "mean": np.average(values, weights=weights),
            **{f"p{p}": value for p, value in zip(PERCENTILES, quantiles)},
        }
    frame = pd.DataFrame(rows).T
    frame.insert(0, "n", len(pool))
    frame.insert(1, "effective_n", weights.sum() ** 2 / (weights**2).sum())
    return frame


def clock(hours: float) -> str:
    """Hours after midnight of the travel day as a clock time; 24+ is the next day."""
    minutes = int(round(hours * 60)) % (24 * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


#: column -> (output name, x label, histogram bins)
METRICS = {
    "distance_mi": (
        "distance",
        "Daily driver distance (mi)",
        np.arange(0, DISTANCE_MAX_MI + DISTANCE_BIN_MI, DISTANCE_BIN_MI),
    ),
    "arrival_h": (
        "arrival",
        "Last arrival home",
        np.arange(3, 27 + TIME_BIN_H, TIME_BIN_H),
    ),
    "departure_h": (
        "departure",
        "First departure from home",
        np.arange(3, 27 + TIME_BIN_H, TIME_BIN_H),
    ),
}
#: column -> x label in the paper, the symbol the paper uses for the variable
PAPER_LABELS = {
    "distance_mi": "$d$",
    "arrival_h": "$t^{arr}$",
    "departure_h": "$t^{dep}$",
}


def annotations(
    pool: pd.DataFrame, weights: np.ndarray, column: str, median: float
) -> tuple[str, str | None]:
    """The median, and for distance the share of days beyond the plotted range."""
    values = pool[column].to_numpy(float)
    if column != "distance_mi":
        return f"median {clock(median)}", None
    beyond = np.average(values > DISTANCE_MAX_MI, weights=weights)
    return (
        f"median {median:.1f} mi",
        f"{beyond:.1%} of days\nbeyond {DISTANCE_MAX_MI:.0f} mi",
    )


def plot_metric(
    pool: pd.DataFrame,
    weights: np.ndarray,
    column: str,
    median: float,
    title: str,
    paper: bool,
) -> plt.Figure:
    """Density (left axis) and CDF (right axis) of one variable, on one x axis."""
    _, label, bins = METRICS[column]
    values = pool[column].to_numpy(float)
    is_time = column != "distance_mi"
    width = bins[1] - bins[0]

    fig, pdf_ax = plt.subplots(figsize=(COLUMN_W, 2.6) if paper else (9, 5))
    cdf_ax = pdf_ax.twinx()

    density, edges = np.histogram(values, bins=bins, weights=weights)
    density = density / (weights.sum() * width)
    bars = pdf_ax.bar(
        edges[:-1], density, width=width, align="edge", color=PDF_COLOR, label="PDF"
    )
    order = np.argsort(values)
    (line,) = cdf_ax.plot(
        values[order],
        np.cumsum(weights[order]) / weights.sum(),
        color=CDF_COLOR,
        linewidth=2,
        label="CDF",
    )

    pdf_ax.axvline(median, color="black", linewidth=1, linestyle="--")
    # A paper figure leaves its annotations to the caption; main prints them.
    if not paper:
        median_text, beyond_text = annotations(pool, weights, column, median)
        pdf_ax.annotate(
            median_text,
            xy=(median, 1),
            xycoords=("data", "axes fraction"),
            xytext=(4, -4),
            textcoords="offset points",
            va="top",
        )
        if beyond_text:
            pdf_ax.text(0.98, 0.5, beyond_text, transform=pdf_ax.transAxes, ha="right")

    if is_time:
        ticks = np.arange(3, 28, 3)
        pdf_ax.set_xticks(
            ticks,
            [clock(t) for t in ticks],
            rotation=45,
            ha="right",
            rotation_mode="anchor",
        )
        pdf_ax.set_xlim(3, 27)
    else:
        pdf_ax.set_xlim(0, DISTANCE_MAX_MI)
    pdf_ax.set_xlabel(PAPER_LABELS[column] if paper else label)
    unit = "per hour" if is_time else "per mile"
    pdf_ax.set_ylabel(f"Density ({unit})")
    pdf_ax.set_ylim(bottom=0)
    cdf_ax.set_ylabel("Cumulative share")
    cdf_ax.set_ylim(0, 1)
    pdf_ax.legend(handles=[bars, line], loc="center right", bbox_to_anchor=(1, 0.3))
    if not paper:  # a paper figure is titled by its caption
        pdf_ax.set_title(title, fontsize="medium")
    fig.tight_layout()
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--unweighted", action="store_true")
    parser.add_argument("--matplotlib-default", action="store_true")
    args = parser.parse_args(argv)

    pool = pd.read_parquet(args.pool)
    weights = np.ones(len(pool)) if args.unweighted else pool.perwgt.to_numpy(float)
    stats = summary(pool, weights)
    basis = "unweighted" if args.unweighted else "weighted by perwgt"
    title = f"CHTS 2010-2012 weekday driver person-days (N={len(pool):,}, {basis})"

    args.output.mkdir(parents=True, exist_ok=True)
    stats.to_csv(args.output / "person_day_summary.csv", float_format="%.4f")
    paper = not args.matplotlib_default
    written = []
    with plt.rc_context(PAPER_RC if paper else {}):
        for column, (name, _, _) in METRICS.items():
            fig = plot_metric(
                pool, weights, column, stats.loc[column, "p50"], title, paper
            )
            path = args.output / f"{name}.png"
            fig.savefig(path, dpi=PAPER_DPI if paper else 150)
            plt.close(fig)
            written.append(path)

    shown = stats.astype(object)
    for column in shown.columns[2:]:
        shown.loc[["arrival_h", "departure_h"], column] = [
            clock(v) for v in stats.loc[["arrival_h", "departure_h"], column]
        ]
        shown.loc["distance_mi", column] = f"{stats.loc['distance_mi', column]:.1f}"
    print(title)
    print(shown.drop(columns=["n", "effective_n"]).to_string())
    if paper:
        print("\nannotations left off the figures:")
        for column, (name, _, _) in METRICS.items():
            texts = annotations(pool, weights, column, stats.loc[column, "p50"])
            print(
                f"  {name}.png: " + "; ".join(t.replace("\n", " ") for t in texts if t)
            )
    print(
        f"\nwrote {args.output / 'person_day_summary.csv'} and "
        + ", ".join(path.name for path in written)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
