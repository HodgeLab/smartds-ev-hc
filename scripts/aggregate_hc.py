#!/usr/bin/env python3
"""Aggregate the HC Monte Carlo's per-task outputs.

Reads every ``<results>/<scenario>/<config>/hc_*.parquet`` written by ``run_hc.py`` for
one substation (``--results`` defaults to ``results/hc/<substation>``) and writes, to
``--output`` (default ``<results>/aggregate``):

- ``realizations.csv``: realizations per config and scenario, and any missing ids;
- ``groups.csv``: per config, scenario and feeder, realizations, censored at 100%,
  bound by a substation index, and non-monotone;
- ``distributions.csv``: HC and EV kW at HC -- mean, standard deviation, 5/10/50/90th
  percentiles;
- ``binding.csv``: per config, scenario and feeder, how many realizations each binding
  element, index and timestamp bound, and their share (censored ones as
  ``(censored)``);
- ``paired_differences.csv`` and ``paired_summary.csv``: A−B and B−C on feeder X,
  matched by realization id, with standard errors;

    aggregate_hc.py --substation p15uhs26_1247
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from smartds_ev_hc import aggregation, study

DEFAULT_RESULTS = Path(__file__).resolve().parents[1] / "results" / "hc"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--substation", choices=study.SUBSTATIONS, required=True)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=study.SEED)
    args = parser.parse_args(argv)
    args.results = args.results or DEFAULT_RESULTS / args.substation
    args.output = args.output or args.results / "aggregate"
    feeder = study.SUBJECT_FEEDERS[args.substation]

    hc = aggregation.load(args.results)
    differences = aggregation.paired_differences(hc, feeder)
    tables = {
        "realizations": aggregation.missing_realizations(hc),
        "groups": aggregation.groups(hc),
        "distributions": aggregation.distributions(
            hc,
        ),
        "binding": aggregation.binding(hc),
        "paired_differences": differences,
        "paired_summary": aggregation.paired_summary(differences),
    }

    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.output / f"{name}.csv", index=False)

    print(tables["realizations"].to_string(index=False))
    print()
    print(tables["groups"].to_string(index=False))
    headline = tables["distributions"]
    headline = headline[
        headline.metric.isin(["hc_pct", "coincident_peak_kw"])
        & headline.statistic.isin(["mean", "p10", "p50"])
    ]
    print()
    print(headline.round(2).to_string(index=False))
    binding = tables["binding"]
    binding = binding[binding.attribute == "binding_index"].drop(columns="attribute")
    print()
    print(binding.round(3).to_string(index=False))
    if not differences.empty:
        print()
        print(tables["paired_summary"].round(3).to_string(index=False))
    print(f"\nwrote {len(tables)} tables to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
