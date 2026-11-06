#!/usr/bin/env python3
"""Pre-existing violations at 0% EVs, per configuration.

Solves the window with every EV load at 0 kW in config A (feeder X alone) and B (the
whole substation). C is the same network as B with the same zero EV load, so it takes
B's baseline. Writes, to ``--output``:

- ``baseline_violations.csv``: one row per configuration, element and index that
  violates at 0% -- excluded from that configuration's HC test for that index
  (exclusion rule 1), with when, how often and how badly;
- ``baseline_taps.csv``: each regulator's tap at every step, per configuration.

    baseline_violations.py --substation p15uhs26_1247 \
        --output results/hc/p15uhs26_1247/baseline
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from smartds_ev_hc import hosting, study


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--substation", choices=study.SUBSTATIONS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    summaries, taps = [], []
    for config in ("A", "B"):
        network = hosting.load_network(
            study.network_case(config, args.substation), study.WINDOW
        )
        found, tap_log = hosting.solve_window(network, hosting.zero_ev(network))
        summary = hosting.summarize_violations(found)
        configs = ["B", "C"] if config == "B" else [config]
        summaries += [summary.assign(config=c) for c in configs]
        if not tap_log.empty:  # config A has no regulators
            taps += [tap_log.assign(config=c) for c in configs]
        label = "/".join(configs)
        print(f"\nconfig {label}: {len(summary)} element-index pairs violate at 0%")
        if not summary.empty:
            by = ["category", "feeder", "element_type", "kind"]
            print(summary.groupby(by).size().to_string())

    table = pd.concat(summaries, ignore_index=True)
    table = table[["config", *table.columns.drop("config")]]
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / "baseline_violations.csv", index=False)
    tap_table = pd.concat(taps, ignore_index=True)
    tap_table.to_csv(args.output / "baseline_taps.csv", index=False)
    print(f"\nwrote {args.output / 'baseline_violations.csv'} and baseline_taps.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
