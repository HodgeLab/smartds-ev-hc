#!/usr/bin/env python3
"""Test the mitigation plan's feasibility.

For configs A and B (C is B's network), loads the network with the plan's
modifications applied in memory (:mod:`smartds_ev_hc.mitigation`), solves the window at
0% EVs against the HC limits and against the emergency limits, and applies the revised
limits to whatever still violates. Writes, to ``--output``:

- ``modifications.csv``: every rating change, per configuration;
- ``remaining_violations.csv``: each element and index still over its normal limit,
  with the revised-limit verdict (``passes``).

The plan is feasible if every remaining violation passes.

    mitigation_feasibility.py --substation p15uhs26_1247 \
        --output results/hc/p15uhs26_1247/mitigation
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from smartds_ev_hc import hosting, mitigation, study


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--substation", choices=study.SUBSTATIONS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    changes, remaining = [], []
    for config in ("A", "B"):
        network = hosting.load_network(
            study.network_case(config, args.substation),
            study.WINDOW,
            modify=mitigation.modify_circuit,
        )
        ev = hosting.zero_ev(network)
        normal, _ = hosting.solve_window(network, ev)
        emergency, _ = hosting.solve_window(network, ev, mitigation.EMERGENCY_CONFIG)
        summary = hosting.summarize_violations(normal)
        verdict = mitigation.revised_limit_check(normal, emergency)
        keys = [*hosting.VIOLATION_KEY, "feeder"]
        table = summary.merge(verdict, on=keys, how="left")

        configs = ["B", "C"] if config == "B" else [config]
        changes += [network.modifications.assign(config=c) for c in configs]
        remaining += [table.assign(config=c) for c in configs]

        mods = network.modifications.groupby("rule").size()
        print(f"\nconfig {'/'.join(configs)}: {mods.to_dict()}")
        if table.empty:
            print("  no violation at 0% EVs")
        else:
            columns = [
                "feeder",
                "element_type",
                "element",
                "kind",
                "worst",
                "steps_over_normal",
                "longest_run",
                "emergency_breach",
                "passes",
            ]
            print(table[columns].to_string(index=False))
            passing = int(table.passes.sum())
            print(f"  {passing} of {len(table)} pass the revised limits")

    args.output.mkdir(parents=True, exist_ok=True)
    changed = pd.concat(changes, ignore_index=True)
    changed.to_csv(args.output / "modifications.csv", index=False)
    pd.concat(remaining, ignore_index=True).to_csv(
        args.output / "remaining_violations.csv", index=False
    )
    print(f"\nwrote {args.output / 'modifications.csv'} and remaining_violations.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
