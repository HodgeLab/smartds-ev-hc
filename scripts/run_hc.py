#!/usr/bin/env python3
"""Run the HC Monte Carlo for one block of realizations.

One invocation is one substation, one configuration, one charging scenario and one
block of realizations. OpenDSS is a process-global singleton, so each Slurm array task 
is its own process: it loads the configuration's network and base setpoints once
(:func:`smartds_ev_hc.hosting.prepare`), then loops over its realizations, drawing each
fleet and sweeping its adoption levels.

Writes three parquet files to ``<output>/<substation>/<scenario>/<config>/``:

- ``hc_r<first>-<last>.parquet``: one row per realization and feeder (HC, what bound
  it, EV figures at HC) -- feeder X in configs A and B, every feeder in C;
- ``curve_r<first>-<last>.parquet``: one row per realization, feeder and adoption level
  (binding counts on the feeder and on the substation, EV figures, and tolerated counts
  by index -- pairs over their normal limit that pass the revised limits -- with the
  most steps any spent over normal);
- ``tolerated_r<first>-<last>.parquet``: every tolerated element-index pair at every
  adoption level (element, index, worst value, steps over normal, longest run).

Output is deterministic: rerunning a task reproduces every file byte for byte. Every
task must use the same ``--seed`` for the configurations to share their EVs.

The realization block is ``--first`` and ``--count``, or ``--block`` (default
``$SLURM_ARRAY_TASK_ID``) times ``--count``.

    run_hc.py --substation p15uhs26_1247 --config B --scenario unmanaged \
        --block 3 --count 10
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

from smartds_ev_hc import ev_fleet, ev_profiles, hosting, study

SCENARIOS = {"unmanaged": ev_profiles.Unmanaged, "tou": ev_profiles.TimeOfUse}
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "results" / "hc"


def realizations(args: argparse.Namespace) -> range:
    """The block of realization ids this task runs."""
    if args.first is not None:
        first = args.first
    else:
        block = (
            args.block
            if args.block is not None
            else os.environ.get("SLURM_ARRAY_TASK_ID")
        )
        if block is None:
            raise SystemExit("give --first, --block, or run as a Slurm array task")
        first = int(block) * args.count
    return range(first, first + args.count)


def write(frame: pd.DataFrame, path: Path, keys: list[str]) -> None:
    """Write ``frame`` sorted by ``keys``, so a rerun gives the same bytes."""
    frame = frame.sort_values(keys, ignore_index=True)
    frame.to_parquet(path, index=False, engine="pyarrow", compression="zstd")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--substation", choices=study.SUBSTATIONS, required=True)
    parser.add_argument("--config", choices=study.CONFIGS, required=True)
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), required=True)
    parser.add_argument("--first", type=int, help="first realization id")
    parser.add_argument(
        "--block", type=int, help="block number (default: the Slurm array task id)"
    )
    parser.add_argument(
        "--count", type=int, required=True, help="realizations per block"
    )
    parser.add_argument("--seed", type=int, default=study.SEED)
    parser.add_argument(
        "--step-pct", type=int, default=5, help="adoption level grid step"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    ids = realizations(args)
    model = ev_fleet.FleetModel(
        travel=ev_fleet.CHTSTravelSampler.from_parquet(),
        vehicles=ev_fleet.SegmentVehicleModel.from_csv(),
        seed=args.seed,
    )
    charging = SCENARIOS[args.scenario]()
    search = hosting.LinearSweep(step_pct=args.step_pct)

    started = time.perf_counter()
    context = hosting.prepare(args.config, args.substation)
    print(
        f"{args.substation} config {args.config}, {args.scenario}: prepared in "
        f"{time.perf_counter() - started:.0f} s; "
        f"{len(context.tolerated_at_zero)} element-index pair(s) tolerated at 0%",
        file=sys.stderr,
    )

    hc, curve, tolerated = [], [], []
    for realization in ids:
        tick = time.perf_counter()
        fleet = ev_fleet.sample_fleet(context.network.customers, realization, model)
        result = hosting.run_realization(context, fleet, charging, search)
        hc.append(result.hc)
        curve.append(result.curve)
        tolerated.append(result.tolerated)
        print(
            f"  realization {realization}: {time.perf_counter() - tick:.0f} s, HC "
            + ", ".join(
                f"{row.feeder.split('--')[-1]} {row.hc_pct}%"
                for row in result.hc.itertuples()
            ),
            file=sys.stderr,
        )

    out = args.output / args.substation / args.scenario / args.config
    out.mkdir(parents=True, exist_ok=True)
    tag = f"r{ids.start:04d}-{ids.stop - 1:04d}"
    write(
        pd.concat(hc, ignore_index=True),
        out / f"hc_{tag}.parquet",
        ["realization", "feeder"],
    )
    write(
        pd.concat(curve, ignore_index=True),
        out / f"curve_{tag}.parquet",
        ["realization", "feeder", "pct"],
    )
    write(
        pd.concat(tolerated, ignore_index=True),
        out / f"tolerated_{tag}.parquet",
        ["realization", "pct", *hosting.VIOLATION_KEY],
    )
    print(
        f"wrote {out}/hc_{tag}.parquet, curve_{tag}.parquet and "
        f"tolerated_{tag}.parquet "
        f"({time.perf_counter() - started:.0f} s)",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
