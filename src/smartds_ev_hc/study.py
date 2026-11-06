"""The study's identity: cases, subject feeders, window and configurations."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from smartds_opendss.config import FeederCase, SubstationCase

REGION, SUBREGION, YEAR = "SFO", "P15U", 2018
SCENARIO = "base_timeseries"
#: The case-study substations, each chosen for one characteristic from the headroom
#: sweep: most bank headroom per residential building, least, highest minimum building
#: headroom, and most residential buildings.
SUBSTATIONS = ("p15uhs2_1247", "p15uhs26_1247", "p15uhs13_1247", "p15uhs28_1247")
#: Each substation's feeder X, whose HC is compared across the configurations: the
#: feeder with the most EV-eligible (center-tap) residential buildings
#: (tests/test_study_substation.py checks the rule against the dataset).
SUBJECT_FEEDERS = {
    "p15uhs2_1247": "p15uhs2_1247--p15udt1111",
    "p15uhs26_1247": "p15uhs26_1247--p15udt24725",
    "p15uhs13_1247": "p15uhs13_1247--p15udt21412",
    "p15uhs28_1247": "p15uhs28_1247--p15udt26177",
}
#: 2018-07-09 12:00 -> 07-10 12:00, 96 steps on the interval-beginning clock.
WINDOW = pd.date_range("2018-07-09 12:00", periods=96, freq="15min")

#: The Monte Carlo's seed. Every configuration and scenario uses it, so realization r
#: draws the same EVs in A, B and C (common random numbers).
SEED = 2026

#: A solves feeder X alone behind its ideal source; B and C solve the whole
#: substation. B puts EVs on X only, C on every feeder.
CONFIGS = ("A", "B", "C")


def smart_ds_root() -> Path:
    root = os.environ.get("SMART_DS_ROOT")
    if root is None:
        raise RuntimeError("set $SMART_DS_ROOT to the SMART-DS dataset")
    return Path(root)


def network_case(
    config: str, substation: str, root: Path | None = None
) -> FeederCase | SubstationCase:
    """The network a configuration solves on ``substation``."""
    if config not in CONFIGS:
        raise ValueError(f"unknown configuration {config!r}; expected one of {CONFIGS}")
    if substation not in SUBSTATIONS:
        raise ValueError(
            f"unknown substation {substation!r}; expected one of {SUBSTATIONS}"
        )
    root = root or smart_ds_root()
    common = dict(
        smart_ds_root=root,
        year=YEAR,
        region=REGION,
        subregion=SUBREGION,
        scenario=SCENARIO,
        substation=substation,
    )
    if config == "A":
        return FeederCase(**common, feeder=SUBJECT_FEEDERS[substation])
    return SubstationCase(**common)
