"""Shared fixtures.

The SMART-DS dataset is not in the repository and lives on external storage, so the
suite is split in two: pure-logic tests that run anywhere, and tests marked
``needs_data`` that are skipped automatically when the dataset is not reachable.
Set its location with the ``SMART_DS_ROOT`` environment variable.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
import pytest

# Plots must render with no display attached; tests never open a window.
matplotlib.use("Agg")

from smartds_opendss.config import FeederCase, SubstationCase

#: Stands in when SMART_DS_ROOT is unset: a path that doesn't exist, so ``needs_data``
#: tests skip, and that callers building paths from the root can still use.
UNSET_SMART_DS_ROOT = Path("/SMART_DS_ROOT-is-not-set")


def smart_ds_root() -> Path:
    root = os.environ.get("SMART_DS_ROOT")
    return Path(root) if root else UNSET_SMART_DS_ROOT


def pytest_collection_modifyitems(config, items):
    root = smart_ds_root()
    if root.exists():
        return
    reason = (
        "SMART_DS_ROOT is not set"
        if root == UNSET_SMART_DS_ROOT
        else f"SMART-DS dataset not found at {root}"
    )
    skip = pytest.mark.skip(reason=reason)
    for item in items:
        if "needs_data" in item.keywords:
            item.add_marker(skip)


DEFAULT_SCENARIO = "solar_high_batteries_none_timeseries"


def make_feeder_case(
    substation: str,
    feeder: str,
    scenario: str = DEFAULT_SCENARIO,
    subregion: str = "P31U",
) -> FeederCase:
    """Build a case in SFO."""
    return FeederCase(
        smart_ds_root=smart_ds_root(),
        year=2018,
        region="SFO",
        subregion=subregion,
        scenario=scenario,
        substation=substation,
        feeder=feeder,
    )


def all_scenarios() -> list[str]:
    """Every scenario shipped for SFO/P31U, or [] when the dataset is absent."""
    root = smart_ds_root() / "v1.0" / "2018" / "SFO" / "P31U" / "scenarios"
    return sorted(path.name for path in root.iterdir()) if root.is_dir() else []


#: An all-residential feeder: 1,988 loads, every one a center-tap leg.
REFERENCE_FEEDER = ("p31uhs0_1247", "p31uhs0_1247--p31udt6339")
#: A small feeder carrying both classes, so the res/com split is actually tested.
MIXED_FEEDER = ("p31uhs15_1247", "p31uhs15_1247--p31udt16007")
#: A feeder carrying normally-open tie switches -- `enabled=n` lines, which 51 of 67
#: P30U and 59 of 73 P31U feeders have -- one of which leaves two buses de-energized.
#: The reference feeder above has none. Ships no PV, so it exists only under the base
#: scenario.
OPEN_TIE_SUBREGION = "P30U"
OPEN_TIE_FEEDER = ("p30uhs10_1247", "p30uhs10_1247--p30udt7863")


@pytest.fixture(scope="session")
def reference_case() -> FeederCase:
    """The feeder the acceptance tests are written against."""
    return make_feeder_case(*REFERENCE_FEEDER)


def make_substation_case(
    substation: str, scenario: str = DEFAULT_SCENARIO, subregion: str = "P31U"
) -> SubstationCase:
    """Build a substation case in SFO."""
    return SubstationCase(
        smart_ds_root=smart_ds_root(),
        year=2018,
        region="SFO",
        subregion=subregion,
        scenario=scenario,
        substation=substation,
    )


#: The substation serving the reference feeder, and three others.
REFERENCE_SUBSTATION = REFERENCE_FEEDER[0]


@pytest.fixture(scope="session")
def reference_substation() -> SubstationCase:
    return make_substation_case(REFERENCE_SUBSTATION)
