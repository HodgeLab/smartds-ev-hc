#!/usr/bin/env python3
"""Build the CHTS weekday driver person-day pool the EV travel sampler draws from.

One row per weekday person-day with driver trips in a household vehicle, giving

arrival_h     arrival home after the day's last driver trip, which must end at home
departure_h   departure from home on the day's first driver trip leaving home (the
              stand-in for next morning's departure)
distance_mi   the day's total driver miles in household vehicles
perwgt        the CHTS final person weight; the sampler draws person-days in proportion
              to it, which removes the survey's sampling bias

Times are hours after midnight of the travel day. The CHTS day runs 03:00-03:00, so a
clock time before 03:00 is the next morning and reads as 24-27.

Sources (TSDC cleansed CHTS 2010-2012, data dictionary revised 2016-12-07):

- ``survey_place``: trips (``mode``, ``vehno``, ``trip_distance_miles``,
  ``tripdistanceflag``) and ``perwgt``. Its ``arr_time``/``dep_time`` are truncated to
  the hour in the public file, so times come from ``survey_activity`` instead.
- ``survey_activity``: minute-resolution times and ``purpose``; a place is home when
  any activity there has ``purpose`` 1-8. A place's arrival is its earliest activity
  start, its departure its latest activity end. These agree with the hour the trip
  records for 97.9% of the pool's arrivals and 92.5% of its departures; elsewhere the
  activity time is about an hour off (late arrivals, early departures) and is kept as
  is. ``arrival_offset_h`` / ``departure_offset_h`` record the
  difference, and the run reports it.
- ``survey_households``: ``dow``, 1 = Monday ... 7 = Sunday; weekdays are 1-5.

Driver trips are ``mode`` 5 in a household vehicle, ``vehno`` 1-8 (97 is a
non-household vehicle). A person-day with any driver trip of unknown distance
(``tripdistanceflag`` = 1) is dropped whole. Every exclusion is counted and printed.

The output holds survey-derived records, so it is written outside version control
(``data/chts_person_days.parquet`` is gitignored).

    build_person_days.py --chts <path to the CHTS dataset>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT = Path(__file__).resolve().parents[1] / "data" / "chts_person_days.parquet"
DRIVER_MODE = 5
HOUSEHOLD_VEHICLES = (1, 8)
HOME_PURPOSES = (1, 8)
WEEKDAYS = (1, 5)
DAY_START_H = 3.0
_KEY = ["sampno", "perno", "plano"]
_PERSON = ["sampno", "perno"]


def clock_hours(times: pd.Series) -> pd.Series:
    """``"HH:MM:SS"`` as hours after midnight of the travel day (03:00-03:00)."""
    parts = times.str.split(":", expand=True).astype(float)
    hours = parts[0] + parts[1] / 60 + parts[2] / 3600
    return hours.where(hours >= DAY_START_H, hours + 24)


def load(chts: Path) -> pd.DataFrame:
    """Every place, with its trip, its activity times and home flag, and ``dow``."""
    survey = chts / "full_survey_data"
    place = pd.read_csv(
        survey / "survey_place.csv",
        low_memory=False,
        usecols=[
            *_KEY,
            "tripno",
            "vehno",
            "mode",
            "arr_time",
            "dep_time",
            "trip_distance_miles",
            "tripdistanceflag",
            "perwgt",
        ],
    )
    # Regression assertions on the dataset.
    with_vehicle = place.loc[place.vehno.notna(), "mode"]
    assert set(with_vehicle.dropna().unique()) <= {5, 6, 7, 8, 10}, "vehno on new modes"

    activity = pd.read_csv(
        survey / "survey_activity.csv",
        low_memory=False,
        usecols=[*_KEY, "arr_time", "dep_time", "purpose"],
    )
    activity["arr_h"] = clock_hours(activity.arr_time)
    activity["dep_h"] = clock_hours(activity.dep_time)
    at_place = activity.groupby(_KEY).agg(
        arr_h=("arr_h", "min"),
        dep_h=("dep_h", "max"),
        home=("purpose", lambda p: bool(p.between(*HOME_PURPOSES).any())),
    )
    households = pd.read_csv(
        survey / "survey_households.csv", low_memory=False, usecols=["sampno", "dow"]
    )
    # The place's own hour-truncated times, to check the activity times against.
    place["place_arr_hour"] = clock_hours(place.arr_time)
    place["place_dep_hour"] = clock_hours(place.dep_time)
    places = place.drop(columns=["arr_time", "dep_time"]).join(at_place, on=_KEY)
    places = places.merge(households, on="sampno")
    return places.sort_values(_KEY, ignore_index=True)


def person_days(places: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """The pool, and how many person-days each rule removed."""
    counts: dict[str, int] = {}
    persons = places.groupby(_PERSON)
    places = places.assign(
        prev_home=persons.home.shift(1),
        prev_dep_h=persons.dep_h.shift(1),
        prev_place_dep_hour=persons.place_dep_hour.shift(1),
    )
    counts["person-days in the survey"] = persons.ngroups

    weekday = places[places.dow.between(*WEEKDAYS)]
    counts["weekend person-days"] = (
        counts["person-days in the survey"]
        - weekday[_PERSON].drop_duplicates().shape[0]
    )

    driving = weekday[
        (weekday["mode"] == DRIVER_MODE) & weekday.vehno.between(*HOUSEHOLD_VEHICLES)
    ]
    n_driving = driving[_PERSON].drop_duplicates().shape[0]
    counts["weekday person-days without driver trips"] = (
        weekday[_PERSON].drop_duplicates().shape[0] - n_driving
    )

    flagged = driving.loc[driving.tripdistanceflag == 1, _PERSON].drop_duplicates()
    counts["with a driver trip of unknown distance"] = len(flagged)
    driving = driving.merge(flagged, on=_PERSON, how="left", indicator=True)
    driving = driving[driving._merge == "left_only"].drop(columns="_merge")

    by_person = driving.groupby(_PERSON)
    last = by_person.tail(1).set_index(_PERSON)
    first_from_home = driving[driving.prev_home == True].groupby(_PERSON).head(1)
    first_from_home = first_from_home.set_index(_PERSON)

    ends_home = last.home == True
    counts["last driver trip does not end at home"] = int((~ends_home).sum())
    has_departure = last.index.isin(first_from_home.index)
    counts["no driver trip leaves home"] = int((ends_home & ~has_departure).sum())

    keep = last.index[ends_home & has_departure]
    pool = pd.DataFrame(
        {
            "arrival_h": last.loc[keep, "arr_h"],
            "departure_h": first_from_home.loc[keep, "prev_dep_h"],
            "distance_mi": by_person.trip_distance_miles.sum().loc[keep],
            "perwgt": last.loc[keep, "perwgt"],
            # Activity time less the place's own (hour-truncated) time: in [0, 1)
            # when the two agree.
            "arrival_offset_h": last.loc[keep, "arr_h"]
            - last.loc[keep, "place_arr_hour"],
            "departure_offset_h": first_from_home.loc[keep, "prev_dep_h"]
            - first_from_home.loc[keep, "prev_place_dep_hour"],
        }
    )
    missing = pool[["arrival_h", "departure_h", "perwgt"]].isna().any(axis=1)
    counts["missing a time or weight"] = int(missing.sum())
    pool = pool[~missing]
    counts["person-days in the pool"] = len(pool)
    return pool.reset_index(), counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--chts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)

    pool, counts = person_days(load(args.chts))
    for label, count in counts.items():
        print(f"{label:45s} {count:8,d}")
    for column in ("arrival_offset_h", "departure_offset_h"):
        offset = pool[column]
        outside = offset[(offset < 0) | (offset >= 1)]
        print(
            f"{column} outside its place hour: {len(outside):,d} "
            f"({len(outside) / len(pool):.1%}); quartiles of those "
            f"{outside.quantile([0.25, 0.5, 0.75]).round(2).tolist()} h"
        )
    weights = pool.perwgt
    print(
        f"perwgt: effective n {weights.sum() ** 2 / (weights ** 2).sum():,.0f}; "
        f"weighted mean {np.average(pool.distance_mi, weights=weights):.1f} mi/day"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pool.to_parquet(args.output, index=False)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
