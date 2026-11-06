"""Seeded sampling of every customer's EV, and which customers have one.

Pure numpy and pandas; no engine. One realization draws, for every eligible customer
(see :func:`smartds_ev_hc.ev_loads.eligible_customers`):

- a charger level (L2 with probability ``l2_share``), the leg an L1 charger uses, and a
  vehicle segment with its ``kwh_per_mile`` and ``recharge_kwh_cap``;
- for each sampled day, a person-day (drawn whether or not the EV plugs in: its
  morning departure ends the previous evening's session), and whether the EV plugs
  in that evening (Bernoulli ``plug_in_probability``). If it does, a session: arrival,
  departure, the day's driver miles, days since the last charge, and the energy
  requested;
- two nested allocation orders: ``feeder_rank`` within its own feeder (configs A and
  B) and ``substation_rank`` across the substation (config C). See
  :func:`ev_customers`.

**Common random numbers.** Every draw comes from a stream keyed by
``(seed, realization, customer_id)`` -- the arrival days each by their own date -- never
by a customer's position in the registry. A customer's EV is therefore identical
whether the fleet is drawn over feeder X's registry or the whole substation's, so it
is identical in A, B and C. Permutations are keyed by their scope (a feeder, or the
substation) and drawn over customer ids in sorted order, so feeder X's order is the
same in A and B however the registry is filtered.

BEVs only, one per eligible building; weekday behaviour for every sampled day,
which defaults to 2018-07-08, -09 and -10; a session's energy is
:class:`GeometricAccumulatedEnergy`, where the arrival day's own miles are the first of
the *d* days and *d* is drawn independently for each session; no charging efficiency,
since EPA consumption is wall energy.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

#: The path to in-repo data
_DATA = Path(__file__).resolve().parents[2] / "data"
#: The segment table ``scripts/representative_values.py``.
SEGMENTS_FILE = _DATA / "ev_segments.csv"
#: The (gitignored) CHTS person-day pool written by ``scripts/build_person_days.py``.
PERSON_DAYS_FILE = _DATA / "chts_person_days.parquet"

#: Arrival days sampled for the 2018-07-09 12:00 -> 07-10 12:00 window.
DEFAULT_DAYS = (date(2018, 7, 8), date(2018, 7, 9), date(2018, 7, 10))

#: Stream domains, so no two kinds of draw can share a seed.
_ATTRIBUTES, _DAY, _FEEDER_ORDER, _SUBSTATION_ORDER = range(4)

#: The fields in each charging session, as produced by ``sample_fleet``
_SESSION_COLUMNS = [
    "customer_id",
    "day",
    "arrival",
    "departure",
    "departure_from_next_day",
    "distance_mi",
    "days_since_charge",
    "session_miles",
    "energy_kwh",
    "energy_capped",
]


class TravelSampler(Protocol):
    """Where a day's driving comes from."""

    def person_days(self, rng: np.random.Generator, n: int) -> pd.DataFrame:
        """``n`` person-days: ``arrival_h`` (last arrival home, hours after midnight of
        the travel day), ``departure_h`` (first departure from home, the stand-in for
        next morning's) and ``distance_mi`` (the day's driver miles)."""
        ...

    def distances(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """``n`` daily driver distances from the same pool, in miles."""
        ...


@dataclass(frozen=True)
class CHTSTravelSampler:
    """Whole weekday driver person-days from the 2010-2012 CHTS, with replacement.

    ``pool`` is the table from ``scripts/build_person_days.py``: ``arrival_h``,
    ``departure_h``, ``distance_mi`` and ``perwgt``. Person-days are drawn in
    proportion to ``perwgt``, the survey's final person weight, which removes its
    sampling bias; ``weighted=False`` draws them uniformly. ``distances`` draws from the
    same pool and weights.
    """

    pool: pd.DataFrame
    weighted: bool = True

    def __post_init__(self) -> None:
        # Ensure all columns are present in the pool
        missing = {"arrival_h", "departure_h", "distance_mi", "perwgt"} - set(self.pool)
        if missing:
            raise KeyError(f"person-day pool lacks {sorted(missing)}")
        weights = (
            self.pool.perwgt.to_numpy(float)
            if self.weighted
            else np.ones(len(self.pool))
        )
        if not (weights > 0).all():
            raise ValueError("every person-day needs a positive weight")
        # Inverse-CDF draws
        object.__setattr__(self, "_cdf", np.cumsum(weights) / weights.sum())

    @classmethod
    def from_parquet(
        cls, path: Path | None = None, weighted: bool = True
    ) -> CHTSTravelSampler:
        return cls(pd.read_parquet(path or PERSON_DAYS_FILE), weighted=weighted)

    def _rows(self, rng: np.random.Generator, n: int) -> np.ndarray:
        # The last CDF value can fall a hair short of 1.0 in floating point.
        return np.minimum(np.searchsorted(self._cdf, rng.random(n)), len(self._cdf) - 1)

    def person_days(self, rng: np.random.Generator, n: int) -> pd.DataFrame:
        rows = self.pool.iloc[self._rows(rng, n)]
        return rows[["arrival_h", "departure_h", "distance_mi"]].reset_index(drop=True)

    def distances(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return self.pool.distance_mi.to_numpy()[self._rows(rng, n)]


@dataclass(frozen=True)
class SessionEnergy:
    days_since_charge: int
    session_miles: float
    energy_kwh: float
    energy_capped: bool


class EnergyModel(Protocol):
    """A session's requested energy."""

    def session(
        self,
        rng: np.random.Generator,
        own_miles: float,
        kwh_per_mile: float,
        recharge_kwh_cap: float,
        plug_in_probability: float,
        travel: TravelSampler,
    ) -> SessionEnergy: ...


@dataclass(frozen=True)
class GeometricAccumulatedEnergy:
    """Energy expended since the last charge, over *d* ~ Geometric(p) days.

    P(d) = p (1 - p)^(d - 1) on {1, 2, ...}: the EV last charged *d* days ago, as it
    would if it plugged in each day with probability p. The miles are the arrival day's
    own, plus *d* - 1 independent days from the travel pool, each zero with probability
    ``zero_day_share`` (the share of days for which the distance driven is 0). The
    energy is miles × ``kwh_per_mile``, capped at ``recharge_kwh_cap``.
    """

    zero_day_share: float = 0.0

    def __post_init__(self) -> None:
        if not 0 <= self.zero_day_share < 1:
            raise ValueError(
                f"zero_day_share must be in [0, 1), got {self.zero_day_share}"
            )

    def session(
        self,
        rng: np.random.Generator,
        own_miles: float,
        kwh_per_mile: float,
        recharge_kwh_cap: float,
        plug_in_probability: float,
        travel: TravelSampler,
    ) -> SessionEnergy:
        days = int(rng.geometric(plug_in_probability))
        earlier = travel.distances(rng, days - 1)
        if self.zero_day_share:
            earlier = np.where(rng.random(days - 1) < self.zero_day_share, 0.0, earlier)
        miles = own_miles + float(np.sum(earlier))
        energy = miles * kwh_per_mile
        return SessionEnergy(
            days_since_charge=days,
            session_miles=miles,
            energy_kwh=min(energy, recharge_kwh_cap),
            energy_capped=energy > recharge_kwh_cap,
        )


@dataclass(frozen=True)
class SegmentVehicleModel:
    """One representative vehicle per segment, drawn by sales share.

    ``table`` is indexed by segment with columns ``share``, ``kwh_per_mile`` and
    ``recharge_kwh_cap``. ``recharge_kwh_cap`` is the wall energy to recharge from
    empty, the session-energy cap -- not nameplate pack capacity.
    """

    table: pd.DataFrame

    def __post_init__(self) -> None:
        # Verify columns
        required = {"share", "kwh_per_mile", "recharge_kwh_cap"}
        missing = required - set(self.table.columns)
        if missing:
            raise KeyError(f"vehicle table lacks {sorted(missing)}")
        total = self.table.share.sum()
        if not np.isclose(total, 1.0, atol=1e-3):
            raise ValueError(f"segment shares sum to {total}, not 1")

    @classmethod
    def from_csv(cls, path: Path | None = None) -> SegmentVehicleModel:
        """From ``data/ev_segments.csv``, as ``scripts/representative_values.py``
        writes it: ``segment, share, kwh_per_mile, recharge_kwh_cap``."""
        frame = pd.read_csv(path or SEGMENTS_FILE)
        columns = ["share", "kwh_per_mile", "recharge_kwh_cap"]
        return cls(frame.set_index("segment")[columns])

    def draw(self, rng: np.random.Generator) -> tuple[str, float, float]:
        shares = self.table.share.to_numpy()
        row = self.table.iloc[rng.choice(len(shares), p=shares / shares.sum())]
        return str(row.name), float(row.kwh_per_mile), float(row.recharge_kwh_cap)


@dataclass(frozen=True)
class FleetModel:
    """Everything a realization is drawn from."""

    travel: TravelSampler
    vehicles: SegmentVehicleModel
    seed: int
    energy: EnergyModel = field(default_factory=GeometricAccumulatedEnergy)
    plug_in_probability: float = 0.7
    #: Charger mix: a sensitivity parameter, not a constant.
    l2_share: float = 0.8
    l1_kw: float = 3.3
    l2_kw: float = 7.2
    days: tuple[date, ...] = DEFAULT_DAYS


@dataclass(frozen=True)
class Fleet:
    """One realization's EVs.

    ``evs`` is indexed by ``customer_id``: ``feeder``, ``feeder_rank``,
    ``substation_rank``, ``charger_level``, ``leg``, ``charger_kw``, ``segment``,
    ``kwh_per_mile``, ``recharge_kwh_cap``. Every eligible customer has a row; which of
    them actually has an EV at an adoption level is :func:`ev_customers`' answer.

    ``sessions`` has one row per customer and sampled day on which the EV plugs in:
    ``customer_id, day, arrival, departure, departure_from_next_day, distance_mi,
    days_since_charge, session_miles, energy_kwh, energy_capped``. Arrival, miles and
    energy come from the session day's person-day. ``departure`` is the next morning's:
    the next sampled day's own drawn first departure from home, which keeps that day's
    departure and arrival together and means one EV's sessions never overlap. On the
    last sampled day, with no next day drawn, it is the same-day proxy
    (``departure_from_next_day`` False).
    """

    realization: int
    evs: pd.DataFrame
    sessions: pd.DataFrame


def _key(name: str) -> list[int]:
    """A stable 128-bit key for a name. Python's ``hash`` is salted per process."""
    digest = hashlib.sha256(name.encode()).digest()[:16]
    return np.frombuffer(digest, dtype="<u4").tolist()


def _rng(seed: int, realization: int, domain: int, *key: int) -> np.random.Generator:
    """Custom random number generator, keyed by ``seed``, ``realization``, ``domain``
    (one of _ATTRIBUTES, _DAY, _FEEDER_ORDER, _SUBSTATION_ORDER), and ``*key`` (the
    unique list of integers produced by :func:`_key()`). Ensures independent draws."""
    sequence = np.random.SeedSequence([seed, realization, domain, *key])
    return np.random.default_rng(sequence)


def sample_fleet(customers: pd.DataFrame, realization: int, model: FleetModel) -> Fleet:
    """Draw one realization for ``customers`` (columns ``customer_id``, ``feeder``)."""
    if not customers.customer_id.is_unique:
        raise ValueError("customer ids must be unique")
    ordered = customers.sort_values("customer_id")

    evs, sessions = [], []
    for customer, feeder in zip(ordered.customer_id, ordered.feeder):
        key = _key(customer)
        rng = _rng(model.seed, realization, _ATTRIBUTES, *key)
        level = "L2" if rng.random() < model.l2_share else "L1"
        leg = int(rng.integers(1, 3))
        segment, kwh_per_mile, cap = model.vehicles.draw(rng)
        evs.append(
            {
                "customer_id": customer,
                "feeder": feeder,
                "charger_level": level,
                "leg": leg,
                "charger_kw": model.l2_kw if level == "L2" else model.l1_kw,
                "segment": segment,
                "kwh_per_mile": kwh_per_mile,
                "recharge_kwh_cap": cap,
            }
        )
        # Every sampled day draws its person-day, plugged in or not: the car still
        # leaves home that morning, which ends the previous evening's session.
        days = []
        for day in model.days:
            rng = _rng(model.seed, realization, _DAY, *key, day.toordinal())
            trip = model.travel.person_days(rng, 1).iloc[0]
            plugs_in = rng.random() < model.plug_in_probability
            days.append((day, rng, trip, plugs_in))
        for index, (day, rng, trip, plugs_in) in enumerate(days):
            if not plugs_in:
                continue
            energy = model.energy.session(
                rng,
                float(trip.distance_mi),
                kwh_per_mile,
                cap,
                model.plug_in_probability,
                model.travel,
            )
            midnight = pd.Timestamp(day)
            following = days[index + 1] if index + 1 < len(days) else None
            from_next_day = following is not None and following[0] == day + timedelta(
                days=1
            )
            departure_h = (following[2] if from_next_day else trip).departure_h
            sessions.append(
                {
                    "customer_id": customer,
                    "day": midnight,
                    "arrival": midnight + pd.to_timedelta(trip.arrival_h, unit="h"),
                    "departure": midnight
                    + pd.Timedelta(days=1)
                    + pd.to_timedelta(departure_h, unit="h"),
                    "departure_from_next_day": from_next_day,
                    "distance_mi": float(trip.distance_mi),
                    "days_since_charge": energy.days_since_charge,
                    "session_miles": energy.session_miles,
                    "energy_kwh": energy.energy_kwh,
                    "energy_capped": energy.energy_capped,
                }
            )

    frame = pd.DataFrame(evs).set_index("customer_id")
    frame.insert(1, "feeder_rank", _feeder_ranks(frame, model.seed, realization))
    frame.insert(
        2,
        "substation_rank",
        _ranks(frame.index, _rng(model.seed, realization, _SUBSTATION_ORDER)),
    )
    return Fleet(
        realization=realization,
        evs=frame,
        sessions=pd.DataFrame(sessions, columns=_SESSION_COLUMNS),
    )


def _ranks(ids: pd.Index, rng: np.random.Generator) -> pd.Series:
    """A random order of ``ids`` (taken sorted) as ranks 0, 1, ... Adoption level p
    defines the number of customers with an EV, k. Sorting by rank allows drawing
    customers such that a customer with an EV at adoption level p also has an EV at
    adoption level p + Δp."""
    ordered = ids.sort_values()
    return pd.Series(rng.permutation(len(ordered)), index=ordered).reindex(ids)


def _feeder_ranks(evs: pd.DataFrame, seed: int, realization: int) -> pd.Series:
    parts = [
        _ranks(group.index, _rng(seed, realization, _FEEDER_ORDER, *_key(feeder)))
        for feeder, group in evs.groupby("feeder")
    ]
    return pd.concat(parts).reindex(evs.index)


def ev_count(adoption_level: int, n_customers: int) -> int:
    """k(p) = round(p × N), half up. Python's ``round`` rounds half to even."""
    if not 0 <= adoption_level <= 100 or int(adoption_level) != adoption_level:
        raise ValueError(
            f"adoption_level must be a whole percentage 0-100, got {adoption_level}"
        )
    return (int(adoption_level) * n_customers + 50) // 100


def ev_customers(fleet: Fleet, adoption_level: int, feeder: str | None) -> pd.Index:
    """The customers with an EV at ``adoption_level``.

    With ``feeder`` (configs A and B): the first k(p) of that feeder's own customers by
    ``feeder_rank``, k counted over that feeder. With ``None`` (config C): the first
    k(p) of the substation's by ``substation_rank``, k counted over the substation.
    Nested by construction: a higher adoption level keeps every EV a lower one had.
    """
    if feeder is None:
        pool, rank = fleet.evs, "substation_rank"
    else:
        pool, rank = fleet.evs[fleet.evs.feeder == feeder], "feeder_rank"
        if pool.empty:
            raise KeyError(f"no customers on feeder {feeder!r}")
    return pool[rank].sort_values().index[: ev_count(adoption_level, len(pool))]
