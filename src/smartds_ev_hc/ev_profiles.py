"""Charging sessions -> per-customer kW on the 15-minute clock.

Pure numpy and pandas; no engine. Each session charges at its charger's rated power
from the first moment its strategy allows, until the requested energy is delivered or
the allowed time runs out:

- :class:`Unmanaged`: allowed from arrival to departure.
- :class:`TimeOfUse`: PG&E EV2-A. Allowed only inside the off-peak window,
  ``window_open``-``window_close`` (00:00-15:00) every day, within arrival-departure:
  a car plugged in at midnight starts exactly at 00:00 (no stagger), stops at 15:00,
  and resumes at the next 00:00 if still plugged in and short of energy.

A session is simulated from its own arrival, not from the window's start, and only
then cut to the window. A car still charging at the window's first step therefore
enters in the right state, and the energy accounting covers the whole session.

kW are averaged over each interval: a 15-minute step starting at ``t`` is ``[t, t +
15 min)``, the interval-beginning clock the base library uses, and its kW is the
energy delivered in it over 0.25 h. kvar follows from the charger power factor in
:func:`smartds_ev_hc.ev_loads.ev_setpoints`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from typing import Protocol

import numpy as np
import pandas as pd

from smartds_ev_hc.ev_fleet import Fleet

#: Simulation step and the base library's profile resolution.
STEP = pd.Timedelta(minutes=15)
#: Energy shortfall below which a session counts as fully delivered.
_TOLERANCE_KWH = 1e-9

_HOUR = pd.Timedelta(hours=1)

#: Fields in the ``sessions`` table, as constructed by :func:`charging_profiles`
_SESSION_COLUMNS = [
    "customer_id",
    "day",
    "arrival",
    "departure",
    "charger_kw",
    "requested_kwh",
    "delivered_kwh",
    "truncated",
    "charge_start",
    "charge_end",
    "window_kwh",
    "charging_at_window_start",
    "charging_at_window_end",
]


class ChargingStrategy(Protocol):
    def allowed(
        self, arrival: pd.Timestamp, departure: pd.Timestamp
    ) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        """The intervals in which a car plugged in over ``[arrival, departure)`` may
        charge, in time order and not overlapping."""
        ...


@dataclass(frozen=True)
class Unmanaged:
    """Charge from arrival until the energy is delivered or the car departs."""

    name = "unmanaged"

    def allowed(self, arrival, departure):
        return [(arrival, departure)] if departure > arrival else []


@dataclass(frozen=True)
class TimeOfUse:
    """Charge only in the off-peak window, every day (PG&E EV2-A)."""

    window_open: time = time(0, 0)
    window_close: time = time(15, 0)
    name = "tou"

    def __post_init__(self) -> None:
        if self.window_close <= self.window_open:
            raise ValueError("the off-peak window must open before it closes")

    def allowed(self, arrival, departure):
        intervals = []
        day = arrival.normalize() - pd.Timedelta(days=1)
        while day < departure:
            start = max(arrival, day + _clock(self.window_open))
            end = min(departure, day + _clock(self.window_close))
            if end > start:
                intervals.append((start, end))
            day += pd.Timedelta(days=1)
        return intervals


def _clock(moment: time) -> pd.Timedelta:
    return pd.Timedelta(hours=moment.hour, minutes=moment.minute)


@dataclass(frozen=True)
class ChargingProfiles:
    """kW per customer over a window, and what each session received.

    ``kw`` is indexed by the window's timestamps with one column per customer that was
    asked for, zero where nothing charges. ``sessions`` has one row per session of
    those customers: ``customer_id, day, arrival, departure, charger_kw,
    requested_kwh, delivered_kwh, truncated`` (departure, or the TOU window, cut the
    session short), ``charge_start``, ``charge_end`` (NaT if nothing was delivered),
    ``window_kwh`` (delivered inside the window), ``charging_at_window_start`` and
    ``charging_at_window_end``.
    """

    kw: pd.DataFrame
    sessions: pd.DataFrame

    def summary(self) -> dict[str, float]:
        """Counts for the run report."""
        sessions = self.sessions
        return {
            "sessions": len(sessions),
            "truncated": int(sessions.truncated.sum()),
            "truncated_kwh": float(
                (sessions.requested_kwh - sessions.delivered_kwh).sum()
            ),
            "charging_at_window_start": int(sessions.charging_at_window_start.sum()),
            "charging_at_window_end": int(sessions.charging_at_window_end.sum()),
        }


def charging_profiles(
    fleet: Fleet,
    customers: pd.Index,
    timestamps: pd.DatetimeIndex,
    strategy: ChargingStrategy,
) -> ChargingProfiles:
    """kW over ``timestamps`` for ``customers``, those with an EV (``ev_customers``).

    ``timestamps`` are consecutive 15-minute interval beginnings.
    """
    steps = np.diff(timestamps.to_numpy())
    if not (steps == STEP.to_timedelta64()).all():
        raise ValueError("timestamps must be consecutive 15-minute steps")
    unknown = customers.difference(fleet.evs.index)
    if len(unknown):
        raise KeyError(
            f"{len(unknown)} customer(s) are not in the fleet: {list(unknown[:5])}"
        )

    window_start = timestamps[0]
    # Interval edges, in hours from the window's start.
    edges = np.arange(len(timestamps) + 1) * (STEP / _HOUR)
    kw = np.zeros((len(timestamps), len(customers)))
    column = {customer: i for i, customer in enumerate(customers)}

    rows = []
    chosen = fleet.sessions[fleet.sessions.customer_id.isin(customers)]
    charger_kw = fleet.evs.charger_kw
    for session in chosen.itertuples(index=False):
        power = float(charger_kw[session.customer_id])
        remaining_h = session.energy_kwh / power
        delivered = []  # charging intervals, in hours from the window start
        for start, end in strategy.allowed(session.arrival, session.departure):
            if remaining_h <= 0:
                break
            length_h = (end - start) / _HOUR
            use_h = min(length_h, remaining_h)
            begin_h = (start - window_start) / _HOUR
            delivered.append((begin_h, begin_h + use_h))
            remaining_h -= use_h

        energy_in_bins = np.zeros(len(timestamps))
        for begin_h, end_h in delivered:
            # Hours of charging inside each interval, by the overlap of the two.
            overlap = np.minimum(edges[1:], end_h) - np.maximum(edges[:-1], begin_h)
            energy_in_bins += np.clip(overlap, 0, None) * power
        kw[:, column[session.customer_id]] += energy_in_bins / (STEP / _HOUR)

        delivered_kwh = sum(end - begin for begin, end in delivered) * power
        first = window_start + delivered[0][0] * _HOUR if delivered else pd.NaT
        last = window_start + delivered[-1][1] * _HOUR if delivered else pd.NaT
        rows.append(
            {
                "customer_id": session.customer_id,
                "day": session.day,
                "arrival": session.arrival,
                "departure": session.departure,
                "charger_kw": power,
                "requested_kwh": session.energy_kwh,
                "delivered_kwh": delivered_kwh,
                "truncated": session.energy_kwh - delivered_kwh > _TOLERANCE_KWH,
                "charge_start": first,
                "charge_end": last,
                "window_kwh": float(energy_in_bins.sum()),
                "charging_at_window_start": _spans(delivered, 0.0),
                "charging_at_window_end": _spans(delivered, edges[-1]),
            }
        )

    return ChargingProfiles(
        kw=pd.DataFrame(kw, index=timestamps, columns=customers),
        sessions=pd.DataFrame(rows, columns=_SESSION_COLUMNS),
    )


def _spans(intervals: list[tuple[float, float]], moment_h: float) -> bool:
    """Whether a charging interval runs across ``moment_h``."""
    return any(begin < moment_h < end for begin, end in intervals)
