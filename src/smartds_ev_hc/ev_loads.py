"""EV charger loads in the circuit: the L1/L2 connection rules.

Every eligible customer gets its EV elements once, before the first solve, through the
base's :func:`smartds_opendss.circuit.add_loads`. They sit at 0 kW wherever no EV is
assigned, so the circuit's element list never changes between adoption level or
realizations: an adoption level is only a different setpoint.

Connections, checked against SMART-DS: a center-tap service transformer declares its
secondary windings at ``lv.1.0`` and ``lv.0.2``, and each residential leg is a
``Load`` at ``bus.1`` or ``bus.2``, ``kV=0.12``.

- Level 2: one load across the two hot legs, ``bus1=<bus>.1.2 phases=1 kV=0.24``.
- Level 1: one load from one leg to neutral, ``bus1=<bus>.1`` or ``.2``,
  ``phases=1 kV=0.12``, as the base loads are declared.

**Three elements per customer** (L2, L1 on leg 1, L1 on leg 2), not one rebuilt per
realization. Charger level and the L1 leg are drawn per realization, so a fixed element
list has to hold every connection a customer can have. Rebuilding would mean reloading
the circuit for each realization; zeroed elements cost only setpoint writes.

Eligible customers are center-tap buildings only. Three-phase residential buildings
get no EVs.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from smartds_opendss import circuit
from smartds_opendss.profiles import LoadSetpoints

#: ``load_class`` of every EV load, so EV power is separable in totals.
EV_LOAD_CLASS = "ev"
#: Charger power factor, lagging.
POWER_FACTOR = 0.99
#: Properties of every EV load: constant P, and the same voltage limits as the
#: dataset's own loads, below which OpenDSS switches a load to constant impedance.
LOAD_PROPERTIES = {"model": 1, "Vminpu": 0.8, "Vmaxpu": 1.2}

# Power factor defines the ratio of reactive power to real power
_KVAR_PER_KW = math.tan(math.acos(POWER_FACTOR))


def _center_tap(customers: pd.DataFrame) -> pd.Series:
    return (
        (customers.legs == 2)
        & (customers.phases == 1)
        & (customers.kv == 0.12)
        & (customers.nodes.map(tuple) == (1, 2))
    )


def eligible_customers(customers: pd.DataFrame) -> pd.DataFrame:
    """The customers that can host an EV: center-tap buildings, both legs on 1 and 2.

    ``customers`` is :func:`smartds_opendss.customers.residential_customers`' frame.
    """
    return customers[_center_tap(customers)].reset_index(drop=True)


def element_name(customer_id: str, level: str, leg: int | None = None) -> str:
    """The EV load that charges ``customer_id``'s EV at ``level`` (and L1 ``leg``)."""
    if level == "L2":
        return f"ev_{customer_id}_l2"
    if level == "L1" and leg in (1, 2):
        return f"ev_{customer_id}_l1n{leg}"
    raise ValueError(f"no EV connection for level {level!r}, leg {leg!r}")


def ev_elements(customers: pd.DataFrame) -> pd.DataFrame:
    """Three EV loads per eligible customer, as :func:`circuit.add_loads` takes them.

    Columns: ``name, bus1, phases, kv, customer_id, level, leg``. Raises unless every
    customer is eligible (see :func:`eligible_customers`).
    """
    ineligible = customers.customer_id[~_center_tap(customers)]
    if len(ineligible):
        raise ValueError(
            f"{len(ineligible)} customer(s) are not center-tap buildings on nodes "
            f"(1, 2), so no EV can connect to them: {list(ineligible[:3])}"
        )
    rows = []
    for customer, bus in zip(customers.customer_id, customers.bus):
        rows.append(
            (element_name(customer, "L2"), f"{bus}.1.2", 0.24, customer, "L2", None)
        )
        for leg in (1, 2):
            name = element_name(customer, "L1", leg)
            rows.append((name, f"{bus}.{leg}", 0.12, customer, "L1", leg))
    frame = pd.DataFrame(
        rows, columns=["name", "bus1", "kv", "customer_id", "level", "leg"]
    )
    frame.insert(2, "phases", 1)
    frame["leg"] = frame.leg.astype("Int64")
    return frame


def add_ev_loads(customers: pd.DataFrame) -> pd.DataFrame:
    """Add every eligible customer's EV loads to the loaded circuit, at 0 kW.

    Call once, after ``load_feeder`` and before the first solve. Returns
    :func:`ev_elements`' frame, which :func:`ev_setpoints` needs.
    """
    elements = ev_elements(eligible_customers(customers))
    circuit.add_loads(elements, **LOAD_PROPERTIES)
    return elements


def ev_setpoints(
    elements: pd.DataFrame,
    kw: pd.DataFrame,
    level: pd.Series,
    leg: pd.Series,
) -> LoadSetpoints:
    """Setpoints for every EV load: each customer's kW on the element it charges on.

    ``kw`` is indexed by timestamp with one column per customer that has an EV;
    ``level`` (``"L1"``/``"L2"``) and ``leg`` (1 or 2, read for L1 only) are indexed
    by customer id. Every other EV load is held at 0 kW. kvar follows from
    :data:`POWER_FACTOR`.
    """
    targets = [
        element_name(
            customer,
            level[customer],
            leg[customer] if level[customer] == "L1" else None,
        )
        for customer in kw.columns
    ]
    names = pd.Index(elements["name"])
    position = names.get_indexer(targets)
    if (position < 0).any():
        absent = [kw.columns[i] for i in np.flatnonzero(position < 0)]
        raise KeyError(f"{len(absent)} customer(s) have no EV loads: {absent[:5]}")
    values = np.zeros((len(kw.index), len(names)))
    values[:, position] = kw.to_numpy()
    frame = pd.DataFrame(values, index=kw.index, columns=names)
    return LoadSetpoints(
        kw=frame,
        kvar=frame * _KVAR_PER_KW,
        load_class=pd.Series(EV_LOAD_CLASS, index=names, name="load_class"),
    )
