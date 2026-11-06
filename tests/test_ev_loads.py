"""Tests for EV loads in the circuit."""

from __future__ import annotations

import math

import numpy as np
import opendssdirect as dss
import pandas as pd
import pytest

from conftest import make_feeder_case, make_substation_case
from smartds_opendss import circuit, results
from smartds_opendss.customers import residential_customers
from smartds_opendss.profiles import LoadSetpoints, build_load_setpoints, load_refs
from smartds_ev_hc import ev_loads
from smartds_ev_hc.ev_loads import EV_LOAD_CLASS, POWER_FACTOR

TIMESTAMPS = pd.date_range("2018-07-09 15:15", periods=1, freq="15min")


def _customer(customer_id, bus, nodes=(1, 2), legs=2, phases=1, kv=0.12) -> dict:
    return {
        "customer_id": customer_id,
        "feeder": "sub--f",
        "bus": bus,
        "nodes": nodes,
        "legs": legs,
        "phases": phases,
        "kv": kv,
        "profile_id": "res_1",
        "loads": (),
    }


CUSTOMERS = pd.DataFrame(
    [
        _customer("load_house", "house"),
        _customer("load_flat", "flat", nodes=(1, 2, 3), legs=1, phases=3, kv=0.48),
        _customer("load_lone_1", "lone", nodes=(2,), legs=1),
    ]
)


class TestConnectionRules:
    def test_only_center_tap_buildings_are_eligible(self) -> None:
        eligible = ev_loads.eligible_customers(CUSTOMERS)
        assert list(eligible.customer_id) == ["load_house"]

    def test_three_elements_per_customer(self) -> None:
        elements = ev_loads.ev_elements(ev_loads.eligible_customers(CUSTOMERS))
        rows = {row.name: row for row in elements.itertuples(index=False)}
        assert set(rows) == {
            "ev_load_house_l2",
            "ev_load_house_l1n1",
            "ev_load_house_l1n2",
        }
        l2 = rows["ev_load_house_l2"]
        assert (l2.bus1, l2.phases, l2.kv, l2.level) == ("house.1.2", 1, 0.24, "L2")
        l1 = rows["ev_load_house_l1n2"]
        assert (l1.bus1, l1.phases, l1.kv, l1.level, l1.leg) == (
            "house.2",
            1,
            0.12,
            "L1",
            2,
        )

    def test_an_ineligible_customer_raises(self) -> None:
        with pytest.raises(ValueError, match="not center-tap"):
            ev_loads.ev_elements(CUSTOMERS)

    def test_unknown_connection_raises(self) -> None:
        with pytest.raises(ValueError, match="no EV connection"):
            ev_loads.element_name("c", "L1", 3)


class TestSetpoints:
    def test_kw_lands_on_the_charging_element_and_nothing_else(self) -> None:
        customers = pd.DataFrame([_customer("a", "ba"), _customer("b", "bb")])
        elements = ev_loads.ev_elements(customers)
        kw = pd.DataFrame({"a": [7.2], "b": [3.3]}, index=TIMESTAMPS)
        setpoints = ev_loads.ev_setpoints(
            elements, kw, pd.Series({"a": "L2", "b": "L1"}), pd.Series({"a": 1, "b": 2})
        )
        row = setpoints.kw.iloc[0]
        assert row[row != 0].to_dict() == {"ev_a_l2": 7.2, "ev_b_l1n2": 3.3}
        assert list(setpoints.kw.columns) == list(elements.name)
        ratio = setpoints.kvar.iloc[0]["ev_a_l2"] / 7.2
        assert ratio == pytest.approx(math.tan(math.acos(POWER_FACTOR)))
        assert set(setpoints.load_class) == {EV_LOAD_CLASS}

    def test_a_customer_without_ev_loads_raises(self) -> None:
        elements = ev_loads.ev_elements(pd.DataFrame([_customer("a", "ba")]))
        kw = pd.DataFrame({"zz": [7.2]}, index=TIMESTAMPS)
        with pytest.raises(KeyError, match="no EV loads"):
            ev_loads.ev_setpoints(
                elements, kw, pd.Series({"zz": "L2"}), pd.Series({"zz": 1})
            )


# One center-tap service transformer declared as SMART-DS declares them, feeding one
# house over a two-wire service drop.
CENTER_TAP = """\
Clear
New Circuit.ct bus1=src basekv=12.47 pu=1.0
New Transformer.t phases=1 windings=3 wdg=1 bus=src.1 kv=7.2 kva=25 %r=0.27 wdg=2 bus=lv.1.0 kv=0.12 kva=25 %r=0.53 wdg=3 bus=lv.0.2 kv=0.12 kva=25 %r=0.53 XHL=2.4 XLT=2.4 XHT=1.6
New Line.svc bus1=lv.1.2 bus2=house.1.2 phases=2 length=0.02 units=km
New Load.load_house_1 bus1=house.1 kV=0.12 phases=1 kW=2 kvar=0.5 model=1 Vminpu=0.8 Vmaxpu=1.2
New Load.load_house_2 bus1=house.2 kV=0.12 phases=1 kW=2 kvar=0.5 model=1 Vminpu=0.8 Vmaxpu=1.2
New energymeter.m element=Transformer.t
Set Voltagebases=[12.47, 0.24]
Calcvoltagebases
"""
HOUSE = pd.DataFrame([_customer("load_house", "house")])


def _load_center_tap() -> None:
    for line in CENTER_TAP.splitlines():
        dss.Text.Command(line)


def _base(kw: float) -> LoadSetpoints:
    frame = pd.DataFrame(kw, index=TIMESTAMPS, columns=["load_house_1", "load_house_2"])
    return LoadSetpoints(frame, frame / 4, pd.Series("res", index=frame.columns))


def _solve_with_ev(base_kw: float, ev_kw: float, level: str, leg: int) -> pd.DataFrame:
    _load_center_tap()
    elements = ev_loads.add_ev_loads(HOUSE)
    ev = ev_loads.ev_setpoints(
        elements,
        pd.DataFrame({"load_house": [ev_kw]}, index=TIMESTAMPS),
        pd.Series({"load_house": level}),
        pd.Series({"load_house": leg}),
    )
    list(circuit.solve_timeseries(_base(base_kw).combined(ev)))
    return elements


def _line_amps(name: str) -> np.ndarray:
    dss.Circuit.SetActiveElement(f"Line.{name}")
    currents = np.array(dss.CktElement.CurrentsMagAng()[0::2])
    return currents[: dss.CktElement.NumConductors()]  # terminal 1


class TestInTheEngine:
    def test_an_l2_ev_draws_its_power_across_240_v_split_evenly_over_both_legs(
        self,
    ) -> None:
        _solve_with_ev(base_kw=0.0, ev_kw=7.2, level="L2", leg=1)
        dss.Circuit.SetActiveElement("Load.ev_load_house_l2")
        # Constant P, to the solver's convergence tolerance.
        assert sum(dss.CktElement.Powers()[0::2]) == pytest.approx(7.2, rel=1e-6)
        re_1, im_1, re_2, im_2 = dss.CktElement.Voltages()[:4]
        v_1, v_2 = complex(re_1, im_1), complex(re_2, im_2)
        assert abs(v_1 - v_2) == pytest.approx(240, rel=0.03)
        assert abs(v_1) == pytest.approx(120, rel=0.03)
        leg_1, leg_2 = _line_amps("svc")
        assert leg_1 == pytest.approx(leg_2, rel=1e-9)
        assert leg_1 == pytest.approx(7200 / 0.99 / 240, rel=0.03)

    def test_an_l1_ev_draws_on_its_one_leg_only(self) -> None:
        _solve_with_ev(base_kw=0.0, ev_kw=3.3, level="L1", leg=2)
        leg_1, leg_2 = _line_amps("svc")
        assert leg_1 == pytest.approx(0, abs=1e-3)
        assert leg_2 == pytest.approx(3300 / 0.99 / 120, rel=0.03)

    def test_zero_ev_power_reproduces_the_base_solution_exactly(self) -> None:
        _load_center_tap()
        list(circuit.solve_timeseries(_base(2.0)))
        before = dict(zip(dss.Circuit.AllNodeNames(), dss.Circuit.AllBusVolts()[0::2]))
        _solve_with_ev(base_kw=2.0, ev_kw=0.0, level="L2", leg=1)
        after = dict(zip(dss.Circuit.AllNodeNames(), dss.Circuit.AllBusVolts()[0::2]))
        assert after == before


SUBJECT = ("p15uhs0_1247", "p15uhs0_1247--p15udt24")


def _volts() -> pd.Series:
    names = dss.Circuit.AllNodeNames()
    volts = np.array(dss.Circuit.AllBusVolts())
    return pd.Series(volts[0::2] + 1j * volts[1::2], index=names)


@pytest.mark.needs_data
@pytest.mark.parametrize("level", ["feeder", "substation"])
def test_ev_loads_on_the_study_network(level: str) -> None:
    """At the substation peak, on feeder X alone (config A) and the substation (B/C).

    Zero EV power reproduces the base case; with EVs drawing power, the head power
    identity ``head = load + ev + losses`` holds (no PV or storage in base_timeseries).
    """
    if level == "feeder":
        case = make_feeder_case(*SUBJECT, scenario="base_timeseries", subregion="P15U")
    else:
        case = make_substation_case(SUBJECT[0], "base_timeseries", "P15U")
    base = build_load_setpoints(case, load_refs(case), TIMESTAMPS[0], TIMESTAMPS[0])

    circuit.load_feeder(case)
    list(circuit.solve_timeseries(base))
    before = _volts()

    circuit.load_feeder(case)
    elements = ev_loads.add_ev_loads(residential_customers(case))
    customers = elements.customer_id.unique()
    unset = pd.Series(dtype=object)
    no_ev = ev_loads.ev_setpoints(elements, base.kw[[]], unset, unset)
    list(circuit.solve_timeseries(base.combined(no_ev)))
    after = _volts()
    assert set(after.index) == set(before.index)
    assert np.abs(after[before.index] - before).max() <= 1e-9 * np.abs(before).max()

    # Every tenth customer charges: L2 at 7.2 kW, every third of those L1 at 3.3 kW.
    charging = customers[::10]
    order = range(len(charging))
    level_of = pd.Series(["L1" if i % 3 == 0 else "L2" for i in order], index=charging)
    leg_of = pd.Series([1 + i % 2 for i in order], index=charging)
    kw = pd.DataFrame(
        [np.where(level_of == "L2", 7.2, 3.3)], index=TIMESTAMPS, columns=charging
    )
    ev = ev_loads.ev_setpoints(elements, kw, level_of, leg_of)
    setpoints = base.combined(ev)
    list(circuit.solve_timeseries(setpoints))
    by_class = results.load_kw_by_class(setpoints.load_class)
    totals = results.engine_totals()
    # Constant-P loads converge to the solver's 1e-4 pu tolerance: each EV lands
    # within ~5e-5 of its setpoint (1.1e-5 in total on feeder X), as the dataset's
    # own loads do (0.05 kW short of 13,191 kW on the same solve).
    assert by_class[EV_LOAD_CLASS] == pytest.approx(kw.to_numpy().sum(), rel=1e-4)
    # The identity holds to solver tolerance, EVs or not: on the substation it is
    # 1.9e-5 out with no EVs at all, and 1e-8 out at tolerance=1e-8. The base
    # checks it to the same 1e-4 of load.
    dataset_kw = by_class.drop(EV_LOAD_CLASS).sum()
    assert totals["head_kw"] == pytest.approx(
        dataset_kw + by_class[EV_LOAD_CLASS] + totals["losses_kw"],
        abs=1e-4 * by_class.sum(),
    )
