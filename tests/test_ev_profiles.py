"""Tests for charging profiles. Synthetic sessions only."""

from __future__ import annotations

import ast
import inspect
from datetime import time

import numpy as np
import pandas as pd
import pytest

from smartds_ev_hc import ev_profiles
from smartds_ev_hc.ev_fleet import Fleet, sample_fleet
from smartds_ev_hc.ev_profiles import TimeOfUse, Unmanaged, charging_profiles
from test_ev_fleet import MODEL, _registry

#: The simulation window: 2018-07-09 12:00 -> 07-10 12:00.
WINDOW = pd.date_range("2018-07-09 12:00", periods=96, freq="15min")
T = pd.Timestamp


def _fleet(*sessions: tuple[str, float, str, str, float]) -> Fleet:
    """Sessions as ``(customer, charger_kw, arrival, departure, energy_kwh)``."""
    evs = pd.DataFrame(
        {"charger_kw": {customer: kw for customer, kw, *_ in sessions}}
    ).rename_axis("customer_id")
    frame = pd.DataFrame(
        [
            {
                "customer_id": customer,
                "day": T(arrival).normalize(),
                "arrival": T(arrival),
                "departure": T(departure),
                "energy_kwh": energy,
            }
            for customer, _, arrival, departure, energy in sessions
        ]
    )
    return Fleet(realization=0, evs=evs, sessions=frame)


def _run(fleet: Fleet, strategy=Unmanaged()) -> ev_profiles.ChargingProfiles:
    return charging_profiles(fleet, fleet.evs.index, WINDOW, strategy)


class TestUnmanaged:
    def test_partial_intervals_are_energy_averaged(self) -> None:
        # 3 kWh at 7.2 kW is 25 minutes: 17:05-17:30.
        result = _run(_fleet(("a", 7.2, "2018-07-09 17:05", "2018-07-10 08:00", 3.0)))
        kw = result.kw.a
        assert kw[T("2018-07-09 17:00")] == pytest.approx(7.2 * 10 / 15)
        assert kw[T("2018-07-09 17:15")] == pytest.approx(7.2)
        charging = [T("2018-07-09 17:00"), T("2018-07-09 17:15")]
        assert kw[kw > 0].index.tolist() == charging
        assert kw.sum() * 0.25 == pytest.approx(3.0)
        session = result.sessions.iloc[0]
        assert (session.delivered_kwh, session.truncated) == (pytest.approx(3.0), False)
        assert session.charge_end == T("2018-07-09 17:30")

    def test_departure_truncates_and_is_counted(self) -> None:
        result = _run(_fleet(("a", 7.2, "2018-07-09 17:00", "2018-07-09 18:00", 20.0)))
        session = result.sessions.iloc[0]
        assert session.delivered_kwh == pytest.approx(7.2)
        assert session.truncated
        assert result.summary()["truncated"] == 1
        assert result.summary()["truncated_kwh"] == pytest.approx(20.0 - 7.2)

    def test_a_session_carried_into_the_window_enters_mid_charge(self) -> None:
        # Arrives 07-09 10:00, before the window: 2.5 h of charging to 12:30, the last
        # 0.5 h of it inside the window.
        result = _run(_fleet(("a", 4.0, "2018-07-09 10:00", "2018-07-10 08:00", 10.0)))
        session = result.sessions.iloc[0]
        assert session.delivered_kwh == pytest.approx(10.0)
        assert session.window_kwh == pytest.approx(2.0)
        assert session.charging_at_window_start
        assert result.kw.a.sum() * 0.25 == pytest.approx(2.0)
        first_half_hour = result.kw.a[T("2018-07-09 12:00") : T("2018-07-09 12:15")]
        assert first_half_hour.tolist() == [4.0] * 2

    def test_a_session_running_past_the_window_is_flagged(self) -> None:
        result = _run(_fleet(("a", 3.3, "2018-07-10 11:00", "2018-07-11 08:00", 9.9)))
        session = result.sessions.iloc[0]
        assert session.charging_at_window_end
        assert session.window_kwh == pytest.approx(3.3)
        assert not session.truncated


class TestTimeOfUse:
    def test_starts_exactly_at_midnight(self) -> None:
        result = _run(
            _fleet(("a", 7.2, "2018-07-09 20:00", "2018-07-10 08:00", 20.0)),
            TimeOfUse(),
        )
        kw = result.kw.a
        assert kw[: T("2018-07-09 23:45")].sum() == 0
        assert kw[T("2018-07-10 00:00")] == pytest.approx(7.2)
        assert result.sessions.charge_start.iloc[0] == T("2018-07-10 00:00")
        assert kw.sum() * 0.25 == pytest.approx(20.0)

    def test_stops_at_the_window_close_and_resumes_at_midnight(self) -> None:
        # Plugged in 14:00-next 16:00: 1 h before 15:00, the rest from 00:00.
        result = _run(
            _fleet(("a", 3.3, "2018-07-09 14:00", "2018-07-10 16:00", 9.9)), TimeOfUse()
        )
        kw = result.kw.a
        assert kw[T("2018-07-09 14:00") : T("2018-07-09 14:45")].tolist() == [3.3] * 4
        assert kw[T("2018-07-09 15:00") : T("2018-07-09 23:45")].sum() == 0
        assert kw[T("2018-07-10 00:00") : T("2018-07-10 01:45")].tolist() == [3.3] * 8
        assert kw.sum() * 0.25 == pytest.approx(9.9)

    def test_the_window_can_truncate_a_session(self) -> None:
        # Plugged in 20:00-01:00: only one off-peak hour.
        result = _run(
            _fleet(("a", 7.2, "2018-07-09 20:00", "2018-07-10 01:00", 20.0)),
            TimeOfUse(),
        )
        assert result.sessions.delivered_kwh.iloc[0] == pytest.approx(7.2)
        assert result.sessions.truncated.iloc[0]

    def test_the_window_is_a_parameter(self) -> None:
        late = TimeOfUse(window_open=time(1, 0), window_close=time(15, 0))
        result = _run(
            _fleet(("a", 7.2, "2018-07-09 20:00", "2018-07-10 08:00", 7.2)), late
        )
        assert result.sessions.charge_start.iloc[0] == T("2018-07-10 01:00")
        with pytest.raises(ValueError):
            TimeOfUse(window_open=time(15, 0), window_close=time(0, 0))


@pytest.fixture(
    scope="module", params=[Unmanaged(), TimeOfUse()], ids=["unmanaged", "tou"]
)
def random_run(request):
    fleet = sample_fleet(_registry({"sub--x": 1500}), 4, MODEL)
    return fleet, charging_profiles(fleet, fleet.evs.index, WINDOW, request.param)


class TestAcceptanceOnARandomFleet:
    def test_energy_is_delivered_unless_truncated(self, random_run) -> None:
        _, result = random_run
        sessions = result.sessions
        whole = sessions[~sessions.truncated]
        assert np.allclose(whole.delivered_kwh, whole.requested_kwh)
        assert (sessions.delivered_kwh <= sessions.requested_kwh + 1e-9).all()

    def test_no_power_outside_arrival_to_departure(self, random_run) -> None:
        fleet, result = random_run
        starts, ends = WINDOW, WINDOW + ev_profiles.STEP
        for customer in result.kw.columns[:300]:
            own = fleet.sessions[fleet.sessions.customer_id == customer]
            plugged = np.zeros(len(WINDOW), dtype=bool)
            for arrival, departure in zip(own.arrival, own.departure):
                plugged |= (starts < departure) & (ends > arrival)
            assert (result.kw[customer].to_numpy()[~plugged] == 0).all(), customer

    def test_power_never_exceeds_the_charger(self, random_run) -> None:
        fleet, result = random_run
        limit = fleet.evs.charger_kw[result.kw.columns].to_numpy()
        assert (result.kw.to_numpy() <= limit + 1e-9).all()

    def test_window_energy_matches_the_profile(self, random_run) -> None:
        _, result = random_run
        by_customer = result.sessions.groupby("customer_id").window_kwh.sum()
        profile = result.kw.sum() * 0.25
        assert np.allclose(profile[by_customer.index], by_customer)


class TestInputs:
    def test_steps_must_be_fifteen_minutes(self) -> None:
        fleet = _fleet(("a", 7.2, "2018-07-09 17:00", "2018-07-10 08:00", 3.0))
        hourly = pd.date_range("2018-07-09 12:00", periods=24, freq="h")
        with pytest.raises(ValueError, match="15-minute"):
            charging_profiles(fleet, fleet.evs.index, hourly, Unmanaged())

    def test_an_unknown_customer_raises(self) -> None:
        fleet = _fleet(("a", 7.2, "2018-07-09 17:00", "2018-07-10 08:00", 3.0))
        with pytest.raises(KeyError, match="not in the fleet"):
            charging_profiles(fleet, pd.Index(["zz"]), WINDOW, Unmanaged())

    def test_customers_without_a_session_get_zero(self) -> None:
        fleet = _fleet(("a", 7.2, "2018-07-09 17:00", "2018-07-10 08:00", 3.0))
        evs = pd.concat([fleet.evs, pd.DataFrame({"charger_kw": {"b": 3.3}})])
        fleet = Fleet(0, evs, fleet.sessions)
        result = charging_profiles(fleet, fleet.evs.index, WINDOW, Unmanaged())
        assert (result.kw.b == 0).all()


def test_module_never_imports_the_engine() -> None:
    tree = ast.parse(inspect.getsource(ev_profiles))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"opendssdirect", "smartds_opendss"}
