"""Tests for the fleet sampler. Synthetic registries only."""

from __future__ import annotations

import ast
import inspect
from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from smartds_ev_hc import ev_fleet
from smartds_ev_hc.ev_fleet import (
    PERSON_DAYS_FILE,
    CHTSTravelSampler,
    FleetModel,
    GeometricAccumulatedEnergy,
    SegmentVehicleModel,
    ev_count,
    ev_customers,
    sample_fleet,
)


@dataclass(frozen=True)
class FakeTravel:
    """Evening arrivals, morning departures, distances from a small pool."""

    pool: tuple[float, ...] = (5.0, 20.0, 40.0, 80.0)

    def person_days(self, rng: np.random.Generator, n: int) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "arrival_h": rng.uniform(16, 21, n),
                "departure_h": rng.uniform(6, 9, n),
                "distance_mi": rng.choice(self.pool, n),
            }
        )

    def distances(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return rng.choice(self.pool, n)


#: The signed-off segments.
SEGMENTS = pd.DataFrame(
    {
        "share": [0.5413, 0.2884, 0.1703],
        "kwh_per_mile": [0.2702, 0.2497, 0.3346],
        "recharge_kwh_cap": [70.7, 64.5, 108.3],
    },
    index=pd.Index(["small_suv", "passenger", "large"], name="segment"),
)
VEHICLES = SegmentVehicleModel(SEGMENTS)
MODEL = FleetModel(travel=FakeTravel(), vehicles=VEHICLES, seed=2026)


def _registry(feeders: dict[str, int]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"customer_id": f"load_{feeder}_{i}", "feeder": feeder}
            for feeder, n in feeders.items()
            for i in range(n)
        ]
    )


SUBSTATION = _registry({"sub--x": 60, "sub--y": 40})


class TestDeterminism:
    def test_same_seed_and_realization_give_an_identical_fleet(self) -> None:
        a, b = sample_fleet(SUBSTATION, 3, MODEL), sample_fleet(SUBSTATION, 3, MODEL)
        pd.testing.assert_frame_equal(a.evs, b.evs)
        pd.testing.assert_frame_equal(a.sessions, b.sessions)

    def test_another_realization_or_seed_gives_an_independent_fleet(self) -> None:
        a = sample_fleet(SUBSTATION, 0, MODEL).evs
        for other in (
            sample_fleet(SUBSTATION, 1, MODEL).evs,
            sample_fleet(SUBSTATION, 0, replace(MODEL, seed=7)).evs,
        ):
            assert (a.segment != other.segment).any()
            correlation = np.corrcoef(a.substation_rank, other.substation_rank)[0, 1]
            assert abs(correlation) < 0.3

    def test_registry_order_does_not_matter(self) -> None:
        shuffled = SUBSTATION.sample(frac=1, random_state=1)
        a = sample_fleet(SUBSTATION, 0, MODEL)
        b = sample_fleet(shuffled, 0, MODEL)
        pd.testing.assert_frame_equal(a.evs.sort_index(), b.evs.sort_index())


class TestSharedAcrossConfigurations:
    def test_a_customer_draws_the_same_ev_from_a_feeder_or_substation_registry(
        self,
    ) -> None:
        # Config A/B fleets may be drawn over feeder X alone; C over the substation.
        alone = sample_fleet(SUBSTATION[SUBSTATION.feeder == "sub--x"], 5, MODEL)
        everyone = sample_fleet(SUBSTATION, 5, MODEL)
        shared = everyone.evs.loc[alone.evs.index]
        attributes = alone.evs.columns.drop("substation_rank")
        pd.testing.assert_frame_equal(alone.evs[attributes], shared[attributes])
        on_x = everyone.sessions[everyone.sessions.customer_id.isin(alone.evs.index)]
        pd.testing.assert_frame_equal(alone.sessions, on_x.reset_index(drop=True))

    def test_feeder_x_has_the_same_evs_whichever_registry_drew_them(self) -> None:
        alone = sample_fleet(SUBSTATION[SUBSTATION.feeder == "sub--x"], 5, MODEL)
        everyone = sample_fleet(SUBSTATION, 5, MODEL)
        for pct in range(0, 101, 10):
            assert list(ev_customers(alone, pct, "sub--x")) == list(
                ev_customers(everyone, pct, "sub--x")
            )


class TestAllocation:
    def test_nested_in_every_scope(self) -> None:
        fleet = sample_fleet(SUBSTATION, 2, MODEL)
        for feeder in ("sub--x", None):
            sets = [set(ev_customers(fleet, pct, feeder)) for pct in range(0, 101, 10)]
            assert all(low <= high for low, high in zip(sets, sets[1:]))

    def test_counts_and_scopes(self) -> None:
        fleet = sample_fleet(SUBSTATION, 2, MODEL)
        on_x = ev_customers(fleet, 30, "sub--x")
        assert len(on_x) == 18 and set(fleet.evs.feeder[on_x]) == {"sub--x"}
        everywhere = ev_customers(fleet, 30, None)
        assert len(everywhere) == 30
        assert len(ev_customers(fleet, 0, None)) == 0
        assert len(ev_customers(fleet, 100, None)) == 100

    def test_feeder_and_substation_orders_are_separate_permutations(self) -> None:
        evs = sample_fleet(SUBSTATION, 2, MODEL).evs
        on_x = evs[evs.feeder == "sub--x"]
        assert sorted(on_x.feeder_rank) == list(range(60))
        assert sorted(evs.substation_rank) == list(range(100))
        assert not (on_x.feeder_rank.rank() == on_x.substation_rank.rank()).all()

    def test_k_rounds_half_up(self) -> None:
        assert ev_count(50, 5) == 3  # 2.5; Python's round would give 2
        assert ev_count(10, 4645) == 465  # 464.5
        assert ev_count(10, 2746) == 275
        with pytest.raises(ValueError):
            ev_count(15.5, 10)
        with pytest.raises(ValueError):
            ev_count(110, 10)

    def test_an_unknown_feeder_raises(self) -> None:
        with pytest.raises(KeyError):
            ev_customers(sample_fleet(SUBSTATION, 0, MODEL), 10, "sub--z")


@pytest.fixture(scope="module")
def big() -> ev_fleet.Fleet:
    return sample_fleet(_registry({"sub--x": 4000}), 0, MODEL)


class TestDistributions:
    def test_charger_mix_legs_and_segments(self, big: ev_fleet.Fleet) -> None:
        evs = big.evs
        assert (evs.charger_level == "L2").mean() == pytest.approx(0.8, abs=0.02)
        assert set(evs.charger_kw[evs.charger_level == "L2"]) == {7.2}
        assert set(evs.charger_kw[evs.charger_level == "L1"]) == {3.3}
        assert (evs.leg == 1).mean() == pytest.approx(0.5, abs=0.03)
        shares = evs.segment.value_counts(normalize=True)
        assert shares["small_suv"] == pytest.approx(0.5413, abs=0.03)
        assert shares["large"] == pytest.approx(0.1703, abs=0.03)

    def test_plug_in_rate_and_session_shape(self, big: ev_fleet.Fleet) -> None:
        sessions = big.sessions
        assert len(sessions) / (4000 * 3) == pytest.approx(0.7, abs=0.02)
        assert set(sessions.day.dt.day) == {8, 9, 10}
        assert (sessions.departure > sessions.arrival).all()
        assert (sessions.departure - sessions.day).max() < pd.Timedelta(days=2)

    def test_a_session_ends_at_the_next_days_own_departure(
        self, big: ev_fleet.Fleet
    ) -> None:
        sessions = big.sessions.sort_values(["customer_id", "day"])
        assert set(sessions.day.dt.day[sessions.departure_from_next_day]) == {8, 9}
        assert not sessions.departure_from_next_day[sessions.day.dt.day == 10].any()
        # One EV's sessions never overlap.
        following = sessions.groupby("customer_id").arrival.shift(-1)
        has_next = following.notna()
        assert (sessions.departure[has_next] <= following[has_next]).all()

    def test_a_days_travel_does_not_depend_on_plugging_in(self) -> None:
        keys = ["customer_id", "day"]
        low = sample_fleet(SUBSTATION, 0, MODEL).sessions.set_index(keys)
        high = sample_fleet(
            SUBSTATION, 0, replace(MODEL, plug_in_probability=0.95)
        ).sessions.set_index(keys)
        shared = low.index.intersection(high.index)
        assert len(shared) > 100
        for column in ("arrival", "distance_mi"):
            assert low.loc[shared, column].equals(high.loc[shared, column])

    def test_days_since_charge_is_geometric(self, big: ev_fleet.Fleet) -> None:
        days = big.sessions.days_since_charge
        assert days.min() == 1
        assert days.mean() == pytest.approx(1 / 0.7, abs=0.05)
        assert (days == 1).mean() == pytest.approx(0.7, abs=0.02)

    def test_energy_is_capped_miles_times_consumption(
        self, big: ev_fleet.Fleet
    ) -> None:
        frame = big.sessions.join(big.evs, on="customer_id")
        raw = frame.session_miles * frame.kwh_per_mile
        assert np.allclose(frame.energy_kwh, np.minimum(raw, frame.recharge_kwh_cap))
        assert (frame.energy_capped == (raw > frame.recharge_kwh_cap)).all()
        one_day = frame[frame.days_since_charge == 1]
        assert np.allclose(one_day.session_miles, one_day.distance_mi)


class TestGeometricAccumulatedEnergy:
    def test_zero_day_share_of_one_leaves_only_the_arrival_days_miles(self) -> None:
        model = GeometricAccumulatedEnergy(zero_day_share=0.999999)
        rng = np.random.default_rng(0)
        for _ in range(50):
            got = model.session(rng, 12.0, 0.25, 100.0, 0.3, FakeTravel())
            assert got.session_miles == 12.0

    def test_the_cap_binds_and_is_flagged(self) -> None:
        got = GeometricAccumulatedEnergy().session(
            np.random.default_rng(0), 400.0, 0.3, 70.7, 0.7, FakeTravel()
        )
        assert (got.energy_kwh, got.energy_capped) == (70.7, True)

    def test_zero_day_share_must_be_a_probability(self) -> None:
        with pytest.raises(ValueError):
            GeometricAccumulatedEnergy(zero_day_share=1.0)


class TestVehicles:
    def test_the_committed_table_is_the_signed_off_one(self) -> None:
        pd.testing.assert_frame_equal(
            SegmentVehicleModel.from_csv().table, SEGMENTS, check_exact=False
        )

    def test_shares_must_sum_to_one(self) -> None:
        with pytest.raises(ValueError, match="sum"):
            SegmentVehicleModel(SEGMENTS.assign(share=[0.5, 0.2, 0.1]))


POOL = pd.DataFrame(
    {
        "arrival_h": [17.0, 19.5],
        "departure_h": [7.0, 8.5],
        "distance_mi": [10.0, 50.0],
        "perwgt": [1.0, 3.0],
    }
)


class TestCHTSTravelSampler:
    def test_person_days_are_drawn_in_proportion_to_perwgt(self) -> None:
        drawn = CHTSTravelSampler(POOL).person_days(np.random.default_rng(0), 40_000)
        assert list(drawn.columns) == ["arrival_h", "departure_h", "distance_mi"]
        assert (drawn.distance_mi == 50.0).mean() == pytest.approx(0.75, abs=0.01)
        # A row is drawn whole: its times travel with its miles.
        pairs = set(zip(drawn.arrival_h, drawn.distance_mi))
        assert pairs == {(17.0, 10.0), (19.5, 50.0)}

    def test_distances_share_the_weights_and_unweighted_is_uniform(self) -> None:
        rng = np.random.default_rng(1)
        weighted = CHTSTravelSampler(POOL).distances(rng, 40_000)
        uniform = CHTSTravelSampler(POOL, weighted=False).distances(rng, 40_000)
        assert (weighted == 50.0).mean() == pytest.approx(0.75, abs=0.01)
        assert (uniform == 50.0).mean() == pytest.approx(0.5, abs=0.01)

    def test_a_bad_pool_raises(self) -> None:
        with pytest.raises(KeyError, match="perwgt"):
            CHTSTravelSampler(POOL.drop(columns="perwgt"))
        with pytest.raises(ValueError, match="positive"):
            CHTSTravelSampler(POOL.assign(perwgt=[1.0, 0.0]))


@pytest.mark.skipif(
    not PERSON_DAYS_FILE.exists(),
    reason="build data/ with scripts/build_person_days.py",
)
def test_a_fleet_from_the_real_pool_and_segments() -> None:
    travel = CHTSTravelSampler.from_parquet()
    model = FleetModel(travel=travel, vehicles=SegmentVehicleModel.from_csv(), seed=1)
    fleet = sample_fleet(_registry({"sub--x": 2000}), 0, model)
    sessions = fleet.sessions
    assert len(sessions) / (2000 * 3) == pytest.approx(0.7, abs=0.03)
    assert (sessions.departure >= sessions.arrival).all()
    # Weighted pool: ~31 mi/day; sessions accumulate ~1.43 days of it.
    assert sessions.session_miles.mean() == pytest.approx(31.4 / 0.7, rel=0.15)
    assert sessions.energy_capped.mean() < 0.05


def test_module_never_imports_the_engine() -> None:
    tree = ast.parse(inspect.getsource(ev_fleet))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"opendssdirect", "smartds_opendss"}
