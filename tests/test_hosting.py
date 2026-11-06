"""Tests for the HC search. Synthetic data; no engine."""

from __future__ import annotations

import ast
import inspect

import opendssdirect as dss
import pandas as pd
import pytest

from smartds_opendss.attribution import SUBSTATION as SUBSTATION_LABEL
from smartds_opendss.attribution import Attribution

from smartds_ev_hc import hosting, study
from smartds_ev_hc.hosting import (
    Bisection,
    HCContext,
    LinearSweep,
    AdoptionLevel,
    classify_violations,
    feeder_hc,
)

SUBSTATION = "p15uhs26_1247"
X = study.SUBJECT_FEEDERS[SUBSTATION]
Y = "p15uhs26_1247--p15udt16407"
T0 = pd.Timestamp("2018-07-09 15:00")
STEP_COLUMNS = [
    "timestamp",
    "element_type",
    "element",
    "kind",
    "feeder",
    "category",
    "phase",
    "value",
    "limit",
    "severity",
]


def _steps(
    element,
    steps,
    kind="overload",
    element_type="Line",
    feeder=X,
    category="feeder",
    value=1.2,
    severity="normal",
) -> list[dict]:
    return [
        {
            "timestamp": T0 + pd.Timedelta(minutes=15 * step),
            "element_type": element_type,
            "element": element,
            "kind": kind,
            "feeder": feeder,
            "category": category,
            "phase": 1,
            "value": value,
            "limit": 1.0,
            "severity": severity,
        }
        for step in steps
    ]


def _frame(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=STEP_COLUMNS)


def binding_violations(normal, emergency) -> pd.DataFrame:
    return classify_violations(normal, emergency)[0]


class TestBindingViolations:
    """Every element is judged by its limits."""

    def test_a_brief_violation_does_not_bind(self) -> None:
        brief = _frame(_steps("l", [0, 1, 2, 3]))
        assert binding_violations(brief, _frame([])).empty

    def test_more_than_four_steps_in_a_row_binds(self) -> None:
        found = binding_violations(_frame(_steps("l", range(5))), _frame([]))
        assert found.element.tolist() == ["l"]

    def test_more_than_five_steps_in_total_binds(self) -> None:
        rows = _steps("l", [0, 1, 2, 10, 11, 12])
        assert binding_violations(_frame(rows), _frame([])).element.tolist() == ["l"]

    def test_an_emergency_breach_binds_at_once(self) -> None:
        # One step, but over the line's emergency rating (1.25 x normal).
        normal = _frame(_steps("l", [0]))
        emergency = _frame(_steps("l", [0], severity="emergency"))
        assert binding_violations(normal, emergency).element.tolist() == ["l"]

    def test_voltage_outside_range_b_binds_at_once(self) -> None:
        rows = _steps("b", [0], kind="undervoltage", element_type="Bus")
        assert binding_violations(_frame(rows), _frame([])).empty
        assert binding_violations(_frame(rows), _frame(rows)).kind.tolist() == [
            "undervoltage"
        ]

    def test_nothing_violates(self) -> None:
        binding, tolerated = classify_violations(_frame([]), _frame([]))
        assert binding.empty and tolerated.empty
        assert {"index", "longest_run"} <= set(tolerated.columns)


class TestToleratedViolations:
    def test_a_pair_that_passes_is_tolerated_and_one_that_binds_is_not(self) -> None:
        rows = _steps("brief", [0, 1, 3]) + _steps("long", range(6))
        binding, tolerated = classify_violations(_frame(rows), _frame([]))
        assert binding.element.tolist() == ["long"]
        row = tolerated.iloc[0]
        assert (row.element, row["index"], row.steps, row.longest_run) == (
            "brief",
            "line",
            3,
            2,
        )
        assert row.worst == pytest.approx(1.2)

    def test_each_index_is_named(self) -> None:
        rows = (
            _steps("b", [0], kind="overvoltage", element_type="Bus")
            + _steps("t", [0], element_type="Transformer")
            + _steps("l", [0])
        )
        tolerated = classify_violations(_frame(rows), _frame([]))[1]
        assert tolerated.set_index("element")["index"].to_dict() == {
            "b": "voltage",
            "t": "transformer",
            "l": "line",
        }

    def test_counts_split_by_index_and_by_feeder_or_substation(self) -> None:
        rows = (
            _steps("t1", [0, 1], element_type="Transformer")
            + _steps("t2", [0], element_type="Transformer")
            + _steps("b", [0, 1, 2], kind="undervoltage", element_type="Bus")
            + _steps("s", [0, 1, 2, 3], feeder="substation", category="substation")
            + _steps("y", range(5), feeder=Y)
        )
        tolerated = classify_violations(_frame(rows), _frame([]))[1]
        counts = hosting.tolerated_counts(tolerated, X)
        assert counts["tolerated_feeder_transformer"] == 2
        assert counts["tolerated_feeder_voltage"] == 1
        assert counts["tolerated_feeder_line"] == 0
        assert counts["tolerated_substation_line"] == 1
        assert counts["tolerated_max_steps"] == 4  # y's 5 are another feeder's
        assert (
            hosting.tolerated_counts(tolerated.iloc[:0], X)["tolerated_max_steps"] == 0
        )


def _binding(rows: list[dict]) -> pd.DataFrame:
    return hosting.summarize_violations(_frame(rows))


def _tolerated(rows: list[dict]) -> pd.DataFrame:
    return classify_violations(_frame(rows), _frame([]))[1]


def _point(pct, rows=(), stats=None, tolerated=()) -> AdoptionLevel:
    ev_stats = pd.DataFrame(
        stats or {}, columns=["ev_count", "installed_kw", "coincident_peak_kw"]
    )
    return AdoptionLevel(
        pct, _binding(list(rows)), _tolerated(list(tolerated)), ev_stats
    )


def _sweep(first_binding: int | None, feeder=X, category="feeder", step=10) -> dict:
    return {
        pct: _point(
            pct,
            (
                _steps("l", [0], feeder=feeder, category=category)
                if first_binding is not None and pct >= first_binding
                else ()
            ),
            {
                "ev_count": {X: pct},
                "installed_kw": {X: 7.2 * pct},
                "coincident_peak_kw": {X: 3.0 * pct},
            },
        )
        for pct in range(0, 101, step)
    }


class TestFeederHC:
    def test_hc_is_the_last_clean_step_before_the_first_binding_one(self) -> None:
        row = feeder_hc(_sweep(40), X)
        assert (row["hc_pct"], row["censored"], row["non_monotone"]) == (
            30,
            False,
            False,
        )
        assert (row["binding_element"], row["binding_index"]) == ("l", "overload")
        assert row["binding_timestamp"] == T0

    def test_no_binding_violation_is_censored_at_100(self) -> None:
        row = feeder_hc(_sweep(None), X)
        assert (row["hc_pct"], row["censored"]) == (100, True)
        assert "binding_element" not in row

    def test_ev_figures_are_taken_at_hc(self) -> None:
        row = feeder_hc(_sweep(40), X)
        assert (row["ev_count"], row["installed_kw"], row["coincident_peak_kw"]) == (
            30,
            216.0,
            90.0,
        )

    def test_another_feeders_elements_do_not_bind_this_one(self) -> None:
        assert feeder_hc(_sweep(40, feeder=Y), X)["censored"]

    def test_substation_elements_bind_every_feeder(self) -> None:
        points = _sweep(60, feeder="substation", category="substation")
        for feeder in (X, Y):
            row = feeder_hc(points, feeder)
            assert row["hc_pct"] == 50 and row["binding_category"] == "substation"
        assert row["first_substation_violation_pct"] == 60

    def test_clean_again_after_binding_is_flagged(self) -> None:
        points = _sweep(40)
        points[70] = _point(70)
        row = feeder_hc(points, X)
        assert row["hc_pct"] == 30 and row["non_monotone"]

    def test_tolerated_counts_are_taken_at_hc(self) -> None:
        points = _sweep(40)
        points[30] = _point(
            30, tolerated=_steps("t", [0, 1], element_type="Transformer")
        )
        row = feeder_hc(points, X)
        assert row["tolerated_feeder_transformer"] == 1
        assert row["tolerated_max_steps"] == 2


def _fake(threshold: int):
    """A monotone network: everything at or above ``threshold`` percent binds."""
    calls = []

    def evaluate(pct: int) -> AdoptionLevel:
        calls.append(pct)
        rows = _steps("l", [0]) if pct >= threshold else ()
        return _point(pct, rows)

    return evaluate, calls


def _binds(point: AdoptionLevel) -> bool:
    return not point.binding.empty


class TestSearch:
    @pytest.mark.parametrize("threshold", [1, 7, 33, 50, 99, 100])
    def test_bisection_and_sweep_agree_within_the_grid_step(self, threshold) -> None:
        sweep = feeder_hc(LinearSweep().search(_fake(threshold)[0], _binds), X)
        fine = feeder_hc(Bisection(tol_pct=1).search(_fake(threshold)[0], _binds), X)
        assert fine["hc_pct"] == threshold - 1
        assert 0 <= fine["hc_pct"] - sweep["hc_pct"] < 5  # the default 5% grid

    def test_both_censor_a_network_that_never_binds(self) -> None:
        for strategy in (LinearSweep(), Bisection()):
            row = feeder_hc(strategy.search(_fake(1000)[0], _binds), X)
            assert (row["hc_pct"], row["censored"]) == (100, True)

    def test_the_sweep_evaluates_every_step_and_always_100(self) -> None:
        evaluate, calls = _fake(50)
        LinearSweep(step_pct=30).search(evaluate, _binds)
        assert calls == [0, 30, 60, 90, 100]


class TestRunRealization:
    @pytest.fixture
    def fake_evaluation(self, monkeypatch):
        calls = []

        def evaluate(context, fleet, pct, charging):
            calls.append(pct)
            rows = []
            if pct >= 40:
                rows += _steps("lx", [0], feeder=X)
            if pct >= 80:
                rows += _steps("ly", [0], feeder=Y)
            brief = (
                _steps("tx", [0, 1], element_type="Transformer") if pct >= 20 else ()
            )
            return _point(pct, rows, tolerated=brief)

        monkeypatch.setattr(hosting, "evaluate_adoption", evaluate)
        return calls

    @staticmethod
    def _fleet():
        evs = pd.DataFrame({"feeder": [X, Y]}, index=["a", "b"])
        return type("Fleet", (), {"evs": evs, "realization": 3})()

    @staticmethod
    def _charging():
        return type("Charging", (), {"name": "unmanaged"})()

    def test_config_c_reports_every_feeder_from_one_sweep(
        self, fake_evaluation
    ) -> None:
        context = HCContext(
            "C", SUBSTATION, network=None, tolerated_at_zero=_tolerated([])
        )
        result = hosting.run_realization(context, self._fleet(), self._charging()).hc
        assert result.set_index("feeder").hc_pct.to_dict() == {X: 35, Y: 75}
        assert sorted(fake_evaluation) == list(range(0, 101, 5))  # each solved once
        assert set(result.config) == {"C"} and set(result.realization) == {3}

    def test_configs_a_and_b_report_feeder_x_only(self, fake_evaluation) -> None:
        context = HCContext(
            "B", SUBSTATION, network=None, tolerated_at_zero=_tolerated([])
        )
        result = hosting.run_realization(context, self._fleet(), self._charging()).hc
        assert result.feeder.tolist() == [X] and result.hc_pct.tolist() == [35]
        assert set(result.scenario) == {"unmanaged"}
        assert set(result.substation) == {SUBSTATION}

    def test_the_curve_has_a_row_per_feeder_and_adoption_level(
        self, fake_evaluation
    ) -> None:
        context = HCContext(
            "C", SUBSTATION, network=None, tolerated_at_zero=_tolerated([])
        )
        curve = hosting.run_realization(context, self._fleet(), self._charging()).curve
        assert len(curve) == 2 * 21
        on_x = curve[curve.feeder == X].set_index("pct")
        assert on_x.binds.tolist() == [False] * 8 + [True] * 13
        assert on_x.binding_feeder[90] == 1 and on_x.binding_substation[90] == 0
        assert set(curve.realization) == {3} and set(curve.config) == {"C"}
        assert on_x.tolerated_feeder_transformer.tolist() == [0] * 4 + [1] * 17
        assert curve[curve.feeder == Y].tolerated_feeder_transformer.sum() == 0

    def test_tolerated_pairs_are_listed_once_per_adoption_level(
        self, fake_evaluation
    ) -> None:
        context = HCContext(
            "C", SUBSTATION, network=None, tolerated_at_zero=_tolerated([])
        )
        listed = hosting.run_realization(context, self._fleet(), self._charging())
        listed = listed.tolerated
        assert listed.pct.tolist() == list(range(20, 101, 5))
        assert set(listed.element) == {"tx"} and set(listed["index"]) == {"transformer"}
        assert set(listed.realization) == {3} and set(listed.scenario) == {"unmanaged"}


def test_the_pure_parts_import_no_engine_of_their_own() -> None:
    # hosting itself drives the engine; the search logic it adds must not need to.
    source = inspect.getsource(hosting.feeder_hc) + inspect.getsource(
        hosting.classify_violations
    )
    assert "dss." not in source and "circuit." not in source
    ast.parse(inspect.getsource(hosting))


class TestConductorsOnly:
    @pytest.mark.parametrize(
        "linecode",
        [
            "3P_OH_AL_ACSR_477kcmil_Hawk_3",
            "1P_OH_AL_2/0_Rucina_2_1",
            "3P_UG_AL_350kcmil_3_1",
            "1P_UG_AL_1/0_Brenau_2",
            "3P_OH_Code_3_1",
        ],
    )
    def test_overhead_lines_and_cables_are_conductors(self, linecode) -> None:
        assert hosting.is_conductor(linecode)

    @pytest.mark.parametrize(
        "linecode",
        [
            "padswitch_3_2",
            "elbswitch_1_1",
            "fuse_1_3",
            "recloser_3_2",
            "goab_disswitch_3_6",
            "disswitch_3",
            "DISCONNECT_SWITCH_13KV_3",
            "BREAKER_13KV_3_1",
        ],
    )
    def test_devices_are_not(self, linecode) -> None:
        assert not hosting.is_conductor(linecode)

    def test_only_conductor_lines_are_kept(self) -> None:
        found = _frame(
            _steps("l(r:a-b)", [0])
            + _steps("padswitch(r:a-b)p15u_1", [0])
            + _steps("tr", [0], element_type="Transformer")
        )
        kept = hosting.conductors_only(found, frozenset({"l(r:a-b)"}))
        assert sorted(kept.element) == ["l(r:a-b)", "tr"]


def test_disabled_fuses_do_not_blow() -> None:
    # A 10 A fuse carrying ~240 A blows (OpenDSS's default curve melts at 2x rated)
    # unless disabled.
    for command in """Clear
New Circuit.m bus1=src basekv=12.47
New Line.fuse1 bus1=src bus2=b phases=3 length=0.001 units=km normamps=10
New Fuse.f1 monitoredobj=Line.fuse1 enabled=y ratedcurrent=10
New Load.l bus1=b kv=12.47 kw=5000 pf=0.95
Set mode=yearly number=1 stepsize=15m""".splitlines():
        dss.Text.Command(command)
    hosting.disable_fuses()
    dss.Solution.Solve()
    dss.Fuses.Name("f1")
    assert not dss.Fuses.IsBlown()


def test_violations_are_tagged_with_feeder_and_category() -> None:
    attributed = Attribution(
        elements=pd.Series(
            {("Transformer", "bank"): SUBSTATION_LABEL, ("Line", "l1"): X}
        ),
        buses=pd.Series({"b1": X}),
    )
    found = pd.DataFrame(
        {
            "element_type": ["Transformer", "Line", "Bus"],
            "element": ["bank", "l1", "b1"],
        }
    )
    tagged = hosting.tag_violations(found, attributed)
    assert tagged.feeder.tolist() == [SUBSTATION_LABEL, X, X]
    assert tagged.category.tolist() == ["substation", "feeder", "feeder"]
