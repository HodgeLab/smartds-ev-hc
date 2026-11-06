"""Tests for the base-case mitigation."""

from __future__ import annotations

import re

import opendssdirect as dss
import pandas as pd
import pytest

from conftest import smart_ds_root
from smartds_ev_hc import mitigation, study

T0 = pd.Timestamp("2018-07-09 15:00")


def _rows(element_type, element, kind, steps, severity="normal") -> list[dict]:
    """Step-level violation rows at the given 15-minute step offsets from T0."""
    return [
        {
            "timestamp": T0 + pd.Timedelta(minutes=15 * step),
            "element_type": element_type,
            "element": element,
            "kind": kind,
            "feeder": "sub--x",
            "severity": severity,
        }
        for step in steps
    ]


def _check(normal: list[dict], emergency: list[dict] = ()) -> pd.Series:
    columns = ["timestamp", "element_type", "element", "kind", "feeder", "severity"]
    result = mitigation.revised_limit_check(
        pd.DataFrame(normal, columns=columns),
        pd.DataFrame(list(emergency), columns=columns),
    )
    return result.set_index("element").passes


class TestRevisedLimits:
    def test_brief_violations_pass(self) -> None:
        passes = _check(_rows("Transformer", "t", "overload", [0, 1, 2, 3]))
        assert passes["t"]

    def test_more_than_four_consecutive_steps_fail(self) -> None:
        assert not _check(_rows("Line", "l", "overload", range(5)))["l"]

    def test_more_than_five_steps_in_total_fail(self) -> None:
        # Two runs of three: no run is too long, but six steps in all is.
        assert not _check(_rows("Line", "l", "overload", [0, 1, 2, 10, 11, 12]))["l"]
        assert _check(_rows("Line", "l", "overload", [0, 1, 2, 10, 11]))["l"]

    def test_an_emergency_breach_fails_at_once(self) -> None:
        normal = _rows("Transformer", "t", "overload", [0])
        emergency = _rows("Transformer", "t", "overload", [0], severity="emergency")
        assert not _check(normal, emergency)["t"]

    def test_range_b_is_the_voltage_emergency_limit(self) -> None:
        normal = _rows("Bus", "b", "undervoltage", [0])
        assert _check(normal)["b"]
        assert not _check(normal, _rows("Bus", "b", "undervoltage", [0]))["b"]

    def test_a_line_over_its_emergency_rating_fails_at_once(self) -> None:
        # Lines now carry a real emergency rating, 1.25 x normal.
        normal = _rows("Line", "l", "overload", [0])
        emergency = _rows("Line", "l", "overload", [0], severity="emergency")
        assert not _check(normal, emergency)["l"]

    def test_normal_severity_rows_of_the_emergency_solve_are_not_breaches(self) -> None:
        normal = _rows("Transformer", "t", "overload", [0])
        assert _check(normal, _rows("Transformer", "t", "overload", [0]))["t"]

    def test_nothing_over_normal_still_gives_the_columns(self) -> None:
        # p15uhs13_1247 has nothing over normal at 0% once mitigated.
        assert _check([]).empty


# A cable with a 295 A pad switch at one end; a lateral fuse below its conductor; a
# 115 A overhead secondary span. Ratings come from the linecodes, as in SMART-DS.
CIRCUIT = """\
Clear
New Circuit.m bus1=src basekv=12.47 pu=1.0
New Linecode.3P_UG_AL_350kcmil_3 nphases=3 r1=0.1 x1=0.1 units=km normamps=370
New Linecode.padswitch_3 nphases=3 r1=0.001 x1=0.001 units=km normamps=370
New Linecode.padswitch_3_1 nphases=3 r1=0.001 x1=0.001 units=km normamps=295
New Linecode.padswitch_3_2 nphases=3 r1=0.001 x1=0.001 units=km normamps=390
New Linecode.fuse_1_3 nphases=1 r1=0.001 x1=0.001 units=km normamps=115
New Linecode.1P_OH_AL_ACSR_#2_Sparrow_1 nphases=1 r1=0.5 x1=0.4 units=km normamps=165
New Linecode.1P_OH_AL_2/0_Rucina_2 nphases=2 r1=0.7 x1=0.3 units=km normamps=115
New Line.cable bus1=src bus2=mid length=0.1 units=km linecode=3P_UG_AL_350kcmil_3
New Line.padswitch(r:a-b)p15u_1 bus1=mid bus2=sw length=0.001 units=km linecode=padswitch_3_1
New Line.trunk bus1=sw bus2=far length=0.1 units=km linecode=3P_UG_AL_350kcmil_3
New Line.other bus1=sw bus2=else length=0.1 units=km linecode=3P_UG_AL_350kcmil_3
New Line.fuse(r:c-d)p15u_2 bus1=far.1 bus2=fz.1 phases=1 length=0.001 units=km linecode=fuse_1_3
New Line.lateral bus1=fz.1 bus2=lat.1 phases=1 length=0.2 units=km linecode=1P_OH_AL_ACSR_#2_Sparrow_1
New Transformer.t phases=1 windings=3 buses=[lat.1 lv.1.0 lv.0.2] kvs=[7.2 0.12 0.12] kvas=[25 25 25]
New Line.l(r:drop) bus1=lv.1.2 bus2=house.1.2 phases=2 length=0.02 units=km linecode=1P_OH_AL_2/0_Rucina_2
Set Voltagebases=[12.47, 0.24]
Calcvoltagebases
"""


@pytest.fixture
def planned() -> pd.DataFrame:
    for line in CIRCUIT.splitlines():
        dss.Text.Command(line)
    return mitigation.modify_circuit().set_index(["element", "rule"])


class TestModifications:
    def test_an_under_rated_switch_takes_its_lines_rating(self, planned) -> None:
        change = planned.loc[("padswitch(r:a-b)p15u_1", "device upgrade")]
        assert (change.before_rating, change.after_rating) == (295.0, 370.0)
        assert "padswitch_3" in change.basis

    def test_fuses_keep_their_normal_rating(self, planned) -> None:
        rules = planned.xs("fuse(r:c-d)p15u_2", level="element").index
        assert list(rules) == ["emergency rating"]

    def test_115_a_secondaries_are_re_rated(self, planned) -> None:
        change = planned.loc[("l(r:drop)", "rating correction")]
        assert change.after_rating == 230.0

    def test_every_line_gets_an_emergency_rating_from_its_new_normal(
        self, planned
    ) -> None:
        emergency = planned.xs("emergency rating", level="rule").after_rating
        assert len(emergency) == len(dss.Lines.AllNames())
        # From the normal rating after any upgrade or correction.
        assert emergency["padswitch(r:a-b)p15u_1"] == pytest.approx(1.25 * 370)
        assert emergency["l(r:drop)"] == pytest.approx(1.25 * 230)
        assert emergency["fuse(r:c-d)p15u_2"] == pytest.approx(1.25 * 115)

    def test_the_engine_reads_the_new_ratings(self, planned) -> None:
        for name, normal in (
            ("padswitch(r:a-b)p15u_1", 370),
            ("l(r:drop)", 230),
            ("cable", 370),
        ):
            dss.Circuit.SetActiveElement(f"Line.{name}")
            assert dss.CktElement.NormalAmps() == normal
            assert dss.CktElement.EmergAmps() == pytest.approx(1.25 * normal)


# A 40 MVA bank behind its 1,500 A main breaker, and two feeder breakers: one below
# its 1,350 A exit conductor, one above its 600 A one. Breakers are found by linecode.
SUBSTATION_CIRCUIT = """\
Clear
New Circuit.s bus1=hv basekv=69 pu=1.0
New Linecode.BREAKER_13KV_3 nphases=3 r1=0.00001 x1=0.00001 units=km normamps=1200
New Linecode.BREAKER_13KV_3_1 nphases=3 r1=0.00001 x1=0.00001 units=km normamps=1500
New Linecode.big_3 nphases=3 r1=0.05 x1=0.05 units=km normamps=1350
New Linecode.small_3 nphases=3 r1=0.1 x1=0.1 units=km normamps=600
New Transformer.bank phases=3 windings=2 buses=[hv lo] conns=[delta wye] kvs=[69 12.47] kvas=[40000 40000]
New Line.sub_354 bus1=lo bus2=main length=0.001 units=km linecode=BREAKER_13KV_3_1
New Line.sub_305 bus1=main bus2=exit1 length=0.001 units=km linecode=BREAKER_13KV_3
New Line.sub_306 bus1=main bus2=exit2 length=0.001 units=km linecode=BREAKER_13KV_3
New Line.exit1 bus1=exit1 bus2=f1 length=0.1 units=km linecode=big_3
New Line.exit2 bus1=exit2 bus2=f2 length=0.1 units=km linecode=small_3
Set Voltagebases=[69, 12.47]
Calcvoltagebases
"""


@pytest.fixture
def substation_planned() -> pd.DataFrame:
    for line in SUBSTATION_CIRCUIT.splitlines():
        dss.Text.Command(line)
    return mitigation.modify_circuit().set_index(["element", "rule"])


class TestBreakers:
    def test_a_main_breaker_takes_its_banks_normhkva_current(
        self, substation_planned
    ) -> None:
        change = substation_planned.loc[("sub_354", "device upgrade")]
        assert change.before_rating == 1500.0
        assert change.after_rating == pytest.approx(44000 / (3**0.5 * 12.47))
        assert "Transformer.bank" in change.basis

    def test_a_feeder_breaker_takes_the_next_catalog_size(
        self, substation_planned
    ) -> None:
        change = substation_planned.loc[("sub_305", "device upgrade")]
        assert (change.before_rating, change.after_rating) == (1200.0, 1500.0)
        assert "breaker_13kv_3_1" in change.basis

    def test_a_breaker_above_its_conductor_is_left_alone(
        self, substation_planned
    ) -> None:
        rules = substation_planned.xs("sub_306", level="element").index
        assert list(rules) == ["emergency rating"]


# The trunk replaced by an overhead conductor of its own feeder; "nowhere" is not in
# this circuit, as an element of another feeder is not in config A's.
REPLACEMENTS = {
    "trunk": ("3P_UG_AL_350kcmil_3", "3P_OH_AL_ACSR_477kcmil_Hawk_3", "test"),
    "nowhere": ("3P_UG_AL_350kcmil_3", "3P_OH_AL_ACSR_477kcmil_Hawk_3", "test"),
}
HAWK = (
    "New Linecode.3P_OH_AL_ACSR_477kcmil_Hawk_3 nphases=3 r1=0.17 x1=0.58 units=km "
    "normamps=595"
)


def _load_with_hawk() -> None:
    for line in CIRCUIT.splitlines():
        dss.Text.Command(line)
    dss.Text.Command(HAWK)


class TestLinecodeReplacements:
    def test_a_replaced_line_takes_the_new_linecode_and_keeps_its_length(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(mitigation, "LINECODE_REPLACEMENTS", REPLACEMENTS)
        _load_with_hawk()
        planned = mitigation.modify_circuit().set_index(["element", "rule"])
        change = planned.loc[("trunk", "linecode replacement")]
        assert (change.before_rating, change.after_rating) == (370.0, 595.0)
        assert planned.loc[("trunk", "emergency rating")].after_rating == 1.25 * 595
        assert "nowhere" not in planned.index.get_level_values("element")
        dss.Lines.Name("trunk")
        assert dss.Lines.LineCode().lower() == "3p_oh_al_acsr_477kcmil_hawk_3"
        assert (dss.Lines.Length(), dss.Lines.R1()) == (0.1, pytest.approx(0.17))
        assert dss.Lines.EmergAmps() == pytest.approx(1.25 * 595)

    def test_a_line_without_the_expected_linecode_is_refused(self, monkeypatch) -> None:
        wrong = {"trunk": ("padswitch_3", "3P_OH_AL_ACSR_477kcmil_Hawk_3", "test")}
        monkeypatch.setattr(mitigation, "LINECODE_REPLACEMENTS", wrong)
        _load_with_hawk()
        with pytest.raises(ValueError, match="no longer matches"):
            mitigation.modify_circuit()


@pytest.mark.needs_data
def test_every_replacement_matches_a_line_and_linecode_of_its_feeder() -> None:
    models = smart_ds_root() / (
        f"v1.0/{study.YEAR}/{study.REGION}/{study.SUBREGION}/scenarios/"
        f"{study.SCENARIO}/opendss"
    )
    found = {}
    for substation in study.SUBSTATIONS:
        for lines in (models / substation).glob(f"{substation}--*/Lines.dss"):
            codes = (lines.parent / "LineCodes.dss").read_text().lower()
            for match in re.finditer(
                r"new line\.(\S+) .*linecode=(\S+)", lines.read_text().lower()
            ):
                found[match[1]] = (match[2], codes)
    for name, (current, replacement, _) in mitigation.LINECODE_REPLACEMENTS.items():
        assert name in found, name
        linecode, codes = found[name]
        assert linecode == current.lower(), name
        assert f"new linecode.{replacement.lower()} " in codes, name


# A 25 kVA center-tap transformer and a 50 kVA one of the same design, as on p15uhs2.
TRANSFORMERS = """\
Clear
New Circuit.m bus1=src basekv=12.47
New Transformer.small phases=1 windings=3 %loadloss=0.798816 %Noloadloss=0.472 normhkva=27.5 wdg=1 conn=wye bus=src.1 Kv=7.2 kva=25.0 EmergHKVA=37.5 %r=0.266272 wdg=2 conn=wye bus=lv.1.0 Kv=0.12 kva=25.0 EmergHKVA=37.5 %r=0.532544 wdg=3 conn=wye bus=lv.0.2 Kv=0.12 kva=25.0 EmergHKVA=37.5 %r=0.532544 XHL=2.4 XLT=2.4 XHT=1.6
New Transformer.big phases=1 windings=3 %loadloss=0.798816 %Noloadloss=0.37 normhkva=55.0 wdg=1 conn=wye bus=src.1 Kv=7.2 kva=50.0 EmergHKVA=75.0 %r=0.266272 wdg=2 conn=wye bus=lv2.1.0 Kv=0.12 kva=50.0 EmergHKVA=75.0 %r=0.532544 wdg=3 conn=wye bus=lv2.0.2 Kv=0.12 kva=50.0 EmergHKVA=75.0 %r=0.532544 XHL=2.4 XLT=2.4 XHT=1.6
New Line.drop bus1=lv.1.2 bus2=house.1.2 phases=2 length=0.02 units=km normamps=230
Set Voltagebases=[12.47, 0.24]
Calcvoltagebases
"""


def _load_transformers() -> None:
    for line in TRANSFORMERS.splitlines():
        dss.Text.Command(line)


class TestTransformerUpgrades:
    def test_a_transformer_takes_its_templates_design(self, monkeypatch) -> None:
        monkeypatch.setattr(
            mitigation,
            "TRANSFORMER_UPGRADES",
            {"small": (25.0, "big", "test"), "nowhere": (25.0, "big", "")},
        )
        _load_transformers()
        planned = mitigation.modify_circuit().set_index(["element", "rule"])
        change = planned.loc[("small", "transformer upgrade")]
        assert (change.before_rating, change.after_rating) == (25.0, 50.0)
        assert "nowhere" not in planned.index.get_level_values("element")
        # The drop's emergency rating comes from its own normal rating, not a kVA.
        assert planned.loc[("drop", "emergency rating")].after_rating == 1.25 * 230
        for prop in mitigation.TRANSFORMER_DESIGN:
            assert mitigation._transformer_property(
                "small", prop
            ) == mitigation._transformer_property("big", prop), prop

    def test_a_transformer_of_another_size_is_refused(self, monkeypatch) -> None:
        monkeypatch.setattr(
            mitigation, "TRANSFORMER_UPGRADES", {"small": (15.0, "big", "test")}
        )
        _load_transformers()
        with pytest.raises(ValueError, match="no longer matches"):
            mitigation.modify_circuit()


@pytest.mark.needs_data
def test_every_transformer_upgrade_matches_its_feeder() -> None:
    models = smart_ds_root() / (
        f"v1.0/{study.YEAR}/{study.REGION}/{study.SUBREGION}/scenarios/"
        f"{study.SCENARIO}/opendss"
    )
    feeder_of, kva = {}, {}
    for substation in study.SUBSTATIONS:
        for path in (models / substation).glob(f"{substation}--*/Transformers.dss"):
            for match in re.finditer(
                r"new transformer\.(\S+) .*? kva=([\d.]+)", path.read_text().lower()
            ):
                feeder_of[match[1]] = path.parent.name
                kva[match[1]] = float(match[2])
    for name, (size, template, _) in mitigation.TRANSFORMER_UPGRADES.items():
        assert kva[name] == size, name
        assert feeder_of[template] == feeder_of[name], name
        assert kva[template] > size, name


# A single-phase lateral on node 2, heavily loaded at its far end, as on p15udt26463.
LATERAL = """\
Clear
New Circuit.m bus1=src basekv=12.47 pu=1.0
New Linecode.1P_OH_AL_ACSR_#2_Sparrow_1 nphases=1 r1=1.0412 x1=0.7627 r0=1.0412 x0=0.7627 units=km normamps=165
New Line.l(r:a-b) bus1=src.2 bus2=b.2 phases=1 length=5 units=km linecode=1P_OH_AL_ACSR_#2_Sparrow_1
New Line.l(r:b-c) bus1=b.2 bus2=c.2 phases=1 length=0.5 units=km linecode=1P_OH_AL_ACSR_#2_Sparrow_1
New Load.far bus1=c.2 kV=7.2 phases=1 kW=400 kvar=100
Set Voltagebases=[12.47]
Calcvoltagebases
"""
LATERAL_COORDINATES = {"src": (0.0, 0.0), "b": (2.0, 1.0), "c": (2.5, 1.0)}


class TestLineRegulators:
    @staticmethod
    def _spliced(monkeypatch) -> pd.DataFrame:
        monkeypatch.setattr(
            mitigation, "LINE_REGULATORS", {"reg_b": ("l(r:a-b)", "sub--f", "test")}
        )
        for line in LATERAL.splitlines():
            dss.Text.Command(line)
        for bus, (x, y) in LATERAL_COORDINATES.items():
            dss.Circuit.SetActiveBus(bus)
            dss.Bus.X(x)
            dss.Bus.Y(y)
        return mitigation.modify_circuit()

    def test_a_regulator_is_spliced_in_at_the_far_end_of_its_line(
        self, monkeypatch
    ) -> None:
        planned = self._spliced(monkeypatch).set_index(["element", "rule"])
        assert ("trans_reg_b", "line regulator") in planned.index
        dss.Lines.Name("l(r:a-b)")
        assert dss.Lines.Bus2() == "b_reg_b_in.2"
        dss.Circuit.SetActiveElement("Transformer.trans_reg_b")
        assert dss.CktElement.BusNames() == ["b_reg_b_in.2", "b.2"]
        # The new bus exists, with b's base, before any solve.
        assert "b_reg_b_in" in dss.Circuit.AllBusNames()
        dss.Circuit.SetActiveBus("b_reg_b_in")
        assert dss.Bus.kVBase() == pytest.approx(12.47 / 3**0.5, rel=1e-3)
        assert (dss.Bus.X(), dss.Bus.Y()) == (
            2.0,
            1.0,
        )  # b's, as the regulator sits at b
        assert mitigation.added_elements() == {("Transformer", "trans_reg_b"): "sub--f"}

    def test_the_regulator_lifts_the_far_end(self, monkeypatch) -> None:
        for line in LATERAL.splitlines():
            dss.Text.Command(line)
        dss.Solution.Solve()
        dss.Circuit.SetActiveBus("c")
        before = dss.Bus.puVmagAngle()[0]
        self._spliced(monkeypatch)
        dss.Solution.Solve()
        dss.Circuit.SetActiveBus("c")
        assert before < 0.95 < dss.Bus.puVmagAngle()[0]


@pytest.mark.needs_data
def test_every_line_regulator_matches_a_line_of_its_feeder() -> None:
    models = smart_ds_root() / (
        f"v1.0/{study.YEAR}/{study.REGION}/{study.SUBREGION}/scenarios/"
        f"{study.SCENARIO}/opendss"
    )
    for name, (line, feeder, _) in mitigation.LINE_REGULATORS.items():
        substation = feeder.split("--")[0]
        lines = (models / substation / feeder / "Lines.dss").read_text().lower()
        assert f"new line.{line} " in lines, name
