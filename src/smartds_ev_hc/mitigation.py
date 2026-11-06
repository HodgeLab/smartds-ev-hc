"""Mitigating the base case's pre-existing violations.

**Network modifications** (:func:`plan_modifications`, :func:`apply_modifications`),
applied to the loaded circuit and never to the dataset:

- Every pad switch, recloser and breaker rated below the line it sits on is upgraded to
  the smallest existing device size of its own kind (``padswitch_3_*``, ``recloser_3_*``,
  ``breaker_13kv_3_*``, ...) that matches or exceeds that line's rating. Fuses are left
  alone.
- A breaker next to a transformer protects that transformer: if it is rated below the
  transformer's ``normhkVA`` current on its side, it is re-rated to that current. No
  catalog breaker is large enough: a 40 MVA bank's main breaker is ``BREAKER_13KV_3``
  (1,200 A) or ``BREAKER_13KV_3_1`` (1,500 A), against 2,037 A.
- Secondary linecodes rated more than 5% away from the manufacturer's figure are
  re-rated to it (:data:`RATING_CORRECTIONS`; overhead XLP, underground direct burial).
  Only the 115 A overhead codes qualify; the other Rucina variants keep SMART-DS's
  ratings.
- Named lines and devices still over their limits after the rules above take another
  linecode from their own feeder (:data:`LINECODE_REPLACEMENTS`). An overloaded primary
  takes the conductor upstream of it, and an overloaded #4 Periwinkle service drop takes
  2/0 Rucina (``1P_OH_AL_2/0_Rucina_2_1``, 300 A).
- Named service transformers still over their limits take the design of a larger
  transformer on their own feeder (:data:`TRANSFORMER_UPGRADES`): its kVA, ``normhkVA``,
  ``emerghkVA``, losses and impedances, all copied from it.
- A line regulator is spliced into a named lateral whose far end is still below its
  voltage limits (:data:`LINE_REGULATORS`), modelled exactly as SMART-DS models one in
  ``p28uhs5_1247--p28udt7557``: a 1:1 transformer at the end of a span, under a
  ``RegControl`` (:data:`REGULATOR_TRANSFORMER`, :data:`REGULATOR_CONTROL`). It is the
  only modification that adds elements; they are declared to attribution through
  :func:`added_elements`.

- Every line gets an emergency rating of :data:`EMERGENCY_FACTOR` (1.25) × its normal
  rating, after the changes above. SMART-DS declares none, so each line otherwise
  carries OpenDSS's default 600 A. The OpenDSS line model documentation gives a
  linecode's ``normamps`` as typically 75-80% of its emergency rating
  (https://opendss.epri.com/LineModelRevision.html).

Every modification but a linecode replacement, transformer upgrade, or regulator
placement  is a rating change, ``Edit Line.<name> normamps=<A>`` or ``emergamps=<A>``.
The device linecodes involved share one impedance, so an upgrade is electrically the
same as swapping the linecode, and it avoids OpenDSS re-reading the line's length units
when a linecode is re-applied to an existing line. A linecode replacement
(``Edit Line.<name> linecode=<code>``) changes impedance as well as rating; it is
applied first, and checked to keep the line's length and units.

**Firm and flexible limits** (:func:`revised_limit_check`), applied to every element.
An element is in breach only if it:

- exceeds its emergency limit at any step -- ANSI Range B for voltage, ``emerghkVA``
  for transformers, the 1.25 × normal emergency rating for lines; or
- exceeds its normal limit for more than :data:`MAX_CONSECUTIVE_STEPS` steps in a row,
  or more than :data:`MAX_TOTAL_STEPS` steps over the window.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import networkx as nx
import numpy as np
import opendssdirect as dss
import pandas as pd

from smartds_opendss import topology
from smartds_opendss.config import AnalysisConfig

#: Device kinds the upgrade rule covers, by element-name prefix. Breakers are covered
#: too, by linecode (:func:`_is_breaker`).
UPGRADED_DEVICES = ("padswitch", "recloser")

#: Linecode -> (corrected normal rating in A, basis). Manufacturer ratings from the
#: issue's finding 2; within 5% of SMART-DS's rating, a linecode is left alone.
RATING_CORRECTIONS = {
    "1P_OH_AL_2/0_Rucina_2": (230.0, "2/0 Al triplex, XLP (SMART-DS 115 A)"),
    "1P_OH_AL_4/0_Zuzara_2": (300.0, "4/0 Al triplex, XLP (SMART-DS 115 A)"),
}

#: Element -> (the linecode it must have, its replacement, why). Each
#: was still over its limits at 0% EVs after the rules above, and each replacement is a
#: linecode of the element's own feeder. An element absent from the loaded circuit is
#: skipped: config A loads one feeder.
LINECODE_REPLACEMENTS = {
    # p15uhs26_1247, feeder X (p15udt24725): a 390 A underground segment carrying 1,570
    # of the feeder's 1,918 buildings, between 595 A overhead line and a 525 A switch.
    "l(r:p15udt24687-p15udt24725)": (
        "3P_UG_AL_350kcmil_3_1",
        "3P_OH_AL_ACSR_477kcmil_Hawk_3",
        "overloaded primary, as the 477 kcmil Hawk line upstream",
    ),
    "padswitch(r:p15udt24687-p15udt24725)p15u_120856": (
        "padswitch_3_2",
        "padswitch_3_11",
        "the feeder's largest pad switch, for the replaced line",
    ),
    # p15uhs26_1247, p15udt16407: both 336 kcmil Merlin lines leaving the feeder head.
    "l(r:p15udt16216-p15udt16407)": (
        "3P_OH_AL_ACSR_336kcmil_Merlin_3",
        "3P_OH_AL_ACSR_1033kcmil_Curlew_3",
        "overloaded primary, as the 1033 kcmil Curlew line upstream",
    ),
    "l(r:p15udt16102-p15udt16407)": (
        "3P_OH_AL_ACSR_336kcmil_Merlin_3",
        "3P_OH_AL_ACSR_1033kcmil_Curlew_3",
        "as the 1033 kcmil Curlew line upstream, with its Merlin neighbour",
    ),
    # #4 Periwinkle service drops over their rating at 0% EVs.
    "l(r:p15udm7413-p15ulv61202)": (  # p15uhs26_1247, p15udt16358
        "1P_OH_AL_4_Periwinkle_2",
        "1P_OH_AL_2/0_Rucina_2_1",
        "overloaded drop: a 35 kW commercial load",
    ),
    "l(r:p15udm24936-p15ulv16810)": (  # p15uhs26_1247, p15udt16407
        "1P_OH_AL_4_Periwinkle_2",
        "1P_OH_AL_2/0_Rucina_2_1",
        "overloaded drop: one 37.5 kW building",
    ),
    "l(r:p15udm41543-p15ulv27259)": (  # p15uhs26_1247, p15udt1771
        "1P_OH_AL_4_Periwinkle_2",
        "1P_OH_AL_2/0_Rucina_2_1",
        "overloaded drop: five buildings",
    ),
    "l(r:p15udt26146lv-p15ulv105194)": (  # p15uhs28_1247, feeder X (p15udt26177)
        "1P_OH_AL_4_Periwinkle_2",
        "1P_OH_AL_2/0_Rucina_2_1",
        "overloaded drop: one 48.7 kW building",
    ),
}

#: Transformer -> (the kVA it must have, the transformer whose design it takes, why).
#: The template is a transformer of the next standard size on the same feeder. As in
#: :data:`LINECODE_REPLACEMENTS`, one absent from the circuit is skipped.
TRANSFORMER_UPGRADES = {
    # p15uhs2_1247, p15udt22868: 29.0 kW from 7 buildings at 15:45, over its 27.5 kVA
    # normal limit for 5 steps in a row. 82 of p15uhs2's 83 single-phase 50 kVA
    # transformers share the template's design.
    "tr(r:p15udt1089-p15udt1089lv)": (
        25.0,
        "tr(r:p15udt1063-p15udt1063lv)",
        "over its rating for 5 steps at 0% EVs",
    ),
}

#: Regulator name -> (the line whose far end it takes, the feeder it serves, why). The
#: line's far bus becomes the regulated bus; the line is re-terminated on a new bus, the
#: regulator's input.
LINE_REGULATORS = {
    # p15uhs28_1247, p15udt26463: past 5.3 km of single-phase #2 Sparrow, 7 buses were
    # below 0.95 pu for 6-9 steps at 0% EVs. p15udt26273 is 2.9 km down the lateral.
    "reg_p15udt26273": (
        "l(r:p15udt26272-p15udt26273)",
        "p15uhs28_1247--p15udt26463",
        "undervoltage at the end of the p15udt26463 lateral at 0% EVs",
    ),
}

REGULATOR_KVA = 10000.0
#: As in SMART-DS's p28uhs5_1247--p28udt7557: 1:1 at 12.47 kV, 10,000 kVA, OpenDSS's
#: default impedance (XHL 7%, %R 0.2% per winding) and taps (+/-10% in 32 steps).
REGULATOR_TRANSFORMER = f"kvs=(12.47, 12.47) kvas=({REGULATOR_KVA}, {REGULATOR_KVA})"
REGULATOR_CONTROL = "winding=2 ptratio=60.0 band=2.4 vreg=123.6"

#: The transformer properties an upgrade copies from its template.
TRANSFORMER_DESIGN = (
    "kVAs",
    "normhkVA",
    "emerghkVA",
    "%noloadloss",
    "%loadloss",
    "%Rs",
    "XHL",
    "XHT",
    "XLT",
)

#: Every line's emergency rating, as a multiple of its normal rating.
EMERGENCY_FACTOR = 1.25

#: The duration rules: over the normal limit for at most 4 consecutive 15-minute
#: steps (1 h), and at most 5 steps (1.25 h, 5.2% of a 24-hour window) in total.
MAX_CONSECUTIVE_STEPS = 4
MAX_TOTAL_STEPS = 5

#: Absolute limits for the revised test: Range B for voltage, and each line's and
#: transformer's emergency rating. Of what a solve against this config reports, voltage
#: rows and overload rows at emergency severity count (:func:`revised_limit_check`).
EMERGENCY_CONFIG = AnalysisConfig.ansi_range_b(emergency_loading_limit=1.0)

_STEP = pd.Timedelta(minutes=15)


@dataclass(frozen=True)
class Modification:
    element: str
    #: "device upgrade", "rating correction" or "linecode replacement" (normal rating),
    #: "emergency rating", "transformer upgrade" (kVA), or "line regulator" (kVA, of
    #: the added regulator).
    rule: str
    linecode: str
    #: The rating the rule changes: normal, or emergency for "emergency rating"; kVA
    #: for "transformer upgrade" or "line regulator"
    before_rating: float
    after_rating: float
    basis: str


def _normal_amps(name: str) -> float:
    dss.Circuit.SetActiveElement(f"Line.{name}")
    return dss.CktElement.NormalAmps()


def _line_codes() -> pd.DataFrame:
    rows, handle = [], dss.LineCodes.First()
    while handle > 0:
        rows.append(
            (
                dss.LineCodes.Name().lower(),
                dss.LineCodes.NormAmps(),
                dss.LineCodes.Phases(),
            )
        )
        handle = dss.LineCodes.Next()
    return pd.DataFrame(rows, columns=["linecode", "amps", "phases"])


def _is_breaker(name: str) -> bool:
    dss.Lines.Name(name)
    return dss.Lines.LineCode().lower().startswith("breaker")


def _is_device(name: str) -> bool:
    """Whether Line ``name`` is a device the upgrade rule covers."""
    return name.startswith(UPGRADED_DEVICES) or _is_breaker(name)


def _protected_line(graph: nx.Graph, edge: tuple[str, str]) -> str | None:
    """The conductor a device sits on: the line at its end with no other branch."""
    for end in edge:
        if graph.degree(end) != 2:
            continue
        (beyond,) = [bus for bus in graph.neighbors(end) if bus not in edge]
        for kind, name in graph.edges[end, beyond]["elements"]:
            if kind == "Line" and not name.startswith("fuse") and not _is_device(name):
                return name
    return None


def _protected_transformer(
    graph: nx.Graph, edge: tuple[str, str]
) -> tuple[str, float] | None:
    """The transformer a device sits next to, and its ``normhkVA`` current on the
    device's side."""
    for end in edge:
        for beyond in graph.neighbors(end):
            if beyond in edge:
                continue
            for kind, name in graph.edges[end, beyond]["elements"]:
                if kind != "Transformer":
                    continue
                dss.Text.Command(f"? Transformer.{name}.normhkVA")
                normhkva = float(dss.Text.Result())
                dss.Circuit.SetActiveElement(f"Transformer.{name}")
                buses = [bus.split(".")[0].lower() for bus in dss.CktElement.BusNames()]
                dss.Transformers.Name(name)
                dss.Transformers.Wdg(buses.index(end) + 1)
                phases = dss.CktElement.NumPhases()
                kv = dss.Transformers.kV() * (np.sqrt(3) if phases > 1 else 1)
                return name, normhkva / kv
    return None


def _replacements(codes: pd.DataFrame, planned: set[str]) -> list[Modification]:
    """The :data:`LINECODE_REPLACEMENTS` that apply to the loaded circuit."""
    present = set(dss.Lines.AllNames())
    amps = codes.set_index("linecode").amps
    found = []
    for name, (current, replacement, reason) in LINECODE_REPLACEMENTS.items():
        if name not in present:
            continue
        if name in planned:
            raise ValueError(f"{name} is both replaced and changed by another rule")
        dss.Lines.Name(name)
        if dss.Lines.LineCode().lower() != current.lower():
            raise ValueError(
                f"{name} has linecode {dss.Lines.LineCode()}, not {current}; "
                f"LINECODE_REPLACEMENTS no longer matches the dataset"
            )
        found.append(
            Modification(
                name,
                "linecode replacement",
                dss.Lines.LineCode(),
                dss.Lines.NormAmps(),
                float(amps[replacement.lower()]),
                f"as {replacement}: {reason}",
            )
        )
    return found


def _transformer_property(name: str, prop: str) -> str:
    dss.Text.Command(f"? Transformer.{name}.{prop}")
    return dss.Text.Result()


def _transformer_upgrades() -> list[Modification]:
    """The :data:`TRANSFORMER_UPGRADES` that apply to the loaded circuit."""
    present = set(dss.Transformers.AllNames())
    found = []
    for name, (kva, template, reason) in TRANSFORMER_UPGRADES.items():
        if name not in present:
            continue
        dss.Transformers.Name(name)
        dss.Transformers.Wdg(1)
        if dss.Transformers.kVA() != kva:
            raise ValueError(
                f"{name} is {dss.Transformers.kVA()} kVA, not {kva}; "
                f"TRANSFORMER_UPGRADES no longer matches the dataset"
            )
        if template not in present or (
            _transformer_property(template, "kVs") != _transformer_property(name, "kVs")
        ):
            raise ValueError(
                f"{template} is not a template for {name}: absent, or "
                f"different winding voltages"
            )
        dss.Transformers.Name(template)
        dss.Transformers.Wdg(1)
        found.append(
            Modification(
                name,
                "transformer upgrade",
                "",
                kva,
                dss.Transformers.kVA(),
                f"as Transformer.{template}: {reason}",
            )
        )
    return found


def _line_regulators() -> list[Modification]:
    """The :data:`LINE_REGULATORS` whose line is in the loaded circuit."""
    present = set(dss.Lines.AllNames())
    found = []
    for name, (line, _, reason) in LINE_REGULATORS.items():
        if line not in present:
            continue
        dss.Lines.Name(line)
        found.append(
            Modification(
                f"trans_{name}",
                "line regulator",
                "",
                0.0,
                REGULATOR_KVA,
                f"regulates {dss.Lines.Bus2()}: {reason}",
            )
        )
    return found


def _add_line_regulator(name: str) -> None:
    """Splice :data:`LINE_REGULATORS` ``name`` in at the far end of its line."""
    line = LINE_REGULATORS[name][0]
    dss.Lines.Name(line)
    bus, *nodes = dss.Lines.Bus2().split(".")
    phases = f".{'.'.join(nodes)}" if nodes else ""
    regulator_in = f"{bus}_{name}_in"
    dss.Circuit.SetActiveBus(bus)
    kv_ln = dss.Bus.kVBase()
    for command in (
        f"Edit Line.{line} bus2={regulator_in}{phases}",
        f"New Transformer.trans_{name} phases={dss.Lines.Phases()} windings=2 "
        f"buses=({regulator_in}{phases}, {bus}{phases}) {REGULATOR_TRANSFORMER}",
        f"New RegControl.{name} transformer=trans_{name} {REGULATOR_CONTROL}",
        # The engine holds the new bus only once its bus list is rebuilt; no solve,
        # so no control acts before the run.
        "MakeBusList",
        f"SetkVBase bus={regulator_in} kVLN={kv_ln}",
    ):
        dss.Text.Command(command)
    # At the regulated bus, as SMART-DS places one (its input bus ~6 m away).
    dss.Circuit.SetActiveBus(bus)
    x, y = dss.Bus.X(), dss.Bus.Y()
    dss.Circuit.SetActiveBus(regulator_in)
    dss.Bus.X(x)
    dss.Bus.Y(y)


def added_elements() -> dict[tuple[str, str], str]:
    """The elements the modifications added to the loaded circuit, with their feeder,
    for :func:`smartds_opendss.attribution.attribute`'s ``added``."""
    present = set(dss.Transformers.AllNames())
    return {
        ("Transformer", f"trans_{name}"): feeder
        for name, (_, feeder, _) in LINE_REGULATORS.items()
        if f"trans_{name}" in present
    }


def plan_modifications() -> list[Modification]:
    """The modifications for the circuit currently loaded, without applying them."""
    graph = topology.build_graph(require_coordinates=False)
    codes = _line_codes()
    planned = []
    for u, v, data in graph.edges(data=True):
        for kind, name in data["elements"]:
            if kind != "Line" or not _is_device(name):
                continue
            bank = _protected_transformer(graph, (u, v)) if _is_breaker(name) else None
            if bank is not None:
                mine, (transformer, needed) = _normal_amps(name), bank
                if mine < needed:
                    dss.Lines.Name(name)
                    planned.append(
                        Modification(
                            name,
                            "device upgrade",
                            dss.Lines.LineCode(),
                            mine,
                            float(needed),
                            f"normhkVA current of Transformer.{transformer}",
                        )
                    )
                continue
            protected = _protected_line(graph, (u, v))
            if protected is None:
                continue
            mine, needed = _normal_amps(name), _normal_amps(protected)
            if mine >= needed:
                continue
            dss.Lines.Name(name)
            # A device's size family is its linecode up to its phase count:
            # padswitch_3_1 belongs to padswitch_3, breaker_13kv_3_1 to breaker_13kv_3.
            parts = dss.Lines.LineCode().lower().split("_")
            phase_part = next(i for i, part in enumerate(parts) if part.isdigit())
            family = "_".join(parts[: phase_part + 1])
            sizes = codes[
                codes.linecode.str.match(rf"{re.escape(family)}(_\d+)?$")
                & (codes.phases == dss.Lines.Phases())
                & (codes.amps >= needed)
            ].sort_values("amps")
            if sizes.empty:
                raise LookupError(
                    f"no {family} size of at least {needed:.0f} A for {name}"
                )
            chosen = sizes.iloc[0]
            planned.append(
                Modification(
                    name,
                    "device upgrade",
                    dss.Lines.LineCode(),
                    mine,
                    float(chosen.amps),
                    f"as {chosen.linecode}, for {protected} ({needed:.0f} A)",
                )
            )
    handle = dss.Lines.First()
    while handle > 0:
        code = dss.Lines.LineCode()
        match = next((k for k in RATING_CORRECTIONS if k.lower() == code.lower()), None)
        if match is not None:
            amps, basis = RATING_CORRECTIONS[match]
            planned.append(
                Modification(
                    dss.Lines.Name(),
                    "rating correction",
                    match,
                    dss.Lines.NormAmps(),
                    amps,
                    basis,
                )
            )
        handle = dss.Lines.Next()
    planned += _replacements(codes, {m.element.lower() for m in planned})
    planned += _transformer_upgrades()
    planned += _line_regulators()
    # Every line's emergency rating, from its normal rating after the changes above.
    normal = {
        m.element.lower(): m.after_rating
        for m in planned
        if m.rule not in ("transformer upgrade", "line regulator")
    }
    handle = dss.Lines.First()
    while handle > 0:
        name = dss.Lines.Name()
        rating = normal.get(name.lower(), dss.Lines.NormAmps())
        planned.append(
            Modification(
                name,
                "emergency rating",
                dss.Lines.LineCode(),
                dss.Lines.EmergAmps(),
                EMERGENCY_FACTOR * rating,
                f"{EMERGENCY_FACTOR} x normal rating ({rating:.0f} A)",
            )
        )
        handle = dss.Lines.Next()
    return planned


def apply_modifications(modifications: list[Modification]) -> None:
    """Replace each replaced line's linecode, then set normal ratings, then emergency
    ratings, which are derived from them. Only a linecode replacement changes impedance.
    """
    order = {
        "linecode replacement": 0,
        "transformer upgrade": 0,
        "emergency rating": 2,
        "line regulator": 3,
    }
    for change in sorted(modifications, key=lambda m: order.get(m.rule, 1)):
        if change.rule == "line regulator":
            _add_line_regulator(change.element.removeprefix("trans_"))
            continue
        if change.rule == "transformer upgrade":
            template = TRANSFORMER_UPGRADES[change.element][1]
            design = " ".join(
                f"{prop}={_transformer_property(template, prop)}"
                for prop in TRANSFORMER_DESIGN
            )
            dss.Text.Command(f"Edit Transformer.{change.element} {design}")
            continue
        if change.rule == "linecode replacement":
            _replace_linecode(change.element, LINECODE_REPLACEMENTS[change.element][1])
            continue
        rating = "emergamps" if change.rule == "emergency rating" else "normamps"
        dss.Text.Command(f"Edit Line.{change.element} {rating}={change.after_rating}")


def _replace_linecode(name: str, linecode: str) -> None:
    """Give Line ``name`` ``linecode``, checking it keeps its length and units."""
    dss.Lines.Name(name)
    before = (dss.Lines.Length(), dss.Lines.Units())
    dss.Text.Command(f"Edit Line.{name} linecode={linecode}")
    dss.Lines.Name(name)
    if (dss.Lines.Length(), dss.Lines.Units()) != before:
        raise RuntimeError(
            f"replacing {name}'s linecode changed its length or units: {before} -> "
            f"{(dss.Lines.Length(), dss.Lines.Units())}"
        )


def modify_circuit() -> pd.DataFrame:
    """Plan and apply the modifications to the loaded circuit; return what changed."""
    planned = plan_modifications()
    apply_modifications(planned)
    columns = list(Modification.__annotations__)
    return pd.DataFrame([vars(m) for m in planned], columns=columns)


def _longest_run(timestamps: pd.Series) -> int:
    steps = np.sort(timestamps.unique())
    if len(steps) == 0:
        return 0
    breaks = np.flatnonzero(np.diff(steps) != _STEP.to_timedelta64())
    edges = np.concatenate(([0], breaks + 1, [len(steps)]))
    return int(np.diff(edges).max())


def revised_limit_check(normal: pd.DataFrame, emergency: pd.DataFrame) -> pd.DataFrame:
    """The revised test for each element and index that violates its normal limit.

    ``normal`` and ``emergency`` are step-level violations from the same solve, against
    the HC limits and :data:`EMERGENCY_CONFIG` respectively. One row per element and
    index: steps over normal, the longest run, whether an emergency limit is broken,
    and ``passes``.
    """
    key = ["element_type", "element", "kind"]
    rows = []
    voltage = emergency.kind.isin(["undervoltage", "overvoltage"])
    overload = (emergency.kind == "overload") & (emergency.severity == "emergency")
    hard = emergency[voltage | overload]
    hard_keys = set(map(tuple, hard[key].drop_duplicates().to_numpy()))
    for values, group in normal.groupby(key):
        total = int(group.timestamp.nunique())
        run = _longest_run(group.timestamp)
        breach = values in hard_keys
        rows.append(
            {
                **dict(zip(key, values)),
                "feeder": group.feeder.iloc[0],
                "steps_over_normal": total,
                "longest_run": run,
                "emergency_breach": breach,
                "passes": not breach
                and run <= MAX_CONSECUTIVE_STEPS
                and total <= MAX_TOTAL_STEPS,
            }
        )
    columns = [
        *key,
        "feeder",
        "steps_over_normal",
        "longest_run",
        "emergency_breach",
        "passes",
    ]
    return pd.DataFrame(rows, columns=columns)
