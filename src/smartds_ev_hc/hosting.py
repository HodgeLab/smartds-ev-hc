"""Hosting-capacity evaluation: violations over the window, baseline and exclusions.

A :class:`Network` is loaded once per process: the configuration's circuit with every
eligible customer's EV loads at 0 kW, its static topology, attribution, de-energized
islands and base setpoints. Each adoption level is then only a different set of EV
setpoints for :func:`solve_window`; the circuit is never reloaded. Fuses are disabled
on loading: reusing the circuit means that a fuse blown at one adoption level would
stay open for every later one.

Performance indices, all per phase and against **normal** ratings only:

- voltage magnitude, ANSI C84.1 Range A;
- line and transformer loading, normal rating. SMART-DS lines carry OpenDSS's
  default ``EmergAmps=600`` A, which is below the normal rating of every line rated
  over 600 A, so the emergency check stays off (:data:`HC_CONFIG`). Line loading is
  judged on conductors only, overhead lines and underground cables: pad and elbow
  switches, fuses, reclosers, disconnects and breakers are ``Line`` elements in OpenDSS,
  but not part of the index (:func:`is_conductor`).

Each violation carries its serving ``feeder`` and a ``category`` (``feeder`` or
``substation``): each feeder's exit line and the banks are the substation's, which
covers the substation head-segment and bank-loading indices.

**Binding rule**: the network is loaded with the mitigation's modifications, and every
element is judged by a combination of fixed and flexible limits -- an emergency cap,
and at most 4 consecutive and 5 total steps over its normal limit
(:func:`classify_violations`). Nothing is excluded; pairs over normal that pass are
tolerated, and counted and listed for reporting.

**Search**: :class:`LinearSweep` over 0-100% in 5% steps is the primary method;
:class:`Bisection` is a fine-resolution check, valid because the allocation is nested.
:func:`run_realization` evaluates one realization, config and charging scenario, and
:func:`feeder_hc` reads each feeder's HC from the evaluated adoption levels: the last
clean one before the first that binds on an element of that feeder or of the substation.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Protocol
from dataclasses import dataclass, field

import numpy as np
import opendssdirect as dss
import pandas as pd

from smartds_opendss import attribution, circuit, results, topology, violations
from smartds_opendss.config import AnalysisConfig, FeederCase, SubstationCase
from smartds_opendss.customers import residential_customers
from smartds_opendss.profiles import LoadSetpoints, build_load_setpoints, load_refs
from smartds_ev_hc import ev_fleet, ev_loads, ev_profiles, mitigation, study

#: Thresholds for every HC test: Range A, normal ratings only.
HC_CONFIG = AnalysisConfig(emergency_loading_limit=float("inf"))

#: Linecode families of conductors, the only lines the loading index judges: overhead
#: lines and underground cables, single- or three-phase (``3P_OH_AL_ACSR_...``,
#: ``1P_UG_AL_...``, and each feeder's ``3P_OH_Code_*`` substation exit line).
CONDUCTOR_LINECODE = re.compile(r"\dp_(oh|ug)_", re.IGNORECASE)

#: What a violation is identified by when excluding or summarizing: one element and
#: one index, whatever the phase or timestamp.
VIOLATION_KEY = ["element_type", "element", "kind"]

#: The adoption level grid's top, fixed by the one-EV-per-building rule.
MAX_PCT = 100

#: The indices tolerated violations are counted by.
INDEX_GROUPS = ("voltage", "line", "transformer")

_EV_STATS = ["ev_count", "installed_kw", "coincident_peak_kw"]


@dataclass(frozen=True)
class Network:
    """One configuration's circuit, loaded and ready for any EV setpoints."""

    case: FeederCase | SubstationCase
    static: results.Topology
    attribution: attribution.Attribution
    islands: frozenset[str]
    customers: pd.DataFrame
    ev_elements: pd.DataFrame
    base: LoadSetpoints
    #: The Line elements the loading index judges (:func:`is_conductor`).
    conductors: frozenset[str] = frozenset()
    #: What ``load_network``'s ``modify`` changed in the circuit, if anything.
    modifications: pd.DataFrame = field(default_factory=pd.DataFrame)


def load_network(
    case: FeederCase | SubstationCase,
    timestamps: pd.DatetimeIndex,
    modify: Callable[[], pd.DataFrame] | None = None,
) -> Network:
    """Load ``case`` with EV loads for every eligible customer, and its base setpoints.

    Base setpoints are built once here, since profile I/O dominates.
    ``modify`` changes the loaded circuit -- e.g.
    :func:`smartds_ev_hc.mitigation.modify_circuit` -- before its topology and ratings
    are captured, and returns a record of what it changed.
    """
    base = build_load_setpoints(case, load_refs(case), timestamps[0], timestamps[-1])
    circuit.load_feeder(case)
    disable_fuses()
    customers = residential_customers(case)
    elements = ev_loads.add_ev_loads(customers)
    modifications = modify() if modify is not None else pd.DataFrame()
    return Network(
        case=case,
        static=results.capture_topology(),
        attribution=attribution.attribute(case, added=mitigation.added_elements()),
        islands=frozenset(topology.de_energized_buses(topology.build_graph())),
        customers=ev_loads.eligible_customers(customers),
        ev_elements=elements,
        base=base,
        modifications=modifications,
        conductors=conductor_lines(),
    )


def disable_fuses() -> None:
    """Disable every ``Fuse`` control in the loaded circuit, so none can blow."""
    for name in dss.Fuses.AllNames() if dss.Fuses.Count() > 0 else []:
        dss.Text.Command(f"Edit Fuse.{name} enabled=no")


def is_conductor(linecode: str) -> bool:
    """Whether a line with ``linecode`` is an overhead line or underground cable."""
    return CONDUCTOR_LINECODE.match(linecode) is not None


def conductor_lines() -> frozenset[str]:
    """The loaded circuit's conductors, by lower-case Line name."""
    names, handle = set(), dss.Lines.First()
    while handle > 0:
        if is_conductor(dss.Lines.LineCode()):
            names.add(dss.Lines.Name().lower())
        handle = dss.Lines.Next()
    return frozenset(names)


def conductors_only(
    violations: pd.DataFrame, conductors: frozenset[str]
) -> pd.DataFrame:
    """``violations`` without the rows of Line elements that are not conductors."""
    lines = violations.element_type == "Line"
    keep = ~lines | violations.element.astype(str).str.lower().isin(conductors)
    return violations[keep]


def zero_ev(network: Network) -> LoadSetpoints:
    """EV setpoints with every EV load at 0 kW: the 0% adoption."""
    unset = pd.Series(dtype=object)
    return ev_loads.ev_setpoints(network.ev_elements, network.base.kw[[]], unset, unset)


def solve_window(
    network: Network, ev: LoadSetpoints, config: AnalysisConfig = HC_CONFIG
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Solve every step with ``ev`` on top of the base load.

    Returns every violation, tagged with ``feeder`` and ``category``, and the tap log
    (``timestamp, regcontrol, tap``). Voltages on de-energized buses are left out.
    """
    found, _, taps = solve_window_with_emergency(network, ev, config)
    return found, taps


def solve_window_with_emergency(
    network: Network,
    ev: LoadSetpoints,
    config: AnalysisConfig = HC_CONFIG,
    emergency: AnalysisConfig = mitigation.EMERGENCY_CONFIG,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One solve of the window, checked against ``config`` and ``emergency`` both.

    Returns the violations of each, tagged, and the tap log. The emergency check is
    voltage and loading only, which is all the revised limits read
    (:func:`smartds_ev_hc.mitigation.revised_limit_check`).
    """
    found, over_emergency, taps = [], [], []
    for timestamp in circuit.solve_timeseries(network.base.combined(ev)):
        volts = results.extract_bus_voltages(network.static, timestamp)
        volts = volts[~volts.bus.astype(str).isin(network.islands)]
        flows = results.extract_element_flows(network.static, timestamp)
        found.append(violations.find_violations(volts, flows, config))
        over_emergency.append(violations.find_violations(volts, flows, emergency))
        taps.append(results.extract_taps(timestamp))
    return (
        conductors_only(_tagged(found, network), network.conductors),
        conductors_only(_tagged(over_emergency, network), network.conductors),
        pd.concat(taps, ignore_index=True),
    )


def _tagged(parts: list[pd.DataFrame], network: Network) -> pd.DataFrame:
    populated = [part for part in parts if not part.empty] or parts[:1]
    return tag_violations(pd.concat(populated, ignore_index=True), network.attribution)


def tag_violations(
    violations: pd.DataFrame, attributed: attribution.Attribution
) -> pd.DataFrame:
    """Add each violation's serving ``feeder`` and its ``category``.

    ``category`` is ``"substation"`` for the substation's own elements and buses --
    its bank(s), regulators' transformers and bus work, including each feeder's exit
    line -- and ``"feeder"`` for everything else.
    """
    feeder = attribution.feeder_column(violations, attributed)
    return violations.assign(
        feeder=feeder,
        category=np.where(feeder == attribution.SUBSTATION, "substation", "feeder"),
    )


def summarize_violations(violations: pd.DataFrame) -> pd.DataFrame:
    """One row per element and index: when, how often, how badly, on which phases."""
    if violations.empty:
        return pd.DataFrame(
            columns=[
                *VIOLATION_KEY,
                "feeder",
                "category",
                "steps",
                "first",
                "last",
                "worst",
                "limit",
                "phases",
            ]
        )
    excess = (violations.value / violations["limit"] - 1).abs()
    worst = (
        violations.assign(_excess=excess)
        .sort_values("_excess")
        .groupby(VIOLATION_KEY)
        .tail(1)
        .set_index(VIOLATION_KEY)
    )
    grouped = violations.groupby(VIOLATION_KEY)
    return (
        pd.DataFrame(
            {
                "feeder": grouped.feeder.first(),
                "category": grouped.category.first(),
                "steps": grouped.timestamp.nunique(),
                "first": grouped.timestamp.min(),
                "last": grouped.timestamp.max(),
                "worst": worst.value,
                "limit": worst["limit"],
                "phases": grouped.phase.agg(
                    lambda p: " ".join(str(x) for x in sorted(set(p)))
                ),
            }
        )
        .reset_index()
        .sort_values(["category", "feeder", "kind", "element"], ignore_index=True)
    )


# -- the HC search ----------------------------------------------------------------


def index_group(violations: pd.DataFrame) -> pd.Series:
    """Each row's index, one of :data:`INDEX_GROUPS`."""
    kind = violations.kind.map(
        {
            "undervoltage": "voltage",
            "overvoltage": "voltage",
        }
    )
    return kind.fillna(violations.element_type.str.lower())


def classify_violations(
    normal: pd.DataFrame, emergency: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The binding and the tolerated element-index pairs at one adoption.

    Every element is judged by the its limits: a pair binds if it breaks its emergency
    limit at any step, or is over its normal limit for more than 4 consecutive or 5
    total steps (:func:`smartds_ev_hc.mitigation.revised_limit_check`); a pair over its
    normal limit that passes is tolerated. One row per pair, as
    :func:`summarize_violations`, plus its ``index`` and ``longest_run`` over normal.
    """
    summary = summarize_violations(normal)
    if normal.empty:
        judged = summary.assign(
            index=pd.Series(dtype=object), longest_run=0, passes=True
        )
    else:
        checked = mitigation.revised_limit_check(normal, emergency)
        judged = summary.assign(index=index_group(summary)).merge(
            checked[[*VIOLATION_KEY, "longest_run", "passes"]], on=VIOLATION_KEY
        )
    passes = judged.pop("passes").astype(bool)
    return (
        judged[~passes].reset_index(drop=True),
        judged[passes].reset_index(drop=True),
    )


@dataclass(frozen=True)
class HCContext:
    """A configuration's network on one substation, set up once per process."""

    config: str
    substation: str
    network: Network
    #: The element-index pairs tolerated at 0% EVs, as :func:`classify_violations`:
    #: every pair over its normal limit there, since none may bind.
    tolerated_at_zero: pd.DataFrame

    @property
    def subject_feeder(self) -> str:
        """Feeder X of :attr:`substation`."""
        return study.SUBJECT_FEEDERS[self.substation]


def prepare(
    config: str, substation: str, timestamps: pd.DatetimeIndex = study.WINDOW
) -> HCContext:
    """Load ``config``'s network on ``substation`` with the mitigation, and check it at
    0% EVs.

    Every element-index pair over its normal limit at 0% must pass the revised limits
    there, or the mitigation is not feasible for this network and the run stops.
    """
    network = load_network(
        study.network_case(config, substation),
        timestamps,
        modify=mitigation.modify_circuit,
    )
    normal, emergency, _ = solve_window_with_emergency(network, zero_ev(network))
    failing, tolerated = classify_violations(normal, emergency)
    if not failing.empty:
        raise RuntimeError(
            f"{substation} config {config}: {len(failing)} element(s) fail the revised "
            f"limits at 0% EVs, so the mitigation is not feasible: "
            f"{failing.element.tolist()[:5]}"
        )
    return HCContext(
        config=config,
        substation=substation,
        network=network,
        tolerated_at_zero=tolerated,
    )


@dataclass(frozen=True)
class AdoptionLevel:
    """What one adoption level produced: its binding and tolerated violations (as
    :func:`classify_violations`) and, per feeder, its EVs.

    ``ev_stats`` is indexed by feeder: ``ev_count``, ``installed_kw`` (charger
    ratings) and ``coincident_peak_kw`` (the feeder's highest EV kW in any step).
    """

    pct: int
    binding: pd.DataFrame
    tolerated: pd.DataFrame
    ev_stats: pd.DataFrame


def evaluate_adoption(
    context: HCContext,
    fleet: ev_fleet.Fleet,
    pct: int,
    charging: ev_profiles.ChargingStrategy,
) -> AdoptionLevel:
    """Solve one adoption of one realization and find what binds.

    Configs A and B put EVs on feeder X only, by its own allocation order; config C on
    every feeder, by the substation's (via ``ev_customers``). 0% binds nothing, and its
    tolerated pairs are known: :func:`prepare` solved it.
    """
    if pct == 0:
        binding, _ = classify_violations(*_empty_pair())
        return AdoptionLevel(
            0, binding, context.tolerated_at_zero, pd.DataFrame(columns=_EV_STATS)
        )
    scope = None if context.config == "C" else context.subject_feeder
    selected = ev_fleet.ev_customers(fleet, pct, scope)
    timestamps = context.network.base.timestamps
    profiles = ev_profiles.charging_profiles(fleet, selected, timestamps, charging)
    evs = fleet.evs.loc[selected]
    ev = ev_loads.ev_setpoints(
        context.network.ev_elements, profiles.kw, evs.charger_level, evs.leg
    )
    normal, emergency, _ = solve_window_with_emergency(context.network, ev)
    by_feeder = profiles.kw.T.groupby(evs.feeder).sum().T
    stats = pd.DataFrame(
        {
            "ev_count": evs.groupby("feeder").size(),
            "installed_kw": evs.groupby("feeder").charger_kw.sum(),
            "coincident_peak_kw": by_feeder.max(),
        }
    )
    binding, tolerated = classify_violations(normal, emergency)
    return AdoptionLevel(pct, binding, tolerated, stats)


def _empty_pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = [
        "timestamp",
        *VIOLATION_KEY,
        "feeder",
        "category",
        "phase",
        "value",
        "limit",
        "severity",
    ]
    empty = pd.DataFrame(columns=columns)
    return empty, empty


class SearchStrategy(Protocol):
    """Which adoption levels to evaluate, given a test of whether one binds."""

    def search(
        self,
        evaluate: Callable[[int], AdoptionLevel],
        binds: Callable[[AdoptionLevel], bool],
    ) -> dict[int, AdoptionLevel]: ...


@dataclass(frozen=True)
class LinearSweep:
    """Every adoption level on a grid from 0 to 100%, with no early stop."""

    step_pct: int = 5

    def search(self, evaluate, binds) -> dict[int, AdoptionLevel]:
        grid = sorted({*range(0, MAX_PCT + 1, self.step_pct), MAX_PCT})
        return {pct: evaluate(pct) for pct in grid}


@dataclass(frozen=True)
class Bisection:
    """Halve the interval between the last clean and first binding adoption level.

    A fine-resolution check only, valid because allocation is nested. Not used for
    headline results.
    """

    tol_pct: int = 1

    def search(self, evaluate, binds) -> dict[int, AdoptionLevel]:
        points = {0: evaluate(0), MAX_PCT: evaluate(MAX_PCT)}
        if not binds(points[MAX_PCT]):
            return points
        low, high = 0, MAX_PCT
        while high - low > self.tol_pct:
            middle = (low + high) // 2
            points[middle] = evaluate(middle)
            low, high = (low, middle) if binds(points[middle]) else (middle, high)
        return points


def _relevant(adoption_level: AdoptionLevel, feeder: str) -> pd.DataFrame:
    """What binds on ``feeder``'s own elements or on the substation's."""
    binding = adoption_level.binding
    return binding[(binding.feeder == feeder) | (binding.category == "substation")]


def feeder_hc(points: dict[int, AdoptionLevel], feeder: str) -> dict:
    """``feeder``'s HC from the evaluated adoption levels, and what bound it.

    HC is the last evaluated adoption level before the first that binds on the feeder's
    own elements or on the substation's; with none, it is 100% and ``censored``. An
    adoption level registering clean again after one that binds sets ``non_monotone``;
    HC stays below the first binding level.
    """
    order = sorted(points)
    binds = [pct for pct in order if not _relevant(points[pct], feeder).empty]
    first = binds[0] if binds else None
    hc = max(pct for pct in order if first is None or pct < first)
    row = {
        "feeder": feeder,
        "hc_pct": hc,
        "censored": first is None,
        "non_monotone": first is not None
        and any(pct > first and pct not in binds for pct in order),
        "first_substation_violation_pct": next(
            (
                pct
                for pct in order
                if (points[pct].binding.category == "substation").any()
            ),
            None,
        ),
    }
    if first is not None:
        cause = _relevant(points[first], feeder)
        cause = cause.assign(_excess=(cause.worst / cause["limit"] - 1).abs())
        cause = cause.sort_values(["first", "_excess"], ascending=[True, False]).iloc[0]
        row |= {
            "binding_category": cause.category,
            "binding_index": cause.kind,
            "binding_element_type": cause.element_type,
            "binding_element": cause.element,
            "binding_timestamp": cause["first"],
        }
    stats = points[hc].ev_stats
    for column in _EV_STATS:
        row[column] = float(stats[column].get(feeder, 0)) if column in stats else 0.0
    return row | tolerated_counts(points[hc].tolerated, feeder)


def tolerated_counts(tolerated: pd.DataFrame, feeder: str) -> dict:
    """The tolerated element-index pairs on ``feeder``'s own elements and on the
    substation's, by index (``tolerated_feeder_voltage``, ...), and the most steps any
    of them spent over normal (``tolerated_max_steps``)."""
    group = index_group(tolerated)
    scopes = {
        "feeder": tolerated.feeder == feeder,
        "substation": tolerated.category == "substation",
    }
    counts = {
        f"tolerated_{scope}_{index}": int((mask & (group == index)).sum())
        for scope, mask in scopes.items()
        for index in INDEX_GROUPS
    }
    relevant = tolerated.steps[scopes["feeder"] | scopes["substation"]]
    counts["tolerated_max_steps"] = int(relevant.max()) if not relevant.empty else 0
    return counts


@dataclass(frozen=True)
class RealizationResult:
    """One realization's HC rows (one per feeder), its adoption level curve, and every
    tolerated element-index pair at every evaluated adoption level."""

    hc: pd.DataFrame
    curve: pd.DataFrame
    tolerated: pd.DataFrame


def adoption_level_curve(points: dict[int, AdoptionLevel], feeder: str) -> pd.DataFrame:
    """One row per evaluated adoption level: what binds for ``feeder``, and its EVs.

    ``binding_feeder`` and ``binding_substation`` count the binding element-index pairs
    on the feeder's own elements and on the substation's; ``binds`` is whether either
    is non-zero, the test :func:`feeder_hc` applies. The tolerated pairs are counted
    as :func:`tolerated_counts`.
    """
    rows = []
    for pct in sorted(points):
        point = points[pct]
        stats = point.ev_stats
        on_feeder = int((point.binding.feeder == feeder).sum())
        on_substation = int((point.binding.category == "substation").sum())
        rows.append(
            {
                "feeder": feeder,
                "pct": pct,
                "binds": bool(on_feeder or on_substation),
                "binding_feeder": on_feeder,
                "binding_substation": on_substation,
                **{
                    column: (
                        float(stats[column].get(feeder, 0)) if column in stats else 0.0
                    )
                    for column in _EV_STATS
                },
                **tolerated_counts(point.tolerated, feeder),
            }
        )
    return pd.DataFrame(rows)


def run_realization(
    context: HCContext,
    fleet: ev_fleet.Fleet,
    charging: ev_profiles.ChargingStrategy,
    search: SearchStrategy | None = None,
) -> RealizationResult:
    """Each relevant feeder's HC and curve for one realization, config and scenario.

    Configs A and B report feeder X only; config C reports every feeder with EV
    customers, all from one sweep. Adoption levels are evaluated once and shared across
    feeders.
    """
    search = search or LinearSweep()
    evaluated: dict[int, AdoptionLevel] = {}

    def evaluate(pct: int) -> AdoptionLevel:
        if pct not in evaluated:
            evaluated[pct] = evaluate_adoption(context, fleet, pct, charging)
        return evaluated[pct]

    if context.config == "C":
        feeders = sorted(fleet.evs.feeder.unique())
    else:
        feeders = [context.subject_feeder]
    rows, curves = [], []
    for feeder in feeders:
        points = search.search(
            evaluate, lambda point, f=feeder: not _relevant(point, f).empty
        )
        rows.append(feeder_hc(points, feeder))
        curves.append(adoption_level_curve(points, feeder))
    labels = {
        "substation": context.substation,
        "realization": fleet.realization,
        "config": context.config,
        "scenario": charging.name,
    }
    tolerated = [
        point.tolerated.assign(pct=pct)
        for pct, point in sorted(evaluated.items())
        if not point.tolerated.empty
    ]
    return RealizationResult(
        hc=pd.DataFrame(rows).assign(**labels),
        curve=pd.concat(curves, ignore_index=True).assign(**labels),
        tolerated=pd.concat(
            tolerated or [evaluated[min(evaluated)].tolerated.assign(pct=0)],
            ignore_index=True,
        ).assign(**labels),
    )
