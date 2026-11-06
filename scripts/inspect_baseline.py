#!/usr/bin/env python3
"""Explain each pre-existing (0% EV) violation in its network context.

Reads ``baseline_violations.csv`` (``baseline_violations.py``), re-solves the window
at 0% EVs for configs A and B (C is B's network), and groups the violating elements:

- a **section** is the run of elements in series with a violating element: reached
  through buses with exactly two connections, so all carry the same current;
- a **group** joins sections that lie on one path from the feeder head and carry the
  same current to within ``SAME_CURRENT`` -- e.g. pad-mounted switchgear in a row
  along the trunk, whose buses also feed fuse taps.

Per group: the violating elements and their ratings, the other members of their
sections (ratings and loading at the same step), the worst loading and when, and the
load and customers downstream. Per undervoltage bus: the voltage at the head, the last
primary bus and the first secondary bus on its path, to locate the drop.

Writes ``baseline_groups.csv`` and ``baseline_buses.csv`` next to the baseline.

    inspect_baseline.py --substation p15uhs26_1247 \
        --baseline results/hc/p15uhs26_1247/baseline
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import opendssdirect as dss
import pandas as pd

from smartds_opendss import circuit, results, topology
from smartds_ev_hc import hosting, study

PRIMARY_MIN_KV_BASE = 1.0
#: Relative current difference within which sections on one path form a group.
SAME_CURRENT = 0.02


def element_class(element_type: str, name: str) -> str:
    if element_type == "Transformer":
        return "transformer"
    for prefix in ("padswitch", "recloser", "fuse", "breaker", "switch"):
        if name.startswith(prefix):
            return prefix
    return "line"


def source_bus() -> str:
    dss.Vsources.First()
    dss.Circuit.SetActiveElement(f"Vsource.{dss.Vsources.Name()}")
    return dss.CktElement.BusNames()[0].split(".")[0].lower()


def series_section(graph: nx.Graph, edge: tuple[str, str]) -> list[tuple[str, str]]:
    """``edge`` and every edge in series with it, through buses of degree 2."""
    section = [edge]
    for start, came_from in ((edge[0], edge[1]), (edge[1], edge[0])):
        bus, previous = start, came_from
        while graph.degree(bus) == 2:
            (nxt,) = [n for n in graph.neighbors(bus) if n != previous]
            section.append((bus, nxt))
            previous, bus = bus, nxt
    return section


def inspect(
    config: str, substation: str, baseline: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    network = hosting.load_network(study.network_case(config, substation), study.WINDOW)
    graph = topology.build_graph()
    graph.remove_nodes_from(network.islands)
    root = source_bus()
    tree = nx.bfs_tree(graph, root)  # radial: every bus's parent is toward the source
    kv_base = network.static.nodes.groupby("bus", observed=True).kv_base.first()
    feeder_of = network.attribution.buses

    edge_of = {
        element: (u, v)
        for u, v, data in graph.edges(data=True)
        for element in data["elements"]
    }
    load_bus, handle = {}, dss.Loads.First()
    while handle > 0:
        dss.Circuit.SetActiveElement(f"Load.{dss.Loads.Name()}")
        load_bus[dss.Loads.Name().lower()] = dss.CktElement.BusNames()[0].split(".")[0]
        handle = dss.Loads.Next()
    customers_on = network.customers.groupby("bus").size()

    rows = baseline[baseline.config == config]
    branch_rows = rows[rows.element_type != "Bus"]
    sections = {}
    for row in branch_rows.itertuples(index=False):
        section = series_section(graph, edge_of[(row.element_type, row.element)])
        key = frozenset(frozenset(edge) for edge in section)
        sections.setdefault(key, {"edges": section, "rows": [], "feeder": row.feeder})
        sections[key]["rows"].append(row)

    members = {
        element
        for entry in sections.values()
        for u, v in entry["edges"]
        for element in graph.edges[u, v]["elements"]
    }
    member_names = {name for _, name in members}
    bad_buses = list(rows[rows.element_type == "Bus"].element)
    paths = {bus: nx.shortest_path(tree, root, bus) for bus in bad_buses}
    path_buses = {b for path in paths.values() for b in path}

    flows, volts = [], []
    ev = hosting.zero_ev(network)
    for timestamp in circuit.solve_timeseries(network.base.combined(ev)):
        f = results.extract_element_flows(network.static, timestamp)
        flows.append(f[f.element.astype(str).isin(member_names) & (f.phase > 0)])
        v = results.extract_bus_voltages(network.static, timestamp)
        volts.append(v[v.bus.astype(str).isin(path_buses) & (v.phase > 0)])
    flows = pd.concat(flows, ignore_index=True)
    for column in ("element_type", "element"):
        flows[column] = flows[column].astype(str)
    # One loading figure per element and step: the worst phase and terminal.
    keys = ["timestamp", "element_type", "element"]
    per_step = flows.groupby(keys, observed=True).agg(
        amps=("i_amps", "max"),
        norm_amps=("norm_amps", "first"),
        rating_kva=("rating_kva", "first"),
        loading=("loading", "max"),
    )
    volts = pd.concat(volts, ignore_index=True)
    volts["bus"] = volts.bus.astype(str)
    base_kw = network.base.kw.rename(columns=str.lower)

    def rating(element_type: str, values: pd.Series) -> str:
        if element_type == "Transformer":
            return f"{values.rating_kva:.1f} kVA"
        return f"{values.norm_amps:.0f} A"

    def child(edge: tuple[str, str]) -> str:
        """The end of ``edge`` away from the source."""
        return edge[1] if tree.has_edge(*edge) else edge[0]

    def downstream(edge: tuple[str, str]) -> set[str]:
        return {child(edge)} | nx.descendants(tree, child(edge))

    def kw_on(buses: set[str], at: pd.Timestamp) -> float:
        names = [n for n, b in load_bus.items() if b in buses]
        return float(base_kw.loc[at, base_kw.columns.intersection(names)].sum())

    # Describe each section at its worst violating step.
    described = []
    for entry in sections.values():
        worst = max(entry["rows"], key=lambda r: r.worst)
        own = per_step.xs((worst.element_type, worst.element), level=[1, 2])
        at = own.loading.idxmax()
        now = per_step.loc[at]
        section_elements = [
            element
            for u, v in entry["edges"]
            for element in graph.edges[u, v]["elements"]
        ]
        violating = sorted({(r.element_type, r.element) for r in entry["rows"]})
        others = [e for e in section_elements if e not in violating and e in now.index]
        far = downstream(edge_of[(worst.element_type, worst.element)])
        feeder_buses = {b for b, f in feeder_of.items() if f == entry["feeder"]}
        described.append(
            {
                "feeder": entry["feeder"],
                "level": (
                    "primary"
                    if max(kv_base.get(b, 0) for e in entry["edges"] for b in e)
                    >= PRIMARY_MIN_KV_BASE
                    else "secondary"
                ),
                "violating": violating,
                "violating_text": "; ".join(
                    f"{element_class(t, n)} {n} [{rating(t, now.loc[(t, n)])}, "
                    f"{now.loc[(t, n)].loading:.3f}]"
                    for t, n in violating
                ),
                "others_text": "; ".join(
                    f"{element_class(t, n)} [{rating(t, now.loc[(t, n)])}, "
                    f"{now.loc[(t, n)].loading:.3f}]"
                    for t, n in others
                ),
                "worst_loading": float(worst.worst),
                "steps": int(max(r.steps for r in entry["rows"])),
                "worst_at": at,
                "amps": float(now.loc[(worst.element_type, worst.element)].amps),
                "downstream_customers": int(customers_on.reindex(list(far)).sum()),
                "downstream_kw": kw_on(far, at),
                "downstream_share": kw_on(far, at) / max(kw_on(feeder_buses, at), 1e-9),
                "anchor": edge_of[(worst.element_type, worst.element)],
            }
        )

    # Join sections on one root path that carry the same current.
    order = sorted(range(len(described)), key=lambda i: -described[i]["downstream_kw"])
    group_of = {}
    for i in order:
        a = described[i]
        for j in order:
            if j == i or j not in group_of:
                continue
            b = described[j]
            a_bus, b_bus = child(a["anchor"]), child(b["anchor"])
            on_path = b_bus in nx.ancestors(tree, a_bus) or a_bus in nx.descendants(
                tree, b_bus
            )
            larger = max(a["amps"], b["amps"])
            same = abs(a["amps"] - b["amps"]) <= SAME_CURRENT * larger
            if a["feeder"] == b["feeder"] and on_path and same:
                group_of[i] = group_of[j]
                break
        group_of.setdefault(i, len(set(group_of.values())) + 1)

    groups = []
    for number in sorted(set(group_of.values())):
        parts = [described[i] for i in order if group_of[i] == number]
        lead = parts[0]
        groups.append(
            {
                "config": config,
                "feeder": lead["feeder"],
                "group": number,
                "level": lead["level"],
                "violating_elements": sum(len(p["violating"]) for p in parts),
                "worst_loading": max(p["worst_loading"] for p in parts),
                "steps": max(p["steps"] for p in parts),
                "worst_at": lead["worst_at"],
                "amps": lead["amps"],
                "downstream_customers": lead["downstream_customers"],
                "downstream_kw": lead["downstream_kw"],
                "downstream_share": lead["downstream_share"],
                "violating": " || ".join(p["violating_text"] for p in parts),
                "in_series_not_violating": " || ".join(
                    p["others_text"] for p in parts if p["others_text"]
                ),
            }
        )

    buses = []
    for row in rows[rows.element_type == "Bus"].itertuples(index=False):
        at = pd.Timestamp(row.first)
        v = volts[volts.timestamp == at].groupby("bus").v_pu.min()
        path = paths[row.element]
        primary = [b for b in path if kv_base.get(b, 0) >= PRIMARY_MIN_KV_BASE]
        secondary = [b for b in path if kv_base.get(b, 0) < PRIMARY_MIN_KV_BASE]
        head = next(b for b in path if feeder_of.get(b) == row.feeder)
        buses.append(
            {
                "config": config,
                "feeder": row.feeder,
                "bus": row.element,
                "worst_v_pu": row.worst,
                "steps": row.steps,
                "at": at,
                "v_feeder_head": v.get(head, np.nan),
                "v_last_primary": v.get(primary[-1], np.nan) if primary else np.nan,
                "v_first_secondary": (
                    v.get(secondary[0], np.nan) if secondary else np.nan
                ),
                "v_bus": v.get(row.element, np.nan),
                "secondary_spans": len(secondary) - 1,
            }
        )
    return pd.DataFrame(groups), pd.DataFrame(buses)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--substation", choices=study.SUBSTATIONS, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args(argv)
    baseline = pd.read_csv(args.baseline / "baseline_violations.csv")

    parts = [inspect(config, args.substation, baseline) for config in ("A", "B")]
    groups = pd.concat([g for g, _ in parts], ignore_index=True)
    buses = pd.concat([b for _, b in parts], ignore_index=True)
    groups.to_csv(args.baseline / "baseline_groups.csv", index=False)
    buses.to_csv(args.baseline / "baseline_buses.csv", index=False)

    for _, g in groups.iterrows():
        label = "B/C" if g.config == "B" else g.config
        print(
            f"\n[{label}] {g.feeder.split('--')[1]} group {g.group}: {g.level}, "
            f"{g.violating_elements} violating, worst {g.worst_loading:.3f} at "
            f"{g.worst_at:%m-%d %H:%M} ({g.steps} steps), {g.amps:.0f} A; downstream "
            f"{g.downstream_customers} customers, {g.downstream_kw:.0f} kW "
            f"({g.downstream_share:.1%} of feeder)"
        )
        print(f"    violating: {g.violating}")
        if g.in_series_not_violating:
            print(f"    in series: {g.in_series_not_violating}")
    if len(buses):
        print("\nundervoltage buses (voltage along the path from the feeder head):")
        print(buses.to_string(index=False, float_format="%.4f"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
