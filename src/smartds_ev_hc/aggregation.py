"""Merging the Monte Carlo's per-task outputs into HC results.

Pure pandas and numpy over ``scripts/run_hc.py``'s ``hc_*.parquet`` files; no engine.

- :func:`distributions`: per config, scenario and feeder, the statistics for each HC
  metric. Statistics include mean, standard deviation, coefficient of variation, and
  percentiles. :func:`groups` counts realizations, censored ones, and those bound by a
  substation index. :func:`binding` gives the distribution of what bound HC: element,
  index and timestamp.
- :func:`paired_differences`: A−B and B−C on feeder X, matched by realization id, not
  row order; :func:`paired_summary` gives their standard errors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from smartds_ev_hc import study

#: Per-realization quantities summarized: HC itself, and the EV figures at HC.
METRICS = ["hc_pct", "ev_count", "installed_kw", "coincident_peak_kw"]
PERCENTILES = [5, 10, 50, 90]
#: Unique indices for the HC results
_GROUP = ["config", "scenario", "feeder"]
_ROW_KEY = ["config", "scenario", "realization", "feeder"]
#: What bound each realization's HC, as :func:`smartds_ev_hc.hosting.feeder_hc`.
BINDING = ["binding_element", "binding_index", "binding_timestamp"]
#: The value a censored realization, which nothing bound, is counted under.
CENSORED = "(censored)"
#: (name, minuend config, subtrahend config) for the paired differences.
PAIRS = [("A-B", "A", "B"), ("B-C", "B", "C")]


def load(results: Path) -> pd.DataFrame:
    """Every ``hc_*.parquet`` under ``results`` in one frame, checked.

    Raises if a realization appears twice for the same config, scenario and feeder:
    two tasks ran the same block, and averaging both would double-count it.
    """
    files = sorted(results.glob("*/*/hc_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no hc_*.parquet under {results}/<scenario>/<config>/")
    hc = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
    duplicated = hc.duplicated(_ROW_KEY, keep=False)
    if duplicated.any():
        sample = hc.loc[duplicated, _ROW_KEY].drop_duplicates().head(5)
        raise ValueError(
            f"{int(duplicated.sum())} rows repeat a realization; overlapping blocks?\n"
            f"{sample.to_string(index=False)}"
        )
    return hc.sort_values(_ROW_KEY, ignore_index=True)


def missing_realizations(hc: pd.DataFrame) -> pd.DataFrame:
    """Per config and scenario: how many realizations, and any gaps in their ids."""
    rows = []
    for (config, scenario), group in hc.groupby(["config", "scenario"]):
        ids = np.sort(group.realization.unique())
        gaps = sorted(set(range(ids.max() + 1)) - set(ids))
        rows.append(
            {
                "config": config,
                "scenario": scenario,
                "realizations": len(ids),
                "highest_id": int(ids.max()),
                "missing": len(gaps),
                "first_missing": gaps[:10],
            }
        )
    return pd.DataFrame(rows)


def _statistics(values: np.ndarray) -> dict[str, float]:
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
    stats = {"mean": mean, "sd": sd, "cv": sd / mean}
    for p in PERCENTILES:
        stats[f"p{p}"] = float(np.percentile(values, p))
    return stats


def distributions(hc: pd.DataFrame) -> pd.DataFrame:
    """Long table: config, scenario, feeder, metric, statistic, value, n_samples.

    Censored realizations stay in at their 100% value.
    """
    rows = []
    for keys, group in hc.groupby(_GROUP):
        for metric in METRICS:
            values = group[metric].to_numpy(float)
            point = _statistics(values)
            for statistic, value in point.items():
                rows.append(
                    {
                        **dict(zip(_GROUP, keys)),
                        "metric": metric,
                        "statistic": statistic,
                        "value": value,
                        "n": len(values),
                    }
                )
    return pd.DataFrame(rows)


def groups(hc: pd.DataFrame) -> pd.DataFrame:
    """Per config, scenario and feeder: realizations, censored, substation-bound."""

    def summarize(group: pd.DataFrame) -> pd.Series:
        substation = group.binding_category.eq("substation")
        return pd.Series(
            {
                "realizations": len(group),
                "censored": int(group.censored.sum()),
                "bound_by_substation": int(substation.sum()),
                "share_bound_by_substation": float(substation.mean()),
                "non_monotone": int(group.non_monotone.sum()),
            }
        )

    return hc.groupby(_GROUP).apply(summarize, include_groups=False).reset_index()


def binding(hc: pd.DataFrame) -> pd.DataFrame:
    """Long table: config, scenario, feeder, attribute, value, count, share.

    For each of :data:`BINDING`, how many realizations each value bound, most first.
    Censored realizations count under :data:`CENSORED`, so each attribute's shares sum
    to 1. Values are strings (a timestamp as ``YYYY-MM-DD HH:MM:SS``).
    """
    rows = []
    for keys, group in hc.groupby(_GROUP):
        for attribute in BINDING:
            values = group[attribute].astype(str).where(~group.censored, CENSORED)
            counts = values.value_counts()
            for value, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
                rows.append(
                    {
                        **dict(zip(_GROUP, keys)),
                        "attribute": attribute,
                        "value": value,
                        "count": int(count),
                        "share": count / len(group),
                    }
                )
    return pd.DataFrame(rows)


def paired_differences(hc: pd.DataFrame, feeder: str) -> pd.DataFrame:
    """A−B and B−C per realization on ``feeder``, matched by realization id only.

    A realization present in one configuration and not the other is left out of that
    pair, never matched to another id. One row per pair, scenario and realization, with
    the difference of each metric.
    """
    own = hc[hc.feeder == feeder]
    rows = []
    for name, left, right in PAIRS:
        for scenario in sorted(own.scenario.unique()):
            a = own[(own.config == left) & (own.scenario == scenario)]
            b = own[(own.config == right) & (own.scenario == scenario)]
            matched = a.merge(b, on="realization", suffixes=("_l", "_r"))
            if matched.empty:
                continue
            frame = pd.DataFrame(
                {
                    "pair": name,
                    "scenario": scenario,
                    "feeder": feeder,
                    "realization": matched.realization,
                }
            )
            for metric in METRICS:
                frame[metric] = matched[f"{metric}_l"] - matched[f"{metric}_r"]
            rows.append(frame)
    if not rows:
        columns = ["pair", "scenario", "feeder", "realization", *METRICS]
        return pd.DataFrame(columns=columns)
    return pd.concat(rows, ignore_index=True).sort_values(
        ["pair", "scenario", "realization"], ignore_index=True
    )


def paired_summary(differences: pd.DataFrame) -> pd.DataFrame:
    """Mean, standard deviation, standard error and percentiles of each difference."""
    rows = []
    keys = ["pair", "scenario", "feeder"]
    for (pair, scenario, feeder), group in differences.groupby(keys):
        for metric in METRICS:
            values = group[metric].to_numpy(float)
            stats = _statistics(values)
            n = len(values)
            se = stats["sd"] / np.sqrt(n) if n > 1 else np.nan
            rows.append(
                {
                    "pair": pair,
                    "scenario": scenario,
                    "feeder": feeder,
                    "metric": metric,
                    "n": n,
                    **stats,
                    "se": se,
                }
            )
    return pd.DataFrame(rows)
