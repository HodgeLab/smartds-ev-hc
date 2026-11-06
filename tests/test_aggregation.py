"""Tests for the Monte Carlo aggregation. Synthetic data only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from smartds_ev_hc import aggregation, study

X = study.SUBJECT_FEEDERS["p15uhs26_1247"]
Y = "p15uhs26_1247--p15udt16407"


def _row(config, realization, hc_pct, feeder=X, scenario="unmanaged", **extra) -> dict:
    row = {
        "config": config,
        "scenario": scenario,
        "realization": realization,
        "feeder": feeder,
        "hc_pct": hc_pct,
        "censored": hc_pct == 100,
        "non_monotone": False,
        "binding_category": "feeder",
        "ev_count": hc_pct * 10.0,
        "installed_kw": hc_pct * 70.0,
        "coincident_peak_kw": hc_pct * 30.0,
    }
    return row | extra


def _frame(rows) -> pd.DataFrame:
    return pd.DataFrame(rows)


class TestPairing:
    def test_differences_match_realization_ids_not_row_order(self) -> None:
        # B is shuffled, lacks realization 2 and has an unmatched 5. Pairing by row
        # order would subtract the wrong realizations.
        hc = _frame(
            [_row("A", r, v) for r, v in [(0, 10), (1, 20), (2, 30), (3, 40)]]
            + [_row("B", r, v) for r, v in [(3, 5), (1, 15), (0, 0), (5, 99)]]
        )
        found = aggregation.paired_differences(hc, X)
        a_b = found[found.pair == "A-B"].set_index("realization").hc_pct
        assert a_b.to_dict() == {0: 10, 1: 5, 3: 35}

    def test_b_minus_c_uses_feeder_x_only(self) -> None:
        hc = _frame(
            [_row("B", 0, 40), _row("B", 1, 50)]
            + [_row("C", 0, 30), _row("C", 1, 20), _row("C", 0, 90, feeder=Y)]
        )
        found = aggregation.paired_differences(hc, X)
        b_c = found[found.pair == "B-C"].set_index("realization").hc_pct
        assert b_c.to_dict() == {0: 10, 1: 30}

    def test_scenarios_are_never_mixed(self) -> None:
        hc = _frame([_row("A", 0, 50, scenario="tou"), _row("B", 0, 10)])
        assert aggregation.paired_differences(hc, X).empty

    def test_standard_error_of_the_differences(self) -> None:
        hc = _frame(
            [_row("A", r, v) for r, v in enumerate([10, 20, 30, 50])]
            + [_row("B", r, 0) for r in range(4)]
        )
        summary = aggregation.paired_summary(aggregation.paired_differences(hc, X))
        row = summary[(summary.pair == "A-B") & (summary.metric == "hc_pct")].iloc[0]
        values = np.array([10, 20, 30, 50])
        assert row.n == 4 and row["mean"] == pytest.approx(27.5)
        assert row.se == pytest.approx(values.std(ddof=1) / 2)


class TestLoad:
    def _write(self, tmp_path, rows, name) -> None:
        folder = tmp_path / "unmanaged" / "A"
        folder.mkdir(parents=True, exist_ok=True)
        _frame(rows).to_parquet(folder / name, index=False)

    def test_merges_every_task_file(self, tmp_path) -> None:
        self._write(tmp_path, [_row("A", 0, 10)], "hc_r0000-0000.parquet")
        self._write(tmp_path, [_row("A", 1, 20)], "hc_r0001-0001.parquet")
        assert aggregation.load(tmp_path).realization.tolist() == [0, 1]

    def test_a_realization_in_two_files_raises(self, tmp_path) -> None:
        self._write(tmp_path, [_row("A", 0, 10)], "hc_r0000-0000.parquet")
        self._write(tmp_path, [_row("A", 0, 10)], "hc_r0000-0009.parquet")
        with pytest.raises(ValueError, match="repeat a realization"):
            aggregation.load(tmp_path)

    def test_gaps_in_the_ids_are_reported(self) -> None:
        hc = _frame([_row("A", r, 10) for r in (0, 1, 4)])
        row = aggregation.missing_realizations(hc).iloc[0]
        assert (row.realizations, row.missing, row.first_missing) == (3, 2, [2, 3])


class TestDistributions:
    def test_statistics(self) -> None:
        values = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        hc = _frame([_row("A", r, v) for r, v in enumerate(values)])
        table = aggregation.distributions(hc)
        table = table.set_index(["metric", "statistic"])
        assert table.loc[("hc_pct", "mean"), "value"] == pytest.approx(55)
        assert table.loc[("hc_pct", "p50"), "value"] == pytest.approx(55)
        assert table.loc[("hc_pct", "p10"), "value"] == pytest.approx(19)

    def test_censored_substation_and_non_monotone_counts(self) -> None:
        hc = _frame(
            [
                _row("A", 0, 100),
                _row("A", 1, 40, binding_category="substation"),
                _row("A", 2, 30, non_monotone=True),
            ]
        )
        row = aggregation.groups(hc).iloc[0]
        assert (
            row.realizations,
            row.censored,
            row.bound_by_substation,
            row.non_monotone,
        ) == (3, 1, 1, 1)
        assert row.share_bound_by_substation == pytest.approx(1 / 3)


class TestBinding:
    def _hc(self) -> pd.DataFrame:
        t = pd.Timestamp("2018-07-09 15:30")
        bound = {"binding_index": "overload", "binding_timestamp": t}
        return _frame(
            [
                _row("A", 0, 40, binding_element="tr1", **bound),
                _row("A", 1, 50, binding_element="tr1", **bound),
                _row(
                    "A",
                    2,
                    60,
                    binding_element="l2",
                    binding_index="undervoltage",
                    binding_timestamp=t + pd.Timedelta("15min"),
                ),
                _row(
                    "A",
                    3,
                    100,
                    binding_element=None,
                    binding_index=None,
                    binding_timestamp=pd.NaT,
                ),
            ]
        )

    def test_counts_and_shares_per_attribute_with_censored_as_a_value(self) -> None:
        table = aggregation.binding(self._hc())
        found = {
            attribute: dict(zip(group.value, group["count"]))
            for attribute, group in table.groupby("attribute")
        }
        assert found == {
            "binding_element": {"tr1": 2, "l2": 1, "(censored)": 1},
            "binding_index": {"overload": 2, "undervoltage": 1, "(censored)": 1},
            "binding_timestamp": {
                "2018-07-09 15:30:00": 2,
                "2018-07-09 15:45:00": 1,
                "(censored)": 1,
            },
        }
        assert table.groupby("attribute").share.sum().tolist() == pytest.approx([1] * 3)

    def test_most_frequent_first(self) -> None:
        table = aggregation.binding(self._hc())
        elements = table[table.attribute == "binding_element"]
        assert elements.value.tolist() == ["tr1", "(censored)", "l2"]
