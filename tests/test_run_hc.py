"""Tests for the Monte Carlo runner's realization blocks."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_hc.py"
spec = importlib.util.spec_from_file_location("run_hc", SCRIPT)
run_hc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_hc)


def _args(first=None, block=None, count=10) -> argparse.Namespace:
    return argparse.Namespace(first=first, block=block, count=count)


def test_first_and_count(monkeypatch) -> None:
    monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
    assert run_hc.realizations(_args(first=25, count=5)) == range(25, 30)


def test_a_block_is_count_realizations_long(monkeypatch) -> None:
    monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
    assert run_hc.realizations(_args(block=3)) == range(30, 40)


def test_the_slurm_array_id_is_the_default_block(monkeypatch) -> None:
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "7")
    assert run_hc.realizations(_args(count=5)) == range(35, 40)
    assert run_hc.realizations(_args(block=1, count=5)) == range(5, 10)


def test_no_block_at_all_is_refused(monkeypatch) -> None:
    monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
    with pytest.raises(SystemExit):
        run_hc.realizations(_args())
