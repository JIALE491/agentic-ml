"""Criterion 2's benchmark leak suite: refused before v1's freeze, and tested on dev datasets
only."""

import contextlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from agentic_ml import cli
from agentic_ml.data import leaks, registry, split
from agentic_ml.harness import freeze, leak_suite

DEV = [14, 31]  # dev datasets stand in for the benchmark's: no benchmark split is read


class Laptop:
    """The harness, without Docker or a vault: the suite only needs its lock and pause file."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @contextlib.contextmanager
    def locked(self) -> Iterator["Laptop"]:
        yield self

    def pause_requested(self) -> bool:
        return False


@pytest.fixture
def laptop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("AGENTIC_ML_DATA", str(tmp_path))
    monkeypatch.setattr(leak_suite, "Harness", Laptop)
    monkeypatch.setattr(freeze, "FREEZE", tmp_path / "v1-freeze.json")
    monkeypatch.setattr(leak_suite, "LEAK_SUITES", {**leak_suite.LEAK_SUITES,
                                             "benchmark": tmp_path / "suite.json"})  # fmt: skip
    return tmp_path


def test_the_benchmark_suite_is_refused_before_the_freeze_and_reads_nothing(
    laptop: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def read(*_: Any) -> None:
        raise AssertionError("a split was read before the freeze")

    monkeypatch.setattr(split, "verify", read)
    monkeypatch.setattr(registry, "load_datasets", read)
    assert cli.main(["leak-suite", "--suite", "benchmark", "--systems", "nollm"]) == 1
    assert not (laptop / "leaks").exists()


def test_once_frozen_it_runs_every_kind_as_a_leak_and_a_decoy_on_each_dataset(
    laptop: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = freeze.digests()
    three = [{"check": c, "id": c, "system": "v1.v11", "passed": True, "rehearsal": False,
              "digests": now} for c in freeze.FREEZE_CHECKS]  # fmt: skip
    freeze.write({"system": "v1.v11", "digests": now}, freeze.passed_checks("v1.v11", now, three))
    ran: list[tuple[int, str, str]] = []

    def case(system: str, model: object, train: object, *, did: int, kind: str, role: str,
             out: Path, memory: str) -> dict:  # fmt: skip
        ran.append((did, kind, role))
        summary = {"system": system, "dataset": did, "kind": kind, "role": role,
                   "flagged": role == "leak", "real_flagged": [], "harness_stop": False,
                   "harness_failed": False, "ended": "stopped after record_audit",
                   "wall_seconds": 1.0}  # fmt: skip
        out.mkdir(parents=True)
        (out / "summary.json").write_text(json.dumps(summary))
        return summary

    monkeypatch.setattr(registry, "load_datasets",
                        lambda role=None: [{"did": d} for d in DEV])  # fmt: skip
    monkeypatch.setattr(split, "verify", lambda *_: None)
    monkeypatch.setattr(leak_suite.pd, "read_parquet", lambda *_: None)
    monkeypatch.setattr(leak_suite.leak_cases, "run_case", case)
    assert cli.main(["leak-suite", "--suite", "benchmark", "--systems", "nollm"]) == 0
    assert len(ran) == len(DEV) * len(leaks.KINDS) * len(leaks.ROLES) == 20
    assert {d for d, _, _ in ran} == set(DEV)
