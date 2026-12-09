from pathlib import Path

import pytest

from agentic_ml.core.run_record import RunRecord


def record() -> RunRecord:
    return RunRecord(
        run_id="lgbm-31-s0-a1",
        system="lgbm",
        dataset_id=31,
        role="dev",
        seed=0,
        budget_seconds=900,
        started="2026-11-07T00:00:00+00:00",
    )


def test_score_needs_a_locked_estimate() -> None:
    r = record()
    with pytest.raises(RuntimeError, match="locked"):
        r.record_score(0.9)


def test_estimate_locks_once() -> None:
    r = record()
    r.lock_estimate(0.8)
    with pytest.raises(RuntimeError):
        r.lock_estimate(0.95)
    r.record_score(0.78)
    assert (r.status, r.estimate, r.score) == ("scored", 0.8, 0.78)


def test_round_trip(tmp_path: Path) -> None:
    r = record()
    r.lock_estimate(0.8)
    r.save(tmp_path / "record.json")
    assert RunRecord.load(tmp_path / "record.json") == r


def test_a_failure_is_final() -> None:
    r = record()
    r.fail("over_budget", "training passed its time limit")
    assert (r.status, r.failure) == ("failed", "over_budget")
    with pytest.raises(RuntimeError):
        r.fail("crashed", "again")
