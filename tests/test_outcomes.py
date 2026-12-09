import pytest

from agentic_ml.core.run_record import RunRecord
from agentic_ml.evaluation.outcomes import dataset_means, final_records, outcome, outcomes


def record(run_id: str, seed: int = 0, started: str = "2026-11-07T00:00:00+00:00") -> RunRecord:
    return RunRecord(
        run_id=run_id,
        system="lgbm",
        dataset_id=31,
        role="dev",
        seed=seed,
        budget_seconds=900,
        started=started,
    )


def test_a_scored_run_keeps_its_score() -> None:
    r = record("lgbm-31-s0-a1")
    r.lock_estimate(0.8)
    r.record_score(0.75)
    o = outcome(r)
    assert (o.score, o.gap, o.failure) == (0.75, pytest.approx(0.05), None)


def test_a_failed_run_scores_as_a_constant_predictor() -> None:
    r = record("lgbm-31-s0-a1")
    r.lock_estimate(0.9)
    r.fail("crashed", "scoring exited with code 1")
    o = outcome(r)
    assert (o.score, o.gap, o.failure) == (0.5, pytest.approx(0.4), "crashed")


def test_an_unfinished_run_has_no_outcome() -> None:
    with pytest.raises(ValueError, match="never finished"):
        outcome(record("lgbm-31-s0-a1"))


def test_the_first_final_attempt_counts_and_interruptions_do_not() -> None:
    interrupted = record("lgbm-31-s0-a1", started="2026-11-07T01:00:00+00:00")
    failed = record("lgbm-31-s0-a2", started="2026-11-07T02:00:00+00:00")
    failed.fail("over_budget", "training passed its time limit")
    later = record("lgbm-31-s0-a3", started="2026-11-07T03:00:00+00:00")
    later.lock_estimate(0.8)
    later.record_score(0.8)
    assert [r.run_id for r in final_records([later, failed, interrupted])] == ["lgbm-31-s0-a2"]


def test_dataset_means_average_over_seeds() -> None:
    runs = []
    for seed, (estimate, score) in enumerate([(0.80, 0.78), (0.76, 0.78)]):
        r = record(f"lgbm-31-s{seed}-a1", seed=seed)
        r.lock_estimate(estimate)
        r.record_score(score)
        runs.append(r)
    means = dataset_means(outcomes(runs))[("lgbm", 31)]
    assert (means.score, means.gap, means.abs_gap) == pytest.approx((0.78, 0.0, 0.02))
