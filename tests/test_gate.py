"""The pilot's gate, judged from run records."""

from agentic_ml.core.run_record import RunRecord
from agentic_ml.evaluation import gate

DATASETS = (151, 14, 31)


def run(system: str, did: int, seed: int, score: float, peak: float = 900.0) -> RunRecord:
    r = RunRecord(run_id=f"{system}-{did}-s{seed}-a1", system=system, dataset_id=did,
                  role="dev", seed=seed, budget_seconds=7200,
                  started=f"2026-11-19T00:00:0{seed}+00:00")  # fmt: skip
    r.lock_estimate(score)
    r.record_score(score)
    r.scored_at = f"2026-11-19T0{seed}:{did % 60:02d}:00+00:00"
    r.finished_within_budget, r.peak_memory_mb = True, peak
    if system != "lgbm":
        r.model, r.ollama_version, r.agent_ended = "lfm3:1.7b", "0.40.15", "finished"
    return r


def events(runs: list[RunRecord]) -> list[dict]:
    kinds = ("test_features_mounted", "labels_read", "submission_scored")
    return [{"run_id": r.run_id, "event": k} for r in runs for k in kinds]


def judged(mine: list[RunRecord], rebuild: dict | None = None) -> dict:
    lgbm = [run("lgbm", d, s, 0.90) for d in DATASETS for s in gate.SEEDS]
    scans = {r.run_id: {"leaks": []} for r in mine}
    rebuild = rebuild or {"system": "v1.v11", "runs": 24, "passed": 24, "exact": 24}
    return gate.judge([*mine, *lgbm], "v1.v11", audit_events=events(mine), scans=scans,
                      replays=[], rebuild=rebuild)  # fmt: skip


def nine(**changes: float) -> list[RunRecord]:
    return [run("v1.v11", d, s, changes.get("score", 0.92), changes.get("peak", 900.0))
            for d in DATASETS for s in gate.SEEDS]  # fmt: skip


def test_nine_good_runs_pass_and_each_condition_can_fail() -> None:
    assert judged(nine())["passed"]
    assert not judged(nine(score=0.89))["conditions"]["accuracy"]["ok"]
    assert not judged(nine(peak=2800.0))["conditions"]["memory"]["ok"]
    assert not judged(nine()[:-1])["conditions"]["nine_runs"]["ok"]
    unreplayed = {"system": "v1.v11", "runs": 24, "passed": 23, "exact": 23}
    assert not judged(nine(), unreplayed)["conditions"]["replay"]["ok"]


def test_a_run_that_didnt_finish_or_has_no_audit_trail_fails_the_gate() -> None:
    runs = nine()
    runs[0].agent_ended = "model calls"
    assert not judged(runs)["conditions"]["finished"]["ok"]
    runs = nine()
    found = gate.judge(runs, "v1.v11", audit_events=events(runs[1:]),
                       scans={r.run_id: {"leaks": []} for r in runs}, replays=[],
                       rebuild={"runs": 24, "passed": 24, "exact": 24})  # fmt: skip
    assert not found["conditions"]["leaks"]["ok"]
