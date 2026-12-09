"""A version takes an older version's runs only when all of them replay exactly on its code,
and how often fresh runs repeat their dev runs' configuration."""

import json
from pathlib import Path

import pytest

from agentic_ml.core.run_record import RunRecord
from agentic_ml.evaluation import repeats
from agentic_ml.harness import freeze, taken

OLD, NEW = "a" * 64, "b" * 64
V11 = {"version": 11, "model": "m", "code_digest": OLD}
V12 = {"version": 12, "model": "m", "code_digest": NEW}


def run(did: int, seed: int, system: str = "v1.v11", digest: str = OLD) -> RunRecord:
    r = RunRecord(run_id=f"{system}-{did}-s{seed}-a1", system=system, dataset_id=did, role="dev",
                  seed=seed, budget_seconds=7200, started=f"2026-11-19T00:00:0{seed}+00:00",
                  code_digest=digest)  # fmt: skip
    r.lock_estimate(0.9)
    r.record_score(0.9)
    return r


def rebuild(folder: Path, records: list[RunRecord], exact: int | None = None,
            digest: str = NEW, system: str = "v1.v11") -> Path:  # fmt: skip
    folder.mkdir(parents=True)
    for r in records:
        (folder / r.run_id).mkdir()
    n = len(records)
    (folder / "summary.json").write_text(json.dumps({
        "system": system, "role": "dev", "on_code": {"system": "v1.v12", "code_digest": digest},
        "runs": n, "passed": n if exact is None else exact, "exact": n if exact is None else exact,
    }))  # fmt: skip
    return folder


RUNS = [run(d, s) for d in (1, 2) for s in (0, 1, 2)]


def test_a_version_takes_runs_that_all_replayed_exactly_on_its_code(tmp_path: Path) -> None:
    folder = rebuild(tmp_path / "rebuilds" / "on", RUNS)
    assert taken.problems(V12, "v1.v11", folder, RUNS, [1, 2]) == []


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"exact": 5}, "5 of 6 replays exact"),
        ({"digest": OLD}, "not v1.v12's"),
        ({"system": "v1.v10"}, "not v1.v11's dev runs"),
    ],
)
def test_and_no_others(tmp_path: Path, change: dict, why: str) -> None:
    folder = rebuild(tmp_path / "on", RUNS, **change)
    assert any(why in p for p in taken.problems(V12, "v1.v11", folder, RUNS, [1, 2]))


def test_every_final_dev_run_must_have_been_replayed(tmp_path: Path) -> None:
    folder = rebuild(tmp_path / "on", RUNS[:-1])
    found = taken.problems(V12, "v1.v11", folder, RUNS, [1, 2])
    assert any("not replayed: v1.v11-2-s2-a1" in p for p in found)


def test_a_hand_edited_version_file_is_checked_again(tmp_path: Path) -> None:
    root = tmp_path / "data"
    rebuild(root / "rebuilds" / "on", RUNS, exact=3)
    v12 = V12 | {"takes_runs_of": {"system": "v1.v11", "rebuild": "data/rebuilds/on"}}
    with pytest.raises(taken.NotTaken, match="3 of 6"):
        taken.taken([V11, v12], RUNS, [1, 2], root)


def test_the_taker_is_the_fallback_and_its_runs_include_the_older_ones(tmp_path: Path) -> None:
    root = tmp_path / "data"
    rebuild(root / "rebuilds" / "on", RUNS)
    v12 = V12 | {"takes_runs_of": {"system": "v1.v11", "rebuild": "data/rebuilds/on"}}
    v13 = {"version": 13, "model": "m", "code_digest": "c" * 64}
    took = taken.taken([V11, v12, v13], RUNS, [1, 2], root)
    assert took == {"v1.v12": "v1.v11"}
    assert taken.chain("v1.v12", took) == ["v1.v12", "v1.v11"]
    assert taken.chain("v1.v13", took) == ["v1.v13"]  # memory changes the requests: no taking
    assert taken.taker("v1.v11", [V11, v12, v13], took) == "v1.v12"


def test_the_freeze_checklist_counts_the_taken_runs_as_the_versions() -> None:
    args: dict = {"version": V12, "system": "v1.v12", "digest_now": NEW, "records": RUNS,
                  "dev_datasets": [1, 2], "seeds": [0, 1, 2], "head": "c" * 40, "clean": True,
                  "frozen": None, "fallback": {"system": "v1.v12", "gate": {"evidence": "x"}},
                  "image_recipe": {"commit": "c" * 40, "v1_code": NEW}}  # fmt: skip
    without = {c.name: c.ok for c in freeze.checks(**args)}
    assert not without["a full dev pass"]
    found = {c.name: c.ok for c in freeze.checks(**args, took=[V11])}
    assert all(found.values())
    stray = [*RUNS[:-1], run(2, 2, digest="d" * 64)]
    found = {c.name: c.ok for c in freeze.checks(**{**args, "records": stray}, took=[V11])}
    assert not found["every dev run ran this code"]


def trace(folder: Path, drop: list[str], folds: list[float]) -> None:
    (folder / "train").mkdir(parents=True)
    calls = [
        {"tool": "commit_features", "result": {"committed": {"drop": drop, "add": []}}},
        {"tool": "finish", "result": {"error": "wait"}},
        {"tool": "finish", "result": {"config_id": "c9", "estimate": 0.9, "estimate_folds": folds}},
    ]
    (folder / "train" / "trace.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))


def test_a_fresh_run_repeats_its_dev_run_by_features_and_locked_folds(tmp_path: Path) -> None:
    earlier = {}
    for seed in (0, 1, 2):
        trace(tmp_path / "dev" / str(seed), ["a"], [0.9, 0.8])
        earlier[(1, seed)] = tmp_path / "dev" / str(seed)
    fresh = []
    for seed, (drop, folds) in enumerate([(["a"], [0.9, 0.8]), (["b"], [0.9, 0.8]),
                                          (["a"], [0.9, 0.7])]):  # fmt: skip
        trace(tmp_path / "fresh" / str(seed), drop, folds)
        fresh.append((run(1, seed, system="v1.v12"), tmp_path / "fresh" / str(seed)))
    found = repeats.compare(fresh, earlier)
    assert (found["runs"], found["same_configuration"]) == (3, 1)
    assert found["different"] == ["v1.v12-1-s1-a1", "v1.v12-1-s2-a1"]
