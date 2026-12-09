"""v1's freeze: check first, then freeze, and the guard before every benchmark run."""

import json
from pathlib import Path

import pytest

from agentic_ml.core.run_record import RunRecord
from agentic_ml.harness import freeze
from agentic_ml.harness.audit import AuditLog
from agentic_ml.harness.runner import Harness, RunSpec
from agentic_ml.harness.vault import Vault
from agentic_ml.sandbox import docker

DIGEST = "a" * 64
VERSION = {"version": 11, "model": "lfm3:1.7b", "code_digest": DIGEST}
NOW = {"v1": DIGEST, "systems": "s", "leak_suite": "l", "criteria": "c", "harness": "h",
       "lockfile": "k"}  # fmt: skip
FALLBACK = {"system": "v1.v11", "gate": {"passed": True, "evidence": "registry/gate.json"}}


def check(name: str, passed: bool = True, rehearsal: bool = False, **digests: str) -> dict:
    return {"check": name, "id": f"{name}-1", "system": "v1.v11", "passed": passed,
            "rehearsal": rehearsal, "digests": {**NOW, **digests}}  # fmt: skip


THREE = [check("gate"), check("leak_suite"), check("clone_test")]


def frozen(tmp_path: Path) -> Path:
    path = tmp_path / "v1-freeze.json"
    freeze.write({"system": "v1.v11", "digests": NOW},
                 freeze.passed_checks("v1.v11", NOW, THREE), path)  # fmt: skip
    return path


def test_no_benchmark_run_before_the_freeze(tmp_path: Path) -> None:
    with pytest.raises(freeze.NotFrozen, match="before v1's freeze"):
        freeze.require("benchmark", NOW, tmp_path / "none.json")
    freeze.require("dev", NOW, tmp_path / "none.json")  # dev runs as before


def test_nor_once_any_part_that_runs_or_scores_the_benchmark_has_changed(tmp_path: Path) -> None:
    path = frozen(tmp_path)
    freeze.require("benchmark", NOW, path)
    for part in NOW:
        with pytest.raises(freeze.NotFrozen, match=f"changed since the freeze: {part}"):
            freeze.require("benchmark", {**NOW, part: "x"}, path)


def test_the_freeze_needs_all_three_checks_passed_on_its_digests_and_is_final(
    tmp_path: Path,
) -> None:
    path = tmp_path / "v1-freeze.json"
    for entries in (THREE[:2], [*THREE[:2], check("clone_test", passed=False)],
                    [*THREE[:2], check("clone_test", rehearsal=True)],
                    [*THREE[:2], check("clone_test", harness="other")]):  # fmt: skip
        with pytest.raises(freeze.NotFrozen, match="not passed on these digests: clone_test"):
            freeze.write({"system": "v1.v11", "digests": NOW},
                         freeze.passed_checks("v1.v11", NOW, entries), path)  # fmt: skip
    assert not path.exists()
    frozen(tmp_path)
    record = freeze.load(path)
    assert record is not None and record["final"]
    assert record["checks"] == {"gate": "gate-1", "leak_suite": "leak_suite-1",
                                "clone_test": "clone_test-1"}  # fmt: skip
    with pytest.raises(freeze.NotFrozen, match="final"):
        frozen(tmp_path)


def test_the_digests_cover_each_part_and_change_with_it(tmp_path: Path) -> None:
    package = tmp_path / "src" / "agentic_ml"
    for part in ("evaluation/gate.py", "harness/runner.py", "baselines/x.py", "data/leaks.py"):
        (package / part).parent.mkdir(parents=True, exist_ok=True)
        (package / part).write_text("1")
    before = freeze.digests(package)
    assert set(before) == {"v1", "systems", "leak_suite", "criteria", "harness", "lockfile",
                           "team"}  # fmt: skip  # v2's own part, held by v2's record only
    (package / "evaluation" / "gate.py").write_text("2")
    assert freeze.changed(freeze.digests(package), {"digests": before}) == ["criteria"]
    (package / "data" / "leaks.py").write_text("2")
    assert freeze.changed(freeze.digests(package), {"digests": before}) == [
        "criteria",
        "harness",
        "leak_suite",
    ]  # data/ is in the harness, and data/leaks.py in the leak suite


def run(did: int, seed: int, failed: bool = False, digest: str = DIGEST) -> RunRecord:
    r = RunRecord(run_id=f"v1.v11-{did}-s{seed}-a1", system="v1.v11", dataset_id=did,
                  role="dev", seed=seed, budget_seconds=7200,
                  started=f"2026-11-19T00:00:0{seed}+00:00", code_digest=digest)  # fmt: skip
    r.lock_estimate(0.9)
    if failed:
        r.fail("crashed", "boom")
    else:
        r.record_score(0.9)
    return r


def checked(records: list[RunRecord], **changes: object) -> dict[str, bool]:
    args: dict = {"version": VERSION, "system": "v1.v11", "digest_now": DIGEST,
                  "records": records, "dev_datasets": [1, 2], "seeds": [0, 1, 2],
                  "head": "c" * 40, "clean": True, "frozen": None, "fallback": FALLBACK,
                  "image_recipe": {"commit": "c" * 40, "v1_code": DIGEST}}  # fmt: skip
    return {c.name: c.ok for c in freeze.checks(**{**args, **changes})}


def test_the_checklist_needs_a_full_dev_pass_with_no_failure_on_this_code() -> None:
    full = [run(d, s) for d in (1, 2) for s in (0, 1, 2)]
    assert all(checked(full).values())
    assert not checked(full[:-1])["a full dev pass"]
    assert not checked([*full[:-1], run(2, 2, failed=True)])["no failed dev run"]
    assert not checked([*full[:-1], run(2, 2, digest="b" * 64)])["every dev run ran this code"]
    assert not checked(full, digest_now="b" * 64)["the code is the version's"]
    assert not checked(full, clean=False)["a clean commit"]
    assert not checked(full, image_recipe={"commit": "d" * 40})["the image is built from it"]
    assert not checked(full, fallback=None)["a fallback that passed the gate"]


def test_the_harness_refuses_a_benchmark_run_before_the_freeze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(freeze, "FREEZE", tmp_path / "none.json")
    monkeypatch.setattr(docker, "remove_leftovers", lambda: None)
    monkeypatch.setattr(docker, "check_image", lambda: None)
    harness = Harness.__new__(Harness)
    harness.root, harness.runs, harness.prefix = tmp_path, tmp_path / "runs", ""
    harness.audit = AuditLog(tmp_path / "audit.jsonl")
    harness.vault = Vault(tmp_path, harness.audit, {})
    harness._lock = None
    with harness.locked(), pytest.raises(freeze.NotFrozen):
        harness.run(RunSpec("lgbm", 3, 0), "benchmark")
    assert not (tmp_path / "runs").exists()  # refused before any record was written


def test_each_system_is_held_to_its_own_record() -> None:
    assert freeze.record_for("v1.v12") == freeze.record_for("lgbm") == freeze.FREEZE
    assert freeze.record_for("v1.v12.no-feedback") == freeze.FREEZE
    assert freeze.record_for("v2") == freeze.record_for("v2.v3") == freeze.V2_FREEZE
    assert freeze.record_for("pairs-v1") == freeze.V2_FREEZE  # both halves of the pairs


def test_v2_runs_need_v1s_freeze_and_a_record_that_pins_v1s_agent(tmp_path: Path) -> None:
    v1, v2 = tmp_path / "v1-freeze.json", tmp_path / "v2-freeze.json"
    now = {**NOW, "team": "t"}
    with pytest.raises(freeze.NotFrozen, match="before v1's freeze"):
        freeze.require("benchmark", now, v2, system="v2", v1_path=v1)
    frozen(tmp_path)
    with pytest.raises(freeze.NotFrozen, match="before v2's freeze"):
        freeze.require("benchmark", now, v2, system="v2", v1_path=v1)
    v2.write_text(json.dumps({"system": "v2", "digests": {**now, "v1": "other"}}))
    with pytest.raises(freeze.NotFrozen, match="doesn't pin v1's frozen agent"):
        freeze.require("benchmark", now, v2, system="v2", v1_path=v1)
    v2.write_text(json.dumps({"system": "v2", "digests": now}))
    freeze.require("benchmark", now, v2, system="v2", v1_path=v1)
    freeze.require("benchmark", now, v1)  # v1's record ignores v2's extra part
    with pytest.raises(freeze.NotFrozen, match="changed since the freeze: team"):
        freeze.require("benchmark", {**now, "team": "x"}, v2, system="v2", v1_path=v1)


def test_a_pair_run_on_another_v1_than_the_frozen_one_is_refused(tmp_path: Path) -> None:
    v1, v2 = tmp_path / "v1-freeze.json", tmp_path / "v2-freeze.json"
    now = {**NOW, "team": "t"}
    frozen(tmp_path)
    v2.write_text(json.dumps({"system": "v2", "digests": now}))
    freeze.require("benchmark", now, v2, system="pairs-v1", v1_path=v1)
    with pytest.raises(freeze.NotFrozen, match="changed since the freeze: v1"):
        freeze.require("benchmark", {**now, "v1": "other"}, v2, system="pairs-v1", v1_path=v1)


def test_v2s_freeze_waits_for_all_three_of_its_checks_on_its_digests() -> None:
    now = {**NOW, "team": "t"}

    def entry(check: str, **kw: object) -> dict[str, object]:
        return {"check": check, "system": "v2", "passed": True, "rehearsal": False,
                "digests": now, "id": check, **kw}  # fmt: skip

    two = [entry("gate"), entry("leak_suite")]
    assert freeze.passed_checks("v2", now, two)["clone_test"] is None
    others = [entry("clone_test", rehearsal=True), entry("clone_test", system="v1"),
              entry("clone_test", digests={**now, "team": "x"}),
              entry("clone_test", passed=False)]  # fmt: skip
    assert freeze.passed_checks("v2", now, two + others)["clone_test"] is None
    assert all(freeze.passed_checks("v2", now, [*two, entry("clone_test")]).values())
