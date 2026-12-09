import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from agentic_ml import cli
from agentic_ml.agents import systems
from agentic_ml.agents.systems import AgentSystem, ModelSettings
from agentic_ml.cli import setup as cli_setup
from agentic_ml.core.run_record import RunRecord
from agentic_ml.data.split import seal, split_paths
from agentic_ml.harness import runner
from agentic_ml.harness import versions as versioning
from agentic_ml.harness.audit import AuditLog
from agentic_ml.harness.runner import Harness, HarnessBusy, RunSpec
from agentic_ml.harness.vault import SplitInfo, Vault
from agentic_ml.harness.versions import versioned
from agentic_ml.sandbox import docker


def harness_at(root: Path) -> Harness:
    harness = Harness.__new__(Harness)  # no Docker or manifest needed to read records
    harness.root, harness.runs, harness.prefix = root, root / "runs", ""
    harness.audit = AuditLog(root / "audit.jsonl")
    harness.vault = Vault(root, harness.audit, {})
    harness._lock = None
    return harness


def save(root: Path, r: RunRecord) -> RunRecord:
    r.save(root / "runs" / r.run_id / "record.json")
    return r


def record(run_id: str, seed: int = 0) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        system="lgbm",
        dataset_id=31,
        role="dev",
        seed=seed,
        budget_seconds=900,
        started="2026-11-07T00:00:00+00:00",
    )


@pytest.fixture(autouse=True)
def no_docker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docker, "remove_leftovers", lambda: None)
    monkeypatch.setattr(docker, "check_image", lambda: None)


def test_a_failed_run_is_final(tmp_path: Path) -> None:
    failed = record("lgbm-31-s0-a1")
    failed.fail("out_of_memory", "training was killed at the memory cap")
    save(tmp_path, failed)
    assert harness_at(tmp_path).is_done(RunSpec("lgbm", 31, 0, 900))


def test_a_stopped_attempt_becomes_a_harness_failure_and_runs_again(tmp_path: Path) -> None:
    stopped = record("lgbm-31-s1-a1", seed=1)
    stopped.log("training container launched")
    save(tmp_path, stopped)

    harness = harness_at(tmp_path)
    with harness.locked():
        pass
    closed = RunRecord.load(tmp_path / "runs" / stopped.run_id / "record.json")
    assert closed.status == "harness_failed"
    assert "training container launched" in (closed.error or "")
    assert not harness.is_done(RunSpec("lgbm", 31, 1, 900))


def test_a_score_the_vault_gave_stands_after_a_stop(tmp_path: Path) -> None:
    locked = record("lgbm-31-s2-a1", seed=2)
    locked.lock_estimate(0.8)
    save(tmp_path, locked)
    ledger = tmp_path / "vault" / "ledger.jsonl"
    ledger.parent.mkdir(parents=True)
    ledger.write_text(json.dumps({"run_id": locked.run_id, "did": 31, "score": 0.77}) + "\n")

    with harness_at(tmp_path).locked():
        pass
    closed = RunRecord.load(tmp_path / "runs" / locked.run_id / "record.json")
    assert (closed.status, closed.score) == ("scored", 0.77)


def test_only_one_harness_runs_at_a_time(tmp_path: Path) -> None:
    first, second = harness_at(tmp_path), harness_at(tmp_path)
    with first.locked(), pytest.raises(HarnessBusy), second.locked():
        pass
    with second.locked():  # free again once the first has finished
        pass


def test_one_process_holds_a_folder_once_where_flock_isnt_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Docker Desktop's sharing of a Mac's folders takes every flock: the process's own hold
    still keeps two of its threads, such as the API's, from running at once."""
    import contextlib

    monkeypatch.setattr(Harness, "_file_locked", lambda self: contextlib.nullcontext(self))
    first, second = harness_at(tmp_path), harness_at(tmp_path)
    with first.locked(), pytest.raises(HarnessBusy), second.locked():
        pass
    with second.locked(), harness_at(tmp_path / "other").locked():  # another folder is free
        pass


def test_a_run_needs_the_lock(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="run lock"):
        harness_at(tmp_path).run(RunSpec("lgbm", 31, 0, 900), "dev")


def test_a_new_version_of_a_system_runs_again_under_its_own_name(tmp_path: Path) -> None:
    old = record("nollm-31-s0-a1")
    old.system = "nollm"
    old.lock_estimate(0.8)
    old.record_score(0.78)
    save(tmp_path, old)

    assert versioned("nollm") == "nollm.v5"
    assert versioned("flaml") == "flaml.v3"  # both on the work budget
    assert versioned("lgbm") == "lgbm"
    assert not harness_at(tmp_path).is_done(RunSpec("nollm", 31, 0, 900))


def test_a_first_hang_runs_again_and_only_a_second_one_fails(tmp_path: Path) -> None:
    harness = harness_at(tmp_path)
    spec = RunSpec("lgbm", 31, 0)
    first = record("lgbm-31-s0-a1")
    harness._hung(spec, first, tmp_path / "runs" / first.run_id / "record.json", "the cutoff")
    assert (first.status, first.hung) == ("harness_failed", "the cutoff")
    assert not harness.is_done(spec)

    second = record("lgbm-31-s0-a2")
    harness._hung(spec, second, tmp_path / "runs" / second.run_id / "record.json", "the cutoff")
    assert (second.status, second.failure) == ("failed", "over_budget")
    assert harness.is_done(spec)


def sealed_harness(root: Path) -> tuple[Harness, int]:
    rng = np.random.default_rng(0)
    labels = pd.Series(rng.choice(["no", "yes"], size=100))
    entry = seal(31, pd.DataFrame({"x": rng.normal(size=100)}), labels, root=root)
    harness = harness_at(root)
    harness.vault = Vault(root, harness.audit, {31: SplitInfo(entry["classes"], entry["n_test"])})
    return harness, entry["n_test"]


def predicting(columns: list[str], rows: int):  # type: ignore[no-untyped-def]
    def run(command: Sequence[str], mounts: Sequence[docker.Mount], timeout_seconds: float
            ) -> docker.Result:  # fmt: skip
        out = next(m.source for m in mounts if m.writable)
        pd.DataFrame({c: np.full(rows, 0.5) for c in columns}).to_parquet(
            out / "predictions.parquet"
        )
        return docker.Result(0, False, 1.0, "")

    return run


def test_scoring_mounts_the_test_features_then_the_vault_scores_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness, n_test = sealed_harness(tmp_path)
    monkeypatch.setattr(docker, "run", predicting(["no", "yes"], n_test))
    steps: list[str] = []
    model = tmp_path / "model.joblib"
    scoring = harness.score("agent-x-31-s0", 31, model, tmp_path / "s", steps.append)

    assert (scoring.score, scoring.failure) == (0.5, None)
    events = [e["event"] for e in harness.audit.events()]
    assert events == ["test_features_mounted", "labels_read", "submission_scored"]
    assert steps[0] == "scoring container launched with the test features"
    assert steps[-1] == "predictions submitted"


def test_scoring_leaves_the_runs_dropped_columns_out_of_the_test_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness, n_test = sealed_harness(tmp_path)
    sealed = tmp_path / "splits" / "31"
    seen: list[tuple[Path, list[str]]] = []
    predict = predicting(["no", "yes"], n_test)

    def run(command: Sequence[str], mounts: Sequence[docker.Mount], timeout_seconds: float
            ) -> docker.Result:  # fmt: skip
        features = next(m.source for m in mounts if m.target == "/data/test_features.parquet")
        seen.append((features, list(pd.read_parquet(features).columns)))
        return predict(command, mounts, timeout_seconds)

    monkeypatch.setattr(docker, "run", run)
    steps: list[str] = []
    scoring = harness.score("v2-31-s0", 31, tmp_path / "m", tmp_path / "s", steps.append,
                            drop=["x"])  # fmt: skip

    assert scoring.failure is None
    [(features, columns)] = seen
    assert columns == [] and not features.is_relative_to(sealed)
    assert not features.exists() and not list(tmp_path.glob(".scoring-*"))
    assert steps[0] == "scoring container launched with the test features, without x"


def test_with_nothing_dropped_scoring_mounts_the_sealed_test_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness, n_test = sealed_harness(tmp_path)
    mounted: list[Path] = []
    predict = predicting(["no", "yes"], n_test)

    def run(command: Sequence[str], mounts: Sequence[docker.Mount], timeout_seconds: float
            ) -> docker.Result:  # fmt: skip
        mounted.extend(m.source for m in mounts if m.target == "/data/test_features.parquet")
        return predict(command, mounts, timeout_seconds)

    monkeypatch.setattr(docker, "run", run)
    harness.score("a-31-s0", 31, tmp_path / "m", tmp_path / "s", [].append, drop=[])

    assert mounted == [split_paths(31, tmp_path).test_features]


def test_a_dropped_column_the_test_features_lack_is_the_harnesss_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness, n_test = sealed_harness(tmp_path)
    monkeypatch.setattr(docker, "run", predicting(["no", "yes"], n_test))
    with pytest.raises(ValueError, match="not in the test features"):
        harness.score("v2-31-s0", 31, tmp_path / "m", tmp_path / "s", [].append, drop=["nope"])


def test_only_v2_registers_drops_and_reads_them_from_its_record() -> None:
    from agentic_ml.team import run_stage

    assert {"v2": run_stage.test_drops} == runner.TEST_DROPS
    r = record("v2-31-s0-a1")
    assert run_stage.test_drops(r) == []
    r.auditor = {"dropped": None}
    assert run_stage.test_drops(r) == []
    r.auditor = {"dropped": ["b", "a"]}
    assert run_stage.test_drops(r) == ["b", "a"]


def test_bad_predictions_fail_before_any_label_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness, n_test = sealed_harness(tmp_path)
    monkeypatch.setattr(docker, "run", predicting(["yes"], n_test))
    scoring = harness.score("agent-x-31-s0", 31, tmp_path / "model.joblib", tmp_path / "s", print)

    assert scoring.score is None
    assert scoring.failure is not None and scoring.failure[0] == "invalid_output"
    assert [e["event"] for e in harness.audit.events()] == ["test_features_mounted"]


def test_a_pause_file_asks_a_batch_to_stop_before_its_next_run(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    assert not harness.pause_requested()
    (tmp_path / "PAUSE").touch()
    assert harness.pause_requested()


def test_v1s_runs_go_under_its_current_version_and_run_again_for_a_new_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    versions = tmp_path / "v1-versions.json"
    recorded = [{"version": 1, "model": "lfm3:1.7b"}, {"version": 2, "model": "qwen3.5:4b"}]
    versions.write_text(json.dumps({"versions": recorded}))
    monkeypatch.setattr(versioning, "V1_VERSIONS", versions)
    monkeypatch.setattr(systems, "agent", lambda _: AgentSystem("v1", ModelSettings("qwen3.5:4b")))
    assert versioning.versioned("v1") == "v1.v2"
    old = record("v1.v2-31-s0-a1")
    old.system = "v1.v2"
    old.lock_estimate(0.8)
    old.record_score(0.78)
    save(tmp_path, old)
    assert harness_at(tmp_path).is_done(RunSpec("v1", 31, 0))

    recorded.append({"version": 3, "model": "lfm3:1.7b"})  # a new version, on another model
    versions.write_text(json.dumps({"versions": recorded}))
    monkeypatch.setattr(systems, "agent", lambda _: AgentSystem("v1", ModelSettings("lfm3:1.7b")))
    assert versioning.versioned("v1") == "v1.v3"
    assert not harness_at(tmp_path).is_done(RunSpec("v1", 31, 0))
    assert versioning.versioned("nollm") == "nollm.v5"


def test_a_model_that_isnt_v1s_versions_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    versions = tmp_path / "v1-versions.json"
    versions.write_text(json.dumps({"versions": [{"version": 3, "model": "lfm3:1.7b"}]}))
    monkeypatch.setattr(versioning, "V1_VERSIONS", versions)
    monkeypatch.setattr(systems, "agent", lambda _: AgentSystem("v1", ModelSettings("qwen3.5:4b")))
    with pytest.raises(versioning.WrongVersion, match="record a new version"):
        versioning.versioned("v1")


def test_v1s_code_and_model_are_its_current_versions() -> None:
    """A change to v1's code or model makes a new version: add
    it to registry/v1-versions.json, with the digest this test prints."""
    current, digest = versioning.v1_version(), versioning.v1_code_digest()
    assert digest == current["code_digest"], (
        f"v1's code changed: record version {current['version'] + 1} in "
        f"registry/v1-versions.json, with code_digest {digest}"
    )
    assert systems.agent("v1").model.name == current["model"]
    assert versioning.versioned("v1") == f"v1.v{current['version']}"


def test_v1s_code_digest_is_its_files_by_path_then_text() -> None:
    code = versioning.v1_code()
    assert "agents/roles/v1.md" in code and "tools/toolbox.py" in code
    assert not {"core/run_record.py"} & set(code) and not any(n.startswith("cli") for n in code)
    assert versioning.v1_code_digest(
        {**code, "tools/toolbox.py": code["tools/toolbox.py"] + "#"}
    ) != (versioning.v1_code_digest(code))


def test_a_version_is_recorded_only_after_ruff_and_the_unit_tests_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The digest recorded is that of the formatted, tested code."""
    versions = tmp_path / "v1-versions.json"
    before = {"versions": [{"version": 9, "model": "lfm3:1.7b", "code_digest": "old"}]}
    versions.write_text(json.dumps(before))
    monkeypatch.setattr(cli_setup, "V1_VERSIONS", versions)
    ran: list[tuple[str, ...]] = []

    def checks(failing: str | None) -> Any:
        def run(command: list[str], cwd: Path) -> Any:
            ran.append(tuple(command[2:]))
            return SimpleNamespace(returncode=int(command[2] == failing))

        return run

    monkeypatch.setattr(cli_setup.subprocess, "run", checks("pytest"))
    assert cli.main(["record-v1-version", "--about", "A test."]) == 1
    assert json.loads(versions.read_text()) == before  # the unit tests failed: nothing recorded
    assert ran == list(cli_setup.CHECKS)

    ran.clear()
    monkeypatch.setattr(cli_setup.subprocess, "run", checks(None))
    assert cli.main(["record-v1-version", "--about", "A test."]) == 0
    added = json.loads(versions.read_text())["versions"][-1]
    assert (added["version"], added["code_digest"]) == (10, versioning.v1_code_digest())
    assert added["about"].startswith("A test. Set on ")
    assert ran == [
        *cli_setup.CHECKS,
        ("pytest", "-q", cli_setup.DIGEST_TEST),
    ]  # then the digest test


def test_the_harness_lists_the_flagged_columns_a_finished_model_kept(tmp_path: Path) -> None:
    from agentic_ml.evaluation.run_files import RunFileError
    from agentic_ml.harness.runner import flagged_kept

    audits = [{"tool": "record_audit", "result": {"error": "no"}},
              {"tool": "record_audit", "result": {"flagged": ["nswprice", "id"]}}]  # fmt: skip
    (tmp_path / "trace.jsonl").write_text("".join(json.dumps(a) + "\n" for a in audits))
    assert flagged_kept(tmp_path, ["id"]) == ["nswprice"]
    with pytest.raises(RunFileError, match="can't be read"):  # not "none kept"
        flagged_kept(tmp_path / "none", [])


def test_a_batch_stamps_its_starting_commit_on_every_run(monkeypatch: pytest.MonkeyPatch) -> None:

    monkeypatch.setenv(runner.BATCH_COMMIT, "abc123")
    assert runner._git_commit() == "abc123"
    monkeypatch.delenv(runner.BATCH_COMMIT)
    assert runner._git_commit() != "abc123"


def test_the_rebuild_finds_run_files_missing_or_changed_against_the_manifest(
    tmp_path: Path,
) -> None:
    import hashlib

    from agentic_ml.harness import derived

    (tmp_path / "runs" / "r").mkdir(parents=True)
    good, bad = tmp_path / "runs" / "r" / "record.json", tmp_path / "runs" / "r" / "trace.jsonl"
    good.write_text("{}")
    bad.write_text("changed")
    sha = hashlib.sha256(b"{}").hexdigest()
    manifest = tmp_path / "manifest"
    manifest.write_text(f"{sha}  data/runs/r/record.json\n{sha}  data/runs/r/trace.jsonl\n"
                        f"{sha}  data/runs/q/record.json\n")  # fmt: skip
    assert derived.manifest_problems(tmp_path, manifest) == [
        "differs: data/runs/r/trace.jsonl",
        "missing: data/runs/q/record.json",
    ]


def test_a_freeze_checks_runs_stay_apart_from_the_dev_runs(tmp_path: Path) -> None:
    dev = harness_at(tmp_path)
    save(tmp_path, record("lgbm-31-s0-a1"))
    check = harness_at(tmp_path)
    check.runs, check.prefix = tmp_path / "freeze-checks" / "gate-1" / "runs", "gate-1-"
    r = record("gate-1-lgbm-31-s0-a1")
    r.save(check.runs / r.run_id / "record.json")
    assert [x.run_id for x in dev.records()] == ["lgbm-31-s0-a1"]
    assert [x.run_id for x in check.records()] == ["gate-1-lgbm-31-s0-a1"]
