"""A trial with another model, without Docker or a model: its model record, the
swap and its undoing, its plan, and its report beside the published runs. The trial's runs in
Docker are in tests/test_trial_sandbox.py."""

import json
from pathlib import Path
from typing import Any

import pytest

from agentic_ml.agents import ollama, systems
from agentic_ml.core.run_record import RunRecord
from agentic_ml.harness import freeze, steps, versions
from agentic_ml.harness.runner import RunSpec
from agentic_ml.platform import trial

DIGEST = "d" * 64


@pytest.fixture(autouse=True)
def trials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(trial, "TRIALS", tmp_path / "trials")
    return tmp_path / "trials"


def _ollama(models: dict[str, str]) -> Any:
    def fetch(url: str, timeout: float) -> dict[str, Any]:
        if url.endswith("/api/version"):
            return {"version": "0.99.1"}
        return {"models": [{"name": n, "digest": d} for n, d in models.items()]}

    return fetch


def test_init_records_the_model_as_ollama_serves_it(trials: Path) -> None:
    record = trial.init("big", "qwen3:8b", fetch=_ollama({"qwen3:8b": DIGEST}))
    saved = json.loads((trials / "big" / "model.json").read_text())
    assert saved == record
    assert (saved["name"], saved["ollama_version"], saved["model_digest"], saved["context"]) == (
        "qwen3:8b",
        "0.99.1",
        DIGEST,
        32768,
    )


def test_init_refuses_a_model_ollama_doesnt_hold_a_bad_name_and_a_second_init() -> None:
    with pytest.raises(trial.TrialError, match="ollama pull qwen3:8b"):
        trial.init("big", "qwen3:8b", fetch=_ollama({}))
    with pytest.raises(trial.TrialError, match="lowercase"):
        trial.init("Big Model", "qwen3:8b", fetch=_ollama({"qwen3:8b": DIGEST}))
    trial.init("big", "qwen3:8b", fetch=_ollama({"qwen3:8b": DIGEST}))
    with pytest.raises(trial.TrialError, match="doesn't change"):
        trial.init("big", "llama3:8b", fetch=_ollama({"llama3:8b": DIGEST}))


def test_init_says_so_when_ollama_doesnt_answer() -> None:
    def down(url: str, timeout: float) -> dict[str, Any]:
        raise OSError("connection refused")

    with pytest.raises(trial.TrialError, match="doesn't answer"):
        trial.init("big", "qwen3:8b", fetch=down)


def test_inside_a_trial_the_model_and_the_names_are_the_trials_and_after_it_v1s() -> None:
    trial.init("big", "qwen3:8b", context=8192, fetch=_ollama({"qwen3:8b": DIGEST}))
    published = systems.model_record()
    require = freeze.require
    with trial.applied(trial.trial("big")):
        assert systems.model_record().name == "qwen3:8b"
        assert systems.settings().context == 8192
        assert systems.agent("v1").model.name == "qwen3:8b"  # v2's auditor reads the same
        assert RunSpec("v1", 31, 0).name == "v1.trial-big"
        assert RunSpec("v2", 31, 0).name == "v2.trial-big"
        assert RunSpec("logreg", 31, 0).name == versions.versioned("logreg") == "logreg"
        freeze.require("benchmark", {}, system="v1.trial-big")  # refuses nothing in a trial
        assert steps.measured_as(Path("."), "qwen3:8b") == ("0.99.1", DIGEST)
    assert systems.model_record() == published
    assert RunSpec("v1", 31, 0).name == "v1.v14"
    assert freeze.require is require


def test_the_swap_is_undone_when_a_run_raises() -> None:
    trial.init("big", "qwen3:8b", fetch=_ollama({"qwen3:8b": DIGEST}))
    with pytest.raises(RuntimeError), trial.applied(trial.trial("big")):
        raise RuntimeError("a run failed")
    assert RunSpec("v1", 31, 0).name == "v1.v14"


def test_a_trial_without_a_model_record_is_refused() -> None:
    with pytest.raises(trial.TrialError, match="trial-init"), trial.applied(trial.trial("none")):
        pass


def test_the_trials_check_of_ollama_is_its_records() -> None:
    trial.init("big", "qwen3:8b", fetch=_ollama({"qwen3:8b": DIGEST}))
    seen: list[tuple[str, str, str]] = []
    original = ollama.check_served
    ollama.check_served = lambda name, version, digest, **k: seen.append((name, version, digest))
    try:
        with trial.applied(trial.trial("big")):
            steps.served_as_recorded()
    finally:
        ollama.check_served = original
    assert seen == [("qwen3:8b", "0.99.1", DIGEST)]


def test_a_plan_is_a_roles_datasets_and_the_plans_seeds() -> None:
    dev = trial.plan("dev", None, None)
    assert len(dev) == 24 and {s for _, s in dev} == {0, 1, 2}
    assert trial.plan("dev", [31], [2]) == [(31, 2)]
    assert len(trial.plan("benchmark", None, [0])) == 20
    with pytest.raises(trial.TrialError, match="not dev datasets"):
        trial.plan("dev", [1067], None)  # a benchmark dataset
    with pytest.raises(trial.TrialError, match="seeds"):
        trial.plan("dev", [31], [7])


def test_a_trial_needs_its_datasets_sealed_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AGENTIC_ML_DATA", str(tmp_path / "empty"))
    with pytest.raises(trial.TrialError, match="agentic-ml split"):
        trial.prepare(trial.trial("big"), [31])


def _record(
    folder: Path,
    system: str,
    did: int,
    seed: int,
    status: str,
    score: float | None,
    attempt: int = 1,
) -> None:
    run_id = f"{system}-{did}-s{seed}-a{attempt}"
    record = RunRecord(
        run_id=run_id,
        system=system,
        dataset_id=did,
        role="dev",
        seed=seed,
        budget_seconds=60,
        started="2026-12-06T00:00:00+00:00",
    )
    record.status, record.score = status, score  # type: ignore[assignment]
    (folder / run_id).mkdir(parents=True)
    record.save(folder / run_id / "record.json")


def test_the_report_sets_each_trial_run_beside_the_published_one(
    trials: Path, tmp_path: Path
) -> None:
    trial.init("big", "qwen3:8b", fetch=_ollama({"qwen3:8b": DIGEST}))
    ours, theirs = trials / "big" / "root" / "runs", tmp_path / "published"
    _record(ours, "v1.trial-big", 31, 0, "scored", 0.80)
    _record(ours, "v1.trial-big", 31, 1, "harness_failed", None)  # not final: left out
    _record(ours, "v1.trial-big", 14, 0, "scored", 0.70)
    _record(theirs, "v1.v11", 31, 0, "scored", 0.75)
    _record(theirs, "v1.v11", 14, 0, "scored", 0.72)
    _record(theirs, "v1.v13", 31, 0, "scored", 0.10)  # another system: never paired
    found = trial.report("big", published_runs=theirs)
    assert found["summary"] == {
        "v1 dev": {
            "runs": 2,
            "failed": 0,
            "paired": 2,
            "mean_difference": 0.015,
            "better": 1,
            "worse": 1,
        }
    }
    assert [(r["dataset"], r["trial"], r["published"]) for r in found["runs"]] == [
        (14, 0.70, 0.72),
        (31, 0.80, 0.75),
    ]
    assert json.loads((trials / "big" / "report.json").read_text()) == found
    text = trial.markdown(found)
    assert "qwen3:8b" in text and "| v1 dev | 2 | 0 | 2 | 0.015 | 1 | 1 |" in text


def test_a_trials_leak_suite_runs_in_its_root_with_its_model_and_writes_its_own_file(
    trials: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentic_ml.harness import leak_suite as v1_suite
    from agentic_ml.paths import LEAK_SUITES, data_root
    from agentic_ml.team import leak_suite as v2_suite

    trial.init("big", "qwen3:8b", fetch=_ollama({"qwen3:8b": DIGEST}))
    monkeypatch.setattr(trial, "prepare", lambda found, dids: None)
    monkeypatch.setattr(steps, "served_as_recorded", lambda: None)
    seen: dict[str, Any] = {}

    def v1(suite: str, which: Any) -> int:
        seen["v1"] = (
            data_root(),
            v1_suite.LEAK_SUITES[suite],
            v1_suite.versioned("v1"),
            systems.agent("v1").model.name,
            list(which),
        )
        return 0

    def v2(suite: str) -> int:
        seen["v2"] = (data_root(), v2_suite.V2_LEAK_SUITES[suite], systems.agent("v1").model.name)
        return 0

    monkeypatch.setattr(v1_suite, "run_suite", v1)
    monkeypatch.setattr(v2_suite, "run_suite", v2)
    before = data_root()
    assert trial.leaks("big", "v1") == 0 and trial.leaks("big", "v2") == 0
    root = trials / "big" / "root"
    assert seen["v1"] == (
        root,
        trials / "big" / "leak-suite-v1-dev.json",
        "v1.trial-big",
        "qwen3:8b",
        ["v1"],
    )
    assert seen["v2"] == (root, trials / "big" / "leak-suite-v2-dev.json", "qwen3:8b")
    assert data_root() == before  # all three put back
    assert v1_suite.LEAK_SUITES == LEAK_SUITES and v1_suite.versioned is versions.versioned
    assert v1_suite.versioned("nollm") == "nollm.v5"
    with pytest.raises(trial.TrialError, match="suites"):
        trial.leaks("big", "v1", "validation")


def test_the_report_sets_a_trials_leak_suite_beside_the_published_one(trials: Path) -> None:
    trial.init("big", "qwen3:8b", fetch=_ollama({"qwen3:8b": DIGEST}))
    counts = {"leaks": 40, "caught": 38, "decoys": 40, "false_alarms": 2, "meets": True}
    (trials / "big" / "leak-suite-v1-dev.json").write_text(
        json.dumps({"v1": "v1.trial-big", "systems": {"v1.trial-big": counts}})
    )
    (trials / "big" / "leak-suite-v2-dev.json").write_text(json.dumps({"result": counts}))
    found = trial.report("big", published_runs=trials / "none")
    v1_row, v2_row = found["leaks"]
    assert v1_row["trial"] == counts and v1_row["published_system"] == "v1.v8"
    assert v1_row["published"]["caught"] == 40 and v1_row["published"]["false_alarms"] == 5
    assert v2_row["published"]["caught"] == 40 and v2_row["published"]["false_alarms"] == 5
    text = trial.markdown(found)
    assert "leak suite, v1 dev: 38/40 caught, 2 false alarms; published: 40/40 caught, 5" in text
    assert "leak suite, v2 dev: 38/40 caught, 2 false alarms; published: 40/40 caught, 5" in text


def test_a_trials_pairs_run_in_its_root_with_its_model_and_are_set_beside_the_rehearsal(
    trials: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentic_ml.paths import data_root
    from agentic_ml.team import stages

    trial.init("big", "qwen3:8b", fetch=_ollama({"qwen3:8b": DIGEST}))
    monkeypatch.setattr(trial, "prepare", lambda found, dids: None)
    monkeypatch.setattr(steps, "served_as_recorded", lambda: None)
    monkeypatch.setattr(stages, "hosts_of", lambda role: [14, 31])
    seen: dict[str, Any] = {}

    def run_pairs(harness: Any, planned: Any, folder: Path, root: Path) -> bool:
        seen.update(root=root, data=data_root(), model=systems.agent("v1").model.name,
                    planned=[(c.system, c.did, c.seed, c.half) for c in planned])  # fmt: skip
        for c in planned:
            case = folder / f"{c.system}-{c.did}-s{c.seed}-{c.half}"
            case.mkdir(parents=True)
            handled = c.system == "v2" or c.half == "before"
            (case / "summary.json").write_text(json.dumps({
                "case_id": case.name, "system": c.system, "dataset": c.did, "seed": c.seed,
                "level": c.level, "wording": c.wording, "half": c.half, "handled": handled,
                "flagged": False, "kept": True, "committed": True, "reversal": False,
            }))  # fmt: skip
        return True

    monkeypatch.setattr(stages, "run_pairs", run_pairs)

    class Unlocked:  # the run lock without Docker
        def __init__(self, root: Path) -> None:
            pass

        def locked(self) -> Any:
            import contextlib

            return contextlib.nullcontext()

    monkeypatch.setattr(trial, "Harness", Unlocked)
    monkeypatch.setattr(stages, "report", lambda found: {"systems": {
        s: {"pairs": 1, "handled": 1.0 if s == "v2" else 0.0, "before": 1.0,
            "after": 1.0 if s == "v2" else 0.0} for s in ("v1", "v2")}})  # fmt: skip
    assert trial.pairs("big", datasets=[31], seeds=[0]) == 0
    root = trials / "big" / "root"
    assert (seen["root"], seen["data"], seen["model"]) == (root, root, "qwen3:8b")
    assert sorted(seen["planned"]) == sorted(
        (s, 31, 0, h) for s in ("v1", "v2") for h in ("before", "after")
    )
    saved = json.loads((trials / "big" / "pairs.json").read_text())
    assert (saved["datasets"], saved["seeds"], saved["cases"]) == ([31], [0], 4)
    found = trial.report("big", published_runs=trials / "none")
    v1_row = next(r for r in found["pairs"] if r["system"] == "v1")
    assert v1_row["trial"]["handled"] == 0.0 and v1_row["published"]["pairs"] == 17
    assert "pairs, v2 (dev hosts [31], seeds [0]): 1 pairs, handled 100%" in trial.markdown(found)
    with pytest.raises(trial.TrialError, match="dev hosts"):
        trial.pairs("big", datasets=[1067])
    with pytest.raises(trial.TrialError, match="seeds"):
        trial.pairs("big", seeds=[5])
