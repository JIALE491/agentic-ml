"""`agentic-ml doctor`: each check finds what is there, says how to fix what
isn't, and one check that can't run doesn't stop the others. No Docker or Ollama is touched."""

import json
from pathlib import Path
from typing import Any

import pytest

from agentic_ml.agents import ollama, systems
from agentic_ml.platform import doctor, trial
from agentic_ml.sandbox import docker


@pytest.fixture(autouse=True)
def no_trials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(trial, "TRIALS", tmp_path / "trials")
    return tmp_path / "trials"


def _all_well(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "_docker", lambda: doctor.Found("Docker", True, "server 29"))
    monkeypatch.setattr(docker, "check_image", lambda: None)
    monkeypatch.setattr(ollama, "version", lambda: "0.40.15")
    monkeypatch.setattr(ollama, "check_served", lambda *a, **k: None)
    monkeypatch.setattr(doctor, "_splits", lambda: doctor.Found("sealed splits", True, "all 28"))


def test_a_ready_machine_passes_every_check(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _all_well(monkeypatch)
    checks = (
        doctor._docker,
        doctor._image,
        doctor._ollama,
        doctor._published_model,
        doctor._memory,
        doctor._splits,
    )  # read now: the patched ones
    monkeypatch.setattr(doctor, "CHECKS", checks)
    assert doctor.run() == 0
    out = capsys.readouterr().out
    assert "all 6 checks pass" in out and "!!" not in out


def test_each_missing_piece_says_its_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    _all_well(monkeypatch)

    def stale() -> None:
        raise docker.ImageNotFound("Docker can't find the image x: no such image")

    def down() -> str:
        raise OSError("connection refused")

    def other(*args: Any, **kwargs: Any) -> None:
        raise ollama.ModelChanged("lfm3:1.7b is not installed, but the record names abc")

    monkeypatch.setattr(docker, "check_image", stale)
    found = doctor._image()
    assert found.fix == "uv run agentic-ml build-sandbox" and "can't find" in found.said

    def older() -> None:
        raise docker.StaleImage("the sandbox image holds other code than src/agentic_ml")

    monkeypatch.setattr(docker, "check_image", older)
    found = doctor._image()
    assert "built from different code than this checkout" in found.said
    assert (found.fix or "").startswith("uv run agentic-ml build-sandbox")
    monkeypatch.setattr(ollama, "version", down)
    assert "ollama.com" in (doctor._ollama().fix or "")
    monkeypatch.setattr(ollama, "check_served", other)
    found = doctor._published_model()
    assert not found.ok and "ollama pull lfm3:1.7b" in (found.fix or "")
    assert "docs/other-models.md" in (found.fix or "")


def test_missing_splits_are_counted_and_point_to_split(tmp_path: Path) -> None:
    found = doctor._splits(tmp_path)  # an empty data folder: nothing restored
    assert not found.ok and found.said.startswith("28 of 28")
    assert (found.fix or "").startswith("uv run agentic-ml split")


def test_no_memory_decision_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    def none() -> str:
        raise systems.NoMemoryMode("no memory mode yet")

    monkeypatch.setattr(systems, "memory_mode", none)
    assert doctor._memory().fix == "uv run agentic-ml memory-mode"


def test_a_check_that_cant_run_is_a_finding_and_the_rest_still_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _all_well(monkeypatch)

    def broken() -> doctor.Found:
        raise ValueError("registry unreadable")

    monkeypatch.setattr(doctor, "CHECKS", (broken, doctor._ollama))
    found = doctor.checks()
    assert [(f.check, f.ok) for f in found] == [("broken", False), ("Ollama", True)]
    assert "registry unreadable" in found[0].said


def test_each_trial_is_checked_against_its_own_record(
    monkeypatch: pytest.MonkeyPatch, no_trials: Path
) -> None:
    folder = no_trials / "big"
    folder.mkdir(parents=True)
    (folder / "model.json").write_text(
        json.dumps(
            {
                "name": "qwen3:8b",
                "context": 32768,
                "ollama_version": "0.40.15",
                "model_digest": "d" * 64,
            }
        )
    )
    seen: list[tuple[str, ...]] = []
    monkeypatch.setattr(ollama, "check_served", lambda *a, **k: seen.append(a))
    assert [f.ok for f in doctor._trials()] == [True]
    assert seen == [("qwen3:8b", "0.40.15", "d" * 64)]
