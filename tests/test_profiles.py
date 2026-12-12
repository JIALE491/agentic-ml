"""Named model settings, without Docker or a model: a profile records its model as its server
serves it, stands for the same flags, and is refused once the server serves something else."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from agentic_ml import cli
from agentic_ml.agents import ollama
from agentic_ml.harness import steps
from agentic_ml.platform import doctor, mydata, profiles, trial

DIGEST, OTHER = "d" * 64, "e" * 64


@pytest.fixture(autouse=True)
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(mydata, "MYDATA", tmp_path / "mydata")
    monkeypatch.setattr(trial, "TRIALS", tmp_path / "trials")
    return tmp_path


def _ollama(models: dict[str, str], version: str = "0.99.1") -> Any:
    def fetch(url: str, timeout: float) -> dict[str, Any]:
        if url.endswith("/api/version"):
            return {"version": version}
        return {"models": [{"name": n, "digest": d} for n, d in models.items()]}

    return fetch


def _serving(monkeypatch: pytest.MonkeyPatch, fetch: Any) -> None:
    """Every call that reads Ollama, through `fetch`."""
    monkeypatch.setattr(ollama, "get", fetch)  # read when called: profiles'
    monkeypatch.setattr(trial.init, "__defaults__", (32768, fetch, trial.MAX_OUTPUT, None))


def test_a_profile_records_the_model_as_its_server_serves_it(folders: Path) -> None:
    record = profiles.add("big", "qwen3:8b", 16384, None, fetch=_ollama({"qwen3:8b": DIGEST}))
    saved = json.loads((folders / "mydata" / "models.json").read_text())["profiles"]["big"]
    assert saved == record
    assert (saved["name"], saved["context"], saved["max_output"]) == ("qwen3:8b", 16384, None)
    assert (saved["ollama_version"], saved["model_digest"]) == ("0.99.1", DIGEST)
    flags = profiles.check("big", fetch=_ollama({"qwen3:8b": DIGEST}))
    assert flags == profiles.Flags("qwen3:8b", None, 16384, None)


def test_a_profile_is_made_once_unless_replaced() -> None:
    fetch = _ollama({"qwen3:8b": DIGEST})
    profiles.add("big", "qwen3:8b", fetch=fetch)
    with pytest.raises(profiles.ProfileError, match="--replace"):
        profiles.add("big", "qwen3:8b", fetch=fetch)
    profiles.add("big", "qwen3:8b", fetch=_ollama({"qwen3:8b": OTHER}), replace=True)
    assert profiles.get("big")["model_digest"] == OTHER
    with pytest.raises(profiles.ProfileError, match="lowercase"):
        profiles.add("Big Model", "qwen3:8b", fetch=fetch)


def test_a_model_the_server_doesnt_hold_is_refused_and_nothing_saved(folders: Path) -> None:
    with pytest.raises(profiles.ProfileError, match="ollama pull qwen3:8b"):
        profiles.add("big", "qwen3:8b", fetch=_ollama({}))
    assert not (folders / "mydata" / "models.json").exists()


def test_a_missing_profile_names_the_ones_there_are() -> None:
    with pytest.raises(profiles.ProfileError, match=r"none yet.*model-add big"):
        profiles.check("big", fetch=_ollama({}))
    profiles.add("small", "qwen3:1.7b", fetch=_ollama({"qwen3:1.7b": DIGEST}))
    with pytest.raises(profiles.ProfileError, match="profiles: small"):
        profiles.get("big")


def test_a_renamed_model_is_refused() -> None:
    profiles.add("big", "qwen3:8b", fetch=_ollama({"qwen3:8b": DIGEST}))
    renamed = _ollama({"qwen3:8b-q4": DIGEST})  # the same bytes under another name
    with pytest.raises(profiles.ProfileError, match="profile big: Ollama doesn't hold qwen3:8b"):
        profiles.check("big", fetch=renamed)


def test_a_changed_digest_or_ollama_version_is_refused() -> None:
    profiles.add("big", "qwen3:8b", fetch=_ollama({"qwen3:8b": DIGEST}))
    with pytest.raises(profiles.ProfileError, match=r"model digest is e+, not the profile's d+"):
        profiles.check("big", fetch=_ollama({"qwen3:8b": OTHER}))
    with pytest.raises(profiles.ProfileError, match=r"ollama version is 0\.99\.2"):
        profiles.check("big", fetch=_ollama({"qwen3:8b": DIGEST}, version="0.99.2"))


def test_a_profile_on_a_local_server_checks_it_still_lists_the_model() -> None:
    def server(models: list[str]) -> Any:
        return lambda url, timeout: {"data": [{"id": m} for m in models]}

    url = "http://127.0.0.1:8000/v1"
    profiles.add("remote", "Qwen/Qwen3-32B", server=url, fetch=server(["Qwen/Qwen3-32B"]))
    assert profiles.check("remote", fetch=server(["Qwen/Qwen3-32B"])).server == url
    with pytest.raises(profiles.ProfileError, match="doesn't list Qwen/Qwen3-32B"):
        profiles.check("remote", fetch=server(["other"]))
    with pytest.raises(profiles.ProfileError, match=r"127\.0\.0\.1"):
        profiles.add("far", "m", server="http://192.168.1.20:8000/v1", fetch=server(["m"]))


def test_trial_init_with_a_profile_records_what_the_flags_record(
    monkeypatch: pytest.MonkeyPatch, folders: Path
) -> None:
    _serving(monkeypatch, _ollama({"qwen3:8b": DIGEST}))
    assert cli.main(["model-add", "big", "--model", "qwen3:8b", "--context", "16384",
                     "--max-output", "4096"]) == 0  # fmt: skip
    assert cli.main(["trial-init", "by-profile", "--profile", "big"]) == 0
    assert cli.main(["trial-init", "by-flags", "--model", "qwen3:8b", "--context", "16384",
                     "--max-output", "4096"]) == 0  # fmt: skip

    def read(name: str) -> dict[str, Any]:
        found: dict[str, Any] = json.loads((folders / "trials" / name / "model.json").read_text())
        found.pop("made")
        return found

    assert read("by-profile") == read("by-flags")
    assert read("by-profile")["max_output"] == 4096


def test_the_flags_defaults_are_unchanged(monkeypatch: pytest.MonkeyPatch, folders: Path) -> None:
    _serving(monkeypatch, _ollama({"qwen3:8b": DIGEST}))
    assert cli.main(["trial-init", "plain", "--model", "qwen3:8b"]) == 0
    assert cli.main(["trial-init", "none", "--model", "qwen3:8b", "--max-output", "0"]) == 0
    plain = json.loads((folders / "trials" / "plain" / "model.json").read_text())
    none = json.loads((folders / "trials" / "none" / "model.json").read_text())
    assert (plain["context"], plain["max_output"], none["max_output"]) == (32768, 8192, None)


def test_a_profile_and_its_flags_together_are_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _serving(monkeypatch, _ollama({"qwen3:8b": DIGEST}))
    cli.main(["model-add", "big", "--model", "qwen3:8b"])
    capsys.readouterr()
    assert cli.main(["trial-init", "t", "--profile", "big", "--model", "qwen3:8b"]) == 1
    assert "give --profile or --model, not both" in capsys.readouterr().err
    assert cli.main(["trial-init", "t"]) == steps.USAGE
    assert cli.main(["data-run", "d", "--profile", "big", "--max-output", "10"]) == 1
    assert "--max-output, not both" in capsys.readouterr().err


def _dataset(tmp_path: Path, budget: str | None = None) -> None:
    frame = pd.DataFrame({"a": range(100), "label": ["x", "y"] * 50})
    frame.to_csv(tmp_path / "d.csv", index=False)
    mydata.add(tmp_path / "d.csv", "label", budget=budget)


def test_data_run_with_a_profile_runs_as_with_its_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _serving(monkeypatch, _ollama({"qwen3:8b": DIGEST}))
    _dataset(tmp_path)
    seen: list[tuple[Any, ...]] = []
    monkeypatch.setattr(mydata, "run", lambda *a: seen.append(a) or 0)
    cli.main(["model-add", "big", "--model", "qwen3:8b"])
    assert cli.main(["data-run", "d", "--profile", "big"]) == 0
    assert cli.main(["data-run", "d", "--model", "qwen3:8b"]) == 0
    assert seen[0] == seen[1] == ("d", "v2.strip", (0,), "qwen3:8b", None, 8192)


def test_data_run_refuses_a_profile_whose_context_isnt_the_datasets_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _serving(monkeypatch, _ollama({"qwen3:8b": DIGEST}))
    _dataset(tmp_path, budget="context=65536")
    monkeypatch.setattr(mydata, "run", lambda *a: 0)
    cli.main(["model-add", "big", "--model", "qwen3:8b"])
    assert cli.main(["data-run", "d", "--profile", "big"]) == 1
    assert "Make a profile with --context 65536" in capsys.readouterr().err


def test_data_run_refuses_a_profile_whose_model_changed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _serving(monkeypatch, _ollama({"qwen3:8b": DIGEST}))
    _dataset(tmp_path)
    ran: list[Any] = []
    monkeypatch.setattr(mydata, "run", lambda *a: ran.append(a) or 0)
    cli.main(["model-add", "big", "--model", "qwen3:8b"])
    _serving(monkeypatch, _ollama({"qwen3:8b": OTHER}))
    assert cli.main(["data-run", "d", "--profile", "big"]) == 1
    assert "another model under that name" in capsys.readouterr().err and not ran


def test_doctor_checks_a_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    _serving(monkeypatch, _ollama({"qwen3:8b": DIGEST}))
    profiles.add("big", "qwen3:8b")
    found = doctor._profile("big")
    assert found.ok and found.said == "qwen3:8b on Ollama 0.99.1, context 32,768, at most " \
        "8,192 tokens a reply"  # fmt: skip
    assert not doctor._profile("none").ok
    assert "model-add none" in (doctor._profile("none").fix or "")
    _serving(monkeypatch, _ollama({}))
    gone = doctor._profile("big")
    assert not gone.ok and "doesn't hold qwen3:8b" in gone.said

    def down(url: str, timeout: float) -> dict[str, Any]:
        raise OSError("connection refused")

    _serving(monkeypatch, down)
    assert "doesn't answer" in doctor._profile("big").said
