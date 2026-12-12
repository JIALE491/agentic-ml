"""The model check, without Docker or a model: what counts as a well-formed tool call, a model
that breaks them stopping the check at part 1, the projection's arithmetic, and the published
work it is measured against. Its live run is recorded in docs/other-models.md."""

import json
from pathlib import Path
from typing import Any

import pytest

from agentic_ml.agents import ollama
from agentic_ml.agents.model import Reply, ToolCall
from agentic_ml.harness import steps
from agentic_ml.platform import model_check, mydata, profiles, trial

DIGEST = "d" * 64


@pytest.fixture(autouse=True)
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(mydata, "MYDATA", tmp_path / "mydata")
    monkeypatch.setattr(trial, "TRIALS", tmp_path / "trials")

    def fetch(url: str, timeout: float) -> dict[str, Any]:
        if url.endswith("/api/version"):
            return {"version": "0.99.1"}
        return {"models": [{"name": "small:1b", "digest": DIGEST}]}

    monkeypatch.setattr(ollama, "get", fetch)
    return tmp_path


def test_a_well_formed_call_names_a_real_tool_with_arguments_its_schema_takes() -> None:
    assert model_check.malformed(Reply("", [ToolCall("describe_task", {})])) is None
    assert model_check.malformed(Reply("", [ToolCall("preview", {"rows": 5})])) is None
    assert "no tool call" in (model_check.malformed(Reply("I will call audit.")) or "")
    assert "no tool 'train'" in (model_check.malformed(Reply("", [ToolCall("train", {})])) or "")
    bad = model_check.malformed(Reply("", [ToolCall("preview", {"rows": "five"})]))
    assert bad == "preview: arguments.rows must be a whole number"
    assert "couldn't read" in (model_check.malformed(Reply("", unreadable="bad JSON")) or "")


def test_the_prompts_are_a_recorded_runs_first_five_requests() -> None:
    asked = model_check.prompts()
    assert [len(m) for m in asked] == [2, 4, 6, 8, 10]
    assert asked[0][1] == {"role": "user", "content": "Start with describe_task."}
    assert all(m[-1]["role"] in ("user", "tool") for m in asked)
    names = {s["name"] for s in model_check.specs()}
    assert {"describe_task", "audit", "record_audit", "finish"} <= names


class Chatty:
    """A server whose model answers in words, never with a tool call."""

    name = "small:1b"

    def __init__(self) -> None:
        self.asked = 0

    def load(self) -> float:
        return 0.0

    def reply(self, messages: Any, tools: Any, seed: int, timeout: float) -> Reply:
        self.asked += 1
        return Reply("Sure! First I would look at the data.", seconds=2.0, output_tokens=10)


def test_a_model_that_breaks_tool_calls_fails_at_part_1_and_runs_nothing(
    monkeypatch: pytest.MonkeyPatch, folders: Path
) -> None:
    profiles.add("small", "small:1b")
    chatty = Chatty()
    monkeypatch.setattr(trial, "client", lambda record: lambda settings, keep: chatty)
    monkeypatch.setattr(trial, "prepare", lambda found, dids: None)

    def never(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("no run after part 1 fails")

    monkeypatch.setattr(model_check, "short_run", never)
    said: list[str] = []
    result = model_check.run("small", say=said.append)
    assert chatty.asked == 20
    assert result["verdict"] == "not usable" and result["failed_part"] == "tool calls"
    assert result["parts"]["tool calls"]["said"].startswith(
        "0 of 20 calls well formed; first: request 1, seed 0: no tool call: 'Sure!"
    )
    assert said[0].startswith("tool calls        FAIL   0 of 20")
    assert said[-2].startswith("verdict           not usable (tool calls: 0 of 20")
    written = json.loads((Path(result["folder"]) / "result.json").read_text())
    assert written["verdict"] == "not usable" and "one short run" not in written["parts"]
    assert Path(result["folder"]).parent == folders / "mydata" / "models" / "small"


def test_the_cli_exits_2_for_a_verdict_and_1_for_a_refusal(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from agentic_ml import cli

    assert cli.main(["model-check", "none"]) == 1
    assert "no profile 'none'" in capsys.readouterr().err
    monkeypatch.setattr(model_check, "run", lambda name, limit: {"verdict": "slow"})
    assert cli.main(["model-check", "small"]) == steps.RECORDED
    monkeypatch.setattr(model_check, "run", lambda name, limit: {"verdict": "usable"})
    assert cli.main(["model-check", "small"]) == 0


def _case(model: float, wall: float) -> dict[str, Any]:
    return {"model_seconds": model, "wall_seconds": wall}


def test_the_projection_scales_only_the_model_time_by_the_measured_ratios() -> None:
    run = {"model_seconds": 200.0, "published_model_seconds": 100.0}  # twice as slow
    leak = {"cases": [_case(150, 170), _case(150, 170)], "published_model_seconds": 100.0}  # 3x
    work = {"runs": [(3600.0, 1800.0)] * 2, "cases": [600.0] * 6}
    found = model_check.projection(run, leak, work, limit_hours=4)
    assert found["ratios"] == [2.0, 3.0]
    # each run: 1800 s of tools, then 1800 s of model at 2x or 3x
    assert found["dev_runs_hours"] == (3.0, 4.0) and found["passed"]
    # each case: 20 s outside the model, measured, then 600 s at 2x or 3x
    assert found["leak_suite_hours"] == (round(6 * 1220 / 3600, 1), round(6 * 1820 / 3600, 1))
    assert not model_check.projection(run, leak, work, limit_hours=3.9)["passed"]
    assert "v1's 2 dev runs 3.0 to 4.0 hours (published model: 2.0)" in found["said"]


def test_the_published_model_projects_its_own_recorded_hours() -> None:
    """A model exactly as fast as the published one projects the published runs' time."""
    work = model_check.published_work()
    assert len(work["runs"]) == 24 and len(work["cases"]) == 80
    same = {"model_seconds": 1.0, "published_model_seconds": 1.0}
    leak = {"cases": [_case(1, 1)], "published_model_seconds": 1.0}
    found = model_check.projection(same, leak, work, model_check.LIMIT_HOURS)
    assert found["dev_runs_hours"][0] == found["published_dev_runs_hours"] == 4.2


def test_speed_counts_every_reply() -> None:
    calls = [{"wall_seconds": 3.0, "reply": {"seconds": 2.0, "output_tokens": 20}},
             {"wall_seconds": 9.0, "reply": {"seconds": 8.0, "output_tokens": 30}}]  # fmt: skip
    assert model_check.speed(calls)["said"] == "5 tokens a second; longest reply 9 s"


def test_a_check_folder_belongs_to_one_model_record() -> None:
    record = profiles.add("small", "small:1b")
    found = model_check.check_of("small", record)
    assert found.folder.name.startswith("check-20") and found.system("v1") == "v1.check-small"
    found.folder.mkdir(parents=True)
    found.model.write_text(json.dumps({**record, "model_digest": "e" * 64}))
    with pytest.raises(model_check.CheckError, match="another model record"):
        model_check.run("small", say=lambda line: None)
