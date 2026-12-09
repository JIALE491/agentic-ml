from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agentic_ml.agents import loop
from agentic_ml.agents.calls import Recorded, Replayed
from agentic_ml.agents.model import Reply, ScriptedModel, ToolCall, ToolSpec

REPLIES = [
    Reply("", [ToolCall("describe_task", {}, "c0")], input_tokens=900, output_tokens=12),
    Reply("", [ToolCall("finish", {"learner": "lgbm"}, "c1")], thinking="lgbm is fine"),
]


class FixedTools:
    """Tools that always give the same results, so a replay sees the same messages."""

    def specs(self) -> list[ToolSpec]:
        return [{"name": "describe_task", "description": "", "parameters": {"type": "object"}}]

    def call(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        return {"rows": 10} if name == "describe_task" else {"estimate": 0.8}

    def fits(self, name: str, arguments: Mapping[str, Any]) -> bool:
        return name == "finish"


def run(model: Any, seed: int = 3) -> loop.Outcome:
    return loop.run(model, FixedTools(), "role", seed=seed, seconds=60, context=32768)


def test_a_recorded_run_replays_from_its_call_log_without_a_model(tmp_path: Path) -> None:
    log = tmp_path / "calls.jsonl"
    recorded = Recorded(ScriptedModel(REPLIES), log)
    first = run(recorded)

    replayed = run(Replayed(log, recorded.name, recorded.settings()))

    assert first.finished and replayed.finished
    assert replayed.transcript == first.transcript
    assert len(log.read_text().splitlines()) == 2


def test_a_request_the_log_doesnt_hold_stops_the_replay(tmp_path: Path) -> None:
    log = tmp_path / "calls.jsonl"
    recorded = Recorded(ScriptedModel(REPLIES), log)
    run(recorded)

    other_seed = run(Replayed(log, recorded.name, recorded.settings()), seed=4)
    assert not other_seed.finished
    assert "ReplayMiss" in other_seed.ended
