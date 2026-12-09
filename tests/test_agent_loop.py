import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from conftest import PROTOCOL_CALLS

from agentic_ml.agents import loop
from agentic_ml.agents.model import Message, Reply, ScriptedModel, ToolCall
from agentic_ml.agents.model import ToolSpec as Spec
from agentic_ml.tools import mcp
from agentic_ml.tools.toolbox import ToolBox


class LocalTools:
    """The tools through the server's message handling, in this process."""

    def __init__(self, tools: ToolBox) -> None:
        self.tools, self.requests = tools, 0

    def specs(self) -> list[Spec]:
        return [
            {"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]}
            for t in mcp.tool_list()
        ]

    def call(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        self.requests += 1
        params = {"name": name, "arguments": dict(arguments)}
        reply = mcp.handle(
            self.tools, {"id": self.requests, "method": "tools/call", "params": params}
        )
        assert reply is not None
        result: dict[str, Any] = reply["result"]["structuredContent"]
        return result

    def fits(self, name: str, arguments: Mapping[str, Any]) -> bool:
        self.requests += 1
        params = {"name": name, "arguments": dict(arguments)}
        reply = mcp.handle(self.tools, {"id": self.requests, "method": "harness/fits",
                                        "params": params})  # fmt: skip
        assert reply is not None
        return bool(reply["result"]["fits"])


class NoTools:
    def specs(self) -> list[Spec]:
        return []

    def call(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        return {"error": f"there is no tool {name!r}"}

    def fits(self, name: str, arguments: Mapping[str, Any]) -> bool:
        return False


class AnyTools(NoTools):
    def call(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        return {"done": name}


def toolbox(out: Path, trials: int = 1) -> ToolBox:
    """A small table, and one configuration to score: the baseline spends it, so finish is
    accepted right after it."""
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    train = x.assign(__target__=np.where(x["a"] + rng.normal(size=300) > 0, "yes", "no"))
    return ToolBox(train, seed=0, threads=1, out=out, trials=trials)


def run(model: ScriptedModel, tools: Any = None, **kwargs: Any) -> loop.Outcome:
    settings = {"seed": 0, "seconds": 90, "context": 32768, **kwargs}
    return loop.run(model, tools or NoTools(), loop.role("v1"), **settings)


def test_a_scripted_agent_runs_the_protocol_and_finishes(
    tmp_path: Path, protocol_agent: ScriptedModel
) -> None:
    outcome = run(protocol_agent, LocalTools(toolbox(tmp_path)))

    assert (outcome.finished, outcome.ended) == (True, "finished")
    assert (outcome.model_calls, outcome.tool_calls, outcome.refused_calls) == (7, 7, 0)
    assert json.loads((tmp_path / "estimate.json").read_text())["estimate"] > 0.5
    first = protocol_agent.calls[0]
    assert first[0] == {"role": "system", "content": loop.role("v1")}
    assert first[1] == {"role": "user", "content": loop.START}


def test_a_case_stops_once_its_feature_set_is_committed(
    tmp_path: Path, protocol_agent: ScriptedModel
) -> None:
    outcome = run(protocol_agent, LocalTools(toolbox(tmp_path)), stop_after="commit_features")

    assert (outcome.finished, outcome.ended) == (False, "stopped after commit_features")
    assert outcome.tool_calls == 6  # everything before finish


def test_replies_without_a_tool_call_get_a_nudge_and_end_the_run_after_three() -> None:
    outcome = run(ScriptedModel(lambda messages: Reply("The data looks fine to me.")))

    assert (outcome.finished, outcome.ended, outcome.model_calls) == (False, "no tool call", 3)
    assert sum(m["content"] == loop.NUDGE for m in outcome.transcript) == 2


def test_an_unreadable_call_is_a_miss_that_tells_the_model_why() -> None:
    error = "XML syntax error on line 3: element <function> closed by </parameter>"
    broken = Reply("", unreadable=error)
    replies = [broken, Reply("", [ToolCall("profile", {}, "c1")]), broken, broken, broken]
    outcome = run(ScriptedModel(replies), AnyTools())

    told = [m["content"] for m in outcome.transcript if m["role"] == "user"][1:]
    assert told[0] == loop.UNREADABLE.format(error=error)
    assert outcome.unreadable_calls == 4
    # a valid call in between resets the count, as for any reply without a call
    assert (outcome.ended, outcome.model_calls, outcome.harness_stop) == ("no tool call", 5, False)


def test_a_refused_call_goes_back_to_the_model(tmp_path: Path) -> None:
    replies = [Reply("", [ToolCall("finish", {"learner": "lgbm"}, "c0")])] + [Reply("ok")] * 3
    outcome = run(ScriptedModel(replies), LocalTools(toolbox(tmp_path)))

    assert outcome.refused_calls == 1
    result = next(m for m in outcome.transcript if m["role"] == "tool")
    assert "commit the feature set first" in json.loads(result["content"])["error"]


def test_a_run_that_reaches_the_safety_cutoff_is_the_harnesss_stop() -> None:
    now = [0.0]

    def slow(messages: Sequence[Message]) -> Reply:
        now[0] += 40
        return Reply("", [ToolCall("profile", {}, "")])

    outcome = run(ScriptedModel(slow), seconds=60, clock=lambda: now[0])
    assert (outcome.ended, outcome.harness_stop, outcome.model_calls) == ("cutoff", True, 2)
    assert outcome.model_seconds == 80


def test_a_call_cut_off_at_the_cutoff_still_counts_as_the_models_time() -> None:
    now = [0.0]

    def cut_off(messages: Sequence[Message]) -> Reply:
        now[0] += 50
        if now[0] > 60:
            raise TimeoutError("timed out")
        return Reply("", [ToolCall("profile", {}, "")])

    outcome = run(ScriptedModel(cut_off), seconds=60, clock=lambda: now[0])
    assert (outcome.ended, outcome.model_calls, outcome.model_seconds) == ("cutoff", 1, 100)


def test_the_last_model_calls_accept_only_commit_and_finish() -> None:
    profile = Reply("", [ToolCall("profile", {}, "")])
    outcome = run(ScriptedModel(lambda messages: profile), AnyTools(), max_calls=5)

    results = [json.loads(m["content"]) for m in outcome.transcript if m["role"] == "tool"]
    assert [r["model_calls_left"] for r in results] == [4, 3, 2, 1, 0]
    assert [r.get("error") == loop.FINAL for r in results] == [False, False, True, True, True]
    assert outcome.ended == "model calls"
    assert sum(m["content"] == loop.FINAL for m in outcome.transcript if m["role"] == "user") == 1


def test_a_reply_that_had_to_load_the_model_counts_as_a_reload() -> None:
    replies = [
        Reply("", [ToolCall("profile", {}, "")], input_tokens=900, load_seconds=0.01),
        Reply("", [ToolCall("audit", {}, "")], input_tokens=2400, load_seconds=3.2),
        *[Reply("done")] * 3,
    ]
    outcome = run(ScriptedModel(replies))
    assert (outcome.model_reloads, outcome.max_prompt_tokens) == (1, 2400)


def test_a_model_server_that_fails_is_the_harnesss_stop() -> None:
    def broken(messages: Sequence[Message]) -> Reply:
        raise ConnectionError("model server down")

    outcome = run(ScriptedModel(broken))
    assert (outcome.finished, outcome.harness_stop) == (False, True)
    assert outcome.ended.startswith("model server: ConnectionError")


class Memory:
    def __init__(self) -> None:
        self.events: list[str] = []

    def load(self) -> float:
        self.events.append("load")
        return 0.0

    def unload(self) -> None:
        self.events.append("unload")


def test_in_unload_mode_the_model_leaves_memory_before_each_call_that_fits_a_model(
    tmp_path: Path, protocol_agent: ScriptedModel
) -> None:
    memory = Memory()
    outcome = run(protocol_agent, LocalTools(toolbox(tmp_path)), unload=memory)

    assert outcome.finished
    # audit, baseline and finish fit models; each unload is followed by a load before the
    # next reply, and there is no reply after finish
    assert memory.events == ["unload", "load", "unload", "load", "unload"]
    assert outcome.unloads == 3


def test_a_refused_call_or_a_result_the_tools_have_keeps_the_model_loaded(
    tmp_path: Path,
) -> None:
    calls = [("baseline", {}), ("audit", {}), ("audit", {}), ("finish", {"learner": "lgbm"})]
    replies = [Reply("", [ToolCall(name, arguments, f"c{i}")])
               for i, (name, arguments) in enumerate(calls)]  # fmt: skip
    memory = Memory()
    outcome = run(ScriptedModel([*replies, *[Reply("ok")] * 3]), LocalTools(toolbox(tmp_path)),
                  unload=memory)  # fmt: skip

    # baseline is refused before record_audit, the second audit shows the first, and finish is
    # refused before commit_features: only the first audit fits a model
    assert outcome.refused_calls == 2
    assert memory.events == ["unload", "load"]
    assert outcome.unloads == 1


def test_old_tool_results_shrink_once_the_prompt_nears_the_context() -> None:
    big = json.dumps({"rows": 5, "columns": [{"column": f"c{i}"} for i in range(300)]})
    messages: list[Message] = [{"role": "system", "content": "role"}]
    for _ in range(10):
        messages += [{"role": "assistant", "content": "", "tool_calls": []},
                     {"role": "tool", "tool_name": "profile", "content": big}]  # fmt: skip

    shrunk = loop.cut(messages, [], context=6000)

    results = [m for m in messages if m["role"] == "tool"]
    assert all(m["content"] == big for m in results[-loop.KEPT_RESULTS :])
    cut = [m for m in results if m.get("cut")]
    assert cut and cut == results[: len(cut)]  # the oldest go first
    assert shrunk == len(cut)
    assert json.loads(cut[0]["content"]) == {"rows": 5, "cut_to_save_context": ["columns"]}
    before = json.dumps(messages)
    assert loop.cut(messages, [], context=6000) == 0
    assert json.dumps(messages) == before  # a cut result is never cut again


def test_the_same_refused_call_gets_a_warning_and_then_ends_the_run_as_stuck(
    tmp_path: Path,
) -> None:
    same = Reply("", [ToolCall("finish", {"learner": "lgbm"}, "c")])
    outcome = run(ScriptedModel(lambda messages: same), LocalTools(toolbox(tmp_path)))

    assert outcome.ended == f"stuck: the same call refused {loop.MAX_SAME_REFUSALS} times"
    # finish before baseline: the tools refuse it, and the loop makes it wait WAITS times too,
    # the last by a tune of its own, which the tools refuse before the baseline
    assert outcome.refused_calls == loop.MAX_SAME_REFUSALS + loop.WAITS
    warnings = sum(m["content"] == loop.REPEATED for m in outcome.transcript)
    assert warnings == loop.MAX_SAME_REFUSALS - 2  # from the second refusal until the stop


def test_refusals_of_the_same_call_end_the_run_even_with_other_calls_between_them(
    tmp_path: Path,
) -> None:
    # bonsai-2:4b's check on cmc: record_audit without its argument, then baseline, 47 times
    pair = [ToolCall("record_audit", {}, "a"), ToolCall("baseline", {}, "b")]

    def alternate(messages: Sequence[Message]) -> Reply:
        done = sum(m["role"] == "tool" for m in messages)
        return Reply("", [pair[done % 2]])

    outcome = run(ScriptedModel(alternate), LocalTools(toolbox(tmp_path)))

    assert outcome.ended == f"stuck: the same call refused {loop.MAX_SAME_REFUSALS} times"
    assert outcome.model_calls == outcome.refused_calls == 2 * loop.MAX_SAME_REFUSALS - 1
    assert not any(m["content"] == loop.REPEATED for m in outcome.transcript)  # never in a row


class Budget(NoTools):
    """Tools that report a work budget, and a tune that ends for memory."""

    def call(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        if name == "finish":
            return {"done": name}
        return {"ended": "memory", "trials_left": 4} if name == "tune" else {"trials_left": 5}


def script(*names: str) -> ScriptedModel:
    replies = [Reply("", [ToolCall(n, {"learner": "lgbm"} if n == "finish" else {}, f"c{i}")])
               for i, n in enumerate(names)]  # fmt: skip
    return ScriptedModel(replies)


def test_finish_waits_until_the_budget_is_spent_and_points_to_a_tune_that_spends_it(
    tmp_path: Path,
) -> None:
    calls = [*PROTOCOL_CALLS[:-1], PROTOCOL_CALLS[-1], ("tune", {"learner": "lgbm",
             "max_trials": 2}), PROTOCOL_CALLS[-1]]  # fmt: skip
    replies = [Reply("", [ToolCall(n, a, f"c{i}")]) for i, (n, a) in enumerate(calls)]
    outcome = run(ScriptedModel(replies), LocalTools(toolbox(tmp_path, trials=3)))

    assert (outcome.finished, outcome.refused_calls) == (True, 1)
    waited = json.loads(outcome.transcript[-5]["content"])
    assert waited["error"] == loop.SPEND.format(left=2)
    assert waited["valid_call"] == {"name": "tune", "arguments": {"learner": "lgbm",
                                                                  "max_trials": 2}}  # fmt: skip
    assert json.loads((tmp_path / "estimate.json").read_text())["estimate"] > 0.5


class Spends(NoTools):
    """Tools with 5 configurations left until a tune spends them, recording each call."""

    def __init__(self, tune_error: bool = False) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.left, self.tune_error = 5, tune_error

    def call(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        self.calls.append((name, dict(arguments)))
        if name == "finish":
            return {"done": name, "trials_left": self.left}
        if name == "tune":
            if self.tune_error:
                return {"error": "no", "trials_left": self.left}
            self.left = 0
        return {"trials_left": self.left}


def test_on_the_third_wait_the_loop_runs_the_suggested_tune_and_marks_it_as_its_own() -> None:
    tools = Spends()
    outcome = run(script("profile", *["finish"] * 9), tools)

    # finish waits twice, then the loop tunes in place of the third, then finish goes through
    assert (outcome.finished, outcome.refused_calls, outcome.model_calls) == (True, 2, 5)
    assert tools.calls == [("profile", {}), ("tune", {"learner": "lgbm", "max_trials": 5}),
                           ("finish", {"learner": "lgbm"})]  # fmt: skip
    assert outcome.loop_tunes == [{"model_call": 4, "tool_call": 2,
                                   "arguments": {"learner": "lgbm", "max_trials": 5}}]  # fmt: skip
    tuned = json.loads(outcome.transcript[-3]["content"])
    assert (tuned["trials_left"], tuned["note"]) == (0, loop.TUNED.format(waits=3, left=5))
    assert outcome.transcript[-3]["tool_name"] == "finish"  # the call it answers


def test_finish_goes_through_after_three_waits_if_the_loops_tune_is_refused() -> None:
    tools = Spends(tune_error=True)
    outcome = run(script("profile", *["finish"] * 9), tools)

    assert (outcome.finished, outcome.refused_calls, outcome.model_calls) == (True, 3, 5)
    assert [name for name, _ in tools.calls] == ["profile", "tune", "finish"]
    assert len(outcome.loop_tunes) == 1


def test_a_run_without_waits_has_no_loop_tunes() -> None:
    outcome = run(script("profile", "tune", "finish"), Budget())

    assert outcome.loop_tunes == []


def test_finish_doesnt_wait_in_the_last_calls_since_no_tune_could_run_there() -> None:
    outcome = run(script("profile", "profile", "finish"), Budget(), max_calls=6)

    # finish at 3 calls left: a tune after it would land in the last calls
    assert (outcome.finished, outcome.refused_calls) == (True, 0)


def test_finish_is_accepted_with_configurations_left_once_a_tune_ends_for_memory() -> None:
    outcome = run(script("profile", "tune", "finish"), Budget())

    assert (outcome.finished, outcome.refused_calls) == (True, 0)
