"""The agent loop, on LangGraph's StateGraph (docs/adr/0027-agent-loop.md,
docs/adr/0028-stuck-agents.md, docs/adr/0054-repeated-refusals.md, docs/adr/0090, docs/adr/0094;
the port: docs/adr/0119, section 9, and docs/loop-contract.md).

Two nodes, one step at a time: `request` makes one model request with the checks before it, and
`calls` sends that reply's tool calls in order. The state is the project's own, every model call
still goes through the run's call log and replay cache, and tracing is off.

The model gets the role's prompt and the tools. Each tool call it makes goes to the tool
server in the sandbox, and the result comes back as the next message. Nothing the model
writes runs anywhere else.

A run's budget is work: the tools' configurations, and the model's calls (docs/adr/0045). The
only time limit is a safety cutoff for hangs. Reaching it, or a model server that fails, is the
harness's stop, not the agent's failure.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib import resources
from typing import Any, Protocol, TypedDict

from langgraph.graph import END, StateGraph
from langgraph.graph import START as START_NODE
from langsmith.run_helpers import tracing_context

from agentic_ml.agents.model import Message, Model, Reply, ToolSpec, assistant_message

START = "Start with describe_task."
NUDGE = "Reply with a tool call. Nobody reads plain text here, and only finish ends the run."
# After a tool call the server couldn't read: the model's miss, like a reply without a call
# (docs/adr/0058-unreadable-calls-and-the-memory-test.md)
UNREADABLE = "Your tool call couldn't be read: {error}. Reply with one tool call."
REPEATED = (
    "That call was refused again, for the same reason. The result's valid_call is accepted now: "
    "use it, or change your call as the error says."
)
MAX_REPLIES_WITHOUT_A_CALL = 3
MODEL_CALLS = 100  # each run's model calls (docs/adr/0045-a-work-budget.md)
FINISH_CALLS = 3  # the last calls accept only these tools:
ENDGAME = ("commit_features", "finish")
FINAL = (
    f"Only commit_features and finish are accepted in the last {FINISH_CALLS} model calls. Call "
    "finish: with no arguments, it fits the best configuration evaluated on the committed "
    "feature set."
)
# finish waits until the work budget is spent (docs/adr/0090-spend-the-budget.md)
SPEND = (
    "{left} configurations are still left to score. finish is accepted once they are spent, or "
    "once a tune ends for memory. The result's valid_call tunes with all of them."
)
WAITS = 3  # finish waits this many times in a run at most
# On the last wait, the loop runs the tune itself (docs/adr/0094-the-loop-spends-the-budget.md)
TUNED = (
    "finish waited {waits} times, so the loop ran the suggested tune for the {left} "
    "configurations left. Its result is here. Call finish now."
)
# Tools that fit models. In "unload" mode the model leaves memory right before a call to one,
# once the tools say the call will fit a model (docs/adr/0047, docs/adr/0053).
TRAINING = frozenset({"audit", "baseline", "evaluate", "tune", "finish"})
RELOAD_SECONDS = 0.5  # a reply that spent longer loading found the model unloaded (ADR 0035)
# With feedback off (docs/adr/0108), the loop's refusals give their reason without the call to
# make, as the tools' do. The forced tune on finish's last wait still runs.
REPEATED_REASON = "That call was refused again, for the same reason."
FINAL_REASON = (
    f"Only commit_features and finish are accepted in the last {FINISH_CALLS} model calls."
)
SPEND_REASON = (
    "{left} configurations are still left to score. finish is accepted once they are spent, or "
    "once a tune ends for memory."
)
TUNED_REASON = (
    "finish waited {waits} times, so the loop ran a tune for the {left} configurations left. "
    "Its result is here. Call finish now."
)
MAX_SAME_REFUSALS = 5  # the same call refused this many times, in a row or not: the agent is stuck
CHARS_PER_TOKEN = 3  # JSON-heavy text; an estimate that errs on the long side
CUT_AT = 0.75  # cut old tool results once the prompt passes this share of the context
KEPT_RESULTS = 6  # the latest tool results always stay whole


def role(name: str) -> str:
    return resources.files("agentic_ml.agents").joinpath(f"roles/{name}.md").read_text()


class Tools(Protocol):
    def specs(self) -> list[ToolSpec]: ...

    def call(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]: ...

    def fits(self, name: str, arguments: Mapping[str, Any]) -> bool:
        """Whether the call would fit a model now (docs/adr/0053). It never raises: when the
        tools can't tell, it says yes, since freeing memory only costs time."""
        ...


class Memory(Protocol):
    """Where the model is held, so the loop can free it while the tools train."""

    def load(self) -> float: ...

    def unload(self) -> None: ...


@dataclass
class Outcome:
    finished: bool = False
    # finished, model calls, no tool call, stuck: ..., tools gone: ..., cutoff, model server: ...
    ended: str = ""
    harness_stop: bool = False  # the cutoff, or the model server failed: the run runs again once
    model_calls: int = 0
    model_seconds: float = 0.0  # waiting for the model, as the loop's clock saw it
    tool_calls: int = 0
    refused_calls: int = 0  # tool calls that came back with an error
    unreadable_calls: int = 0  # replies whose tool call the server couldn't read
    model_reloads: int = 0  # replies that had to load the model again without being asked to
    unloads: int = 0  # times the loop freed the model for training, in "unload" mode
    reload_seconds: float = 0.0  # loading it again after those
    max_prompt_tokens: int = 0  # the longest prompt, as the model counted it
    cut_results: int = 0  # old tool results shrunk to keep the prompt in the window
    # the tunes the loop ran in finish's place, not the model's: each with its model call, its
    # number among the calls the tools received, and its arguments (docs/adr/0094)
    loop_tunes: list[dict[str, Any]] = field(default_factory=list)
    transcript: list[Message] = field(default_factory=list)


@dataclass
class _Run:
    """The loop's state between graph steps: the project's own, not LangChain's messages."""

    model: Model
    tools: Tools
    send: Callable[[str, Mapping[str, Any]], dict[str, Any]]
    seed: int
    context: int
    max_calls: int
    clock: Callable[[], float]
    stop_after: str | None
    unload: Memory | None
    feedback: bool
    cutoff: float
    specs: list[ToolSpec]
    messages: list[Message]
    outcome: Outcome
    misses: int = 0
    refused: tuple[str, str] | None = None  # the last call, if the tools refused it
    same: int = 0  # times in a row
    refusals: Counter[tuple[str, str]] = field(default_factory=Counter)  # each call's, in the run
    unloaded: bool = False
    trials_left: int | None = None  # as the tools' last result gave it
    tuned_out: bool = False  # the last tune ended for memory: its learner can't use the rest
    waited: int = 0  # times finish waited
    sent: int = 0  # calls the tools received, the loop's own among them
    reply: Reply | None = None  # the reply whose calls the next step handles
    next: str = ""  # the step after this one: "request", "calls" or "end"


class _State(TypedDict):
    run: _Run


def _request(state: _State) -> _State:
    """One model request, with the checks before it (docs/loop-contract.md, section 2, steps 1
    to 8). A reply with tool calls goes to `calls`; a reply without one asks again."""
    r = state["run"]
    o = r.outcome
    r.next = "end"
    if o.model_calls >= r.max_calls:
        o.ended = "model calls"
        return state
    left = r.cutoff - r.clock()
    if left <= 0:
        o.ended, o.harness_stop = "cutoff", True
        return state
    o.cut_results += cut(r.messages, r.specs, r.context)
    began = r.clock()
    try:
        if r.unloaded and r.unload is not None:
            r.unload.load()  # with its window checked (docs/adr/0035)
            r.unloaded = False
            o.reload_seconds += r.clock() - began
            began = r.clock()
        reply = r.model.reply(r.messages, r.specs, r.seed, left)
    except Exception as error:  # a model server that fails or hangs: the harness's stop
        o.model_seconds += r.clock() - began
        o.harness_stop = True
        o.ended = "cutoff" if r.clock() >= r.cutoff else f"model server: {error!r}"
        return state
    o.model_calls += 1
    o.model_seconds += r.clock() - began
    if reply.load_seconds > RELOAD_SECONDS:
        o.model_reloads += 1
    o.max_prompt_tokens = max(o.max_prompt_tokens, reply.input_tokens)
    r.messages.append(assistant_message(reply))
    if reply.unreadable:
        o.unreadable_calls += 1
    if not reply.tool_calls:  # an unreadable call counts as a reply without one
        r.misses += 1
        if r.misses == MAX_REPLIES_WITHOUT_A_CALL:
            o.ended = "no tool call"
            return state
        nudge = UNREADABLE.format(error=reply.unreadable) if reply.unreadable else NUDGE
        r.messages.append({"role": "user", "content": nudge})
        r.next = "request"
        return state
    r.misses = 0
    r.reply, r.next = reply, "calls"
    return state


def _calls(state: _State) -> _State:
    """Each tool call of the reply, in order, then the last-calls notice (docs/loop-contract.md,
    section 2, steps 9 and 10)."""
    r = state["run"]
    o = r.outcome
    assert r.reply is not None
    r.next = "end"
    calls_left = r.max_calls - o.model_calls
    for call in r.reply.tool_calls:
        waits = False  # finish, held by the loop until the budget is spent
        name = call.name  # the tool that ran: tune, when the loop ran it for finish
        if calls_left < FINISH_CALLS and call.name not in ENDGAME:
            result: dict[str, Any] = {"error": FINAL if r.feedback else FINAL_REASON}
        elif (
            call.name == "finish"
            and r.waited < WAITS
            and _unspent(r.trials_left, r.tuned_out, calls_left)
        ):
            waits, spare = True, r.trials_left or 0
            r.waited += 1
            result = _spend(call.arguments, spare)
            tune = result["valid_call"]["arguments"]
            if not r.feedback:  # the reason, without the call that would fix it
                result = {"error": SPEND_REASON.format(left=spare), "trials_left": spare}
            if r.waited == WAITS:  # the last wait: the loop runs the tune (docs/adr/0094)
                name = "tune"
                try:
                    result = r.send(name, tune)
                except Exception as error:  # the server stopped answering
                    o.ended = f"tools gone: {error!r}"
                    return state
                o.loop_tunes.append({"model_call": o.model_calls,
                                     "tool_call": r.sent, "arguments": tune})  # fmt: skip
                if "error" not in result:
                    note = TUNED if r.feedback else TUNED_REASON
                    result = {**result, "note": note.format(waits=WAITS, left=spare)}
        else:
            try:
                result = r.send(call.name, call.arguments)
            except Exception as error:  # the server stopped answering
                o.ended = f"tools gone: {error!r}"
                return state
        if isinstance(result.get("trials_left"), int):
            r.trials_left = result["trials_left"]
        if name == "tune" and "error" not in result:
            r.tuned_out = result.get("ended") == "memory"
        result = {**result, "model_calls_left": calls_left}
        o.tool_calls += 1
        r.messages.append({"role": "tool", "tool_name": call.name, "tool_call_id": call.id,
                           "content": json.dumps(result)})  # fmt: skip
        if "error" not in result:
            r.refused, r.same = None, 0
            if name == "finish":
                o.finished, o.ended = True, "finished"
                return state
            if call.name == r.stop_after:
                o.ended = f"stopped after {call.name}"
                return state
            continue
        o.refused_calls += 1
        if waits:  # not toward stuck: WAITS bounds it
            continue
        signature = (call.name, json.dumps(call.arguments, sort_keys=True))
        r.same = r.same + 1 if signature == r.refused else 1
        r.refused = signature
        r.refusals[signature] += 1
        if r.refusals[signature] == MAX_SAME_REFUSALS:  # in a row or not (docs/adr/0054)
            o.ended = f"stuck: the same call refused {MAX_SAME_REFUSALS} times"
            return state
        if r.same > 1:
            r.messages.append({"role": "user", "content": REPEATED if r.feedback
                               else REPEATED_REASON})  # fmt: skip
    if calls_left == FINISH_CALLS:
        r.messages.append({"role": "user", "content": FINAL if r.feedback else FINAL_REASON})
    r.next = "request"
    return state


def _next(state: _State) -> str:
    return state["run"].next


def steps_at_most(max_calls: int) -> int:
    """The graph's largest possible number of steps: each model call is one `request` step and
    at most one `calls` step, and the run ends in a `request` step at the latest."""
    return 2 * max_calls + 1


def graph() -> Any:
    """v1's loop as a LangGraph StateGraph: one step at a time, no parallel branches, no
    retries, no node time limits and no checkpointer (docs/adr/0119, section 9)."""
    built = StateGraph(_State)
    built.add_node("request", _request)
    built.add_node("calls", _calls)
    built.add_edge(START_NODE, "request")
    built.add_conditional_edges("request", _next, {"request": "request", "calls": "calls",
                                                   "end": END})  # fmt: skip
    built.add_conditional_edges("calls", _next, {"request": "request", "end": END})
    return built.compile()


_GRAPH = graph()


def invoke(compiled: Any, state: Mapping[str, Any], steps: int) -> None:
    """Run a compiled graph to its end with tracing off, whatever the environment says: no
    LangSmith, and no network call (docs/adr/0119, section 9). The recursion limit is set above
    the graph's largest possible number of steps."""
    with tracing_context(enabled=False):
        compiled.invoke(dict(state), {"recursion_limit": steps + 1, "callbacks": []})


def run(
    model: Model,
    tools: Tools,
    prompt: str,
    *,
    seed: int,
    seconds: float,  # to the safety cutoff
    context: int,
    max_calls: int = MODEL_CALLS,
    clock: Callable[[], float] = time.monotonic,
    stop_after: str | None = None,  # a Phase 2 case ends at commit_features (docs/adr/0038)
    unload: Memory | None = None,  # given, the model leaves memory while the tools train
    feedback: bool = True,  # off: the loop's refusals give no fix (docs/adr/0108)
) -> Outcome:
    """Run the agent until finish succeeds, its model calls run out, or it stops calling tools.
    With `stop_after`, the run also ends once that tool succeeds."""
    cutoff = clock() + seconds
    specs = tools.specs()
    messages: list[Message] = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": START},
    ]
    outcome = Outcome(transcript=messages)
    holder: list[_Run] = []

    def send(name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        r = holder[0]
        # only right before a model is fitted: a call the tools refuse, or answer from what
        # they have, keeps the model loaded (docs/adr/0053)
        if (
            unload is not None
            and name in TRAINING
            and not r.unloaded
            and tools.fits(name, arguments)
        ):
            unload.unload()
            r.unloaded = True
            outcome.unloads += 1
        r.sent += 1
        return tools.call(name, arguments)

    state = _Run(model=model, tools=tools, send=send, seed=seed, context=context,
                 max_calls=max_calls, clock=clock, stop_after=stop_after, unload=unload,
                 feedback=feedback, cutoff=cutoff, specs=specs, messages=messages,
                 outcome=outcome)  # fmt: skip
    holder.append(state)
    invoke(_GRAPH, {"run": state}, steps_at_most(max_calls))
    return outcome


def _unspent(trials_left: int | None, tuned_out: bool, calls_left: int) -> bool:
    """Whether finish waits: configurations are left, the last tune didn't end for memory, and
    a tune can still run before the last model calls (docs/adr/0090)."""
    return bool(trials_left) and not tuned_out and calls_left > FINISH_CALLS


def _spend(arguments: Mapping[str, Any], left: int) -> dict[str, Any]:
    learner = arguments.get("learner")
    tune = {"learner": learner if isinstance(learner, str) else "lgbm", "max_trials": left}
    return {"error": SPEND.format(left=left), "valid_call": {"name": "tune", "arguments": tune},
            "trials_left": left}  # fmt: skip


def cut(messages: list[Message], specs: list[ToolSpec], context: int) -> int:
    """Keep the prompt inside the model's context: once it passes CUT_AT of it, the oldest
    tool results shrink to their single values, oldest first. A cut result stays cut, so
    the start of the prompt doesn't change again and the server can reuse its cache. Returns
    how many results it shrank."""
    limit = CUT_AT * context * CHARS_PER_TOKEN
    size = len(json.dumps(messages)) + len(json.dumps(specs))
    results = [m for m in messages if m["role"] == "tool"][:-KEPT_RESULTS]
    shrunk = 0
    for message in results:
        if size <= limit:
            break
        if message.get("cut"):
            continue
        before = len(message["content"])
        message["content"] = _shrunk(message["content"])
        message["cut"] = True
        size -= before - len(message["content"])
        shrunk += 1
    return shrunk


def _shrunk(content: str) -> str:
    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        return content[:200]
    if not isinstance(result, dict):
        return content[:200]
    kept = {k: v for k, v in result.items() if not isinstance(v, list | dict)}
    dropped = sorted(set(result) - set(kept))
    if dropped:
        kept["cut_to_save_context"] = dropped
    return json.dumps(kept)
