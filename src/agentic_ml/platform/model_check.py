"""`agentic-ml model-check NAME`: does a profile's model work here, and how long would it take?

Four parts, cheapest first. A part that fails stops the check, with the reason:

1. **Tool calls.** The first 5 requests of a recorded v1 run (dataset 31, seed 2), each sent
   with 4 seeds. Every reply must call a real tool with arguments its schema accepts: the most
   common failure of a small model, found in about a minute.
2. **One short run.** v1 on dataset 31, seed 2, v1's shortest dev run, run and scored through
   the vault like any run, in the check's own data root.
3. **Leak cases.** 4 of the dev leak suite's cases on dataset 14 (`copy` and `after`, each as a
   leak and as a decoy), the cases the qwen2.5:3b pilot ran. A case with no audit recorded fails.
4. **Projection.** The published model's recorded times for v1's 24 dev runs and the dev leak
   suite's 80 cases, with their model time scaled by how much slower or faster this model was
   on the same work in parts 2 and 3. Reply speed changes as prompts grow, so it is a range.

The verdict is **usable**, **slow** (it works, but v1's 24 dev runs are projected past the
limit, 24 hours by default) or **not usable** (with the part that failed). Everything goes in
`mydata/models/NAME/check-MADE/`, MADE being when the profile was recorded; a check run again
goes on where it stopped. No published run, registry file or audit log is touched.
"""

from __future__ import annotations

import contextlib
import json
import re
import statistics
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from agentic_ml.agents import systems
from agentic_ml.agents.model import Message, Reply, ToolSpec
from agentic_ml.core.clock import utc_now
from agentic_ml.core.run_record import RunRecord
from agentic_ml.data import leaks, registry, split
from agentic_ml.harness import leak_cases, steps
from agentic_ml.harness.runner import Harness, RunSpec
from agentic_ml.paths import data_root
from agentic_ml.platform import mydata, profiles, trial
from agentic_ml.tools import mcp, schema
from agentic_ml.tools.toolbox import TOOLS

# The published work the check measures against: v1's runs as published on dev, and v1's dev
# leak suite as published (trial.PUBLISHED, trial.PUBLISHED_LEAKS)
PUBLISHED_RUNS = trial.PUBLISHED[("v1", "dev")]
PUBLISHED_LEAKS = trial.PUBLISHED_LEAKS[("v1", "dev")][1]
RUN = (31, 2)  # credit-g, seed 2: v1's shortest dev run
PROMPTS, SEEDS = 5, (0, 1, 2, 3)  # part 1: 5 requests, 4 seeds each, 20 replies
CASES: tuple[int, tuple[tuple[str, leaks.Role], ...]] = (
    14,
    (("copy", "leak"), ("copy", "decoy"), ("after", "leak"), ("after", "decoy")),
)
CASE_KEYS = ("kind", "role", "flagged", "real_flagged", "ended", "wall_seconds", "model_seconds")
LIMIT_HOURS = 24  # v1's 24 dev runs projected past this: slow
REPLY_SECONDS = 900  # part 1: the longest a reply may take
STEPS = ("tool calls", "one short run", "leak cases", "projection")


class CheckError(RuntimeError):
    """A check that can't start, with the fix."""


@dataclass(frozen=True)
class Check(trial.Trial):
    """A profile's check: a trial's machinery, in the profile's own folder."""

    base: Path = Path()

    @property
    def folder(self) -> Path:
        return self.base

    def system(self, system: str) -> str:
        return f"{system}.check-{self.name}"


def check_of(name: str, record: Mapping[str, Any]) -> Check:
    made = re.sub(r"[^0-9T]", "", str(record.get("made", "")))[:15] or "undated"
    return Check(name, mydata.MYDATA / "models" / name / f"check-{made}")


# Part 1


def specs() -> list[ToolSpec]:
    """v1's tools as the model sees them in a run (harness/agents.py)."""
    return [
        {"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]}
        for t in mcp.tool_list()
    ]


def published_run(root: Path | None = None) -> RunRecord:
    did, seed = RUN
    found = (root or data_root()) / "runs" / f"{PUBLISHED_RUNS}-{did}-s{seed}-a1" / "record.json"
    if not found.is_file():
        raise CheckError(f"the published run {found.parent.name} isn't here: it is tracked, so "
                         "this checkout is incomplete")  # fmt: skip
    return RunRecord.load(found)


def prompts(root: Path | None = None) -> list[list[Message]]:
    """The requests a recorded v1 run made, before each of its first replies."""
    record = published_run(root)
    path = (root or data_root()) / "runs" / record.run_id / "agent" / "transcript.json"
    messages: list[Message] = json.loads(path.read_text())
    return [messages[:i] for i, m in enumerate(messages) if m["role"] == "assistant"][:PROMPTS]


def malformed(reply: Reply) -> str | None:
    """Why a reply isn't a well-formed tool call, or None if it is."""
    if reply.unreadable:
        return f"the server couldn't read its tool call: {reply.unreadable}"
    if not reply.tool_calls:
        return "no tool call: " + (repr(reply.text[:120]) if reply.text else "an empty reply")
    for call in reply.tool_calls:
        if call.name not in TOOLS:
            return f"no tool {call.name!r}"
        try:
            schema.check(TOOLS[call.name].schema, call.arguments)
        except ValueError as error:
            return f"{call.name}: {error}"
    return None


def tool_calls(model: Any, asked: Sequence[list[Message]]) -> dict[str, Any]:
    tools, replies = specs(), []
    model.load()
    for i, messages in enumerate(asked, 1):
        for seed in SEEDS:
            try:
                reply = model.reply(messages, tools, seed, REPLY_SECONDS)
                why = malformed(reply)
            except Exception as error:  # a server that fails or times out: the reply's failure
                reply, why = Reply(""), f"the server failed: {error!r}"
            replies.append({"prompt": i, "seed": seed, "problem": why,
                            "calls": [c.name for c in reply.tool_calls],
                            "seconds": round(reply.seconds, 1),
                            "output_tokens": reply.output_tokens})  # fmt: skip
    bad = [r for r in replies if r["problem"]]
    return {
        "passed": not bad,
        "replies": replies,
        "said": f"{len(replies) - len(bad)} of {len(replies)} calls well formed"
        + (
            f"; first: request {bad[0]['prompt']}, seed {bad[0]['seed']}: {bad[0]['problem']}"
            if bad
            else ""
        ),
    }


# Parts 2 and 3


def _calls(log: Path) -> list[dict[str, Any]]:
    if not log.is_file():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]


def short_run(found: Check, harness: Harness, theirs: RunRecord) -> dict[str, Any]:
    """v1's shortest dev run with the check's model, beside the published run `theirs`."""
    did, seed = RUN
    done = [r for r in harness.records() if r.system == found.system("v1")]
    record = next((r for r in done if r.status in ("scored", "failed")), None)
    if record is None:
        record = harness.run(RunSpec("v1", did, seed), "dev")
    minutes = (record.train_seconds or 0) / 60
    said = (f"dataset {did}, seed {seed}: {record.status}"
            + (f" {record.score:.2f}" if record.score is not None else "")
            + f" in {minutes:.0f} minutes (published model: "
              f"{(theirs.train_seconds or 0) / 60:.0f})")  # fmt: skip
    if record.status != "scored":
        said += f"; {record.failure or record.agent_ended}"
    return {
        "passed": record.status == "scored",
        "run_id": record.run_id,
        "score": record.score,
        "published_score": theirs.score,
        "train_seconds": record.train_seconds,
        "model_seconds": record.model_seconds,
        "published_train_seconds": theirs.train_seconds,
        "published_model_seconds": theirs.model_seconds,
        "said": said,
        "calls": _calls(harness.runs / record.run_id / "agent" / "calls.jsonl"),
    }


def leak_part(found: Check, theirs: Mapping[tuple[str, str], float]) -> dict[str, Any]:
    """The 4 leak cases with the check's model; `theirs` is the published model's model time on
    each."""
    did, cases = CASES
    folder = found.root / "leaks"
    have = {(s["kind"], s["role"]): s for s in steps.leak_case_summaries(found.root)}
    train = None
    settings = systems.agent("v1").model  # the check's model, inside trial.applied
    for kind, role in cases:
        if (kind, role) in have and not steps.stopped(have[(kind, role)]):
            continue
        if train is None:
            split.verify(split.load_manifest()[did], found.root)
            train = pd.read_parquet(split.split_paths(did, found.root).train)
        out = folder / f"{found.system('v1')}-{did}-{kind}-{role}-{utc_now()[:19].replace(':', '')}"
        have[(kind, role)] = leak_cases.run_case(
            found.system("v1"), settings, train, did=did, kind=kind, role=role, out=out,
            memory=systems.memory_mode(),
        )  # fmt: skip
    mine = [have[c] for c in cases]
    scored = leak_cases.score(mine)
    calls = [c for s in mine for c in _calls(folder / s["case_id"] / "agent" / "calls.jsonl")]
    return {
        "passed": scored["unfinished"] == 0,
        "cases": [{k: s[k] for k in CASE_KEYS} for s in mine],
        "published_model_seconds": sum(theirs.values()),
        "said": f"{scored['caught']} of {scored['leaks']} leaks caught, "
        f"{scored['false_alarms']} false alarms ({scored['decoys_flagged']} of "
        f"{scored['decoys']} decoys, {scored['real_flagged']} real columns)"
        + (f"; {scored['unfinished']} cases recorded no audit" if scored["unfinished"] else ""),
        "calls": calls,
    }


# The published work, from its tracked files


def _case_folders(root: Path) -> dict[tuple[int, str, str], Path]:
    """The published dev leak suite's cases, the latest try of each."""
    found: dict[tuple[int, str, str], Path] = {}
    pattern = re.compile(rf"{re.escape(PUBLISHED_LEAKS)}-(\d+)-([a-z]+)-([a-z]+)-\d{{8}}-\d{{6}}")
    for path in sorted((root / "leaks").glob(f"{PUBLISHED_LEAKS}-*")):
        if m := pattern.fullmatch(path.name):
            found[(int(m[1]), m[2], m[3])] = path
    return found


def _model_seconds(case: Path) -> float:
    return sum(c["wall_seconds"] for c in _calls(case / "agent" / "calls.jsonl"))


def published_cases(
    did: int, cases: Sequence[tuple[str, str]], root: Path | None = None
) -> dict[tuple[str, str], float]:
    folders = _case_folders(root or data_root())
    return {(k, r): _model_seconds(folders[(did, k, r)]) for k, r in cases}


def published_work(root: Path | None = None) -> dict[str, Any]:
    """The published model's recorded time on v1's 24 dev runs, and its model time on the dev
    leak suite's 80 cases."""
    root = root or data_root()
    dev = {d["did"] for d in registry.load_datasets("dev")}
    paths = sorted((root / "runs").glob(f"{PUBLISHED_RUNS}-*/record.json"))
    runs = [RunRecord.load(p) for p in paths]
    final = [r for r in runs if r.status in ("scored", "failed") and r.dataset_id in dev]
    cases = {k: p for k, p in _case_folders(root).items() if k[0] in dev}
    return {
        "runs": [(r.train_seconds or 0.0, r.model_seconds or 0.0) for r in final],
        "cases": [_model_seconds(p) for p in cases.values()],
    }


# Part 4


def _hours(seconds: float) -> float:
    return round(seconds / 3600, 1)


def projection(run: Mapping[str, Any], leak: Mapping[str, Any], work: Mapping[str, Any],
               limit_hours: float) -> dict[str, Any]:  # fmt: skip
    """Each published job's time with its model time scaled by this model's ratio to the
    published one on the same work: the short run's and the leak cases', the range between
    them. A leak case's time outside the model is this check's own, measured."""
    leak_seconds = sum(c["model_seconds"] for c in leak["cases"])
    ratios = [
        run["model_seconds"] / run["published_model_seconds"],
        leak_seconds / leak["published_model_seconds"],
    ]
    outside = statistics.fmean(c["wall_seconds"] - c["model_seconds"] for c in leak["cases"])

    def runs(ratio: float) -> float:
        return sum(train - model + ratio * model for train, model in work["runs"])

    def suite(ratio: float) -> float:
        return sum(outside + ratio * model for model in work["cases"])

    low, high = min(ratios), max(ratios)
    dev = (_hours(runs(low)), _hours(runs(high)))
    leaks_h = (_hours(suite(low)), _hours(suite(high)))
    return {
        "ratios": [round(r, 2) for r in ratios],
        "dev_runs_hours": dev,
        "published_dev_runs_hours": _hours(sum(t for t, _ in work["runs"])),
        "leak_suite_hours": leaks_h,
        "runs": len(work["runs"]),
        "cases": len(work["cases"]),
        "limit_hours": limit_hours,
        "passed": dev[1] <= limit_hours,
        "said": f"v1's {len(work['runs'])} dev runs {_range(dev)} (published model: "
        f"{_hours(sum(t for t, _ in work['runs']))}); the leak suite's {len(work['cases'])} "
        f"cases {_range(leaks_h)}",
    }


def _range(hours: tuple[float, float]) -> str:
    low, high = hours
    return f"about {low} hours" if low == high else f"{low} to {high} hours"


def speed(calls: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Tokens written a second, over every reply, and the longest reply."""
    replies = [c["reply"] for c in calls]
    seconds = sum(r.get("seconds", 0.0) for r in replies)
    tokens = sum(r.get("output_tokens", 0) for r in replies)
    longest = max((c["wall_seconds"] for c in calls), default=0.0)
    rate = tokens / seconds if seconds else 0.0
    return {"tokens_a_second": round(rate, 1), "longest_reply_seconds": round(longest),
            "said": f"{rate:.0f} tokens a second; longest reply {longest:.0f} s"}  # fmt: skip


# The check


@contextlib.contextmanager
def _in(found: Check) -> Iterator[Harness]:
    with trial.applied(found):
        steps.served_as_recorded()  # the profile's model, as the profile recorded it
        harness = Harness(found.root)
        with harness.locked():
            yield harness


def run(name: str, limit_hours: float = LIMIT_HOURS,
        say: Callable[[str], None] = print) -> dict[str, Any]:  # fmt: skip
    """Check a profile's model, part by part, and write its result."""
    profiles.check(name)  # the server still serves the profile's model
    record = profiles.get(name)
    found = check_of(name, record)
    found.folder.mkdir(parents=True, exist_ok=True)
    if found.model.is_file() and json.loads(found.model.read_text()) != record:
        raise CheckError(f"{found.model} holds another model record: remove {found.folder}")
    found.model.write_text(json.dumps(record, indent=2) + "\n")
    systems.memory_mode()  # the memory test's decision, which every agent run needs
    theirs_run, work = published_run(), published_work()  # read from data/, before the swap
    theirs_cases = published_cases(*CASES)
    trial.prepare(found, [RUN[0], CASES[0]])
    result: dict[str, Any] = {"profile": name, "model": record, "folder": str(found.folder),
                              "began": utc_now(), "parts": {}}  # fmt: skip
    parts = result["parts"]

    def done(part: str, found_part: dict[str, Any]) -> bool:
        parts[part] = {k: v for k, v in found_part.items() if k != "calls"}
        say(f"{part:<18}{'pass' if found_part['passed'] else 'FAIL'}   {found_part['said']}")
        return bool(found_part["passed"])

    model = trial.client(record)(systems.ModelSettings(record["name"], context=record["context"]),
                                 REPLY_SECONDS)  # fmt: skip
    calls: list[dict[str, Any]] = []
    ok = done(STEPS[0], tool_calls(model, prompts()))
    calls += [{"wall_seconds": r["seconds"], "reply": r} for r in parts[STEPS[0]]["replies"]]
    if ok:
        with _in(found) as harness:
            short = short_run(found, harness, theirs_run)
            calls += short["calls"]
            ok = done(STEPS[1], short)
            if ok:
                leak = leak_part(found, theirs_cases)
                calls += leak["calls"]
                ok = done(STEPS[2], leak)
        if ok:
            projected = projection(short, leak, work, limit_hours)
            done(STEPS[3], projected)
    result["speed"] = speed(calls)
    say(f"{'speed':<18}       {result['speed']['said']}")
    failed = next((p for p in STEPS if p in parts and not parts[p]["passed"]), None)
    if failed is None or failed == STEPS[3]:
        result["verdict"] = "usable" if failed is None else "slow"
    else:
        result["verdict"] = "not usable"
    result["failed_part"] = failed
    result["ended"] = utc_now()
    (found.folder / "result.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    why = f" ({failed}: {parts[failed]['said']})" if failed else ""
    say(f"{'verdict':<18}{result['verdict']}{why}")
    say(f"written: {found.folder / 'result.json'}")
    return result
