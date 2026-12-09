"""The replay, and the repeat check under load: one recorded agent run, run again with its cached
model
calls, at another time and so under another load, in any image built from the run's recipe.

No model is called and no test file is touched. Nothing the run decided depended on time,
so no recorded clock is needed. The replay passes only if every recorded reply
is used, in order, the agent ends as it did, and every tool call is the same, without what is
measured live: the same tool and arguments, and the same result, with any number that has a
fractional part allowed to differ by at most TOLERANCE, for last-bit differences in floating
point. Whether it matched exactly, byte for byte, and whether the model file is the same, are
reported beside it.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from agentic_ml.agents.calls import ReplayMiss, request_key
from agentic_ml.agents.model import Message, Reply, ToolSpec
from agentic_ml.agents.systems import AGENTS, ModelSettings, agent
from agentic_ml.core.run_record import RunRecord
from agentic_ml.data import split
from agentic_ml.harness import agents, host
from agentic_ml.harness.runner import STARTUP_GRACE_SECONDS
from agentic_ml.harness.versions import switches
from agentic_ml.sandbox import docker

LIVE = re.compile(r"seconds|elapsed|peak_memory_mb")  # measured live, so left out of comparisons
# A number with a fractional part may differ by this much, for last-bit differences: a test
# score moved by 0.0000022 when 39 probabilities differed in their last bit
TOLERANCE = 1e-5


class CannotReplay(ValueError):
    pass


def timeless(value: Any) -> Any:
    """A result without what is measured live: times and peak memory."""
    if isinstance(value, dict):
        return {k: timeless(v) for k, v in value.items() if not LIVE.search(k)}
    if isinstance(value, list):
        return [timeless(v) for v in value]
    return value


class InOrder:
    """Answers the replay's requests with the recorded replies, in the order they were recorded.
    A request whose key differs from the recorded one, because a tool result before it differed
    in a last bit, is still answered, and counted: the trace comparison then judges the
    difference. A request past the last recorded reply stops the replay."""

    def __init__(self, log: Path, name: str, settings: dict[str, Any]) -> None:
        self.name, self._settings = name, settings
        self.entries = [json.loads(line) for line in log.read_text().splitlines() if line]
        self.recorded, self.answered, self.by_order = len(self.entries), 0, 0

    def settings(self) -> dict[str, Any]:
        return self._settings

    def load(self) -> float:
        return 0.0

    def unload(self) -> None:
        pass

    def served_by(self) -> dict[str, str | None]:
        return {"ollama_version": None, "model_digest": None}

    def reply(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec], seed: int, timeout: float
    ) -> Reply:
        if self.answered >= self.recorded:
            raise ReplayMiss(f"call {self.answered + 1}: past the recorded {self.recorded}")
        entry = self.entries[self.answered]
        if entry["key"] != request_key(self.name, self._settings, messages, tools, seed):
            self.by_order += 1
        self.answered += 1
        return Reply.from_json(entry["reply"])


def run_recipe(record: RunRecord, lockfile_at: Any) -> dict[str, str | None]:
    """The recipe of the image a run used: from its record, or for a run recorded before images
    carried one, its commit's v1 code and lockfile, with no base.
    `lockfile_at(commit)` gives the SHA-256 of uv.lock at that commit, or None."""
    if record.image_recipe:
        return {name: record.image_recipe.get(name) for name in ("v1_code", "lockfile", "base")}
    commit = (record.git_commit or "").removesuffix("-dirty")
    return {"v1_code": record.code_digest, "lockfile": lockfile_at(commit) if commit else None,
            "base": None}  # fmt: skip


def on_current_code(
    record: RunRecord,
    recipe: dict[str, str | None],
    here: str,
    image: dict[str, str] | None,
    requirements_at: Callable[[str], str | None],
    requirements_now: str,
) -> tuple[dict[str, str | None], str | None]:
    """A run's recipe for a replay on this version's code: v1's
    code is this version's. The lockfile is the image's too, but only when the sandbox's
    requirements at the run's commit are the image's, byte for byte with their hashes: a
    lockfile that changed only outside the sandbox installs the same packages. Returns the
    recipe and why its lockfile is the image's, or None if it is the run's."""
    found = {**recipe, "v1_code": here}
    commit = (record.git_commit or "").removesuffix("-dirty")
    lockfile = image.get("lockfile") if image else None
    if lockfile is None or lockfile == recipe["lockfile"] or not commit:
        return found, None
    if requirements_at(commit) != requirements_now:
        return found, None
    found["lockfile"] = lockfile
    return found, f"the sandbox's requirements at {commit[:7]} are the image's"


def accepts(run: dict[str, str | None], image: dict[str, str] | None, here: str) -> list[str]:
    """Why an image may not replay a run, if it may not: it must be built from a clean commit
    with the run's v1 code, the run's lockfile and, where the run recorded one, its base; and
    the loop's code here must be the run's too. Empty when it may."""
    if image is None:
        return ["the image carries no recipe: rebuild it with `agentic-ml build-sandbox`"]
    why = []
    if image.get("commit", "").endswith("-dirty") or not image.get("commit"):
        why.append(f"the image was built from uncommitted code ({image.get('commit')})")
    if run["v1_code"] is None or image.get("v1_code") != run["v1_code"]:
        why.append(f"v1's code: the run's {run['v1_code']}, the image's {image.get('v1_code')}")
    if here != run["v1_code"]:
        why.append(f"v1's code here is {here}, not the run's {run['v1_code']}")
    if run["lockfile"] is None or image.get("lockfile") != run["lockfile"]:
        why.append(f"uv.lock: the run's {run['lockfile']}, the image's {image.get('lockfile')}")
    if run["base"] is not None and image.get("base") != run["base"]:
        why.append(f"the base: the run's {run['base']}, the image's {image.get('base')}")
    return why


def replay(
    record: RunRecord,
    run_dir: Path,
    out: Path,
    root: Path,
    run: dict[str, str | None],
    image: dict[str, str] | None,
    here: str,
) -> dict[str, Any]:
    """Run it again, and compare: `run` is the run's recipe, `image` the recipe of the image that
    would replay it, and `here` the digest of v1's code in this checkout."""
    system = record.system.partition(".v")[0]  # v1.v2 is v1 with another model
    if system not in AGENTS or record.model_settings is None:
        raise CannotReplay(f"{record.run_id} is not an agent run")
    refused = accepts(run, image, here)
    if refused:
        raise CannotReplay(f"{record.run_id}: " + "; ".join(refused))
    for needed in ("agent/calls.jsonl", "train/trace.jsonl"):
        if not (run_dir / needed).exists():
            raise CannotReplay(f"{record.run_id} has no {needed}")
    settings = ModelSettings(**record.model_settings)
    model = InOrder(run_dir / "agent" / "calls.jsonl", settings.name, settings.model(0).settings())
    (out / "train").mkdir(parents=True)
    load, swapped = host.load(), host.swapouts()
    docker.clear_failure()
    stage = agents.train(
        settings,
        agent(system).role,
        train_split=split.split_paths(record.dataset_id, root).train,
        out=out / "train",
        agent_dir=out / "agent",
        seed=record.seed,
        grace_seconds=STARTUP_GRACE_SECONDS,
        model=model,
        feedback=switches(record.system)["feedback"],  # an ablation replays with it off
    )
    report = compare(record, run_dir, out, stage.outcome.ended, model.recorded, model.answered)
    report["answered_by_order"] = model.by_order
    # a replay that ends early says why: the container's exit code, stderr and folders
    report["container"] = docker.last_failure()
    report["recipe"] = {"run": run, "image": image, "image_id": docker.inspect("{{.Id}}"),
                        "evidence": run["base"] is not None}  # fmt: skip
    after = host.swapouts()
    report["load"] = {
        "run": {"open_apps_mb": record.open_apps_mb, "swapouts": record.swapouts},
        "replay": {"load": load,
                   "swapouts": None if after is None or swapped is None else after - swapped},
    }  # fmt: skip
    return report


def compare(
    record: RunRecord, run_dir: Path, out: Path, ended: str, recorded: int, answered: int
) -> dict[str, Any]:
    run_trace, replay_trace = (_lines(d / "train" / "trace.jsonl") for d in (run_dir, out))
    pairs = list(zip(run_trace, replay_trace, strict=False))
    differs = next((i for i, (a, b) in enumerate(pairs, 1) if not close(a, b)), None)
    if differs is None and len(run_trace) != len(replay_trace):
        differs = min(len(run_trace), len(replay_trace)) + 1
    run_estimate, replay_estimate = (_estimate(d / "train" / "estimate.json")
                                     for d in (run_dir, out))  # fmt: skip
    run_model, replay_model = (_digest(d / "train" / "model.joblib") for d in (run_dir, out))
    estimate_close = run_estimate is None or close(run_estimate, replay_estimate)
    report = {
        "run_id": record.run_id,
        "image_id": record.image_id,
        "model_calls": {"run": recorded, "replay_answered": answered},
        "ended": {"run": record.agent_ended, "replay": ended},
        "tool_calls": {"run": len(run_trace), "replay": len(replay_trace)},
        "first_different_tool_call": differs,
        "largest_difference": max((largest(a, b) for a, b in pairs), default=0.0),
        "exact": run_trace == replay_trace and run_estimate in (None, replay_estimate),
        # the run's estimate file and model file aren't in the repository: in a fresh clone,
        # the estimate is checked in the trace's finish result, and the model file not at all
        "estimate_close": estimate_close if run_estimate is not None else None,
        "model_file_same": None if run_model is None else run_model == replay_model,
    }
    report["matches"] = (
        ended == record.agent_ended and answered == recorded and differs is None and estimate_close
    )
    return report


def close(a: Any, b: Any) -> bool:
    """The same, but for numbers with a fractional part, which may differ by TOLERANCE."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, bool) or isinstance(b, bool):
            return a == b
        if isinstance(a, int | float) and isinstance(b, int | float):
            return abs(a - b) <= TOLERANCE
        return False
    return bool(a == b)


def largest(a: Any, b: Any) -> float:
    """The largest difference between two numbers in the same place."""
    if isinstance(a, dict) and isinstance(b, dict):
        return max((largest(a[k], b[k]) for k in a.keys() & b.keys()), default=0.0)
    if isinstance(a, list) and isinstance(b, list):
        return max((largest(x, y) for x, y in zip(a, b, strict=False)), default=0.0)
    numbers = (int, float)
    if isinstance(a, numbers) and isinstance(b, numbers) and not isinstance(a, bool):
        return float(abs(a - b)) if a != b else 0.0
    return 0.0


def _lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [timeless(json.loads(line)) for line in path.read_text().splitlines() if line]


def _estimate(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    estimate: dict[str, Any] = timeless(json.loads(path.read_text()))
    return estimate


def _digest(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
