"""The training stage of an agent run (docs/adr/0027-agent-loop.md).

The model is loaded first. Then the tool server starts in the sandbox, the agent loop drives it
from here, and the model is unloaded at the end. The loop's call log and transcript stay in the
run's folder. The budget is work (docs/adr/0045): the only time limit is the safety cutoff, and
every wait below it only catches a hang.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentic_ml.agents import loop
from agentic_ml.agents.calls import Recorded
from agentic_ml.agents.model import Served, ToolSpec
from agentic_ml.agents.systems import MemoryMode, ModelSettings
from agentic_ml.sandbox import docker
from agentic_ml.tools import mcp

CUTOFF_SECONDS = 7200  # the safety cutoff: it only catches a hang (docs/adr/0045)
STARTUP_SECONDS = 600  # for the container to start and the server to answer, even under load
KEEP_ALIVE_MARGIN = 120  # seconds the model outlives the run, so no idle timer ends inside it
TOOL_SERVER = "agentic_ml.sandbox.jobs.tool_server"


class McpTools:
    """The loop's tools, through the MCP client. Each call may wait until the safety cutoff."""

    def __init__(self, client: mcp.Client, seconds_left: Callable[[], float]) -> None:
        self.client, self.seconds_left = client, seconds_left

    def specs(self) -> list[ToolSpec]:
        return [
            {"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]}
            for t in self.client.tools(self.seconds_left())
        ]

    def call(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        return self.client.call(name, arguments, self.seconds_left())

    def fits(self, name: str, arguments: Mapping[str, Any]) -> bool:
        try:
            return self.client.fits(name, arguments, self.seconds_left())
        except mcp.ServerGone:  # the call itself will find the server gone
            return True


@dataclass(frozen=True)
class AgentStage:
    result: docker.Result
    outcome: loop.Outcome
    load_seconds: float
    served_by: dict[str, str | None] = field(default_factory=dict)  # docs/adr/0041
    memory: MemoryMode = "unload"

    @property
    def harness_stop(self) -> bool:
        """The run met the cutoff, or the model server failed: the harness's stop, not the
        agent's failure, so it runs again once (docs/adr/0045)."""
        return self.outcome.harness_stop or self.result.timed_out


def train(
    settings: ModelSettings,
    role: str,
    *,
    train_split: Path,
    out: Path,
    agent_dir: Path,
    seed: int,
    grace_seconds: float,
    memory: MemoryMode = "unload",  # whether the model leaves memory while the tools train
    model: Served | None = None,  # tests pass a scripted one, and a replay its call log
    descriptions: Path | None = None,  # column descriptions, as a Phase 2 case gives them
    stop_after: str | None = None,  # and the tool its run ends after (docs/adr/0038)
    cutoff_seconds: int = CUTOFF_SECONDS,
    max_calls: int = loop.MODEL_CALLS,
    trials: int | None = None,  # the work budget, if not the tools' own; tests pass a small one
    feedback: bool = True,  # off for the feedback ablation (docs/adr/0108)
) -> AgentStage:
    model = model or settings.model(cutoff_seconds + round(grace_seconds) + KEEP_ALIVE_MARGIN)
    began = time.monotonic()
    model.load()
    load_seconds = time.monotonic() - began
    served_by = model.served_by()
    command = ["python", "-m", TOOL_SERVER, "--seed", str(seed), "--threads", str(docker.THREADS)]
    if trials is not None:
        command += ["--trials", str(trials)]
    if not feedback:
        command += ["--feedback", "off"]
    mounts = [
        docker.Mount(train_split, "/data/train.parquet"),
        docker.Mount(out, "/out", writable=True),
    ]
    if descriptions is not None:
        command += ["--descriptions", "/data/descriptions.json"]
        mounts.append(docker.Mount(descriptions, "/data/descriptions.json"))
    session = docker.Session(command, mounts=mounts, timeout_seconds=cutoff_seconds + grace_seconds)
    agent_dir.mkdir(parents=True, exist_ok=True)
    try:
        client = mcp.Client(session.send, session.receive)
        try:
            client.initialize(STARTUP_SECONDS)
        except mcp.ServerGone as error:  # it never started answering: a hang, the harness's
            outcome = loop.Outcome(ended=f"tools never started: {error}", harness_stop=True)
        else:
            tools = McpTools(client, lambda: session.deadline - time.monotonic())
            try:
                outcome = loop.run(
                    Recorded(model, agent_dir / "calls.jsonl"),
                    tools,
                    loop.role(role),
                    seed=seed,
                    seconds=cutoff_seconds - (time.monotonic() - session.start),
                    context=settings.context,
                    max_calls=max_calls,
                    stop_after=stop_after,
                    unload=model if memory == "unload" else None,
                    feedback=feedback,
                )
            except mcp.ServerGone as error:
                outcome = loop.Outcome(ended=f"tools gone: {error}")
    finally:
        result = session.close()
        model.unload()
    (agent_dir / "transcript.json").write_text(json.dumps(outcome.transcript, indent=1) + "\n")
    return AgentStage(result, outcome, load_seconds, served_by, memory)
