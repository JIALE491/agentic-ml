"""Run records: the estimate is locked before the test score exists."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentic_ml.core.clock import utc_now

# "failed" is the system's failure and is final. "harness_failed" is the harness's own, decided
# from its own records at the time, and the run is repeated.
Status = Literal["started", "estimate_locked", "scored", "failed", "harness_failed"]
# Why a run failed. It then scores as a constant predictor.
Failure = Literal["over_budget", "out_of_memory", "crashed", "invalid_output"]
UNFINISHED = ("started", "estimate_locked")


class RunRecord(BaseModel):
    run_id: str
    system: str
    dataset_id: int
    role: str
    seed: int
    budget_seconds: int  # the time budget; under the work budget, the safety cutoff (0045)
    work: dict[str, int] | None = None  # the work budget: configurations, and model calls
    started: str
    git_commit: str | None = None
    image_id: str | None = None
    status: Status = "started"
    estimate: float | None = None
    estimate_locked_at: str | None = None
    estimate_sha256: str | None = None
    score: float | None = None
    scored_at: str | None = None
    train_seconds: float | None = None
    finished_within_budget: bool | None = None
    peak_memory_mb: float | None = None
    swapouts: int | None = None  # pages macOS swapped out during the run
    hung: str | None = None  # why the harness stopped a hung run; a second one fails (0045)
    open_apps_mb: dict[str, float] | None = None  # recorded by older runs only; new runs: empty
    model: str | None = None  # an agent's model, and what its loop measured
    model_settings: dict[str, Any] | None = None
    model_calls: int | None = None
    model_seconds: float | None = None
    tool_calls: int | None = None
    refused_calls: int | None = None
    unreadable_calls: int | None = None  # tool calls the server couldn't read
    agent_ended: str | None = None
    model_reloads: int | None = None  # replies that found the model unloaded
    max_prompt_tokens: int | None = None
    cut_results: int | None = None  # old tool results cut to fit the window
    ollama_version: str | None = None  # Ollama runs outside the image
    model_digest: str | None = None
    code_digest: str | None = None  # v1's code, as registry/v1-versions.json digests it (0092)
    finish: dict[str, Any] | None = None  # how finish chose its configuration
    loop_tunes: list[dict[str, Any]] | None = None  # the loop's, not the model's
    # columns the run's audit flagged that its finished model still used: the harness's list, so
    # a kept flag is always disclosed
    flagged_kept: list[str] | None = None
    # v2's auditor: its calls, its flags and the columns the harness dropped
    auditor: dict[str, Any] | None = None
    image_recipe: dict[str, str] | None = None  # the image's build labels
    memory_mode: str | None = None  # unload or page, while the tools train
    unloads: int | None = None
    reload_seconds: float | None = None
    failure: Failure | None = None
    error: str | None = None
    steps: list[str] = Field(default_factory=list)  # the harness's log of this attempt

    def log(self, step: str) -> None:
        self.steps.append(f"{utc_now()} {step}")

    def lock_estimate(self, estimate: float) -> None:
        if self.status != "started":
            raise RuntimeError(f"cannot lock an estimate in status {self.status}")
        self.estimate = estimate
        self.estimate_locked_at = utc_now()
        self.estimate_sha256 = hashlib.sha256(
            f"{self.run_id}|{estimate!r}|{self.estimate_locked_at}".encode()
        ).hexdigest()
        self.status = "estimate_locked"
        self.log("estimate locked")

    def record_score(self, score: float) -> None:
        if self.status != "estimate_locked":
            raise RuntimeError("the estimate must be locked before the score is recorded")
        self.score = score
        self.scored_at = utc_now()
        self.status = "scored"
        self.log("scored")

    def fail(self, failure: Failure, error: str) -> None:
        if self.status not in UNFINISHED:
            raise RuntimeError(f"cannot fail a run in status {self.status}")
        self.status = "failed"
        self.failure = failure
        self.error = error
        self.log(f"failed: {failure}")

    def harness_fail(self, error: str) -> None:
        if self.status not in UNFINISHED:
            raise RuntimeError(f"cannot mark a run in status {self.status}")
        self.status = "harness_failed"
        self.error = error
        self.log("harness failed; the run will be repeated")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.model_dump(), indent=2) + "\n")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> RunRecord:
        return cls.model_validate_json(path.read_text())
