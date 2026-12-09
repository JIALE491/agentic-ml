"""v2's freeze checks (docs/adr/0110, 0113): the gate's 9 pilot runs of v2 with the replay of
its two call logs, and the dev leak cases with v2's auditor as the audit. The clone check is
v1's, on v2's runs. Each is the harness's check, with v2's own runs and replay."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentic_ml.harness import checks
from agentic_ml.team import criteria as team_criteria
from agentic_ml.team import (
    leak_cases,
    replay,
    run_stage,  # noqa: F401  registers v2's training stage with the runner
)


def gate_check(root: Path, folder: Path, check_id: str, system: str) -> dict[str, Any] | None:
    """v2's 9 pilot runs, kept apart from the dev runs, the replay of the first to finish, and
    v2's scan for the test score, which reads the auditor's files too (docs/adr/0121)."""
    return checks.gate_check(root, folder, check_id, system, runs_as="v2",
                             replayer=replay.replay,
                             scan=team_criteria.score_in_prompts)  # fmt: skip


def leak_check(root: Path, folder: Path, system: str) -> dict[str, Any] | None:
    """The dev leak cases with v2's auditor, as a breakage check."""
    return checks.leak_check(root, folder, system, run_case=leak_cases.run_case)
