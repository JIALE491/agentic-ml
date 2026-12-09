"""The no-LLM baseline (docs/adr/0022-no-llm-baseline.md, docs/adr/0024-no-llm-tuning-order.md):
the agents' tools in a fixed order, with fixed rules where an agent would choose. It shows what
the tools give without an LLM. It works within the run's work budget, and nothing it does
depends on time (docs/adr/0045-a-work-budget.md).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from agentic_ml.tools.toolbox import MAX_TRIALS, ToolBox

NAME = "nollm"
# Version 5 finishes with the tools' default (docs/adr/0092). Its flagging rule is version 4's
# (docs/adr/0084): every column that meets the audit's evidence, by ADR 0080's thresholds,
# fixed before this rule ran. Versions 1 to 3 flagged a column at 0.95
# alone or 0.70 from its missing values, which the evidence still includes.
LEARNERS = ("lgbm", "xgboost", "random_forest", "extra_trees", "logreg")


def flags(columns: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """The fixed rule: flag every column the audit's evidence supports."""
    return {c["column"]: f"the audit's evidence: {c['evidence']}" for c in columns
            if c.get("evidence")}  # fmt: skip


def run(tools: ToolBox) -> dict[str, Any]:
    _use(tools, "describe_task")
    _use(tools, "profile")
    audit = _use(tools, "audit")
    flagged = flags(audit["columns"])
    _use(tools, "record_audit", flagged=[{"column": c, "reason": r} for c, r in flagged.items()])
    _use(tools, "baseline")
    _use(tools, "set_features", drop=sorted(flagged), add=[])
    latest = _use(tools, "commit_features")

    # Every learner's defaults, while the budget lasts. One that fails on these data is skipped.
    defaults = []
    for learner in LEARNERS:
        if latest["trials_left"] == 0:
            break
        latest = tools.call("evaluate", {"learner": learner})
        if "error" not in latest:
            defaults.append(latest)
    if not defaults:
        raise RuntimeError("no learner finished an evaluation")

    # Tune the learners in order of their default scores until the budget is spent. A learner
    # that reaches the trial cap hands over to the next one.
    for default in sorted(defaults, key=lambda c: -c["cv_mean"]):
        if latest["trials_left"] == 0:
            break
        latest = _use(
            tools,
            "tune",
            learner=default["learner"],
            max_trials=min(MAX_TRIALS, latest["trials_left"]),
        )

    # the best configuration evaluated on the committed columns (docs/adr/0092)
    return _use(tools, "finish")


def _use(tools: ToolBox, name: str, **arguments: Any) -> dict[str, Any]:
    """Call a tool; any error is a bug in this fixed order, so it stops the run."""
    result = tools.call(name, arguments)
    if "error" in result:
        raise RuntimeError(f"{name}: {result['error']}")
    return result
