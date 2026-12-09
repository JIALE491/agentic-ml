"""The tools: the only way an agent, or the no-LLM baseline, acts on a run
(docs/adr/0020-ml-core-and-tools.md).

Each tool takes JSON arguments and returns a JSON result. `ToolBox.call` checks the arguments
against the tool's schema and the protocol's order, runs the tool, and adds the call and its
result to the trace as it happens. Only the training split is here: the test set is never
mounted into this container.

A run's budget is work, not time (docs/adr/0045-a-work-budget.md): a number of configurations
scored by cross-validation. No result holds a time, so nothing the caller sees depends on the
load (docs/adr/0048-no-timings-for-the-agent.md). The trace keeps the times, for the record.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import get_scorer

from agentic_ml.core import clock, cv, features, learners, search
from agentic_ml.core.audit import ColumnAudit, audit_columns
from agentic_ml.core.cv import Scores
from agentic_ml.core.features import TRANSFORMS, FeatureSpec, closest
from agentic_ml.core.learners import LEARNERS, Context, FinalModel
from agentic_ml.core.memory import peak_memory_mb
from agentic_ml.core.metrics import metric_name, sklearn_scorer
from agentic_ml.tools import schema

TARGET = "__target__"  # the target's column in a training split (data/split.py)
# The work budget: configurations scored by CV in a run, about what FLAML completed in 15
# minutes on electricity, the largest dev set (docs/adr/0045-a-work-budget.md)
CONFIGURATIONS = 200
MAX_TRIALS = CONFIGURATIONS
SHOWN_TRIALS = 5
PREVIEW_ROWS = 20
SHOWN_COLUMNS = 10

PROTOCOL = [
    "1. audit, then record_audit: a decision for every column, before any model is fitted.",
    "2. baseline: default LightGBM on every column, before any other model or feature change.",
    "3. set_features, evaluate and tune, in any order. commit_features fixes the feature set.",
    "4. finish, once and last: it fits an evaluated configuration on all rows and computes the "
    "locked estimate on fresh folds.",
    "Work: every result gives trials_left, the configurations the run can still score by "
    "cross-validation. The baseline, each new evaluate and each tuning trial use one. A "
    "configuration already scored is free, and finish uses none. When none are left, finish.",
    "A refused call's result says what was wrong and gives valid_call: a call the tools accept "
    "now. It never adds a column, a flag or a feature the caller didn't choose.",
]
AUDIT_NOTE = (
    "auc_alone: cross-validated ROC AUC of predicting the target from the column alone "
    "(0.5: no signal; 1.0: perfect). auc_missing: the same from whether the column is missing. "
    "lead_alone and lead_missing: how far the column's number is above the best other "
    "column's. Evidence: auc_alone at least 0.95, lead_alone at least 0.09, auc_missing at "
    "least 0.70, or lead_missing at least 0.06, or the column's description in the task card. "
    "columns: every column with evidence, with its numbers, its evidence and its description. "
    "A column whose evidence is a number is flagged by the tools when record_audit runs: "
    'flag says "by the tools". A column whose only evidence is its description is your '
    'call: flag says "your call". Flag it if the description says it is recorded after the '
    "outcome. others: the columns without evidence, in one summary. They are kept. A flag on "
    "a column without evidence is set aside."
)
# What a flag needs from the audit's own numbers (docs/adr/0080-the-audit-flags-on-evidence.md):
# one of these, or a description of the column in the task card, or record_audit sets the flag
# aside and says why. The no-LLM rule's flags (docs/adr/0022) always meet the first or the third.
EVIDENCE = {"auc_alone": 0.95, "lead_alone": 0.09, "auc_missing": 0.70, "lead_missing": 0.06}
DESCRIBED = "its description"  # evidence from the task card alone: the caller's call


class ToolError(Exception):
    """A call the tools refuse. The message goes back to the caller."""


# The feedback ablation (docs/adr/0108): with feedback off, a refused call's result gives the
# reason without the fix. No valid_call is added, and each message that names a call to make
# keeps only its reason. The audit tools' messages stay as they are, so the audit code is
# unchanged with feedback on or off.
AUDIT_TOOLS = frozenset({"audit", "record_audit"})
REASONS = {
    "record the audit decisions first (record_audit)": "the audit decisions aren't recorded yet",
    "no configurations are left to score; call finish": "no configurations are left to score",
    "run baseline first: it is the first model of every run":
        "the baseline hasn't run yet: it is the first model of every run",
    "commit the feature set first (commit_features)": "the feature set isn't committed yet",
}  # fmt: skip
FIXES = (  # the part of a message after its reason that names a call to make
    "; finish {} fits the best one evaluated on the current columns",
    "; evaluate one, or name an evaluated configuration by its config_id",
)


def reason_only(message: str) -> str:
    """A refusal's message without the fix it names: its reason alone."""
    if message in REASONS:
        return REASONS[message]
    for fix in FIXES:
        if message.endswith(fix):
            return message.removesuffix(fix)
    return message


@dataclass(frozen=True)
class Evaluation:
    learner: str
    params: dict[str, Any]
    features: FeatureSpec
    scores: Scores


@dataclass(frozen=True)
class Tool:
    description: str
    schema: dict[str, Any]
    run: Callable[..., dict[str, Any]]
    # For a tool that fits models: whether a call would fit one now. It raises ToolError for a
    # call the tool refuses, and the tool runs the same checks (docs/adr/0053).
    fits: Callable[..., bool] | None = None


class ToolBox:
    """One run's tools, with its protocol state, its work budget and its trace."""

    def __init__(
        self,
        train: pd.DataFrame,
        *,
        seed: int,
        threads: int,
        out: Path,
        trials: int = CONFIGURATIONS,
        descriptions: Mapping[str, str] | None = None,
        feedback: bool = True,  # off: refusals give no fix (docs/adr/0108)
    ) -> None:
        self.feedback = feedback
        self.start = clock.monotonic()  # for the trace's times only
        self.trials, self.used = trials, 0
        self._cv_seconds: list[float] = []  # this call's CV times, for the trace
        self.x = train.drop(columns=[TARGET])
        labels = train[TARGET].astype(str)
        self.classes = sorted(labels.unique())
        self.y = pd.Categorical(labels, categories=self.classes).codes.astype(np.int64)
        self.kinds = {
            c: "numeric" if pd.api.types.is_numeric_dtype(self.x[c]) else "categorical"
            for c in self.x.columns
        }
        self.descriptions = dict(descriptions or {})
        self.seed, self.threads, self.out = seed, threads, out
        self.folds = cv.folds(self.y, seed)
        self.final_folds = cv.folds(self.y, cv.fresh_seed(seed))
        self.scorer = get_scorer(sklearn_scorer(len(self.classes)))
        self.trace = out / "trace.jsonl"
        self.calls = 0
        self.audited: list[ColumnAudit] | None = None
        self.flags: dict[str, str] | None = None
        self.baseline: Evaluation | None = None
        self.top_columns: list[dict[str, Any]] = []
        self.features = FeatureSpec()
        self.committed = False
        self.evaluations: dict[tuple[str, str, str], Evaluation] = {}
        self.ids: dict[tuple[str, str, str], str] = {}  # c1, c2, ... in scoring order (ADR 0092)
        self.finish_ignored: list[str] = []  # what finish was sent and didn't read
        self.tune_calls = 0
        self.finished = False

    def call(self, name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Run one tool call and add it to the trace. A refusal or an error comes back as
        {"error": ...}. Every result says how many configurations the budget has left."""
        args = dict(arguments or {})
        read = read_arguments(name, args)
        if name == "finish":
            self.finish_ignored = sorted(set(args) - {"config_id"})
        began = clock.monotonic()
        self._cv_seconds = []
        result: dict[str, Any]
        try:
            tool = TOOLS.get(name)
            if tool is None:
                raise ToolError(f"there is no tool {name!r}; the tools are {', '.join(TOOLS)}")
            if self.finished:
                raise ToolError("the run has finished")
            try:
                schema.check(tool.schema, read)
            except ValueError as error:
                raise ToolError(str(error)) from None
            result = tool.run(self, **read)
        except ToolError as error:
            result = {"error": str(error)}
        except Exception as error:  # a learner failing on these data, say; the caller decides
            result = {"error": f"{type(error).__name__}: {error}"}
        if "error" in result and not self.feedback and name not in AUDIT_TOOLS:
            result["error"] = reason_only(result["error"])  # the reason, without the fix
        elif "error" in result:
            try:
                valid = self._valid_call(name, read)
            except Exception:  # a refusal must still reach the caller, with or without help
                valid = None
            if valid is not None:
                result["valid_call"] = valid
        result = _plain({**result, "trials_left": self.trials_left()})
        self.calls += 1
        entry = {
            "call": self.calls,
            "tool": name,
            "arguments": _plain(args),
            **({"read_as": _plain(read)} if read != args else {}),  # docs/adr/0062
            "result": result,
            # measured for the record; the caller never sees them
            "cv_seconds": [round(s, 3) for s in self._cv_seconds],
            "seconds": round(clock.monotonic() - began, 3),
            "elapsed": round(clock.monotonic() - self.start, 3),
        }
        with self.trace.open("a") as trace:
            trace.write(json.dumps(entry) + "\n")
        return result

    def fits(self, name: str, arguments: Mapping[str, Any] | None = None) -> bool:
        """Whether this call would fit a model now: the tools would accept it, and its result
        isn't one they already have. It changes nothing and adds nothing to the trace. The agent
        loop frees the model's memory only before such a call (docs/adr/0053)."""
        args = read_arguments(name, dict(arguments or {}))
        tool = TOOLS.get(name)
        if tool is None or tool.fits is None or self.finished:
            return False
        try:
            schema.check(tool.schema, args)
            return tool.fits(self, **args)
        except (ToolError, ValueError):
            return False  # refused
        except Exception:  # the call itself reports it; freeing memory only costs time
            return True

    def trials_left(self) -> int:
        return self.trials - self.used

    # The tools. Each returns a JSON-ready dict or raises ToolError.

    def _describe_task(self) -> dict[str, Any]:
        return {
            "rows": len(self.x),
            "columns": len(self.kinds),
            "target_field": TARGET,
            "classes": self.classes,
            "metric": metric_name(len(self.classes)),
            "configurations": self.trials,
            "column_descriptions": self.descriptions,
            "protocol": PROTOCOL,
            "learners": learners.describe(),
            "feature_transforms": features.describe(),
        }

    def _profile(self) -> dict[str, Any]:
        counts = np.bincount(self.y, minlength=len(self.classes)).tolist()
        return {
            "rows": len(self.x),
            "class_counts": dict(zip(self.classes, counts, strict=True)),
            "columns": [self._column_profile(c) for c in self.x.columns],
        }

    def _column_profile(self, column: str) -> dict[str, Any]:
        values = self.x[column]
        present = values.dropna()
        profile: dict[str, Any] = {
            "column": column,
            "kind": self.kinds[column],
            "missing": round(float(values.isna().mean()), 4),
            "distinct": int(present.nunique()),
        }
        if len(present) and self.kinds[column] == "numeric":
            numbers = present.astype(float)
            profile.update(min=numbers.min(), median=numbers.median(), max=numbers.max())
        elif len(present):
            top = present.astype(str).value_counts().head(5)
            profile["top"] = {str(value): int(n) for value, n in top.items()}
        return profile

    def _preview(self, rows: int = 5) -> dict[str, Any]:
        frame = self.x.head(rows).copy()
        frame[TARGET] = [self.classes[code] for code in self.y[:rows]]
        return {"rows": json.loads(frame.to_json(orient="records"))}

    def _audit(self) -> dict[str, Any]:
        if self.audited is None:
            self.audited = audit_columns(self.x, self.y, self.folds, self.scorer, self.kinds)
        columns, others = [], []
        for a in self.audited:  # full numbers only where there is evidence (docs/adr/0085)
            verdict = self.evidence(a.column)
            if verdict is None:
                others.append(a)
                continue
            entry = asdict(a) | self._leads(a.column) | {"evidence": verdict}
            entry["flag"] = "your call" if verdict == DESCRIBED else "by the tools"
            if self.descriptions.get(a.column):
                entry["description"] = self.descriptions[a.column]
            columns.append(entry)
        return {"columns": columns, "others": self._others(others), "about": AUDIT_NOTE}

    def _others(self, others: list[ColumnAudit]) -> dict[str, Any]:
        """The columns without evidence, in one summary: every name and description, and the
        range of their numbers."""
        summary: dict[str, Any] = {"count": len(others), "decision": "kept"}
        if not others:
            return summary
        alone = [a.auc_alone for a in others]
        leads = [self._leads(a.column)["lead_alone"] for a in others]
        missing = [a.auc_missing for a in others if a.auc_missing is not None]
        summary["auc_alone"] = f"{min(alone):.2f} to {max(alone):.2f}"
        summary["lead_alone"] = f"at most {max(x for x in leads if x is not None):+.2f}"
        if missing:
            summary["auc_missing"] = f"at most {max(missing):.2f}"
        summary["names"] = [a.column for a in others]
        if described := {a.column: self.descriptions[a.column] for a in others
                         if self.descriptions.get(a.column)}:  # fmt: skip
            summary["descriptions"] = described
        return summary

    def _leads(self, column: str) -> dict[str, float | None]:
        """How far the column's numbers are above the best other column's."""
        assert self.audited is not None
        mine = next(a for a in self.audited if a.column == column)
        others = [a for a in self.audited if a.column != column]
        alone = max((a.auc_alone for a in others), default=0.5)
        missing = max((a.auc_missing for a in others if a.auc_missing is not None), default=0.5)
        return {
            "lead_alone": round(mine.auc_alone - alone, 4),
            "lead_missing": None if mine.auc_missing is None
            else round(mine.auc_missing - missing, 4),
        }  # fmt: skip

    def evidence(self, column: str) -> str | None:
        """The audit's number that supports flagging the column, or None if none does."""
        assert self.audited is not None
        mine = next(a for a in self.audited if a.column == column)
        numbers = {"auc_alone": mine.auc_alone, "auc_missing": mine.auc_missing,
                   **self._leads(column)}  # fmt: skip
        for name, least in EVIDENCE.items():
            value = numbers[name]
            if value is not None and value >= least:
                return f"{name} {value:.4f}"
        if self.descriptions.get(column):  # what the task card says of it (docs/adr/0072)
            return DESCRIBED
        return None

    def forced(self) -> dict[str, str]:
        """The flags the tools set on every column whose evidence is a number (docs/adr/0088),
        each with that evidence as its reason."""
        found = {c: self.evidence(c) for c in self.kinds}
        return {c: f"the audit's evidence: {v}" for c, v in found.items()
                if v is not None and v != DESCRIBED}  # fmt: skip

    def _record_audit(self, flagged: list[dict[str, str]]) -> dict[str, Any]:
        if self.audited is None:
            raise ToolError("run audit first")
        if self.baseline is not None:
            raise ToolError(
                "the audit decisions came before the baseline model and can't change now; "
                "drop columns with set_features"
            )
        decisions: dict[str, str] = {}
        aside: dict[str, str] = {}
        for item in flagged:
            column = item["column"]
            if column not in self.kinds:
                raise ToolError(f"there is no column {column!r}{closest(column, self.kinds)}")
            if column in decisions or column in aside:
                raise ToolError(f"{column!r} is flagged twice")
            if self.evidence(column) is None:  # the audit's numbers don't single it out
                a = next(a for a in self.audited if a.column == column)
                aside[column] = (f"no evidence: auc_alone {a.auc_alone:.4f}, lead_alone "
                                 f"{self._leads(column)['lead_alone']:+.4f}, auc_missing "
                                 f"{a.auc_missing}; kept")  # fmt: skip
            else:
                decisions[column] = item["reason"]
        forced = {c: r for c, r in self.forced().items() if c not in decisions}
        self.flags = decisions | forced  # every number-evidence column (docs/adr/0088)
        result: dict[str, Any] = {"flagged": sorted(self.flags),
                                  "kept": len(self.kinds) - len(self.flags)}  # fmt: skip
        if forced:
            result["flagged_by_the_tools"] = sorted(forced)
        if aside:
            result["not_flagged"] = [{"column": c, "why": why} for c, why in aside.items()]
        return result

    def _baseline(self) -> dict[str, Any]:
        self._baseline_fits()  # its checks
        if self.baseline is None:
            evaluation, models = self._evaluation(
                "lgbm", dict(LEARNERS["lgbm"].defaults), FeatureSpec(), keep_models=True
            )
            gains = np.mean(
                [m.named_steps["model"].booster_.feature_importance("gain") for m in models], axis=0
            )
            shares = gains / (gains.sum() or 1.0)
            order = np.argsort(-shares, kind="stable")[:SHOWN_COLUMNS]
            self.top_columns = [
                {"column": self.x.columns[i], "gain_share": round(float(shares[i]), 4)}
                for i in order
            ]
            self.baseline = evaluation
        return {**self._result(self.baseline), "top_columns": self.top_columns}

    def _set_features(self, drop: list[str], add: list[dict[str, Any]]) -> dict[str, Any]:
        self._after_baseline()
        if self.committed:
            raise ToolError("the feature set is committed")
        spec = FeatureSpec.from_json(drop, add)
        try:
            columns = spec.columns(self.kinds)
        except ValueError as error:
            raise ToolError(str(error)) from None
        self.features = spec
        return {
            "columns": len(columns),
            "dropped": list(spec.drop),
            "added": [t.name for t in spec.add],
        }

    def _evaluate(self, learner: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._after_baseline()
        resolved = self._resolve(learner, params or {}, self.features)
        evaluation, _ = self._evaluation(learner, resolved, self.features)
        return self._result(evaluation)

    def _tune(self, learner: str, max_trials: int) -> dict[str, Any]:
        self._tune_fits(learner, max_trials)  # its checks
        self.tune_calls += 1
        spec = self.features
        keys: dict[str, tuple[str, str, str]] = {}  # each scored draw's configuration

        def run(params: dict[str, Any]) -> Scores:
            resolved = LEARNERS[learner].resolve(params, self._context(spec))  # may be TooLarge
            key = self._key(learner, resolved, spec)
            if key in self.evaluations:
                raise search.Seen  # already scored, as the defaults often are: free, not a trial
            keys[json.dumps(params, sort_keys=True)] = key
            return self._evaluation(learner, resolved, spec)[0].scores

        trials = search.random_search(
            LEARNERS[learner], run, seed=self.seed, call=self.tune_calls, max_trials=max_trials
        )
        done = sorted(
            ((t.params, t.scores) for t in trials if t.scores is not None), key=lambda d: -d[1].mean
        )
        return {
            "learner": learner,
            "trials": len(done),
            "skipped_for_memory": sum(t.note.startswith("skipped") for t in trials),
            # it ran out of draws if too many were over the memory limit
            "ended": "max_trials" if len(done) >= max_trials else "memory",
            "best": [
                {
                    "config_id": self.ids[keys[json.dumps(params, sort_keys=True)]],
                    "params": params,
                    "cv_mean": round(s.mean, 6),
                }
                for params, s in done[:SHOWN_TRIALS]
            ],
        }

    def _commit_features(self) -> dict[str, Any]:
        self._after_baseline()
        if self.committed:
            raise ToolError("the feature set is already committed")
        self.committed = True
        return {
            "committed": self.features.to_json(),
            "columns": len(self.features.columns(self.kinds)),
        }

    def _finish(self, config_id: str | None = None) -> dict[str, Any]:
        evaluation = self._finishing(config_id)
        learner, resolved, spec = evaluation.learner, evaluation.params, evaluation.features
        entry, ctx = LEARNERS[learner], self._context(spec)

        def make() -> Any:
            return entry.pipeline(resolved, spec, ctx)

        began = clock.monotonic()
        fresh = cv.cross_validate(make, self.x, self.y, self.final_folds, self.scorer)
        model = FinalModel(make().fit(self.x, self.y), self.classes)
        joblib.dump(model, self.out / "model.joblib")
        report = {
            "estimate": round(fresh.mean, 6),
            "metric": sklearn_scorer(len(self.classes)),
            "learner": learner,
            "params": resolved,
            "features": spec.to_json(),
            "config_id": self._id(evaluation),
            # how finish chose it, and what it was sent and didn't read (docs/adr/0092)
            "finish": {
                "by": "default" if config_id is None else "config_id",
                "ignored": self.finish_ignored,
                "committed_features": spec == self.features,
            },
            "search_cv": round(evaluation.scores.mean, 6),
            "estimate_folds": [round(s, 6) for s in fresh.folds],
            "finish_seconds": round(clock.monotonic() - began, 1),
            "peak_memory_mb": peak_memory_mb(),
            "n_train": len(self.x),
        }
        (self.out / "estimate.json").write_text(json.dumps(_plain(report), indent=2) + "\n")
        self.finished = True
        return {k: report[k] for k in ("config_id", "estimate", "search_cv", "estimate_folds")}

    # Whether a call to a tool that fits models would fit one now (docs/adr/0053). Each makes
    # its tool's checks, with the same helpers, and raises the same ToolError when it refuses.

    def _audit_fits(self) -> bool:
        return self.audited is None  # a second audit shows the first

    def _baseline_fits(self) -> bool:
        if self.flags is None:
            raise ToolError("record the audit decisions first (record_audit)")
        defaults = self._key("lgbm", dict(LEARNERS["lgbm"].defaults), FeatureSpec())
        return self.baseline is None and self._new(defaults)

    def _evaluate_fits(self, learner: str, params: dict[str, Any] | None = None) -> bool:
        self._after_baseline()
        resolved = self._resolve(learner, params or {}, self.features)
        return self._new(self._key(learner, resolved, self.features))

    def _tune_fits(self, learner: str, max_trials: int) -> bool:
        self._after_baseline()
        if self.trials_left() == 0:
            raise ToolError("no configurations are left to score; call finish")
        if max_trials > self.trials_left():
            raise ToolError(f"max_trials is {max_trials}, and {self.trials_left()} are left")
        return True  # its trials are new configurations

    def _finish_fits(self, config_id: str | None = None) -> bool:
        self._finishing(config_id)
        return True

    # Valid calls, for refused ones (docs/adr/0031-valid-calls.md). A mended call keeps only the
    # valid parts of the caller's own call: it never adds a column, a flag or a feature, so the
    # tools can't make an audit or feature decision for an agent.

    def _valid_call(self, name: str, args: Mapping[str, Any]) -> dict[str, Any] | None:
        """This tool with its arguments mended, if it can run now; else the protocol's next
        step. None when no call can still lead to finish."""
        if self.finished:
            return None
        mended = self._mended(name, args) if name in TOOLS and self._ready(name) else None
        call = mended or self._next_step()
        return None if call is None else {"name": call[0], "arguments": call[1]}

    def _ready(self, name: str) -> bool:
        """Whether the protocol and the work budget let this tool run now."""
        work, base = self.trials_left() > 0, self.baseline is not None
        return {
            "describe_task": True,
            "profile": True,
            "preview": True,
            "audit": True,
            "record_audit": self.audited is not None and not base,
            "baseline": self.flags is not None and (base or work),
            "set_features": base and not self.committed,
            "evaluate": base and work,
            "tune": base and work,
            "commit_features": base and not self.committed,
            "finish": self.committed and bool(self.evaluations),
        }[name]

    def _next_step(self) -> tuple[str, dict[str, Any]] | None:
        work = self.trials_left() > 0
        if self.audited is None or self.flags is None:
            # Before the decisions, show the audit again rather than suggest any decision.
            return "audit", {}
        if self.baseline is None:
            return ("baseline", {}) if work else None
        if not self.committed:
            return "commit_features", {}
        finish = self._finish_call()
        if finish is not None:
            return finish
        return ("evaluate", {"learner": "lgbm"}) if work else None

    def _finish_call(self) -> tuple[str, dict[str, Any]] | None:
        """finish {} if a configuration was evaluated on the current columns; else finish with
        the best evaluated one, by its ID; None if none was evaluated (docs/adr/0092)."""
        if self._finishable() is not None:
            return "finish", {}
        best = max(self.evaluations.values(), key=lambda e: e.scores.mean, default=None)
        return None if best is None else ("finish", {"config_id": self._id(best)})

    def _id(self, e: Evaluation) -> str:
        return self.ids[self._key(e.learner, e.params, e.features)]

    def _finishable(self) -> Evaluation | None:
        """The best configuration evaluated on the current feature set."""
        fit = [e for e in self.evaluations.values() if e.features == self.features]
        return max(fit, key=lambda e: e.scores.mean, default=None)

    def _mended(self, name: str, args: Mapping[str, Any]) -> tuple[str, dict[str, Any]] | None:
        if name in ("describe_task", "profile", "audit", "baseline", "commit_features"):
            return name, {}
        if name == "preview":
            return name, {"rows": _whole(args.get("rows"), 1, PREVIEW_ROWS, default=5)}
        if name == "record_audit":
            flagged = args.get("flagged")
            mended = self._mended_flags(flagged)
            tried = isinstance(flagged, list) and len(flagged) > 0
            if tried and not mended:  # only the caller decides
                return None
            return name, {"flagged": mended}
        if name == "set_features":
            return name, self._mended_features(args)
        asked_for = args.get("learner")
        learner = asked_for if isinstance(asked_for, str) and asked_for in LEARNERS else "lgbm"
        params = self._mended_params(learner, args.get("params"))
        if name == "evaluate":
            return name, {"learner": learner, "params": params}
        if name == "tune":
            left = self.trials_left()
            return name, {
                "learner": learner,
                "max_trials": _whole(args.get("max_trials"), 1, left, default=min(50, left)),
            }
        asked = args.get("config_id")  # finish: the configuration asked for, if it exists
        if isinstance(asked, str) and asked in self.ids.values():
            return name, {"config_id": asked}
        return self._finish_call()

    def _mended_flags(self, flagged: Any) -> list[dict[str, str]]:
        kept: list[dict[str, str]] = []
        for item in flagged if isinstance(flagged, list) else []:
            if not isinstance(item, dict):
                continue
            column, reason = item.get("column"), item.get("reason")
            if not (isinstance(column, str) and isinstance(reason, str)):
                continue
            if column in self.kinds and column not in {k["column"] for k in kept}:
                kept.append({"column": column, "reason": reason})
        return kept

    def _mended_features(self, args: Mapping[str, Any]) -> dict[str, Any]:
        raw_drop, raw_add = args.get("drop"), args.get("add")
        drops = raw_drop if isinstance(raw_drop, list) else []
        drop = list(dict.fromkeys(c for c in drops if isinstance(c, str) and c in self.kinds))
        add: list[dict[str, Any]] = []
        for t in raw_add if isinstance(raw_add, list) else []:
            if not isinstance(t, dict) or not isinstance(t.get("columns"), list):
                continue
            item = {"kind": t.get("kind"), "columns": t["columns"]}
            try:
                FeatureSpec.from_json(drop, [*add, item]).columns(self.kinds)
            except (ValueError, TypeError):
                continue
            add.append(item)
        return {"drop": drop, "add": add}

    def _mended_params(self, learner: str, params: Any) -> dict[str, Any]:
        """Known parameters, each moved to its nearest allowed value; {} if even that is refused."""
        space = LEARNERS[learner].space
        mended: dict[str, Any] = {}
        for key, value in (params if isinstance(params, dict) else {}).items():
            if key not in space:
                continue
            try:
                mended[key] = space[key].check(value)
            except ValueError:
                if (near := space[key].nearest(value)) is not None:
                    mended[key] = near
        try:
            LEARNERS[learner].resolve(mended, self._context(self.features))
        except ValueError:
            return {}
        return mended

    # Helpers.

    def _after_baseline(self) -> None:
        if self.baseline is None:
            raise ToolError("run baseline first: it is the first model of every run")

    def _context(self, spec: FeatureSpec) -> Context:
        n_features = len(spec.columns(self.kinds))
        return Context(len(self.x), len(self.classes), n_features, self.seed, self.threads)

    def _resolve(
        self, learner: str, params: Mapping[str, Any], spec: FeatureSpec
    ) -> dict[str, Any]:
        try:
            return LEARNERS[learner].resolve(params, self._context(spec))
        except ValueError as error:
            raise ToolError(str(error)) from None

    @staticmethod
    def _key(learner: str, params: Mapping[str, Any], spec: FeatureSpec) -> tuple[str, str, str]:
        return (
            learner,
            json.dumps(params, sort_keys=True),
            json.dumps(spec.to_json(), sort_keys=True),
        )

    def _new(self, key: tuple[str, str, str]) -> bool:
        """Whether this configuration still needs scoring, which uses one configuration of the
        work budget. Refused if it does and none are left."""
        if key in self.evaluations:
            return False
        if self.trials_left() == 0:
            raise ToolError("no configurations are left to score; call finish")
        return True

    def _finishing(self, config_id: str | None) -> Evaluation:
        """The configuration finish would fit; refused if it can't now (docs/adr/0092)."""
        if not self.committed:
            raise ToolError("commit the feature set first (commit_features)")
        if config_id is not None:
            found = [e for e in self.evaluations.values() if self._id(e) == config_id]
            if not found:
                raise ToolError(f"there is no configuration {config_id!r}; finish {{}} fits "
                                "the best one evaluated on the current columns")  # fmt: skip
            return found[0]
        best = self._finishable()
        if best is None:
            raise ToolError("no configuration was evaluated on the current columns; evaluate "
                            "one, or name an evaluated configuration by its config_id")  # fmt: skip
        return best

    def _evaluation(
        self,
        learner: str,
        resolved: dict[str, Any],
        spec: FeatureSpec,
        *,
        keep_models: bool = False,
    ) -> tuple[Evaluation, tuple[Any, ...]]:
        """Cross-validate one checked configuration, or reuse its result if it already ran. A
        new one uses one configuration of the work budget."""
        key = self._key(learner, resolved, spec)
        new = self._new(key)
        if not new and not keep_models:
            return self.evaluations[key], ()
        entry, ctx = LEARNERS[learner], self._context(spec)

        def make() -> Any:
            return entry.pipeline(resolved, spec, ctx)

        scores = cv.cross_validate(
            make, self.x, self.y, self.folds, self.scorer, keep_models=keep_models
        )
        self._cv_seconds.append(scores.seconds)
        if new:
            self.used += 1
        evaluation = Evaluation(learner, resolved, spec, replace(scores, models=()))
        self.evaluations[key] = evaluation
        self.ids.setdefault(key, f"c{len(self.ids) + 1}")
        return evaluation, scores.models

    def _result(self, e: Evaluation) -> dict[str, Any]:
        return {
            "config_id": self._id(e),
            "learner": e.learner,
            "params": e.params,
            "limits": LEARNERS[e.learner].limits(e.params, self._context(e.features)),
            "cv_mean": round(e.scores.mean, 6),
            "cv_folds": [round(s, 6) for s in e.scores.folds],
            "feature_set": "current" if e.features == self.features else "an earlier one",
        }


def as_read(entry: Mapping[str, Any]) -> dict[str, Any]:
    """A trace entry's arguments as the tools read them, which may differ from those sent
    (docs/adr/0062). Anything that reads a trace for what a call did uses this."""
    return dict(entry.get("read_as", entry["arguments"]))


def read_arguments(name: str, args: Mapping[str, Any]) -> dict[str, Any]:
    """A call's arguments as the tools read them (docs/adr/0062-the-tools-read-reasonable-calls.md).
    A list or an object sent as JSON text is that value, one object stands for a list of objects
    of one, and record_audit without `flagged` adds no flag of the caller's. Its `kept`, which
    nothing reads any more, is dropped (docs/adr/0088). A call already in the schema's
    form reads as it is, and the schemas the caller sees don't change."""
    read = dict(args)
    tool = TOOLS.get(name)
    properties = tool.schema.get("properties", {}) if tool else {}
    for key, value in args.items():
        spec = properties.get(key, {})
        kind = spec.get("type")
        if kind not in ("array", "object"):
            continue
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                continue  # not JSON: the schema says what's wrong
        if kind == "array" and isinstance(value, dict) and spec["items"].get("type") == "object":
            value = [value]
        if isinstance(value, list if kind == "array" else dict):
            read[key] = value  # anything else stays as sent, for the schema to refuse
    if name == "record_audit" and "flagged" not in read:
        read["flagged"] = []
    if name == "record_audit":  # nothing can be kept against the evidence (docs/adr/0088)
        read.pop("kept", None)
    if name == "finish":  # only config_id is read; 7 or "7" stands for c7 (docs/adr/0092)
        config_id = read.get("config_id")
        read = {} if config_id is None else {"config_id": config_id}
        if isinstance(config_id, int) and not isinstance(config_id, bool):
            read["config_id"] = f"c{config_id}"
        elif isinstance(config_id, str) and config_id.strip().isdigit():
            read["config_id"] = f"c{config_id.strip()}"
    return read


def _whole(value: Any, low: int, high: int, default: int) -> int:
    """A whole number within bounds, from what the caller sent if it was a number."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return default
    return int(min(max(round(value), low), high))


def _plain(value: Any) -> Any:
    """JSON-ready: plain numbers, lists for tuples and arrays, None for NaN."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple | np.ndarray):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _object(
    properties: dict[str, Any] | None = None, required: tuple[str, ...] = ()
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties or {},
        "required": list(required),
        "additionalProperties": False,
    }


_LEARNER = {"type": "string", "enum": list(LEARNERS)}
_PARAMS = {"type": "object", "description": "parameters to set; the others keep their defaults"}
_COLUMNS = {"type": "array", "items": {"type": "string"}}

TOOLS: dict[str, Tool] = {
    "describe_task": Tool(
        "The task: rows, classes, metric, the work budget, the protocol, the learners with their "
        "parameters, and the feature transforms.",
        _object(),
        ToolBox._describe_task,
    ),
    "profile": Tool(
        "Each column's kind, share missing and distinct values, with its range or its most "
        "common values; and the class counts.",
        _object(),
        ToolBox._profile,
    ),
    "preview": Tool(
        "The first rows of the training data, with the target.",
        _object({"rows": {"type": "integer", "minimum": 1, "maximum": PREVIEW_ROWS}}),
        ToolBox._preview,
    ),
    "audit": Tool(
        "For each column, how well it predicts the target alone, and how well whether it is "
        "missing does (cross-validated ROC AUC).",
        _object(),
        ToolBox._audit,
        fits=ToolBox._audit_fits,
    ),
    "record_audit": Tool(
        "Record the audit decisions. The tools flag every column whose evidence is a number. "
        "List in flagged any column whose description says it is recorded after the outcome, "
        "with a reason. A flag on a column without evidence is set aside, and the result says "
        "why. Every other column is kept. It can be changed until baseline runs.",
        _object(
            {
                "flagged": {
                    "type": "array",
                    "items": _object(
                        {"column": {"type": "string"}, "reason": {"type": "string"}},
                        ("column", "reason"),
                    ),
                },
            },
            ("flagged",),
        ),
        ToolBox._record_audit,
    ),
    "baseline": Tool(
        "Cross-validate default LightGBM on every column, and show the columns it relied on most.",
        _object(),
        ToolBox._baseline,
        fits=ToolBox._baseline_fits,
    ),
    "set_features": Tool(
        "Set the feature set: the columns to drop, and engineered columns to add (see "
        "feature_transforms). It replaces the previous feature set.",
        _object(
            {
                "drop": _COLUMNS,
                "add": {
                    "type": "array",
                    "items": _object(
                        {"kind": {"type": "string", "enum": list(TRANSFORMS)}, "columns": _COLUMNS},
                        ("kind", "columns"),
                    ),
                },
            },
            ("drop", "add"),
        ),
        ToolBox._set_features,
    ),
    "evaluate": Tool(
        "Cross-validate one learner configuration on the current feature set, on the run's "
        "five folds. A new configuration uses one of trials_left; one already scored is free.",
        _object({"learner": _LEARNER, "params": _PARAMS}, ("learner",)),
        ToolBox._evaluate,
        fits=ToolBox._evaluate_fits,
    ),
    "tune": Tool(
        "Random search over one learner's parameters on the current feature set, in an order "
        "fixed by the run's seed. The defaults run first, unless they were already scored. "
        "Each trial is a new configuration and uses one of trials_left, so max_trials can't be "
        "more than are left. `ended` says why the search ended: max_trials, or memory (too "
        "many draws were over the memory limit).",
        _object(
            {
                "learner": _LEARNER,
                "max_trials": {"type": "integer", "minimum": 1, "maximum": MAX_TRIALS},
            },
            ("learner", "max_trials"),
        ),
        ToolBox._tune,
        fits=ToolBox._tune_fits,
    ),
    "commit_features": Tool(
        "Fix the feature set. After this, set_features is refused.",
        _object(),
        ToolBox._commit_features,
    ),
    "finish": Tool(
        "Fit one evaluated configuration on all rows, and compute the locked estimate on fresh "
        "folds that no other tool has used. With no arguments, it fits the best configuration "
        "evaluated on the current feature set, across the whole run. With config_id, it fits "
        "that configuration, as a baseline, evaluate or tune result gave its ID. A learner or "
        "parameters sent here are ignored. Once, and last.",
        _object({"config_id": {"type": "string"}}),
        ToolBox._finish,
        fits=ToolBox._finish_fits,
    ),
}
