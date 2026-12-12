"""Any dataset, beside the benchmark.

The agents and their tools take any table: the tools read the classes, the column kinds and the
metric from the training split. This is the way in for a user's own file:

    agentic-ml data-add churn.csv --target churned     # checks it, then seals a split of it
    agentic-ml data-run churn --system v2.strip        # a system on it, and FLAML beside it
    agentic-ml data-report churn                       # each system's test ROC AUC beside FLAML's

What it keeps apart, as a trial does, so no published number can change:
- **Its own folder,** `mydata/NAME/`, which git ignores: the dataset's record, its descriptions,
  its model record, and a data root with its sealed split, its vault ledger, its audit log and
  its runs.
- **Its own names:** runs are recorded as `v1.mydata-NAME`, `v2.strip.mydata-NAME`,
  `flaml.v3.mydata-NAME` and so on.

Nothing in v1's or v2's code changes. The swap is made in this process only, for the length of
the runs, as trials' and v2.strip's are: the harness reads this dataset's manifest, the runs
take its names, its model and budget, and its descriptions reach the parameters v1's and v2's
functions already take.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
import shutil
import statistics
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import get_scorer

from agentic_ml.agents import loop, ollama, systems
from agentic_ml.core import audit, cv
from agentic_ml.core.clock import utc_now
from agentic_ml.core.features import closest
from agentic_ml.core.metrics import sklearn_scorer
from agentic_ml.core.run_record import RunRecord
from agentic_ml.data import split
from agentic_ml.harness import agents as harness_agents
from agentic_ml.harness import freeze, runner, steps, versions
from agentic_ml.harness.runner import Harness, RunSpec
from agentic_ml.paths import REPO_ROOT, V1_MODEL
from agentic_ml.platform import providers, strip, trial
from agentic_ml.sandbox import docker
from agentic_ml.team import (
    run_stage,  # noqa: F401  registers v2's training stage with the runner
    v2,
)
from agentic_ml.tools.toolbox import EVIDENCE

MYDATA = REPO_ROOT / "mydata"  # untracked, and outside data/, which the data manifest reads
NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
ROLE = "mydata"  # a run's role: not dev, not benchmark, never the protocol's
REFERENCE = "flaml"  # the reference every system is set beside, on the same split and seeds
SYSTEMS = ("v1", "v2", "v2.strip", "flaml", "nollm", "lgbm", "logreg")
AGENT_SYSTEMS = ("v1", "v2", "v2.strip")
SEEDS = (0, 1, 2)

# The caps come from the 28 datasets the published runs used:
MIN_PER_CLASS = 20  # so each of the 5 folds and the 25% test set hold some of every class
MAX_CLASSES = 26  # letter's
ROWS_AT_3_GB = 50_000  # adult's 48,842 rows ran in the 3 GB sandbox
COLUMNS_AT_32K = 81  # MiceProtein's 81 columns peaked at 23,965 prompt tokens, 73% of 32,768
DATE_SHARE = 0.9  # a text column is dates if this share of a sample parses as dates
LOCAL_IDS = 900_000_000  # a dataset's local id is above every OpenML id
STRONG_ALONE = EVIDENCE["auc_alone"]  # a column this good alone is worth asking about: 0.95
KNOWN = ("before", "after")  # when a column's value is known, against the prediction


class DataError(RuntimeError):
    """A dataset the system can't take, or a command that can't run, with the fix."""


@dataclass(frozen=True)
class Budget:
    """The work a run gets. The defaults are the published runs' limits."""

    configurations: int = 200
    model_calls: int = 100
    memory_gb: int = 3
    cpus: int = docker.THREADS
    hours: int = 12
    context: int = 32768

    def rows(self) -> int:
        return ROWS_AT_3_GB * self.memory_gb // 3

    def columns(self) -> int:
        return COLUMNS_AT_32K * self.context // 32768


KEYS = {"configurations", "model_calls", "memory", "cpus", "hours", "context"}


def parse_budget(text: str | None) -> Budget:
    """`configurations=400,model_calls=150,memory=6g,cpus=8,hours=24,context=65536`: each key
    optional, today's limits the defaults, none below them, so no run gets less work than a
    published one."""
    if not text:
        return Budget()
    found: dict[str, int] = {}
    for part in text.split(","):
        key, _, value = part.strip().partition("=")
        if key not in KEYS:
            raise DataError(f"--budget: no key {key!r}; the keys are {', '.join(sorted(KEYS))}")
        value = value.strip().lower().removesuffix("g") if key == "memory" else value.strip()
        if not value.isdigit():
            raise DataError(f"--budget: {key} is a whole number, not {value!r}")
        found["memory_gb" if key == "memory" else key] = int(value)
    budget = Budget(**found)
    for field in fields(Budget):
        if getattr(budget, field.name) < field.default:
            raise DataError(f"--budget: {field.name} is at least {field.default}, today's limit")
    return budget


@dataclass(frozen=True)
class Dataset:
    name: str

    @property
    def folder(self) -> Path:
        return MYDATA / self.name

    @property
    def record(self) -> Path:
        return self.folder / "dataset.json"

    @property
    def descriptions(self) -> Path:
        return self.folder / "descriptions.json"

    @property
    def model(self) -> Path:
        return self.folder / "model.json"

    @property
    def manifest(self) -> Path:
        return self.folder / "split.json"

    @property
    def root(self) -> Path:
        return self.folder / "root"

    @property
    def did(self) -> int:
        return local_id(self.name)

    def system(self, system: str) -> str:
        """The name the dataset's runs of `system` are recorded under."""
        return f"{system}.mydata-{self.name}"

    def load(self) -> dict[str, Any]:
        if not self.record.is_file():
            raise DataError(f"no dataset {self.name}: `agentic-ml data-add FILE --target COLUMN` "
                            "first")  # fmt: skip
        found: dict[str, Any] = json.loads(self.record.read_text())
        return found

    def budget(self) -> Budget:
        return Budget(**self.load()["budget"])


def dataset(name: str) -> Dataset:
    if not NAME.fullmatch(name):
        raise DataError(f"a dataset's name is lowercase letters, digits and dashes: {name!r}")
    return Dataset(name)


def local_id(name: str) -> int:
    """A dataset's id in its run records: fixed by its name, above every OpenML id."""
    return LOCAL_IDS + int(hashlib.sha256(name.encode()).hexdigest()[:5], 16)


def name_of(path: Path) -> str:
    """A dataset's default name: its file's, in lowercase letters, digits and dashes."""
    return re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")[:40] or "data"


def read(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise DataError(f"no file {path}")
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            return pd.read_csv(path)
        if suffix in (".parquet", ".pq"):
            return pd.read_parquet(path)
    except Exception as error:  # whatever the file holds, a file pandas can't read is refused
        raise DataError(f"{path} can't be read as {suffix[1:]}: {error}") from None
    raise DataError(f"{path}: a dataset is a .csv or a .parquet file")


def dates(frame: pd.DataFrame) -> list[str]:
    """The columns that hold dates: a date type, or text that mostly parses as dates."""
    found = []
    for column in frame.columns:
        values = frame[column]
        if pd.api.types.is_datetime64_any_dtype(values):
            found.append(str(column))
            continue
        if not (pd.api.types.is_object_dtype(values) or pd.api.types.is_string_dtype(values)):
            continue
        sample = values.dropna().astype(str).head(200)
        if sample.empty or sample.str.fullmatch(r"[-+]?[\d.,eE ]+").mean() > 0.5:
            continue  # numbers, not dates
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        if parsed.notna().mean() >= DATE_SHARE:
            found.append(str(column))
    return found


def check(frame: pd.DataFrame, target: str, budget: Budget) -> tuple[pd.DataFrame, list[str]]:
    """The rows the system can take, and what was said about them; refuses what it can't
    take, with the fix."""
    notes = []
    frame = frame.rename(columns=str)
    if target not in frame.columns:
        shown = ", ".join(list(frame.columns)[:20]) + (" ..." if len(frame.columns) > 20 else "")
        raise DataError(f"no column {target!r}; the columns are: {shown}")
    if split.TARGET in frame.columns:
        raise DataError(f"the column name {split.TARGET!r} is the system's own: rename it")
    if frame.columns.duplicated().any():
        repeated = sorted(set(frame.columns[frame.columns.duplicated()]))
        raise DataError(f"column names repeat: {repeated}")
    unlabelled = int(frame[target].isna().sum())
    if unlabelled:
        frame = frame[frame[target].notna()]
        notes.append(f"{unlabelled} rows have no target value and are left out")
    counts = frame[target].astype(str).value_counts()
    if len(counts) < 2:
        raise DataError(f"the target {target!r} has one class ({', '.join(counts.index)}): "
                        "there is nothing to classify")  # fmt: skip
    if len(counts) > MAX_CLASSES:
        raise DataError(f"the target {target!r} has {len(counts)} classes; the system takes "
                        f"at most {MAX_CLASSES}, the most it was tested on")  # fmt: skip
    small = counts[counts < MIN_PER_CLASS]
    if len(small):
        listed = ", ".join(f"{k!r} ({v})" for k, v in small.items())
        raise DataError(f"too few rows in class {listed}: each class needs at least "
                        f"{MIN_PER_CLASS}, so the 5 folds and the test set each hold some. Merge "
                        "the rare classes, or collect more rows")  # fmt: skip
    columns = len(frame.columns) - 1
    if columns < 1:
        raise DataError("the file holds the target alone: there are no columns to learn from")
    if len(frame) > budget.rows():
        need = math.ceil(3 * len(frame) / ROWS_AT_3_GB)
        raise DataError(f"{len(frame):,} rows; at {budget.memory_gb} GB the system takes "
                        f"{budget.rows():,}. Sample the rows, or give the sandbox more memory: "
                        f"--budget memory={need}g")  # fmt: skip
    if columns > budget.columns():
        need = math.ceil(32768 * columns / COLUMNS_AT_32K)
        raise DataError(f"{columns} columns; at a {budget.context:,}-token context the model "
                        f"reads at most {budget.columns()}. Drop columns, or use a model with a "
                        f"larger context: --budget context={need}")  # fmt: skip
    for column in dates(frame.drop(columns=[target])):
        notes.append(f"{column!r} holds dates: a random split can leak when rows are ordered "
                     "in time; the system splits at random")  # fmt: skip
        if pd.api.types.is_datetime64_any_dtype(frame[column]):
            frame = frame.assign(**{column: frame[column].astype(str)})
    return frame.reset_index(drop=True), notes


def add(
    path: Path,
    target: str,
    name: str | None = None,
    descriptions: Path | None = None,
    budget: str | None = None,
    known_later: Sequence[str] = (),
) -> dict[str, Any]:
    """Check a user's file and seal a split of it in its own folder. The columns the user says
    are known only after the outcome are removed first, so no system sees them."""
    found = dataset(name or name_of(path))
    if found.folder.exists():
        raise DataError(f"{found.folder} exists: use another --name, or remove that folder")
    limits = parse_budget(budget)
    raw = read(path).rename(columns=str)
    given, said_after = _descriptions(descriptions, raw, target) if descriptions else (None, [])
    removed = _known_later(raw, target, known_later, said_after, descriptions)
    frame, notes = check(raw.drop(columns=[c["column"] for c in removed]), target, limits)
    if given is not None:
        given = {k: v for k, v in given.items() if k in frame.columns}
    features, labels = frame.drop(columns=[target]), frame[target]
    try:
        entry = split.seal(found.did, features, labels, found.root)
    except Exception:
        shutil.rmtree(found.folder, ignore_errors=True)
        raise
    found.manifest.write_text(json.dumps(entry, indent=2) + "\n")
    removals: dict[str, Any] = {}
    if given is not None:
        out, removals = strip.stripped(given)
        (found.folder / "descriptions-given.json").write_text(json.dumps(given, indent=2) + "\n")
        found.descriptions.write_text(json.dumps(out, indent=2) + "\n")
        if removals:
            (found.folder / strip.REMOVALS).write_text(json.dumps(removals, indent=2) + "\n")
    strong = strong_alone(found, entry)
    record = {
        "rule": "docs/adr/0147",
        "name": found.name,
        "did": found.did,
        "file": path.name,
        "file_sha256": split.sha256_file(path),
        "target": target,
        "rows": len(frame),
        "columns": len(features.columns),
        "classes": entry["classes"],
        "n_train": entry["n_train"],
        "n_test": entry["n_test"],
        "split": "stratified, 25% to test, in an order fixed by a hash of the local id "
        "(data/split.py, ADR 0006)",
        "budget": asdict(limits),
        "notes": notes,
        "removed_from_descriptions": removals,
        "known_later": removed,  # removed before the split, by the user
        "strong_alone": strong,  # left in, each worth asking about
        "made": utc_now(),
    }
    found.record.write_text(json.dumps(record, indent=2) + "\n")
    return record


def _descriptions(path: Path, frame: pd.DataFrame, target: str) -> tuple[dict[str, str], list[str]]:
    """The descriptions' texts, and the columns they say are known only after the outcome. A
    column's entry is its text, or `{"text": ..., "known": "after"}`."""
    try:
        given = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise DataError(f"--descriptions {path}: not a JSON file: {error}") from None
    shape = ("--descriptions is a JSON object of column name to text, or to "
             '{"text": "...", "known": "after"}')  # fmt: skip
    if not isinstance(given, dict):
        raise DataError(shape)
    texts, after = {}, []
    for column, entry in given.items():
        if isinstance(entry, dict):
            text, known = entry.get("text", ""), entry.get("known", "before")
            if set(entry) - {"text", "known"} or not isinstance(text, str):
                raise DataError(f"{shape}; {column!r} is {json.dumps(entry)}")
            if known not in KNOWN:
                raise DataError(f'--descriptions: {column!r} has "known": {json.dumps(known)}; '
                                f"it is {' or '.join(map(json.dumps, KNOWN))}")  # fmt: skip
            if known == "after":
                after.append(column)
            if text:
                texts[column] = text
        elif isinstance(entry, str):
            texts[column] = entry
        else:
            raise DataError(shape)
    unknown = sorted(set(given) - set(frame.columns) - {target})
    if unknown:
        raise DataError(f"--descriptions names columns the file doesn't have: {unknown}")
    if target in after:
        raise DataError(f'--descriptions: {target!r} is the target; "known" is for the other '
                        "columns")  # fmt: skip
    return {k: v for k, v in texts.items() if k != target}, after


def _known_later(
    frame: pd.DataFrame,
    target: str,
    flagged: Sequence[str],
    said_after: Sequence[str],
    descriptions: Path | None,
) -> list[dict[str, Any]]:
    """The columns to remove, each with where the user said it: `--known-later`, the
    descriptions, or both. A misspelt column, the target, or a column the descriptions say is
    known before the outcome is refused."""
    for column in flagged:
        if column == target:
            raise DataError(f"--known-later: {column!r} is the target, the column to predict")
        if column not in frame.columns:
            raise DataError(f"--known-later: no column {column!r}"
                            f"{closest(column, map(str, frame.columns))}")  # fmt: skip
    if descriptions is not None and flagged:
        entries = json.loads(descriptions.read_text())
        before = [c for c in flagged if isinstance(entries.get(c), dict)
                  and entries[c].get("known", "before") == "before"]  # fmt: skip
        if before:
            raise DataError(f"--known-later names {before}, which --descriptions says are "
                            'known before the outcome ("known": "before")')  # fmt: skip
    removed = []
    for column in dict.fromkeys([*flagged, *said_after]):  # in order, each once
        said = [w for w, names in (("--known-later", flagged), ("descriptions", said_after))
                if column in names]  # fmt: skip
        removed.append({"column": column, "said_in": said})
    if removed and len(removed) >= len(frame.columns) - 1:
        raise DataError("--known-later removes every column: there are none left to learn from")
    return removed


def strong_alone(found: Dataset, entry: dict[str, Any]) -> list[dict[str, Any]]:
    """The columns left that predict the target almost perfectly alone, on the training split:
    cross-validated ROC AUC at least STRONG_ALONE, as the audit tool computes it. A warning: such
    a column may be known only after the outcome. The test split isn't read."""
    train = pd.read_parquet(split.split_paths(found.did, found.root).train)
    x = train.drop(columns=[split.TARGET])
    labels = train[split.TARGET].astype(str)
    classes = sorted(labels.unique())
    y = pd.Categorical(labels, categories=classes).codes.astype(np.int64)
    kinds = {c: "numeric" if pd.api.types.is_numeric_dtype(x[c]) else "categorical"
             for c in x.columns}  # fmt: skip
    scorer = get_scorer(sklearn_scorer(len(classes)))
    found_columns = audit.audit_columns(x, y, cv.folds(y, 0), scorer, kinds)
    return [{"column": a.column, "auc_alone": a.auc_alone} for a in found_columns
            if a.auc_alone >= STRONG_ALONE]  # fmt: skip


# The runs


def use_model(
    found: Dataset,
    model: str | None,
    server: str | None,
    max_output: int | None,
    fetch: Callable[[str, float], dict[str, Any]] = ollama.get,
) -> dict[str, Any]:
    """The dataset's model record, made at its first run and fixed after: the published model
    by default, or a model on Ollama or a local server, checked as a trial's.
    Its context is the dataset's budget's."""
    context = found.budget().context
    if found.model.is_file():
        record: dict[str, Any] = json.loads(found.model.read_text())
        if model is not None and model != record["name"]:
            raise DataError(f"{found.name}'s runs use {record['name']}; to try {model}, add the "
                            "file again under another --name")  # fmt: skip
        return record
    if model is None:
        record = json.loads(V1_MODEL.read_text())  # the published model, as its record names it
        record["context"] = context
    else:
        try:
            record = trial.model_record(model, context, fetch, max_output, server)
        except trial.TrialError as refused:
            raise DataError(str(refused)) from None
    found.model.write_text(json.dumps(record, indent=2) + "\n")
    return record


@contextlib.contextmanager
def applied(found: Dataset, stripped: bool = False) -> Iterator[None]:
    """Inside the block, the harness reads this dataset's manifest, runs take its names, its
    model and its budget, its descriptions reach v1 and v2, and the freeze's guard is the
    protocol's alone. With `stripped`, v2 is v2.strip. Outside it, all as they were."""
    budget = found.budget()
    entry = json.loads(found.manifest.read_text())
    described = found.descriptions if found.descriptions.is_file() else None
    own_versioned = versions.versioned
    record = json.loads(found.model.read_text())
    before: list[tuple[Any, str, Any]] = []

    def swap(owner: Any, name: str, value: Any) -> None:
        before.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    def versioned(system: str) -> str:
        if system in ("v1", "v2"):
            return found.system("v2.strip" if stripped and system == "v2" else system)
        return found.system(own_versioned(system))

    def with_budget(train: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("descriptions", described)
            if budget.configurations != Budget.configurations:  # else the tools' own, as published
                kwargs.setdefault("trials", budget.configurations)
            if budget.model_calls != Budget.model_calls:
                kwargs.setdefault("max_calls", budget.model_calls)
            return train(*args, **kwargs)

        return wrapped

    def limits(*args: Any, **kwargs: Any) -> docker.Limits:
        made = own_limits(*args, **kwargs)
        return replace(made, memory=f"{budget.memory_gb}g", cpus=budget.cpus)

    own_limits = docker.Limits
    swap(split, "load_manifest", lambda: {found.did: entry})
    swap(versions, "versioned", versioned)
    swap(freeze, "require", lambda *a, **k: None)  # not the protocol's runs; their names say so
    swap(systems, "V1_MODEL", found.model)
    swap(systems.ModelSettings, "model", trial.client(record))
    if record.get("provider") == "openai":
        server = record["server"]

        def listed(name: str, version: str, digest: str, **kw: Any) -> None:
            providers.check_listed(name, server)

        swap(ollama, "check_served", listed)
    swap(harness_agents, "train", with_budget(harness_agents.train))
    swap(v2, "train", with_budget(v2.train))
    swap(runner, "CONFIGURATIONS", budget.configurations)
    swap(loop, "MODEL_CALLS", budget.model_calls)
    swap(docker, "THREADS", budget.cpus)
    swap(docker, "Limits", limits)
    try:
        with strip.applied() if stripped else contextlib.nullcontext():
            yield
    finally:
        for owner, name, value in reversed(before):
            setattr(owner, name, value)


def run(
    name: str,
    system: str,
    seeds: Sequence[int] = (0,),
    model: str | None = None,
    server: str | None = None,
    max_output: int | None = None,
) -> int:
    """`system` on the dataset, and FLAML on the same split and seeds as the reference, under
    the run lock; run it again to go on after a stop. `touch mydata/NAME/root/PAUSE` stops it
    before its next run."""
    found = dataset(name)
    found.load()
    if system not in SYSTEMS:
        raise DataError(f"no system {system!r}; the systems are {', '.join(SYSTEMS)}")
    if not set(seeds) <= set(SEEDS):
        raise DataError(f"seeds are {SEEDS}")
    use_model(found, model, server, max_output)
    hours = found.budget().hours
    if system in AGENT_SYSTEMS:
        systems.memory_mode()  # the memory test's decision, which every agent run needs
    order = [system] + ([REFERENCE] if system != REFERENCE else [])
    for n, (sys_name, seed) in enumerate(((s, seed) for seed in seeds for s in order), 1):
        base = "v2" if sys_name == "v2.strip" else sys_name
        with applied(found, stripped=sys_name == "v2.strip"):
            if sys_name in AGENT_SYSTEMS:
                steps.served_as_recorded()  # the dataset's model, as its record names it
            harness = Harness(found.root)
            with harness.locked():
                spec = RunSpec(base, found.did, seed, cutoff_seconds=hours * 3600)
                if harness.is_done(spec):
                    continue
                if steps.paused(harness):
                    return steps.PAUSED
                record = harness.run(spec, ROLE)
        print(f"[{n}/{len(order) * len(seeds)}] {record.run_id}: {record.status}, "
              f"test ROC AUC {record.score}", flush=True)  # fmt: skip
    return 0


def report(name: str) -> dict[str, Any]:
    """Each system's final runs on the dataset, beside FLAML's on the same seed."""
    found = dataset(name)
    about = found.load()
    records = [RunRecord.load(p) for p in sorted((found.root / "runs").glob("*/record.json"))]
    final = {(r.system, r.seed): r for r in records if r.status in ("scored", "failed")}
    reference = {seed: r for (s, seed), r in final.items() if s.startswith(f"{REFERENCE}.")}
    rows: list[dict[str, Any]] = []
    by_system: dict[str, list[RunRecord]] = {}
    for (system, seed), record in sorted(final.items()):
        other = reference.get(seed)
        difference = (
            round(record.score - other.score, 4)
            if other is not None and record.score is not None and other.score is not None
            and other is not record
            else None
        )  # fmt: skip
        dropped = list((record.auditor or {}).get("dropped") or [])
        rows.append({
            "system": system, "seed": seed, "status": record.status, "score": record.score,
            "estimate": record.estimate, "flaml": other.score if other else None,
            "difference": difference, "dropped": dropped,
            "flagged_kept": list(record.flagged_kept or []),
            "failure": record.failure, "run_id": record.run_id,
        })  # fmt: skip
        by_system.setdefault(system, []).append(record)
    summary = {
        system: {
            "runs": len(runs),
            "failed": sum(r.status == "failed" for r in runs),
            "mean_score": round(statistics.fmean(s), 4) if (s := [r.score for r in runs if r.score is not None]) else None,  # noqa: E501
        }
        for system, runs in by_system.items()
    }  # fmt: skip
    model = json.loads(found.model.read_text()) if found.model.is_file() else None
    result = {
        "dataset": about,
        "model": model,
        "summary": summary,
        "runs": rows,
        "note": "test ROC AUC on the sealed 25%, one submission a run; a failed run scores as a "
        "constant predictor (ADR 0009). These runs aren't the protocol's: compare them, don't "
        "publish them as the project's results.",
    }
    (found.folder / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def _shown(value: float | None) -> str:
    return "none" if value is None else f"{value:.4f}"


def markdown(result: dict[str, Any]) -> str:
    about, model = result["dataset"], result["model"] or {}
    lines = [
        f"{about['name']}: {about['rows']:,} rows, {about['columns']} columns, "
        f"{len(about['classes'])} classes, target {about['target']!r}; model "
        f"{model.get('name', 'not chosen yet')}",
        "",
        "| system | seed | status | test ROC AUC | estimate | FLAML | difference | dropped |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in result["runs"]:
        lines.append(
            f"| {r['system']} | {r['seed']} | {r['status']} | {_shown(r['score'])} | "
            f"{_shown(r['estimate'])} | {_shown(r['flaml'])} | "
            f"{'' if r['difference'] is None else f'{r["difference"]:+.4f}'} | "
            f"{', '.join(r['dropped']) or ''} |"
        )
    lines += ["", "The difference is the system's test ROC AUC minus FLAML's on the same seed."]
    later = [c["column"] for c in about.get("known_later", [])]
    if later:
        shown = ", ".join(later)
        lines.append(f"removed by you before the split, known only after the outcome: {shown}; "
                     "no system saw them. 'dropped' is the audit's")  # fmt: skip
    lines += [f"note: {n}" for n in about.get("notes", [])]
    return "\n".join(lines)
