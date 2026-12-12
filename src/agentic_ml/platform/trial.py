"""Run the project with another model: a trial.

The published systems run lfm3:1.7b, a small local model. A trial
runs the same v1 or v2, on the same sealed splits, with any model Ollama serves, and sets its
scores beside the published runs':

    agentic-ml trial-init NAME --model TAG      # records the model as Ollama serves it now
    agentic-ml trial-run NAME --system v1       # its dev runs; --role benchmark for the 20
    agentic-ml trial-report NAME                # its scores beside the published runs'

What a trial keeps apart, so no published number can change:
- **Its own folder,** `trials/NAME/`, outside `data/` and untracked: its model record, and a
  data root of its own with copies of the sealed splits it needs, its own vault ledger, audit
  log and runs.
- **Its own names:** its runs are recorded as `v1.trial-NAME` and `v2.trial-NAME`.
- **Its own model record:** every run checks that Ollama still serves the recorded version and
  digest, as the published runs check theirs, so a trial is reproducible too.

Nothing in v1's code changes. The swap is made in this process only, for the length of the
trial's runs, as v2.guard's and resume's are: v1's model record is read from the trial's file,
and the runs take the trial's names. A trial's benchmark runs skip the freeze's guard, which
holds the protocol's own benchmark runs to the frozen code: a trial isn't a protocol run, and it
says so in its name.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import statistics
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_ml.agents import ollama, systems
from agentic_ml.core.clock import utc_now
from agentic_ml.core.run_record import RunRecord
from agentic_ml.data import registry, split
from agentic_ml.harness import freeze, schedule, steps, versions
from agentic_ml.harness import leak_suite as v1_leak_suite
from agentic_ml.harness.runner import Harness, RunSpec
from agentic_ml.paths import REPO_ROOT, data_root
from agentic_ml.platform import providers
from agentic_ml.team import leak_suite as v2_leak_suite
from agentic_ml.team import plan as pair_plan
from agentic_ml.team import (
    run_stage,  # noqa: F401  registers v2's training stage with the runner
    stages,
)

MAX_OUTPUT = 8192  # tokens a reply may write, unless trial-init says otherwise
CONTEXT = 32768  # tokens, v1's, unless trial-init says otherwise
TRIALS = REPO_ROOT / "trials"  # untracked, and outside data/, which the data manifest reads
NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
SYSTEMS = ("v1", "v2")
# The published runs a trial's are set beside: v1.v14 took v1.v11's dev runs and v1.v13's
# benchmark runs; v2's are its own.
PUBLISHED = {
    ("v1", "dev"): "v1.v11",
    ("v1", "benchmark"): "v1.v13",
    ("v2", "dev"): "v2",
    ("v2", "benchmark"): "v2",
}


class TrialError(RuntimeError):
    """A trial that can't start: a bad name, no model record, a model Ollama doesn't serve, or
    splits not restored yet."""


@dataclass(frozen=True)
class Trial:
    name: str

    @property
    def folder(self) -> Path:
        return TRIALS / self.name

    @property
    def model(self) -> Path:
        return self.folder / "model.json"

    @property
    def root(self) -> Path:
        return self.folder / "root"

    def system(self, system: str) -> str:
        """The name a trial's runs of `system` are recorded under."""
        return f"{system}.trial-{self.name}"


def trial(name: str) -> Trial:
    if not NAME.fullmatch(name):
        raise TrialError(f"a trial's name is lowercase letters, digits and dashes: {name!r}")
    return Trial(name)


def init(
    name: str,
    model: str,
    context: int = 32768,
    fetch: Callable[[str, float], dict[str, Any]] = ollama.get,
    max_output: int | None = MAX_OUTPUT,
    server: str | None = None,
) -> dict[str, Any]:
    """Record the trial's model as Ollama serves it now: its version and the model's digest,
    which every run of the trial then checks. With `server`, the model is served by a local
    OpenAI-style server instead, which gives no digest."""
    found = trial(name)
    if found.model.exists():
        raise TrialError(f"{found.model} exists: a trial's model doesn't change; use a new name")
    record = model_record(model, context, fetch, max_output, server)
    found.folder.mkdir(parents=True, exist_ok=True)
    found.model.write_text(json.dumps(record, indent=2) + "\n")
    return record


def model_record(
    model: str,
    context: int = 32768,
    fetch: Callable[[str, float], dict[str, Any]] = ollama.get,
    max_output: int | None = MAX_OUTPUT,
    server: str | None = None,
) -> dict[str, Any]:
    """A model as its server serves it now, checked: Ollama's version and the model's digest,
    or, with `server`, a local OpenAI-style server that lists it."""
    if max_output is not None and max_output < 1:
        raise TrialError("--max-output is a number of tokens, 1 or more; 0 means no limit")
    if server is not None:
        try:
            url = providers.local_server(server)
            listed = providers.served_models(url, fetch)
        except providers.ProviderError as error:
            raise TrialError(str(error)) from None
        if model not in listed:
            raise TrialError(f"{url} doesn't list {model}: it lists {listed}")
        return {
            "rule": "docs/adr/0141",
            "name": model,
            "context": context,
            "provider": "openai",
            "server": url,
            "max_output": max_output,
            "ollama_version": None,
            "model_digest": None,
            "made": utc_now(),
        }
    try:
        serving = str(fetch(f"{ollama.HOST}/api/version", 10)["version"])
        tags = fetch(f"{ollama.HOST}/api/tags", 10)["models"]
    except OSError as error:
        raise TrialError(f"Ollama doesn't answer at {ollama.HOST}: {error}") from None
    digest = next((m.get("digest") for m in tags if m["name"] == model), None)
    if digest is None:
        raise TrialError(f"Ollama doesn't hold {model}: `ollama pull {model}` first")
    return {
        "rule": "docs/adr/0138",
        "name": model,
        "context": context,
        "ollama_version": serving,
        "model_digest": digest,
        "max_output": max_output,
        "made": utc_now(),
    }


@contextlib.contextmanager
def applied(found: Trial) -> Iterator[None]:
    """Inside the block, v1's model is the trial's, the runs take the trial's names, and the
    freeze's guard is the protocol's alone. Outside it, all three are as they were."""
    if not found.model.is_file():
        raise TrialError(
            f"no trial {found.name}: `agentic-ml trial-init {found.name} --model TAG` first"
        )
    before = systems.V1_MODEL, versions.versioned, freeze.require
    clients = systems.ModelSettings.model, ollama.check_served
    own = versions.versioned
    record = json.loads(found.model.read_text())

    def versioned(system: str) -> str:
        return found.system(system) if system in SYSTEMS else own(system)

    def require(*args: Any, **kwargs: Any) -> None:
        return None  # a trial's runs aren't the protocol's, and their names say so

    systems.V1_MODEL = found.model
    versions.versioned = versioned
    freeze.require = require
    systems.ModelSettings.model = client(record)  # type: ignore[method-assign,assignment]
    if record.get("provider") == "openai":
        ollama.check_served = lambda name, version, digest, **kw: providers.check_listed(
            name, record["server"]
        )
    try:
        yield
    finally:
        systems.V1_MODEL, versions.versioned, freeze.require = before
        systems.ModelSettings.model, ollama.check_served = clients  # type: ignore[method-assign]


def client(record: dict[str, Any]) -> Callable[[systems.ModelSettings, int], Any]:
    """`ModelSettings.model` for a trial's record: v1's own Ollama client when the record sets
    no limit (a trial made before the output limit), else the capped one or the OpenAI-style one."""
    own = systems.ModelSettings.model
    limit = record.get("max_output")

    def model(settings: systems.ModelSettings, keep_alive: int) -> Any:
        if record.get("provider") == "openai":
            return providers.OpenAIServer(
                settings.name,
                server=record["server"],
                context=settings.context,
                temperature=settings.temperature,
                max_output=limit,
            )
        if limit is None:
            return own(settings, keep_alive)
        return providers.CappedOllama(
            settings.name,
            max_output=limit,
            context=settings.context,
            think=settings.think,
            temperature=settings.temperature,
            keep_alive=keep_alive,
        )

    return model


def prepare(found: Trial, datasets: Sequence[int]) -> None:
    """Copies of the sealed files each dataset needs, in the trial's root, checked."""
    manifest = split.load_manifest()
    for did in datasets:
        for part in ("splits", "vault"):
            source = data_root() / part / str(did)
            if not source.is_dir():
                raise TrialError(
                    f"dataset {did}'s sealed files aren't here: run "
                    "`agentic-ml split` first, which restores them"
                )
            target = found.root / part / str(did)
            target.mkdir(parents=True, exist_ok=True)
            for path in source.iterdir():
                if path.is_file() and not (target / path.name).exists():
                    shutil.copy2(path, target / path.name)
        split.verify(manifest[did], found.root)


def plan(
    role: str, datasets: Sequence[int] | None, seeds: Sequence[int] | None
) -> list[tuple[int, int]]:
    """The trial's (dataset, seed) pairs: a role's datasets, or some of them, and its seeds."""
    drawn = sorted(d["did"] for d in registry.load_datasets(role))
    chosen = list(datasets) if datasets else drawn
    if not set(chosen) <= set(drawn):
        raise TrialError(f"not {role} datasets: {sorted(set(chosen) - set(drawn))}")
    used = list(seeds) if seeds else list(schedule.SEEDS)
    if not set(used) <= set(schedule.SEEDS):
        raise TrialError(f"seeds are the plan's {schedule.SEEDS}")
    return [(did, seed) for seed in used for did in chosen]


def run(
    name: str,
    system: str,
    role: str,
    datasets: Sequence[int] | None = None,
    seeds: Sequence[int] | None = None,
) -> int:
    """The trial's runs not yet final, one at a time, under the run lock; run it again to go
    on after a stop. `touch trials/NAME/root/PAUSE` stops it before its next run."""
    found = trial(name)
    if system not in SYSTEMS:
        raise TrialError(f"a trial runs {' or '.join(SYSTEMS)}")
    todo = plan(role, datasets, seeds)
    systems.memory_mode()  # the memory test's decision, which every agent run needs
    prepare(found, sorted({did for did, _ in todo}))
    with applied(found):
        steps.served_as_recorded()  # Ollama, and the trial's model as its record names it
        harness = Harness(found.root)
        with harness.locked():
            for n, (did, seed) in enumerate(todo, 1):
                spec = RunSpec(system, did, seed)
                if harness.is_done(spec):
                    continue
                if steps.paused(harness):
                    return steps.PAUSED
                record = harness.run(spec, role)
                print(
                    f"[{n}/{len(todo)}] {record.run_id}: {record.status}, "
                    f"test ROC AUC {record.score}",
                    flush=True,
                )
    return 0


SUITES = ("dev", "benchmark")
# The published leak suites a trial's are set beside: v1's dev suite was last run on v1.v8, the
# last version whose audit changed; its benchmark suite and v2's are criterion 2's.
PUBLISHED_LEAKS = {
    ("v1", "dev"): ("registry/leak-suite.json", "v1.v8"),
    ("v1", "benchmark"): ("registry/leak-suite-benchmark.json", "v1.v13"),
    ("v2", "benchmark"): ("registry/leak-suite-v2-benchmark.json", "v2"),
}


def leaks_file(found: Trial, system: str, suite: str) -> Path:
    return found.folder / f"leak-suite-{system}-{suite}.json"


@contextlib.contextmanager
def _data_root(root: Path) -> Iterator[None]:
    """The data root is the trial's for the block: the suites read `data_root()` themselves."""
    before = os.environ.get("AGENTIC_ML_DATA")
    os.environ["AGENTIC_ML_DATA"] = str(root)
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("AGENTIC_ML_DATA", None)
        else:
            os.environ["AGENTIC_ML_DATA"] = before


def leaks(name: str, system: str, suite: str = "dev") -> int:
    """The leak suite (criterion 2) with the trial's model, in the trial's root: the
    same 5 kinds of leak and decoy on each dataset as the published suites. Its result goes to
    `trials/NAME/leak-suite-SYSTEM-SUITE.json`, never to the registry. Resumable."""
    found = trial(name)
    if system not in SYSTEMS:
        raise TrialError(f"a trial runs {' or '.join(SYSTEMS)}")
    if suite not in SUITES:
        raise TrialError(f"the suites are {', '.join(SUITES)}")
    systems.memory_mode()
    prepare(found, sorted(d["did"] for d in registry.load_datasets(suite)))
    out = leaks_file(found, system, suite)
    with applied(found), _data_root(found.root):
        steps.served_as_recorded()
        if system == "v1":
            # the suite holds its own reference to the naming, and writes the registry's file
            kept = v1_leak_suite.LEAK_SUITES, v1_leak_suite.versioned
            v1_leak_suite.LEAK_SUITES = {**kept[0], suite: out}
            v1_leak_suite.versioned = versions.versioned  # the trial's, inside applied()
            try:
                return v1_leak_suite.run_suite(suite, ["v1"])
            finally:
                v1_leak_suite.LEAK_SUITES, v1_leak_suite.versioned = kept
        before = v2_leak_suite.V2_LEAK_SUITES
        v2_leak_suite.V2_LEAK_SUITES = {**before, suite: out}
        try:
            return v2_leak_suite.run_suite(suite)
        finally:
            v2_leak_suite.V2_LEAK_SUITES = before


# The pair rehearsal a trial's is set beside: v1.v13's and v2's halves of the calibration's 18
# pairs at level 0.5 and wording 0, the published one.
PAIR_LEVEL, PAIR_WORDING = 0.5, 0
PUBLISHED_PAIRS = "rehearsal-1-pairs-v1.v13"


def pairs_file(found: Trial) -> Path:
    return found.folder / "pairs.json"


def pairs(
    name: str, datasets: Sequence[int] | None = None, seeds: Sequence[int] | None = None
) -> int:
    """The pair test's rehearsal with the trial's model: v1's and v2's halves of
    the calibration's pairs on the dev hosts, level 0.5, wording 0, in the trial's root. Its
    result goes to `trials/NAME/pairs.json`. No benchmark pair: those are the protocol's.
    Resumable; `touch trials/NAME/root/PAUSE` stops it before its next case."""
    found = trial(name)
    hosts = stages.hosts_of("dev")
    chosen = list(datasets) if datasets else hosts
    if not set(chosen) <= set(hosts):
        raise TrialError(
            f"the pairs' dev hosts are {hosts}: not {sorted(set(chosen) - set(hosts))}"
        )
    used = list(seeds) if seeds else list(pair_plan.CALIBRATION_SEEDS)
    if not set(used) <= set(pair_plan.CALIBRATION_SEEDS):
        raise TrialError(f"the pairs' seeds are {pair_plan.CALIBRATION_SEEDS}")
    planned = [
        c
        for c in pair_plan.calibration(hosts, PAIR_LEVEL, PAIR_WORDING)
        if c.did in chosen and c.seed in used
    ]
    systems.memory_mode()
    prepare(found, sorted(chosen))
    folder = found.root / "pairs" / "rehearsal"
    with applied(found), _data_root(found.root):
        steps.served_as_recorded()
        harness = Harness(found.root)
        with harness.locked():
            if not stages.run_pairs(harness, planned, folder, found.root):
                return steps.PAUSED
    done = list(stages.summaries(folder).values())
    mine = [c for c in done if (c["dataset"], c["seed"]) in {(p.did, p.seed) for p in planned}]
    if len(mine) != len(planned):
        print(f"{len(mine)} of {len(planned)} cases: run it again")
        return 1
    result = {
        "rule": "docs/adr/0143",
        "level": PAIR_LEVEL,
        "wording": PAIR_WORDING,
        "datasets": sorted(chosen),
        "seeds": used,
        "cases": len(mine),
        **stages.report(mine),
    }
    pairs_file(found).write_text(json.dumps(result, indent=2, default=str) + "\n")
    for system, rates in result["systems"].items():
        print(f"{system}: {rates.get('pairs')} pairs, handled {rates.get('handled')}, "
              f"before {rates.get('before')}, after {rates.get('after')}")  # fmt: skip
    return 0


def _published_pairs() -> dict[str, Any] | None:
    path = REPO_ROOT / "registry" / "pair-rehearsals.json"
    if not path.is_file():
        return None
    found = json.loads(path.read_text())["measurements"]
    entry = next((e for e in found if e["id"] == PUBLISHED_PAIRS), None)
    return entry["systems"] if entry else None


V2_DEV_LEAKS = "freeze-2-leak-suite-v2"  # v2's dev suite, run as its freeze check


def _published_leaks(system: str, suite: str) -> tuple[dict[str, Any] | None, str | None]:
    """The published leak suite's counts for a system and suite, and whose they are."""
    if (system, suite) == ("v2", "dev"):
        checks = json.loads((REPO_ROOT / "registry" / "freeze-checks.json").read_text())
        found = next((m for m in checks["measurements"] if m["id"] == V2_DEV_LEAKS), None)
        if found is None:
            return None, None
        counts = found["result"]["counts"]
        keys = ("leaks", "caught", "decoys", "false_alarms", "meets")
        return {k: counts.get(k) for k in keys}, "v2"
    published_file, name = PUBLISHED_LEAKS.get((system, suite), (None, None))
    if published_file is None:
        return None, None
    return _leak_counts(REPO_ROOT / published_file, name), name


def _leak_counts(path: Path, key: str | None) -> dict[str, Any] | None:
    """A leak suite's counts from its file: v1's under its system's name, v2's under result."""
    if not path.is_file():
        return None
    found = json.loads(path.read_text())
    counts = found["result"] if "result" in found else found["systems"].get(key or found["v1"])
    keys = ("leaks", "caught", "decoys", "false_alarms", "meets")
    return {k: counts.get(k) for k in keys} if counts else None


def _final(records: list[RunRecord], name: str) -> dict[tuple[int, int], RunRecord]:
    """A system's final run per (dataset, seed): its scored or failed attempt."""
    return {
        (r.dataset_id, r.seed): r
        for r in records
        if r.system == name and r.status in ("scored", "failed")
    }


def _score(record: RunRecord) -> float | None:
    return record.score


def report(name: str, published_runs: Path | None = None) -> dict[str, Any]:
    """The trial's final runs beside the published runs of the same system, dataset and seed."""
    found = trial(name)
    mine = [RunRecord.load(p) for p in sorted((found.root / "runs").glob("*/record.json"))]
    theirs = [
        RunRecord.load(p)
        for p in sorted((published_runs or data_root() / "runs").glob("*/record.json"))
    ]
    rows, summary = [], {}
    for system in SYSTEMS:
        for role in ("dev", "benchmark"):
            dids = {d["did"] for d in registry.load_datasets(role)}
            ours = {k: r for k, r in _final(mine, found.system(system)).items() if k[0] in dids}
            if not ours:
                continue
            published = _final(theirs, PUBLISHED[(system, role)])
            pairs = []
            for (did, seed), record in sorted(ours.items()):
                other = published.get((did, seed))
                rows.append(
                    {
                        "system": system,
                        "role": role,
                        "dataset": did,
                        "seed": seed,
                        "trial": _score(record),
                        "trial_status": record.status,
                        "published": other.score if other else None,
                        "published_run": other.run_id if other else None,
                    }
                )
                if other is not None and record.score is not None and other.score is not None:
                    pairs.append(record.score - other.score)
            summary[f"{system} {role}"] = {
                "runs": len(ours),
                "failed": sum(r.status == "failed" for r in ours.values()),
                "paired": len(pairs),
                "mean_difference": round(statistics.fmean(pairs), 4) if pairs else None,
                "better": sum(d > 0 for d in pairs),
                "worse": sum(d < 0 for d in pairs),
            }
    leak_rows = []
    for system in SYSTEMS:
        for suite in SUITES:
            mine_leaks = _leak_counts(leaks_file(found, system, suite), None)
            if mine_leaks is None:
                continue
            theirs_leaks, published_name = _published_leaks(system, suite)
            leak_rows.append(
                {
                    "system": system,
                    "suite": suite,
                    "trial": mine_leaks,
                    "published": theirs_leaks,
                    "published_system": published_name,
                }
            )
    pair_rows = []
    if pairs_file(found).is_file():
        mine_pairs = json.loads(pairs_file(found).read_text())
        theirs_pairs = _published_pairs() or {}
        for system in SYSTEMS:
            pair_rows.append(
                {
                    "system": system,
                    "trial": _pair_rates(mine_pairs["systems"].get(system)),
                    "published": _pair_rates(theirs_pairs.get(system)),
                    "published_rehearsal": PUBLISHED_PAIRS,
                    "datasets": mine_pairs["datasets"],
                    "seeds": mine_pairs["seeds"],
                }
            )
    model = json.loads(found.model.read_text()) if found.model.is_file() else None
    result = {
        "trial": name,
        "model": model,
        "summary": summary,
        "runs": rows,
        "leaks": leak_rows,
        "pairs": pair_rows,
        "note": "test ROC AUC; a failed run scores as a constant predictor (ADR 0009). "
        "A trial isn't a protocol run: compare it, don't publish it as one.",
    }
    if found.folder.is_dir():
        (found.folder / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def _pair_rates(rates: dict[str, Any] | None) -> dict[str, Any] | None:
    if not rates:
        return None
    return {k: rates.get(k) for k in ("pairs", "handled", "before", "after")}


def _rate(value: Any) -> str:
    return "none" if value is None else f"{value:.0%}"


def _shown(score: float | None) -> str:
    return "none" if score is None else f"{score:.4f}"


def markdown(result: dict[str, Any]) -> str:
    """The report as a short table, for the terminal."""
    model = result["model"] or {}
    served = (
        f"server {model.get('server')}"
        if model.get("provider") == "openai"
        else f"Ollama {model.get('ollama_version')}"
    )
    limit = model.get("max_output")
    lines = [
        f"trial {result['trial']}: {model.get('name')} ({served}; "
        + (f"at most {limit} tokens a reply)" if limit else "no output limit)"),
        "",
        "| system, role | runs | failed | paired | mean difference | better | worse |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, s in result["summary"].items():
        lines.append(
            f"| {key} | {s['runs']} | {s['failed']} | {s['paired']} | "
            f"{s['mean_difference']} | {s['better']} | {s['worse']} |"
        )
    lines += ["", "| system | role | dataset | seed | trial | published |", "| --- " * 6 + "|"]
    for r in result["runs"]:
        lines.append(
            f"| {r['system']} | {r['role']} | {r['dataset']} | {r['seed']} | "
            f"{_shown(r['trial'])} | {_shown(r['published'])} |"
        )
    lines += ["", "The difference is the trial's test ROC AUC minus the published run's."]
    for r in result.get("leaks", []):
        mine, theirs = r["trial"], r["published"]
        said = (
            f"{theirs['caught']}/{theirs['leaks']} caught, {theirs['false_alarms']} false "
            f"alarms, by {r['published_system']}"
            if theirs
            else "none published"
        )
        lines.append(
            f"leak suite, {r['system']} {r['suite']}: {mine['caught']}/{mine['leaks']} "
            f"caught, {mine['false_alarms']} false alarms; published: {said}"
        )
    for r in result.get("pairs", []):
        mine, theirs = r["trial"] or {}, r["published"] or {}
        lines.append(
            f"pairs, {r['system']} (dev hosts {r['datasets']}, seeds {r['seeds']}): "
            f"{mine.get('pairs')} pairs, handled {_rate(mine.get('handled'))} (before "
            f"{_rate(mine.get('before'))}, after {_rate(mine.get('after'))}); published, "
            f"all 18: handled {_rate(theirs.get('handled'))} (before "
            f"{_rate(theirs.get('before'))}, after {_rate(theirs.get('after'))})"
        )
    return "\n".join(lines)
