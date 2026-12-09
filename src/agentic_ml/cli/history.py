"""The pilot's one-off measurements, kept as they ran, since the published records cite their
outputs: the summary, the memory probe, the agent checks and the model's pick,
the Ollama probe, the memory mode, the pair-test case, the work checks and FLAML under load.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import statistics
import urllib.request
from pathlib import Path
from typing import Any

from agentic_ml.agents import loop, ollama
from agentic_ml.agents.calls import Timed
from agentic_ml.agents.model import Served, ToolSpec
from agentic_ml.agents.systems import (
    MemoryMode,
    ModelSettings,
    agent,
    memory_mode,
)
from agentic_ml.data import registry, split
from agentic_ml.evaluation import (
    case_time,
    ceiling,
    model_pick,
)
from agentic_ml.evaluation.outcomes import outcomes
from agentic_ml.harness import (
    agents,
    cases,
    host,
    measure,
    steps,
)
from agentic_ml.harness.replay import timeless
from agentic_ml.harness.runner import (
    CUTOFF_SECONDS,
    STARTUP_GRACE_SECONDS,
    TOOL_JOBS,
    Harness,
)
from agentic_ml.harness.versions import (
    versioned,
)
from agentic_ml.paths import (
    FLAML_REPEATS,
    MEMORY_MODE,
    MEMORY_PROBE,
    MODEL_PICK,
    OLLAMA_PROBE,
    PHASE2_CASES,
    WORK_CHECKS,
    data_root,
)
from agentic_ml.sandbox import docker
from agentic_ml.tools import mcp
from agentic_ml.tools.toolbox import CONFIGURATIONS

# The work-budget test: electricity, seed 0, and the
# median of the trials FLAML completed in its three 15-minute dev runs there (173, 193, 205).
WORK_TEST = (151, 0, 193)


# How much FLAML's results move with load: the largest and
# the smallest dev set, seed 0, three runs each. Over this spread of test scores, a record
# decides how FLAML runs before its dev runs are repeated.
FLAML_REPEAT_DATASETS = (151, 31)


FLAML_REPEATS_EACH = 3


FLAML_SPREAD = 0.002


# Unloading or paging the model is decided on one dev run each way, with a 4B
# candidate, before the checks
MEMORY_TEST = (151, 0)


MEMORY_TEST_MODEL = "qwen3.5:4b"


PROBE_LEARNERS = {
    "flaml": ("lgbm", "xgboost", "xgb_limitdepth", "rf", "extra_tree", "sgd", "lrl1"),
    "tools": ("lgbm", "xgboost", "random_forest", "extra_trees", "logreg"),  # core.learners
}


PROBE_DATASETS = (4538, 151, 1461)  # widest caches, widest cache of the large sets, most columns


PROBE_LIMIT_MB = 2765  # 90% of the 3 GB cap


PROBE_BUDGET = 840  # each probe's time: the memory probe still measures by time


MIN_CHECK_SECONDS = 60  # with less of its allowance left, a candidate gets no more checks


def cmd_summary(args: argparse.Namespace) -> int:
    names = {d["did"]: d["name"] for d in registry.load_datasets()}
    records = Harness(data_root()).records()
    by_id = {r.run_id: r for r in records}
    results = outcomes(records)
    print(f"{'dataset':<22}{'system':<8}{'seed':>5}{'estimate':>10}{'test':>8}{'gap':>8}"
          f"{'train s':>9}{'peak MB':>9}  failure")  # fmt: skip
    for o in sorted(results, key=lambda o: (names[o.dataset_id], o.system, o.seed)):
        r = by_id[o.run_id]
        estimate = "-" if o.estimate is None else f"{o.estimate:.4f}"
        gap = "-" if o.gap is None else f"{o.gap:+.4f}"
        peak = "-" if r.peak_memory_mb is None else f"{r.peak_memory_mb:.0f}"
        print(f"{names[o.dataset_id][:21]:<22}{o.system:<8}{o.seed:>5}{estimate:>10}"
              f"{o.score:>8.4f}{gap:>8}{r.train_seconds or 0:>9.1f}{peak:>9}"
              f"  {o.failure or ''}")  # fmt: skip
    print("\nper system: mean test ROC AUC, mean gap (signed, absolute), runs, failed")
    print("(a failed run scores 0.5; only runs that locked an estimate have a gap)")
    for system in sorted({o.system for o in results}):
        mine = [o for o in results if o.system == system]
        gaps = [o.gap for o in mine if o.gap is not None]
        print(f"  {system:<8}{statistics.mean(o.score for o in mine):.4f}  "
              f"{statistics.mean(gaps):+.4f}  {statistics.mean(abs(g) for g in gaps):.4f}  "
              f"{len(mine)}  {sum(o.failure is not None for o in mine)}")  # fmt: skip
    reruns = [r for r in records if r.status == "harness_failed"]
    print("\nreruns, by system (only the harness's own failures repeat a run)")
    for system in sorted({o.system for o in results}):
        print(f"  {system:<8}{sum(r.system == system for r in reruns)}")
    for r in reruns:
        print(f"  {r.run_id}: {r.error}")
    for r in records:
        if r.status in ("started", "estimate_locked"):
            print(f"unfinished (running now, or closed at the next start): {r.run_id}")
    return 0


def cmd_memory_probe(args: argparse.Namespace) -> int:
    """Each learner's largest configuration, FLAML's and the tools', on training splits only,
    under 3 GB."""
    root = data_root()
    with Harness(root).locked():  # no timed run may share the laptop with it
        return _memory_probe(root, args)


def _memory_probe(root: Path, args: argparse.Namespace) -> int:
    names = {d["did"]: d["name"] for d in registry.load_datasets()}
    results = []
    probes = [(family, learner) for family in args.families for learner in PROBE_LEARNERS[family]]
    for did in args.datasets:
        for family, learner in probes:
            out = root / "memory-probe" / f"{did}-{family}-{learner}"
            out.mkdir(parents=True, exist_ok=True)
            command = [
                "python", "-m", "agentic_ml.sandbox.jobs.memory_probe", "--family", family,
                "--learner", learner, "--budget-seconds", str(args.budget),
                "--threads", str(docker.THREADS),
            ]  # fmt: skip
            done = docker.run(
                command,
                mounts=[
                    docker.Mount(split.split_paths(did, root).train, "/data/train.parquet"),
                    docker.Mount(out, "/out", writable=True),
                ],
                timeout_seconds=args.budget + 300,
            )
            row: dict[str, object] = {
                "dataset": names[did], "did": did, "family": family, "learner": learner,
            }  # fmt: skip
            if done.ok:
                report = json.loads((out / "probe.json").read_text())
                row.update(report, passed=report["peak_memory_mb"] <= PROBE_LIMIT_MB)
            else:
                row.update(oom_killed=done.oom_killed, timed_out=done.timed_out, passed=False)
            results.append(row)
            peak = row.get("peak_memory_mb", "killed" if done.oom_killed else "failed")
            print(f"{names[did][:24]:<25}{family:<7}{learner:<16}{peak}", flush=True)
    payload = {
        "rule": "docs/adr/0016-memory-caps.md",
        "limit_mb": PROBE_LIMIT_MB,
        "image_id": Harness(root).image_id,
        "probes": results,
    }
    MEMORY_PROBE.write_text(json.dumps(payload, indent=2) + "\n")
    failed = [r for r in results if not r["passed"]]
    print(f"{len(results) - len(failed)} of {len(results)} probes under {PROBE_LIMIT_MB} MB")
    return 1 if failed else 0


def cmd_agent_check(args: argparse.Namespace) -> int:
    """An agent on a dev training split, never scored: its tool use, its time and the load
    beside it, under the work budget. No test file is touched."""
    if args.dataset not in {d["did"] for d in registry.load_datasets("dev")}:
        print("checks run on dev datasets only")
        return 1
    settings = ModelSettings(
        args.model, context=args.context, think=args.think, temperature=args.temperature
    )
    root = data_root()
    with Harness(root).locked():  # nothing else runs beside it
        summary = _agent_check(
            root, settings, args.dataset, args.seed, args.role, memory=args.memory
        )
    print(json.dumps(summary, indent=2))
    return 0 if summary["ended"] == "finished" else 1


def _agent_check(
    root: Path,
    settings: ModelSettings,
    did: int,
    seed: int,
    role: str,
    *,
    scorer: Harness | None = None,  # given, the check is scored on its test split like a run
    memory: MemoryMode = "unload",
    cutoff_seconds: int = agents.CUTOFF_SECONDS,
    model: Served | None = None,  # the memory test's timed replay
    stem: str | None = None,
    second_try: bool = False,  # an earlier try stopped for the harness, so this one counts
) -> dict[str, Any]:
    stem = stem or f"agent-{settings.name.replace(':', '-')}-{did}-s{seed}"
    out = root / "checks" / f"{stem}-{dt.datetime.now():%Y%m%d-%H%M%S}"
    split.verify(split.load_manifest()[did], root)
    (out / "train").mkdir(parents=True)
    ollama.unload_all()  # the check starts with no model in memory
    load, swapped = host.load(), host.swapouts()
    print(f"{dt.datetime.now():%H:%M:%S} {out.name} running", flush=True)
    stage = agents.train(
        settings,
        role,
        train_split=split.split_paths(did, root).train,
        out=out / "train",
        agent_dir=out / "agent",
        seed=seed,
        grace_seconds=STARTUP_GRACE_SECONDS,
        memory=memory,
        model=model,
        cutoff_seconds=cutoff_seconds,
    )
    after = host.swapouts()
    o, result = stage.outcome, stage.result
    estimate = out / "train" / "estimate.json"
    summary: dict[str, Any] = {
        "check_id": out.name,
        "model": dataclasses.asdict(settings),
        "server": measure.server(),
        "dataset": did,
        "seed": seed,
        "work": {"configurations": CONFIGURATIONS, "model_calls": loop.MODEL_CALLS},
        "check_rules": model_pick.CHECK_RULES,
        "cutoff_seconds": cutoff_seconds,
        "memory_mode": memory,
        "ended": o.ended,
        "harness_stop": stage.harness_stop,
        "estimate": json.loads(estimate.read_text())["estimate"] if estimate.exists() else None,
        "wall_seconds": round(result.seconds, 1),
        "model_seconds": round(o.model_seconds, 1),
        "model_calls": o.model_calls,
        "tool_calls": o.tool_calls,
        "refused_calls": o.refused_calls,
        "unreadable_calls": o.unreadable_calls,
        "model_reloads": o.model_reloads,
        "unloads": o.unloads,
        "reload_seconds": round(o.reload_seconds, 1),
        "max_prompt_tokens": o.max_prompt_tokens,
        "cut_results": o.cut_results,
        **stage.served_by,  # Ollama's version and the model's digest
        "load_seconds": round(stage.load_seconds, 1),
        "swapouts": None if swapped is None or after is None else after - swapped,
        "load": load,
        "container_ok": result.ok,
    }  # fmt: skip
    # Docker's failure runs again, and so does a first model-server failure.
    # A check stopped at its cutoff is too slow, and counts.
    server_failed = o.ended.startswith("model server")
    summary["harness_failed"] = not result.started or (server_failed and not second_try)
    if scorer is not None:
        # The estimate is already in the training container's file, so the test can't move it.
        summary["test_roc_auc"], summary["scoring"] = None, "no estimate"
        if result.ok and summary["estimate"] is not None:
            scoring = scorer.score(
                out.name, did, out / "train" / "model.joblib", out / "score", lambda step: None
            )
            summary["test_roc_auc"] = scoring.score
            summary["harness_failed"] = not scoring.result.started or scoring.result.timed_out
            summary["scoring"] = (
                "scored" if scoring.score is not None
                else scoring.failure[1] if scoring.failure
                else "Docker never started the scoring container"
            )  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _check_summaries(root: Path) -> list[tuple[Path, dict[str, Any]]]:
    """The checks made under the model-picking rule's settings, oldest first. A check that
    stopped for the harness is left out, so it runs again."""
    return [(f, s) for f, s in steps.check_tries(root) if not s.get("harness_failed")]


def cmd_model_checks(args: argparse.Namespace) -> int:
    """An agent check for every candidate, on the rule's three dev datasets, in the rule's order
    (model_pick.check_order), each scored on its test split through the vault. A model whose checks
    use up the time limit's allowance is too slow, and runs no more.
    Each check unloads or pages the model as the
    memory test decided. Resumable."""
    root = data_root()
    harness = Harness(root)
    with harness.locked():
        for name, did in model_pick.check_order():
            checks = [model_pick.Check.from_summary(s) for _, s in _check_summaries(root)]
            if (name, did) in {(c.model, c.dataset) for c in checks}:
                continue
            left = model_pick.allowance_left(checks, name)
            if left < MIN_CHECK_SECONDS:
                print(f"{name:<20}{did:>6}  skipped: too slow for the time limit", flush=True)
                continue
            if steps.paused(harness):
                return steps.PAUSED
            tries = [s for _, s in steps.check_tries(root) if (s["model"]["name"], s["dataset"])
                     == (name, did)]  # fmt: skip
            summary = _agent_check(
                root, ModelSettings(name), did, model_pick.CHECK_SEED, "v1", scorer=harness,
                memory=memory_mode(), cutoff_seconds=int(min(agents.CUTOFF_SECONDS, left)),
                second_try=any(t.get("harness_stop") for t in tries),
            )  # fmt: skip
            print(f"{name:<20}{did:>6}  {summary['ended']}  test {summary['test_roc_auc']}  "
                  f"{summary['wall_seconds']:.0f} s  refused {summary['refused_calls']}",
                  flush=True)  # fmt: skip
    return 0


def cmd_pick_model(args: argparse.Namespace) -> int:
    """Apply the committed rule to the checks, and write the pick (0050).
    Exits with 3 if no candidate is fast enough."""
    root = data_root()
    latest: dict[tuple[str, int], tuple[Path, dict[str, Any]]] = {}
    for folder, summary in _check_summaries(root):
        latest[(summary["model"]["name"], summary["dataset"])] = (folder, summary)
    checks = [model_pick.Check.from_summary(s) for _, s in latest.values()]
    slow = [m for m in model_pick.CANDIDATES if model_pick.too_slow(checks, m)]
    unchecked = [m for m in model_pick.CANDIDATES if m not in slow
                 and any((m, d) not in latest for d in model_pick.CHECK_DATASETS)]  # fmt: skip
    if unchecked:
        print(f"no full set of checks yet for {unchecked}: run model-checks first")
        return 1
    with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=10) as response:
        tags = json.loads(response.read())["models"]
    ranking = model_pick.rank(checks, {m["name"]: m["size"] for m in tags})
    picked = ranking[0]["model"] if ranking else None
    payload = {
        "rule": ["docs/adr/0032-picking-the-model.md", "docs/adr/0033-picking-by-test-score.md",
                 "docs/adr/0050-schedule-around-the-clock.md",
                 "docs/adr/0051-what-the-work-budget-retires.md",
                 "docs/adr/0056-the-batch-restarts.md",
                 "docs/adr/0057-reinstating-the-9b-model.md"],
        "time_limit_seconds": model_pick.TIME_LIMIT_SECONDS,
        "too_slow": slow,
        "ranking": ranking,
        "picked": picked,
        "context": ModelSettings.context,
        # what runs check their own against
        "model_digest": next((m["digest"] for m in tags if m["name"] == picked), None),
        "ollama_version": ollama.version(),
        "too_few_finished": picked is not None
        and ranking[0]["finished"] < model_pick.MIN_FINISHED,
    }  # fmt: skip
    MODEL_PICK.write_text(json.dumps(payload, indent=2) + "\n")
    for row in ranking:
        print(row)
    if slow:
        print(f"too slow for the time limit: {', '.join(slow)}")
    if picked is None:
        print("no candidate is fast enough: the pilot waits for a decision")
        return 3
    print(f"picked {picked}")
    if payload["too_few_finished"]:
        print(f"it finished fewer than {model_pick.MIN_FINISHED} of 3 checks: ask before the pilot")
    return 0


def cmd_ollama_probe(args: argparse.Namespace) -> int:
    """The same request sent to Ollama twice, the model loaded fresh each time: whether the
    replies match. The request is the longest prompt of the
    picked model's checks."""
    settings = agent("v1").model
    steps.served_as_recorded()
    root = data_root()
    tried = [(f, s) for f, s in _check_summaries(root) if s["model"]["name"] == settings.name]
    if not tried:
        print(f"no checks of {settings.name} to take a request from")
        return 1
    folder = max(tried, key=lambda fs: fs[1]["max_prompt_tokens"])[0]
    transcript = json.loads((folder / "agent" / "transcript.json").read_text())
    messages = transcript[: max(i for i, m in enumerate(transcript) if m["role"] == "assistant")]
    specs: list[ToolSpec] = [{"name": t["name"], "description": t["description"],
                              "parameters": t["inputSchema"]} for t in mcp.tool_list()]  # fmt: skip
    replies = []
    with Harness(root).locked():
        for _ in range(2):
            ollama.unload_all()
            model = settings.model(keep_alive=ollama.LOAD_SECONDS)
            model.load()
            replies.append(
                model.reply(messages, specs, model_pick.CHECK_SEED, agents.CUTOFF_SECONDS)
            )
            model.unload()
    shown = [{"text": r.text, "tool_calls": [dataclasses.asdict(c) for c in r.tool_calls]}
             for r in replies]  # fmt: skip
    entry = {
        "model": settings.name,
        **model.served_by(),
        "request_from": folder.name,
        "messages": len(messages),
        "input_tokens": [r.input_tokens for r in replies],
        "same": shown[0] == shown[1],
        "replies": shown,
        "measured": dt.datetime.now().isoformat(timespec="seconds"),
    }
    measure.save(OLLAMA_PROBE, entry, note="docs/adr/0046-repeat-under-load.md")
    print(f"the same request twice to {settings.name}: replies "
          f"{'match' if entry['same'] else 'differ'}")  # fmt: skip
    return 0


def cmd_memory_mode(args: argparse.Namespace) -> int:
    """Unloading the model while the tools train, or letting macOS page it out: one dev run each
    way, back to back, and the faster is kept.
    It runs before the checks, on a 4B candidate. The
    second run follows the first's replies while the model still does the same work, so both
    runs do the same work. Writes registry/memory-mode.json, which the checks and runs read.

    A run that stops for the harness runs once more. Without a result, nothing is written, and
    nothing that needs the mode runs: no mode is assumed."""
    settings = ModelSettings(args.model)
    root = data_root()
    with Harness(root).locked():
        unload = _memory_run(root, settings, "unload")
        if steps.stopped(unload):
            return _no_memory_mode(f"the unloading run stopped twice: {unload['ended']}")
        page = _memory_run(root, settings, "page", unload["check_id"])
        if steps.stopped(page):
            return _no_memory_mode(f"the paging run stopped twice: {page['ended']}")
    runs = {"unload": unload, "page": page}
    if (page["ended"], page["model_calls"]) != (unload["ended"], unload["model_calls"]):
        return _no_memory_mode(
            f"the paging run didn't follow the unloading run: {page['model_calls']} model calls, "
            f"{page['ended']}, against {unload['model_calls']}, {unload['ended']}"
        )
    mode = min(runs, key=lambda m: runs[m]["wall_seconds"])
    keys = ("check_id", "ended", "wall_seconds", "model_seconds", "model_calls", "unloads",
            "reload_seconds", "swapouts", "load")  # fmt: skip
    payload = {
        "rule": [
            "docs/adr/0047-model-unloaded-during-training.md",
            "docs/adr/0053-unload-only-before-a-fit.md",
            "docs/adr/0056-the-batch-restarts.md",
            "docs/adr/0058-unreadable-calls-and-the-memory-test.md",
        ],
        "model": settings.name,
        "mode": mode,
        "runs": {m: {k: r.get(k) for k in keys} for m, r in runs.items()},
        "decided": dt.datetime.now().isoformat(timespec="seconds"),
    }
    MEMORY_MODE.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"unload {unload['wall_seconds']:.0f} s, page {page['wall_seconds']:.0f} s: {mode}")
    return 0


def _memory_run(
    root: Path, settings: ModelSettings, memory: MemoryMode, recorded: str | None = None
) -> dict[str, Any]:
    """One of the memory test's runs, run once more if it stops for the harness.
    The paging run follows the unloading run's replies, from its call log."""
    did, seed = MEMORY_TEST
    for second_try in (False, True):
        model = None
        if recorded is not None:
            log = root / "checks" / recorded / "agent" / "calls.jsonl"
            model = Timed(settings.model(agents.CUTOFF_SECONDS + agents.KEEP_ALIVE_MARGIN), log)
        summary = _agent_check(
            root, settings, did, seed, "v1", memory=memory, model=model,
            stem=f"memory-{memory}-{did}-s{seed}", second_try=second_try,
        )  # fmt: skip
        if not steps.stopped(summary):
            break
    return summary


def _no_memory_mode(why: str) -> int:
    print(f"no memory mode: {why}")  # the last line, which the batch shows as the reason
    return 1


def cmd_phase2_case(args: argparse.Namespace) -> int:
    """One pair-test case, for the pilot's timing: v1 on a
    planted copy of a dev training split, until it commits its feature set. Nothing is scored,
    and no test file is touched. With the gate runs' times to commit, it says whether a case is
    too slow."""
    system = agent("v1")
    hosts = {d["did"] for d in registry.load_datasets("dev")} - ceiling.excluded("dev")
    if args.dataset not in hosts:
        print(f"cases go in the dev datasets outside the ceiling (ADR 0015): {sorted(hosts)}")
        return 1
    steps.served_as_recorded()
    root = data_root()
    split.verify(split.load_manifest()[args.dataset], root)
    now = dt.datetime.now()
    out = root / "cases" / f"case-{args.dataset}-{args.half}-s{args.seed}-{now:%Y%m%d-%H%M%S}"
    harness = Harness(root)
    with harness.locked():
        ollama.unload_all()
        summary = cases.run_case(
            system.model, system.role, did=args.dataset, half=args.half, seed=args.seed,
            root=root, out=out, memory=memory_mode(),
        )  # fmt: skip
    gate = [r for r in harness.records() if r.system == versioned("v1")
            and r.status in ("scored", "failed")
            and r.dataset_id in case_time.PILOT_DATASETS]  # fmt: skip
    runs = [(cases.seconds_to_commit(root / "runs" / r.run_id / "train" / "trace.jsonl"),
             r.train_seconds or 0.0) for r in gate]  # fmt: skip
    summary["measured"] = now.isoformat(timespec="seconds")
    summary["gate_runs"] = [r.run_id for r in gate]
    summary["case_time"] = verdict = case_time.estimate(summary, runs)
    measure.save(PHASE2_CASES, summary, note="docs/adr/0038-phase-2-case-time.md")
    print(json.dumps(summary, indent=2))
    print(f"mean case time {verdict['mean_case_seconds']:.0f} s from {len(runs) + 1} cases, "
          f"limit {verdict['limit_seconds']:.0f} s: " + (
              "too slow, so Phase 2 stays audit-only" if verdict["too_slow"]
              else f"{verdict['pairs_that_fit']} pairs fit in week 11"))  # fmt: skip
    return 0


def cmd_work_check(args: argparse.Namespace) -> int:
    """The no-LLM baseline with a fixed work budget and only the safety cutoff, on a dev training
    split, unscored. It records how long the run took and
    the load beside it. No test file is touched. `--trials` counts every
    configuration the run scores, the baseline and the defaults too."""
    if args.dataset not in {d["did"] for d in registry.load_datasets("dev")}:
        print("checks run on dev datasets only")
        return 1
    root = data_root()
    split.verify(split.load_manifest()[args.dataset], root)
    began = dt.datetime.now()
    name = f"work-{args.dataset}-s{args.seed}-{args.label}-{began:%Y%m%d-%H%M%S}"
    out = root / "checks" / name
    (out / "train").mkdir(parents=True)
    job = [
        "python", "-m", TOOL_JOBS["nollm"], "--seed", str(args.seed),
        "--threads", str(docker.THREADS), "--trials", str(args.trials),
    ]  # fmt: skip
    mounts = [
        docker.Mount(split.split_paths(args.dataset, root).train, "/data/train.parquet"),
        docker.Mount(out / "train", "/out", writable=True),
    ]
    harness = Harness(root)
    with harness.locked():
        ollama.unload_all()
        load, swapped = host.load(), host.swapouts()
        print(f"{began:%H:%M:%S} {name} running", flush=True)
        result = docker.run(job, mounts, CUTOFF_SECONDS + STARTUP_GRACE_SECONDS)
        load_end, now = host.load(), host.swapouts()
    model, estimate = out / "train" / "model.joblib", out / "train" / "estimate.json"
    summary = {
        "check_id": name,
        "label": args.label,
        "dataset": args.dataset,
        "seed": args.seed,
        "trials": args.trials,
        "cutoff_seconds": CUTOFF_SECONDS,
        "git_commit": harness.git_commit,
        "image_id": harness.image_id,
        "started": began.isoformat(timespec="seconds"),
        "wall_seconds": round(result.seconds, 1),
        "container_ok": result.ok,
        "timed_out": result.timed_out,
        "swapouts": None if swapped is None or now is None else now - swapped,
        "load": {"start": load, "end": load_end},
        "estimate": json.loads(estimate.read_text())["estimate"] if estimate.exists() else None,
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest() if model.exists() else None,
    }  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if result.ok else 1


def cmd_work_compare(args: argparse.Namespace) -> int:
    """Whether two work checks with the same dataset, seed and trial budget came out the same
    : every tool call and result and the estimate, without
    what is measured live, and the model file, byte for byte."""
    folders = [data_root() / "checks" / name for name in args.checks]
    summaries = [json.loads((f / "summary.json").read_text()) for f in folders]
    if len({(s["dataset"], s["seed"], s["trials"]) for s in summaries}) != 1:
        print("the two checks differ in dataset, seed or trial budget")
        return 1
    traces = [(f / "train" / "trace.jsonl").read_text().splitlines() for f in folders]
    a, b = ([timeless(json.loads(line)) for line in lines] for lines in traces)
    differs = next((i for i, (x, y) in enumerate(zip(a, b, strict=False), 1) if x != y), None)
    if differs is None and len(a) != len(b):
        differs = min(len(a), len(b)) + 1
    paths = [f / "train" / "estimate.json" for f in folders]
    estimates = [timeless(json.loads(p.read_text())) if p.exists() else None for p in paths]
    first, second = summaries
    report = {
        "checks": [s["check_id"] for s in summaries],
        "labels": [s["label"] for s in summaries],
        "dataset": first["dataset"],
        "seed": first["seed"],
        "trials": first["trials"],
        "tool_calls": [len(a), len(b)],
        "first_different_tool_call": differs,
        "estimate_same": estimates[0] is not None and estimates[0] == estimates[1],
        "model_same": first["model_sha256"] is not None
        and first["model_sha256"] == second["model_sha256"],
        "estimates": [s["estimate"] for s in summaries],
        "wall_seconds": [s["wall_seconds"] for s in summaries],
        "swapouts": [s["swapouts"] for s in summaries],
        "open_apps_cpu_seconds": [s.get("open_apps_cpu_seconds") for s in summaries],
        "compared": dt.datetime.now().isoformat(timespec="seconds"),
    }  # fmt: skip
    report["matches"] = differs is None and report["estimate_same"] and report["model_same"]
    measure.save(WORK_CHECKS, report, note="docs/adr/0044-a-work-budget-test.md")
    print(json.dumps(report, indent=2))
    return 0 if report["matches"] else 1


def cmd_flaml_repeats(args: argparse.Namespace) -> int:
    """How much FLAML's results move with load: FLAML on the
    work budget, three runs each on two dev sets with the same seed, each scored on its dev test
    split through the vault. Writes the spread, and exits with 2 if it is over the rule's limit,
    so FLAML's dev runs wait for a record. Resumable."""
    root = data_root()
    harness = Harness(root)
    with harness.locked():
        for did in FLAML_REPEAT_DATASETS:
            done = len(_flaml_repeats(root, did))
            for n in range(done + 1, FLAML_REPEATS_EACH + 1):
                if steps.paused(harness):
                    return steps.PAUSED
                summary = _flaml_repeat(root, harness, did, n)
                print(f"flaml {did} run {n}: test {summary['test_roc_auc']}, "
                      f"{summary['wall_seconds']:.0f} s", flush=True)  # fmt: skip
    datasets: dict[str, dict[str, Any]] = {}
    for did in FLAML_REPEAT_DATASETS:
        runs = _flaml_repeats(root, did)
        scores = [r["test_roc_auc"] for r in runs if r["test_roc_auc"] is not None]
        datasets[str(did)] = {
            "checks": [r["check_id"] for r in runs],
            "test_roc_auc": [r["test_roc_auc"] for r in runs],
            "estimates": [r["estimate"] for r in runs],
            "same_model": len({json.dumps(r["chosen"], sort_keys=True) for r in runs}) == 1,
            "spread": round(max(scores) - min(scores), 6) if len(scores) == len(runs) else None,
            "wall_seconds": [r["wall_seconds"] for r in runs],
            "open_apps_cpu_seconds": [r.get("open_apps_cpu_seconds") for r in runs],
        }
    spreads = [d["spread"] for d in datasets.values()]
    entry = {
        "limit": FLAML_SPREAD,
        "datasets": datasets,
        "within": all(s is not None and s < FLAML_SPREAD for s in spreads),
        "measured": dt.datetime.now().isoformat(timespec="seconds"),
    }
    measure.save(FLAML_REPEATS, entry, note="docs/adr/0049-flaml-under-load.md")
    print(json.dumps(entry, indent=2))
    return 0 if entry["within"] else steps.RECORDED


def _flaml_repeats(root: Path, did: int) -> list[dict[str, Any]]:
    paths = sorted((root / "checks").glob(f"flaml-{did}-s0-r*/summary.json"))
    return [s for s in (json.loads(p.read_text()) for p in paths) if not s["harness_failed"]]


def _flaml_repeat(root: Path, harness: Harness, did: int, n: int) -> dict[str, Any]:
    split.verify(split.load_manifest()[did], root)
    out = root / "checks" / f"flaml-{did}-s0-r{n}-{dt.datetime.now():%Y%m%d-%H%M%S}"
    (out / "train").mkdir(parents=True)
    job = [
        "python", "-m", "agentic_ml.sandbox.jobs.train_baseline", "--system", "flaml",
        "--seed", "0", "--threads", str(docker.THREADS), "--configurations", str(CONFIGURATIONS),
    ]  # fmt: skip
    mounts = [
        docker.Mount(split.split_paths(did, root).train, "/data/train.parquet"),
        docker.Mount(out / "train", "/out", writable=True),
    ]
    load, swapped = host.load(), host.swapouts()
    result = docker.run(job, mounts, CUTOFF_SECONDS + STARTUP_GRACE_SECONDS)
    after = host.swapouts()
    report_path = out / "train" / "estimate.json"
    report = json.loads(report_path.read_text()) if result.ok and report_path.exists() else {}
    summary: dict[str, Any] = {
        "check_id": out.name,
        "dataset": did,
        "seed": 0,
        "repeat": n,
        "configurations": CONFIGURATIONS,
        "wall_seconds": round(result.seconds, 1),
        "container_ok": result.ok,
        "estimate": report.get("estimate"),
        "chosen": report.get("details", {}).get("chosen"),
        "peak_memory_mb": report.get("peak_memory_mb"),
        "test_roc_auc": None,
        "swapouts": None if swapped is None or after is None else after - swapped,
        "load": load,
        # Docker's failure, or a hang, runs again
        "harness_failed": not result.started or result.timed_out,
    }  # fmt: skip
    if result.ok and summary["estimate"] is not None:
        scoring = harness.score(
            out.name, did, out / "train" / "model.joblib", out / "score", lambda step: None
        )
        summary["test_roc_auc"] = scoring.score
        summary["harness_failed"] = not scoring.result.started or scoring.result.timed_out
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
