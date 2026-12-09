"""The checks a version passes before it is frozen, and the ablation check
: the gate's 9 pilot runs again with their replay, the dev leak suite again as a
breakage check, the last clone test's summary, and whether a run with feedback off was shown a
fix. Each keeps its runs or cases in its own folder.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from agentic_ml.agents import loop, ollama
from agentic_ml.agents.systems import (
    agent,
    memory_mode,
)
from agentic_ml.core.run_record import RunRecord
from agentic_ml.data import leaks, registry, split
from agentic_ml.evaluation import (
    case_time,
    criteria,
    gate,
    run_files,
)
from agentic_ml.evaluation.outcomes import final_records, first_finished
from agentic_ml.harness import (
    freeze,
    leak_cases,
    measure,
    replay,
    steps,
    taken,
)
from agentic_ml.harness.runner import (
    Harness,
    RunSpec,
)
from agentic_ml.harness.schedule import SEEDS
from agentic_ml.harness.versions import (
    v1_code_digest,
    v1_version,
    versioned,
)
from agentic_ml.paths import ABLATION_CHECKS, REPO_ROOT, V1_VERSIONS, data_root
from agentic_ml.sandbox import docker
from agentic_ml.tools.toolbox import AUDIT_TOOLS


def pilot_runs(harness: Harness, ablation: str | None = None, system: str = "v1") -> bool:
    """The gate's 9 pilot runs, in the gate's order, with a second pass for the runs the
    harness stopped. False if a pause stopped them. Needs the run lock."""
    datasets = list(case_time.PILOT_DATASETS)
    specs = [RunSpec(system, datasets[(i + seed) % len(datasets)], seed, ablation=ablation)
             for seed in gate.SEEDS for i in range(len(datasets))]  # fmt: skip
    for _ in range(2):
        for spec in specs:
            if harness.is_done(spec):
                continue
            if steps.paused(harness):
                return False
            record = harness.run(spec, "dev")
            print(f"{record.run_id}: {record.status} {record.score}", flush=True)
    return True


def fixes_shown(run_dir: Path) -> list[str]:
    """Where a run with feedback off was still shown a fix: a refusal of a tool
    other than the audit's that carries a valid_call, or a loop message that names one."""
    found = []
    trace = run_dir / "train" / "trace.jsonl"
    for entry in run_files.calls(trace) if trace.is_file() else []:
        result = entry.get("result", {})
        if "error" in result and entry["tool"] not in AUDIT_TOOLS and "valid_call" in result:
            found.append(f"tool call {entry['call']}: {entry['tool']} gave a valid_call")
    transcript = run_dir / "agent" / "transcript.json"
    messages = json.loads(transcript.read_text()) if transcript.is_file() else []
    for i, message in enumerate(messages):
        if message.get("role") not in ("user", "tool"):
            continue
        content = str(message.get("content", ""))
        for text in (loop.REPEATED, loop.FINAL, "The result's valid_call tunes with all of them"):
            if text in content:
                found.append(f"message {i}: the loop named a fix")
        if message.get("role") == "tool" and message.get("tool_name") not in AUDIT_TOOLS:
            try:
                result = json.loads(content)
            except json.JSONDecodeError:
                continue
            if isinstance(result, dict) and "valid_call" in result:
                found.append(f"message {i}: {message.get('tool_name')} came with a valid_call")
    return found


Replayer = Callable[..., dict[str, Any]]
LeakCase = Callable[..., dict[str, Any]]
Scan = Callable[[RunRecord, Path], dict[str, Any]]  # a run's scan for the test score


def gate_check(
    root: Path, folder: Path, check_id: str, system: str, runs_as: str = "v1",
    replayer: Replayer = replay.replay, scan: Scan = criteria.score_in_prompts,
) -> dict[str, Any] | None:  # fmt: skip
    """The gate's 9 runs again, under the current harness, kept apart from the dev runs. A
    system other than v1 names what it runs as, how its runs replay and how its
    prompts are scanned for the test score."""
    memory_mode()
    steps.served_as_recorded()
    harness = Harness(root, runs=folder / "runs", prefix=f"{check_id}-")
    with harness.locked():
        if not pilot_runs(harness, system=runs_as):
            return None
        records = harness.records()
        first = first_finished(records, system)
        reports: list[dict[str, Any]] = []
        if first is not None:
            ollama.unload_all()
            try:
                reports.append(replayer(
                    first, harness.runs / first.run_id, folder / "replay" / first.run_id, root,
                    replay.run_recipe(first, steps.lockfile_at), docker.recipe(), v1_code_digest(),
                ))  # fmt: skip
            except replay.CannotReplay as reason:
                reports.append({"run_id": first.run_id, "matches": False, "why": str(reason)})
    scans = {r.run_id: scan(r, harness.runs / r.run_id)
             for r in records if r.status == "scored"}  # fmt: skip
    lgbm = [r for r in Harness(root).records() if r.system == gate.LGBM]
    verdict = gate.judge([*records, *lgbm], system, audit_events=harness.audit.events(),
                         scans=scans, replays=reports, rebuild=None)  # fmt: skip
    return {**verdict, "replays": reports}


def leak_check(
    root: Path, folder: Path, system: str, run_case: LeakCase | None = None
) -> dict[str, Any] | None:
    """v1's dev leak cases again, as a breakage check: each must run and end at its audit. A
    system other than v1 names how it runs a case: v2's audit is its auditor's."""
    settings = agent("v1").model
    ollama.check_served(settings.name, *steps.measured_as(root, settings.name))
    harness = Harness(root)
    manifest = split.load_manifest()
    dev = sorted(d["did"] for d in registry.load_datasets("dev"))

    def tried() -> list[dict[str, Any]]:
        return [json.loads(p.read_text()) for p in sorted(folder.glob("leaks/*/summary.json"))]

    with harness.locked():
        for did in dev:
            train = None
            for kind in leaks.KINDS:
                for role in leaks.ROLES:
                    tries = [s for s in tried() if steps.case_key(s) == (system, did, kind, role)]
                    if any(not steps.stopped(t) for t in tries) or len(tries) >= 2:
                        continue
                    if steps.paused(harness):
                        return None
                    if train is None:
                        split.verify(manifest[did], root)
                        train = pd.read_parquet(split.split_paths(did, root).train)
                    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
                    out = folder / "leaks" / f"{system}-{did}-{kind}-{role}-{stamp}"
                    if run_case is not None:
                        summary = run_case(settings, train, did=did, kind=kind, role=role,
                                           out=out)  # fmt: skip
                    else:
                        summary = leak_cases.run_case(
                            system, settings, train, did=did, kind=kind, role=role, out=out,
                            memory=memory_mode(),
                        )  # fmt: skip
                    print(f"{did:>6} {kind:<8}{role:<6} {summary['ended']}", flush=True)
    latest = {steps.case_key(s): s for s in tried()}
    expected = len(dev) * len(leaks.KINDS) * len(leaks.ROLES)
    broken = sorted(f"{k[1]} {k[2]} {k[3]}: {s['ended']}" for k, s in latest.items()
                    if steps.stopped(s) or s["ended"] != "stopped after record_audit"
                    or not isinstance(s["flagged"], bool))  # fmt: skip
    return {"cases": len(latest), "expected": expected, "broken": broken,
            "counts": leak_cases.score(list(latest.values())),
            "passed": len(latest) == expected and not broken}  # fmt: skip


def clone_check(root: Path, system: str, rehearsal: bool, given_id: str | None = None) -> int:
    """The last clone test that kept its summary and the digests it ran on, recorded under the
    given id, or under the rebuild's folder name."""
    # a version that took another's runs rebuilds them on its code
    kept = sorted((p.parent for pattern in (f"{system}-*", f"on-{system}-*")
                   for p in (root / "rebuilds").glob(f"{pattern}/digests.json")),
                  key=lambda p: p.name.rsplit("-", 2)[-2:])  # by the stamp  # fmt: skip
    if not kept:
        print(f"no clone test of {system} kept its digests: run scripts/clone-test.sh")
        return 1
    summary = json.loads((kept[-1] / "summary.json").read_text())
    digests = json.loads((kept[-1] / "digests.json").read_text())
    passed = summary["passed"] == summary["runs"] == summary["exact"] and summary["table_same"]
    entry = {"check": "clone_test", "id": given_id or kept[-1].name, "rebuild": kept[-1].name,
             "system": system,
             "rehearsal": rehearsal, "digests": digests,
             "commit": (summary.get("image") or {}).get("commit"), "passed": passed,
             "result": summary,
             "measured": dt.datetime.now().isoformat(timespec="seconds")}  # fmt: skip
    measure.save(freeze.CHECKS, entry, note="docs/adr/0107")
    print(f"{system}: clone check {'passed' if passed else 'FAILED'} ({kept[-1].name})")
    return 0 if passed else steps.RECORDED


def ablation_check(ablation: str, given_id: str | None = None) -> int:
    """One ablation of v1 on the gate's 9 pilot runs, unscored for any decision:
    each run must end, and with feedback off no fix may reach the agent. The runs go in their
    own folder, data/ablation-checks/<id>/runs, and the check in registry/ablation-checks.json.
    Their scores are reported and change nothing."""
    memory_mode()
    steps.served_as_recorded()
    root = data_root()
    system = f"{versioned('v1')}.{ablation}"
    check_id = given_id or f"{system}-{dt.datetime.now():%Y%m%d-%H%M%S}"
    folder = root / "ablation-checks" / check_id
    harness = Harness(root, runs=folder / "runs", prefix=f"{check_id}-")
    now = freeze.digests()
    with harness.locked():
        if not pilot_runs(harness, ablation):
            return steps.PAUSED
    records = [r for r in final_records(harness.records()) if r.system == system]
    unfinished = sorted(r.run_id for r in harness.records() if r.status not in ("scored", "failed"))
    shown = {r.run_id: fixes_shown(harness.runs / r.run_id) for r in records}
    shown = {k: v for k, v in shown.items() if v}
    everything = Harness(root).records()
    reported = taken.reported_v1(everything)
    v1_runs = {(r.dataset_id, r.seed): r
               for r in final_records(taken.as_reported(everything, reported))
               if r.system == reported}  # fmt: skip
    rows = []
    for r in sorted(records, key=lambda r: (r.dataset_id, r.seed)):
        before = v1_runs.get((r.dataset_id, r.seed))
        rows.append({"run_id": r.run_id, "status": r.status, "score": r.score,
                     "v1_score": before.score if before else None, "ended": r.agent_ended,
                     "refused_calls": r.refused_calls,
                     "loop_tunes": len(r.loop_tunes or [])})  # fmt: skip
    passed = len(records) == 9 and not shown
    entry = {"ablation": ablation, "id": check_id, "system": system, "digests": now,
             "commit": harness.git_commit, "passed": passed, "runs": rows,
             "unfinished_attempts": unfinished, "fixes_shown": shown,
             "measured": dt.datetime.now().isoformat(timespec="seconds")}  # fmt: skip
    measure.save(ABLATION_CHECKS, entry, note="docs/adr/0108")
    for row in rows:
        print(f"{row['run_id']}: {row['status']} {row['score']} (v1 {row['v1_score']}), "
              f"{row['refused_calls']} refused, ended {row['ended']}")  # fmt: skip
    print(f"{system}: ablation check {'passed' if passed else 'FAILED'}"
          + (f"; fixes shown in {sorted(shown)}" if shown else ""))  # fmt: skip
    return 0 if passed else steps.RECORDED


def freeze_v1(confirm: bool) -> int:
    """v1's freeze. Without --confirm it runs the checklist's
    automated items and shows which of the three freeze checks passed on the current digests,
    and writes nothing. With --confirm, it writes registry/v1-freeze.json, once and final, only
    if every item passed and all three checks passed on exactly the digests it records."""
    root = data_root()
    version = v1_version()
    system = versioned("v1")
    head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip() or None  # fmt: skip
    clean = not subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain",
                                "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()  # fmt: skip
    records = Harness(root).records()
    versions = json.loads(V1_VERSIONS.read_text())["versions"]
    try:
        took = [
            v
            for v in versions
            if taken.name(v) in taken.chain(system, taken.taken_runs(records))[1:]
        ]
        fallback, not_taken = taken.gate_fallback(), None
    except taken.NotTaken as error:
        took, fallback, not_taken = [], None, str(error)
    found = freeze.checks(
        version=version, system=system, digest_now=v1_code_digest(),
        records=records,
        dev_datasets=[d["did"] for d in registry.load_datasets("dev")], seeds=SEEDS,
        head=head, clean=clean, image_recipe=docker.recipe(), frozen=freeze.load(),
        fallback=fallback, took=took,
    )  # fmt: skip
    if not_taken is not None:
        found.append(freeze.Check("the runs it took replay exactly", False, not_taken))
    now = freeze.digests()
    three = freeze.passed_checks(system, now, freeze.check_entries())
    for check in found:
        print(f"{'ok ' if check.ok else 'NO '} {check.name}: {check.detail}")
    for name, entry in three.items():
        print(f"{'ok ' if entry else 'NO '} the {name} check on these digests: "
              f"{entry['id'] if entry else 'not passed'}")  # fmt: skip
    if not all(c.ok for c in found) or not all(three.values()):
        print("not ready to freeze")
        return 1
    if not confirm:
        print(f"ready to freeze {system}; nothing written without --confirm")
        return 0
    freeze.write({"system": system, "version": version["version"], "model": version["model"],
                  "code_digest": version["code_digest"], "digests": now, "commit": head,
                  "image_recipe": docker.recipe(),
                  "frozen": dt.datetime.now().isoformat(timespec="seconds")}, three)  # fmt: skip
    print(f"froze {system}, final")
    return 0
