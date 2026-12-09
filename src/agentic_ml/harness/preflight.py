"""The preflight's checks that need the code.

`scripts/preflight.sh` runs these after its own checks of disk, power, the pause file, the lock,
the image's label and Ollama. Each check says what a batch's steps need before the first run, so
that nothing a check can see stops a batch midway:

- the code is committed, so the batch's commit stamp names the code that runs;
- the image is built from a clean commit whose code is the checkout's, as the replay asks;
- no harness or batch of any checkout holds the laptop;
- every sealed split the steps read is there and as sealed, so no run goes to OpenML;
- the freeze records are as the steps need: v2 unfrozen before its checks, and every command of
  week 11 accepted by the guard after;
- OpenML answers, for a fresh clone that restores its splits;
- Docker has room for a build without the cache;
- Docker's and Ollama's settings, versions and the model are the benchmark runs'
  (harness/environment.py).

Each returns a list of refusals, empty when the check holds.
"""

from __future__ import annotations

import json
import subprocess
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

from agentic_ml.data import registry, split
from agentic_ml.harness import environment, freeze, machine
from agentic_ml.paths import REPO_ROOT, V2_FREEZE, data_root
from agentic_ml.sandbox import docker

# What the code is: a change to any of these is a change to what runs.
CODE_PATHS = ("src", "scripts", "tests", "docker", "pyproject.toml", "uv.lock", ".gitignore")
# What each remaining step reads, by role, and what it needs of the freeze records.
ROLES = {"dev-v2": "dev", "freeze-gate-v2": "dev", "freeze-leaks-v2": "dev",
         "freeze-clone-v2": "dev", "week11": "benchmark"}  # fmt: skip
BEFORE_V2S_FREEZE = ("freeze-gate-v2", "freeze-leaks-v2", "freeze-clone-v2")
UNDER_V2S_FREEZE = {"week11": ("v2", "pairs-v1")}  # the guard's systems for week 11's commands
NEEDS_OPENML = ("freeze-clone-v2",)  # its fresh clone restores the dev splits from OpenML
NEEDS_DOCKER_ROOM = ("freeze-clone-v2",)  # its clone builds an image without the cache
DOCKER_ROOM_GB = 5
FREEZE_IDS = {
    "freeze-gate-v2": "gate",
    "freeze-leaks-v2": "leak-suite",
    "freeze-clone-v2": "clone",
}  # each step's check, as scripts/workbatch.sh names its id
OPENML = "https://www.openml.org/api/v1/json/data/14"

Git = Callable[..., str]


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], capture_output=True, text=True, cwd=REPO_ROOT)
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout


def code_committed(run_git: Git | None = None) -> list[str]:
    run_git = run_git or git
    changed = run_git("status", "--porcelain", "--", *CODE_PATHS).strip()
    return [f"uncommitted code: {', '.join(changed.splitlines()[:5])}"] if changed else []


def image_from_clean_code(recipe: dict[str, str] | None, run_git: Git | None = None) -> list[str]:
    """The image's commit must be clean, and its code the checkout's: a commit of records alone
    after the build needs no rebuild."""
    run_git = run_git or git
    if recipe is None or not recipe.get("commit"):
        return ["the image carries no recipe: rebuild it with `agentic-ml build-sandbox`"]
    commit = recipe["commit"]
    if commit.endswith("-dirty"):
        return [f"the image was built from uncommitted code ({commit}): commit, then rebuild"]
    try:
        differ = run_git("diff", "--name-only", commit, "HEAD", "--", *CODE_PATHS).strip()
    except RuntimeError as error:
        return [f"the image's commit {commit[:12]} can't be compared: {error}"]
    if differ:
        return [f"the image's commit {commit[:12]} has other code than HEAD: "
                f"{', '.join(differ.splitlines()[:5])}: rebuild it"]  # fmt: skip
    return []


def laptop_free() -> list[str]:
    claim = machine.batch_claim()
    if claim is not None:
        return [f"a batch of {claim['checkout']} has the laptop (process {claim['pid']})"]
    try:
        with machine.run_lock(REPO_ROOT):
            return []
    except machine.Busy as busy:
        return [str(busy)]


def splits_sealed(roles: Sequence[str], root: Path | None = None) -> list[str]:
    manifest, found = split.load_manifest(), []
    for role in sorted(set(roles)):
        for entry in registry.load_datasets(role):
            if entry["did"] not in manifest:
                found.append(f"no sealed split for {role} dataset {entry['did']}")
                continue
            try:
                split.verify(manifest[entry["did"]], root or data_root())
            except RuntimeError as error:
                found.append(str(error))
    return found


def freeze_state(steps: Sequence[str]) -> list[str]:
    found = []
    if any(s in BEFORE_V2S_FREEZE for s in steps):
        if freeze.load() is None:
            found.append("v1 isn't frozen: v2's freeze checks need v1's freeze")
        if freeze.load(V2_FREEZE) is not None:
            found.append("v2 is frozen already: its freeze checks would count for nothing")
    now = freeze.digests() if any(s in UNDER_V2S_FREEZE for s in steps) else {}
    for step in steps:
        for system in UNDER_V2S_FREEZE.get(step, ()):
            try:
                freeze.require("benchmark", now, system=system)
            except freeze.NotFrozen as refused:
                found.append(f"{step}: the guard refuses {system}: {refused}")
    return found


def openml_answers(fetch: Callable[[str], int] | None = None) -> list[str]:
    def get(url: str) -> int:
        with urllib.request.urlopen(url, timeout=20) as answer:
            return int(answer.status)

    try:
        status = (fetch or get)(OPENML)
    except OSError as error:
        return [f"OpenML doesn't answer ({error}): a fresh clone can't restore its splits"]
    return [] if status == 200 else [f"OpenML answered {status}"]


def docker_room(image: str = docker.IMAGE) -> list[str]:
    done = subprocess.run(["docker", "run", "--rm", "--entrypoint", "df", image, "-Pk", "/"],
                          capture_output=True, text=True, timeout=120)  # fmt: skip
    try:
        free_gb = int(done.stdout.splitlines()[-1].split()[3]) / 2**20
    except (IndexError, ValueError):
        return [f"Docker's free space can't be read: {done.stderr.strip()[:200]}"]
    return [] if free_gb >= DOCKER_ROOM_GB else [
        f"Docker has {free_gb:.1f} GB free, under {DOCKER_ROOM_GB} GB"]  # fmt: skip


def plantings(steps: Sequence[str]) -> list[str]:
    """The pair test's pairs, each planted ahead without running it: a host with no room would stop
    the pairs at the same case on every resume."""
    if "week11" not in steps:
        return []
    import pandas as pd

    from agentic_ml.paths import PAIR_COUNT
    from agentic_ml.team import pairs, plan, stages

    count = json.loads(PAIR_COUNT.read_text())
    planned = plan.week11(stages.hosts_of("benchmark"), count["pairs"], count["level"],
                          count["wording"])  # fmt: skip
    found, trains = [], {}
    for did, seed, level in sorted({(c.did, c.seed, c.level) for c in planned}):
        if did not in trains:
            trains[did] = pd.read_parquet(split.split_paths(did, data_root()).train)
        try:
            pairs.plant(trains[did], seed, level)
        except pairs.NoRoom as error:
            found.append(f"host {did}, seed {seed}: {error}")
    return found


def v2_round() -> str | None:
    """The round given to the batch as V2_ROUND, as scripts/workbatch.sh reads it."""
    import os

    found = os.environ.get("V2_ROUND", "")
    return found if found.isdigit() else None


def round_unused(steps: Sequence[str], entries: Sequence[dict] | None = None) -> list[str]:
    """v2's freeze steps need a round, and none of its ids may be recorded already: a resumed
    check has no entry yet, a finished one has, and runs are never repeated."""
    mine = [s for s in steps if s in FREEZE_IDS]
    if not mine:
        return []
    found = v2_round()
    if found is None:
        return ["no round for v2's freeze checks: run it as V2_ROUND=<n>"]
    recorded = {e.get("id") for e in (freeze.check_entries() if entries is None else entries)}
    return [f"the id freeze-{found}-{FREEZE_IDS[s]}-v2 is recorded already: take the next round"
            for s in mine if f"freeze-{found}-{FREEZE_IDS[s]}-v2" in recorded]  # fmt: skip


def resumed_on_this_code(steps: Sequence[str], run_git: Git | None = None,
                         root: Path | None = None) -> list[str]:  # fmt: skip
    """A freeze check resumed by its id keeps the runs it made: they must have run this code,
    or the check would pass on another's."""
    run_git, found = run_git or git, []
    for step in steps:
        if step not in ("freeze-gate-v2",):
            continue
        folder = (root or data_root()) / "freeze-checks" / f"freeze-{v2_round()}-gate-v2" / "runs"
        commits = {json.loads(p.read_text()).get("git_commit")
                   for p in folder.glob("*/record.json")}  # fmt: skip
        for commit in sorted(c or "none" for c in commits):
            clean = commit.removesuffix("-dirty")
            try:
                differ = run_git("diff", "--name-only", clean, "HEAD", "--", *CODE_PATHS).strip()
            except RuntimeError:
                differ = "unknown"
            if commit.endswith("-dirty") or differ:
                found.append(f"{folder.parent.name} has runs from {commit[:12]}, other code")
    return found


def run(steps: Sequence[str]) -> dict[str, list[str]]:
    """Every check the steps need, by name, with its refusals."""
    found = {
        "the code is committed": code_committed(),
        "the image is built from the checkout's committed code": image_from_clean_code(
            docker.recipe()
        ),
        "the laptop is free": laptop_free(),
        "the splits are there, as sealed": splits_sealed([ROLES[s] for s in steps if s in ROLES]),
        "the freeze records are as the steps need": freeze_state(steps),
        "v2's freeze checks have a round whose ids are unused": round_unused(steps),
        "a resumed freeze check ran this code": resumed_on_this_code(steps),
        "week 11's pairs can all be planted": plantings(steps),
        "Docker's and Ollama's settings are the benchmark runs'": environment.against_phase1(
            environment.snapshot()
        ),
    }
    if any(s in NEEDS_OPENML for s in steps):
        found["OpenML answers"] = openml_answers()
    if any(s in NEEDS_DOCKER_ROOM for s in steps):
        found[f"Docker has {DOCKER_ROOM_GB} GB free"] = docker_room()
    return found


def main(steps: Sequence[str]) -> int:
    found = run(steps)
    for name, refusals in found.items():
        print(json.dumps({"check": name, "refusals": refusals}))
    return 1 if any(found.values()) else 0
