"""v1's freeze, and the guard that keeps every benchmark run after it.

Check first, then freeze. The candidate version passes three checks on the code it will be
frozen with: the gate again, the dev leak suite as a breakage check, and a full clone test, each
recorded in `registry/freeze-checks.json` with the digests of everything that runs or scores the
benchmark. Only then does `agentic-ml freeze --confirm` write `registry/v1-freeze.json`, once,
final, holding those digests and the three checks.

No benchmark run of any system starts unless v1 is frozen and every digest in the working tree is
still the frozen one: v1, the other systems, the leak suite, the criteria code, the harness and
the lockfile. This module is outside v1's code, so building it changes no version.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_ml.core.run_record import RunRecord
from agentic_ml.evaluation.outcomes import final_records
from agentic_ml.harness.versions import name as version_name
from agentic_ml.harness.versions import v1_code, v1_code_digest
from agentic_ml.paths import CHECKS, FREEZE, REPO_ROOT, V2_FREEZE

V2_SYSTEMS = ("v2", "pairs")
RULES = ("docs/adr/0070-improve-v1-on-dev-then-freeze.md", "docs/adr/0103", "docs/adr/0106",
         "docs/adr/0107")  # fmt: skip
PACKAGE = REPO_ROOT / "src" / "agentic_ml"
# What runs or scores the benchmark, besides v1's own code, by package path.
# The harness includes the watcher (sandbox/docker.py), the vault, the batch script and the CLI.
COMPONENTS: dict[str, tuple[str, ...]] = {
    "systems": ("baselines", "sandbox/jobs"),
    "leak_suite": ("data/leaks.py", "harness/leak_cases.py"),
    "criteria": ("evaluation",),
    "team": ("team",),  # v2's own code, in v2's record only
    "harness": ("harness", "sandbox/docker.py", "sandbox/__init__.py", "data", "cli",
                "paths.py"),
}  # fmt: skip
SCRIPTS = (
    "scripts/workbatch.sh",
    "scripts/clone-test.sh",
    "scripts/derived-check.sh",
    "scripts/clone-work.sh",
    "scripts/manifest.py",
)  # the batch runner and the checks, in the harness's digest
FREEZE_CHECKS = ("gate", "leak_suite", "clone_test")


class NotFrozen(RuntimeError):
    """A benchmark run asked for before v1's freeze, or after code it froze has changed."""


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def _files(paths: Sequence[str], root: Path) -> list[Path]:
    found = []
    for part in paths:
        base = root / part
        for path in [base] if base.is_file() else sorted(base.rglob("*")):
            # a dot-file, such as Finder's .DS_Store, is no code
            if (path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
                    and not path.name.startswith(".")):  # fmt: skip
                found.append(path)
    return found


def _digest(files: Sequence[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(set(files)):
        digest.update(f"{path.relative_to(root)}\0".encode() + path.read_bytes() + b"\0")
    return digest.hexdigest()


def digests(package: Path = PACKAGE) -> dict[str, str]:
    """The digest of each part that runs or scores the benchmark."""
    repo = package.parent.parent
    found = {"v1": v1_code_digest(v1_code(package))}
    for name, paths in COMPONENTS.items():
        found[name] = _digest(_files(paths, package), package)
    found["harness"] = hashlib.sha256(
        (found["harness"] + _digest(_files(SCRIPTS, repo), repo)).encode()
    ).hexdigest()
    lock = repo / "uv.lock"
    found["lockfile"] = hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else ""
    return found


def load(path: Path | None = None) -> dict[str, Any] | None:
    path = path or FREEZE
    return json.loads(path.read_text()) if path.is_file() else None


def changed(now: Mapping[str, str], frozen: Mapping[str, Any]) -> list[str]:
    """The parts whose digest differs from the frozen one."""
    return sorted(k for k, v in frozen["digests"].items() if now.get(k) != v)


def record_for(system: str) -> Path:
    """The freeze record a system's benchmark runs are held to: v2's for v2 and the pairs, whose
    v1 half runs under it too, and v1's for v1, its ablations and the baselines."""
    return V2_FREEZE if system.split(".")[0].split("-")[0] in V2_SYSTEMS else FREEZE


def require(
    role: str, now: Mapping[str, str], path: Path | None = None, system: str = "v1",
    v1_path: Path | None = None,
) -> None:  # fmt: skip
    """Refuse a benchmark run of any system unless its record is written and every part that
    runs or scores the benchmark is still as that record froze it. Other roles run as before.

    A system under v2's record also needs v1's freeze, and v2's record must pin v1's frozen
    agent: its `v1` digest is v1's frozen one, so v1 is the same agent in both measurements."""
    if role != "benchmark":
        return
    v2 = record_for(system) == V2_FREEZE
    path = path or record_for(system)
    v1 = load(v1_path or FREEZE) if v2 else None
    if v2 and v1 is None:
        raise NotFrozen("no v2 benchmark run starts before v1's freeze")
    frozen = load(path)
    if frozen is None:
        which = "v2's" if v2 else "v1's"
        raise NotFrozen(f"no {system} benchmark run starts before {which} freeze")  # fmt: skip
    if v1 is not None and frozen["digests"].get("v1") != v1["digests"]["v1"]:
        raise NotFrozen("v2's record doesn't pin v1's frozen agent")
    differ = changed(now, frozen)
    if differ:
        raise NotFrozen(f"changed since the freeze: {', '.join(differ)}; a change after the "
                        "freeze waits for v2")  # fmt: skip


def checks(
    *,
    version: Mapping[str, Any],
    system: str,
    digest_now: str,
    records: Sequence[RunRecord],
    dev_datasets: Sequence[int],
    seeds: Sequence[int],
    head: str | None,
    clean: bool,
    image_recipe: Mapping[str, str] | None,
    frozen: Mapping[str, Any] | None,
    fallback: Mapping[str, Any] | None,
    took: Sequence[Mapping[str, Any]] = (),
) -> list[Check]:
    """The checklist's automated items, before the three checks. The dev
    runs are the version's own, or those it took from the older versions in `took`, which all
    replayed exactly on its code: each ran that older version's code."""
    names = {system: version["code_digest"]}
    names |= {version_name(v): v["code_digest"] for v in took}
    final: dict[tuple[int, int], RunRecord] = {}
    for r in final_records(records):
        if r.system in names and (r.system == system or (r.dataset_id, r.seed) not in final):
            final[(r.dataset_id, r.seed)] = r
    missing = [(d, s) for d in dev_datasets for s in seeds if (d, s) not in final]
    failed = sorted(r.run_id for r in final.values() if r.status == "failed")
    wrong_code = sorted(r.run_id for r in final.values() if r.code_digest != names[r.system])
    recipe = image_recipe or {}
    return [
        Check("not frozen yet", frozen is None,
              "no freeze record" if frozen is None else f"frozen as {frozen['system']}"),
        Check("a fallback that passed the gate", fallback is not None,
              f"{fallback['system']}, {fallback['gate']['evidence']}" if fallback else
              "no version has passed the gate: run `agentic-ml gate`"),
        Check("the code is the version's", digest_now == version["code_digest"],
              f"working tree {digest_now[:8]}, version {version['version']} "
              f"{version['code_digest'][:8]}"),
        Check("a full dev pass", not missing,
              f"{len(final)} of {len(dev_datasets) * len(seeds)} dev runs final"
              + (f"; missing {missing}" if missing else "")),
        Check("no failed dev run", not failed, ", ".join(failed) or "none failed"),
        Check("every dev run ran this code", not wrong_code, ", ".join(wrong_code) or (
            "all" if len(names) == 1 else
            f"all, or the code of {', '.join(list(names)[1:])}, whose runs replayed exactly on it"
        )),
        Check("a clean commit", head is not None and clean,
              f"HEAD {head[:7] if head else 'unknown'}" + ("" if clean else ", with changes")),
        Check("the image is built from it", head is not None and recipe.get("commit") == head
              and recipe.get("v1_code") == version["code_digest"],
              f"image commit {recipe.get('commit', 'none')[:7]}, v1 code "
              f"{recipe.get('v1_code', 'none')[:8]}"),
    ]  # fmt: skip


def check_entries(path: Path | None = None) -> list[dict[str, Any]]:
    """Every freeze check and rehearsal on record, oldest first."""
    path = path or CHECKS
    return json.loads(path.read_text())["measurements"] if path.is_file() else []


def passed_checks(
    system: str, now: Mapping[str, str], entries: Sequence[Mapping[str, Any]]
) -> dict[str, Mapping[str, Any] | None]:
    """For each of the three checks, the last one of the system on exactly these digests that
    passed and isn't a rehearsal, or None."""
    found: dict[str, Mapping[str, Any] | None] = dict.fromkeys(FREEZE_CHECKS)
    for e in entries:
        if (e["check"] in found and e["system"] == system and e["passed"]
                and not e["rehearsal"] and e["digests"] == dict(now)):  # fmt: skip
            found[e["check"]] = e
    return found


def write(entry: Mapping[str, Any], three: Mapping[str, Mapping[str, Any] | None],
          path: Path | None = None) -> None:  # fmt: skip
    """Write the freeze, once and final, for a version that passed all three checks on the
    digests the entry records."""
    if load(path) is not None:
        raise NotFrozen("v1 is frozen already, and the freeze is final")
    missing = [name for name, e in three.items() if e is None]
    if missing:
        raise NotFrozen(f"not passed on these digests: {', '.join(missing)}")
    for name, e in three.items():
        assert e is not None
        if e["digests"] != entry["digests"]:
            raise NotFrozen(f"the {name} check ran on other digests")
    out = {"rules": list(RULES), **entry, "checks": {k: e["id"] for k, e in three.items() if e},
           "final": True}  # fmt: skip
    (path or FREEZE).write_text(json.dumps(out, indent=2) + "\n")
