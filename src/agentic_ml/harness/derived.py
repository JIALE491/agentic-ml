"""The derived files and the run-file manifest: how a regenerated file is
compared with its committed copy, the manifest's check of the tracked run files, and the vault
log's check that a clone makes.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from agentic_ml.core.run_record import RunRecord
from agentic_ml.evaluation import (
    test_reads,
)
from agentic_ml.harness.runner import (
    Harness,
)
from agentic_ml.paths import (
    DATA_MANIFEST,
    REPO_ROOT,
    RUN_FOLDERS,
    shown,
)


def manifest_problems(root: Path, manifest: Path = DATA_MANIFEST) -> list[str]:
    """The tracked run files that are missing or differ from the manifest."""
    problems = []
    for line in manifest.read_text().splitlines():
        digest, _, name = line.partition("  ")
        path = REPO_ROOT / name if not name.startswith("data/") else root / name[len("data/") :]
        if not path.is_file():
            problems.append(f"missing: {name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            problems.append(f"differs: {name}")
    return problems


# The files a clone regenerates from the tracked run files alone, with no run, no model call
# and no network, and the command that writes each. registry/dev-baselines.json
# is not one: it is the dated copy of the runs criterion 3's margin was computed from, so the
# margin is regenerated from it instead.
TIMESTAMPS = ("measured", "computed")  # when a measurement was written, not what it says


MANIFEST_SCRIPT = REPO_ROOT / "scripts" / "manifest.py"


def write_manifest() -> int:
    return subprocess.run([sys.executable, str(MANIFEST_SCRIPT)], check=False).returncode


def without_timestamps(entry: Any) -> Any:
    if isinstance(entry, dict):
        return {k: v for k, v in entry.items() if k not in TIMESTAMPS}
    return entry


def file_difference(path: Path, committed: bytes) -> str | None:
    """How a regenerated file differs from its committed copy; None if it doesn't. A registry
    file of measurements gains one when regenerated: the earlier ones must stay as they were,
    and the new one must equal the last, but for when it was written."""
    if not path.is_file():
        return "not written"
    now = path.read_bytes()
    if now == committed:
        return None
    if path.suffix != ".json":
        return "differs"
    old, new = json.loads(committed), json.loads(now)
    if not (isinstance(old, dict) and isinstance(new, dict) and "measurements" in old):
        return "differs"
    before, after = old["measurements"], new.get("measurements", [])
    if after[:-1] != before or {k: v for k, v in new.items() if k != "measurements"} != {
        k: v for k, v in old.items() if k != "measurements"
    }:
        return "its earlier measurements or its note changed"
    last, again = without_timestamps(before[-1]), without_timestamps(after[-1])
    if last == again:
        return None
    keys = sorted(k for k in {*last, *again} if last.get(k) != again.get(k))
    return f"its last measurement differs in {', '.join(keys)}"


def regenerate_and_compare(
    groups: Sequence[tuple[str, tuple[Path, ...], Callable[[], int]]],
) -> dict[str, str]:
    """Regenerate each group's files and compare each with the copy before it ran, read from
    disk: in a clone, the committed copy. Returns the differences, by path; a command that
    fails counts against every file it writes."""
    differences: dict[str, str] = {}
    for name, paths, write in groups:
        committed = {p: p.read_bytes() for p in paths if p.is_file()}
        missing = [p for p in paths if p not in committed]
        for p in missing:
            differences[shown(p)] = "no committed copy"
        code = write()
        for p in paths:
            said = f"{name} exited {code}" if code != 0 else None
            if p in committed:
                said = said or file_difference(p, committed[p])
            if said:
                differences[shown(p)] = said
    return differences


def all_records(root: Path) -> list[RunRecord]:
    """Every run record under the data root: data/runs, then the freeze checks', the ablation
    checks' and the dev rehearsals' own runs (0116), each in its folder."""
    records = Harness(root).records()
    for runs in sorted(p for folder in RUN_FOLDERS for p in (root / folder).glob("*/runs")):
        records += Harness(root, runs=runs).records()
    return records


def vault_check(root: Path) -> dict[str, Any]:
    """Criterion 2's first part from the tracked files alone: every test read in
    the audit log by a run with a tracked record is that run's one scored submission. The model
    checks' summaries aren't tracked, so their reads are left to `verify-audit`."""
    records = all_records(root)
    ids = {r.run_id for r in records}
    events = Harness(root).audit.events()
    mine = [e for e in events if e["run_id"] in ids]
    scored = {r.run_id for r in records if r.status == "scored"}
    return {"runs": len(ids), "problems": test_reads.problems(mine, scored),
            "checks": len({e["run_id"] for e in events} - ids)}  # fmt: skip
