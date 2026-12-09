"""Write the SHA-256 manifest of the run records, call logs and tool traces, the vault's audit log,
the agent runs' transcripts and the clone
tests' summaries.

Every results commit carries registry/data-manifest.sha256 with the run files it tracks: one line
per file, as `shasum -a 256` writes them, so `shasum -a 256 -c registry/data-manifest.sha256`
checks a copy of data/ against it, and `agentic-ml rebuild` checks it first. It holds every
record.json, calls.jsonl and trace.jsonl under data/, except those of a run still going (its
record says "started"), and data/audit.jsonl with each worktree's data/audit-<name>.jsonl
: the files git tracks there.

    uv run python scripts/manifest.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "registry" / "data-manifest.sha256"
FILES = ("record.json", "calls.jsonl", "trace.jsonl")
AUDIT = DATA / "audit.jsonl"  # the vault's log of every test-set access
UNFINISHED = ("started", "estimate_locked")  # core/run_record.py's; a test checks they agree
EXTRA = (
    "runs/*/agent/transcript.json",
    "runs/*/auditor/agent/transcript.json",
    "freeze-checks/*/runs/*/agent/transcript.json",
    "freeze-checks/*/runs/*/auditor/agent/transcript.json",
    "rebuilds/*/summary.json",
    "rebuilds/*/digests.json",
    "ablation-checks/*/runs/*/agent/transcript.json",
    "rebuilds/*/release.json",
    "rebuilds/*/table.json",
    "v2-trials/*/summary.json",
    "v2-trials/*/agent/transcript.json",
    "v2-trials/*/auditor/agent/transcript.json",
    "pairs/*/*/summary.json",
    "pairs/*/*/agent/transcript.json",
    "pairs/*/*/auditor/agent/transcript.json",
    "dev-rehearsals/*/runs/*/agent/transcript.json",
    "dev-rehearsals/*/runs/*/auditor/agent/transcript.json",
)


def running(path: Path) -> bool:
    """Whether the file belongs to a run that is still going."""
    for folder in path.parents:
        if folder == DATA:
            return False
        record = folder / "record.json"
        if record.is_file():
            # A record is saved by replacing it whole, so one that doesn't parse is damaged, not
            # being written: that is an error, never a run left out.
            try:
                status = json.loads(record.read_text()).get("status")
            except json.JSONDecodeError as error:
                raise SystemExit(f"{record} isn't a readable run record: {error}") from None
            return status in UNFINISHED
    return False


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    paths = sorted(p for name in FILES for p in DATA.rglob(name) if p.is_file())
    paths += sorted(p for pattern in EXTRA for p in DATA.glob(pattern) if p.is_file())
    kept = [p for p in paths if not running(p)]
    going = len(paths) - len(kept)
    kept += [AUDIT] if AUDIT.is_file() else []
    kept += sorted(DATA.glob("audit-*.jsonl"))  # each worktree's own log
    lines = [f"{sha256(p)}  {p.relative_to(ROOT)}" for p in kept]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{OUT.relative_to(ROOT)}: {len(kept)} files, {going} of runs going")
    return 0


if __name__ == "__main__":
    sys.exit(main())
