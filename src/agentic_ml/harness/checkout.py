"""Which checkout a data folder belongs to.

The run files and the vault's audit log are tracked, so a branch built in a git worktree
 would merge its runs and test reads into main's. A worktree's data folder holds
`checkout.json`, which git doesn't track, naming two things of its own:
- **its audit log,** `data/audit-<name>.jsonl`. The worktree writes its test reads there and
  never to `data/audit.jsonl`, which stays main's as it was at the branch point. Every log in the
  folder is read, so a run's reads are found wherever it ran.
- **its run-id prefix,** `<name>-`, so its runs never share an id with main's.

In a worktree, the harness refuses to run on the repository's data folder without that file:
there is no default. The main checkout has none, and writes `data/audit.jsonl` with no prefix.
A data folder elsewhere, such as a test's, is no checkout's.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from agentic_ml.paths import AUDIT_LOG, CHECKOUT, REPO_ROOT, shown

NAME = re.compile(r"[a-z][a-z0-9]*")


class NoCheckout(RuntimeError):
    """A worktree's data folder doesn't say which checkout it is."""


@dataclass(frozen=True)
class Checkout:
    name: str | None  # None: the main checkout, or no checkout's

    @property
    def run_prefix(self) -> str:
        return f"{self.name}-" if self.name else ""

    @property
    def audit_log(self) -> str:
        return f"audit-{self.name}.jsonl" if self.name else AUDIT_LOG


def is_worktree(repo: Path = REPO_ROOT) -> bool:
    """Whether `repo` is a linked git worktree, not the main checkout."""
    found = subprocess.run(["git", "-C", str(repo), "rev-parse", "--git-dir", "--git-common-dir"],
                           capture_output=True, text=True)  # fmt: skip
    if found.returncode != 0:
        return False
    own, common = ((repo / line).resolve() for line in found.stdout.split())
    return own != common


def of(root: Path, repo: Path = REPO_ROOT) -> Checkout:
    """The checkout whose data folder `root` is."""
    path = root / CHECKOUT
    if path.is_file():
        name = json.loads(path.read_text())["name"]
        if not isinstance(name, str) or not NAME.fullmatch(name):
            raise NoCheckout(f"{shown(path)}: the name must be lowercase letters and digits")
        return Checkout(name)
    if root.resolve() == (repo / "data").resolve() and is_worktree(repo):
        raise NoCheckout(f"this is a git worktree, but {shown(path)} is missing: write "
                         '{"name": "<name>"} there first')  # fmt: skip
    return Checkout(None)


def logs(root: Path) -> list[Path]:
    """Every audit log in a data folder: main's, then each worktree's."""
    return [p for p in [root / AUDIT_LOG, *sorted(root.glob("audit-*.jsonl"))] if p.is_file()]
