"""Append-only audit log of every test-set access (criterion 2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentic_ml.core.clock import utc_now
from agentic_ml.harness import checkout


class AuditLog:
    def __init__(self, path: Path, folder: Path | None = None) -> None:
        """Written at `path`. Read from every log in `folder`, main's and each worktree's, when
        given; else from `path` alone."""
        self.path = path
        self.folder = folder

    def record(self, event: str, **fields: Any) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as log:
            log.write(json.dumps({"ts": utc_now(), "event": event, **fields}) + "\n")

    def events(self) -> list[dict[str, Any]]:
        paths = [self.path] if self.folder is None else checkout.logs(self.folder)
        return [json.loads(line) for path in paths if path.exists()
                for line in path.read_text().splitlines() if line]  # fmt: skip
