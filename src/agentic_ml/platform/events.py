"""A run's progress as events, read from the files it writes.

`RunEvents` follows one run's folder: each new step in its record, each new model call in its
call logs and each new tool call in its traces becomes one event, in the order they are found.
It reads files only, opening each for a moment and closing it, so the run can't tell it is
followed, and nothing stays open between reads. It holds where it stopped in each file, so each
line is read once.

The events end once the record's status is final: scored, failed, a harness failure, or
cancelled.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentic_ml.core.run_record import UNFINISHED

# Each followed file: its path in the run's folder, and the event its lines become.
LOGS = (
    ("auditor/agent/calls.jsonl", "auditor_model_call"),
    ("auditor/train/trace.jsonl", "auditor_tool_call"),
    ("agent/calls.jsonl", "model_call"),
    ("train/trace.jsonl", "tool_call"),
)


@dataclass
class Event:
    kind: str
    data: dict[str, Any]

    def sse(self) -> str:
        """The event in the Server-Sent Events format."""
        return f"event: {self.kind}\ndata: {json.dumps(self.data, sort_keys=True)}\n\n"


@dataclass
class RunEvents:
    folder: Path
    steps_seen: int = 0
    offsets: dict[str, int] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    ended: bool = False

    def poll(self) -> list[Event]:
        """The events since the last poll; the last one is `end` once the run is final."""
        found: list[Event] = []
        record = self._record()
        if record is None:
            return found
        steps = record.get("steps", [])
        for step in steps[self.steps_seen :]:
            stamp, _, text = step.partition(" ")
            found.append(Event("step", {"at": stamp, "step": text}))
        self.steps_seen = len(steps)
        for name, kind in LOGS:
            for line in self._new_lines(name):
                self.counts[kind] = self.counts.get(kind, 0) + 1
                found.append(Event(kind, _summary(kind, self.counts[kind], line)))
        if record.get("status") not in UNFINISHED and not self.ended:
            self.ended = True
            found.append(Event("end", {"status": record.get("status"),
                                       "score": record.get("score"),
                                       "failure": record.get("failure")}))  # fmt: skip
        return found

    def _record(self) -> dict[str, Any] | None:
        path = self.folder / "record.json"
        try:
            found: dict[str, Any] = json.loads(path.read_text())
        except FileNotFoundError:
            return None
        except json.JSONDecodeError:  # replaced while read: the next poll reads it whole
            return None
        return found

    def _new_lines(self, name: str) -> list[dict[str, Any]]:
        """The whole lines added to a log since the last read; a line still being written
        waits for the next poll."""
        path = self.folder / name
        if not path.is_file():
            return []
        start = self.offsets.get(name, 0)
        with path.open("rb") as handle:
            handle.seek(start)
            chunk = handle.read()
        end = chunk.rfind(b"\n") + 1
        self.offsets[name] = start + end
        return [json.loads(line) for line in chunk[:end].splitlines() if line.strip()]


def _summary(kind: str, n: int, entry: dict[str, Any]) -> dict[str, Any]:
    """What an event says about one call: its numbers, never the model's words."""
    if kind.endswith("model_call"):
        reply = entry.get("reply", {})
        return {"n": n, "seconds": entry.get("wall_seconds"),
                "input_tokens": reply.get("input_tokens"),
                "output_tokens": reply.get("output_tokens"),
                "tool_calls": [c.get("name") for c in reply.get("tool_calls") or []]}  # fmt: skip
    result = entry.get("result", {})
    return {"n": n, "tool": entry.get("tool"), "seconds": entry.get("seconds"),
            "refused": isinstance(result, dict) and "error" in result}  # fmt: skip
