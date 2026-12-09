"""Compare two runs under the replay rule and print PASS or the first
difference: the run, the file, the line or call number, and the field.

    uv run python scripts/compare_runs.py <run folder> <other run folder>

A run folder is a run's, or a replay's, as the harness writes it. The comparison is exact, with no
tolerance. Only the fields the rule lists may differ: when, where and how fast a run happened,
and which code, package or model versions it ran on. Every other field must be identical.

- **record.json**, if both folders hold one: the whole record, apart from the listed fields, and
  each step without its timestamp. A replay writes no record, so it is compared without.
- **agent/calls.jsonl**, and v2's auditor/agent/calls.jsonl: every call, apart from
  `wall_seconds` and the reply's `seconds` and `load_seconds`. The `key` is compared: it is the
  request.
- **train/trace.jsonl**, and v2's auditor/train/trace.jsonl: every tool call, apart from
  `cv_seconds`, `seconds` and `elapsed` beside its result. The whole result is compared.
- **agent/transcript.json**, and v2's: identical, where both hold one.
- **train/estimate.json**, where both hold one: apart from `finish_seconds` and
  `peak_memory_mb`.
- **train/model.joblib**, where both hold one: byte for byte. It isn't tracked, so a fresh
  clone has none to compare.

The call logs and traces must be in both folders; the other files only where both have them.

Exit codes: 0 PASS, 1 a difference, 2 a folder can't be compared.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

RECORD_FIELDS = {
    "started", "estimate_locked_at", "scored_at", "estimate_sha256",
    "train_seconds", "model_seconds", "reload_seconds", "finished_within_budget",
    "peak_memory_mb", "swapouts", "open_apps_mb", "memory_mode", "unloads", "model_reloads",
    "git_commit", "image_id", "image_recipe", "code_digest", "ollama_version", "model_digest",
}  # fmt: skip
AUDITOR_FIELDS = {"model_seconds", "seconds"}  # in a v2 record's `auditor`
CALL_FIELDS = {"wall_seconds"}
REPLY_FIELDS = {"seconds", "load_seconds"}
TRACE_FIELDS = {"cv_seconds", "seconds", "elapsed"}  # beside `result`, never inside it
ESTIMATE_FIELDS = {"finish_seconds", "peak_memory_mb"}
LOGS = ("agent/calls.jsonl", "auditor/agent/calls.jsonl")
TRACES = ("train/trace.jsonl", "auditor/train/trace.jsonl")
TRANSCRIPTS = ("agent/transcript.json", "auditor/agent/transcript.json")


class CannotCompare(ValueError):
    pass


def first_difference(a: Any, b: Any, where: str) -> str | None:
    """The path of the first field where two JSON values differ, exactly, or None."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b), key=str):
            if key not in a or key not in b:
                return f"{where}.{key}: only in the {'first' if key in a else 'second'}"
            found = first_difference(a[key], b[key], f"{where}.{key}")
            if found:
                return found
        return None
    if isinstance(a, list) and isinstance(b, list):
        for i, (x, y) in enumerate(zip(a, b, strict=False)):
            found = first_difference(x, y, f"{where}[{i}]")
            if found:
                return found
        return None if len(a) == len(b) else f"{where}: {len(a)} items, then {len(b)}"
    if type(a) is not type(b) or a != b:
        return f"{where}: {a!r}, then {b!r}"
    return None


def without(entry: dict[str, Any], fields: set[str]) -> dict[str, Any]:
    return {k: v for k, v in entry.items() if k not in fields}


def record_view(record: dict[str, Any]) -> dict[str, Any]:
    view = without(record, RECORD_FIELDS)
    view["steps"] = [step.split(" ", 1)[1] if " " in step else "" for step in record["steps"]]
    if isinstance(record.get("auditor"), dict):
        view["auditor"] = without(record["auditor"], AUDITOR_FIELDS)
    return view


def call_view(entry: dict[str, Any]) -> dict[str, Any]:
    view = without(entry, CALL_FIELDS)
    if isinstance(entry.get("reply"), dict):
        view["reply"] = without(entry["reply"], REPLY_FIELDS)
    return view


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def compare_lines(first: Path, second: Path, name: str, view: Any, what: str) -> str | None:
    a, b = lines(first / name), lines(second / name)
    for n, (x, y) in enumerate(zip(a, b, strict=False), start=1):
        found = first_difference(view(x), view(y), what)
        if found:
            return f"{name}, {what} {n}: {found}"
    if len(a) != len(b):
        return f"{name}: {len(a)} {what}s, then {len(b)}"
    return None


def compare(first: Path, second: Path) -> str | None:
    """The first difference between two run folders under the replay rule, or None."""
    for name in (LOGS[0], TRACES[0]):
        for folder in (first, second):
            if not (folder / name).is_file():
                raise CannotCompare(f"{folder} has no {name}")
    both = [n for n in (*LOGS[1:], *TRACES[1:]) if (first / n).is_file() or (second / n).is_file()]
    for name in both:  # v2's auditor: in both folders or in neither
        if not ((first / name).is_file() and (second / name).is_file()):
            return f"{name}: in only one of the two"
    for name in (*LOGS, *TRACES):
        if name in LOGS[:1] + TRACES[:1] or name in both:
            is_log = name in LOGS
            found = compare_lines(first, second, name,
                                  call_view if is_log else lambda e: without(e, TRACE_FIELDS),
                                  "call" if is_log else "tool call")  # fmt: skip
            if found:
                return found
    shared = [n for n in ("record.json", *TRANSCRIPTS, "train/estimate.json")
              if (first / n).is_file() and (second / n).is_file()]  # fmt: skip
    for name in shared:
        a, b = (json.loads((f / name).read_text()) for f in (first, second))
        if name == "record.json":
            a, b = record_view(a), record_view(b)
        elif name.endswith("estimate.json"):
            a, b = without(a, ESTIMATE_FIELDS), without(b, ESTIMATE_FIELDS)
        found = first_difference(a, b, name.rsplit("/", 1)[-1].split(".")[0])
        if found:
            return f"{name}: {found}"
    a, b = first / "train" / "model.joblib", second / "train" / "model.joblib"
    if a.is_file() and b.is_file() and a.read_bytes() != b.read_bytes():
        return "train/model.joblib: the files differ"
    return None


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.split("\n\n")[1])
        return 2
    first, second = (Path(a) for a in argv)
    try:
        found = compare(first, second)
    except CannotCompare as error:
        print(f"cannot compare: {error}")
        return 2
    if found is None:
        print("PASS")
        return 0
    print(f"{first.name}: {found}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
