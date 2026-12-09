"""scripts/compare_runs.py: two runs under the replay rule."""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from agentic_ml.paths import REPO_ROOT

SCRIPT = REPO_ROOT / "scripts" / "compare_runs.py"
spec = importlib.util.spec_from_file_location("compare_runs", SCRIPT)
assert spec is not None and spec.loader is not None
compare_runs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_runs)

RUN = REPO_ROOT / "data" / "runs" / "v1.v11-14-s0-a1"  # one of v1.v13's dev runs
GATE = REPO_ROOT / "data" / "freeze-checks" / "freeze-1-gate-v1.v13"
TRACKED = ("record.json", "agent/calls.jsonl", "agent/transcript.json", "train/trace.jsonl")


def copy(run: Path, to: Path) -> Path:
    for name in TRACKED:
        if (run / name).is_file():
            (to / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(run / name, to / name)
    return to


def edit(path: Path, change: Any) -> None:
    if path.suffix == ".jsonl":
        entries = [json.loads(line) for line in path.read_text().splitlines()]
        change(entries)
        path.write_text("".join(json.dumps(e) + "\n" for e in entries))
    else:
        found = json.loads(path.read_text())
        change(found)
        path.write_text(json.dumps(found))


def test_a_run_against_itself_passes(tmp_path: Path) -> None:
    assert compare_runs.compare(RUN, copy(RUN, tmp_path / "copy")) is None


@pytest.mark.parametrize(
    "name, change",
    [
        ("record.json", lambda r: r.update(started="2027-01-01T00:00:00+00:00",
                                           model_seconds=1.0, image_id="other")),
        ("record.json", lambda r: r.update(steps=["2027-01-01T00:00:00+00:00 " + s.split(" ", 1)[1]
                                                  for s in r["steps"]])),
        ("agent/calls.jsonl", lambda c: c[0].update(wall_seconds=99.0)),
        ("agent/calls.jsonl", lambda c: c[0]["reply"].update(seconds=99.0, load_seconds=9.0)),
        ("train/trace.jsonl", lambda t: t[-1].update(seconds=99.0, elapsed=99.0)),
    ],
)  # fmt: skip
def test_only_an_allowed_field_changed_passes(tmp_path: Path, name: str, change: Any) -> None:
    other = copy(RUN, tmp_path / "copy")
    edit(other / name, change)
    assert compare_runs.compare(RUN, other) is None


@pytest.mark.parametrize(
    "name, change, where",
    [
        ("record.json", lambda r: r.update(score=r["score"] + 1e-9), "record.json: record.score"),
        ("record.json", lambda r: r.update(estimate=r["estimate"] - 1e-9),
         "record.json: record.estimate"),
        ("record.json", lambda r: r.update(max_prompt_tokens=1), "record.max_prompt_tokens"),
        ("agent/calls.jsonl", lambda c: c[2].update(key="0" * 64), "agent/calls.jsonl, call 3"),
        ("agent/calls.jsonl", lambda c: c[1]["reply"].update(output_tokens=1), "call 2"),
        ("train/trace.jsonl", lambda t: t[0]["result"].update(rows=-1),
         "train/trace.jsonl, tool call 1: tool call.result.rows"),
    ],
)  # fmt: skip
def test_a_scored_field_changed_fails_and_is_named(
    tmp_path: Path, name: str, change: Any, where: str
) -> None:
    other = copy(RUN, tmp_path / "copy")
    edit(other / name, change)
    found = compare_runs.compare(RUN, other)
    assert found is not None and where in found


def test_the_script_prints_pass_or_the_difference(tmp_path: Path) -> None:
    other = copy(RUN, tmp_path / "copy")

    def run() -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, str(SCRIPT), str(RUN), str(other)],
                              capture_output=True, text=True)  # fmt: skip

    passed = run()
    assert (passed.returncode, passed.stdout) == (0, "PASS\n")
    edit(other / "record.json", lambda r: r.update(agent_ended="stuck"))
    failed = run()
    assert failed.returncode == 1
    assert failed.stdout.startswith(f"{RUN.name}: record.json: record.agent_ended")


@pytest.mark.skipif(not (GATE / "replay").is_dir(), reason="the freeze check's replay is local")
def test_the_freeze_checks_run_and_its_replay_pass() -> None:
    [replayed] = sorted((GATE / "replay").iterdir())
    assert compare_runs.compare(GATE / "runs" / replayed.name, replayed) is None
