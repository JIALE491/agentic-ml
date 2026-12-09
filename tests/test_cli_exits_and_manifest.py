"""The CLI's exits and the manifest: a usage error has its own exit code, a refusal goes to stderr
with exit 1, a busy container is a refusal, every folder of runs is read alike, `replay` replays a
v2 run as v2, and the manifest never leaves a damaged record out."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from agentic_ml import cli
from agentic_ml.core.run_record import UNFINISHED, RunRecord
from agentic_ml.harness import derived, rebuild, replay, steps
from agentic_ml.harness.runner import Harness, HarnessBusy
from agentic_ml.paths import REPO_ROOT, RUN_FOLDERS
from agentic_ml.sandbox import docker


def _record(run_id: str) -> RunRecord:
    return RunRecord(run_id=run_id, system="lgbm", dataset_id=31, role="dev", seed=0,
                     budget_seconds=900, started="2026-11-07T00:00:00+00:00")  # fmt: skip


def test_a_usage_error_exits_with_its_own_code_not_recordeds() -> None:
    with pytest.raises(SystemExit) as stopped:
        cli.main(["run", "--no-such-flag"])
    assert stopped.value.code == steps.USAGE != steps.RECORDED


@pytest.mark.parametrize(
    "error", [HarnessBusy("another harness is running"), docker.ContainerBusy("a container runs")]
)
def test_a_refusal_goes_to_stderr_with_exit_1(
    error: Exception, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refused(args: Any) -> int:
        raise error

    monkeypatch.setitem(cli.COMMANDS, "summary", ("", refused))
    assert cli.main(["summary"]) == 1
    out, err = capsys.readouterr()
    assert out == "" and str(error) in err and "wait for it to finish" in err


def test_every_folder_of_runs_is_read_alike(tmp_path: Path) -> None:
    folders = [tmp_path / "runs", *(tmp_path / f / "check-1" / "runs" for f in RUN_FOLDERS)]
    for n, folder in enumerate(folders):
        _record(f"lgbm-31-s0-a{n + 1}").save(folder / f"lgbm-31-s0-a{n + 1}" / "record.json")
    found = sorted(r.run_id for r in derived.all_records(tmp_path))
    assert found == [f"lgbm-31-s0-a{n + 1}" for n in range(len(folders))]


def test_verify_audit_reads_the_same_records_as_the_vault_check() -> None:
    source = (REPO_ROOT / "src" / "agentic_ml" / "cli" / "checks.py").read_text()
    body = source[source.index("def cmd_verify_audit") :].split("\ndef ")[0]
    assert "derived.all_records(root)" in body and "harness.records()" not in body


def test_replay_replays_a_v2_run_with_v2s_replayer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    used: list[str] = []

    def v2_replayer(record: RunRecord, *args: Any) -> dict[str, Any]:
        used.append(record.run_id)
        raise replay.CannotReplay("stopped here by the test")

    monkeypatch.setitem(rebuild.REPLAYERS, "v2", v2_replayer)
    monkeypatch.setattr(Harness, "locked", lambda self: _Held(self))
    monkeypatch.setattr("agentic_ml.agents.ollama.unload_all", lambda: [])
    monkeypatch.setattr(docker, "recipe", lambda *a, **k: {})
    cli.main(["replay", "--run", "v2-38-s1-a1"])
    assert used == ["v2-38-s1-a1"]
    assert "stopped here by the test" in capsys.readouterr().out


class _Held:
    def __init__(self, harness: Harness) -> None:
        self.harness = harness

    def __enter__(self) -> Harness:
        return self.harness

    def __exit__(self, *exc: object) -> None:
        return None


def _manifest() -> ModuleType:
    spec = importlib.util.spec_from_file_location("manifest", REPO_ROOT / "scripts" / "manifest.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_manifest_treats_every_unfinished_status_as_running(tmp_path: Path) -> None:
    manifest = _manifest()
    assert manifest.UNFINISHED == UNFINISHED
    run = tmp_path / "lgbm-31-s0-a1"
    (run / "train").mkdir(parents=True)
    for status, going in (("started", True), ("estimate_locked", True), ("scored", False)):
        (run / "record.json").write_text(json.dumps({"status": status}))
        assert manifest.running(run / "train" / "trace.jsonl") is going, status


def test_the_manifest_stops_at_a_damaged_record_instead_of_leaving_it_out(tmp_path: Path) -> None:
    manifest = _manifest()
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "record.json").write_text("{ cut off")
    with pytest.raises(SystemExit, match="isn't a readable run record"):
        manifest.running(tmp_path / "run" / "trace.jsonl")
