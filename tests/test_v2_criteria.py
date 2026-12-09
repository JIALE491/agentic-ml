"""v2's criteria, dev report and freeze steps."""

import json
from pathlib import Path

import pytest
from test_workbatch import batch, commands

from agentic_ml.cli import checks
from agentic_ml.core.run_record import RunRecord
from agentic_ml.evaluation import criteria
from agentic_ml.harness import derived, rebuild
from agentic_ml.paths import V2_CRITERIA, V2_DEV
from agentic_ml.team import criteria as team_criteria
from agentic_ml.team import replay as team_replay

STEPS = [
    "2026-11-30T00:00:01+00:00 the auditor flagged nothing, in 2 model calls; "
    "the agent ended: finished",
    "2026-11-30T00:00:02+00:00 training container exited: code 0, 1 s",
    "2026-11-30T00:00:03+00:00 estimate locked",
    "2026-11-30T00:00:04+00:00 scoring container launched with the test features",
    "2026-11-30T00:00:05+00:00 scored",
]


def v2_run(root: Path, auditor_calls: int = 2, agent_calls: int = 5) -> tuple[RunRecord, Path]:
    run_dir = root / "v2-14-s0-a1"
    for name, n in (("auditor/agent/calls.jsonl", auditor_calls),
                    ("agent/calls.jsonl", agent_calls)):  # fmt: skip
        (run_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (run_dir / name).write_text("".join(json.dumps({"key": str(i)}) + "\n" for i in range(n)))
    for name in ("train/trace.jsonl", "auditor/train/trace.jsonl", "agent/transcript.json",
                 "auditor/agent/transcript.json"):  # fmt: skip
        (run_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (run_dir / name).write_text("[]\n")
    record = RunRecord(run_id=run_dir.name, system="v2", dataset_id=14, role="dev", seed=0,
                       budget_seconds=7200, started="2026-11-30T00:00:00+00:00", steps=STEPS,
                       model_calls=7, status="scored", score=0.912345678,
                       model="lfm3:1.7b")  # fmt: skip
    return record, run_dir


def test_every_prompt_before_scoring_counts_both_call_logs(tmp_path: Path) -> None:
    record, run_dir = v2_run(tmp_path)
    assert not criteria.prompts_before_scoring(record, run_dir)["before"]  # v1's: agent log only
    found = team_criteria.prompts_before_scoring(record, run_dir)
    assert found["before"] and (found["auditor_calls_logged"], found["agent_calls_logged"]) == (
        2, 5)  # fmt: skip
    record.model_calls = 6
    assert not team_criteria.prompts_before_scoring(record, run_dir)["before"]
    record.model_calls = 7
    record.steps = [STEPS[3], *STEPS[:3], STEPS[4]]  # scoring launched before the agent ended
    assert not team_criteria.prompts_before_scoring(record, run_dir)["before"]


def test_the_score_scan_reads_the_auditors_files_too(tmp_path: Path) -> None:
    record, run_dir = v2_run(tmp_path)
    (run_dir / "auditor/agent/transcript.json").write_text('[{"content": "0.9123"}]\n')
    found = team_criteria.score_in_prompts(record, run_dir)
    assert found["hits"] == {"auditor/agent/transcript.json": ["0.9123"]}
    assert found["coincidences"] == ["auditor/agent/transcript.json"] and not found["leaks"]
    (run_dir / "auditor/train/trace.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match=r"auditor/train/trace\.jsonl"):
        team_criteria.score_in_prompts(record, run_dir)


def test_v2s_leak_suite_is_read_as_v1s_criteria_code_reads_a_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "leak-suite-v2-dev.json"
    monkeypatch.setitem(team_criteria.V2_LEAK_SUITES, "dev", path)
    monkeypatch.setattr(team_criteria, "REPO_ROOT", tmp_path)
    assert team_criteria.auditor_suite("dev") is None
    row = {"leaks": 10, "caught": 9, "decoys": 10, "false_alarms": 1, "unfinished": 0}
    path.write_text(json.dumps({"datasets": [14, 23], "system": "v2", "result": row}))
    suite = team_criteria.auditor_suite("dev")
    assert suite is not None
    judged = criteria.leak_suite(suite, "v2", [14, 23])
    assert (judged["enough_caught"], judged["few_enough_false_alarms"]) == (True, True)


def test_v2s_dev_report_and_criteria_regenerate_in_the_quick_check() -> None:
    groups = [g for g in checks.derived_files() if g[1] in ((V2_DEV,), (V2_CRITERIA["dev"],))]
    assert [g[0] for g in groups] == ["v2's dev report", "v2's dev criteria"]
    kept = {p: p.read_bytes() for _, paths, _ in groups for p in paths}
    try:
        assert derived.regenerate_and_compare(groups) == {}
    finally:
        for path, content in kept.items():
            path.write_bytes(content)


def test_the_dev_report_says_v2s_dev_pass_passed() -> None:
    last = json.loads(V2_DEV.read_text())["measurements"][-1]
    assert (last["runs"], last["expected"], last["scored"], last["failed"]) == (24, 24, 24, [])
    assert last["passes"] is True


def test_the_rebuild_replays_v2s_runs_with_both_call_logs() -> None:
    assert {"v2": team_replay.replay} == rebuild.REPLAYERS


def test_v2s_gate_and_leak_checks_run_as_its_freeze_checks(tmp_path: Path) -> None:
    code, ran, told = batch(tmp_path, "freeze-gate-v2", "freeze-leaks-v2", V2_ROUND="2")
    assert code == 0, told
    checks_run = [line for line in ran if line.startswith("freeze-check")]
    assert checks_run == [
        "freeze-check gate --system v2 --id freeze-2-gate-v2",
        "freeze-check leak-suite --system v2 --id freeze-2-leak-suite-v2",
    ]
    assert "freeze-check" in commands(ran)


def test_a_failed_v2_gate_check_skips_its_leak_check(tmp_path: Path) -> None:
    code, ran, _ = batch(
        tmp_path, "freeze-gate-v2", "freeze-leaks-v2", codes="freeze-check=2", V2_ROUND="2"
    )
    assert code == 3
    assert [line.split()[1] for line in ran if line.startswith("freeze-check")] == ["gate"]
