"""The sweep's fixes before v2's freeze: the preflight's checks that need the
code, the freeze-2 ids, v2's scan in its gate check, and week 11's pair analysis."""

import json
from pathlib import Path
from typing import Any

import pytest
from test_workbatch import batch, logged, setup

from agentic_ml.cli import checks as cli_checks
from agentic_ml.harness import checks, freeze, preflight
from agentic_ml.paths import V2_CRITERIA, WEEK11_PAIRS
from agentic_ml.team import checks as team_checks
from agentic_ml.team import criteria as team_criteria
from agentic_ml.team import stages


def fake_git(answers: dict[str, str]) -> preflight.Git:
    def run(*args: str) -> str:
        if args[0] in answers:
            return answers[args[0]]
        raise RuntimeError("unknown revision")

    return run


def test_uncommitted_code_is_refused() -> None:
    assert preflight.code_committed(fake_git({"status": ""})) == []
    found = preflight.code_committed(fake_git({"status": " M src/agentic_ml/paths.py\n"}))
    assert found and "src/agentic_ml/paths.py" in found[0]


def test_an_image_from_uncommitted_or_other_code_is_refused() -> None:
    same = fake_git({"diff": ""})
    assert preflight.image_from_clean_code({"commit": "abc123"}, same) == []
    assert "uncommitted code" in preflight.image_from_clean_code({"commit": "abc-dirty"}, same)[0]
    assert "no recipe" in preflight.image_from_clean_code(None, same)[0]
    other = fake_git({"diff": "src/agentic_ml/harness/runner.py\n"})
    assert "other code than HEAD" in preflight.image_from_clean_code({"commit": "abc"}, other)[0]
    assert (
        "can't be compared" in preflight.image_from_clean_code({"commit": "abc"}, fake_git({}))[0]
    )


def test_v2s_freeze_checks_need_v1_frozen_and_v2_not(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    v2 = tmp_path / "v2-freeze.json"
    monkeypatch.setattr(preflight, "V2_FREEZE", v2)
    monkeypatch.setattr(freeze, "load", lambda path=None: None if path == v2 else {"v1": 1})
    assert preflight.freeze_state(["freeze-gate-v2", "freeze-clone-v2"]) == []
    monkeypatch.setattr(freeze, "load", lambda path=None: {"frozen": True})
    assert "v2 is frozen already" in preflight.freeze_state(["freeze-gate-v2"])[0]


def test_week11_needs_the_guard_to_accept_v2_and_v1s_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []

    def require(role: str, now: object, system: str = "v1") -> None:
        asked.append(system)
        if system == "pairs-v1":
            raise freeze.NotFrozen("v2's record doesn't pin v1's frozen agent")

    monkeypatch.setattr(freeze, "require", require)
    monkeypatch.setattr(freeze, "digests", lambda: {})
    found = preflight.freeze_state(["week11"])
    assert asked == ["v2", "pairs-v1"]
    assert found == [
        "week11: the guard refuses pairs-v1: v2's record doesn't pin v1's frozen agent"
    ]


def test_openml_that_doesnt_answer_is_refused() -> None:
    def down(url: str) -> int:
        raise OSError("no route")

    assert preflight.openml_answers(lambda url: 200) == []
    assert "doesn't answer" in preflight.openml_answers(down)[0]


def test_the_preflight_finds_every_step_from_first_to_last(tmp_path: Path) -> None:
    import subprocess

    script = Path(__file__).parent.parent / "scripts" / "workbatch.sh"
    found = subprocess.run(
        ["zsh", "-c", f"eval \"$(sed -n '/^steps=(/,/)$/p' {script})\"; "
         "print -r -- ${steps[${steps[(Ie)freeze-gate-v2]},${steps[(Ie)freeze-clone-v2]}]}"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert found.stdout.split() == ["freeze-gate-v2", "freeze-leaks-v2", "freeze-clone-v2"]


def test_v2s_rerun_takes_freeze_2_ids_for_all_three_checks(tmp_path: Path) -> None:
    import subprocess

    script, environment = setup(tmp_path, V2_ROUND="2")
    (tmp_path / "scripts" / "clone-test.sh").write_text("print clone test ran\n")
    done = subprocess.run(["zsh", str(script), "freeze-gate-v2", "freeze-clone-v2"],
                          env=environment, capture_output=True, text=True, timeout=120)  # fmt: skip
    ran, told = logged(tmp_path)
    assert done.returncode == 0, told
    assert [line for line in ran if line.startswith("freeze-check")] == [
        "freeze-check gate --system v2 --id freeze-2-gate-v2",
        "freeze-check leak-suite --system v2 --id freeze-2-leak-suite-v2",
        "freeze-check clone --system v2 --id freeze-2-clone-v2",
    ]


def test_the_clone_check_is_recorded_under_the_given_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(freeze, "CHECKS", tmp_path / "freeze-checks.json")
    folder = tmp_path / "rebuilds" / "v2-20261201-010000"
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(
        json.dumps(
            {"runs": 24, "passed": 24, "exact": 24, "table_same": True, "image": {"commit": "abc"}}
        )
    )
    (folder / "digests.json").write_text(json.dumps({"v1": "d"}))
    assert checks.clone_check(tmp_path, "v2", rehearsal=False, given_id="freeze-2-clone-v2") == 0
    entry = json.loads((tmp_path / "freeze-checks.json").read_text())["measurements"][-1]
    assert (entry["id"], entry["rebuild"]) == ("freeze-2-clone-v2", "v2-20261201-010000")


def test_v2s_gate_check_scans_with_v2s_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def gate_check(*args: object, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {}

    monkeypatch.setattr(checks, "gate_check", gate_check)
    team_checks.gate_check(Path("."), Path("."), "freeze-2-gate-v2", "v2")
    assert seen["scan"] is team_criteria.score_in_prompts and seen["runs_as"] == "v2"


def case(system: str, half: str, seed: int, handled: bool | None, flagged: bool,
         kept: bool | None = None) -> dict[str, Any]:  # fmt: skip
    return {"case_id": f"{system}-{seed}-{half}", "system": system, "dataset": 14, "seed": seed,
            "level": 0.5, "wording": 0, "half": half, "handled": handled, "flagged": flagged,
            "kept": kept, "reversal": False, "laptop_seconds": 10.0, "auditor_flagged": flagged,
            "agent_flagged": False}  # fmt: skip


def test_the_pair_report_counts_unscored_pairs_and_v1s_dropped_flags() -> None:
    found = [
        case("v1", "before", 0, True, False, True),
        case("v1", "after", 0, None, False),
        case("v1", "before", 1, True, True, False),
        case("v1", "after", 1, True, True, False),
        case("v2", "before", 0, True, False, True),
        case("v2", "after", 0, True, True, False),
        case("v2", "before", 1, True, False, True),
        case("v2", "after", 1, True, True, False),
    ]
    out = stages.report(found)
    assert out["unscored_pairs"] == {"v1": 1, "v2": 0}  # v1's seed 0 never committed its after
    assert out["v1_drops_a_flagged_column"] == {"cases": ["v1-1-after", "v1-1-before"],
                                                "of_flagged": 2}  # fmt: skip
    assert out["mcnemar"]["pairs"] == 1


def test_week11s_analysis_and_v2s_benchmark_criteria_join_the_quick_check_once_written(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    names = [g[0] for g in cli_checks.derived_files()]
    assert ("the pairs' analysis" in names) == WEEK11_PAIRS.is_file()
    assert ("v2's benchmark criteria" in names) == V2_CRITERIA["benchmark"].is_file()
    pairs, crit = tmp_path / "pairs-week11.json", tmp_path / "criteria-v2.json"
    pairs.write_text("{}")
    crit.write_text("{}")
    monkeypatch.setattr(cli_checks, "WEEK11_PAIRS", pairs)
    monkeypatch.setitem(cli_checks.V2_CRITERIA, "benchmark", crit)
    groups = {g[0]: g for g in cli_checks.derived_files()}
    assert groups["the pairs' analysis"][1:] == ((pairs,), stages.week11_report)
    assert groups["v2's benchmark criteria"][1] == (crit,)
    assert list(groups)[-1] == "run-file manifest"  # the manifest last, after every file it lists


def test_v2s_freeze_steps_need_a_round_and_refuse_without_one(tmp_path: Path) -> None:
    code, ran, told = batch(tmp_path, "freeze-gate-v2", "freeze-clone-v2")
    assert code == 3 and not [line for line in ran if line.startswith("freeze-check")]
    assert any("no round" in message for _, message in told)


def test_the_round_must_be_given_and_its_ids_unused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("V2_ROUND", raising=False)
    assert "no round" in preflight.round_unused(["freeze-gate-v2"], [])[0]
    assert preflight.round_unused(["week11"], []) == []
    monkeypatch.setenv("V2_ROUND", "2")
    assert preflight.round_unused(["freeze-gate-v2", "freeze-clone-v2"], [{"id": "x"}]) == []
    used = preflight.round_unused(["freeze-gate-v2", "freeze-leaks-v2"],
                                  [{"id": "freeze-2-leak-suite-v2"}])  # fmt: skip
    assert used == ["the id freeze-2-leak-suite-v2 is recorded already: take the next round"]


def test_a_resumed_gate_check_must_have_run_this_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("V2_ROUND", "2")
    runs = tmp_path / "freeze-checks" / "freeze-2-gate-v2" / "runs"
    (runs / "a").mkdir(parents=True)
    (runs / "a" / "record.json").write_text(json.dumps({"git_commit": "abc"}))
    same, other = fake_git({"diff": ""}), fake_git({"diff": "src/agentic_ml/team/v2.py\n"})
    assert preflight.resumed_on_this_code(["freeze-gate-v2"], same, tmp_path) == []
    assert preflight.resumed_on_this_code(["freeze-gate-v2"], other, tmp_path)
    assert preflight.resumed_on_this_code(["week11"], other, tmp_path) == []
    (runs / "a" / "record.json").write_text(json.dumps({"git_commit": "abc-dirty"}))
    assert preflight.resumed_on_this_code(["freeze-gate-v2"], same, tmp_path)


def test_the_sensitivity_counts_an_uncommitted_half_as_a_miss() -> None:
    from agentic_ml.team import analysis

    found = [case("v2", "before", 0, True, False, True), case("v2", "after", 0, None, False)]
    assert analysis.handled_pairs(found) == {}
    assert analysis.handled_pairs(found, unfinished_as_misses=True) == {(14, 0, 0.5, 0): False}
    assert "mcnemar_unfinished_as_misses" in stages.report(found)


def test_v2s_freeze_takes_an_image_from_a_commit_with_the_same_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from agentic_ml.team import freeze_v2

    monkeypatch.setattr(freeze_v2.docker, "recipe", lambda: {"commit": "a" * 40})
    monkeypatch.setattr(preflight, "git", fake_git({"diff": ""}))
    freeze_v2.freeze_v2(confirm=False)
    assert "the image is built from its code: image commit aaaaaaa\n" in capsys.readouterr().out
    monkeypatch.setattr(freeze_v2.docker, "recipe", lambda: {"commit": "a" * 40 + "-dirty"})
    freeze_v2.freeze_v2(confirm=False)
    assert "NO  the image is built from its code" in capsys.readouterr().out
