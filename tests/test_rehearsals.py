"""v2's rehearsals before the freeze: what they report."""

import json
from pathlib import Path

import pytest

from agentic_ml import cli
from agentic_ml.core.run_record import RunRecord
from agentic_ml.team import dev_rehearsal, stages


def record(system: str, did: int, seed: int, score: float | None, **fields: object) -> RunRecord:
    r = RunRecord(run_id=f"{system}-{did}-s{seed}-a1", system=system, dataset_id=did, role="dev",
                  seed=seed, budget_seconds=7200, started="2026-11-22T00:00:00+00:00",
                  **fields)  # type: ignore[arg-type]  # fmt: skip
    if score is not None:
        r.status, r.score, r.scored_at = "scored", score, "2026-11-22T00:30:00+00:00"
    else:
        r.status = "failed"
    return r


def test_v2_is_compared_with_v1_on_the_same_datasets_and_seeds_a_failure_scoring_half() -> None:
    v1 = [
        record("v1.v11", 31, 0, 0.80),
        record("v1.v11", 31, 1, 0.70),
        record("v1.v11", 14, 0, 0.9),
    ]
    v2 = [record("v2", 31, 0, 0.85), record("v2", 31, 1, None)]
    found = dev_rehearsal.compare(v2, v1)
    assert found["pairs"] == 2  # 14 s0 has no v2 run
    assert found["v2_mean"] == round((0.85 + 0.5) / 2, 4)
    assert found["v1_mean"] == 0.75
    assert (found["v2_ahead"], found["v1_ahead"]) == (1, 1)
    assert found["by_dataset"] == {"31": {"v2": 0.675, "v1": 0.75}}


def test_the_rehearsal_lists_what_the_auditor_dropped_and_what_broke() -> None:
    kept = record("v2", 31, 0, 0.8, auditor={"flagged": ["late"], "dropped": ["late"],
                                             "model_calls": 4, "ended": "recorded"})  # fmt: skip
    failed = record("v2", 31, 1, None, agent_ended="out of calls")
    failed.failure = "over_budget"
    assert dev_rehearsal.drops([kept])[0]["dropped"] == ["late"]
    assert dev_rehearsal.broke([kept, failed], [kept]) == [
        f"{failed.run_id}: over_budget; out of calls"
    ]
    assert dev_rehearsal.seconds(kept) == 1800


def test_the_rehearsals_have_their_commands(capsys: pytest.CaptureFixture[str]) -> None:
    for argv, shown in (
        (["pair-stage", "--help"], "rehearse"),
        (["dev-rehearsal", "--help"], "--id"),
    ):
        with pytest.raises(SystemExit):
            cli.main(argv)
        assert shown in capsys.readouterr().out


def test_a_case_s_auditor_flag_and_agent_flag_are_kept_apart() -> None:
    """Only the auditor's flag binds: v1's agent flagging inside v2 is reported apart from it,
    for cases written before the split (one `flagged`) and after it."""
    from agentic_ml.team.cases import flags

    assert flags({"system": "v1", "flagged": True}) == (None, True)
    old_kept = {"system": "v2", "auditor_flagged": False, "flagged": True}  # cmc, 22 Nov
    old_dropped = {"system": "v2", "auditor_flagged": True, "flagged": True}
    assert (flags(old_kept), flags(old_dropped)) == ((False, True), (True, None))
    new = {"system": "v2", "auditor_flagged": False, "flagged": False, "agent_flagged": True}
    assert flags(new) == (False, True)


def write_case(folder: Path, name: str, auditor_flags: list[str], agent_flags: list[str],
               tools: list[str], **summary: object) -> None:  # fmt: skip
    case = folder / name
    for trace, flagged, calls in (("auditor/train", auditor_flags, ["audit", "record_audit"]),
                                  ("train", agent_flags, tools)):  # fmt: skip
        (case / trace).mkdir(parents=True)
        entries = [{"tool": t, "arguments": {},
                    "result": {"flagged": flagged} if t == "record_audit" else {}}
                   for t in calls]  # fmt: skip
        (case / trace / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))
    (case / "summary.json").write_text(json.dumps(
        {"system": "v2", "column": "aux_score", "committed": True, **summary}))  # fmt: skip


def test_a_rehearsal_counts_as_the_calibration_only_if_both_checks_hold(tmp_path: Path) -> None:
    run = ["audit", "record_audit", "baseline", "commit_features"]
    write_case(tmp_path, "kept", [], [], run, auditor_flagged=False, agent_flagged=False)
    write_case(tmp_path, "dropped", ["aux_score"], [], ["audit", "record_audit", "baseline"],
               auditor_flagged=True, agent_flagged=None, committed=False)  # fmt: skip
    assert stages.rehearsal_checks(tmp_path) == {"flags_apart": [], "agent_past_baseline": []}

    write_case(tmp_path, "early", [], [], ["audit", "record_audit", "commit_features"],
               auditor_flagged=False, agent_flagged=False)  # fmt: skip
    write_case(
        tmp_path, "mixed", [], ["aux_score"], run, auditor_flagged=False, agent_flagged=False
    )  # the agent's trace flags it: the record must say so
    assert stages.rehearsal_checks(tmp_path) == {"flags_apart": ["mixed"],
                                                 "agent_past_baseline": ["early"]}  # fmt: skip
