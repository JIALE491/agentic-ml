"""A worktree's own audit log and run-id prefix."""

import json
import subprocess
from pathlib import Path

import pytest

from agentic_ml.harness import checkout, runner
from agentic_ml.harness.audit import AuditLog
from agentic_ml.harness.runner import Harness


def git(*args: str, at: Path) -> None:
    subprocess.run(["git", "-C", str(at), *args], check=True, capture_output=True)


def repo_and_worktree(tmp_path: Path) -> tuple[Path, Path]:
    main, linked = tmp_path / "main", tmp_path / "linked"
    main.mkdir()
    git("init", "-q", at=main)
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "0",
        at=main)  # fmt: skip
    git("worktree", "add", "-q", "--detach", str(linked), at=main)
    for repo in (main, linked):
        (repo / "data").mkdir()
    return main, linked


def test_the_main_checkout_writes_main_s_log_with_no_prefix(tmp_path: Path) -> None:
    main, _ = repo_and_worktree(tmp_path)
    assert not checkout.is_worktree(main)
    mine = checkout.of(main / "data", repo=main)
    assert (mine.run_prefix, mine.audit_log) == ("", "audit.jsonl")


def test_a_worktree_without_its_record_is_refused_not_given_main_s_log(tmp_path: Path) -> None:
    _, linked = repo_and_worktree(tmp_path)
    assert checkout.is_worktree(linked)
    with pytest.raises(checkout.NoCheckout, match=r"checkout\.json is missing"):
        checkout.of(linked / "data", repo=linked)
    (linked / "data" / "checkout.json").write_text(json.dumps({"name": "wt"}))
    mine = checkout.of(linked / "data", repo=linked)
    assert (mine.run_prefix, mine.audit_log) == ("wt-", "audit-wt.jsonl")


def test_a_data_folder_outside_the_repository_is_no_checkout_s(tmp_path: Path) -> None:
    _, linked = repo_and_worktree(tmp_path)
    assert checkout.of(tmp_path, repo=linked) == checkout.Checkout(None)


@pytest.mark.parametrize("name", ["", "WT", "w-t", "1wt", 7])
def test_a_name_that_would_make_an_unclear_run_id_is_refused(tmp_path: Path, name: object) -> None:
    (tmp_path / "checkout.json").write_text(json.dumps({"name": name}))
    with pytest.raises(checkout.NoCheckout, match="lowercase"):
        checkout.of(tmp_path)


def test_a_worktree_writes_only_its_own_log_and_reads_every_log(tmp_path: Path) -> None:
    (tmp_path / "audit.jsonl").write_text(
        json.dumps({"event": "labels_read", "run_id": "a"}) + "\n"
    )
    main_before = (tmp_path / "audit.jsonl").read_bytes()
    log = AuditLog(tmp_path / "audit-wt.jsonl", folder=tmp_path)
    log.record("labels_read", run_id="wt-b")
    assert (tmp_path / "audit.jsonl").read_bytes() == main_before
    assert [e["run_id"] for e in log.events()] == ["a", "wt-b"]


def test_a_worktree_s_runs_take_its_prefix_before_a_check_s(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(runner, "_image_id", lambda: None)  # no Docker needed
    monkeypatch.setattr(runner.docker, "recipe", lambda: None)
    (tmp_path / "checkout.json").write_text(json.dumps({"name": "wt"}))
    harness = Harness(tmp_path, prefix="rehearsal-1-gate-v2-")
    assert harness.prefix == "wt-rehearsal-1-gate-v2-"
    assert harness.audit.path == tmp_path / "audit-wt.jsonl"
