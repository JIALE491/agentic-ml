"""One harness and one batch at a time on the laptop, across checkouts."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agentic_ml.harness import machine

MAIN, V2 = Path("/work/main"), Path("/work/v2")


def dead_pid() -> int:
    done = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                          capture_output=True, text=True, check=True)  # fmt: skip
    return int(done.stdout)


def test_two_checkouts_never_run_a_harness_at_once() -> None:
    with (
        machine.run_lock(MAIN),
        pytest.raises(machine.Busy, match="/work/main"),
        machine.run_lock(V2),
    ):
        pass
    with machine.run_lock(V2):  # free again once the first ends
        pass


def test_another_checkouts_batch_keeps_a_harness_out_between_its_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    machine.claim_batch(MAIN, os.getpid())
    with machine.run_lock(MAIN):  # the batch's own checkout
        pass
    with pytest.raises(machine.Busy, match="a batch of /work/main"), machine.run_lock(V2):
        pass
    monkeypatch.setenv(machine.BATCH_ENV, str(os.getpid()))
    with machine.run_lock(Path("/tmp/a-clone-of-main")):  # a clone the batch's step made
        pass
    with pytest.raises(machine.Busy):
        machine.claim_batch(V2, os.getpid() + 1)
    machine.release_batch(os.getpid())
    machine.claim_batch(V2, os.getpid())


def test_a_batch_claim_whose_process_ended_is_stale() -> None:
    (machine.place() / "batch.json").write_text(json.dumps({"checkout": str(MAIN),
                                                            "pid": dead_pid()}))  # fmt: skip
    assert machine.batch_claim() is None
    with machine.run_lock(V2):
        pass


def test_the_lock_lives_outside_any_data_folder() -> None:
    assert "data" not in machine.place().parts
