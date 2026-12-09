"""The batch script, run against fake commands: what runs, what is skipped, and what it says.
No model, container or notification is involved."""

import os
import shutil
import signal
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from agentic_ml.paths import REPO_ROOT

pytestmark = pytest.mark.skipif(shutil.which("zsh") is None, reason="the batch script is zsh")

FAKES = {
    # uv: each agentic-ml command is logged, and fails with FAKE_CODES' code if it names it
    "uv": """#!/bin/bash
if [[ $1 == run && $2 == python ]]; then
  case "$4 $5" in
    *host.load*) echo "free memory 2000 MB, swap in use 100 MB" ;;
    *load_datasets*) echo "14 23 31 151 1489 1494 40966 40975" ;;
    *model-pick*) echo "${FAKE_TOO_FEW:-False}" ;;
    *flaml-under-load*) echo "${FAKE_WITHIN:-True}" ;;
  esac
  exit 0
fi
shift 2
echo "$*" >> "$FAKE_CALLS"
if [[ $1 == "$FAKE_HANG" ]]; then  # until the test lets it go
  while [[ ! -e $FAKE_RELEASE ]]; do sleep 0.1; done
fi
for pair in $FAKE_CODES; do
  if [[ ${pair%%=*} == "$1" ]]; then echo "fake $1 says why"; exit "${pair#*=}"; fi
done
echo "fake $1 done"
""",
    "curl": "#!/bin/bash\nexit 0\n",  # Ollama answers
    "git": "#!/bin/bash\n[[ $1 == rev-parse ]] && echo abc1234\nexit 0\n",
    "osascript": '#!/bin/bash\ncat > /dev/null\necho "$2|$3" >> "$FAKE_NOTES"\n',
}


def batch(tmp_path: Path, *args: str, codes: str = "", **env: str) -> tuple[int, list, list]:
    """Runs a copy of the script; returns its exit code, the commands it ran, and the
    notifications it sent, as (title, message)."""
    script, environment = setup(tmp_path, codes, **env)
    done = subprocess.run(
        ["zsh", str(script), *args], env=environment, capture_output=True, text=True, timeout=120
    )
    return done.returncode, *logged(tmp_path)


def logged(tmp_path: Path) -> tuple[list, list]:
    calls, notes = tmp_path / "calls.log", tmp_path / "notes.log"
    ran = calls.read_text().splitlines() if calls.exists() else []
    ran = [line for line in ran if not line.startswith("batch-claim")]  # the laptop's claim
    lines = notes.read_text().splitlines() if notes.exists() else []
    return ran, [tuple(line.split("|", 1)) for line in lines]


def setup(tmp_path: Path, codes: str = "", **env: str) -> tuple[Path, dict[str, str]]:
    (tmp_path / "scripts").mkdir()
    for name in ("workbatch.sh", "notify.sh"):
        shutil.copy(REPO_ROOT / "scripts" / name, tmp_path / "scripts" / name)
    fakes = tmp_path / "bin"
    fakes.mkdir()
    for name, text in FAKES.items():
        (fakes / name).write_text(text)
        (fakes / name).chmod(0o755)
    environment = {
        "PATH": f"{fakes}:/usr/bin:/bin",
        "HOME": os.environ.get("HOME", str(tmp_path)),
        "FAKE_CALLS": str(tmp_path / "calls.log"),
        "FAKE_NOTES": str(tmp_path / "notes.log"),
        "FAKE_CODES": codes,
        "FAKE_RELEASE": str(tmp_path / "release"),
        **env,
    }
    return tmp_path / "scripts" / "workbatch.sh", environment


def commands(ran: list[str]) -> list[str]:
    return [line.split()[0] for line in ran]


def test_the_batch_claims_the_laptop_first_and_releases_it_last(tmp_path: Path) -> None:
    code, _, _ = batch(tmp_path, "leaks", "report")
    raw = (tmp_path / "calls.log").read_text().splitlines()
    assert code == 0
    assert raw[0].startswith("batch-claim --pid") and raw[-1].endswith("--release")


def test_a_batch_another_checkout_holds_stops_this_one_before_any_step(tmp_path: Path) -> None:
    code, ran, _ = batch(tmp_path, "margin", "margin", codes="batch-claim=1")
    assert code == 1
    assert commands(ran) == []


EVERY_STEP = [
    "memory-mode", "model-checks", "model-checks", "pick-model", "ollama-probe", *["run"] * 18,
    "verify-audit", "replay", "phase2-case", "flaml-repeats", "dev-baselines", "dev-baselines",
    "dev-results", "margin",
]  # fmt: skip


def test_every_step_runs_in_order_when_none_fails(tmp_path: Path) -> None:
    code, ran, told = batch(tmp_path)
    assert code == 0
    assert commands(ran) == EVERY_STEP
    assert told == [("Batch finished", "Every step ran.")]


def test_a_failed_memory_test_skips_the_model_steps_and_the_rest_still_runs(
    tmp_path: Path,
) -> None:
    code, ran, told = batch(tmp_path, codes="memory-mode=1")
    assert code == 3
    assert commands(ran) == [
        "memory-mode", "flaml-repeats", "dev-baselines", "dev-baselines", "dev-results", "margin",
    ]  # fmt: skip
    assert "--systems flaml nollm" in ran[2]
    # told at once, and again when the batch stops, with the step and the reason
    assert told[0][0] == "Batch step memory failed"
    assert told[0][1].startswith("fake memory-mode says why")
    assert told[-1][0] == "Batch stopped"
    assert told[-1][1] == "memory failed: fake memory-mode says why Ran: flaml, reruns, margin."


def test_a_crashed_gate_run_skips_what_needs_the_runs_but_not_the_case(tmp_path: Path) -> None:
    code, ran, told = batch(tmp_path, codes="run=1")
    assert code == 3
    assert commands(ran) == [
        "memory-mode", "model-checks", "model-checks", "pick-model", "ollama-probe", "run",
        "phase2-case", "flaml-repeats", "dev-baselines", "dev-baselines", "dev-results", "margin",
    ]  # fmt: skip
    assert told[-1][1].startswith("runs failed: v1 on 151, seed 0: fake run says why")


def test_a_stop_rule_at_the_pick_skips_the_pilot(tmp_path: Path) -> None:
    code, ran, told = batch(tmp_path, FAKE_TOO_FEW="True")
    assert code == 3
    assert "run" not in commands(ran) and "phase2-case" not in commands(ran)
    assert told[-1][1].startswith("pick stopped: the pick finished fewer than 2 of its 3 checks")


def test_negative_results_are_recorded_for_the_gate_and_the_batch_goes_on(
    tmp_path: Path,
) -> None:
    code, ran, told = batch(tmp_path, codes="verify-audit=2 replay=2 run=2")
    assert code == 0
    assert commands(ran) == EVERY_STEP
    assert told == [("Batch finished", "Every step ran. To check for the gate: verify-audit "
                     "found problems; the replay didn't match.")]  # fmt: skip


def test_flaml_over_the_limit_reruns_only_the_no_llm_baseline_and_the_margin_waits(
    tmp_path: Path,
) -> None:
    code, ran, told = batch(tmp_path, "flaml", codes="flaml-repeats=2")
    assert code == 3
    assert commands(ran) == ["flaml-repeats", "dev-baselines", "dev-baselines"]
    assert all("--systems nollm" in line for line in ran[1:])
    assert told[-1][1].startswith("flaml stopped: FLAML's spread is over the limit")


def test_a_pause_stops_before_the_next_step_and_says_how_to_go_on(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "PAUSE").touch()
    code, ran, told = batch(tmp_path, "checks")
    assert (code, ran) == (4, [])
    assert told == [("Batch paused", "Paused before checks. Remove data/PAUSE, then run "
                     "scripts/workbatch.sh checks.")]  # fmt: skip


def test_a_resumed_batch_reads_flamls_recorded_result(tmp_path: Path) -> None:
    code, ran, told = batch(tmp_path, "reruns", FAKE_WITHIN="False")
    assert code == 3
    assert commands(ran) == ["dev-baselines", "dev-baselines"]  # no FLAML, and no margin
    assert told[-1][1].startswith("margin skipped: it needs flaml, which stopped")


def until(condition: Callable[[], bool], seconds: float = 10) -> bool:
    end = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > end:
            return False
        time.sleep(0.1)
    return True


def test_a_killed_batch_says_so_at_once_and_stops_when_its_command_ends(tmp_path: Path) -> None:
    script, environment = setup(tmp_path, FAKE_HANG="memory-mode")
    batch = subprocess.Popen(["zsh", str(script)], env=environment, stdout=subprocess.DEVNULL)
    try:
        assert until(lambda: bool(logged(tmp_path)[0]))
        time.sleep(1)  # until the script waits on the command
        batch.send_signal(signal.SIGTERM)
        assert until(lambda: bool(logged(tmp_path)[1]), seconds=5)  # told at once
        assert batch.poll() is None  # while memory-mode still runs
        assert logged(tmp_path)[1] == [("Batch killed", "It was killed during memory. The "
                                        "command it was running goes on to its end, and then "
                                        "the batch stops.")]  # fmt: skip
        (tmp_path / "release").touch()
        assert batch.wait(timeout=10) == 143
        assert logged(tmp_path)[0] == ["memory-mode"]  # nothing after it ran
    finally:
        (tmp_path / "release").touch()
        if batch.poll() is None:
            batch.kill()


def test_the_gate_runs_for_v1s_current_version_and_the_batch_stops_after_the_last_step_named(
    tmp_path: Path,
) -> None:
    code, ran, told = batch(tmp_path, "memory", "case")
    assert code == 0
    assert commands(ran) == EVERY_STEP[: EVERY_STEP.index("phase2-case") + 1]
    assert told == [("Batch finished", "Every step ran.")]


def test_with_no_steps_after_it_a_failure_promises_nothing_more(tmp_path: Path) -> None:
    code, ran, told = batch(tmp_path, "memory", "case", codes="memory-mode=1")
    assert (code, commands(ran)) == (3, ["memory-mode"])
    assert told[0] == ("Batch step memory failed", "fake memory-mode says why Steps that need it "
                       "are skipped.")  # fmt: skip


def test_a_step_range_that_runs_backwards_is_refused(tmp_path: Path) -> None:
    code, ran, told = batch(tmp_path, "case", "memory")
    assert (code, ran, told) == (1, [], [])


def test_v1s_development_steps_run_the_leak_suite_then_v1_on_every_dev_dataset(
    tmp_path: Path,
) -> None:
    code, ran, told = batch(tmp_path, "leaks", "report")
    assert code == 0
    assert commands(ran) == ["leak-suite", "leak-suite", *["run"] * 48, "v1-dev"]
    assert {line.split()[4] for line in ran if line.startswith("run")} == {
        "14", "23", "31", "151", "1489", "1494", "40966", "40975",
    }  # fmt: skip
    assert told == [("Batch finished", "Every step ran.")]


def test_a_failed_leak_suite_leaves_v1s_dev_runs_for_later(tmp_path: Path) -> None:
    code, ran, told = batch(tmp_path, "leaks", "report", codes="leak-suite=1")
    assert (code, commands(ran)) == (3, ["leak-suite"])
    assert told[-1][1].startswith("leaks failed: fake leak-suite says why")


def test_the_validation_suite_runs_on_its_own(tmp_path: Path) -> None:
    code, ran, told = batch(tmp_path, "validation", "validation")
    assert code == 0
    assert ran == ["leak-suite --suite validation"] * 2
    assert told == [("Batch finished", "Every step ran.")]


def test_v2s_dev_pass_runs_v2_on_every_dev_dataset_and_a_failed_run_fails_it(
    tmp_path: Path,
) -> None:
    code, ran, told = batch(tmp_path, "dev-v2", "dev-v2")
    assert code == 0
    runs = [line for line in ran if line.startswith("run")]
    assert len(runs) == 48 and all("--system v2" in line for line in runs)
    assert len({(line.split()[4], line.split()[6]) for line in runs}) == 24  # 8 datasets, 3 seeds
    assert told == [("Batch finished", "Every step ran.")]
    (tmp_path / "f").mkdir()
    code, _, told = batch(tmp_path / "f", "dev-v2", "dev-v2", codes="run=2")
    assert code == 3 and "failed" in told[-1][1]
