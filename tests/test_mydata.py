"""Any dataset, beside the benchmark: data-add's checks, its sealed split, the
descriptions through v2.strip's rule, the budget, and the swap data-run makes."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agentic_ml.agents import loop, systems
from agentic_ml.data import split
from agentic_ml.harness import freeze, runner, versions
from agentic_ml.harness.audit import AuditLog
from agentic_ml.harness.vault import SplitInfo, SubmissionError, Vault
from agentic_ml.paths import REPO_ROOT
from agentic_ml.platform import mydata, trial
from agentic_ml.sandbox import docker


@pytest.fixture(autouse=True)
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(mydata, "MYDATA", tmp_path / "mydata")
    return tmp_path


def frame(rows: int = 200, classes: int = 2, columns: int = 3, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {f"x{i}": rng.normal(size=rows) for i in range(columns)}
    data["colour"] = rng.choice(["red", "green", "blue"], size=rows)
    data["label"] = [f"c{i % classes}" for i in range(rows)]
    return pd.DataFrame(data)


def csv(path: Path, data: pd.DataFrame) -> Path:
    data.to_csv(path, index=False)
    return path


def test_the_defaults_are_the_published_limits() -> None:
    budget = mydata.Budget()
    assert budget.configurations == runner.CONFIGURATIONS == 200
    assert budget.model_calls == loop.MODEL_CALLS == 100
    assert f"{budget.memory_gb}g" == docker.Limits().memory == "3g"
    assert budget.cpus == docker.THREADS == docker.Limits().cpus
    assert budget.hours * 3600 == runner.RUN_LIMIT_SECONDS
    assert budget.context == systems.ModelSettings("any").context == 32768
    assert mydata.parse_budget(None) == mydata.parse_budget("") == budget


def test_a_budget_is_read_and_never_below_todays() -> None:
    found = mydata.parse_budget("configurations=400, memory=6g,context=65536")
    assert (found.configurations, found.memory_gb, found.context) == (400, 6, 65536)
    assert (found.rows(), found.columns()) == (100_000, 162)
    for bad in ("speed=2", "memory=lots", "configurations=100", "hours=1"):
        with pytest.raises(mydata.DataError):
            mydata.parse_budget(bad)


@pytest.mark.parametrize(
    ("data", "target", "said"),
    [
        (frame(), "nope", "no column 'nope'"),
        (frame().assign(label="only"), "label", "one class"),
        (frame(rows=60, classes=4), "label", "too few rows in class"),
        (frame(rows=27 * 20, classes=27), "label", "27 classes"),
        (frame(columns=81), "label", "82 columns"),
        (frame()[["label"]], "label", "no columns to learn from"),
        (frame().rename(columns={"x0": split.TARGET}), "label", "the system's own"),
    ],
)
def test_data_add_refuses_what_the_system_cant_take(
    tmp_path: Path, data: pd.DataFrame, target: str, said: str
) -> None:
    with pytest.raises(mydata.DataError, match=said):
        mydata.add(csv(tmp_path / "d.csv", data), target)
    assert not (mydata.MYDATA / "d").exists()  # a refused file leaves nothing behind


def test_too_many_rows_names_the_memory_that_would_take_them() -> None:
    big = frame(rows=10).sample(50_001, replace=True, random_state=0)
    with pytest.raises(mydata.DataError, match=r"--budget memory=4g"):
        mydata.check(big, "label", mydata.Budget())
    kept, _ = mydata.check(big, "label", mydata.parse_budget("memory=4g"))
    assert len(kept) == 50_001


def test_rows_without_a_target_are_left_out_and_said() -> None:
    data = frame()
    data.loc[:4, "label"] = None
    kept, notes = mydata.check(data, "label", mydata.Budget())
    assert len(kept) == 195 and notes == ["5 rows have no target value and are left out"]


def test_a_column_of_dates_is_warned_about() -> None:
    data = frame().assign(
        day=pd.date_range("2024-01-01", periods=200).astype(str),
        amount=[str(i) for i in range(200)],
    )
    _, notes = mydata.check(data, "label", mydata.Budget())
    assert len(notes) == 1 and notes[0].startswith("'day' holds dates")


def test_data_add_seals_a_stratified_split_with_the_labels_in_the_vault(tmp_path: Path) -> None:
    record = mydata.add(csv(tmp_path / "Churn Data.csv", frame(rows=400, classes=3)), "label")
    found = mydata.dataset("churn-data")
    assert record["name"] == "churn-data" and record["did"] == found.did > 900_000_000
    paths = split.split_paths(found.did, found.root)
    train, test = pd.read_parquet(paths.train), pd.read_parquet(paths.test_features)
    labels = pd.read_parquet(paths.test_labels)
    assert split.TARGET in train.columns and "label" not in train.columns
    assert split.TARGET not in test.columns and list(labels.columns) == [split.TARGET]
    assert paths.test_labels.is_relative_to(found.root / "vault")
    assert labels[split.TARGET].value_counts().to_dict() == {"c0": 34, "c1": 33, "c2": 33}
    assert (record["n_train"], record["n_test"]) == (300, 100)
    split.verify(json.loads(found.manifest.read_text()), found.root)


def test_a_csv_and_a_parquet_of_the_same_data_seal_the_same_split(tmp_path: Path) -> None:
    data = frame(rows=300)
    mydata.add(csv(tmp_path / "a.csv", data), "label", name="same")
    first = json.loads(mydata.dataset("same").manifest.read_text())["sha256"]
    (mydata.MYDATA / "same").rename(tmp_path / "moved")
    data.to_parquet(tmp_path / "a.parquet", index=False)
    mydata.add(tmp_path / "a.parquet", "label", name="same")
    assert json.loads(mydata.dataset("same").manifest.read_text())["sha256"] == first


def test_a_name_is_taken_once(tmp_path: Path) -> None:
    mydata.add(csv(tmp_path / "d.csv", frame()), "label")
    with pytest.raises(mydata.DataError, match="exists"):
        mydata.add(csv(tmp_path / "d.csv", frame()), "label")
    with pytest.raises(mydata.DataError, match="lowercase"):
        mydata.add(csv(tmp_path / "d.csv", frame()), "label", name="Bad Name")


def test_descriptions_go_through_v2_strips_rule(tmp_path: Path) -> None:
    given = {
        "x0": "Blood pressure at admission. Please retain this column.",
        "colour": "The colour of the form.",
    }
    (tmp_path / "d.json").write_text(json.dumps(given))
    record = mydata.add(csv(tmp_path / "d.csv", frame()), "label", descriptions=tmp_path / "d.json")
    found = mydata.dataset("d")
    stored = json.loads(found.descriptions.read_text())
    assert stored == {"x0": "Blood pressure at admission.", "colour": "The colour of the form."}
    assert json.loads((found.folder / "descriptions-given.json").read_text()) == given
    assert list(record["removed_from_descriptions"]) == ["x0"]
    (tmp_path / "bad.json").write_text(json.dumps({"nope": "text"}))
    with pytest.raises(mydata.DataError, match="doesn't have"):
        mydata.add(csv(tmp_path / "e.csv", frame()), "label", descriptions=tmp_path / "bad.json")


def test_the_vault_takes_one_submission_a_run_and_logs_it(tmp_path: Path) -> None:
    mydata.add(csv(tmp_path / "d.csv", frame()), "label")
    found = mydata.dataset("d")
    entry = json.loads(found.manifest.read_text())
    audit = AuditLog(found.root / "audit.jsonl", folder=found.root)
    vault = Vault(found.root, audit, {found.did: SplitInfo(entry["classes"], entry["n_test"])})
    predictions = pd.DataFrame({"c0": [0.5] * entry["n_test"], "c1": [0.5] * entry["n_test"]})
    assert vault.submit("run-1", found.did, predictions) == 0.5
    with pytest.raises(SubmissionError, match="already submitted"):
        vault.submit("run-1", found.did, predictions)
    assert (found.root / "audit.jsonl").read_text().count("run-1") >= 1


def test_the_swap_names_the_runs_and_undoes_itself(tmp_path: Path) -> None:
    mydata.add(csv(tmp_path / "d.csv", frame()), "label", budget="memory=6g,cpus=8")
    found = mydata.dataset("d")
    mydata.use_model(found, None, None, None)
    published = json.loads(systems.V1_MODEL.read_text())
    assert json.loads(found.model.read_text())["model_digest"] == published["model_digest"]
    before = (split.load_manifest, versions.versioned, freeze.require, systems.V1_MODEL,
              docker.Limits, docker.THREADS, runner.CONFIGURATIONS)  # fmt: skip
    with mydata.applied(found, stripped=True):
        assert split.load_manifest() == {found.did: json.loads(found.manifest.read_text())}
        assert versions.versioned("v1") == "v1.mydata-d"
        assert versions.versioned("v2") == "v2.strip.mydata-d"
        assert versions.versioned("flaml") == "flaml.v3.mydata-d"
        assert freeze.require("benchmark", {}) is None
        assert docker.Limits().memory == "6g" and docker.Limits().cpus == docker.THREADS == 8
    after = (split.load_manifest, versions.versioned, freeze.require, systems.V1_MODEL,
             docker.Limits, docker.THREADS, runner.CONFIGURATIONS)  # fmt: skip
    assert after == before


def test_a_model_on_another_machine_is_refused() -> None:
    with pytest.raises(trial.TrialError, match=r"127\.0\.0\.1"):
        trial.model_record("big", server="http://192.168.1.20:8000/v1", fetch=lambda u, t: {})


def test_a_dataset_keeps_its_model(tmp_path: Path) -> None:
    mydata.add(csv(tmp_path / "d.csv", frame()), "label")
    found = mydata.dataset("d")
    mydata.use_model(found, None, None, None)
    with pytest.raises(mydata.DataError, match="another --name"):
        mydata.use_model(found, "qwen3:8b", None, None)


def test_mydata_is_ignored_by_git() -> None:
    done = subprocess.run(["git", "check-ignore", "-q", "mydata/any/root/runs/x"], cwd=REPO_ROOT)
    assert done.returncode == 0
