"""Columns known only after the outcome: data-add removes the ones the user names before the split
is sealed, so no system sees them, and warns about a column left in that predicts the target
almost perfectly alone. It decides nothing about the columns the user didn't name."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agentic_ml import cli
from agentic_ml.data import split
from agentic_ml.platform import mydata


@pytest.fixture(autouse=True)
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(mydata, "MYDATA", tmp_path / "mydata")
    return tmp_path


def calls(rows: int = 400, seed: int = 0) -> pd.DataFrame:
    """A call centre's table: `duration` is only known once the call is over, and gives the
    outcome away; `age` predicts it a little."""
    rng = np.random.default_rng(seed)
    subscribed = rng.random(rows) < 0.3
    return pd.DataFrame({
        "age": rng.normal(40, 10, rows) + 4 * subscribed,
        "job": rng.choice(["admin", "services", "retired"], rows),
        "duration": np.where(subscribed, rng.normal(600, 60, rows), rng.normal(150, 60, rows)),
        "subscribed": np.where(subscribed, "yes", "no"),
    })  # fmt: skip


def csv(tmp_path: Path, data: pd.DataFrame | None = None) -> Path:
    path = tmp_path / "calls.csv"
    (calls() if data is None else data).to_csv(path, index=False)
    return path


def descriptions(tmp_path: Path, given: dict[str, object]) -> Path:
    path = tmp_path / "columns.json"
    path.write_text(json.dumps(given))
    return path


def sealed_columns(name: str = "calls") -> tuple[set[str], set[str]]:
    found = mydata.dataset(name)
    paths = split.split_paths(found.did, found.root)
    train, test = pd.read_parquet(paths.train), pd.read_parquet(paths.test_features)
    return set(train.columns), set(test.columns)


def test_a_column_named_known_later_is_in_no_sealed_file(tmp_path: Path) -> None:
    record = mydata.add(csv(tmp_path), "subscribed", known_later=["duration"])
    train, test = sealed_columns()
    assert "duration" not in train | test and {"age", "job"} <= train & test
    assert record["columns"] == 2
    assert record["known_later"] == [{"column": "duration", "said_in": ["--known-later"]}]
    assert record["strong_alone"] == []  # age is weak alone: nothing to ask about


def test_the_descriptions_can_say_it_and_its_text_goes_with_it(tmp_path: Path) -> None:
    given = {"duration": {"text": "Length of the call, in seconds.", "known": "after"},
             "age": "The client's age.", "job": {"text": "The client's job."}}  # fmt: skip
    record = mydata.add(csv(tmp_path), "subscribed", descriptions=descriptions(tmp_path, given))
    assert "duration" not in set.union(*sealed_columns())
    assert record["known_later"] == [{"column": "duration", "said_in": ["descriptions"]}]
    agents_read = json.loads(mydata.dataset("calls").descriptions.read_text())
    assert agents_read == {"age": "The client's age.", "job": "The client's job."}


def test_said_in_both_places_it_is_removed_once(tmp_path: Path) -> None:
    given = {"duration": {"text": "Seconds.", "known": "after"}}
    record = mydata.add(csv(tmp_path), "subscribed", descriptions=descriptions(tmp_path, given),
                        known_later=["duration"])  # fmt: skip
    assert record["known_later"] == [
        {"column": "duration", "said_in": ["--known-later", "descriptions"]}
    ]


@pytest.mark.parametrize(
    ("later", "given", "said"),
    [
        (["durration"], None, "no column 'durration'; the closest is duration"),
        (["subscribed"], None, "'subscribed' is the target"),
        (["age", "job", "duration"], None, "removes every column"),
        (["duration"], {"duration": {"text": "Seconds.", "known": "before"}},
         r"--descriptions says are known before the outcome"),
        ([], {"duration": {"text": "Seconds.", "known": "later"}}, r'"known": "later"'),
        ([], {"subscribed": {"text": "Yes or no.", "known": "after"}}, "is the target"),
        ([], {"duration": {"text": "Seconds.", "when": "after"}}, "or to"),
    ],
)  # fmt: skip
def test_what_cant_be_removed_is_refused_and_leaves_nothing(
    tmp_path: Path, later: list[str], given: dict[str, object] | None, said: str
) -> None:
    path = descriptions(tmp_path, given) if given is not None else None
    with pytest.raises(mydata.DataError, match=said):
        mydata.add(csv(tmp_path), "subscribed", descriptions=path, known_later=later)
    assert not (mydata.MYDATA / "calls").exists()


def test_a_column_left_in_that_gives_the_outcome_away_is_warned_about(tmp_path: Path) -> None:
    record = mydata.add(csv(tmp_path), "subscribed")
    assert [c["column"] for c in record["strong_alone"]] == ["duration"]
    assert record["strong_alone"][0]["auc_alone"] >= 0.95
    assert "duration" in set.union(*sealed_columns())  # warned about, not removed


def test_the_warning_reads_only_the_training_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read: list[str] = []
    original = pd.read_parquet

    def spy(path: Path, *args: object, **kwargs: object) -> pd.DataFrame:
        read.append(Path(path).name)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", spy)
    mydata.add(csv(tmp_path), "subscribed")
    assert read == ["train.parquet"]


def test_data_add_says_what_it_removed_and_what_it_asks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = calls().assign(refund=lambda f: np.where(f["subscribed"] == "yes", 1.0, 0.0))
    path = csv(tmp_path, data)
    assert cli.main(["data-add", str(path), "--target", "subscribed", "--known-later",
                     "duration"]) == 0  # fmt: skip
    out = capsys.readouterr().out
    assert "removed 'duration' before the split, known only after the outcome " in out
    assert "(--known-later): no system sees it" in out
    assert "warning: 'refund' alone predicts 'subscribed' almost perfectly" in out
    assert "--known-later refund" in out


def test_the_report_shows_the_users_removals_apart_from_the_audits(tmp_path: Path) -> None:
    mydata.add(csv(tmp_path), "subscribed", known_later=["duration"])
    shown = mydata.markdown(mydata.report("calls"))
    assert "removed by you before the split, known only after the outcome: duration" in shown
