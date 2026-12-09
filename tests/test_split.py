import stat
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agentic_ml.data.split import (
    TARGET,
    hashed_split,
    missing,
    restore,
    seal,
    split_paths,
    verify,
)


@pytest.fixture
def frame() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    # Stored sorted by class, the way some OpenML datasets are.
    labels = pd.Series(["a"] * 300 + ["b"] * 100 + ["c"] * 40, dtype="category")
    features = pd.DataFrame(
        {
            "x": rng.normal(size=len(labels)),
            "colour": pd.Categorical(rng.choice(["red", "blue"], size=len(labels))),
        }
    )
    return features, labels


def test_split_is_stratified_and_disjoint() -> None:
    labels = ["a"] * 300 + ["b"] * 100 + ["c"] * 40
    train, test = hashed_split(labels, did=7)
    assert not set(train) & set(test)
    assert sorted(train + test) == list(range(len(labels)))
    assert Counter(labels[i] for i in test) == {"a": 75, "b": 25, "c": 10}


def test_split_is_deterministic_and_shuffled() -> None:
    labels = ["a"] * 300 + ["b"] * 100
    assert hashed_split(labels, did=7) == hashed_split(labels, did=7)
    assert hashed_split(labels, did=7) != hashed_split(labels, did=8)
    train, _ = hashed_split(labels, did=7)
    assert train != sorted(train)  # stored order is hashed, not the original order


def test_seal_writes_three_files(tmp_path: Path, frame: tuple[pd.DataFrame, pd.Series]) -> None:
    features, labels = frame
    entry = seal(7, features, labels, root=tmp_path)
    paths = split_paths(7, tmp_path)

    train = pd.read_parquet(paths.train)
    test_features = pd.read_parquet(paths.test_features)
    test_labels = pd.read_parquet(paths.test_labels)
    assert TARGET in train.columns
    assert TARGET not in test_features.columns
    assert list(test_labels.columns) == [TARGET]
    assert len(train) + len(test_features) == len(labels)
    assert entry["n_test"] == len(test_labels) == 110
    assert entry["classes"] == ["a", "b", "c"]

    # Sorted-by-class order must not survive into the stored training split.
    first_quarter = train[TARGET].iloc[: len(train) // 4]
    assert first_quarter.nunique() > 1

    assert not paths.test_labels.stat().st_mode & stat.S_IWUSR
    verify(entry, tmp_path)


def test_verify_catches_a_changed_file(
    tmp_path: Path, frame: tuple[pd.DataFrame, pd.Series]
) -> None:
    features, labels = frame
    entry = seal(7, features, labels, root=tmp_path)
    entry["sha256"]["test_features"] = "0" * 64
    with pytest.raises(RuntimeError, match="sealed file changed"):
        verify(entry, tmp_path)


def test_seal_rejects_a_clashing_column(
    tmp_path: Path, frame: tuple[pd.DataFrame, pd.Series]
) -> None:
    features, labels = frame
    with pytest.raises(ValueError):
        seal(7, features.assign(**{TARGET: 1}), labels, root=tmp_path)


def test_a_fresh_clone_restores_its_missing_files_as_sealed(
    tmp_path: Path, frame: tuple[pd.DataFrame, pd.Series]
) -> None:
    # the manifest is committed and the files aren't, so a clone splits again
    features, labels = frame
    entry = seal(7, features, labels, root=tmp_path / "sealed")
    paths = split_paths(7, tmp_path / "sealed")
    clone = tmp_path / "clone"
    assert missing(entry, clone) == ["train", "test_features", "test_labels"]
    assert restore(entry, features, labels, clone) == ["train", "test_features", "test_labels"]
    verify(entry, clone)
    assert split_paths(7, clone).test_labels.read_bytes() == paths.test_labels.read_bytes()
    assert not split_paths(7, clone).test_labels.stat().st_mode & stat.S_IWUSR
    assert not (split_paths(7, clone).test_labels.parent.parent.stat().st_mode & stat.S_IRWXO)
    assert restore(entry, features, labels, clone) == []  # nothing missing
    assert sorted(p.name for p in clone.iterdir()) == ["splits", "vault"]  # nothing left aside


def test_a_split_that_comes_out_differently_restores_nothing(
    tmp_path: Path, frame: tuple[pd.DataFrame, pd.Series]
) -> None:
    features, labels = frame
    entry = seal(7, features, labels, root=tmp_path / "sealed")
    changed = features.assign(x=features["x"].round(1))  # as if OpenML's copy had changed
    with pytest.raises(RuntimeError, match="no longer splits as it was sealed"):
        restore(entry, changed, labels, tmp_path / "clone")
    assert missing(entry, tmp_path / "clone") == ["train", "test_features", "test_labels"]


def test_a_changed_file_is_refused_and_never_replaced(
    tmp_path: Path, frame: tuple[pd.DataFrame, pd.Series]
) -> None:
    features, labels = frame
    entry = seal(7, features, labels, root=tmp_path)
    paths = split_paths(7, tmp_path)
    paths.test_features.unlink()
    paths.train.chmod(stat.S_IWUSR | stat.S_IRUSR)
    paths.train.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="sealed file changed: dataset 7, train"):
        restore(entry, features, labels, tmp_path)
    assert paths.train.read_bytes() == b"changed"
    assert not paths.test_features.exists()
