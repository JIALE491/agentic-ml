"""Sealed test splits."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from agentic_ml.data.draw import SEED
from agentic_ml.paths import MANIFEST, data_root

TARGET = "__target__"
TEST_FRACTION = 0.25


def row_key(did: int, row: int, seed: int = SEED) -> str:
    return hashlib.sha256(f"{seed}|split|{did}|{row}".encode()).hexdigest()


def hashed_split(
    labels: Sequence[str], did: int, seed: int = SEED, test_fraction: float = TEST_FRACTION
) -> tuple[list[int], list[int]]:
    """Stratified split: within each class, the first quarter by hashed order goes to test.

    Both returned index lists are in hashed order, so position carries no class information.
    """
    keys = [row_key(did, i, seed) for i in range(len(labels))]
    by_class: dict[str, list[int]] = defaultdict(list)
    for i, label in enumerate(labels):
        by_class[label].append(i)
    test: set[int] = set()
    for rows in by_class.values():
        ordered = sorted(rows, key=keys.__getitem__)
        test.update(ordered[: round(len(rows) * test_fraction)])
    train = [i for i in range(len(labels)) if i not in test]
    return sorted(train, key=keys.__getitem__), sorted(test, key=keys.__getitem__)


@dataclass(frozen=True)
class SplitPaths:
    train: Path
    test_features: Path
    test_labels: Path  # inside the vault; never mounted into a container


def split_paths(did: int, root: Path | None = None) -> SplitPaths:
    base = root or data_root()
    return SplitPaths(
        train=base / "splits" / str(did) / "train.parquet",
        test_features=base / "splits" / str(did) / "test_features.parquet",
        test_labels=base / "vault" / str(did) / "test_labels.parquet",
    )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_openml(did: int, target: str, cache: Path) -> tuple[pd.DataFrame, pd.Series]:
    """The dataset from its ARFF file, which every split was sealed from. OpenML also serves
    Parquet files now, and those read in other types, such as int64 for uint8, so the same
    values would write other bytes."""
    import openml  # host-only dependency

    openml.config.set_root_cache_directory(str(cache))
    before = os.environ.get(openml.config.OPENML_SKIP_PARQUET_ENV_VAR)
    os.environ[openml.config.OPENML_SKIP_PARQUET_ENV_VAR] = "true"
    try:
        dataset = openml.datasets.get_dataset(
            did, download_data=True, download_qualities=False, download_features_meta_data=False
        )
        features, labels, _, _ = dataset.get_data(target=target)
    finally:
        if before is None:
            os.environ.pop(openml.config.OPENML_SKIP_PARQUET_ENV_VAR)
        else:
            os.environ[openml.config.OPENML_SKIP_PARQUET_ENV_VAR] = before
    assert isinstance(features, pd.DataFrame) and isinstance(labels, pd.Series)
    return features, labels


def seal(
    did: int, features: pd.DataFrame, labels: pd.Series, root: Path | None = None
) -> dict[str, Any]:
    """Write the three files for one dataset and return its manifest entry."""
    if TARGET in features.columns:
        raise ValueError(f"dataset {did} already has a column named {TARGET}")
    y = labels.astype(str).reset_index(drop=True)
    x = features.reset_index(drop=True)
    train_rows, test_rows = hashed_split(y.tolist(), did)

    train = x.iloc[train_rows].reset_index(drop=True)
    train[TARGET] = y.iloc[train_rows].to_numpy()
    test_features = x.iloc[test_rows].reset_index(drop=True)
    test_labels = pd.DataFrame({TARGET: y.iloc[test_rows].to_numpy()})

    paths = split_paths(did, root)
    for frame, path in (
        (train, paths.train),
        (test_features, paths.test_features),
        (test_labels, paths.test_labels),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    for vault_dir in (paths.test_labels.parent, paths.test_labels.parent.parent):
        vault_dir.chmod(stat.S_IRWXU)

    return {
        "did": did,
        "n_train": len(train),
        "n_test": len(test_labels),
        "classes": sorted(y.unique().tolist()),
        "test_class_counts": test_labels[TARGET].value_counts().sort_index().to_dict(),
        "sha256": {
            "train": sha256_file(paths.train),
            "test_features": sha256_file(paths.test_features),
            "test_labels": sha256_file(paths.test_labels),
        },
    }


def _files(did: int, root: Path | None = None) -> dict[str, Path]:
    paths = split_paths(did, root)
    return {"train": paths.train, "test_features": paths.test_features,
            "test_labels": paths.test_labels}  # fmt: skip


def verify(
    entry: dict[str, Any], root: Path | None = None, only: Sequence[str] | None = None
) -> None:
    """Raise if any sealed file is missing or has changed; with `only`, just those files."""
    for name, path in _files(entry["did"], root).items():
        if only is not None and name not in only:
            continue
        if not path.exists() or sha256_file(path) != entry["sha256"][name]:
            raise RuntimeError(f"sealed file changed or missing: dataset {entry['did']}, {name}")


def missing(entry: dict[str, Any], root: Path | None = None) -> list[str]:
    """The sealed files that aren't there, as in a fresh clone."""
    return [name for name, path in _files(entry["did"], root).items() if not path.exists()]


def restore(
    entry: dict[str, Any],
    features: pd.DataFrame,
    labels: pd.Series,
    root: Path | None = None,
    only: Sequence[str] | None = None,  # write just these: a replay needs only the training file
) -> list[str]:
    """Write a sealed split's missing files again, from the dataset as downloaded, and return
    their names. The split is made again aside first, and nothing is written
    unless all three files come out byte for byte as sealed. A file that is there must still
    be as sealed: a changed file is refused, never replaced."""
    did, base = entry["did"], root or data_root()
    files = _files(did, base)
    for name, path in files.items():
        if path.exists() and sha256_file(path) != entry["sha256"][name]:
            raise RuntimeError(f"sealed file changed: dataset {did}, {name}")
    gone = [name for name in missing(entry, base) if only is None or name in only]
    if not gone:
        return []
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base, prefix=".resplit-") as aside:
        fresh = seal(did, features, labels, Path(aside))
        differ = [name for name in files if fresh["sha256"][name] != entry["sha256"][name]]
        if differ:
            raise RuntimeError(
                f"dataset {did} no longer splits as it was sealed: its {', '.join(differ)} "
                "differ, so its data or the libraries that write it have changed"
            )
        made = _files(did, Path(aside))
        for name in gone:
            files[name].parent.mkdir(parents=True, exist_ok=True)
            os.replace(made[name], files[name])
    vault = files["test_labels"].parent
    for vault_dir in (vault, vault.parent):
        if vault_dir.exists():
            vault_dir.chmod(stat.S_IRWXU)
    return gone


def load_manifest() -> dict[int, dict[str, Any]]:
    if not MANIFEST.exists():
        return {}
    return {entry["did"]: entry for entry in json.loads(MANIFEST.read_text())["splits"]}


def save_manifest(entries: dict[int, dict[str, Any]]) -> None:
    payload = {
        "rule": "docs/adr/0006-test-splits.md",
        "seed": SEED,
        "test_fraction": TEST_FRACTION,
        "pyarrow": __import__("pyarrow").__version__,
        "splits": [entries[did] for did in sorted(entries)],
    }
    MANIFEST.write_text(json.dumps(payload, indent=2) + "\n")
