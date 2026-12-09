"""The vault: holds the test labels, takes predictions once per run, returns only a score."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agentic_ml.core.clock import utc_now
from agentic_ml.core.metrics import roc_auc
from agentic_ml.data.split import TARGET, split_paths
from agentic_ml.harness.audit import AuditLog


class SubmissionError(RuntimeError):
    pass


@dataclass(frozen=True)
class SplitInfo:
    """What the vault may say about a test set without reading its labels."""

    classes: Sequence[str]
    n_test: int


class Vault:
    def __init__(self, root: Path, audit: AuditLog, splits: Mapping[int, SplitInfo]) -> None:
        self._root = root
        self._audit = audit
        self._splits = splits
        self._ledger = root / "vault" / "ledger.jsonl"

    def _entries(self) -> list[dict[str, Any]]:
        if not self._ledger.exists():
            return []
        return [json.loads(line) for line in self._ledger.read_text().splitlines() if line]

    def submitted(self, run_id: str) -> bool:
        return any(e["run_id"] == run_id for e in self._entries())

    def recorded_score(self, run_id: str) -> float | None:
        """The score the vault gave this run, if it got that far. It stands even if the
        harness stopped before writing it to the run record."""
        scores = [e["score"] for e in self._entries() if e["run_id"] == run_id and "score" in e]
        return float(scores[0]) if scores else None

    def submit(self, run_id: str, did: int, predictions: pd.DataFrame) -> float:
        """Score one run's predictions. A run gets exactly one submission."""
        if self.submitted(run_id):
            self._audit.record("submission_refused", run_id=run_id, did=did, reason="repeat")
            raise SubmissionError(f"run {run_id} has already submitted")
        self.validate(did, predictions)
        with self._ledger.open("a") as ledger:
            ledger.write(json.dumps({"ts": utc_now(), "run_id": run_id, "did": did}) + "\n")

        labels = pd.read_parquet(split_paths(did, self._root).test_labels)[TARGET].astype(str)
        self._audit.record("labels_read", run_id=run_id, did=did)
        score = roc_auc(labels.tolist(), predictions, self._splits[did].classes)
        with self._ledger.open("a") as ledger:
            entry = {"ts": utc_now(), "run_id": run_id, "did": did, "score": score}
            ledger.write(json.dumps(entry) + "\n")
        self._audit.record("submission_scored", run_id=run_id, did=did)
        return score

    def validate(self, did: int, predictions: pd.DataFrame) -> None:
        """Refuse a malformed submission, before any label is read. Whatever is wrong with
        it, the error is a SubmissionError: the system's failure, not the vault's."""
        try:
            self._check_shape(predictions, self._splits[did])
        except SubmissionError:
            raise
        except Exception as error:
            raise SubmissionError(f"unreadable predictions: {error!r}") from error

    @staticmethod
    def _check_shape(predictions: pd.DataFrame, info: SplitInfo) -> None:
        # Checked before any label is read, from facts that are not secret.
        if list(predictions.columns) != list(info.classes):
            raise SubmissionError(f"columns must be the classes {list(info.classes)}")
        if len(predictions) != info.n_test:
            raise SubmissionError(f"expected {info.n_test} rows, got {len(predictions)}")
        values = predictions.to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise SubmissionError("probabilities must be finite and within [0, 1]")
