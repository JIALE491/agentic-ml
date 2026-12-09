from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from agentic_ml.data.split import TARGET, seal, split_paths
from agentic_ml.evaluation.test_reads import problems
from agentic_ml.harness.audit import AuditLog
from agentic_ml.harness.vault import SplitInfo, SubmissionError, Vault


@pytest.fixture
def vault(tmp_path: Path) -> tuple[Vault, AuditLog, pd.Series]:
    rng = np.random.default_rng(1)
    labels = pd.Series(rng.choice(["no", "yes"], size=400))
    features = pd.DataFrame({"x": rng.normal(size=400)})
    entry = seal(3, features, labels, root=tmp_path)
    audit = AuditLog(tmp_path / "audit.jsonl")
    vault = Vault(tmp_path, audit, {3: SplitInfo(entry["classes"], entry["n_test"])})
    truth = pd.read_parquet(split_paths(3, tmp_path).test_labels)[TARGET]
    return vault, audit, truth


def predictions(truth: pd.Series, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    p_yes = np.clip((truth == "yes") * 0.6 + rng.uniform(0, 0.4, len(truth)), 0, 1)
    return pd.DataFrame({"no": 1 - p_yes, "yes": p_yes})


def test_score_matches_sklearn(vault: tuple[Vault, AuditLog, pd.Series]) -> None:
    v, _, truth = vault
    preds = predictions(truth)
    assert v.submit("run-1", 3, preds) == pytest.approx(roc_auc_score(truth == "yes", preds["yes"]))


def test_one_submission_per_run(vault: tuple[Vault, AuditLog, pd.Series]) -> None:
    v, audit, truth = vault
    v.submit("run-1", 3, predictions(truth))
    with pytest.raises(SubmissionError, match="already submitted"):
        v.submit("run-1", 3, predictions(truth, seed=1))
    events = [e["event"] for e in audit.events()]
    assert events == ["labels_read", "submission_scored", "submission_refused"]


def test_bad_shape_is_refused_before_labels_are_read(
    vault: tuple[Vault, AuditLog, pd.Series],
) -> None:
    v, audit, truth = vault
    with pytest.raises(SubmissionError, match="columns"):
        v.submit("run-2", 3, predictions(truth)[["yes", "no"]])
    with pytest.raises(SubmissionError, match="rows"):
        v.submit("run-2", 3, predictions(truth).iloc[:-1])
    assert audit.events() == []
    assert not v.submitted("run-2")


def test_audit_check_passes_a_clean_log(vault: tuple[Vault, AuditLog, pd.Series]) -> None:
    v, audit, truth = vault
    audit.record("test_features_mounted", run_id="run-1", did=3)
    v.submit("run-1", 3, predictions(truth))
    assert problems(audit.events(), {"run-1"}) == []


def test_audit_check_flags_stray_reads(vault: tuple[Vault, AuditLog, pd.Series]) -> None:
    _, audit, _ = vault
    audit.record("labels_read", run_id="run-9", did=3)
    found = problems(audit.events(), {"run-1"})
    assert any("run-9" in p for p in found) and any("run-1" in p for p in found)
