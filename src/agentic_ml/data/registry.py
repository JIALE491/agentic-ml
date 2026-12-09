"""Committed registry files: the CC18 snapshot and the frozen draw."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from agentic_ml.data.draw import SEED, Draw, family_of
from agentic_ml.data.openml_api import CC18_STUDY_ID, DatasetMeta
from agentic_ml.paths import DATASETS, SNAPSHOT, VALIDATION


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def save_snapshot(metas: list[DatasetMeta], retrieved: str) -> None:
    payload = {
        "source": f"OpenML study {CC18_STUDY_ID} (OpenML-CC18)",
        "retrieved": retrieved,
        "datasets": [m.to_json() for m in metas],
    }
    _write_json(SNAPSHOT, payload)


def load_snapshot() -> list[DatasetMeta]:
    payload = json.loads(SNAPSHOT.read_text())
    return [DatasetMeta(**entry) for entry in payload["datasets"]]


def snapshot_sha256() -> str:
    return hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest()


def validation_payload(
    dids: list[int], metas: list[DatasetMeta], descriptions: dict[int, dict[str, Any]]
) -> dict[str, Any]:
    """The validation set's registry entry, in the draw's own form."""
    by_id = {m.did: m for m in metas}
    return {
        "rule": "docs/adr/0082-a-validation-leak-suite.md",
        "seed": SEED,
        "snapshot_sha256": snapshot_sha256(),
        "validation": [
            {**by_id[did].to_json(), "role": "validation", "family": None,
             "target": descriptions[did]["default_target_attribute"],
             "version": int(descriptions[did]["version"]),
             "licence": descriptions[did].get("licence", "unknown")}
            for did in dids
        ],
    }  # fmt: skip


def draw_payload(
    result: Draw, metas: list[DatasetMeta], descriptions: dict[int, dict[str, Any]]
) -> dict[str, Any]:
    by_id = {m.did: m for m in metas}

    def entry(did: int, role: str) -> dict[str, Any]:
        meta, description = by_id[did], descriptions[did]
        return {
            **meta.to_json(),
            "role": role,
            "family": family_of(did),
            "target": description["default_target_attribute"],
            "version": int(description["version"]),
            "licence": description.get("licence", "unknown"),
        }

    return {
        "rule": "docs/adr/0005-dataset-draw.md",
        "seed": result.seed,
        "snapshot_sha256": snapshot_sha256(),
        "counts": {
            "base_pool": len(result.base_pool),
            "benchmark_eligible": len(result.benchmark_eligible),
        },
        "family_representatives": result.family_representatives,
        "large_dev": result.large_dev,
        "benchmark": [entry(did, "benchmark") for did in result.benchmark],
        "dev": [entry(did, "dev") for did in result.dev],
    }


def write_draw(payload: dict[str, Any]) -> None:
    """Write the draw once. A different result never replaces a committed one."""
    if DATASETS.exists():
        old = json.loads(DATASETS.read_text())
        same = all(
            [d["did"] for d in old[role]] == [d["did"] for d in payload[role]]
            for role in ("benchmark", "dev")
        )
        if not same:
            raise RuntimeError(f"{DATASETS} already holds a different draw; refusing to overwrite")
        return
    _write_json(DATASETS, payload)


def load_datasets(role: str | None = None) -> list[dict[str, Any]]:
    """The drawn datasets: the benchmark and dev, or one role. "validation" reads the validation
    set, which is drawn apart and never counts as drawn."""
    if role == "validation":
        return list(json.loads(VALIDATION.read_text())["validation"]) if VALIDATION.exists() else []
    payload = json.loads(DATASETS.read_text())
    roles = ("benchmark", "dev") if role is None else (role,)
    return [entry for r in roles for entry in payload[r]]
