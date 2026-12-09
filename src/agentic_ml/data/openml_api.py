"""OpenML metadata over the REST API. Dataset files are fetched in `split.py`."""

from __future__ import annotations

import json
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any

API = "https://www.openml.org/api/v1/json"
CC18_STUDY_ID = 99


@dataclass(frozen=True)
class DatasetMeta:
    did: int
    name: str
    rows: int
    features: int  # predictors only; OpenML's NumberOfFeatures counts the target too
    classes: int
    minority: int

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _get_json(url: str) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": "agentic-ml"})
    with urllib.request.urlopen(request, timeout=60) as response:
        result: dict[str, Any] = json.load(response)
    return result


def _qualities(entry: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for quality in entry.get("quality", []):
        try:
            out[quality["name"]] = float(quality["value"])
        except (KeyError, TypeError, ValueError):
            continue
    return out


def fetch_suite(study_id: int = CC18_STUDY_ID) -> list[DatasetMeta]:
    """Metadata for every dataset in an OpenML study, sorted by data id."""
    study = _get_json(f"{API}/study/{study_id}")["study"]
    ids = sorted(int(did) for did in study["data"]["data_id"])
    metas: list[DatasetMeta] = []
    for start in range(0, len(ids), 40):
        chunk = ",".join(str(did) for did in ids[start : start + 40])
        for entry in _get_json(f"{API}/data/list/data_id/{chunk}")["data"]["dataset"]:
            q = _qualities(entry)
            metas.append(
                DatasetMeta(
                    did=int(entry["did"]),
                    name=str(entry["name"]),
                    rows=int(q["NumberOfInstances"]),
                    features=int(q["NumberOfFeatures"]) - 1,
                    classes=int(q["NumberOfClasses"]),
                    minority=int(q["MinorityClassSize"]),
                )
            )
    return sorted(metas, key=lambda m: m.did)


def fetch_description(did: int) -> dict[str, Any]:
    """The dataset description record: licence, default target, version."""
    description: dict[str, Any] = _get_json(f"{API}/data/{did}")["data_set_description"]
    return description
