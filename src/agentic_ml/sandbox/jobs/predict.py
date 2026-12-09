"""Runs inside a fresh scoring container: load the final model, predict the test features.

The model may be agent-built, so it is only ever unpickled here, never in trusted code.
Writes one probability column per class, in sorted label order.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("/model/model.joblib"))
    parser.add_argument("--features", type=Path, default=Path("/data/test_features.parquet"))
    parser.add_argument("--out", type=Path, default=Path("/out/predictions.parquet"))
    args = parser.parse_args()

    model = joblib.load(args.model)
    features = pd.read_parquet(args.features)
    classes = [str(c) for c in model.classes_]
    proba = pd.DataFrame(model.predict_proba(features), columns=classes)
    proba[sorted(classes)].to_parquet(args.out, index=False)


if __name__ == "__main__":
    main()
