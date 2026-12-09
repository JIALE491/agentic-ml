"""Runs inside the sandbox: default LightGBM's cross-validated ROC AUC, with no final fit.

Used to find ceiling datasets (docs/adr/0012-ceiling-datasets.md). Reads only the training
split, /data/train.parquet, and writes /out/cv.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import pandas as pd

from agentic_ml.baselines.systems import cv_estimate, lgbm_model

TARGET = "__target__"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--train", type=Path, default=Path("/data/train.parquet"))
    parser.add_argument("--out", type=Path, default=Path("/out"))
    args = parser.parse_args()

    train = pd.read_parquet(args.train)
    y = train.pop(TARGET).astype(str)
    estimates = [cv_estimate(lgbm_model(seed, args.threads), train, y, seed) for seed in args.seeds]
    report = {"seeds": args.seeds, "estimates": estimates, "mean": statistics.mean(estimates)}
    (args.out / "cv.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
