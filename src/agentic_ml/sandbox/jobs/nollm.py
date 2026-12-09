"""Runs inside the sandbox: the no-LLM baseline on the mounted training split.

Reads /data/train.parquet. Writes /out/trace.jsonl as it goes, then /out/model.joblib and
/out/estimate.json when it finishes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from agentic_ml.baselines import nollm
from agentic_ml.tools.toolbox import CONFIGURATIONS, ToolBox


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--trials", type=int, default=CONFIGURATIONS, help="the work budget")
    parser.add_argument("--train", type=Path, default=Path("/data/train.parquet"))
    parser.add_argument("--out", type=Path, default=Path("/out"))
    args = parser.parse_args()

    train = pd.read_parquet(args.train)
    tools = ToolBox(train, seed=args.seed, threads=args.threads, out=args.out, trials=args.trials)
    nollm.run(tools)


if __name__ == "__main__":
    main()
