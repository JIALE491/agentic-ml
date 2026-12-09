"""Runs inside the sandbox: fit one baseline on the mounted training split.

Reads /data/train.parquet. Writes /out/model.joblib and /out/estimate.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd

from agentic_ml.baselines.systems import SYSTEMS
from agentic_ml.core.memory import peak_memory_mb
from agentic_ml.core.metrics import sklearn_scorer
from agentic_ml.tools.toolbox import CONFIGURATIONS

TARGET = "__target__"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=sorted(SYSTEMS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--configurations", type=int, default=CONFIGURATIONS,
                        help="FLAML's work budget, in trials (docs/adr/0045)")  # fmt: skip
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--train", type=Path, default=Path("/data/train.parquet"))
    parser.add_argument("--out", type=Path, default=Path("/out"))
    args = parser.parse_args()

    train = pd.read_parquet(args.train)
    y = train.pop(TARGET).astype(str)
    start = time.monotonic()
    fitted = SYSTEMS[args.system](train, y, args.seed, args.configurations, args.threads)
    fit_seconds = time.monotonic() - start

    joblib.dump(fitted.model, args.out / "model.joblib")
    report = {
        "system": args.system,
        "estimate": fitted.estimate,
        "metric": sklearn_scorer(y.nunique()),
        "fit_seconds": round(fit_seconds, 2),
        "peak_memory_mb": peak_memory_mb(),
        "n_train": len(train),
        "details": fitted.details,
    }
    (args.out / "estimate.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
