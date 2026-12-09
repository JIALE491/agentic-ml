"""Runs inside the sandbox: the tools as one MCP server on stdin and stdout, for an agent.

Reads /data/train.parquet. Writes /out/trace.jsonl as calls arrive, then /out/model.joblib and
/out/estimate.json when the agent calls finish. Anything a library prints goes to stderr, so
stdout carries only the protocol. The run's budget is work, not time (docs/adr/0045).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

from agentic_ml.tools import mcp
from agentic_ml.tools.toolbox import CONFIGURATIONS, ToolBox


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--trials", type=int, default=CONFIGURATIONS, help="the work budget")
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--train", type=Path, default=Path("/data/train.parquet"))
    parser.add_argument("--out", type=Path, default=Path("/out"))
    parser.add_argument("--descriptions", type=Path, help="a JSON object: column -> description")
    parser.add_argument("--feedback", choices=("on", "off"), default="on",
                        help="off: refusals give no fix (docs/adr/0108)")  # fmt: skip
    args = parser.parse_args()

    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())  # C libraries print to fd 1 too
    sys.stdout = sys.stderr

    def send(line: str) -> None:
        protocol.write(line + "\n")
        protocol.flush()

    train = pd.read_parquet(args.train)
    tools = ToolBox(
        train,
        seed=args.seed,
        threads=args.threads,
        out=args.out,
        trials=args.trials,
        descriptions=json.loads(args.descriptions.read_text()) if args.descriptions else None,
        feedback=args.feedback == "on",
    )
    mcp.serve(tools, sys.stdin, send)


if __name__ == "__main__":
    main()
