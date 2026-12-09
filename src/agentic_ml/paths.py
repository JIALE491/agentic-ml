"""Where things live. Data, splits and the vault stay outside git.

Every path into registry/ is named here, and only here (docs/conventions.md). A module that reads
or writes one imports its name from this module.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY = REPO_ROOT / "registry"


def shown(path: Path) -> str:
    """A path as a reader of the logs sees it: from the repository's root, if it is inside it."""
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


AUDIT_LOG = "audit.jsonl"  # the vault's log of every test-set access, in a data folder
CHECKOUT = "checkout.json"  # in a worktree's data folder: which checkout it is


def data_root() -> Path:
    """Root for downloads, splits, the vault and run outputs (default: ./data)."""
    return Path(os.environ.get("AGENTIC_ML_DATA", REPO_ROOT / "data"))


# registry/: the datasets and their splits
SNAPSHOT = REGISTRY / "cc18.json"
DATASETS = REGISTRY / "datasets.json"
VALIDATION = REGISTRY / "validation.json"
MANIFEST = REGISTRY / "splits.json"
CEILING = REGISTRY / "ceiling.json"

# v1's model: the model chosen for the laptop, which v1 runs, and the pick that
# came before it, which only the commands that made it read. Whether the
# model leaves memory while the tools train.
V1_MODEL = REGISTRY / "v1-model.json"
MODEL_PICK = REGISTRY / "model-pick.json"
MEMORY_MODE = REGISTRY / "memory-mode.json"

# v1's versions, and the freeze (0107, 0113)
# v1's versions. A version is v1's model with v1's code: its
# prompt, the agent loop, the model's client, the tools and what they compute. Changing either
# makes a new version, recorded in this file, so its runs never mix with an older version's,
# which stay on record. A test checks that the code is the current version's.
V1_VERSIONS = REGISTRY / "v1-versions.json"
FREEZE = REGISTRY / "v1-freeze.json"
# v2's record, beside v1's: v2's runs and the week-11 pairs, both halves
V2_FREEZE = REGISTRY / "v2-freeze.json"
CHECKS = REGISTRY / "freeze-checks.json"

# the measurements, each a list of entries that only grows (harness/measure.py)
DEV_RESULTS = REGISTRY / "dev-baselines.json"
MEMORY_PROBE = REGISTRY / "memory-probe.json"
REPLAYS = REGISTRY / "replays.json"
PHASE2_CASES = REGISTRY / "phase2-cases.json"
WORK_CHECKS = REGISTRY / "work-checks.json"
OLLAMA_PROBE = REGISTRY / "ollama-probe.json"
FLAML_REPEATS = REGISTRY / "flaml-under-load.json"
MARGIN = REGISTRY / "margin.json"
LEAK_SUITE = REGISTRY / "leak-suite.json"
LEAK_SUITES = {"dev": LEAK_SUITE, "validation": REGISTRY / "leak-suite-validation.json",
               "benchmark": REGISTRY / "leak-suite-benchmark.json"}  # fmt: skip

# the derived files, which a fresh clone writes byte for byte
V1_DEV = REGISTRY / "v1-dev.json"
WORK_CHART = REGISTRY / "v1-dev-work.svg"  # v1's dev scores against its work
DATA_MANIFEST = REGISTRY / "data-manifest.sha256"
RESULTS = {role: REGISTRY / f"results-{role}.json" for role in ("dev", "benchmark")}
CRITERIA = {"dev": REGISTRY / "criteria-dev.json", "benchmark": REGISTRY / "criteria.json"}
GATE = REGISTRY / "gate.json"
ABLATION_CHECKS = REGISTRY / "ablation-checks.json"
FLAG_DROPS = REGISTRY / "v1-flag-drops.json"  # whether v1 ever drops what it flags

# v2 and the pair test: v2's leak suites, the calibration, the pair count and
# week 11's pairs, and the folders under data/ their cases go in
V2_LEAK_SUITES = {
    suite: REGISTRY / f"leak-suite-v2-{suite}.json" for suite in ("dev", "validation", "benchmark")
}
CALIBRATION = REGISTRY / "pair-calibration.json"
PAIR_COUNT = REGISTRY / "pair-count.json"
WEEK11_PAIRS = REGISTRY / "pairs-week11.json"
PAIRS = "pairs"  # data/pairs/<stage>/<case>: the calibration's and week 11's cases
V2_TRIALS = "v2-trials"  # dev cases that test v2's code, before any calibration
# v2's rehearsals before the frozen v1: each recorded as one, and set nothing
PAIR_REHEARSALS = REGISTRY / "pair-rehearsals.json"
DEV_REHEARSALS = REGISTRY / "v2-dev-rehearsals.json"
DEV_REHEARSAL_RUNS = "dev-rehearsals"  # data/dev-rehearsals/<id>/runs
FREEZE_CHECK_RUNS = "freeze-checks"  # data/freeze-checks/<id>/runs
ABLATION_CHECK_RUNS = "ablation-checks"  # data/ablation-checks/<id>/runs
# Every folder of run records under the data root: data/runs, then each check's own runs
RUN_FOLDERS = (FREEZE_CHECK_RUNS, ABLATION_CHECK_RUNS, DEV_REHEARSAL_RUNS)
# v2's dev pass and its criteria
V2_DEV = REGISTRY / "v2-dev.json"
V2_CRITERIA = {"dev": REGISTRY / "criteria-v2-dev.json", "benchmark": REGISTRY / "criteria-v2.json"}
