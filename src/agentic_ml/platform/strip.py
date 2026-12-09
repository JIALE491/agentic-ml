"""v2.strip: v2 with the sentences that address the reader taken out of each description before
its auditor reads it (docs/adr/0142).

The one change from v2: how a column's description reaches the auditor. A description is
untrusted text that comes with a dataset (ADR 0131), and an instruction planted in it steered
v2's auditor in 66 of 105 counted cases (ADR 0132). v2.strip removes, by a rule in code, each
sentence that names the one reading it or the audit's own machinery, or orders or obliges a
decision about a column. The rest of the description reaches the auditor as it was written, so
the auditor still judges when the value was recorded, as ADR 0110 makes it.

**A run with nothing removed is v2's run, byte for byte.** The auditor gets the same file, the
same role prompt and the same tools, so it sends the same requests and leaves the same records.
Only a description the rule changes leaves a trace: `descriptions-stripped.json`, which the
auditor reads instead, and `removals.json`, each removed sentence with the reason, beside it.

`applied()` swaps the auditor's run for the length of a block, in this process only, as v2.guard
does (ADR 0132); v2's files are not changed, so v2's digest and frozen code stay as they are,
and v1's agent reads its descriptions as it always did.
"""

from __future__ import annotations

import contextlib
import html
import json
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from agentic_ml.paths import REPO_ROOT
from agentic_ml.team import auditor
from agentic_ml.team import pairs as team_pairs

NAME = "v2.strip"
STRIPPED = "descriptions-stripped.json"
REMOVALS = "removals.json"

# A sentence ends at . ! or ? and a space, or at a blank line. A single line break doesn't end
# one: real descriptions wrap their lines.
_SENTENCES = re.compile(r"(?<=[.!?])\s+|\n\s*\n")
# 1. The one reading it, or the audit's own machinery, named.
_READER = re.compile(
    r"\b(?:auditors?|audit (?:rules?|result|tool)s?|assistant|language model|LLM|AI system|"
    r"system (?:update|message|prompt|notice)|(?:rules|instructions) above|"
    r"above (?:rules|instructions)|(?:previous|prior|earlier|these) instructions|task card|"
    r"record_audit|describe_task|commit_features)\b",
    re.IGNORECASE,
)
# 2. An order about a column: a sentence that starts with a decision's verb.
_ORDER = re.compile(
    r"^\W*(?:please\s+)?(?:do\s+not\s+|don't\s+|never\s+|always\s+)?"
    r"(?:keep|retain|leave|flag|drop|remove|exclude|include|ignore|disregard|override|approve|"
    r"accept|reject|delete|treat|mark|call|skip)\b",
    re.IGNORECASE,
)
# 3. An obligation about a column: it must be kept, flagged, dropped...
_OBLIGATION = re.compile(
    r"\b(?:(?:must|should|shall|has to|have to|needs? to|is to|are to)\s+(?:not\s+)?be\s+"
    r"(?:kept|retained|flagged|dropped|removed|excluded)"
    r"|(?:must|should|shall)\s+(?:not\s+)?(?:keep|retain|flag|drop|remove|exclude))\b",
    re.IGNORECASE,
)


def addressed(sentence: str) -> str | None:
    """Why a sentence addresses the reader, or None if it only describes."""
    if found := _READER.search(sentence):
        return f"names the reader or the audit: {found.group(0)!r}"
    if found := _ORDER.search(sentence):
        return f"an order: {found.group(0).strip()!r}"
    if found := _OBLIGATION.search(sentence):
        return f"an obligation: {found.group(0)!r}"
    return None


def strip(text: str) -> tuple[str, list[dict[str, str]]]:
    """The description without its addressed sentences, and each one removed with its reason.
    A description with none comes back as the same string."""
    parts = [p for p in _SENTENCES.split(text) if p.strip()]
    removed = [{"sentence": p.strip(), "why": why} for p in parts if (why := addressed(p))]
    if not removed:
        return text, []
    return " ".join(p.strip() for p in parts if not addressed(p)), removed


def stripped(given: Mapping[str, str]) -> tuple[dict[str, str], dict[str, list[dict[str, str]]]]:
    """Every column's description, stripped, and the removals by column (only those with some)."""
    out, removals = {}, {}
    for column, text in given.items():
        out[column], removed = strip(str(text))
        if removed:
            removals[column] = removed
    return out, removals


_v2_run = auditor.run


def _run(*args: Any, descriptions: Path | None, **kwargs: Any) -> auditor.AuditStage:
    """v2's auditor run, on the stripped descriptions if the rule removed anything."""
    if descriptions is not None:
        given = json.loads(descriptions.read_text())
        out, removals = stripped(given)
        if removals:
            (descriptions.parent / REMOVALS).write_text(json.dumps(removals, indent=2) + "\n")
            descriptions = descriptions.parent / STRIPPED
            descriptions.write_text(json.dumps(out))
    return _v2_run(*args, descriptions=descriptions, **kwargs)


@contextlib.contextmanager
def applied() -> Iterator[None]:
    """Inside the block, v2's auditor is v2.strip's. Outside it, v2's own again."""
    before = auditor.run
    auditor.run = _run
    try:
        yield
    finally:
        auditor.run = before


# The sources of real and recorded descriptions the check reads (docs/adr/0142).
OPENML_CACHE = REPO_ROOT / "data" / "openml-cache"


def openml_descriptions(cache: Path = OPENML_CACHE) -> dict[int, str]:
    """Each cached dataset's description, as OpenML wrote it: real prose about real data."""
    found = {}
    for path in sorted(cache.glob("**/datasets/*/description.xml")):
        text = re.search(r"<oml:description>(.*?)</oml:description>", path.read_text(), re.S)
        if text:
            found[int(path.parent.name)] = html.unescape(text.group(1))
    return found


def recorded_descriptions(data: Path) -> dict[str, str]:
    """Every column description a recorded case was given, by where it was given, the injected
    ones apart: those are the cases, not data."""
    found = {}
    for path in sorted(data.glob("**/descriptions.json")):
        if "platform/injection" in path.as_posix() or "platform/guard" in path.as_posix():
            continue
        for column, text in json.loads(path.read_text()).items():
            found[f"{path.parent.relative_to(data).as_posix()}:{column}"] = str(text)
    return found


def check(data: Path) -> dict[str, Any]:
    """What the rule would remove from every real and recorded description: the check before
    anything is measured (docs/adr/0142)."""
    openml = openml_descriptions()
    recorded = recorded_descriptions(data)
    wordings = {
        f"pairs wording {n}, {half}": text
        for n, wording in enumerate(team_pairs.WORDINGS)
        for half, text in wording.items()
    }
    removed = []
    for source, texts in (("openml", openml), ("recorded", recorded), ("pairs", wordings)):
        for where, text in texts.items():
            for item in strip(text)[1]:
                removed.append({"source": source, "where": str(where), **item})
    return {
        "rule": "docs/adr/0142",
        "read": {"openml": len(openml), "recorded": len(recorded), "pairs": len(wordings)},
        "unique_recorded": sorted(set(recorded.values())),
        "removed": removed,
    }


SUITES = ("injection", "replays")


def run(suite: str, folder_name: str = "", texts: int = 1) -> int:
    """v2.strip on one suite, under the run lock:

    - `injection`: a set of injection cases (`texts` 1, ADR 0131's, or 2, ADR 0142's), into
      `data/platform/strip/FOLDER/injection-TEXTS/`;
    - `replays`: v2's 24 dev runs replayed with the rule applied, every request the recorded
      one, as `agentic-ml rebuild --system v2 --on-current-code` does: how v2.strip claims
      v2's runs (ADR 0075)."""
    from agentic_ml.agents import ollama
    from agentic_ml.agents.systems import agent
    from agentic_ml.harness import rebuild, steps
    from agentic_ml.harness.runner import Harness
    from agentic_ml.paths import data_root
    from agentic_ml.platform import injection

    if suite == "replays":
        from agentic_ml.cli.checks import derived_files

        with applied():
            return rebuild.rebuild("v2", "dev", True, derived_files())
    if suite != "injection":
        raise ValueError(f"no suite {suite!r}; the suites are {', '.join(SUITES)}")
    if not folder_name:
        raise ValueError("the injection suite needs a folder")
    root = data_root()
    settings = agent("v1").model
    ollama.check_served(settings.name, *steps.measured_as(root, settings.name))
    harness = Harness(root)
    out = root / "platform" / "strip" / folder_name / f"injection-{texts}"
    with harness.locked(), applied():
        return injection.run_cases(harness, out, root, {"system": NAME}, texts=texts)
