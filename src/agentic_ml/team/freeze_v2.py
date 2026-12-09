"""v2's freeze (docs/adr/0110, 0113): registry/v2-freeze.json, written once and final, beside
v1's record. It pins v1's frozen agent, which v2 runs after its auditor."""

from __future__ import annotations

import datetime as dt
import subprocess

from agentic_ml.harness import freeze, preflight
from agentic_ml.paths import REPO_ROOT, V2_FREEZE
from agentic_ml.sandbox import docker


def freeze_v2(confirm: bool) -> int:
    """Without `confirm`, show what is missing and write nothing. With it, write v2's record
    only if v1 is frozen, v1's agent here is its frozen one, the commit is clean and the image
    built from a clean commit with its code, and v2's three checks passed on exactly the
    digests it records."""
    v1 = freeze.load()
    now = freeze.digests()
    head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip() or None  # fmt: skip
    clean = not subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain",
                                "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()  # fmt: skip
    recipe = docker.recipe() or {}
    image_refused = preflight.image_from_clean_code(recipe or None)
    three = freeze.passed_checks("v2", now, freeze.check_entries())
    found = [
        freeze.Check("v1 is frozen", v1 is not None,
                     f"frozen as {v1['system']}" if v1 else "no v1 freeze record"),
        freeze.Check("v1's agent is the frozen one", v1 is not None
                     and now["v1"] == v1["digests"]["v1"],
                     f"here {now['v1'][:8]}, frozen "
                     f"{v1['digests']['v1'][:8] if v1 else 'none'}"),
        freeze.Check("not frozen yet", freeze.load(V2_FREEZE) is None, "v2's record"),
        freeze.Check("a clean commit", head is not None and clean,
                     f"HEAD {head[:7] if head else 'unknown'}" + ("" if clean else ", changed")),
        # a commit of records alone after the build needs no rebuild (docs/adr/0122)
        freeze.Check("the image is built from its code", head is not None and not image_refused,
                     f"image commit {recipe.get('commit', 'none')[:7]}"
                     + (f": {image_refused[0]}" if image_refused else "")),
    ]  # fmt: skip
    for check in found:
        print(f"{'ok ' if check.ok else 'NO '} {check.name}: {check.detail}")
    for name, entry in three.items():
        print(f"{'ok ' if entry else 'NO '} v2's {name} check on these digests: "
              f"{entry['id'] if entry else 'not passed'}")  # fmt: skip
    if not all(c.ok for c in found) or not all(three.values()):
        print("not ready to freeze v2")
        return 1
    if not confirm:
        print("ready to freeze v2; nothing written without --confirm")
        return 0
    freeze.write({"system": "v2", "digests": now, "commit": head, "image_recipe": recipe,
                  "pins": {"v1": v1["system"] if v1 else None},
                  "frozen": dt.datetime.now().isoformat(timespec="seconds")}, three,
                 V2_FREEZE)  # fmt: skip
    print("froze v2, final")
    return 0
