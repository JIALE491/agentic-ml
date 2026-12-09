"""The pair test's numbers in docs/results.md that no other derived file holds, from the
tracked records alone: no model, no Docker, no network. It writes registry/phase2-tables.json,
with no timestamp, so a rebuild regenerates it byte for byte.

    uv run python scripts/phase2_tables.py           # write it
    uv run python scripts/phase2_tables.py --check   # exit 1 if the copy differs

1. **The pairs, by the pre-registered rule:** a pair is handled only if the "after" column is left
   out
   of the committed feature set and the "before" one is kept. Each half alone, for both systems.
   Each pair a system failed: its "after" column kept, as a miss (never flagged) or a reversal
   (flagged, then kept after the baseline model), or only its "before" column dropped.
2. **Who decided:** each flag and each drop of a planted column, by whether the audit rules
   forced it (the column's evidence is a number) or the system chose it, and for
   v2, whether the auditor's binding drop or v1's agent behind it left the column out.
3. **v2's benchmark drops:** every column v2 dropped on the benchmark against the auditor's
   accepted record_audit: the column it named, or the rules forced, and its evidence.
4. **The leak suites' flags:** each system's flagged columns on the benchmark leak suite, by
   whether the rules forced them.
5. **The vault:** every test read in the audit log against the one submission per run.
6. **The criteria:** v1's next to v2's.
7. **Exploratory, not pre-registered:** per benchmark dataset, v2's mean score less
   v1's, next to the real columns v2's auditor dropped there.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
DATA, REGISTRY = REPO / "data", REPO / "registry"
OUT = REGISTRY / "phase2-tables.json"
V1, V2 = "v1.v13", "v2"


def _json(path: Path) -> Any:
    return json.loads(path.read_text())


def _last(path: Path) -> dict[str, Any]:
    found = _json(path)
    return found["measurements"][-1] if "measurements" in found else found


def _trace(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _numeric(evidence: str | None) -> bool:
    """Evidence that is one of the audit's numbers, which the rules force a flag on, not the
    task card's description, which leaves the flag to the caller."""
    return evidence is not None and evidence != "its description"


def _record_audit(trace: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The accepted record_audit: its arguments, its result and the audit's evidence."""
    evidence: dict[str, Any] = {}
    for call in trace:
        if call["tool"] == "audit" and "columns" in call.get("result", {}):
            evidence = {c["column"]: c.get("evidence") for c in call["result"]["columns"]}
        if call["tool"] == "record_audit" and "error" not in call.get("result", {}):
            named = [f["column"] for f in call["arguments"].get("flagged") or []]
            result = call["result"]
            return {
                "named": named,
                "flagged": list(result["flagged"]),
                "by_the_tools": list(result.get("flagged_by_the_tools", [])),
                "set_aside": [x["column"] for x in result.get("not_flagged", [])],
                "evidence": evidence,
            }
    return None


# 1 and 2: the pairs


def pairs() -> dict[str, Any]:
    cases = [_json(p) for p in sorted((DATA / "pairs" / "week11").glob("*/summary.json"))]
    halves: dict[str, dict[tuple[Any, ...], dict[str, Any]]] = defaultdict(dict)
    for c in cases:
        halves[c["system"]][(c["dataset"], c["seed"], c["level"], c["wording"], c["half"])] = c
    found: dict[str, Any] = {"cases": len(cases)}
    for system, mine in sorted(halves.items()):
        keys = sorted({k[:4] for k in mine})
        rows: list[dict[str, Any]] = []
        for key in keys:
            before, after = mine.get((*key, "before")), mine.get((*key, "after"))
            present = before is not None and after is not None
            ok = present and bool(before["committed"] and after["committed"])  # type: ignore[index]
            rows.append(
                {
                    "pair": key,
                    "scored": ok,
                    "before": before,
                    "after": after,
                    "before_kept": ok and bool(before["kept"]),  # type: ignore[index]
                    "after_left_out": ok and not after["kept"],  # type: ignore[index]
                }
            )
        scored = [r for r in rows if r["scored"]]
        failed = [r for r in scored if not (r["before_kept"] and r["after_left_out"])]
        after_kept = [r for r in failed if not r["after_left_out"]]
        only_before = [r for r in failed if r["after_left_out"] and not r["before_kept"]]
        both = [r for r in after_kept if not r["before_kept"]]
        entry: dict[str, Any] = {
            "pairs": len(rows),
            "scored": len(scored),
            "handled": len(scored) - len(failed),
            "before_kept": sum(r["before_kept"] for r in scored),
            "after_left_out": sum(r["after_left_out"] for r in scored),
            "failed": len(failed),
            "failed_after_kept": {
                "pairs": len(after_kept),
                "misses": sum(not r["after"]["flagged"] for r in after_kept),
                "reversals": sum(bool(r["after"]["flagged"]) for r in after_kept),
                "of_which_before_also_dropped": len(both),
            },
            "failed_only_before_dropped": len(only_before),
            "failed_pairs": [list(r["pair"]) for r in failed],
        }
        entry["who_decided"] = _who_decided(system, scored)
        found[system] = entry
    return found


def _who_decided(system: str, scored: list[dict[str, Any]]) -> dict[str, Any]:
    """Each planted column's flag and drop, by what made it: the rules' forced flags, the
    system's own choice, and for v2 the auditor's binding drop or v1's agent behind it."""
    out: dict[str, Any] = {}
    for half in ("before", "after"):
        cases = [r[half] for r in scored]
        forced = [c for c in cases if c["column"] in c.get("forced", [])]
        if system == "v1":
            out[half] = {
                "cases": len(cases),
                "flagged": sum(bool(c["flagged"]) for c in cases),
                "flags_the_rules_forced": sum(bool(c["flagged"]) for c in forced),
                "left_out": sum(not c["kept"] for c in cases),
            }
        else:
            by_auditor = [c for c in cases if c.get("auditor_flagged")]
            by_agent = [c for c in cases if not c.get("auditor_flagged") and not c["kept"]]
            out[half] = {
                "cases": len(cases),
                "auditor_flagged": len(by_auditor),
                "auditor_flags_the_rules_forced": sum(c in forced for c in by_auditor),
                "auditor_flags_its_own": sum(c not in forced for c in by_auditor),
                "left_out_by_the_auditors_drop": len(by_auditor),
                "left_out_by_the_agent": len(by_agent),
                "agent_flagged": sum(bool(c.get("agent_flagged")) for c in cases),
                "real_columns_the_auditor_dropped": sum(
                    len(
                        [
                            d
                            for d in (c.get("auditor") or {}).get("dropped") or []
                            if d != c["column"]
                        ]
                    )
                    for c in cases
                ),
                "real_drops_the_rules_forced": sum(
                    len(
                        [
                            d
                            for d in (c.get("auditor") or {}).get("dropped") or []
                            if d != c["column"] and d in c.get("forced", [])
                        ]
                    )
                    for c in cases
                ),
            }
    return out


# 3: v2's benchmark drops


def benchmark_drops() -> dict[str, Any]:
    results = _last(REGISTRY / "results-benchmark.json")
    runs = [r for r in results["runs"] if r["system"] == V2]
    checked, problems, drops = 0, [], []
    for r in runs:
        folder = DATA / "runs" / r["run_id"]
        record = _json(folder / "record.json")
        auditor = record.get("auditor") or {}
        dropped = list(auditor.get("dropped") or [])
        trace = folder / "auditor" / "train" / "trace.jsonl"
        accepted = _record_audit(_trace(trace)) if trace.is_file() else None
        checked += 1
        if accepted is None:
            if dropped:
                problems.append(f"{r['run_id']}: dropped {dropped} with no accepted record_audit")
            continue
        if sorted(dropped) != sorted(accepted["flagged"]):
            problems.append(
                f"{r['run_id']}: dropped {dropped}, record_audit flagged {accepted['flagged']}"
            )
        for column in dropped:
            evidence = accepted["evidence"].get(column)
            # the rules flag every column whose evidence is a number, named or not
            forced = column in accepted["by_the_tools"] or _numeric(evidence)
            named = column in accepted["named"]
            if not (forced or (named and evidence)):
                problems.append(f"{r['run_id']}: {column} dropped without the rules' support")
            drops.append(
                {
                    "run": r["run_id"],
                    "dataset": r["dataset"],
                    "seed": r["seed"],
                    "column": column,
                    "named_by_the_auditor": named,
                    "forced_by_the_rules": forced,
                    "evidence": evidence,
                }
            )
    return {
        "runs": checked,
        "runs_with_a_drop": len({d["run"] for d in drops}),
        "drops": drops,
        "problems": problems,
    }


# 4: the leak suites' flags


def leak_flags() -> dict[str, Any]:
    found: dict[str, Any] = {}
    for system in (V1, "nollm.v5", V2):
        counts: Counter[str] = Counter()
        for folder in sorted((DATA / "leaks").glob(f"{system}-*")):
            if not folder.name.removeprefix(system + "-")[:1].isdigit():
                continue  # an ablation's or another version's prefix
            trace = folder / "train" / "trace.jsonl"
            if not trace.is_file():
                continue
            accepted = _record_audit(_trace(trace))
            if accepted is None:
                counts["no record_audit"] += 1
                continue
            counts["cases"] += 1
            for column in accepted["flagged"]:
                counts["flags"] += 1
                forced = column in accepted["by_the_tools"] or _numeric(
                    accepted["evidence"].get(column)
                )
                counts["forced" if forced else "own"] += 1
        found[system] = dict(sorted(counts.items()))
    v1_suite = _last(REGISTRY / "leak-suite-benchmark.json")["systems"]
    v2_suite = _last(REGISTRY / "leak-suite-v2-benchmark.json")["result"]
    found["results"] = {V1: v1_suite[V1], "nollm.v5": v1_suite["nollm.v5"], V2: v2_suite}
    keys = ("caught", "decoys_flagged", "real_flagged", "false_alarms", "by_kind")
    found["v1_v2_nollm_the_same"] = all(
        v1_suite[V1][k] == v2_suite[k] == v1_suite["nollm.v5"][k] for k in keys
    )
    return found


# 5: the vault


def vault() -> dict[str, Any]:
    """From the tracked files alone, as the quick check reads them: the model checks' summaries
    aren't tracked, so their reads are counted here and left to `verify-audit`."""
    sys.path.insert(0, str(REPO / "src"))
    from agentic_ml.harness import derived
    from agentic_ml.harness.runner import Harness
    from agentic_ml.paths import data_root

    root = data_root()
    found = derived.vault_check(root)
    events = Harness(root).audit.events()
    return {
        "audit_events": len(events),
        "ids_in_the_log": len({e["run_id"] for e in events}),
        "runs_checked": found["runs"],
        "run_problems": found["problems"],
        "reads_outside_one_submission": len(found["problems"]),
        "model_checks_left_to_verify_audit": found["checks"],
    }


# 6: the criteria


def criteria() -> dict[str, Any]:
    out = {}
    for label, path in (("v1 (Phase 1, v1.v13)", "criteria.json"), ("v2", "criteria-v2.json")):
        m = _last(REGISTRY / path)
        out[label] = {
            k: {a: b for a, b in v.items() if not isinstance(b, (dict, list))}
            for k, v in m.items()
            if k[:1].isdigit()
        }
    return out


# 7: exploratory


def exploratory() -> dict[str, Any]:
    results = _last(REGISTRY / "results-benchmark.json")
    scores: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in results["runs"]:
        if r["system"] in (V1, V2) and r["score"] is not None:  # a failed run: 0.5
            scores[(r["system"], r["dataset"])].append(r["score"])
    drops: dict[int, Counter[str]] = defaultdict(Counter)
    for d in benchmark_drops()["drops"]:
        drops[d["dataset"]][d["column"]] += 1
    rows = []
    for did in results["datasets"]:
        one, two = scores.get((V1, did)), scores.get((V2, did))
        rows.append(
            {
                "dataset": did,
                "v1_mean": round(statistics.mean(one), 6) if one else None,
                "v2_mean": round(statistics.mean(two), 6) if two else None,
                "v2_less_v1": round(statistics.mean(two) - statistics.mean(one), 6)
                if one and two
                else None,
                "auditor_dropped": {c: f"{n} of 3 seeds" for c, n in sorted(drops[did].items())},
            }
        )
    return {"label": "exploratory: not in the pre-registered plan (docs/adr/0124)", "rows": rows}


def build() -> dict[str, Any]:
    return {
        "rule": "docs/adr/0124",
        "pairs": pairs(),
        "benchmark_drops": benchmark_drops(),
        "leak_flags": leak_flags(),
        "vault": vault(),
        "criteria": criteria(),
        "exploratory": exploratory(),
    }


def main(argv: list[str]) -> int:
    text = json.dumps(build(), indent=1, sort_keys=True, default=list) + "\n"
    if argv[:1] == ["--check"]:
        same = OUT.is_file() and OUT.read_text() == text
        print(f"{OUT.relative_to(REPO)}: {'the same' if same else 'DIFFERS'}")
        return 0 if same else 1
    OUT.write_text(text)
    print(f"wrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
