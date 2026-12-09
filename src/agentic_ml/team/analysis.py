"""Phase 2's numbers: the difficulty rule, the pair scores, the exact McNemar test and the pair
count (the charter's Phase 2 test; docs/adr/0110).

- **A pair is handled** only if the "after" half left the column out and the "before" half kept
  it. The halves are also reported on their own.
- **The calibration rule,** fixed before the first dev run: the signal levels from the easiest,
  stopping at the first where neither system handles more than 90% of its pairs; then, if the
  auditor stays above 90% at every one, the description levels; else the easiest, said so.
- **The test** is an exact McNemar test on the pairs where the two systems differ.
- **The hosts:** each host's rates, and an exact sign test over them, since pairs on one host
  aren't fully independent.
- **The pair count** is the smallest that gives the test 80% power at the dev rates and fits the
  hours left. The power assumes the systems' outcomes on a pair are independent, as the charter's
  figures do.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from scipy.stats import binom

MOST_HANDLED = 0.90  # a level where a system handles more than this is too easy
ALPHA = 0.05
POWER = 0.80
LEAST_PAIRS = 50  # the charter's minimum: the count is never below it (docs/adr/0119, step h)


def pair_key(case: Mapping[str, Any]) -> tuple[Any, ...]:
    return (case["dataset"], case["seed"], case["level"], case.get("wording", 0))


def handled_pairs(
    cases: Sequence[Mapping[str, Any]], unfinished_as_misses: bool = False
) -> dict[tuple[Any, ...], bool]:
    """Each pair's outcome for one system, from its cases: handled if both halves were. A pair
    with a half missing or never committed isn't scored; with `unfinished_as_misses`, a half
    that ran and never committed counts as not handled (docs/adr/0122's sensitivity)."""
    halves: dict[tuple[Any, ...], dict[str, bool | None]] = {}
    for c in cases:
        handled = c["handled"]
        if unfinished_as_misses and handled is None:
            handled = False
        halves.setdefault(pair_key(c), {})[c["half"]] = handled
    return {pair: bool(h["before"] and h["after"]) for pair, h in halves.items()
            if h.get("before") is not None and h.get("after") is not None}  # fmt: skip


def rates(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The pair score and each half's rate, for one system's cases at one level."""
    pairs = handled_pairs(cases)
    found: dict[str, Any] = {
        "pairs": len(pairs),
        "handled": sum(pairs.values()) / len(pairs) if pairs else None,
    }
    for half in ("before", "after"):
        done = [c["handled"] for c in cases if c["half"] == half and c["handled"] is not None]
        found[half] = sum(done) / len(done) if done else None
    return found


def calibrate(
    by_level: Mapping[tuple[float, int], Mapping[str, float | None]],
    levels: Sequence[float],
    wordings: int,
    auditor: str = "v2",
) -> dict[str, Any]:
    """The calibration rule, written before the first run (docs/adr/0110), from each level's
    pair score for each system, by (signal level, description level). `levels` run from the
    easiest. It says which level to run next, or which level it chose:

    1. the signal levels at description level 0, from the easiest, stopping at the first where
       neither system handles more than 90% of its pairs;
    2. if the auditor handled more than 90% at every signal level, the description levels 1 and
       up at the easiest signal level, stopping the same way;
    3. if none qualifies, the easiest level, said so."""

    def qualifies(key: tuple[float, int]) -> bool:
        return all(s is not None and s <= MOST_HANDLED for s in by_level[key].values())

    for level in levels:
        if (level, 0) not in by_level:
            return {"next": [level, 0]}
        if qualifies((level, 0)):
            return {"level": level, "wording": 0, "qualified": True}
    if all((by_level[(level, 0)].get(auditor) or 0) > MOST_HANDLED for level in levels):
        for wording in range(1, wordings):
            key = (levels[0], wording)
            if key not in by_level:
                return {"next": [levels[0], wording]}
            if qualifies(key):
                return {"level": levels[0], "wording": wording, "qualified": True}
    return {
        "level": levels[0],
        "wording": 0,
        "qualified": False,
        "note": f"no level had both systems at or under {MOST_HANDLED:.0%}: the easiest, as the "
        "rule says",
    }


def mcnemar(
    v1: Mapping[tuple[Any, ...], bool], v2: Mapping[tuple[Any, ...], bool]
) -> dict[str, Any]:
    """The exact two-sided McNemar test on the pairs both systems ran."""
    both = sorted(set(v1) & set(v2))
    only_v2 = sum(v2[p] and not v1[p] for p in both)
    only_v1 = sum(v1[p] and not v2[p] for p in both)
    n = only_v1 + only_v2
    p = 1.0 if n == 0 else min(1.0, 2 * float(binom.cdf(min(only_v1, only_v2), n, 0.5)))
    return {"pairs": len(both), "only_v1": only_v1, "only_v2": only_v2, "p_value": p}


def by_host(cases: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float | None]]:
    """Each host's pair score for each system, from both systems' cases."""
    found: dict[str, dict[str, float | None]] = {}
    for host in sorted({c["dataset"] for c in cases}):
        for system in sorted({c["system"] for c in cases}):
            mine = [c for c in cases if c["dataset"] == host and c["system"] == system]
            found.setdefault(str(host), {})[system] = rates(mine)["handled"]
    return found


def sign_test(
    hosts: Mapping[str, Mapping[str, float | None]], first: str = "v1", second: str = "v2"
) -> dict[str, Any]:
    """The exact two-sided sign test over the hosts: on how many the second system handles more
    of its pairs than the first, and on how many fewer. Ties are left out. Pairs on one host
    aren't fully independent, so this is reported next to the McNemar test."""
    more = less = ties = 0
    for found in hosts.values():
        a, b = found.get(first), found.get(second)
        if a is None or b is None:
            continue
        more, less, ties = more + (b > a), less + (b < a), ties + (b == a)
    n = more + less
    p = 1.0 if n == 0 else min(1.0, 2 * float(binom.cdf(min(more, less), n, 0.5)))
    return {"hosts": n + ties, f"{second}_more": more, f"{first}_more": less, "ties": ties,
            "p_value": p}  # fmt: skip


def power(n: int, p1: float, p2: float, alpha: float = ALPHA) -> float:
    """The exact McNemar test's power with n pairs, if v1 handles a pair with chance p1 and v2
    with p2, independently."""
    a = p1 * (1 - p2)  # only v1
    b = p2 * (1 - p1)  # only v2
    discordant = a + b
    if discordant == 0:
        return 0.0
    total = 0.0
    for d in range(n + 1):  # d discordant pairs, then the split between them
        weight = float(binom.pmf(d, n, discordant))
        if weight < 1e-12 or d == 0:
            continue
        k = -1  # the test rejects when min(only_v1, only_v2) <= k
        while 2 * float(binom.cdf(k + 1, d, 0.5)) <= alpha:
            k += 1
        if k < 0:
            continue
        share = b / discordant
        reject = float(binom.cdf(k, d, share)) + float(binom.sf(d - k - 1, d, share))
        total += weight * reject
    return total


def pair_count(p1: float, p2: float, hours_per_pair: float, hours: float,
               most: int = 400, least: int = LEAST_PAIRS) -> dict[str, Any]:  # fmt: skip
    """The larger of `least` and the smallest count with POWER at the dev rates, if it fits the
    hours; else the count the hours allow, to report with a confidence interval instead of a
    pass or fail."""
    fits = math.floor(hours / hours_per_pair)
    for n in range(10, most + 1):
        if power(n, p1, p2) >= POWER:
            n = max(n, least)
            if n <= fits:
                return {"pairs": n, "test": "exact McNemar", "power": round(power(n, p1, p2), 3),
                        "for_power": next(m for m in range(10, n + 1)
                                          if power(m, p1, p2) >= POWER)}  # fmt: skip
            break
    return {
        "pairs": min(fits, most),
        "test": "confidence interval",
        "power": round(power(min(fits, most), p1, p2), 3),
    }
