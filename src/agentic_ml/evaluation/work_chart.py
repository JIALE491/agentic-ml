"""v1's score against the work it spent, as an SVG chart for its dev report (docs/adr/0070).

One dot per dev run. A run's work is the configurations it scored: v1's from its trace, FLAML's
its budget, which it always runs to, and LightGBM's defaults one. Its score is its test ROC AUC
minus the no-LLM baseline's mean on the same dataset. That baseline always spends the whole
budget, so it is the zero line, and datasets of every difficulty share one axis. A failed run
isn't drawn: it scores 0.5 by the rules (docs/adr/0013), and the report counts it.

Colours: v1 in one accent hue, the baselines in gray, from the reference palette, with its own
steps for dark mode. Each dot's title gives its run, for a viewer that shows titles on hover.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path

from agentic_ml.core.run_record import RunRecord
from agentic_ml.evaluation import run_files
from agentic_ml.tools.toolbox import CONFIGURATIONS

NOLLM = "nollm.v5"  # the no-LLM version on the current tools (docs/adr/0096)
NOLLM_BEFORE = "nollm.v3"  # the one the report used before it
CONTEXT = {"lgbm": "LightGBM's defaults", "flaml.v3": "FLAML"}  # the gray dots
WIDTH, HEIGHT = 720, 470
LEFT, RIGHT, TOP, BOTTOM = 84, 700, 118, 392  # the plot area
X_TICKS = (1, 2, 5, 10, 20, 50, 100, 200)
X_LOW, X_HIGH = 0.8, 260.0  # a little room past 1 and 200
STEPS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
MINUS = "\N{MINUS SIGN}"  # for the axis's negative ticks
STYLE = """
svg { --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
      --grid: #e1e0d9; --axis: #c3c2b7; --accent: #2a78d6; --context: #898781; }
@media (prefers-color-scheme: dark) {
  svg { --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
        --grid: #2c2c2a; --axis: #383835; --accent: #3987e5; --context: #898781; }
}
text { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; fill: var(--ink-2); }
.title { font-size: 15px; font-weight: 600; fill: var(--ink); }
.small { font-size: 12px; }
.tick { font-size: 11px; font-variant-numeric: tabular-nums; fill: var(--muted); }
.grid { stroke: var(--grid); stroke-width: 1; }
.axis { stroke: var(--axis); stroke-width: 1; }
.zero { stroke: var(--ink-2); stroke-width: 1; }
.dot { stroke: var(--surface); stroke-width: 2; }
.v1 { fill: var(--accent); }
.context { fill: var(--context); }
.hit { fill: transparent; }
"""


@dataclass(frozen=True)
class Point:
    run_id: str
    system: str
    dataset: int
    seed: int
    configurations: int
    score: float
    against: float  # the score minus the no-LLM baseline's mean on the dataset


def configurations_scored(trace: Path, budget: int = CONFIGURATIONS) -> int:
    """How many configurations a run that used the tools scored: its budget, less the fewest
    its results said were left. A missing trace, or one that never says, is an error, not a
    dot left out of the chart (docs/adr/0101)."""
    left = []
    for entry in run_files.trace(trace.parent):
        result = entry.get("result")
        if isinstance(result, dict) and isinstance(result.get("trials_left"), int):
            left.append(result["trials_left"])
    if not left:
        raise run_files.RunFileError(f"{trace} never says how many configurations were left")
    return budget - min(left)


def points(records: Iterable[RunRecord], v1: str, runs: Path) -> list[Point]:
    """The dots: v1's scored runs and the gray baselines', on datasets the no-LLM baseline
    scored."""
    final = [r for r in records if r.status == "scored" and r.score is not None]
    baseline: dict[int, list[float]] = {}
    for r in final:
        if r.system == NOLLM and r.score is not None:
            baseline.setdefault(r.dataset_id, []).append(r.score)
    found = []
    for r in final:
        if r.system not in (v1, *CONTEXT) or r.dataset_id not in baseline or r.score is None:
            continue
        work = (configurations_scored(runs / r.run_id / "train" / "trace.jsonl")
                if r.system == v1 else 1 if r.system == "lgbm" else CONFIGURATIONS)  # fmt: skip
        against = r.score - statistics.mean(baseline[r.dataset_id])
        found.append(Point(r.run_id, r.system, r.dataset_id, r.seed, max(work, 1), r.score,
                           against))  # fmt: skip
    return found


def _x(configurations: float) -> float:
    span = math.log(X_HIGH) - math.log(X_LOW)
    return LEFT + (math.log(configurations) - math.log(X_LOW)) / span * (RIGHT - LEFT)


def _ticks(low: float, high: float) -> tuple[list[float], float, float]:
    """Round ticks over the scores, with zero among them, and the axis's ends."""
    low, high = min(low, 0.0), max(high, 0.0)
    pad = max((high - low) * 0.08, 0.001)
    low, high = low - pad, high + pad
    step = next((s for s in STEPS if (high - low) / s <= 7), STEPS[-1])
    first, last = math.floor(low / step), math.ceil(high / step)
    return [round(i * step, 6) for i in range(first, last + 1)], first * step, last * step


def _signed(value: float, step: float) -> str:
    places = max(0, -math.floor(math.log10(step) + 1e-9))
    if abs(value) < step / 2:
        return "0"
    return f"{'+' if value > 0 else MINUS}{abs(value):.{places}f}"


def svg(found: Sequence[Point], v1: str, names: Mapping[int, str], failed: int) -> str:
    """The chart, as a standalone SVG file."""
    ticks, low, high = _ticks(min(p.against for p in found), max(p.against for p in found))
    step = ticks[1] - ticks[0] if len(ticks) > 1 else 0.01

    def y(value: float) -> float:
        return BOTTOM - (value - low) / (high - low) * (BOTTOM - TOP)

    mine = [p for p in found if p.system == v1]
    datasets = len({p.dataset for p in mine})
    note = ""
    if failed:
        note = f" {failed} failed {'run is' if failed == 1 else 'runs are'} not drawn."
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">',
        f"<style>{STYLE}</style>",
        f'<title id="title">{escape(v1)}: score against the work spent</title>',
        f'<desc id="desc">One dot per dev run: {len(mine)} runs of {escape(v1)} on {datasets} '
        "datasets, beside LightGBM's defaults and FLAML. The score is the test ROC AUC minus the "
        "no-LLM baseline's mean on the same dataset. The numbers are in registry/v1-dev.json."
        "</desc>",
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="var(--surface)"/>',
        f'<text class="title" x="24" y="34">{escape(v1)}: score against the work spent</text>',
        '<text class="small" x="24" y="56">Each dot is one dev run. Its score is its test ROC '
        "AUC minus the no-LLM baseline's mean on the</text>",
        '<text class="small" x="24" y="73">same dataset; that baseline always scores all 200 '
        f"configurations, so it is the zero line.{escape(note)}</text>",
    ]
    legend = [("v1", f"{v1}, {len(mine)} runs"), ("context", "LightGBM's defaults and FLAML")]
    x = 24.0
    for kind, label in legend:
        out.append(f'<circle class="dot {kind}" cx="{x + 5}" cy="96" r="5"/>')
        out.append(f'<text class="small" x="{x + 16}" y="100">{escape(label)}</text>')
        x += 26 + 6.6 * len(label)
    out.append(f'<line class="zero" x1="{x}" y1="96" x2="{x + 18}" y2="96"/>')
    out.append(f'<text class="small" x="{x + 24}" y="100">the no-LLM baseline\'s mean</text>')
    for tick in ticks:
        ty = y(tick)
        out.append(f'<line class="{"zero" if tick == 0 else "grid"}" x1="{LEFT}" y1="{ty:.1f}" '
                   f'x2="{RIGHT}" y2="{ty:.1f}"/>')  # fmt: skip
        out.append(f'<text class="tick" x="{LEFT - 8}" y="{ty + 4:.1f}" text-anchor="end">'
                   f"{_signed(tick, step)}</text>")  # fmt: skip
    out.append(f'<line class="axis" x1="{LEFT}" y1="{BOTTOM}" x2="{RIGHT}" y2="{BOTTOM}"/>')
    for tick in X_TICKS:
        tx = _x(tick)
        out.append(f'<line class="axis" x1="{tx:.1f}" y1="{BOTTOM}" x2="{tx:.1f}" '
                   f'y2="{BOTTOM + 5}"/>')  # fmt: skip
        out.append(f'<text class="tick" x="{tx:.1f}" y="{BOTTOM + 19}" text-anchor="middle">'
                   f"{tick}</text>")  # fmt: skip
    out.append(f'<text class="tick" x="{_x(1):.1f}" y="{BOTTOM + 34}" text-anchor="middle">'
               "LightGBM's defaults</text>")  # fmt: skip
    out.append(f'<text class="tick" x="{_x(200):.1f}" y="{BOTTOM + 34}" text-anchor="middle">'
               "FLAML</text>")  # fmt: skip
    out.append(f'<text class="small" x="{(LEFT + RIGHT) / 2}" y="{HEIGHT - 20}" '
               'text-anchor="middle">Configurations scored, of a budget of 200 (log scale)'
               "</text>")  # fmt: skip
    out.append(f'<text class="small" transform="translate(22 {(TOP + BOTTOM) / 2}) rotate(-90)" '
               'text-anchor="middle">Test ROC AUC, against the no-LLM baseline</text>')  # fmt: skip
    for p in sorted(found, key=lambda p: p.system == v1):  # v1's dots on top
        kind = "v1" if p.system == v1 else "context"
        name = names.get(p.dataset, str(p.dataset))
        label = (f"{CONTEXT.get(p.system, p.system)} on {name}, seed {p.seed}: "
                 f"{p.configurations} configurations, test ROC AUC {p.score:.4f}, "
                 f"{p.against:+.4f} against the no-LLM baseline")  # fmt: skip
        cx, cy = _x(p.configurations), y(p.against)
        out.append(f"<g><title>{escape(label)}</title>"
                   f'<circle class="hit" cx="{cx:.1f}" cy="{cy:.1f}" r="12"/>'
                   f'<circle class="dot {kind}" cx="{cx:.1f}" cy="{cy:.1f}" r="4.5"/>'
                   "</g>")  # fmt: skip
    out.append("</svg>")
    return "\n".join(out) + "\n"
