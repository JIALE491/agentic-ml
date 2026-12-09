"""The quick check: every derived file regenerated from the tracked run files, against its
committed copy."""

import json
from pathlib import Path

from agentic_ml.harness import derived


def measurements(path: Path, *entries: dict[str, object]) -> bytes:
    path.write_text(json.dumps({"note": "n", "measurements": list(entries)}, indent=2) + "\n")
    return path.read_bytes()


def test_a_regenerated_measurement_matches_but_for_when_it_was_written(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    old = {"systems": {"v1": 0.9}, "measured": "2026-11-20T07:21:57"}
    committed = measurements(path, {"systems": {}}, old)
    measurements(path, {"systems": {}}, old, {**old, "measured": "2026-11-20T16:00:00"})
    assert derived.file_difference(path, committed) is None


def test_any_other_change_to_a_derived_file_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    old = {"systems": {"v1": 0.9}, "flagged_kept": None, "measured": "a"}
    committed = measurements(path, old)
    measurements(path, old, {**old, "flagged_kept": {"run": ["nswprice"]}, "measured": "b"})
    assert (
        derived.file_difference(path, committed) == "its last measurement differs in flagged_kept"
    )
    measurements(path, {**old, "systems": {}}, old)
    assert (
        derived.file_difference(path, committed) == "its earlier measurements or its note changed"
    )
    chart = tmp_path / "chart.svg"
    chart.write_text("<svg/>")
    assert derived.file_difference(chart, b"<svg></svg>") == "differs"
    assert derived.file_difference(tmp_path / "gone.svg", b"") == "not written"


def test_a_file_with_no_committed_copy_or_a_failing_command_counts_against_it(
    tmp_path: Path,
) -> None:
    there, absent = tmp_path / "there.svg", tmp_path / "absent.svg"
    there.write_text("<svg/>")

    def write() -> int:
        absent.write_text("<svg/>")
        return 0

    assert derived.regenerate_and_compare([("chart", (there, absent), write)]) == {
        str(absent): "no committed copy"
    }
    assert derived.regenerate_and_compare([("chart", (there,), lambda: 1)]) == {
        str(there): "chart exited 1"
    }
