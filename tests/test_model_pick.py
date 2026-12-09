import json
from pathlib import Path

import pytest

from agentic_ml.agents import systems
from agentic_ml.agents.systems import ModelSettings
from agentic_ml.evaluation import model_pick
from agentic_ml.evaluation.model_pick import Check
from agentic_ml.harness import steps

SIZES = {"small:1b": 900, "big:4b": 3000}


def checks(
    model: str, finished: tuple[bool, ...], test: float, refused: int, seconds: float = 300
) -> list[Check]:
    return [
        Check(model, did, done, test if done else None, refused, seconds)
        for did, done in zip(model_pick.CHECK_DATASETS, finished, strict=True)
    ]


def test_finishing_comes_first_then_the_test_score_with_an_unfinished_check_at_half() -> None:
    reliable = checks("small:1b", (True, True, True), 0.80, refused=9)
    sharper = checks("big:4b", (True, True, False), 0.95, refused=0)
    ranking = model_pick.rank(reliable + sharper, SIZES)
    assert [r["model"] for r in ranking] == ["small:1b", "big:4b"]
    assert ranking[1]["mean_test_roc_auc"] == round((0.95 + 0.95 + 0.5) / 3, 6)


def test_the_test_score_ranks_not_the_locked_estimate() -> None:
    def summary(model: str, estimate: float, test: float | None) -> dict[str, object]:
        return {"model": {"name": model}, "dataset": 23, "ended": "finished", "estimate": estimate,
                "test_roc_auc": test, "refused_calls": 0, "wall_seconds": 600.0}  # fmt: skip

    optimist = Check.from_summary(summary("big:4b", estimate=0.99, test=0.70))
    honest = Check.from_summary(summary("small:1b", estimate=0.80, test=0.80))
    assert (optimist.test_roc_auc, honest.test_roc_auc) == (0.70, 0.80)
    others = [Check(c.model, did, True, c.test_roc_auc, 0, 600.0)
              for c in (optimist, honest) for did in model_pick.CHECK_DATASETS[1:]]  # fmt: skip
    ranking = model_pick.rank([optimist, honest, *others], SIZES)
    assert [r["model"] for r in ranking] == ["small:1b", "big:4b"]


def test_a_finished_check_whose_scoring_failed_counts_as_half() -> None:
    scored = checks("small:1b", (True, True, True), 0.9, refused=0)
    unscored = [*scored[:2], Check("small:1b", scored[2].dataset, True, None, 0, 300)]
    assert model_pick.rank(unscored, SIZES)[0]["mean_test_roc_auc"] == round(2.3 / 3, 6)


def test_ties_go_to_fewer_refused_calls_then_to_the_smaller_model() -> None:
    a = checks("big:4b", (True, True, True), 0.9, refused=1)
    b = checks("small:1b", (True, True, True), 0.9, refused=2)
    assert model_pick.rank(a + b, SIZES)[0]["model"] == "big:4b"
    c = checks("small:1b", (True, True, True), 0.9, refused=1)
    assert model_pick.rank(a + c, SIZES)[0]["model"] == "small:1b"


def test_a_model_missing_a_check_is_not_ranked() -> None:
    with pytest.raises(ValueError, match="has no check"):
        model_pick.rank(checks("small:1b", (True, True, True), 0.9, 0)[:2], SIZES)


def test_a_stronger_model_that_is_too_slow_on_average_is_not_picked() -> None:
    limit = model_pick.TIME_LIMIT_SECONDS
    slow = checks("big:4b", (True, True, True), 0.95, refused=0, seconds=limit + 60)
    quick = checks("small:1b", (True, True, True), 0.85, refused=0, seconds=limit - 60)
    assert model_pick.too_slow(slow, "big:4b") and not model_pick.too_slow(quick, "small:1b")
    assert [r["model"] for r in model_pick.rank(slow + quick, SIZES)] == ["small:1b"]


def test_a_model_past_its_allowance_is_out_before_its_last_check() -> None:
    limit = model_pick.TIME_LIMIT_SECONDS
    two = checks("big:4b", (True, True, True), 0.9, refused=0, seconds=1.6 * limit)[:2]
    assert model_pick.allowance_left(two, "big:4b") < 0
    assert model_pick.too_slow(two, "big:4b")
    assert model_pick.rank(two, SIZES) == []  # out, so its missing check doesn't matter


def test_v1s_model_is_its_record_and_without_one_v1_has_none(tmp_path: Path) -> None:
    """The pick before the record is never read for v1's model."""
    chosen = tmp_path / "v1-model.json"
    (tmp_path / "model-pick.json").write_text(json.dumps(
        {"picked": "qwen3.5:4b", "context": 32768, "too_few_finished": False}))  # fmt: skip
    with pytest.raises(systems.NoModel, match=r"v1-model\.json is missing"):
        systems.model_record(chosen)
    record = {"rule": "docs/adr/0073", "name": "lfm3:1.7b", "context": 32768,
              "ollama_version": "0.40.15", "model_digest": "f609"}  # fmt: skip
    chosen.write_text(json.dumps(record))
    assert systems.model_record(chosen) == systems.ModelRecord(
        "lfm3:1.7b", 32768, "0.40.15", "f609"
    )
    assert systems.settings(chosen) == ModelSettings("lfm3:1.7b", context=32768)


def test_v1s_model_is_read_when_it_is_used_not_on_import(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(systems, "V1_MODEL", tmp_path / "v1-model.json")
    with pytest.raises(systems.NoModel):
        systems.agent("v1")


def test_v1s_model_is_lfm3_as_recorded_for_the_laptop() -> None:
    # lfm3:1.7b as it was served for its gate runs
    assert systems.model_record() == systems.ModelRecord(
        "lfm3:1.7b",
        32768,
        "0.40.15",
        "f609fc0ab12a126dbb26d8ff621a4de89e4b25661ccc9b0a9110c018a7f3f2d4",
    )


def test_no_memory_mode_is_assumed_before_the_memory_test_decides(tmp_path: Path) -> None:
    path = tmp_path / "memory-mode.json"
    with pytest.raises(systems.NoMemoryMode, match="run memory-mode first"):
        systems.memory_mode(path)
    path.write_text(json.dumps({"mode": "page"}))
    assert systems.memory_mode(path) == "page"


def test_every_check_runs_once_and_the_9b_models_checks_run_last() -> None:
    order = model_pick.check_order()
    every = [(m, did) for m in model_pick.CANDIDATES for did in model_pick.CHECK_DATASETS]
    assert sorted(order) == sorted(every)
    assert order[-3:] == [("bonsai-2:9b", did) for did in model_pick.CHECK_DATASETS]
    # the other five rotate per dataset
    others = len(model_pick.CANDIDATES) - len(model_pick.LAST)
    assert [order[i * others][0] for i in range(3)] == ["lfm3:1.7b", "bonsai-2:2b", "bonsai-2:4b"]


def test_the_9b_models_verdict_carries_over_and_other_old_checks_dont(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(steps, "memory_mode", lambda: "unload")
    for n, (model, rules, mode) in enumerate(
        [
            ("bonsai-2:9b", 2, "page"),  # carried over, in either mode
            ("lfm3:1.7b", 2, "page"),  # earlier rules: a record only
            ("bonsai-2:4b", None, None),  # the first checks, from before there were rules
            ("lfm3:1.7b", 3, "page"),  # not the chosen mode
            ("lfm3:1.7b", 3, "unload"),  # counts
        ]
    ):
        folder = tmp_path / "checks" / f"agent-{n}"
        folder.mkdir(parents=True)
        summary = {"model": {"name": model, "context": 32768}, "dataset": 23, "seed": 0}
        if rules is not None:
            summary |= {"check_rules": rules, "memory_mode": mode}
        (folder / "summary.json").write_text(json.dumps(summary))
    counted = [(s["model"]["name"], s["check_rules"]) for _, s in steps.check_tries(tmp_path)]
    assert counted == [("bonsai-2:9b", 2), ("lfm3:1.7b", 3)]
