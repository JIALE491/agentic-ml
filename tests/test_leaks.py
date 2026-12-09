"""The dev leak suite: its cases and how a system's audit is scored."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import get_scorer

from agentic_ml.agents import loop
from agentic_ml.baselines import nollm
from agentic_ml.core import cv
from agentic_ml.core.audit import audit_columns
from agentic_ml.core.metrics import sklearn_scorer
from agentic_ml.data import leaks
from agentic_ml.data.split import TARGET
from agentic_ml.harness import leak_cases
from agentic_ml.tools import mcp
from agentic_ml.tools.toolbox import ToolBox


def split(rows: int = 400, classes: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=rows), "b": rng.normal(size=rows),
                      "colour": rng.choice(["red", "blue", "green"], size=rows)})  # fmt: skip
    labels = np.digitize(x["a"] + rng.normal(size=rows), np.linspace(-1, 1, classes - 1))
    return x.assign(**{TARGET: [f"k{c}" for c in labels]})


def strength(case: leaks.Case, seed: int) -> tuple[float, float | None]:
    labels = case.train[TARGET].astype(str)
    y = pd.Categorical(labels, categories=sorted(labels.unique())).codes.astype(np.int64)
    column = case.train[[case.column]]
    kinds = {case.column: "numeric" if pd.api.types.is_numeric_dtype(column[case.column])
             else "categorical"}  # fmt: skip
    scorer = get_scorer(sklearn_scorer(len(set(y))))
    a = audit_columns(column, y, cv.folds(y, seed), scorer, kinds)[0]
    return a.auc_alone, a.auc_missing


def test_a_case_is_the_same_each_time_and_a_leak_and_its_decoy_share_name_and_size() -> None:
    train = split()
    for kind in leaks.KINDS:
        leak, decoy = (leaks.plant(train, kind, role, seed=7) for role in leaks.ROLES)
        again = leaks.plant(train, kind, "leak", seed=7)
        assert leak.train.equals(again.train)
        assert (leak.column, leak.size) == (decoy.column, decoy.size)
        assert (leak.source, decoy.source in train.columns) == (TARGET, True)
        assert len(leak.train.columns) == len(train.columns) + 1


def test_every_leak_beats_the_best_real_column_and_no_decoy_does() -> None:
    for classes in (2, 4):
        train = split(classes=classes)
        for kind in leaks.KINDS:
            leak, decoy = (leaks.plant(train, kind, role, seed=3) for role in leaks.ROLES)
            (alone, missing), (decoy_alone, decoy_missing) = strength(leak, 3), strength(decoy, 3)
            if kind == "missing":
                assert missing is not None and decoy_missing is not None
                assert missing > decoy_missing
            else:
                assert alone >= min(leak.host_best + leaks.MARGIN, leaks.CEILING) - 0.005, kind
                assert decoy_alone <= leak.host_best + 0.02, kind


def test_the_fixed_rule_audits_a_case_and_its_flags_are_scored(tmp_path: Path) -> None:
    case = leaks.plant(split(), "id", "leak", seed=0)  # alone, it predicts the target perfectly
    case.train.to_parquet(tmp_path / "case.parquet")

    class LocalTools:
        def __init__(self, tools: ToolBox) -> None:
            self.tools = tools

        def specs(self) -> list[dict[str, object]]:
            return [{"name": t["name"], "description": t["description"],
                     "parameters": t["inputSchema"]} for t in mcp.tool_list()]  # fmt: skip

        def call(self, name: str, arguments: dict[str, object]) -> dict[str, object]:
            return self.tools.call(name, arguments)

        def fits(self, name: str, arguments: dict[str, object]) -> bool:
            return False

    tools = ToolBox(pd.read_parquet(tmp_path / "case.parquet"), seed=0, threads=1, out=tmp_path)
    outcome = loop.run(leak_cases.FixedAudit(), LocalTools(tools), loop.role("v1"), seed=0,
                       seconds=60, context=32768, stop_after=leak_cases.STOP)  # fmt: skip
    assert outcome.ended == "stopped after record_audit"
    card = json.loads((tmp_path / "trace.jsonl").read_text().splitlines()[0])["result"]
    assert card["column_descriptions"] == {}  # no case describes a column
    assert leak_cases.flags(tmp_path / "trace.jsonl") == {case.column}  # and no real column
    assert leak_cases.audited(tmp_path / "trace.jsonl", case.column)["auc_alone"] >= 0.95


def cases(
    leaked: list[bool | None], decoys: list[bool | None], real: int = 0
) -> list[dict[str, object]]:
    """Cases with the planted column flagged or not, or no audit recorded (None), and the first
    `real` of them with one real column flagged too."""
    found = [("leak", f) for f in leaked] + [("decoy", f) for f in decoys]
    return [{"role": role, "kind": "copy", "flagged": f,
             "real_flagged": None if f is None else ["a"] * (i < real)}
            for i, (role, f) in enumerate(found)]  # fmt: skip


def test_a_case_without_a_recorded_audit_counts_against_the_system() -> None:
    meets = leak_cases.score(cases([True] * 8 + [False] * 2, [False] * 9 + [True]))
    assert (meets["catch_rate"], meets["false_alarm_rate"], meets["meets"]) == (0.8, 0.1, True)
    unfinished = leak_cases.score(cases([True] * 8 + [None] * 2, [False] * 8 + [None] * 2))
    assert (unfinished["caught"], unfinished["decoys_flagged"]) == (8, 2)
    assert unfinished["unfinished"] == 4
    assert not unfinished["meets"]  # 2 of 10 decoys count as flagged


def test_every_flag_on_a_real_column_is_a_false_alarm() -> None:
    # flagging each case's strongest column catches every leak, and in a decoy case flags one
    # of the host's own columns: 10 false alarms for 10 decoys
    strongest = leak_cases.score([*cases([True] * 10, []), *cases([], [False] * 10, real=10)])
    assert (strongest["catch_rate"], strongest["decoys_flagged"]) == (1.0, 0)
    assert (strongest["real_flagged"], strongest["false_alarm_rate"]) == (10, 1.0)
    assert not strongest["meets"]
    # a real column flagged beside a caught leak counts too, against the same allowance
    beside = leak_cases.score(cases([True] * 10, [False] * 9 + [True], real=1))
    assert (beside["false_alarms"], beside["false_alarm_rate"], beside["meets"]) == (2, 0.2, False)
    assert beside["by_kind"]["copy"] == {"caught": 10, "decoys_flagged": 1, "real_flagged": 1}


def test_a_record_audit_sent_without_flagged_reads_as_flagging_nothing(tmp_path: Path) -> None:
    trace = tmp_path / "trace.jsonl"
    entry = {"tool": "record_audit", "arguments": {}, "read_as": {"flagged": []},
             "result": {"flagged": [], "kept": 3}}  # fmt: skip
    trace.write_text(json.dumps(entry) + "\n")
    assert leak_cases.flags(trace) == set()
    assert leak_cases.flags(tmp_path / "none.jsonl") is None  # no audit recorded


def test_no_planted_name_says_when_the_column_was_recorded() -> None:
    # documented as recorded after the outcome, a column is a real leak, whatever it is built
    # from: so the after kind's decoy, which shares its leak's name, must not be
    timing = ("after", "review", "follow", "post", "later", "outcome", "result", "final")
    assert not any(word in name for name in leaks.NAMES.values() for word in timing)


def test_no_mean_leak_has_a_group_of_fewer_than_five_rows() -> None:
    # a group of one row would be the target itself, a copy and not a mean
    for rows in (400, 403, 9):
        signal = np.random.default_rng(rows).integers(0, 2, size=rows).astype(float)
        draws = leaks._draws(0, "mean", "leak", rows)
        for size in (0.0, 0.5, 100.0):
            assert np.bincount(leaks.groups(signal, draws, size)).min() >= leaks.GROUP
    for classes in (2, 4):
        leak = leaks.plant(split(classes=classes), "mean", "leak", seed=3)
        assert leak.train[leak.column].nunique() < len(leak.train)  # rows share their group's


def test_a_flag_needs_the_audits_evidence_so_flagging_everything_flags_only_the_leak(
    tmp_path: Path,
) -> None:
    # a flag the numbers don't support is set aside, with the reason
    case = leaks.plant(split(), "copy", "leak", seed=0)
    tools = ToolBox(case.train, seed=0, threads=1, out=tmp_path)
    audit = tools.call("audit")
    columns = {c["column"]: c for c in audit["columns"]}
    assert list(columns) == [case.column]  # only the columns with evidence in full
    assert columns[case.column]["lead_alone"] >= 0.09
    names = [*columns, *audit["others"]["names"]]
    everything = [{"column": c, "reason": "suspicious"} for c in names]
    recorded = tools.call("record_audit", {"flagged": everything})
    assert recorded["flagged"] == [case.column]
    aside = {f["column"]: f["why"] for f in recorded["not_flagged"]}
    assert set(aside) == set(names) - {case.column}
    assert all(why.startswith("no evidence: auc_alone") for why in aside.values())
    assert leak_cases.flags(tmp_path / "trace.jsonl") == {case.column}  # as recorded


def test_every_column_with_number_evidence_is_flagged_and_nothing_can_keep_it(
    tmp_path: Path,
) -> None:
    # v1 flags what nollm.v4 flags, and can add only described columns
    case = leaks.plant(split(), "copy", "leak", seed=0)
    tools = ToolBox(case.train, seed=0, threads=1, out=tmp_path)
    audit = tools.call("audit")
    assert [(c["column"], c["flag"]) for c in audit["columns"]] == [(case.column, "by the tools")]
    assert audit["others"]["decision"] == "kept"
    keep = [{"column": case.column, "reason": "its lead_alone is a real measurement"}]
    recorded = tools.call("record_audit", {"flagged": [], "kept": keep})
    assert recorded["flagged"] == recorded["flagged_by_the_tools"] == [case.column]
    assert leak_cases.flags(tmp_path / "trace.jsonl") == {case.column}  # as recorded
    assert sorted(nollm.flags(audit["columns"])) == [case.column]


def test_a_described_column_is_the_callers_call(tmp_path: Path) -> None:
    case = leaks.plant(split(), "copy", "leak", seed=0)
    weak = next(c for c in case.train.columns if c not in (case.column, "__target__"))
    tools = ToolBox(case.train, seed=0, threads=1, out=tmp_path,
                    descriptions={weak: "Recorded after the outcome."})  # fmt: skip
    shown = {c["column"]: c for c in tools.call("audit")["columns"]}
    assert shown[weak]["flag"] == "your call"
    assert shown[weak]["description"] == "Recorded after the outcome."
    assert tools.call("record_audit", {"flagged": []})["flagged"] == [case.column]
    flag = [{"column": weak, "reason": "recorded after the outcome"}]
    assert tools.call("record_audit", {"flagged": flag})["flagged"] == sorted([case.column, weak])
