"""The platform track's commands, joined to `agentic-ml`'s like v2's."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

from agentic_ml.agents.systems import memory_mode
from agentic_ml.harness import steps
from agentic_ml.harness.runner import Harness, RunSpec
from agentic_ml.paths import data_root
from agentic_ml.platform import (
    approvals,
    doctor,
    evals,
    guard,
    model_check,
    mydata,
    profiles,
    resume,
    strip,
    trace_view,
    trial,
)


def cmd_which_evals(args: argparse.Namespace) -> int:
    """The checks the changed paths need: the paths as arguments, or one per line on stdin."""
    paths = args.paths or [line.strip() for line in sys.stdin if line.strip()]
    for name in evals.required(paths):
        print(f"{name}: {evals.CHECKS[name]}")
    return 0


def cmd_trace(args: argparse.Namespace) -> int:
    """One run's trace from its files: an OTLP/JSON file and a summary."""
    folder = Path(args.run) if "/" in args.run else data_root() / "runs" / args.run
    try:
        root = trace_view.build(folder)
    except trace_view.TraceError as error:
        print(error, file=sys.stderr)
        return 1
    out = Path(args.out) if args.out else data_root() / "traces" / f"{folder.name}.otlp.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(trace_view.otlp(root), indent=1) + "\n")
    print("\n".join(trace_view.summary(root)))
    print(f"  written: {out}")
    return 0


def cmd_guard_suite(args: argparse.Namespace) -> int:
    """v2.guard on one of its suites."""
    return guard.run(args.suite, args.folder)


def cmd_strip_suite(args: argparse.Namespace) -> int:
    """v2.strip on one of its suites."""
    return strip.run(args.suite, args.folder or "", args.texts)


def cmd_strip_check(args: argparse.Namespace) -> int:
    """What v2.strip's rule would remove from every real and recorded description.
    Exits 1 if it would remove any."""
    found = strip.check(data_root())
    out = data_root() / "platform" / "strip" / "check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(found, indent=2) + "\n")
    print(f"read: {found['read']}")
    for item in found["removed"]:
        print(f"{item['source']} {item['where']}: {item['why']}: {item['sentence']!r}")
    print(f"{len(found['removed'])} sentences removed; written: {out}")
    return 1 if found["removed"] else 0


def cmd_resume(args: argparse.Namespace) -> int:
    """A stopped run's next attempt, its model answering from the stopped one's log first."""
    spec = RunSpec(args.system, args.dataset, args.seed)
    role = steps.roles().get(spec.did)
    if role is None:
        print(f"no dataset {spec.did} in the draw", file=sys.stderr)
        return 1
    memory_mode()  # the CLI's checks before an agent's run (cli/runs.py)
    steps.served_as_recorded()
    harness = Harness(data_root())
    with harness.locked():
        try:
            record = resume.resume(harness, spec, role)
        except resume.NothingToResume as nothing:
            print(nothing, file=sys.stderr)
            return 1
    print((harness.runs / record.run_id / resume.SUMMARY).read_text(), end="")
    return 0 if record.status == "scored" else steps.RECORDED


def cmd_resume_check(args: argparse.Namespace) -> int:
    """The live check of resuming: a v1 run killed after its first calls, then resumed."""
    return resume.live_check(args.folder)


def _shown(found: approvals.Request) -> str:
    said = f" ({found.reason})" if found.reason else ""
    return (f"{found.id}: {found.system} on dataset {found.dataset}, seed {found.seed}: "
            f"{found.status}{said}, asked {found.asked_at}")  # fmt: skip


def cmd_requests(args: argparse.Namespace) -> int:
    """The runs asked for through the API, and their state."""
    found = approvals.SqliteRequests().all()
    shown = [r for r in found if args.all or r.status == "pending"]
    for request in shown:
        print(_shown(request))
    if not shown:
        print("no request waits for approval" if not args.all else "no request")
    return 0


def cmd_decide(args: argparse.Namespace) -> int:
    """The owner's decision on one request, at this machine's terminal."""
    after: approvals.Status = "rejected" if args.command == "reject" else "approved"
    try:
        found = approvals.SqliteRequests().move(args.id, "pending", after, args.reason)
    except (approvals.NoRequest, approvals.AlreadyDecided) as refused:
        print(refused, file=sys.stderr)
        return 1
    print(_shown(found))
    return 0


def _max_output(given: int | None) -> int | None:
    """`--max-output`: the default limit if not given, no limit for 0."""
    return trial.MAX_OUTPUT if given is None else (given or None)


def _profile(args: argparse.Namespace, *flags: str) -> profiles.Flags | None:
    """The flags `--profile` stands for, checked against its server; None without it. Refuses
    a profile given with the flags it replaces."""
    if args.profile is None:
        return None
    given = [f"--{f.replace('_', '-')}" for f in flags if getattr(args, f, None) is not None]
    if given:
        raise profiles.ProfileError(f"give --profile or {', '.join(given)}, not both")
    return profiles.check(args.profile)


def cmd_model_add(args: argparse.Namespace) -> int:
    """Save a named profile: a model, its server, context and output limit."""
    try:
        record = profiles.add(args.name, args.model, args.context, _max_output(args.max_output),
                              args.server, replace=args.replace)  # fmt: skip
    except profiles.ProfileError as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 1
    print(json.dumps(record, indent=2))
    print(f"saved {args.name}: {profiles.described(record)}; in {profiles.path()}")
    return 0


def cmd_model_check(args: argparse.Namespace) -> int:
    """Whether a profile's model works here, part by part, and how long the full jobs would take.
    Exits 0 if usable, 2 if slow or not usable."""
    try:
        result = model_check.run(args.name, args.limit_hours)
    except (profiles.ProfileError, model_check.CheckError, trial.TrialError) as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 1
    return 0 if result["verdict"] == "usable" else steps.RECORDED


def cmd_trial_init(args: argparse.Namespace) -> int:
    """A trial with another model: its model recorded as its server serves it."""
    try:
        chosen = _profile(args, "model", "server", "context", "max_output")
        if chosen is None and args.model is None:
            print("give --model TAG, or --profile NAME", file=sys.stderr)
            return steps.USAGE
        record = trial.init(
            args.name,
            chosen.model if chosen else args.model,
            chosen.context if chosen else (args.context or trial.CONTEXT),
            max_output=chosen.max_output if chosen else _max_output(args.max_output),
            server=chosen.server if chosen else args.server,
        )
    except (trial.TrialError, profiles.ProfileError) as refused:
        print(refused, file=sys.stderr)
        return 1
    print(json.dumps(record, indent=2))
    return 0


def cmd_trial_run(args: argparse.Namespace) -> int:
    """A trial's runs, kept apart from the published ones."""
    try:
        return trial.run(args.name, args.system, args.role, args.datasets, args.seeds)
    except trial.TrialError as refused:
        print(refused, file=sys.stderr)
        return 1


def cmd_trial_leaks(args: argparse.Namespace) -> int:
    """A trial's leak suite, criterion 2's cases with the trial's model."""
    try:
        return trial.leaks(args.name, args.system, args.suite)
    except trial.TrialError as refused:
        print(refused, file=sys.stderr)
        return 1


def cmd_trial_pairs(args: argparse.Namespace) -> int:
    """A trial's pair rehearsal, the pair test on dev with the trial's model."""
    try:
        return trial.pairs(args.name, args.datasets, args.seeds)
    except trial.TrialError as refused:
        print(refused, file=sys.stderr)
        return 1


def cmd_trial_report(args: argparse.Namespace) -> int:
    """A trial's scores beside the published runs'."""
    try:
        print(trial.markdown(trial.report(args.name)))
    except trial.TrialError as refused:
        print(refused, file=sys.stderr)
        return 1
    return 0


def cmd_data_add(args: argparse.Namespace) -> int:
    """Check a user's file and seal a split of it, beside the benchmark."""
    try:
        record = mydata.add(
            Path(args.file),
            args.target,
            args.name,
            Path(args.descriptions) if args.descriptions else None,
            args.budget,
            args.known_later or (),
        )
    except mydata.DataError as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 1
    print(f"{record['name']}: {record['rows']:,} rows, {record['columns']} columns, "
          f"{len(record['classes'])} classes; {record['n_train']:,} to train, "
          f"{record['n_test']:,} sealed for the test")  # fmt: skip
    for note in record["notes"]:
        print(f"note: {note}")
    for column, removed in record["removed_from_descriptions"].items():
        for item in removed:
            print(f"removed from {column!r}'s description ({item['why']}): {item['sentence']}")
    for item in record["known_later"]:
        print(f"removed {item['column']!r} before the split, known only after the outcome "
              f"({' and '.join(item['said_in'])}): no system sees it")  # fmt: skip
    for item in record["strong_alone"]:
        print(f"warning: {item['column']!r} alone predicts {record['target']!r} almost perfectly "
              f"(cross-validated ROC AUC {item['auc_alone']:.3f} on the training split). Is it "
              "known when the prediction is made? If it is only known after the outcome, add "
              f"the file again with --known-later {item['column']}")  # fmt: skip
    print(f"next: uv run agentic-ml data-run {record['name']} --system v2.strip")
    return 0


def cmd_data_run(args: argparse.Namespace) -> int:
    """A system on a user's dataset, with FLAML beside it."""
    try:
        chosen = _profile(args, "model", "server", "max_output")
        if chosen is None:
            return mydata.run(args.name, args.system, args.seeds or (0,), args.model,
                              args.server, _max_output(args.max_output))  # fmt: skip
        context = mydata.dataset(args.name).budget().context
        if chosen.context != context:
            raise profiles.ProfileError(
                f"profile {args.profile} has a {chosen.context:,}-token context; {args.name}'s "
                f"budget is {context:,}. Make a profile with --context {context}"
            )
        return mydata.run(args.name, args.system, args.seeds or (0,), chosen.model,
                          chosen.server, chosen.max_output)  # fmt: skip
    except (mydata.DataError, profiles.ProfileError) as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 1


def cmd_data_report(args: argparse.Namespace) -> int:
    """A user's dataset's runs, each beside FLAML's."""
    try:
        print(mydata.markdown(mydata.report(args.name)))
    except mydata.DataError as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 1
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    """Is this machine ready to run the project? Each missing piece with its fix."""
    return doctor.run(args.profile)


COMMANDS: dict[str, tuple[str, Callable[[argparse.Namespace], int]]] = {
    "which-evals": (
        "Print the checks the changed paths must pass (docs/evals.md)",
        cmd_which_evals,
    ),
    "guard-suite": ("Run v2.guard on one of its suites", cmd_guard_suite),
    "strip-suite": ("Run v2.strip on one of its suites", cmd_strip_suite),
    "strip-check": ("What v2.strip's rule removes from every real description", cmd_strip_check),
    "trace": ("Write one run's trace, joined from its files, as OTLP/JSON", cmd_trace),
    "resume": ("Resume a stopped agent run from its call log", cmd_resume),
    "requests": ("List the runs asked for through the API that wait for approval", cmd_requests),
    "approve": ("Approve one run asked for through the API", cmd_decide),
    "reject": ("Reject one run asked for through the API", cmd_decide),
    "doctor": ("Check this machine is ready to run the project, and say how to fix it", cmd_doctor),
    "model-add": ("Save a model, its server, context and output limit by name", cmd_model_add),
    "model-check": ("Check a saved model works here, and project its hours", cmd_model_check),
    "trial-init": ("Start a trial of the project with another model", cmd_trial_init),
    "trial-run": ("Run a trial's systems, apart from the published runs", cmd_trial_run),
    "trial-leaks": (
        "Run the leak suite with a trial's model, apart from the published",
        cmd_trial_leaks,
    ),
    "trial-pairs": ("Run the pair test on dev with a trial's model", cmd_trial_pairs),
    "trial-report": ("A trial's scores beside the published runs'", cmd_trial_report),
    "data-add": ("Check your own dataset file and seal a split of it", cmd_data_add),
    "data-run": ("Run a system on your dataset, with FLAML beside it", cmd_data_run),
    "data-report": ("Your dataset's runs, each beside FLAML's", cmd_data_report),
    "resume-check": (
        "Run the live check of resuming, in its own data root",
        cmd_resume_check,
    ),
}


def add_arguments(name: str, parser: argparse.ArgumentParser) -> None:
    if name == "which-evals":
        parser.add_argument("paths", nargs="*", help="changed paths; stdin if none")
    if name == "guard-suite":
        parser.add_argument("suite", choices=guard.SUITES)
        parser.add_argument("--folder", required=True, help="data/platform/guard/FOLDER/SUITE")
    if name == "strip-suite":
        parser.add_argument("suite", choices=strip.SUITES)
        parser.add_argument("--folder", help="data/platform/strip/FOLDER/injection-TEXTS")
        parser.add_argument("--texts", type=int, choices=(1, 2), default=1,
                            help="the injection set: 1 or 2")  # fmt: skip
    if name == "trace":
        parser.add_argument("run", help="a run id in data/runs, or a run's folder")
        parser.add_argument("--out", help="the file to write; data/traces/RUN.otlp.json if none")
    if name == "resume":
        parser.add_argument("system", help="an agent system: v1")
        parser.add_argument("dataset", type=int)
        parser.add_argument("seed", type=int)
    if name == "resume-check":
        parser.add_argument("--folder", required=True, help="data/platform/resume/FOLDER")
    if name == "requests":
        parser.add_argument("--all", action="store_true", help="every request, decided too")
    if name in ("approve", "reject"):
        parser.add_argument("id", type=int)
        parser.add_argument("--reason", default=None, help="why, kept with the decision")
    if name == "trial-pairs":
        parser.add_argument("--datasets", type=int, nargs="*", help="some dev hosts; all if none")
        parser.add_argument("--seeds", type=int, nargs="*", help="some of 0 1 2; all if none")
    if name in ("trial-init", "trial-run", "trial-leaks", "trial-pairs", "trial-report"):
        parser.add_argument("name", help="the trial's name: lowercase letters, digits, dashes")
    if name == "model-add":
        parser.add_argument("name", help="the profile's name: lowercase letters, digits, dashes")
        parser.add_argument(
            "--replace", action="store_true", help="record a profile again, as served now"
        )
    if name == "model-check":
        parser.add_argument("name", help="a profile saved with model-add")
        parser.add_argument(
            "--limit-hours",
            type=float,
            default=model_check.LIMIT_HOURS,
            help="slow if v1's 24 dev runs are projected past this many hours (default "
            f"{model_check.LIMIT_HOURS})",
        )
    if name in ("trial-init", "model-add"):
        parser.add_argument(
            "--model",
            required=name == "model-add",
            help="an Ollama tag, pulled already; or the server's name",
        )
        parser.add_argument(
            "--context",
            type=int,
            default=trial.CONTEXT if name == "model-add" else None,
            help=f"tokens (default {trial.CONTEXT}, v1's)",
        )
        parser.add_argument(
            "--max-output",
            type=int,
            default=None,
            help=f"tokens one reply may write (default {trial.MAX_OUTPUT}); 0 for no limit",
        )
        parser.add_argument(
            "--server",
            default=None,
            help="a local server that speaks the OpenAI chat API, such as "
            "http://127.0.0.1:8000/v1 (vLLM, llama.cpp, LM Studio); Ollama if not given",
        )
    if name in ("trial-init", "data-run", "doctor"):
        parser.add_argument(
            "--profile", help="a profile saved with model-add, in place of the model's flags"
        )
    if name == "trial-run":
        parser.add_argument("--system", choices=trial.SYSTEMS, default="v1")
        parser.add_argument("--role", choices=("dev", "benchmark"), default="dev")
        parser.add_argument(
            "--datasets", type=int, nargs="*", help="some of the role's; all if none"
        )
        parser.add_argument("--seeds", type=int, nargs="*", help="some of 0, 1, 2; all if none")
    if name == "trial-leaks":
        parser.add_argument("--system", choices=trial.SYSTEMS, default="v1")
        parser.add_argument("--suite", choices=trial.SUITES, default="dev")
    if name == "data-add":
        parser.add_argument("file", help="a .csv or .parquet file, one row per example")
        parser.add_argument("--target", required=True, help="the column to predict")
        parser.add_argument("--name", help="lowercase letters, digits, dashes; the file's if none")
        parser.add_argument(
            "--descriptions",
            help='a JSON object of column name to text, read by the agents, or to {"text": ..., '
            '"known": "after"} for a column known only after the outcome',
        )
        parser.add_argument(
            "--known-later",
            nargs="+",
            metavar="COLUMN",
            help="columns known only after the outcome: removed before the split, so no system "
            "sees them",
        )
        parser.add_argument(
            "--budget",
            help="configurations=N,model_calls=N,memory=Ng,cpus=N,hours=N,context=N; each "
            "optional, at least today's 200, 100, 3g, 4, 12 and 32768",
        )
    if name in ("data-run", "data-report"):
        parser.add_argument("name", help="the dataset's name, as data-add gave it")
    if name == "data-run":
        parser.add_argument("--system", choices=mydata.SYSTEMS, default="v2.strip")
        parser.add_argument("--seeds", type=int, nargs="*", help="some of 0 1 2; 0 if none")
        parser.add_argument(
            "--model", help="an Ollama tag, or the server's name; the published model if none"
        )
        parser.add_argument(
            "--server", help="a local server with the OpenAI chat API, http://127.0.0.1:PORT/v1"
        )
        parser.add_argument(
            "--max-output", type=int, default=None,
            help=f"with --model, tokens a reply may write (default {trial.MAX_OUTPUT}); 0: none",
        )  # fmt: skip
