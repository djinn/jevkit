"""``jevkit-bench``: independent benchmarking (SPECS.md §20.9).

The commands exist to make one thing hard: reporting a number without saying what
it is. ``jevkit-bench run --suite banking77`` cannot invent a dataset - the registry
records that no public suite has been verified yet, and the command fails with the
blocked reason instead of downloading something and calling it banking77. Local
data is used through ``--data``/``--train-data``, in the documented format, and
the report carries the split's sha256.

``--offline`` installs the socket guard, so a run that claims to be offline is one.
A remote model still needs loopback (``jevkit serve`` on the same machine); anything
else is refused, which is the honest reading of "zero external data transfer".
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from typing import Any, Sequence

from jevkit_contracts.netguard import NetworkAccessBlocked, OfflineGuard

from . import __version__
from .adapters import BUILTIN_ADAPTERS, AdapterError, build_adapter
from .datasets.io import DatasetFormatError, load_examples, read_jsonl
from .datasets.provenance import caveat_for
from .datasets.registry import all_suites, get_suite
from .reports.writers import to_markdown, write_reports
from .runners.runner import RunConfig, compare_adapters, run_benchmark

__all__ = ["main", "build_parser"]

PROG = "jevkit-bench"

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_USAGE = 2


class BenchError(RuntimeError):
    """A benchmark run cannot proceed; the message says what to do instead."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Vendor-neutral evaluation for structured decision models.",
    )
    parser.add_argument("--version", action="version", version=f"{PROG} {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    run = subparsers.add_parser("run", help="evaluate one model")
    _add_run_arguments(run)
    run.add_argument("--model", default=None, help=f"one of: {', '.join(BUILTIN_ADAPTERS)}")
    run.set_defaults(handler=_cmd_run)

    compare = subparsers.add_parser("compare", help="evaluate several models on the same data")
    _add_run_arguments(compare)
    compare.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="NAME[=ENDPOINT]",
        help="repeatable; NAME is a built-in adapter or python:module:factory",
    )
    compare.add_argument("--baseline", default=None, help="model to compare the others against")
    compare.set_defaults(handler=_cmd_compare)

    suites = subparsers.add_parser("suites", help="list the benchmark suites and their status")
    suites.add_argument("--json", action="store_true")
    suites.set_defaults(handler=_cmd_suites)

    leaderboard = subparsers.add_parser(
        "leaderboard", help="combine reports into per-track boards and Pareto fronts"
    )
    leaderboard.add_argument(
        "--report",
        action="append",
        default=[],
        metavar="PATH[=TRACK]",
        help="a report.json written by 'jevkit-bench run'; repeatable",
    )
    leaderboard.add_argument(
        "--track",
        default="supervised",
        help="board for reports without an explicit PATH=TRACK (zero_shot, supervised, "
        "knowledge_augmented, streaming, hardware_efficiency)",
    )
    leaderboard.add_argument(
        "--pareto",
        default="quality,latency_p95_ms",
        help="objectives for the front, comma-separated (quality is maximised)",
    )
    leaderboard.add_argument(
        "--official-only", action="store_true", help="hide entries that do not meet §10.2"
    )
    leaderboard.add_argument("--out", default=None, help="write the board as JSON here")
    leaderboard.add_argument("--json", action="store_true")
    leaderboard.set_defaults(handler=_cmd_leaderboard)

    tasks = subparsers.add_parser(
        "tasks", help="list the task definitions in a benchmarks/ tree"
    )
    tasks.add_argument(
        "--directory", default="benchmarks", help="task tree to read (default: ./benchmarks)"
    )
    tasks.add_argument("--json", action="store_true")
    tasks.set_defaults(handler=_cmd_tasks)

    adapters = subparsers.add_parser("adapters", help="list the built-in adapters")
    adapters.set_defaults(handler=_cmd_adapters)

    return parser


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--suite", default=None, help="registered suite name (must be verified)")
    parser.add_argument("--data", default=None, help="test split: JSONL, CSV or JSON")
    parser.add_argument("--train-data", default=None, help="training split for adapters that train")
    parser.add_argument("--endpoint", default=None, help="HTTP endpoint for remote models")
    parser.add_argument("--api-key", default=None, help="bearer token for remote models")
    parser.add_argument(
        "--remote-model",
        default=None,
        help="model name to ask when the adapter speaks SystemOne (default: jev-latest); "
        "Jevkit deployments ignore it and answer with the version they are serving",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--split", default="test")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--critical", action="append", default=[], metavar="LABEL")
    parser.add_argument("--out", default="./reports", help="report directory")
    parser.add_argument(
        "--format",
        default="json,markdown,html,csv",
        help="comma-separated: json, markdown, html, csv",
    )
    parser.add_argument("--offline", action="store_true", help="block outbound network access")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")


# -- commands --------------------------------------------------------------
def _cmd_run(args: argparse.Namespace) -> int:
    examples, train_examples, dataset_id = _load_data(args)
    if not args.model:
        raise BenchError(
            f"--model is required; built-in adapters are {', '.join(BUILTIN_ADAPTERS)}"
        )
    adapter = build_adapter(
        args.model,
        endpoint=args.endpoint,
        api_key=args.api_key,
        batch_size=args.batch_size,
        remote_model=args.remote_model,
    )
    config = _config(args)
    with _guard(args.offline) as guard:
        result = run_benchmark(
            adapter,
            examples,
            config=config,
            train_examples=train_examples,
            dataset_id=dataset_id,
        )
    result["offline"] = {"guard": bool(args.offline), "outbound_attempts": len(guard.attempts)}
    result["licence"] = _licence(args)
    written = write_reports(result, args.out, formats=_formats(args.format))
    result["reports"] = written
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
    else:
        print(to_markdown(result))
        print("Reports written:")
        for fmt, path in sorted(written.items()):
            print(f"  {fmt}: {path}")
    return EXIT_OK


def _model_specs(
    specs: Sequence[str], default_endpoint: str | None
) -> list[tuple[str, str, str | None]]:
    """Resolve ``NAME[=ENDPOINT]`` specs into a unique label, adapter and endpoint.

    The label used to be the adapter name, so comparing two deployments of the same
    adapter - the ordinary case, model A against model B over HTTP - kept only the
    last one and then failed with "a comparison needs at least two models". A label
    that repeats is now disambiguated by the endpoint's host and port, which is what
    a reader needs anyway: ``local-jev`` twice names nothing.
    """

    resolved: list[tuple[str, str, str | None]] = []
    used: set[str] = set()
    for spec in specs:
        name, _, endpoint = spec.partition("=")
        endpoint = endpoint or default_endpoint
        label = name
        if label in used:
            host = _endpoint_label(endpoint)
            label = f"{name}@{host}" if host else f"{name}#{len(resolved) + 1}"
            suffix = 2
            base = label
            while label in used:
                label = f"{base}-{suffix}"
                suffix += 1
        used.add(label)
        resolved.append((label, name, endpoint))
    return resolved


def _endpoint_label(endpoint: str | None) -> str:
    if not endpoint:
        return ""
    without_scheme = endpoint.split("//", 1)[-1]
    return without_scheme.strip("/")


def _cmd_compare(args: argparse.Namespace) -> int:
    if len(args.model) < 2:
        raise BenchError("compare needs at least two --model arguments")
    examples, train_examples, dataset_id = _load_data(args)
    models: dict[str, Any] = {}
    for label, name, endpoint in _model_specs(args.model, args.endpoint):
        models[label] = build_adapter(
            name,
            endpoint=endpoint,
            api_key=args.api_key,
            batch_size=args.batch_size,
            remote_model=args.remote_model,
        )
    config = _config(args)
    with _guard(args.offline) as guard:
        result = compare_adapters(
            models,
            examples,
            config=config,
            train_examples=train_examples,
            baseline=args.baseline,
            dataset_id=dataset_id,
        )
    result["offline"] = {"guard": bool(args.offline), "outbound_attempts": len(guard.attempts)}
    result["licence"] = _licence(args)
    written = write_reports(result, args.out, formats=_formats(args.format), stem="comparison")
    result["reports"] = written
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        return EXIT_OK

    print(f"Comparison against {result['baseline']} on {dataset_id}")
    print("")
    print("| Model | Accuracy | 95% CI | Macro-F1 | P95 (ms) | vs baseline | Significant |")
    print("| ----- | -------- | ------ | -------- | -------- | ----------- | ----------- |")
    for name, model_result in result["results"].items():
        headline = model_result["headline"]
        interval = model_result["accuracy_interval"]
        comparison = result["comparisons"].get(name)
        if comparison is None:
            verdict = "baseline"
            significant = "-"
        else:
            verdict = f"{comparison['difference']:+.4f}"
            significant = "yes" if comparison["significant"] else "no"
        print(
            f"| {name} | {headline['accuracy']:.4f} | "
            f"{interval['low']:.3f}-{interval['high']:.3f} | {headline['macro_f1']:.4f} | "
            f"{_fmt_ms(headline['latency_p95_ms'])} | {verdict} | {significant} |"
        )
    print("")
    print(
        "Differences are paired percentile bootstrap intervals over the same examples; "
        "'significant' means the interval excludes zero."
    )
    print("Reports written:")
    for fmt, path in sorted(written.items()):
        print(f"  {fmt}: {path}")
    return EXIT_OK


def _cmd_suites(args: argparse.Namespace) -> int:
    suites = all_suites()
    if args.json:
        payload = []
        for suite in suites:
            entry = asdict(suite)
            review = suite.licence
            entry["licence"] = review.to_dict() if review else None
            entry["blocker"] = suite.blocker
            entry["internal"] = suite.source == "internal"
            payload.append(entry)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return EXIT_OK
    print(f"{len(suites)} suites in the registry")
    print("")
    print("| Suite | Priority | Task | Licence | Revision | Verified |")
    print("| ----- | -------- | ---- | ------- | -------- | -------- |")
    for suite in suites:
        review = suite.licence
        if suite.source == "internal":
            # These are our own suite shapes, not third-party corpora: there is no
            # grant to read, and printing "unreviewed" would suggest otherwise.
            licence = "internal"
        else:
            licence = ", ".join(review.spdx) if review else "unreviewed"
        revision = review.revision[:12] if review else "-"
        print(
            f"| {suite.suite_id} | {suite.priority} | {suite.task} | {licence} | "
            f"{revision} | {'yes' if suite.verified else 'NO'} |"
        )
    print("")
    reviewed = [
        suite for suite in suites if suite.licence is not None and suite.source != "internal"
    ]
    if reviewed:
        print(
            f"{len(reviewed)} of {len(suites)} suites have a completed licence review; "
            "none has a reviewed task transformation, so none is runnable."
        )
        print("")
        print("| Suite | What is still missing |")
        print("| ----- | --------------------- |")
        for suite in reviewed:
            print(f"| {suite.suite_id} | {suite.blocker} |")
        print("")
    print(
        "Use --data to run against a local copy in the documented format; a suite is only "
        "verified when its licence, revision and transformation have all been reviewed."
    )
    return EXIT_OK


def _cmd_leaderboard(args: argparse.Namespace) -> int:
    from .leaderboard import TRACKS, Leaderboard, LeaderboardError, entry_from_result

    if not args.report:
        raise BenchError("--report is required; pass at least one report.json from 'jevkit-bench run'")

    objectives = [name.strip() for name in args.pareto.split(",") if name.strip()]
    board = Leaderboard()
    for item in args.report:
        path, _, override = item.partition("=")
        track = override or args.track
        if track not in TRACKS:
            raise BenchError(
                f"{path}: unknown track {track!r}; choose from {', '.join(TRACKS)}"
            )
        if not os.path.exists(path):
            raise BenchError(f"no report at {path}")
        with open(path, encoding="utf-8") as handle:
            try:
                payload = json.load(handle)
            except json.JSONDecodeError as exc:
                raise BenchError(f"{path} is not valid JSON: {exc}") from exc
        board.add(entry_from_result(payload, track=track, source=path))

    hidden = 0
    if args.official_only:
        hidden = sum(1 for entry in board.entries if not entry.official)
        board.entries = [entry for entry in board.entries if entry.official]

    for track in board.tracks():
        try:
            board.pareto_front(track, objectives=objectives)
        except LeaderboardError as exc:
            # The front is a claim; if it cannot be made, say so and keep the board.
            print(f"note: {track}: {exc}", file=sys.stderr)

    summary = board.to_dict(objectives=objectives)
    summary["objectives"] = objectives
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
            handle.write("\n")

    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return EXIT_OK
    if hidden:
        print(f"note: {hidden} unofficial entr{'y' if hidden == 1 else 'ies'} hidden", file=sys.stderr)
    print(board.render())
    if args.out:
        print("")
        print(f"Board written to {args.out}")
    return EXIT_OK


def _cmd_tasks(args: argparse.Namespace) -> int:
    from .datasets.tasks import TaskError, load_tasks, summarise

    try:
        tasks = load_tasks(args.directory)
    except TaskError as exc:
        raise BenchError(str(exc)) from exc
    report = summarise(tasks)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return EXIT_OK

    runnable = report["runnable"]
    print(
        f"{len(tasks)} tasks across {len(report['families'])} families: "
        f"{runnable} runnable, {len(tasks) - runnable} blocked or template"
    )
    print("")
    print("| Task | Family | Track | Status | Waiting on |")
    print("| ---- | ------ | ----- | ------ | ---------- |")
    for task in report["tasks"]:
        waiting = task["blocked_reason"] or ("-" if task["runnable"] else "a customer dataset")
        print(
            f"| {task['task_id']} | {task['family']} | {task['track']} | "
            f"{task['status']} | {waiting} |"
        )
    print("")
    if report["languages"]:
        print(
            f"Languages covered: {', '.join(report['languages'])}. A per-language number is only "
            "reported for a language with labelled examples in the run."
        )
        print("")
    print(
        "A task file says what is measured and what it waits for. Results live in reports "
        "written by 'jevkit-bench run'; 'jevkit-bench leaderboard' combines those."
    )
    return EXIT_OK


def _cmd_adapters(args: argparse.Namespace) -> int:
    print("Built-in adapters:")
    print("  majority        always predicts the most frequent training label")
    print("  keyword         lexical overlap between context and candidate")
    print("  tfidf-centroid  TF-IDF centroid classifier (classical baseline)")
    print("  local-jev       Jevkit served over HTTP (--endpoint)")
    print("  http            any model speaking the decision contract (--endpoint)")
    print(
        "  systemone       any model speaking the SystemOne contract: Jev, Clef or a Jevkit "
        "deployment with --systemone (--endpoint, --remote-model)"
    )
    print("  python:module:factory   a custom adapter implementing the contract")
    return EXIT_OK


# -- helpers ---------------------------------------------------------------
def _load_data(args: argparse.Namespace) -> tuple[list[Any], list[Any] | None, str]:
    if args.suite and args.data:
        raise BenchError("pass --suite or --data, not both")
    if args.suite:
        try:
            suite = get_suite(args.suite)
        except KeyError as exc:
            raise BenchError(str(exc)) from exc
        if not suite.verified:
            raise BenchError(
                f"suite {suite.suite_id!r} is registered but not verified: "
                f"{suite.blocker}. Supply --data with a local copy in the documented "
                "format instead."
            )
        raise BenchError(
            f"suite {suite.suite_id!r} is verified but this checkout has no pinned copy of it; "
            "pass --data"
        )
    if not args.data:
        raise BenchError(
            "no data: pass --data <file> (or --suite for a verified suite). "
            "'jevkit-bench suites' lists what is registered and why it is blocked."
        )
    examples = load_examples(args.data)
    train_examples = read_jsonl(args.train_data) if args.train_data else None
    return examples, train_examples, os.path.basename(args.data)


def _licence(args: argparse.Namespace) -> dict[str, Any]:
    """The data's licence, resolved from the manifest beside it, never guessed."""

    return caveat_for(args.data, suite_id=args.suite)


def _config(args: argparse.Namespace) -> RunConfig:
    return RunConfig(
        split=args.split,
        repeats=args.repeats,
        seed=args.seed,
        bootstrap_samples=args.bootstrap_samples,
        confidence=args.confidence,
        max_examples=args.max_examples,
        critical_labels=tuple(args.critical),
    )


REPORT_FORMATS = ("json", "markdown", "md", "html", "csv")


def _formats(spec: str) -> tuple[str, ...]:
    formats = tuple(part.strip() for part in spec.split(",") if part.strip())
    if not formats:
        raise BenchError("--format needs at least one of json, markdown, html, csv")
    unknown = [fmt for fmt in formats if fmt not in REPORT_FORMATS]
    if unknown:
        # validate before the run, so a typo does not cost the evaluation
        raise BenchError(
            f"unsupported report format {', '.join(unknown)}; choose from "
            f"{', '.join(REPORT_FORMATS)}"
        )
    return formats


def _guard(offline: bool) -> OfflineGuard | _NullGuard:
    return OfflineGuard(allow_loopback=True) if offline else _NullGuard()


class _NullGuard:
    attempts: list[str] = []

    def __enter__(self) -> "_NullGuard":
        return self

    def __exit__(self, *exc: Any) -> None:
        return None


def _fmt_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


KNOWN_ERRORS = (
    BenchError,
    AdapterError,
    DatasetFormatError,
    NetworkAccessBlocked,
    FileNotFoundError,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return EXIT_USAGE
    try:
        return int(args.handler(args))
    except KNOWN_ERRORS as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAILURE
    except KeyboardInterrupt:  # pragma: no cover
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
