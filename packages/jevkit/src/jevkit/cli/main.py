"""The ``jevkit`` command line (SPECS.md §20).

Design notes, since a CLI is mostly decisions about defaults:

* no colour, no progress bars, no spinners. The output goes into CI logs and
  customer bug reports, and a report that only makes sense on a terminal is a
  report that cannot be pasted into a ticket.
* ``--json`` on every command that produces a report, emitting the same numbers
  the text output shows. Machine-readable and human-readable output are built
  from one dictionary, so they cannot disagree.
* errors go to stderr, print what to do next, and exit 1. Argparse usage errors
  keep their usual exit code 2.
* ``--offline`` installs the socket guard for the duration of the command. The
  project configuration also defaults to offline, so the guard is on unless a
  project explicitly opts out. Nothing in these commands needs the network, and
  a run that claims to be offline should be able to prove it was.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from typing import Any

from jevkit_contracts import __version__ as contracts_version

from .. import __version__
from ..config import (
    CONFIG_TEMPLATE,
    ConfigError,
    ProjectConfig,
    find_config,
    load_config,
)
from ..api.config import ApiConfig, ApiConfigError
from ..export.bundle import BundleError
from ..offline import NetworkAccessBlocked, OfflineGuard
from .data_cmds import (
    DatasetCommandError,
    import_data,
    inspect_data,
    split_data,
)
from .diagnostics import collect_diagnostics, render as render_diagnostics
from .backbone_cmds import (
    BackboneCommandError,
    render_status,
    render_verification,
    run_verify,
    status_report,
)
from .paths import SPLIT_NAMES, ProjectPaths
from ..api.server import serve
from .train_cmds import (
    TrainingCommandError,
    evaluate_split,
    export_bundle,
    model_summary,
    train_model,
)

__all__ = ["main", "build_parser"]

PROG = "jevkit"


class CliError(RuntimeError):
    """Raised by a command for a user-facing failure."""


# -- parser ----------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Jevkit: local decision intelligence without a network.",
    )
    parser.add_argument(
        "-C",
        "--root",
        default=None,
        help="project directory (default: search upwards from the current directory)",
    )
    parser.add_argument("--version", action="version", version=_version_text())
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    doctor = subparsers.add_parser("doctor", help="hardware and readiness diagnostics")
    doctor.add_argument("--json", action="store_true", help="emit the diagnostics as JSON")
    doctor.set_defaults(handler=_cmd_doctor)

    backbone = subparsers.add_parser("backbone", help="inspect and verify the neural backbone")
    backbone_sub = backbone.add_subparsers(dest="backbone_command", metavar="ACTION")

    b_status = backbone_sub.add_parser(
        "status", help="list the pinned checkpoints and what is still unverified"
    )
    b_status.add_argument("--json", action="store_true")
    b_status.set_defaults(handler=_cmd_backbone_status)

    b_verify = backbone_sub.add_parser(
        "verify", help="hash a checkpoint directory and compare it with the pin"
    )
    b_verify.add_argument(
        "--checkpoint-dir",
        required=True,
        help="directory holding the weights, config and tokenizer",
    )
    b_verify.add_argument(
        "--backbone",
        default="qwen3-embedding-0.6b",
        help="pinned backbone name; 'jevkit backbone status' lists them",
    )
    b_verify.add_argument("--json", action="store_true")
    b_verify.set_defaults(handler=_cmd_backbone_verify)

    init = subparsers.add_parser("init", help="create a new project")
    init.add_argument("name", help="project name (directory name if --directory is not given)")
    init.add_argument("--directory", default=None, help="directory to create")
    init.add_argument("--force", action="store_true", help="overwrite an existing jevkit.yaml")
    init.set_defaults(handler=_cmd_init)

    data = subparsers.add_parser("data", help="import, inspect and split a dataset")
    data_sub = data.add_subparsers(dest="data_command", metavar="ACTION")

    data_import = data_sub.add_parser("import", help="import a CSV, JSONL or JSON file")
    data_import.add_argument("source", help="path to the dataset file")
    data_import.add_argument("--format", default=None, choices=("csv", "jsonl", "json", "parquet"))
    data_import.add_argument("--json", action="store_true")
    data_import.set_defaults(handler=_cmd_data_import)

    data_inspect = data_sub.add_parser("inspect", help="report on the imported dataset")
    data_inspect.add_argument("--threshold", type=float, default=0.85)
    data_inspect.add_argument("--json", action="store_true")
    data_inspect.set_defaults(handler=_cmd_data_inspect)

    data_review = data_sub.add_parser(
        "review", help="rank a pool of unlabelled requests for labelling (SPECS.md §14.5)"
    )
    data_review.add_argument("--pool", required=True, help="JSONL of requests with no labels")
    data_review.add_argument("--count", type=int, default=50, help="how many examples to return")
    data_review.add_argument("--out", default=None, help="CSV destination (default: artifacts/labelling_queue.csv)")
    data_review.add_argument("--no-write", action="store_true", help="print without writing the CSV")
    data_review.add_argument("--json", action="store_true")
    data_review.set_defaults(handler=_cmd_data_review)

    data_split = data_sub.add_parser("split", help="split into train/validation/test")
    data_split.add_argument("--seed", type=int, default=None)
    data_split.add_argument("--group-key", default=None, help="metadata field that defines a group")
    data_split.add_argument("--threshold", type=float, default=0.85)
    data_split.add_argument("--dataset-id", default=None)
    data_split.add_argument("--revision", default="unpinned")
    data_split.add_argument("--license", default="unreviewed")
    data_split.add_argument(
        "--licence-reviewed",
        action="store_true",
        help="record that the dataset licence has actually been reviewed",
    )
    data_split.add_argument(
        "--allow-cross-split-near-duplicates",
        action="store_true",
        help="acknowledge near-duplicates across splits instead of failing",
    )
    data_split.add_argument("--json", action="store_true")
    data_split.set_defaults(handler=_cmd_data_split)

    train = subparsers.add_parser("train", help="train the decision head")
    train.add_argument("--profile", default=None, choices=("quickstart", "standard", "advanced"))
    train.add_argument("--epochs", type=int, default=None)
    train.add_argument("--resume", default=None, choices=("auto", "never", "required"))
    train.add_argument("--max-minutes", type=int, default=None)
    train.add_argument("--offline", action="store_true", help="force the offline guard on")
    train.add_argument("--json", action="store_true")
    train.set_defaults(handler=_cmd_train)

    evaluate = subparsers.add_parser("evaluate", help="score the trained model on a split")
    evaluate.add_argument("--split", default="test", choices=SPLIT_NAMES)
    evaluate.add_argument("--model", default=None, help="model directory (default: ./model)")
    evaluate.add_argument("--json", action="store_true")
    evaluate.add_argument(
        "--allow-findings",
        action="store_true",
        help="exit 0 even when a JEV-037 failure condition holds (the findings are still "
        "reported; this flag changes the exit code, not the verdict)",
    )
    evaluate.set_defaults(handler=_cmd_evaluate)

    export = subparsers.add_parser("export", help="export the trained model")
    export.add_argument("--format", default="bundle", choices=("bundle",))
    export.add_argument(
        "--output",
        default="./dist",
        help="destination directory; relative paths resolve against the project root",
    )
    export.add_argument(
        "--quantize",
        default=None,
        choices=("int8",),
        help="re-encode the head weights at int8; shrinks the weight file, does not "
        "make inference faster, and reports the decision agreement it measured",
    )
    export.add_argument("--json", action="store_true")
    export.set_defaults(handler=_cmd_export)

    serve = subparsers.add_parser("serve", help="serve the model over the local REST API")
    serve.add_argument("--model", default=None, help="model directory (default: ./model)")
    serve.add_argument(
        "--checkpoint",
        default=None,
        help="verified checkpoint directory for a bundle trained on a neural backbone "
        "(default: model.checkpoint from jevkit.yaml)",
    )
    serve.add_argument("--host", default=None, help="bind address (default: from jevkit.yaml)")
    serve.add_argument("--port", type=int, default=None, help="bind port (default: from jevkit.yaml)")
    serve.add_argument(
        "--api-key",
        default=None,
        help="bearer token; required when binding anything other than loopback "
        "(default: $JEVKIT_API_KEY)",
    )
    serve.add_argument(
        "--knowledge-dir",
        default=None,
        help="compiled knowledge directory to serve (default: ./knowledge when enabled)",
    )
    serve.add_argument(
        "--training-dir",
        default=None,
        help="directory `jevkit train` writes progress to; reported by /v1/metrics "
        "(default: artifacts/checkpoints when it exists)",
    )
    serve.add_argument(
        "--sessions-path",
        default=":memory:",
        help="SQLite file for session state; :memory: keeps state in the process",
    )
    serve.add_argument(
        "--systemone",
        action="store_true",
        help="also serve POST /v1/systemone and list models in the SystemOne shape, so a "
        "client written for TypeSafe's Jev or Cloudflare's Clef can talk to this deployment",
    )
    serve.add_argument("--offline", action="store_true", help="force the offline guard on")
    serve.add_argument(
        "--check",
        action="store_true",
        help="load the bundle, report the configuration and exit without serving",
    )
    serve.set_defaults(handler=_cmd_serve)

    quickstart = subparsers.add_parser(
        "quickstart", help="run the guided journey from a data file to a served model"
    )
    quickstart.add_argument("--data", required=True, help="labelled CSV, JSONL or JSON file")
    quickstart.add_argument(
        "--directory",
        default=None,
        help="project directory (default: -C, or the directory holding jevkit.yaml, or here)",
    )
    quickstart.add_argument("--profile", default="quickstart",
                            choices=("quickstart", "standard", "advanced"))
    quickstart.add_argument("--epochs", type=int, default=None)
    quickstart.add_argument("--offline", action="store_true", help="force the offline guard on")
    quickstart.add_argument("--deploy", action="store_true", help="serve the model when done")
    quickstart.add_argument(
        "--serve-seconds",
        type=float,
        default=None,
        help="with --deploy, serve for this long instead of until interrupted",
    )
    quickstart.add_argument("--json", action="store_true")
    quickstart.set_defaults(handler=_cmd_quickstart)

    knowledge = subparsers.add_parser(
        "knowledge", help="compile and version enterprise knowledge (experimental)"
    )
    knowledge_sub = knowledge.add_subparsers(dest="knowledge_command", metavar="ACTION")

    k_compile = knowledge_sub.add_parser("compile", help="compile a directory of source documents")
    k_compile.add_argument("--source", required=True, help="directory of .txt/.md policy documents")
    k_compile.add_argument("--version", type=int, default=None, help="version to publish")
    k_compile.add_argument("--knowledge-id", default=None, help="artifact id (default: project name)")
    k_compile.add_argument(
        "--examples",
        default=None,
        help="labelled JSONL for the association table (default: knowledge-eligible splits)",
    )
    k_compile.add_argument(
        "--experimental",
        action="store_true",
        help="run once without knowledge.enabled: true in jevkit.yaml",
    )
    k_compile.add_argument("--json", action="store_true")
    k_compile.set_defaults(handler=_cmd_knowledge_compile)

    k_status = knowledge_sub.add_parser("status", help="list published versions and the active one")
    k_status.add_argument("--json", action="store_true")
    k_status.set_defaults(handler=_cmd_knowledge_status)

    k_diff = knowledge_sub.add_parser("diff", help="compare two published versions")
    k_diff.add_argument("--from", dest="from_version", type=int, default=None)
    k_diff.add_argument("--to", dest="to_version", type=int, default=None)
    k_diff.add_argument("--json", action="store_true")
    k_diff.set_defaults(handler=_cmd_knowledge_diff)

    k_update = knowledge_sub.add_parser(
        "update", help="publish a new version from revised source documents"
    )
    k_update.add_argument(
        "--file", required=True, help="JSON update file listing documents under 'sources'"
    )
    k_update.add_argument("--version", type=int, default=None)
    k_update.add_argument("--experimental", action="store_true")
    k_update.add_argument("--json", action="store_true")
    k_update.set_defaults(handler=_cmd_knowledge_update)

    k_gate = knowledge_sub.add_parser(
        "gate", help="fit the gate that lets compiled knowledge move a score"
    )
    k_gate.add_argument(
        "--split", default="validation", help="held-out split to fit on (default: validation)"
    )
    k_gate.add_argument("--max-scale", type=float, default=2.0, help="largest scale to consider")
    k_gate.add_argument("--grid-steps", type=int, default=21, help="grid resolution per label")
    k_gate.add_argument("--experimental", action="store_true")
    k_gate.add_argument("--json", action="store_true")
    k_gate.set_defaults(handler=_cmd_knowledge_gate)

    k_rollback = knowledge_sub.add_parser("rollback", help="activate an earlier published version")
    k_rollback.add_argument("--version", type=int, default=None, help="default: the version before")
    k_rollback.add_argument("--json", action="store_true")
    k_rollback.set_defaults(handler=_cmd_knowledge_rollback)

    monitor = subparsers.add_parser("monitor", help="watch a deployment for drift (SPECS.md §33.1)")
    monitor_sub = monitor.add_subparsers(dest="monitor_command", metavar="ACTION")
    m_drift = monitor_sub.add_parser(
        "drift", help="compare a window of live requests with the validation window"
    )
    m_drift.add_argument(
        "--current", required=True, help="JSONL of requests being decided now (label optional)"
    )
    m_drift.add_argument(
        "--reference-split", default="validation", help="split to use as the reference window"
    )
    m_drift.add_argument(
        "--thresholds", default=None, help="JSON file overriding the named drift thresholds"
    )
    m_drift.add_argument("--no-write", action="store_true", help="do not write artifacts/drift.json")
    m_drift.add_argument("--json", action="store_true")
    m_drift.set_defaults(handler=_cmd_monitor_drift)

    shadow = subparsers.add_parser(
        "shadow", help="decide one window with two models and compare them (SPECS.md §33)"
    )
    shadow.add_argument("--challenger", required=True, help="bundle directory of the candidate model")
    shadow.add_argument(
        "--champion", default=None, help="bundle directory of the incumbent (default: ./model)"
    )
    shadow.add_argument(
        "--window",
        required=True,
        help="JSONL of requests; add a 'label' field to measure accuracy instead of agreement",
    )
    shadow.add_argument("--no-write", action="store_true", help="do not write artifacts/shadow.json")
    shadow.add_argument("--json", action="store_true")
    shadow.set_defaults(handler=_cmd_shadow)

    status = subparsers.add_parser("status", help="summarise the project state")
    status.add_argument("--json", action="store_true")
    status.set_defaults(handler=_cmd_status)

    return parser


def _version_text() -> str:
    return (
        f"jevkit {__version__} (jevkit-contracts {contracts_version}, "
        f"specification jevkit/1.0)"
    )


# -- helpers ---------------------------------------------------------------
def _paths(args: argparse.Namespace) -> ProjectPaths:
    root = args.root
    if root is None:
        config_path = find_config()
        if config_path is not None:
            root = os.path.dirname(config_path)
    return ProjectPaths(root or os.getcwd())


def _config(args: argparse.Namespace, required: bool = True) -> ProjectConfig | None:
    paths = _paths(args)
    if not os.path.exists(paths.config):
        if required:
            raise CliError(
                f"no jevkit.yaml in {paths.root}; run 'jevkit init <name>' or pass -C <project>"
            )
        return None
    try:
        return load_config(paths.config)
    except ConfigError as exc:
        raise CliError(str(exc)) from exc


def _print_notes(notes: Sequence[str], *, title: str = "Notes") -> None:
    if not notes:
        return
    print("")
    print(f"{title}:")
    for note in notes:
        print(f"  - {note}")


def _slug(name: str) -> str:
    cleaned = "".join(
        character if character.isalnum() or character in "-_" else "-" for character in name.strip()
    )
    slug = "-".join(part for part in cleaned.split("-") if part)
    if not slug:
        raise CliError(f"{name!r} is not a usable project name")
    return slug


def _fmt(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _imported_source(paths: ProjectPaths) -> str | None:
    """The original file an import came from, for the manifest's provenance field."""

    if not os.path.exists(paths.import_report):
        return None
    try:
        with open(paths.import_report, encoding="utf-8") as handle:
            return json.load(handle).get("source")
    except (OSError, ValueError):
        return None

# -- commands --------------------------------------------------------------
def _cmd_backbone_status(args: argparse.Namespace) -> int:
    report = status_report()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render_status(report))
    return 0


def _cmd_backbone_verify(args: argparse.Namespace) -> int:
    report = run_verify(args.checkpoint_dir, backbone=args.backbone)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render_verification(report))
    # Exit 1 rather than 0 with a warning: a download job that pipes this into
    # `&&` should stop, because loading a mismatched directory is what the pin
    # exists to prevent.
    return 0 if report["ok"] else 1


def _cmd_doctor(args: argparse.Namespace) -> int:
    config = _config(args, required=False)
    profile = config.training.profile if config else "quickstart"
    reference_ram = config.acceptance.reference_ram_gb if config else 16
    diagnostics = collect_diagnostics(
        root=_paths(args).root, profile=profile, reference_ram_gb=reference_ram
    )
    if args.json:
        print(json.dumps(diagnostics.to_dict(), indent=2, sort_keys=True))
    else:
        print(render_diagnostics(diagnostics))
        if config is not None:
            _print_notes(config.warnings(), title="Configuration notes")
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    name = _slug(args.name)
    directory = args.directory or name
    paths = ProjectPaths(directory)
    if os.path.exists(paths.config) and not args.force:
        raise CliError(
            f"{paths.config} already exists; pass --force to overwrite the configuration"
        )
    os.makedirs(paths.root, exist_ok=True)
    paths.ensure()
    with open(paths.config, "w", encoding="utf-8") as handle:
        handle.write(CONFIG_TEMPLATE(name))
    with open(os.path.join(paths.root, ".gitignore"), "w", encoding="utf-8") as handle:
        handle.write(
            "# model artefacts are reproducible from the data and the configuration\n"
            "model/\n"
            "dist/\n"
            "artifacts/\n"
            "sessions/\n"
            ".jevkit/\n"
        )
    readme = os.path.join(paths.root, "README.md")
    if not os.path.exists(readme):
        with open(readme, "w", encoding="utf-8") as handle:
            handle.write(
                f"# {name}\n\n"
                "Created by `jevkit init`.\n\n"
                "```\n"
                "jevkit data import data/raw/<your-file>.csv\n"
                "jevkit data inspect\n"
                "jevkit data split\n"
                "jevkit train --profile quickstart --offline\n"
                "jevkit evaluate --split test\n"
                "jevkit export --output ./dist\n"
                "```\n\n"
                "The configuration in `jevkit.yaml` is the single source of truth for every "
                "command. `jevkit doctor` reports what this machine can do.\n"
            )
    print(f"Created {name} in {paths.root}")
    print("")
    print("Next:")
    print(f"  cd {os.path.relpath(paths.root) if paths.root != os.getcwd() else '.'}")
    print("  jevkit data import <your-file>.csv")
    print("  jevkit doctor")
    return 0


def _cmd_data_import(args: argparse.Namespace) -> int:
    paths = _paths(args)
    _config(args, required=False)
    report = import_data(paths, args.source, fmt=args.format)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    print(f"Imported {report['examples_kept']} examples from {report['source']}")
    print(f"  format: {report['format']}")
    print(f"  duplicates removed: {report['duplicates_removed']}")
    print(f"  labels: {len(report['labels'])}")
    print(f"  examples sha256: {report['examples_sha256']}")
    print(f"  written to: {paths.examples}")
    if report["duplicates_removed"]:
        print("")
        print(
            "Identical text with identical labels was folded together; identical text with "
            "different labels is kept and reported by 'jevkit data inspect'."
        )
    return 0


def _cmd_data_inspect(args: argparse.Namespace) -> int:
    report = inspect_data(_paths(args), threshold=args.threshold)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    print("Dataset")
    print("")
    print(f"Examples: {report['examples']}")
    print(f"Labels: {len(report['labels'])}")
    print(f"Label imbalance ratio: {report['label_imbalance_ratio']:.2f}")
    print(f"With context: {report['with_context']}")
    print(f"With explicit candidates: {report['with_candidates']}")
    print(f"Same text, different labels: {report['conflicting_texts']}")
    print(f"Near-duplicate pairs: {report['near_duplicate_pairs']}")
    print("")
    print("Label distribution:")
    for label, count in report["labels"].items():
        print(f"  {label}: {count}")
    if report["splits"]:
        print("")
        print("Splits:")
        for name, info in report["splits"].items():
            print(f"  {name}: {info['count']}")
    else:
        print("")
        print("No splits yet; run 'jevkit data split'.")
    _print_notes(report["notes"])
    return 0


def _cmd_data_split(args: argparse.Namespace) -> int:
    config = _config(args, required=False)
    seed = args.seed if args.seed is not None else (config.training.seed if config else 42)
    paths = _paths(args)
    report = split_data(
        paths,
        seed=seed,
        group_key=args.group_key,
        threshold=args.threshold,
        allow_cross_split_near_duplicates=args.allow_cross_split_near_duplicates,
        dataset_id=args.dataset_id or (config.project.name if config else None),
        revision=args.revision,
        license=args.license,
        licence_reviewed=args.licence_reviewed,
        source=_imported_source(paths),
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    print(f"Split with seed {report['seed']} ({report['strategy']})")
    print("")
    for name, count in report["counts"].items():
        print(f"  {name}: {count}")
    print("")
    print(f"Dataset manifest: {report['manifest']}")
    print(f"Manifest digest: {report['manifest_digest']}")
    print(f"Knowledge-eligible splits: {', '.join(report['knowledge_eligible']) or 'none'}")
    notes = list(report["warnings"])
    if not report["licence_reviewed"]:
        notes.append(
            "the licence is recorded as 'unreviewed': the manifest says so, and a release "
            "checklist run will refuse to certify a dataset that was never reviewed"
        )
    _print_notes(notes)
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    config = _config(args)
    assert config is not None
    if config.model.backbone != "reference-hashing":
        config.require_honest_checkpoint()
    paths = _paths(args)
    offline = args.offline or config.project.offline

    def on_epoch(stats: Any) -> None:
        if args.json:
            return
        f1 = "n/a" if stats.validation_macro_f1 is None else f"{stats.validation_macro_f1:.4f}"
        print(
            f"  epoch {stats.epoch}: loss {stats.train_loss:.4f}, validation macro-F1 {f1}, "
            f"{stats.seconds:.2f}s"
        )

    if not args.json:
        print(f"Training {config.project.name} ({config.training.profile} profile)")
        print("")
    with _guard(offline):
        report = train_model(
            paths,
            config,
            profile_name=args.profile,
            epochs=args.epochs,
            resume_mode=args.resume,
            max_minutes=args.max_minutes,
            on_epoch=on_epoch,
        )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    print("")
    print(f"Model version: {report['model_version']}")
    print(f"Parameters: {report['parameters']}")
    print(f"Training examples: {report['train_examples']} (validation {report['validation_examples']})")
    print(f"Best epoch: {report['best_epoch']} (validation macro-F1 {report['best_validation_macro_f1']:.4f})")
    print(f"Temperature: {report['temperature']}")
    print(f"Abstention threshold: {report['abstention_threshold']}")
    print(f"Duration: {report['duration_seconds']:.2f}s")
    print(f"Written to: {report['model_directory']}")
    notes = list(report["notes"]) + list(config.warnings())
    _print_notes(notes)
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    _config(args, required=False)
    paths = _paths(args)
    report = evaluate_split(paths, split=args.split, model_directory=args.model)
    verdict = report.get("verdict", "pass")
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if verdict == "pass" or args.allow_findings else 1
    print(f"Evaluation on the {report['split']} split")
    print("")
    print(f"Examples: {report['n']} (scored {report['n'] - report['skipped_examples']}, "
          f"skipped {report['skipped_examples']})")
    print(f"Answered: {report['answered']} (coverage {_fmt(report['coverage'])})")
    print(f"Abstained: {report['abstained']}")
    print("")
    print(f"Accuracy (abstentions counted wrong): {_fmt(report['accuracy'])}")
    print(f"Selective accuracy (answered only): {_fmt(report['selective_accuracy'])}")
    print(f"Macro-F1 (answered only): {_fmt(report['macro_f1'])}")
    print(f"ECE: {_fmt(report['ece'])}   Brier: {_fmt(report['brier'])}")
    print(f"Latency P50/P95/P99: {_fmt(report['latency_p50_ms'], 2)} / "
          f"{_fmt(report['latency_p95_ms'], 2)} / {_fmt(report['latency_p99_ms'], 2)} ms")
    print("")
    print("Per class:")
    for label, values in report["per_class"].items():
        print(
            f"  {label}: precision {_fmt(values['precision'])} recall {_fmt(values['recall'])} "
            f"F1 {_fmt(values['f1'])} support {int(values['support'])}"
        )
    if report["reason_codes"]:
        print("")
        print("Reason codes:")
        for code, count in report["reason_codes"].items():
            print(f"  {code}: {count}")
    print("")
    findings = report.get("findings") or []
    if findings:
        # Printed before the path to the report, because this is the part that can
        # change what the reader does next.
        print("Diagnostics (JEV-037):")
        for finding in findings:
            print(f"  [{finding['severity']}] {finding['code']}: {finding['message']}")
        print("")
    print(f"Verdict: {verdict}")
    print(f"Report written to: {paths.evaluation_report}")
    _print_notes(list(report["warnings"]) + list(report.get("notes", [])))
    if verdict != "pass" and not args.allow_findings:
        return 1
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    _config(args, required=False)
    paths = _paths(args)
    output = args.output
    if not os.path.isabs(output):
        # Resolving against the project rather than the shell keeps 'jevkit -C proj
        # export' writing inside proj, which is where the operator expects it.
        output = os.path.join(paths.root, output)
    scheme = None if args.quantize is None else "int8-symmetric"
    report = export_bundle(paths, output=output, fmt=args.format, quantize=scheme)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    print(f"Exported {report['model_version']} to {report['directory']}")
    print("")
    quantization = report.get("quantization")
    if quantization:
        print(f"Quantisation: {quantization['scheme']}")
        print(
            f"  weight file: {quantization['bytes_before']} -> "
            f"{quantization['bytes_after']} bytes ({quantization['size_ratio']:.0%} of the "
            "full-precision file)"
        )
        print(
            f"  {quantization['parameters']} weights, scale {quantization['scale']}, "
            f"max error {quantization['max_abs_error']}"
        )
        print("  inference is not faster: this build has no int8 kernel")
        agreement = report.get("agreement") or {}
        if agreement.get("examples"):
            print(
                f"  decisions agree on {agreement['agreement']:.1%} of "
                f"{agreement['examples']} validation examples "
                f"(accuracy {agreement['accuracy_delta']:+.3f})"
            )
            for line in agreement.get("disagreements", []):
                print(f"    {line}")
        elif agreement.get("note"):
            print(f"  {agreement['note']}")
        print("")
    print("Verified artefacts:")
    for item in report["artifacts"]:
        state = "ok" if item["ok"] else f"FAILED ({item['problem']})"
        print(f"  {item['name']}: {state}")
    print("")
    print(f"Manifest hash valid: {report['manifest_hash_ok']}")
    return 0 if report["ok"] else 1


def _cmd_monitor_drift(args: argparse.Namespace) -> int:
    from .monitor_cmds import (
        DriftCommandError,
        drift_report,
        read_drift_thresholds,
        render_drift,
    )

    current = args.current if os.path.isabs(args.current) else os.path.join(_paths(args).root, args.current)
    try:
        payload = drift_report(
            _paths(args),
            current=current,
            reference_split=args.reference_split,
            thresholds=read_drift_thresholds(args.thresholds),
            write=not args.no_write,
        )
    except DriftCommandError as exc:
        raise CliError(str(exc)) from exc
    print(json.dumps(payload, indent=2, sort_keys=True) if args.json else render_drift(payload))
    return 0


def _cmd_data_review(args: argparse.Namespace) -> int:
    from .data_cmds import ReviewCommandError, recommend_labels

    pool = args.pool if os.path.isabs(args.pool) else os.path.join(_paths(args).root, args.pool)
    out = None
    if args.out:
        out = args.out if os.path.isabs(args.out) else os.path.join(_paths(args).root, args.out)
    try:
        payload = recommend_labels(
            _paths(args), pool=pool, count=args.count, out=out, write=not args.no_write
        )
    except ReviewCommandError as exc:
        raise CliError(str(exc)) from exc

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    print(
        f"Labelling queue: {payload['requested']} of {payload['scored']} scored requests "
        f"(pool {payload['pool_size']}, skipped {payload['skipped_examples']})"
    )
    print("")
    print("| # | Predicted | Confidence | Score | Why | Question |")
    print("| - | --------- | ---------- | ----- | --- | -------- |")
    for row in payload["candidates"]:
        question = row["question"].replace("|", "\\|")
        if len(question) > 60:
            question = question[:57] + "..."
        print(
            f"| {row['rank']} | {row['predicted'] or '(abstained)'} | {row['confidence']:.3f} | "
            f"{row['score']:.3f} | {', '.join(row['reasons'])} | {question} |"
        )
    if payload["notes"]:
        print("")
        for note in payload["notes"]:
            print(f"  - {note}")
    if payload["queue_path"]:
        print("")
        print(f"Queue written to {payload['queue_path']}")
    return 0


def _cmd_shadow(args: argparse.Namespace) -> int:
    from .shadow_cmds import ShadowCommandError, render_shadow, shadow_report

    try:
        report = shadow_report(
            _paths(args),
            champion=args.champion,
            challenger=args.challenger,
            window=args.window,
            write=not args.no_write,
        )
    except ShadowCommandError as exc:
        raise CliError(str(exc)) from exc
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else render_shadow(report))
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    config = _config(args, required=False)
    paths = _paths(args)
    payload: dict[str, Any] = {
        "project": config.project.name if config else None,
        "root": paths.root,
        "config": os.path.exists(paths.config),
        "examples": os.path.exists(paths.examples),
        "splits": {name: os.path.exists(paths.split(name)) for name in SPLIT_NAMES},
        "dataset_manifest": os.path.exists(paths.dataset_manifest),
        "model": None,
        "drift": None,
        "shadow": None,
        "notes": list(config.warnings()) if config else [],
    }
    if os.path.isdir(paths.model_dir):
        try:
            payload["model"] = model_summary(paths)
        except Exception as exc:  # a broken bundle is a status, not a crash
            payload["model"] = {"error": str(exc)}
    drift_path = os.path.join(paths.artifacts_dir, "drift.json")
    if os.path.exists(drift_path):
        try:
            with open(drift_path, encoding="utf-8") as handle:
                stored_drift = json.load(handle)
            payload["drift"] = {
                "recommendation": stored_drift.get("recommendation"),
                "breached": stored_drift.get("breached", []),
                "reference_n": stored_drift.get("reference_n"),
                "current_n": stored_drift.get("current_n"),
                "path": drift_path,
            }
        except (OSError, ValueError) as exc:  # a broken report is a status, not a crash
            payload["drift"] = {"error": str(exc), "path": drift_path}
    shadow_path = os.path.join(paths.artifacts_dir, "shadow.json")
    if os.path.exists(shadow_path):
        try:
            with open(shadow_path, encoding="utf-8") as handle:
                stored_shadow = json.load(handle)
            payload["shadow"] = {
                "recommendation": stored_shadow.get("recommendation"),
                "champion_version": stored_shadow.get("champion_version"),
                "challenger_version": stored_shadow.get("challenger_version"),
                "requests": stored_shadow.get("requests"),
                "agreement": stored_shadow.get("agreement"),
                "path": shadow_path,
            }
        except (OSError, ValueError) as exc:
            payload["shadow"] = {"error": str(exc), "path": shadow_path}
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    print(f"Project: {payload['project'] or '(none)'}")
    print(f"Root: {paths.root}")
    print(f"Configuration: {'present' if payload['config'] else 'missing'}")
    print(f"Imported data: {'present' if payload['examples'] else 'missing'}")
    print("Splits: " + ", ".join(
        f"{name}={'yes' if present else 'no'}" for name, present in payload["splits"].items()
    ))
    model = payload["model"]
    if model is None:
        print("Model: not trained")
    elif "error" in model:
        print(f"Model: INVALID ({model['error']})")
    else:
        print(f"Model: {model['model_version']} ({model['model_directory']})")
    drift = payload["drift"]
    if drift and "error" in drift:
        print(f"Drift: report unreadable ({drift['error']})")
    elif drift:
        print(
            f"Drift: {drift['recommendation'].replace('_', ' ')} "
            f"({drift['reference_n']} reference vs {drift['current_n']} current decisions)"
        )
    shadow = payload["shadow"]
    if shadow and "error" in shadow:
        print(f"Shadow: report unreadable ({shadow['error']})")
    elif shadow:
        # Deliberately no promotion verdict: the last shadow run compared two
        # bundles that may since have been retired, and a status line that says
        # "promote" without saying "as of when" is advice with no date on it.
        print(
            f"Shadow: {shadow['challenger_version']} vs {shadow['champion_version']} - "
            f"{shadow['recommendation'].replace('_', ' ')} "
            f"({shadow['requests']} requests, {shadow['agreement']:.1%} agreement)"
        )
    _print_notes(payload["notes"])
    return 0


def _cmd_quickstart(args: argparse.Namespace) -> int:
    from .quickstart import QuickstartError, render_report, run_quickstart

    config = _config(args, required=False)
    offline = args.offline or (config.project.offline if config else True)
    result = None
    with _guard(offline):
        try:
            result = run_quickstart(
                # --directory wins; otherwise resolve like every other command, so
                # 'jevkit -C proj quickstart' creates the project in proj rather than
                # in whatever directory the shell happened to be in.
                args.directory or _paths(args).root,
                data=args.data,
                offline=offline,
                deploy=args.deploy,
                serve_seconds=args.serve_seconds,
                profile=args.profile,
                epochs=args.epochs,
                log=None if args.json else print,
            )
        except (QuickstartError, ConfigError) as exc:
            raise CliError(str(exc)) from exc
    assert result is not None
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
        return 0 if result.success else 1
    print("")
    print(render_report(result))
    return 0 if result.success else 1


def _cmd_knowledge_compile(args: argparse.Namespace) -> int:
    from .knowledge_cmds import (
        KnowledgeCommandError,
        compile_knowledge,
        render_compile,
    )

    config = _config(args, required=False)
    try:
        report = compile_knowledge(
            _paths(args),
            config,
            source=args.source if os.path.isabs(args.source) else os.path.join(_paths(args).root, args.source),
            version=args.version,
            knowledge_id=args.knowledge_id,
            examples_file=args.examples,
            allow_experimental=args.experimental,
        )
    except KnowledgeCommandError as exc:
        raise CliError(str(exc)) from exc
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else render_compile(report))
    return 0


def _cmd_knowledge_status(args: argparse.Namespace) -> int:
    from .knowledge_cmds import knowledge_status, render_status

    report = knowledge_status(_paths(args))
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else render_status(report))
    return 0


def _cmd_knowledge_diff(args: argparse.Namespace) -> int:
    from .knowledge_cmds import KnowledgeCommandError, diff_versions, render_diff

    try:
        report = diff_versions(
            _paths(args), from_version=args.from_version, to_version=args.to_version
        )
    except KnowledgeCommandError as exc:
        raise CliError(str(exc)) from exc
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else render_diff(report))
    return 0


def _cmd_knowledge_update(args: argparse.Namespace) -> int:
    from .knowledge_cmds import (
        KnowledgeCommandError,
        render_update,
        update_knowledge,
    )

    config = _config(args, required=False)
    try:
        report = update_knowledge(
            _paths(args),
            config,
            file=args.file,
            version=args.version,
            allow_experimental=args.experimental,
        )
    except KnowledgeCommandError as exc:
        raise CliError(str(exc)) from exc
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else render_update(report))
    return 0


def _cmd_knowledge_gate(args: argparse.Namespace) -> int:
    from .knowledge_cmds import (
        KnowledgeCommandError,
        fit_knowledge_gate,
        render_gate,
    )

    config = _config(args, required=False)
    try:
        report = fit_knowledge_gate(
            _paths(args),
            config,
            split=args.split,
            max_scale=args.max_scale,
            grid_steps=args.grid_steps,
            allow_experimental=args.experimental,
        )
    except KnowledgeCommandError as exc:
        raise CliError(str(exc)) from exc
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else render_gate(report))
    return 0


def _cmd_knowledge_rollback(args: argparse.Namespace) -> int:
    from .knowledge_cmds import KnowledgeCommandError, render_rollback, rollback_knowledge

    try:
        report = rollback_knowledge(_paths(args), version=args.version)
    except KnowledgeCommandError as exc:
        raise CliError(str(exc)) from exc
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else render_rollback(report))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from ..api.app import DecisionApi

    config = _config(args, required=False)
    paths = _paths(args)
    directory = args.model or paths.model_dir
    if not os.path.isdir(directory):
        raise CliError(f"no model at {directory}; run 'jevkit train' or pass --model")

    knowledge_dir = args.knowledge_dir
    if knowledge_dir is None and config is not None and config.knowledge.enabled:
        candidate = paths.knowledge_dir
        if os.path.isdir(candidate):
            knowledge_dir = candidate

    training_dir = args.training_dir
    if training_dir is None and os.path.isdir(paths.checkpoints_dir):
        training_dir = paths.checkpoints_dir

    api_config = ApiConfig.from_env(
        host=args.host or (config.deployment.host if config else None),
        port=args.port if args.port is not None else (config.deployment.port if config else None),
        api_key=args.api_key,
        knowledge_directory=knowledge_dir,
        training_directory=training_dir,
        sessions_path=args.sessions_path,
        systemone=args.systemone,
    )
    api = DecisionApi.from_bundle(
        directory,
        config=api_config,
        checkpoint=args.checkpoint or (config.model.checkpoint if config else None),
    )

    if args.check:
        print(
            json.dumps(
                {
                    "model": api.describe_model(),
                    "config": api_config.describe(),
                    "routes": api.routes(),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    offline = args.offline or (config.project.offline if config else True)
    with _guard(offline):
        return serve(api, api_config)


def _guard(offline: bool) -> Any:
    if not offline:
        return _NullGuard()
    return OfflineGuard(allow_loopback=True)


class _NullGuard:
    attempts: list[str] = []

    def __enter__(self) -> "_NullGuard":
        return self

    def __exit__(self, *exc: Any) -> None:
        return None


KNOWN_ERRORS = (
    CliError,
    BackboneCommandError,
    ConfigError,
    ApiConfigError,
    DatasetCommandError,
    TrainingCommandError,
    BundleError,
    NetworkAccessBlocked,
    FileNotFoundError,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 2
    handler = getattr(args, "handler", None)
    if handler is None:
        # A grouping command such as 'jevkit knowledge' with no action: print that
        # group's help rather than raising AttributeError.
        try:
            parser.parse_args([args.command, "--help"])
        except SystemExit:  # argparse prints the help and exits; keep our own code
            pass
        return 2
    try:
        return int(handler(args))
    except KNOWN_ERRORS as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # pragma: no cover - interactive only
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
