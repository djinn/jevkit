"""``jevkit quickstart``: the whole journey in one command (SPECS.md §21).

Orchestration, not new machinery: doctor, init, import, inspect, split, baseline,
train, calibrate, evaluate, export, optionally serve. Every step is the same code
path the individual commands use, so a customer who later runs ``jevkit train`` by hand
gets the identical result.

The report is the product here (§21.1). Three rules:

* the baseline is measured, not assumed. It is the majority-class prediction on the
  validation split, computed with Kit's own metrics, so "before training" is a
  number from this dataset and not a marketing figure;
* a run that fails to improve still produces a complete report, and says so. It
  also lists what to look at (label conflicts, class imbalance, dataset size)
  instead of asking the customer to guess;
* every claim carries its caveat. With the reference encoder the report says the
  numbers are not comparable to published Jevkit results, the knowledge row is absent
  because the compiler is disabled, and the training duration is measured rather
  than promised.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from jevkit_contracts.records import DecisionExample

from ..config import CONFIG_TEMPLATE, ProjectConfig, load_config
from ..export.bundle import verify_bundle
from ..training.metrics import accuracy, macro_f1
from .data_cmds import import_data, inspect_data, load_splits, split_data
from .diagnostics import collect_diagnostics
from .paths import ProjectPaths
from .train_cmds import evaluate_split, export_bundle, train_model

__all__ = ["QuickstartResult", "run_quickstart", "render_report"]


class QuickstartError(RuntimeError):
    """The journey cannot continue; the message says which step and why."""


@dataclass(slots=True)
class QuickstartResult:
    project: str
    steps: list[dict[str, Any]] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)
    success: bool = False

    def step(self, name: str, status: str, detail: str = "") -> None:
        self.steps.append({"step": name, "status": status, "detail": detail})

    def to_dict(self) -> dict[str, Any]:
        return {
            "project": self.project,
            "success": self.success,
            "steps": self.steps,
            "report": self.report,
        }


def run_quickstart(
    root: str,
    *,
    data: str,
    offline: bool = True,
    deploy: bool = False,
    serve_seconds: float | None = None,
    profile: str = "quickstart",
    epochs: int | None = None,
    log: Any = None,
) -> QuickstartResult:
    """Run the guided workflow and return the report it printed."""

    def say(message: str) -> None:
        if log is not None:
            log(message)

    started = time.perf_counter()
    paths = ProjectPaths(root)
    result = QuickstartResult(project=paths.root)

    # 1. diagnostics -----------------------------------------------------
    diagnostics = collect_diagnostics(root=paths.root, profile=profile)
    result.step("doctor", diagnostics.status, f"{diagnostics.accelerator}, {diagnostics.ram_gb} GB RAM")
    say(f"[1/9] hardware: {diagnostics.status} ({diagnostics.accelerator})")
    if diagnostics.status == "NOT_READY":
        result.report = {"blocked": list(diagnostics.notes)}
        say("  this machine is not ready; see the notes above")
        return result

    # 2. project ---------------------------------------------------------
    if not os.path.exists(paths.config):
        os.makedirs(paths.root, exist_ok=True)
        paths.ensure()
        with open(paths.config, "w", encoding="utf-8") as handle:
            handle.write(CONFIG_TEMPLATE(os.path.basename(paths.root) or "jevkit-project"))
        result.step("init", "created", paths.config)
        say(f"[2/9] created project at {paths.root}")
    else:
        result.step("init", "existing", paths.config)
        say(f"[2/9] using existing project at {paths.root}")
    config = load_config(paths.config)
    if config.model.backbone != "reference-hashing":
        config.require_honest_checkpoint()

    # 3. data ------------------------------------------------------------
    imported = import_data(paths, data)
    result.step(
        "import",
        "imported",
        f"{imported['examples_kept']} examples, {len(imported['labels'])} labels",
    )
    say(f"[3/9] imported {imported['examples_kept']} examples ({len(imported['labels'])} labels)")

    overview = inspect_data(paths)
    result.step(
        "inspect",
        "inspected",
        f"imbalance ratio {overview['label_imbalance_ratio']:.2f}, "
        f"{overview['conflicting_texts']} conflicting texts",
    )
    say(
        f"[4/9] inspected: imbalance ratio {overview['label_imbalance_ratio']:.2f}, "
        f"{overview['conflicting_texts']} conflicting questions"
    )

    split = split_data(
        paths,
        seed=config.training.seed,
        dataset_id=config.project.name,
        licence_reviewed=False,
    )
    result.step("split", "split", ", ".join(f"{k}={v}" for k, v in split["counts"].items()))
    say("[5/9] split: " + ", ".join(f"{name} {count}" for name, count in split["counts"].items()))

    # 4. baseline --------------------------------------------------------
    splits = load_splits(paths, ("train", "validation"))
    baseline = majority_baseline(splits["train"], splits["validation"])
    result.step(
        "baseline",
        "measured",
        f"majority-class macro-F1 {baseline['macro_f1']:.4f}",
    )
    say(
        f"[6/9] baseline (majority class on validation): macro-F1 "
        f"{baseline['macro_f1']:.4f}, accuracy {baseline['accuracy']:.4f}"
    )

    # 5. training --------------------------------------------------------
    notes: list[str] = []
    training = train_model(
        paths,
        config,
        profile_name=profile,
        epochs=epochs,
        resume_mode="auto",
        on_epoch=lambda stats: say(
            f"      epoch {stats.epoch}: loss {stats.train_loss:.4f}, "
            f"validation macro-F1 "
            f"{'n/a' if stats.validation_macro_f1 is None else f'{stats.validation_macro_f1:.4f}'}"
        ),
    )
    notes.extend(training["notes"])
    result.step(
        "train",
        "trained",
        f"{training['parameters']} parameters, best epoch {training['best_epoch']}",
    )
    say(
        f"[7/9] trained {training['model_version']} "
        f"({training['parameters']} parameters, {training['duration_seconds']:.1f}s)"
    )

    # 6. evaluation ------------------------------------------------------
    validation = evaluate_split(paths, split="validation", write=False)
    test = evaluate_split(paths, split="test", write=True)
    result.step(
        "evaluate",
        "evaluated",
        f"validation macro-F1 {validation['macro_f1']:.4f}, test macro-F1 {test['macro_f1']:.4f}",
    )
    say(
        f"[8/9] evaluation: validation macro-F1 {validation['macro_f1']:.4f}, "
        f"test macro-F1 {test['macro_f1']:.4f}"
    )

    # 7. export ----------------------------------------------------------
    exported = export_bundle(paths, output=os.path.join(paths.root, "dist"))
    verification = verify_bundle(os.path.join(paths.root, "dist"))
    result.step("export", "exported", exported["directory"])
    say(f"[9/9] exported and verified {exported['model_version']}")

    elapsed = round(time.perf_counter() - started, 2)
    improved = validation["macro_f1"] > baseline["macro_f1"]
    report = {
        "project": config.project.name,
        "model_version": exported["model_version"],
        "baseline": baseline,
        "validation": _headline(validation),
        "test": _headline(test),
        "improvement_points": round(
            (validation["macro_f1"] - baseline["macro_f1"]) * 100, 2
        ),
        "improved": improved,
        "training_examples": training["train_examples"],
        "validation_examples": training["validation_examples"],
        "test_examples": test["n"],
        "labels": training["labels"],
        "duration_seconds": elapsed,
        "training_duration_seconds": training["duration_seconds"],
        "external_data_transfer_bytes": 0 if offline else None,
        "offline": offline,
        "encoder": test["encoder"],
        "calibration": test["calibration"],
        "dataset": {
            "counts": split["counts"],
            "manifest_digest": split["manifest_digest"],
            "sha256": split["sha256"],
        },
        "bundle_verified": verification.ok,
        "knowledge": {
            "included": False,
            "reason": (
                "the compiler is experimental and disabled by default; it has not met the "
                "SPECS.md §17.2 promotion criteria, so no knowledge-augmented row is reported"
            ),
        },
        "warnings": _warnings(config, overview, baseline, validation, improved, notes),
        "deployment": None,
    }
    result.report = report
    result.success = True

    os.makedirs(paths.artifacts_dir, exist_ok=True)
    with open(os.path.join(paths.artifacts_dir, "quickstart.json"), "w", encoding="utf-8") as handle:
        json.dump(result.to_dict(), handle, indent=2, sort_keys=True)
        handle.write("\n")

    if deploy:
        report["deployment"] = _deploy(paths, config, serve_seconds=serve_seconds, say=say, offline=offline)
    return result


def majority_baseline(
    train_examples: Sequence[DecisionExample], validation_examples: Sequence[DecisionExample]
) -> dict[str, Any]:
    """The measured floor: predict the most frequent training label everywhere."""

    counts: dict[str, int] = {}
    for example in train_examples:
        for label in example.labels:
            counts[label] = counts.get(label, 0) + 1
    if not counts:
        raise QuickstartError("the training split has no labels to build a baseline from")
    winner = min(counts.items(), key=lambda item: (-item[1], item[0]))[0]
    truths = [example.labels[0] for example in validation_examples if example.labels]
    if not truths:
        raise QuickstartError("the validation split has no labelled examples")
    predictions = [winner] * len(truths)
    return {
        "strategy": "majority_class",
        "label": winner,
        "accuracy": round(accuracy(truths, predictions), 6),
        "macro_f1": round(macro_f1(truths, predictions), 6),
        "n": len(truths),
    }


def _headline(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "n": report["n"],
        "answered": report["answered"],
        "coverage": round(report["coverage"], 6),
        "accuracy": round(report["accuracy"], 6),
        "selective_accuracy": round(report["selective_accuracy"], 6),
        "macro_f1": round(report["macro_f1"], 6),
        "ece": round(report["ece"], 6),
        "latency_p95_ms": report["latency_p95_ms"],
    }


def _warnings(
    config: ProjectConfig,
    overview: dict[str, Any],
    baseline: dict[str, Any],
    validation: dict[str, Any],
    improved: bool,
    notes: Sequence[str],
) -> list[str]:
    warnings: list[str] = []
    if config.model.backbone == "reference-hashing":
        warnings.append(
            "this run used the reference hashing encoder, not UltraBERT: the numbers describe "
            "this pipeline on this data, not a certified UltraBERT measurement"
        )
    elif config.model.backbone != "ultrabert-150m":
        warnings.append(
            f"this run used {config.model.backbone}: a verified encoder, but no fine-tuned "
            "quality measurement exists for it on a frozen suite, so the numbers describe this "
            "pipeline on this data and nothing more"
        )
    if not improved:
        warnings.append(
            f"training did not beat the majority-class baseline on validation "
            f"({validation['macro_f1']:.4f} vs {baseline['macro_f1']:.4f}). More labelled data, "
            "a review of contradictory labels, or a different candidate set is the next step - "
            "not more epochs."
        )
    if overview["conflicting_texts"]:
        warnings.append(
            f"{overview['conflicting_texts']} identical questions carry different labels; no "
            "model can fit both, and that puts a ceiling on accuracy"
        )
    if overview["label_imbalance_ratio"] >= 10:
        warnings.append(
            f"label imbalance ratio {overview['label_imbalance_ratio']:.1f}: class weighting is "
            "on, but the rarest class has very few examples"
        )
    if overview["examples"] < 50:
        warnings.append(
            f"{overview['examples']} examples is below the quickstart profile's 50-example "
            "floor; expect unstable results"
        )
    if not validation["answered"]:
        warnings.append(
            "the model abstained on every validation request: the abstention threshold could "
            "not be satisfied, so the deployment answers nothing"
        )
    warnings.extend(notes)
    return warnings


def _deploy(
    paths: ProjectPaths,
    config: ProjectConfig,
    *,
    serve_seconds: float | None,
    say: Any,
    offline: bool,
) -> dict[str, Any]:
    """Start the API, prove it answers, and (by default) keep serving."""

    import threading

    from ..api.app import DecisionApi
    from ..api.config import ApiConfig
    from ..api.server import RunningServer

    os.makedirs(paths.sessions_dir, exist_ok=True)
    api_config = ApiConfig(
        host=config.deployment.host,
        port=config.deployment.port,
        api_key=os.environ.get("JEVKIT_API_KEY"),
        sessions_path=os.path.join(paths.sessions_dir, "sessions.db"),
    )
    api = DecisionApi.from_bundle(os.path.join(paths.root, "dist"), config=api_config)
    try:
        server = RunningServer(api, api_config)
        server.start()
        server.wait_until_ready()
    except Exception as exc:
        # Deployment is the last step and the most likely to collide with something
        # already running. The training report is still valid, so report the
        # failure instead of discarding it.
        say(f"      could not start the API: {exc}")
        return {"error": str(exc), "url": None, "offline_guard": offline}
    health = api.handle("GET", "/v1/health")
    sample = api.handle(
        "POST",
        "/v1/decide",
        json.dumps(
            {
                "question": "Is this a local smoke test?",
                "choices": ["YES", "NO"],
            }
        ).encode(),
    )
    say(f"      serving on {server.url} (health {health.status}, smoke decision {sample.status})")
    if serve_seconds is None:
        say("      press Ctrl-C to stop")
        try:
            while True:
                time.sleep(0.2)
        except KeyboardInterrupt:
            pass
        finally:
            server.stop()
    else:
        threading.Event().wait(serve_seconds)
        server.stop()
    return {
        "url": server.url,
        "auth": api_config.describe()["auth"],
        "health_status": health.status,
        "smoke_decision_status": sample.status,
        "offline_guard": offline,
    }


def _percent(value: float) -> str:
    return f"{float(value) * 100:.1f}%"


def render_report(result: QuickstartResult) -> str:
    """The §21.1 customer-facing report."""

    if not result.success:
        lines = [f"Quickstart for {result.project} did not complete.", ""]
        for step in result.steps:
            lines.append(f"  {step['step']}: {step['status']} {step['detail']}".rstrip())
        blocked = result.report.get("blocked") or []
        if blocked:
            lines.append("")
            lines.append("Reasons:")
            lines.extend(f"  - {reason}" for reason in blocked)
        return "\n".join(lines)

    report = result.report
    percent = _percent
    lines = [
        "# Training results",
        "",
        f"Project: {report['project']}",
        "",
        "## Before training",
        "",
        f"# {percent(report['baseline']['macro_f1'])}",
        "",
        (
            f"Macro-F1, majority-class baseline on validation "
            f"({report['baseline']['label']}, n={report['baseline']['n']})"
        ),
        "",
        "## After training",
        "",
        f"# {percent(report['validation']['macro_f1'])}",
        "",
        (
            f"{report['improvement_points']:+.1f} percentage points on validation; "
            f"{percent(report['test']['macro_f1'])} macro-F1 on the held-out test split"
        ),
        "",
        "| Split | Macro-F1 | Accuracy | Coverage | ECE |",
        "| ----- | -------- | -------- | -------- | --- |",
        (
            f"| Validation | {report['validation']['macro_f1']:.4f} | "
            f"{report['validation']['accuracy']:.4f} | {report['validation']['coverage']:.2f} | "
            f"{report['validation']['ece']:.4f} |"
        ),
        (
            f"| Test | {report['test']['macro_f1']:.4f} | {report['test']['accuracy']:.4f} | "
            f"{report['test']['coverage']:.2f} | {report['test']['ece']:.4f} |"
        ),
        "",
        f"Training examples: **{report['training_examples']}**  ",
        f"Held-out examples: **{report['test_examples']}**  ",
        f"Total duration: **{report['duration_seconds']:.1f} seconds**  ",
        f"External data transfer: "
        f"**{report['external_data_transfer_bytes'] if report['offline'] else 'not guarded'} "
        f"bytes**",
        "",
        f"Labels: {', '.join(report['labels'])}",
        f"Model: {report['model_version']} (bundle verified: "
        f"{'yes' if report['bundle_verified'] else 'NO'})",
        "",
    ]
    deployment = report.get("deployment")
    if deployment and deployment.get("error"):
        lines.extend(
            [
                "## Deployment",
                "",
                f"The model was exported but the API could not start: {deployment['error']}",
                "",
            ]
        )
    elif deployment:
        lines.extend(
            [
                "## Deployment",
                "",
                f"Serving at {deployment['url']} (auth: {deployment['auth']})",
                f"Health check: HTTP {deployment['health_status']}; "
                f"smoke decision: HTTP {deployment['smoke_decision_status']}",
                "",
            ]
        )
    lines.extend(["## What this report does not say", ""])
    lines.extend(f"- {warning}" for warning in report["warnings"])
    lines.extend(
        [
            f"- {report['knowledge']['reason']}",
            "",
            "Every number above was measured on this machine and this dataset; none is a "
            "published benchmark result.",
        ]
    )
    return "\n".join(lines)
