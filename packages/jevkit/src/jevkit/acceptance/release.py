"""The 60-minute release gate (SPECS.md §35, §36).

Twenty-two checks, one per line of the released checklist, run against a project
built from nothing: import, inspect, split, train, calibrate, evaluate, export,
compile knowledge, serve, roll back. The output is the checklist with a verdict
for each line, and the counts at the top are the honest ones.

Two rules make the report worth reading:

* **A check that cannot run is `blocked`, not `pass`.** The reference workload
  (§35) wants BANKING77, a pinned UltraBERT 150M checkpoint, 500/200/500
  examples and a certified 16 GB laptop. None of those is in this repository
  yet. The harness asks for them; when they are absent it says which check is
  waiting on which artefact rather than measuring something adjacent and calling
  it certified.
* **A check that fails stays failed.** Every check is wrapped: an exception
  becomes a `fail` with the exception text, never a traceback that aborts the
  remaining checks. One broken check must not hide nineteen results.

The synthetic dataset this harness generates by default is labelled as such in
the report. It proves the pipeline runs; it says nothing about model quality, and
the report never implies otherwise.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from jevkit_contracts.decision import DecisionRequest
from jevkit_contracts.response import DecisionResponse

from ..config import load_config
from ..export.bundle import verify_bundle
from ..export.offline import verify_offline_bundle
from ..inference.engine import DecisionEngine
from ..offline import OfflineGuard
from ..backbone import REFERENCE_BACKBONE

__all__ = [
    "CHECKLIST",
    "AcceptanceReport",
    "CheckResult",
    "SynthDataset",
    "run_release_checks",
    "render_report",
]

PASS, FAIL, BLOCKED = "pass", "fail", "blocked"

CHECKLIST: tuple[tuple[str, str, str], ...] = (
    ("installation", "bundle", "Offline bundle signature and hashes verified"),
    ("installation", "clean_install", "Clean installation without network access"),
    ("installation", "diagnostics", "Hardware diagnostics complete"),
    ("training", "data_imported", "Data imported and validated automatically"),
    ("training", "split_isolation", "Training and test data remain isolated"),
    ("training", "pretrained_baseline", "Pretrained baseline evaluated"),
    ("training", "fine_tuning", "Fine-tuning completes successfully"),
    ("training", "resume", "Interrupted training resumes from checkpoint"),
    ("quality", "held_out", "Held-out evaluation completed"),
    ("quality", "calibration", "Confidence calibration measured"),
    ("quality", "schema", "Structured response schema validated"),
    ("quality", "critical_class", "Critical-class regression checks passed"),
    ("quality", "abstention", "Abstention behavior verified"),
    ("knowledge", "provenance", "Knowledge updates preserve provenance"),
    ("knowledge", "corrections", "Fact corrections invalidate stale calculations"),
    ("knowledge", "sessions", "Streaming sessions remain isolated"),
    ("knowledge", "rollback", "Knowledge rollback tested"),
    ("deployment", "artifact_loads", "Exported artifact loads successfully"),
    ("deployment", "api", "Local inference API responds correctly"),
    ("deployment", "audit", "Audit report generated"),
    ("deployment", "no_network", "No outbound network connections observed"),
    ("deployment", "three_runs", "Three clean reference runs within 60 minutes"),
)

GROUP_TITLES = {
    "installation": "Installation",
    "training": "Training",
    "quality": "Decision quality",
    "knowledge": "Knowledge and state",
    "deployment": "Deployment",
}


@dataclass
class CheckResult:
    check_id: str
    group: str
    title: str
    status: str
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)
    duration_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "check": self.check_id,
            "group": self.group,
            "title": self.title,
            "status": self.status,
            "detail": self.detail,
            "evidence": self.evidence,
            "duration_seconds": round(self.duration_seconds, 3),
        }


@dataclass
class AcceptanceReport:
    project: str
    started_at: str
    duration_seconds: float
    results: list[CheckResult]
    environment: dict[str, Any]
    dataset: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

    @property
    def passed(self) -> int:
        return sum(1 for result in self.results if result.status == PASS)

    @property
    def failed(self) -> int:
        return sum(1 for result in self.results if result.status == FAIL)

    @property
    def blocked(self) -> int:
        return sum(1 for result in self.results if result.status == BLOCKED)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def release_ready(self) -> bool:
        return self.total > 0 and self.passed == self.total

    def to_dict(self) -> dict[str, Any]:
        return {
            "project": self.project,
            "started_at": self.started_at,
            "duration_seconds": round(self.duration_seconds, 3),
            "counts": {
                "passed": self.passed,
                "failed": self.failed,
                "blocked": self.blocked,
                "total": self.total,
            },
            "release_ready": self.release_ready,
            "environment": self.environment,
            "dataset": self.dataset,
            "checks": [result.to_dict() for result in self.results],
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class SynthDataset:
    path: str
    examples: int
    labels: tuple[str, ...]
    synthetic: bool = True


# -- the harness -----------------------------------------------------------
class _Harness:
    """Lazily-built project shared by the checks, plus the guard around it all."""

    def __init__(
        self,
        workdir: str,
        *,
        data: str | None,
        bundle: str | None,
        runs: int,
        critical_class: str | None,
        log: Callable[[str], None] | None,
        max_run_seconds: float,
    ) -> None:
        self.workdir = os.path.abspath(workdir)
        self.project_root = os.path.join(self.workdir, "acceptance-project")
        self.data = data
        self.bundle = bundle
        self.runs = runs
        self.critical_class = critical_class
        self.log = log or (lambda message: None)
        self.max_run_seconds = max_run_seconds

        self.dataset: dict[str, Any] = {}
        self.imported: dict[str, Any] | None = None
        self.overview: dict[str, Any] | None = None
        self.split: dict[str, Any] | None = None
        self.training: dict[str, Any] | None = None
        self.resumed_training: dict[str, Any] | None = None
        self.evaluation: dict[str, Any] | None = None
        self.validation: dict[str, Any] | None = None
        self.export_report: dict[str, Any] | None = None
        self.knowledge_versions: list[int] = []
        self.knowledge_rollback: dict[str, Any] | None = None
        self.session_report: dict[str, Any] | None = None
        self.api_report: dict[str, Any] | None = None
        self.run_durations: list[float] = []

        self._data_prepared = False
        self._trained = False

    # -- paths -----------------------------------------------------------
    @property
    def paths(self) -> Any:
        from ..cli.paths import ProjectPaths

        return ProjectPaths(self.project_root)

    def say(self, message: str) -> None:
        self.log(message)

    # -- steps -----------------------------------------------------------
    def prepare_data(self) -> None:
        if self._data_prepared:
            return
        from ..cli.data_cmds import import_data, inspect_data, split_data
        from ..config import CONFIG_TEMPLATE
        from ..cli.paths import ProjectPaths

        paths = ProjectPaths(self.project_root)
        if not os.path.exists(paths.config):
            os.makedirs(paths.root, exist_ok=True)
            paths.ensure()
            with open(paths.config, "w", encoding="utf-8") as handle:
                handle.write(CONFIG_TEMPLATE("acceptance"))
        self.config = load_config(paths.config)

        source = self.data
        if source is None:
            synth = _write_synthetic_dataset(os.path.join(self.workdir, "synthetic.csv"))
            source = synth.path
            self.dataset = {
                "name": "synthetic",
                "synthetic": True,
                "path": synth.path,
                "examples": synth.examples,
                "labels": list(synth.labels),
                "note": (
                    "generated by the harness: proves the pipeline runs end to end, says "
                    "nothing about model quality"
                ),
            }
        else:
            self.dataset = {"name": os.path.basename(source), "synthetic": False, "path": source}

        self.imported = import_data(paths, source)
        self.overview = inspect_data(paths)
        self.split = split_data(
            paths,
            seed=self.config.training.seed,
            dataset_id=self.config.project.name,
            licence_reviewed=False,
        )
        self._data_prepared = True

    def train(self) -> None:
        if self._trained:
            return
        from ..cli.train_cmds import train_model

        self.prepare_data()
        self.training = train_model(self.paths, self.config, resume_mode="never")
        self._trained = True

    def evaluate(self) -> None:
        from ..cli.train_cmds import evaluate_split

        self.train()
        self.validation = evaluate_split(self.paths, split="validation", write=False)
        self.evaluation = evaluate_split(self.paths, split="test", write=True)

    def export(self) -> None:
        from ..cli.train_cmds import export_bundle

        self.evaluate()
        if self.export_report is None:
            self.export_report = export_bundle(
                self.paths, output=os.path.join(self.project_root, "dist")
            )

    def engine(self) -> DecisionEngine:
        self.export()
        return DecisionEngine.from_bundle(os.path.join(self.project_root, "dist"))


def _write_synthetic_dataset(path: str, per_label: int = 40) -> SynthDataset:
    """A deterministic corpus with three separable classes and real label text.

    Deliberately not random: two runs of the harness must produce the same
    numbers, otherwise 'three clean runs' compares noise.
    """

    phrases = {
        "CARD_FRAUD": ("my card was used overseas without my permission", "an unrecognised payment left my account"),
        "PAYMENT_DISPUTE": ("the merchant charged me twice for one order", "my refund never arrived"),
        "ACCOUNT_ACCESS": ("i cannot log in after resetting my password", "my account is locked out"),
    }
    rows = [
        {
            "question": f"{phrases[label][index % 2]} (account {index:03d})",
            "label": label,
        }
        for label in phrases
        for index in range(per_label)
    ]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question", "label"])
        writer.writeheader()
        writer.writerows(rows)
    return SynthDataset(path=path, examples=len(rows), labels=tuple(sorted(phrases)))


# -- checks ----------------------------------------------------------------
def _check_bundle(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    if harness.bundle is None:
        return (
            BLOCKED,
            "no verified offline bundle was supplied; pass --bundle <dir> (build one with "
            "scripts/build_offline_bundle.py)",
            {},
        )
    result = verify_offline_bundle(harness.bundle, require_signature=True)
    evidence = {
        "directory": result.directory,
        "status": result.status,
        "signed": result.signed,
        "files": result.files,
        "problems": result.problems,
    }
    if not result.ok:
        return FAIL, "; ".join(result.problems) or "bundle verification failed", evidence
    return PASS, f"{result.files} files verified, signed, status {result.status}", evidence


def _check_clean_install(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    if harness.bundle is None:
        return BLOCKED, "no offline bundle was supplied", {}
    wheels = os.path.join(harness.bundle, "wheels")
    names = sorted(
        name for name in os.listdir(wheels) if name.endswith(".whl")
    ) if os.path.isdir(wheels) else []
    installer = os.path.join(harness.bundle, "install.sh")
    if not os.path.exists(installer):
        return FAIL, "the bundle has no install.sh", {}
    script = open(installer, encoding="utf-8").read()
    if "--no-index" not in script and "no wheels" not in script:
        return FAIL, "install.sh does not pin pip to the local wheelhouse (--no-index)", {}

    if not names:
        return (
            BLOCKED,
            "the bundle carries no wheels (the runtime is standard library only), so a clean "
            "installation cannot be performed from it; supply --wheelhouse with built wheels",
            {"installer": "checksum verification and no-network install path present"},
        )

    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as venv:
        created = subprocess.run(
            [sys.executable, "-m", "venv", "--without-pip", venv],
            capture_output=True,
            text=True,
            check=False,
        )
        if created.returncode != 0:
            return BLOCKED, f"could not create a virtual environment: {created.stderr.strip()}", {}
        python = os.path.join(venv, "bin", "python")
        installed = subprocess.run(
            [
                python,
                "-m",
                "pip",
                "install",
                "--no-index",
                "--disable-pip-version-check",
                "--find-links",
                wheels,
                *[name.split("-")[0].replace("_", "-") for name in names],
            ],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "PIP_NO_INDEX": "1"},
        )
        if installed.returncode != 0:
            return FAIL, f"pip install from the wheelhouse failed: {installed.stderr.strip()[-400:]}", {}
        import_check = subprocess.run(
            [python, "-c", "import jevkit; print(jevkit.__version__)"],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "PIP_NO_INDEX": "1"},
        )
        if import_check.returncode != 0:
            return FAIL, f"the installed suite does not import: {import_check.stderr.strip()[-300:]}", {}
    return PASS, f"installed {len(names)} wheels into a clean virtual environment with --no-index", {
        "wheels": names
    }


def _check_diagnostics(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    from ..cli.diagnostics import collect_diagnostics

    diagnostics = collect_diagnostics()
    evidence = {
        "status": diagnostics.status,
        "platform": diagnostics.platform,
        "ram_gb": diagnostics.ram_gb,
        "accelerator": diagnostics.accelerator,
        "notes": list(diagnostics.notes),
    }
    if diagnostics.status == "NOT_READY":
        return FAIL, "; ".join(diagnostics.notes) or "diagnostics report NOT_READY", evidence
    return PASS, f"{diagnostics.platform}, {diagnostics.ram_gb} GB RAM, {diagnostics.accelerator}", evidence


def _check_data(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    harness.prepare_data()
    assert harness.imported is not None and harness.overview is not None
    labels = harness.imported["labels"]
    evidence = {
        "examples": harness.imported["examples_kept"],
        "labels": len(labels),
        "sha256": harness.imported["examples_sha256"],
        "conflicting_texts": harness.overview["conflicting_texts"],
        "duplicates_removed": harness.imported["duplicates_removed"],
    }
    if evidence["examples"] == 0 or evidence["labels"] < 2:
        return FAIL, "the dataset has fewer than two labels or no examples", evidence
    detail = f"{evidence['examples']} examples, {evidence['labels']} labels, source hash recorded"
    if evidence["conflicting_texts"]:
        detail += f"; {evidence['conflicting_texts']} contradictory questions reported"
    return PASS, detail, evidence


def _check_split_isolation(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    from ..cli.data_cmds import load_splits
    from ..cli.paths import ProjectPaths
    from jevkit_contracts.manifest import DatasetManifest

    harness.prepare_data()
    splits = load_splits(harness.paths, ("train", "validation", "test"))
    train_text = {example.question.strip().lower() for example in splits["train"]}
    test_text = {example.question.strip().lower() for example in splits["test"]}
    overlap = sorted(train_text & test_text)

    with open(harness.paths.dataset_manifest, encoding="utf-8") as handle:
        manifest = DatasetManifest.from_dict(json.load(handle))
    eligibility = list(manifest.knowledge_split_names())

    evidence = {
        "counts": {name: len(examples) for name, examples in splits.items()},
        "sha256": harness.split["sha256"] if harness.split else {},
        "text_overlap": overlap[:10],
        "knowledge_eligible": eligibility,
    }
    if "test" in eligibility:
        return FAIL, "the test split is marked knowledge-eligible", evidence
    if overlap:
        return FAIL, f"{len(overlap)} questions appear in both train and test", evidence
    return PASS, "no question appears in more than one split; test is not knowledge-eligible", evidence


def _check_pretrained_baseline(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    from ..backbone.verification import PINNED_CHECKPOINTS

    if not PINNED_CHECKPOINTS:
        return (
            BLOCKED,
            "no pinned UltraBERT checkpoint exists (JEV-002), so no pretrained-backbone "
            "baseline can be evaluated. The quickstart report measures the majority-class "
            "floor instead, which is a different number",
            {"pinned_checkpoints": 0},
        )
    # The pin is a claim about bytes, not about quality, and there is still nothing
    # in this harness that scores an untrained encoder over a candidate set. Saying
    # "blocked on the pin" now would be false; saying "blocked on a runner" is true.
    return (
        BLOCKED,
        "a checkpoint is pinned (JEV-030) but this harness has no zero-shot runner: the "
        "checklist evaluates a fine-tuned bundle, and a pretrained-backbone baseline needs "
        "the encoder, a candidate set and a frozen suite it was never trained on (JEV-038). "
        "No such measurement exists in this repository",
        {"pinned_checkpoints": len(PINNED_CHECKPOINTS), "runner": None},
    )


def _check_fine_tuning(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    harness.train()
    assert harness.training is not None
    training = harness.training
    evidence = {
        "model_version": training["model_version"],
        "epochs": len(training["epochs"]),
        "best_epoch": training["best_epoch"],
        "parameters": training["parameters"],
        "duration_seconds": training["duration_seconds"],
        "encoder": harness.config.model.backbone,
    }
    if training["parameters"] <= 0:
        return FAIL, "the trained head has no parameters", evidence
    if not os.path.exists(os.path.join(harness.paths.model_dir, "model_manifest.json")):
        return FAIL, "training produced no bundle manifest", evidence
    return PASS, f"{evidence['epochs']} epochs, {evidence['parameters']} parameters, " \
                 f"{evidence['duration_seconds']:.1f}s", evidence


def _check_resume(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    import shutil

    from ..cli.train_cmds import train_model

    # One epoch, then resume to two: resuming a finished run has nothing to do,
    # which is the correct behaviour and would test nothing. Earlier checks leave
    # later checkpoints behind, so start from an empty checkpoint directory.
    harness.prepare_data()
    if os.path.isdir(harness.paths.checkpoints_dir):
        shutil.rmtree(harness.paths.checkpoints_dir)
    os.makedirs(harness.paths.checkpoints_dir, exist_ok=True)
    train_model(harness.paths, harness.config, epochs=1, resume_mode="never")
    resumed = train_model(harness.paths, harness.config, epochs=2, resume_mode="required")
    harness.resumed_training = resumed
    evidence = {
        "resumed_from_epoch": resumed["resumed_from_epoch"],
        "epochs": len(resumed["epochs"]),
        "notes": resumed["notes"],
    }
    if resumed["resumed_from_epoch"] is None:
        return FAIL, "training did not resume from a checkpoint", evidence
    return PASS, f"resumed from epoch {resumed['resumed_from_epoch']} and completed", evidence


def _check_held_out(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    harness.evaluate()
    assert harness.evaluation is not None
    evaluation = harness.evaluation
    evidence = {
        "n": evaluation["n"],
        "answered": evaluation["answered"],
        "coverage": evaluation["coverage"],
        "accuracy": evaluation["accuracy"],
        "macro_f1": evaluation["macro_f1"],
        "split": "test",
    }
    if evaluation["n"] == 0:
        return FAIL, "the test split produced no scorable examples", evidence
    return PASS, f"{evaluation['n']} held-out examples, macro-F1 {evaluation['macro_f1']:.4f}, " \
                 f"coverage {evaluation['coverage']:.2f}", evidence


def _check_calibration(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    harness.evaluate()
    assert harness.evaluation is not None
    calibration = harness.evaluation["calibration"]
    ece = harness.evaluation.get("ece")
    evidence = {"ece": ece, **{k: calibration.get(k) for k in ("method", "temperature", "fitted", "satisfied")}}
    if ece is None:
        return FAIL, "no calibration error was computed", evidence
    if not calibration.get("fitted"):
        return BLOCKED, "calibration could not be fitted on the validation split", evidence
    return PASS, f"ECE {ece:.4f}, temperature {calibration['temperature']:.3f}", evidence


def _check_schema(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    engine = harness.engine()
    examples = _few_requests(harness)
    invalid: list[str] = []
    for request in examples:
        response = engine.decide(request)
        try:
            DecisionResponse.from_dict(response.to_dict()).validate(request.choices)
        except Exception as exc:  # noqa: BLE001 - the point is to catch every shape of failure
            invalid.append(f"{request.request_id}: {exc}")
    evidence = {"responses": len(examples), "invalid": invalid[:5]}
    if invalid:
        return FAIL, f"{len(invalid)} responses failed schema re-validation", evidence
    return PASS, f"{len(examples)} responses round-tripped through the contract unchanged", evidence


def _check_critical_class(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    harness.evaluate()
    assert harness.evaluation is not None
    per_class = harness.evaluation["per_class"]
    if harness.critical_class is None:
        return (
            BLOCKED,
            "no critical class was designated; pass --critical-class to check recall on the "
            "class where a miss is the expensive error",
            {"per_class_recall": {name: entry["recall"] for name, entry in per_class.items()}},
        )
    entry = per_class.get(harness.critical_class)
    if entry is None:
        return FAIL, f"{harness.critical_class} is not in the test split", {}
    if entry["recall"] < 0.95:
        return FAIL, f"{harness.critical_class} recall {entry['recall']:.4f} is below 0.95", entry
    return PASS, f"{harness.critical_class} recall {entry['recall']:.4f}", dict(entry)


def _check_abstention(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    from dataclasses import replace

    engine = harness.engine()
    deployed_threshold = float(engine.calibration.abstention_threshold)

    # The mechanism, exercised at a threshold above the confidence this input can
    # reach. Building a second engine from the same head isolates the threshold
    # as the only change, so a pass means the abstention path works rather than
    # that the dataset happened to produce a low score.
    strict = DecisionEngine(
        head=engine.head,
        encoder=engine.encoder,
        calibration=replace(engine.calibration, abstention_threshold=0.9),
        model_version=engine.model_version,
    )
    unseen = [f"UNSEEN_CANDIDATE_{index}" for index in range(8)]
    abstained = strict.decide_text("my card was used overseas", unseen)

    # And what the deployment actually does at its own threshold.
    live = engine.decide_text("my card was used overseas", unseen)
    known = engine.decide_text("my card was used overseas", ["CARD_FRAUD", "PAYMENT_DISPUTE"])

    evidence = {
        "deployed_threshold": deployed_threshold,
        "mechanism_abstained": abstained.abstained,
        "mechanism_decision": abstained.decision,
        "mechanism_confidence": abstained.confidence,
        "mechanism_reason_codes": list(abstained.reason_codes),
        "live_abstained": live.abstained,
        "live_confidence": live.confidence,
        "known_choices_answered": not known.abstained,
    }
    if not abstained.abstained:
        return FAIL, "a request below the abstention threshold still produced a decision", evidence
    if abstained.decision is not None:
        return FAIL, "an abstained response carried a decision label", evidence
    if "LOW_CONFIDENCE" not in abstained.reason_codes and "OUT_OF_SCOPE" not in abstained.reason_codes:
        return FAIL, f"abstention carried no abstention reason code ({abstained.reason_codes})", evidence
    if known.abstained:
        return FAIL, "the model abstained on a question it was trained on", evidence

    detail = (
        f"abstains below threshold (confidence {abstained.confidence:.3f}), answers a known "
        f"question; the calibrated threshold on this split is {deployed_threshold:.3f}"
    )
    return PASS, detail, evidence


def _check_knowledge_provenance(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    from ..cli.knowledge_cmds import compile_knowledge, update_knowledge
    from ..compiler import KnowledgeArtifact, KnowledgeStore

    sources = _write_policy_sources(harness.workdir, limit="A$15,000")
    first = compile_knowledge(
        harness.paths,
        harness.config,
        source=sources,
        allow_experimental=True,
    )
    harness.knowledge_versions.append(first["version"])

    update_file = _write_update(harness.workdir, sources, limit="A$20,000")
    second = update_knowledge(
        harness.paths, harness.config, file=update_file, allow_experimental=True
    )
    harness.knowledge_versions.append(second["version"])

    store = KnowledgeStore(harness.paths.knowledge_dir)
    artifact = KnowledgeArtifact.load(store.version_directory(second["version"]))
    source_hashes = {
        str(entry["source_id"]): str(entry["sha256"]) for entry in artifact.manifest["sources"]
    }
    missing = [
        fact.fact.subject
        for fact in artifact.facts
        if not fact.source_id or fact.source_id not in source_hashes
    ]
    changed = artifact.facts_by_subject.get("approval_limit")
    amount = getattr(getattr(changed, "fact", None), "value", None)
    amount_value = getattr(amount, "amount", None)
    evidence = {
        "versions": list(harness.knowledge_versions),
        "facts": len(artifact.facts),
        "sources": sorted(source_hashes),
        "facts_without_provenance": missing,
        "approval_limit": str(amount_value),
    }
    if missing:
        return FAIL, f"{len(missing)} facts carry no resolvable source", evidence
    if changed is None or amount_value is None or str(amount_value) != "20000.00":
        return FAIL, "the updated document did not replace the fact it revised", evidence
    return PASS, f"{len(artifact.facts)} facts, every one resolvable to a hashed document", evidence


def _check_corrections(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    from ..calculations import CalculationEngine

    engine = CalculationEngine()
    engine.set("claim_amount", 15_000, source="policy_schedule", authority=1)
    engine.define("payout", "claim_amount * 0.8")
    before = engine.value("payout")

    engine.set("claim_amount", 20_000, source="correction_notice", authority=2)
    stale = engine.stale_names()
    after = engine.value("payout")

    evidence = {
        "before": str(before),
        "after": str(after),
        "stale_after_correction": list(stale),
        "recomputed": before != after,
    }
    if "payout" not in stale:
        return FAIL, "the correction did not mark the dependent calculation stale", evidence
    if before == after:
        return FAIL, "the dependent calculation did not change after the correction", evidence
    return PASS, f"correction invalidated payout ({before} -> {after}) and recomputed it", evidence


def _check_sessions(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    from ..api.app import DecisionApi
    from ..api.config import ApiConfig

    harness.export()
    config = ApiConfig(sessions_path=":memory:")
    api = DecisionApi.from_bundle(os.path.join(harness.project_root, "dist"), config=config)

    first = _json_payload(
        api.handle("POST", "/v1/sessions", json.dumps({"session_id": "gate-a"}).encode())
    )
    second = _json_payload(
        api.handle("POST", "/v1/sessions", json.dumps({"session_id": "gate-b"}).encode())
    )
    api.handle(
        "POST",
        "/v1/sessions/gate-a/events",
        json.dumps({"text": "the claim amount is A$12,000 and the policy is active"}).encode(),
    )
    api.handle(
        "POST",
        "/v1/sessions/gate-b/events",
        json.dumps({"text": "the policy expired on 2026-01-02"}).encode(),
    )
    state_a = _json_payload(api.handle("GET", "/v1/sessions/gate-a/state"))
    state_b = _json_payload(api.handle("GET", "/v1/sessions/gate-b/state"))

    facts_a = {fact["subject"] for fact in state_a.get("facts", [])}
    facts_b = {fact["subject"] for fact in state_b.get("facts", [])}
    evidence = {
        "session_a": first["session_id"],
        "session_b": second["session_id"],
        "facts_a": sorted(facts_a),
        "facts_b": sorted(facts_b),
        "leaked": sorted(facts_a & facts_b),
    }
    if not facts_a or not facts_b:
        return FAIL, "a session did not record the facts from its own event", evidence
    if facts_a & facts_b:
        return FAIL, "facts appeared in both sessions", evidence
    return PASS, f"{len(facts_a)} and {len(facts_b)} facts, no overlap between sessions", evidence


def _check_knowledge_rollback(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    from ..cli.knowledge_cmds import rollback_knowledge
    from ..compiler import KnowledgeStore

    if len(harness.knowledge_versions) < 2:
        return BLOCKED, "no two knowledge versions were published by the harness", {}
    report = rollback_knowledge(
        harness.paths, version=harness.knowledge_versions[0]
    )
    harness.knowledge_rollback = report
    store = KnowledgeStore(harness.paths.knowledge_dir)
    evidence = {
        "from_version": report["from_version"],
        "active": report["active"],
        "artifact_present": os.path.isdir(store.version_directory(report["active"])),
    }
    if report["active"] != harness.knowledge_versions[0]:
        return FAIL, "rollback did not activate the earlier version", evidence
    if not evidence["artifact_present"]:
        return FAIL, "the rolled-back version has no artifact on disk", evidence
    return PASS, f"activated v{report['active']} (was v{report['from_version']})", evidence


def _check_artifact_loads(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    harness.export()
    directory = os.path.join(harness.project_root, "dist")
    verification = verify_bundle(directory)
    engine = DecisionEngine.from_bundle(directory)
    response = engine.decide_text("my card was used overseas", ["CARD_FRAUD", "PAYMENT_DISPUTE"])
    evidence = {
        "directory": directory,
        "ok": verification.ok,
        "model_version": engine.model_version,
        "answered": not response.abstained,
        "decision": response.decision,
    }
    if not verification.ok:
        return FAIL, "the exported bundle does not verify", evidence
    return PASS, f"loaded {engine.model_version} from the exported bundle and answered", evidence


def _check_api(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    from ..api.app import DecisionApi
    from ..api.config import ApiConfig
    from ..api.server import RunningServer

    harness.export()
    config = ApiConfig(host="127.0.0.1", port=0, sessions_path=":memory:")
    api = DecisionApi.from_bundle(os.path.join(harness.project_root, "dist"), config=config)
    server = RunningServer(api, config)
    server.start()
    try:
        server.wait_until_ready()
        health = _get(server.url + "/v1/health")
        body = json.dumps(
            {
                "question": "my card was used overseas without my permission",
                "choices": ["CARD_FRAUD", "PAYMENT_DISPUTE"],
            }
        ).encode()
        decision = _post(server.url + "/v1/decide", body)
    finally:
        server.stop()

    evidence = {
        "url": server.url,
        "health_status": health[0],
        "decide_status": decision[0],
        "decision_payload": decision[1].get("decision"),
    }
    harness.api_report = evidence
    if health[0] != 200 or decision[0] != 200:
        return FAIL, f"health {health[0]}, decide {decision[0]}", evidence
    return PASS, f"health {health[0]}, decide {decision[0]} on {server.url}", evidence


def _check_audit(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    harness.export()
    path = os.path.join(harness.project_root, "dist", "audit_report.json")
    if not os.path.exists(path):
        return FAIL, "the exported bundle has no audit report", {"path": path}
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    evidence = {
        "path": path,
        "kind": payload.get("kind"),
        "profile": payload.get("profile"),
        "training_examples": payload.get("training_examples"),
        "encoder": (payload.get("encoder") or {}).get("name"),
        "calibration_fitted": (payload.get("calibration") or {}).get("fitted"),
    }
    if payload.get("kind") != "training_report":
        return FAIL, "the audit report is not a training report", evidence
    return PASS, f"audit report for {evidence['training_examples']} examples, encoder " \
                 f"{evidence['encoder']}", evidence


def _check_no_network(harness: _Harness, guard: OfflineGuard) -> tuple[str, str, dict[str, Any]]:
    attempts = list(guard.attempts)
    evidence = {"outbound_attempts": attempts[:10], "count": len(attempts)}
    if attempts:
        return FAIL, f"{len(attempts)} outbound connection attempt(s) were blocked", evidence
    return PASS, "zero outbound connection attempts over the whole run", evidence


def _check_three_runs(harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    from ..cli.train_cmds import train_model

    from ..cli.train_cmds import evaluate_split, export_bundle

    durations: list[float] = []
    failures: list[str] = []
    for index in range(harness.runs):
        # A reference run is train -> evaluate -> export, not a re-evaluation of
        # the same weights: three identical evaluations measure nothing.
        started = time.perf_counter()
        try:
            train_model(harness.paths, harness.config, resume_mode="never")
            evaluate_split(harness.paths, split="test", write=False)
            export_bundle(harness.paths, output=os.path.join(harness.workdir, f"run-{index + 1}"))
        except Exception as exc:  # noqa: BLE001 - a failed run is a failed check, not a crash
            failures.append(f"run {index + 1}: {exc}")
        durations.append(time.perf_counter() - started)

    harness.run_durations = durations
    total = sum(durations)
    evidence = {
        "runs": harness.runs,
        "durations_seconds": [round(value, 3) for value in durations],
        "total_seconds": round(total, 3),
        "budget_seconds": harness.max_run_seconds,
        "failures": failures,
    }
    if failures:
        return FAIL, "; ".join(failures), evidence
    if total > harness.max_run_seconds:
        return FAIL, f"{total:.1f}s exceeds the {harness.max_run_seconds:.0f}s budget", evidence
    if harness.dataset.get("synthetic"):
        return (
            PASS,
            f"{harness.runs} runs in {total:.1f}s on the synthetic dataset; the §35 reference "
            "workload (BANKING77-derived, 500/200/500) has not been run",
            evidence,
        )
    return PASS, f"{harness.runs} runs in {total:.1f}s, budget {harness.max_run_seconds:.0f}s", evidence


# -- helpers ---------------------------------------------------------------
def _few_requests(harness: _Harness) -> list[DecisionRequest]:
    harness.prepare_data()
    from ..cli.data_cmds import load_splits

    splits = load_splits(harness.paths, ("test",))
    examples = splits["test"][:8]
    choices = tuple(harness.training["labels"]) if harness.training else ()
    return [
        DecisionRequest(
            request_id=f"schema-{index}",
            question=example.question,
            choices=choices or tuple(example.labels),
        )
        for index, example in enumerate(examples)
    ]


def _json_payload(result: Any) -> dict[str, Any]:
    if result.payload is None:
        raise AssertionError(f"expected a JSON payload, got status {result.status}")
    return dict(result.payload)


def _get(url: str) -> tuple[int, dict[str, Any]]:
    import urllib.request

    with urllib.request.urlopen(url, timeout=5) as response:  # noqa: S310 - loopback only
        return response.status, json.loads(response.read() or b"{}")


def _post(url: str, body: bytes) -> tuple[int, dict[str, Any]]:
    import urllib.request

    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=5) as response:  # noqa: S310 - loopback only
        return response.status, json.loads(response.read() or b"{}")


def _write_policy_sources(workdir: str, *, limit: str) -> str:
    directory = os.path.join(workdir, "knowledge")
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "claims_policy.txt"), "w", encoding="utf-8") as handle:
        handle.write(
            f"The approval limit is {limit} for a standard claim.\n\n"
            "A policy expires after 12 months from inception.\n"
        )
    return directory


def _write_update(workdir: str, sources: str, *, limit: str) -> str:
    path = os.path.join(sources, "claims_policy.txt")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(
            f"The approval limit is {limit} for a standard claim.\n\n"
            "A policy expires after 12 months from inception.\n"
        )
    update = os.path.join(workdir, "knowledge-update.json")
    with open(update, "w", encoding="utf-8") as handle:
        json.dump({"sources": [path], "note": f"limit moved to {limit}"}, handle)
    return update


# -- the gate --------------------------------------------------------------
def run_release_checks(
    workdir: str,
    *,
    data: str | None = None,
    bundle: str | None = None,
    runs: int = 3,
    critical_class: str | None = None,
    max_minutes: float = 60.0,
    log: Callable[[str], None] | None = None,
) -> AcceptanceReport:
    """Run all 22 checks and return the report. Never raises for a failed check."""

    harness = _Harness(
        workdir,
        data=data,
        bundle=bundle,
        runs=max(1, runs),
        critical_class=critical_class,
        log=log,
        max_run_seconds=max_minutes * 60.0,
    )
    os.makedirs(harness.workdir, exist_ok=True)
    started_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    started = time.perf_counter()
    results: list[CheckResult] = []

    # Everything runs under the guard, including the checks that start a server:
    # loopback is allowed and everything else is recorded, so check 21 is a
    # measurement over the whole run rather than a claim made by one test.
    guard = OfflineGuard(allow_loopback=True)
    with guard:
        for group, check_id, title in CHECKLIST:
            check_started = time.perf_counter()
            try:
                if check_id == "no_network":
                    status, detail, evidence = _check_no_network(harness, guard)
                else:
                    status, detail, evidence = _dispatch(check_id, harness)
            except Exception as exc:  # noqa: BLE001 - one broken check must not hide the rest
                status, detail, evidence = FAIL, f"{type(exc).__name__}: {exc}", {}
            duration = time.perf_counter() - check_started
            if harness.log is not None:
                harness.say(f"[{status:7}] {check_id}: {detail}")
            results.append(
                CheckResult(
                    check_id=check_id,
                    group=group,
                    title=title,
                    status=status,
                    detail=detail,
                    evidence=evidence,
                    duration_seconds=duration,
                )
            )

    elapsed = time.perf_counter() - started
    report = AcceptanceReport(
        project=harness.project_root,
        started_at=started_at,
        duration_seconds=elapsed,
        results=results,
        environment={
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "specification": "jevkit/1.0",
        },
        dataset=harness.dataset,
        warnings=_report_warnings(harness, results),
    )
    return report


def _dispatch(check_id: str, harness: _Harness) -> tuple[str, str, dict[str, Any]]:
    checks: dict[str, Callable[[_Harness], tuple[str, str, dict[str, Any]]]] = {
        "bundle": _check_bundle,
        "clean_install": _check_clean_install,
        "diagnostics": _check_diagnostics,
        "data_imported": _check_data,
        "split_isolation": _check_split_isolation,
        "pretrained_baseline": _check_pretrained_baseline,
        "fine_tuning": _check_fine_tuning,
        "resume": _check_resume,
        "held_out": _check_held_out,
        "calibration": _check_calibration,
        "schema": _check_schema,
        "critical_class": _check_critical_class,
        "abstention": _check_abstention,
        "provenance": _check_knowledge_provenance,
        "corrections": _check_corrections,
        "sessions": _check_sessions,
        "rollback": _check_knowledge_rollback,
        "artifact_loads": _check_artifact_loads,
        "api": _check_api,
        "audit": _check_audit,
        "three_runs": _check_three_runs,
    }
    return checks[check_id](harness)


def _report_warnings(harness: _Harness, results: Sequence[CheckResult]) -> list[str]:
    warnings: list[str] = []
    if harness.dataset.get("synthetic"):
        warnings.append(
            "the dataset was generated by the harness; this run proves the pipeline works end "
            "to end and says nothing about model quality"
        )
    if any(result.check_id == "pretrained_baseline" and result.status == BLOCKED for result in results):
        warnings.append(
            "no pretrained-backbone baseline was measured: a checkpoint is pinned (JEV-030) but "
            "nothing here runs a zero-shot evaluation over it, so the §35 reference workload "
            "cannot be run yet"
        )
    abstention = next(
        (result for result in results if result.check_id == "abstention"), None
    )
    if abstention is not None:
        threshold = (abstention.evidence or {}).get("deployed_threshold")
        if threshold == 0.0:
            warnings.append(
                "the calibrated abstention threshold is 0.0: on this dataset nothing was "
                "confident enough to be wrong, so this deployment will never abstain. That is "
                "a property of the data, not a defect in the mechanism"
            )
    if harness.config.model.backbone == REFERENCE_BACKBONE:
        warnings.append(
            "the model used the reference hashing encoder, not UltraBERT; latency and quality "
            "numbers describe this pipeline, not a certified measurement"
        )
    return warnings


def render_report(report: AcceptanceReport) -> str:
    payload = report.to_dict()
    counts = payload["counts"]
    lines = [
        "# Release certification",
        "",
        f"# {counts['passed']} / {counts['total']}",
        "",
        (
            f"{counts['passed']} passed, {counts['failed']} failed, "
            f"{counts['blocked']} blocked in {report.duration_seconds:.1f}s"
        ),
        "",
    ]
    for group, title in GROUP_TITLES.items():
        group_results = [result for result in report.results if result.group == group]
        if not group_results:
            continue
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| Check | Status | Detail |")
        lines.append("| ----- | ------ | ------ |")
        for result in group_results:
            marker = {PASS: "pass", FAIL: "**FAIL**", BLOCKED: "blocked"}[result.status]
            detail = result.detail.replace("|", "/")
            lines.append(f"| {result.title} | {marker} | {detail} |")
        lines.append("")
    if report.warnings:
        lines.append("## What this run does not establish")
        lines.append("")
        lines.extend(f"- {warning}" for warning in report.warnings)
        lines.append("")
    dataset = report.dataset or {}
    lines.append(
        f"Dataset: {dataset.get('name', 'unknown')}"
        + (" (synthetic)" if dataset.get("synthetic") else "")
        + f"  |  Project: {report.project}"
    )
    return "\n".join(lines)
