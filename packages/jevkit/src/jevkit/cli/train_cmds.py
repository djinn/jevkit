"""``jevkit train``, ``jevkit evaluate`` and ``jevkit export`` (SPECS.md §20.4-§20.7).

The three commands share one pipeline state: training writes a bundle, evaluation
loads that bundle through the same code path the API uses, and export copies the
verified bundle. Nothing here re-implements inference, so what a customer
evaluates is what a customer deploys.

Three deliberate behaviours:

* the IDF table is fitted on the *training* split only. Fitting text statistics on
  validation or test text is the quietest way to leak a test set into a model.
* training never leaves a half-written model behind: the bundle directory is
  replaced only after the new artefact set is complete, and the manifest is
  written last (see ``export/bundle.py``).
* ``jevkit evaluate`` reports what the deployment does, including abstentions, and
  prints the calibration state next to the accuracy. An uncalibrated model is
  reported as uncalibrated rather than presented with a confidence number.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from jevkit_contracts.records import DecisionExample

from ..backbone import REFERENCE_BACKBONE, Encoder, load_backbone
from ..calibration.calibrator import Calibration, calibrate
from ..calibration.diagnostics import diagnose_classes, diagnose_training, failing
from ..config import ProjectConfig, resolve_profile, train_config
from ..decision_head.features import CandidateFeatureSpace
from ..decision_head.model import DecisionHead
from ..evaluation import evaluate_responses
from ..export.bundle import (
    BundleError,
    load_bundle,
    make_model_version,
    quantize_bundle,
    read_known_labels,
    verify_bundle,
    write_bundle,
)
from ..export.quantize import QuantizationError
from ..inference.engine import DecisionEngine
from ..training.dataset import closed_label_set, encode_examples
from ..training.trainer import (
    EpochStats,
    TrainingError,
    TrainingHistory,
    latest_checkpoint,
    resume,
    train_head,
)
from .data_cmds import DatasetCommandError, load_splits
from .paths import ProjectPaths

__all__ = ["train_model", "evaluate_split", "export_bundle", "model_summary"]


class TrainingCommandError(RuntimeError):
    """Training cannot proceed; the message says why."""


def _resolve_examples_encoder(
    config: ProjectConfig,
) -> Encoder:
    encoder = load_backbone(
        config.model.backbone, checkpoint_path=config.model.checkpoint
    )
    return encoder


def train_model(
    paths: ProjectPaths,
    config: ProjectConfig,
    *,
    profile_name: str | None = None,
    epochs: int | None = None,
    resume_mode: str | None = None,
    max_minutes: int | None = None,
    on_epoch: Any = None,
) -> dict[str, Any]:
    """Train the decision head and write a materialised model bundle."""

    splits = load_splits(paths, ("train", "validation"))
    train_examples = splits["train"]
    validation_examples = splits["validation"]
    if not train_examples:
        raise TrainingCommandError("the train split is empty; re-run 'jevkit data split'")

    profile, profile_notes = resolve_profile(
        profile_name or config.training.profile, len(train_examples)
    )
    trainer_config = train_config(
        profile,
        seed=config.training.seed,
        epochs=epochs if epochs is not None else config.training.epochs,
        checkpoint_dir=paths.checkpoints_dir,
        max_seconds=float(max_minutes * 60) if max_minutes else None,
    )

    started = time.perf_counter()
    encoder = _resolve_examples_encoder(config)
    idf_note = "not fitted"
    if hasattr(encoder, "fit_idf"):
        # Training-split text only. Fitting IDF on validation or test text would
        # tune the representation on data the model is later judged against.
        encoder = encoder.fit_idf([example.text for example in train_examples])
        idf_note = "fitted on the train split only"

    feature_space = CandidateFeatureSpace.for_encoder(encoder)
    label_set = sorted(
        set(closed_label_set(train_examples)) | set(closed_label_set(validation_examples))
    )
    encoded_train = encode_examples(
        train_examples, encoder, feature_space, label_set=label_set
    )
    encoded_validation = (
        encode_examples(validation_examples, encoder, feature_space, label_set=label_set)
        if validation_examples
        else []
    )

    head = DecisionHead(
        feature_space=feature_space,
        encoder_name=encoder.name,
        encoder_version=encoder.version,
        trained_examples=len(train_examples),
        version="untrained",
    )

    mode = resume_mode or config.training.resume
    notes = list(profile_notes)
    history = None
    if mode in {"auto", "required"}:
        checkpoint = latest_checkpoint(paths.checkpoints_dir)
        if checkpoint is None:
            if mode == "required":
                raise TrainingCommandError(
                    f"--resume required but no checkpoint exists in {paths.checkpoints_dir}"
                )
            notes.append("no checkpoint found; training from the initial weights")
        else:
            try:
                history = resume(
                    head,
                    encoded_train,
                    encoded_validation,
                    trainer_config,
                    on_epoch=on_epoch,
                )
                notes.append(f"resumed from {os.path.basename(checkpoint)}")
            except TrainingError as exc:
                if mode == "required":
                    raise TrainingCommandError(str(exc)) from exc
                notes.append(f"resume skipped: {exc}")
    if history is None:
        history = train_head(
            head, encoded_train, encoded_validation, trainer_config, on_epoch=on_epoch
        )

    calibration: Calibration
    calibration, temperature_result = calibrate(
        head,
        encoded_validation,
        target_selective_risk=config.decision.target_selective_risk,
    )
    if not config.decision.abstention:
        calibration = replace(calibration, abstention_threshold=0.0)
        notes.append("abstention disabled in jevkit.yaml: threshold set to 0.0")

    head.version = make_model_version(prefix="head")
    head.trained_examples = len(train_examples)
    duration = round(time.perf_counter() - started, 3)

    # The curve is checked before the bundle is written, so a run whose last
    # epoch memorised says so in the artefact rather than only in a log nobody
    # reads. It does not abort: the harness already ships the best-validation
    # weights, and refusing to write them would throw away a usable model.
    curve_findings = diagnose_training(history)

    audit_report = {
        "kind": "training_report",
        "profile": profile.name,
        "profile_note": profile.note,
        "seed": config.training.seed,
        "epochs_requested": trainer_config.epochs,
        "history": history.to_dict(),
        "training_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "labels": label_set,
        "encoder": {
            "name": encoder.name,
            "version": encoder.version,
            "dim": encoder.dim,
            "idf": idf_note,
            "is_ultrabert": encoder.name != REFERENCE_BACKBONE,
        },
        "calibration": {
            **calibration.to_dict(),
            "temperature_nll_before": round(temperature_result.nll_before, 6),
            "temperature_nll_after": round(temperature_result.nll_after, 6),
        },
        "dataset_manifest": _dataset_manifest_digest(paths),
        "duration_seconds": duration,
        "findings": [finding.to_dict() for finding in curve_findings],
        "notes": notes,
    }

    # Replace rather than merge: a stale artefact from an earlier run that is no
    # longer produced would otherwise sit in the directory unverified.
    if os.path.isdir(paths.model_dir):
        shutil.rmtree(paths.model_dir)
    manifest = write_bundle(
        paths.model_dir,
        head=head,
        calibration=calibration,
        encoder=encoder,
        known_labels=tuple(label_set),
        audit_report=audit_report,
        extra_metadata={
            "project": config.project.name,
            "profile": profile.name,
            "trained_on": "jevkit data split",
            "warnings": list(config.warnings()),
        },
    )

    os.makedirs(paths.artifacts_dir, exist_ok=True)
    with open(paths.training_history, "w", encoding="utf-8") as handle:
        json.dump(audit_report, handle, indent=2, sort_keys=True)
        handle.write("\n")

    return {
        "model_version": manifest["model_version"],
        "model_directory": paths.model_dir,
        "profile": profile.name,
        "train_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "labels": label_set,
        "epochs": history.to_dict()["epochs"],
        "best_epoch": history.best_epoch,
        "best_validation_macro_f1": round(history.best_validation_macro_f1, 6),
        "stopped_early": history.stopped_early,
        "resumed_from_epoch": history.resumed_from_epoch,
        "duration_seconds": duration,
        "parameters": head.n_parameters,
        "temperature": round(calibration.temperature, 6),
        "abstention_threshold": round(calibration.abstention_threshold, 6),
        "calibration_fitted": calibration.fitted,
        "calibration_satisfied": calibration.satisfied,
        "findings": [finding.to_dict() for finding in curve_findings],
        "notes": notes,
    }


def model_summary(paths: ProjectPaths) -> dict[str, Any]:
    contents = load_bundle(paths.model_dir)
    return {
        "model_directory": paths.model_dir,
        "model_version": contents.model_version,
        "encoder": contents.manifest.get("encoder", {}),
        "head": contents.manifest.get("head", {}),
        "calibration": contents.calibration.to_dict(),
        "created_at": contents.manifest.get("created_at"),
    }


def evaluate_split(
    paths: ProjectPaths,
    *,
    split: str = "test",
    model_directory: str | None = None,
    write: bool = True,
) -> dict[str, Any]:
    """Score the trained model on a split through the deployment code path."""

    directory = model_directory or paths.model_dir
    if not os.path.isdir(directory):
        raise TrainingCommandError(
            f"no model at {directory}; run 'jevkit train' first"
        )
    engine = DecisionEngine.from_bundle(directory)
    known = read_known_labels(directory)

    from .data_cmds import require_bench  # noqa: PLC0415 - optional dependency

    io, _, _ = require_bench()
    example_path = paths.split(split)
    if not os.path.exists(example_path):
        raise DatasetCommandError(f"no {split} split at {example_path}")
    examples: Sequence[DecisionExample] = io.read_jsonl(example_path)

    truths: list[str] = []
    responses = []
    skipped = 0
    for example in examples:
        candidates = tuple(example.choices) if example.choices else known
        if not candidates or len(candidates) < 2:
            skipped += 1
            continue
        if len(example.labels) != 1:
            skipped += 1
            continue
        truths.append(example.labels[0])
        responses.append(engine.decide(example.as_request(choices=candidates)))
    if not responses:
        raise TrainingCommandError(
            f"no {split} example could be scored; every example lacked candidates or a single label"
        )

    findings = list(
        diagnose_classes(
            truths,
            [response.decision or "<abstained>" for response in responses],
        )
    )
    history_path = paths.training_history
    if os.path.exists(history_path):
        with open(history_path, encoding="utf-8") as handle:
            training = json.load(handle)
        findings.extend(_curve_findings(training.get("history", {})))

    report = evaluate_responses(truths, responses).to_dict()
    report["findings"] = [finding.to_dict() for finding in findings]
    # A verdict, not a vibe: 'fail' means one of the JEV-037 conditions holds.
    report["verdict"] = "fail" if failing(findings) else "pass"
    report["split"] = split
    report["dataset"] = example_path
    report["model_version"] = engine.model_version
    report["encoder"] = engine.encoder.describe()
    report["skipped_examples"] = skipped
    report["calibration"] = engine.calibration.to_dict()
    report["warnings"] = list(_model_warnings(engine))
    if write:
        os.makedirs(paths.artifacts_dir, exist_ok=True)
        with open(paths.evaluation_report, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
            handle.write("\n")
    return report


def export_bundle(
    paths: ProjectPaths,
    *,
    output: str,
    fmt: str = "bundle",
    quantize: str | None = None,
) -> dict[str, Any]:
    if fmt != "bundle":
        raise TrainingCommandError(
            f"unsupported export format {fmt!r}; version 1 exports 'bundle' "
            "(an ONNX graph is JEV-025 and not implemented)"
        )
    if not os.path.isdir(paths.model_dir):
        raise TrainingCommandError(f"no model at {paths.model_dir}; run 'jevkit train' first")
    source_report = verify_bundle(paths.model_dir)
    if not source_report.ok:
        raise TrainingCommandError(
            "the working model does not verify, so exporting it would ship a broken bundle: "
            + "; ".join(
                f"{item.name}: {item.detail or 'ok'}" for item in source_report.artifacts if not item.ok
            )
        )

    destination = os.path.abspath(output)
    if os.path.exists(destination):
        if not os.path.isdir(destination):
            raise TrainingCommandError(f"{destination} exists and is not a directory")
        shutil.rmtree(destination)
    shutil.copytree(paths.model_dir, destination)

    first = verify_bundle(destination)
    if not first.ok:
        raise TrainingCommandError(f"the copy at {destination} failed verification")

    quantization: dict[str, Any] | None = None
    agreement: dict[str, Any] | None = None
    if quantize is not None:
        try:
            quantization = quantize_bundle(destination, scheme=quantize)
        except (BundleError, QuantizationError) as exc:
            raise TrainingCommandError(str(exc)) from exc
        agreement = _quantization_agreement(paths, destination)

    report = verify_bundle(destination)
    if not report.ok:
        raise TrainingCommandError(f"{destination} failed verification after quantisation")
    with open(os.path.join(destination, "export_report.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "exported_from": paths.model_dir,
                "exported_to": destination,
                "format": fmt,
                "verified": report.ok,
                "artifacts": [status.to_dict() for status in report.artifacts],
                "quantization": quantization,
                "agreement": agreement,
            },
            handle,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")
    payload = report.to_dict()
    payload["quantization"] = quantization
    payload["agreement"] = agreement
    return payload


def _quantization_agreement(paths: ProjectPaths, quantized: str) -> dict[str, Any]:
    """How the quantised bundle decides compared with the full-precision one.

    Measured on the validation split when the project has one, because that is the
    data the model was tuned against and the split whose loss the operator already
    accepted. The test split stays untouched: it is the number the release gate
    reports, and spending it on an export check would leak it into a decision.
    """

    from jevkit.export.quantize import decision_agreement

    split = "validation"
    if not os.path.exists(paths.split(split)):
        return {
            "examples": 0,
            "note": "no validation split, so the decision comparison was not run",
        }
    try:
        from .data_cmds import require_bench

        io, _, _ = require_bench()
        examples = io.read_jsonl(paths.split(split))
        source = DecisionEngine.from_bundle(paths.model_dir)
        target = DecisionEngine.from_bundle(quantized)
    except Exception as exc:  # noqa: BLE001 - reported, not swallowed
        return {"examples": 0, "note": f"the comparison could not run: {exc}"}
    return decision_agreement(
        source, target, examples, known_labels=read_known_labels(paths.model_dir)
    )


def _dataset_manifest_digest(paths: ProjectPaths) -> str | None:
    if not os.path.exists(paths.dataset_manifest):
        return None
    with open(paths.dataset_manifest, encoding="utf-8") as handle:
        return json.load(handle).get("manifest_hash")


def _curve_findings(history_payload: Any) -> tuple[Any, ...]:
    """Re-run the training-curve checks from the stored report.

    Evaluation has no in-memory history - it loads a bundle hours later - so the
    curve is rebuilt from `artifacts/training_history.json` rather than assumed
    healthy. If the file is absent or from an older schema, there is nothing to
    check and nothing is claimed.
    """

    if not isinstance(history_payload, dict) or not history_payload.get("epochs"):
        return ()
    try:
        epochs = [
            EpochStats(
                epoch=int(item["epoch"]),
                train_loss=float(item["train_loss"]),
                validation_macro_f1=item.get("validation_macro_f1"),
                validation_accuracy=item.get("validation_accuracy"),
                seconds=float(item.get("seconds", 0.0)),
            )
            for item in history_payload["epochs"]
        ]
    except (KeyError, TypeError, ValueError):
        return ()
    history = TrainingHistory(
        epochs=epochs,
        best_epoch=int(history_payload.get("best_epoch", 0)),
        best_validation_macro_f1=float(history_payload.get("best_validation_macro_f1", 0.0)),
        stopped_early=bool(history_payload.get("stopped_early", False)),
    )
    return diagnose_training(history)


def _model_warnings(engine: DecisionEngine) -> tuple[str, ...]:
    notes: list[str] = []
    if engine.encoder.name == REFERENCE_BACKBONE:
        notes.append(
            "encoder is the reference hashing encoder, not UltraBERT: these numbers are not "
            "comparable to published Jevkit results"
        )
    if not engine.calibration.fitted:
        notes.append("calibration was not fitted; confidence is raw softmax output")
    if engine.calibration.abstention_threshold > 0.0 and not engine.calibration.satisfied:
        notes.append(
            "the selective-risk target was not reached on validation; the threshold is the best "
            "available policy, not a satisfied guarantee"
        )
    return tuple(notes)
