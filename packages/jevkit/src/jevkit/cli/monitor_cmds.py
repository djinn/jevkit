"""``jevkit monitor drift`` - compare a live window with the validation window.

The reference window is the validation split scored through the deployed model, so
it is the same population the model was selected on. The current window is a JSONL
file of requests the operator exports from wherever decisions are being made::

    {"question": "my card was declined", "label": "PAYMENTS"}
    {"question": "unrecognised transaction", "choices": ["FRAUD", "PAYMENTS"]}

A label is optional. Without one the comparison is limited to distribution and
behaviour signals, and the report says so instead of quietly reporting accuracy as
unchanged.

The report never contains the requests themselves - only counts, distributions and
lengths - because §32 makes "customer content is not logged by default" a product
property rather than a configuration choice.
"""

from __future__ import annotations

import json
import os
from typing import Any

from jevkit_contracts.decision import DecisionRequest

from ..inference.engine import DecisionEngine
from ..monitoring import Thresholds, compare_windows, observe
from .paths import ProjectPaths
from .window import Request, WindowError, read_window

__all__ = ["DriftCommandError", "drift_report", "read_drift_thresholds", "render_drift"]

class DriftCommandError(RuntimeError):
    """The drift check cannot run; the message says what to supply."""


def _observe(engine: DecisionEngine, requests: list[Request], label_set: tuple[str, ...]) -> tuple[list[Any], int]:
    decisions: list[str | None] = []
    confidences: list[float] = []
    abstained: list[bool] = []
    lengths: list[int] = []
    truths: list[str | None] = []
    skipped = 0
    for request in requests:
        choices = request.choices or label_set
        if len(choices) < 2:
            skipped += 1
            continue
        decision_request = DecisionRequest(
            request_id=request.request_id,
            question=request.question,
            context=request.context,
            choices=tuple(choices),
        )
        response = engine.decide(decision_request)
        decisions.append(response.decision)
        confidences.append(float(response.confidence))
        abstained.append(bool(response.abstained))
        lengths.append(len(request.question) + len(request.context))
        truths.append(request.truth)
    return observe(decisions, confidences, abstained, lengths, truths), skipped


def drift_report(
    paths: ProjectPaths,
    *,
    current: str,
    reference_split: str = "validation",
    thresholds: Thresholds | None = None,
    write: bool = True,
) -> dict[str, Any]:
    if not os.path.isdir(paths.model_dir):
        raise DriftCommandError(f"no model at {paths.model_dir}; drift is measured against a deployment")

    engine = DecisionEngine.from_bundle(paths.model_dir)
    label_set = _known_labels(paths.model_dir)

    reference_path = paths.split(reference_split)
    if not os.path.exists(reference_path):
        raise DriftCommandError(
            f"no {reference_split} split at {reference_path}; run 'jevkit data split' first"
        )
    reference_rows, reference_skipped = _observe(engine, _split_requests(reference_path), label_set)
    if not reference_rows:
        raise DriftCommandError(
            f"no {reference_split} example could be scored, so there is no reference window"
        )

    try:
        current_requests = read_window(current)
    except WindowError as exc:
        raise DriftCommandError(str(exc)) from exc
    current_rows, current_skipped = _observe(engine, current_requests, label_set)
    if not current_rows:
        raise DriftCommandError("no request in the current window could be scored")

    report = compare_windows(reference_rows, current_rows, thresholds=thresholds)
    payload = report.to_dict()
    payload.update(
        {
            "model_version": engine.model_version,
            "reference_split": reference_split,
            "reference_skipped": reference_skipped,
            "current_skipped": current_skipped,
            "current_file": os.path.abspath(current),
            "encoder": engine.encoder.describe(),
            "report_path": None,
        }
    )
    if write:
        os.makedirs(paths.artifacts_dir, exist_ok=True)
        path = os.path.join(paths.artifacts_dir, "drift.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        payload["report_path"] = path
    return payload


def read_drift_thresholds(path: str | None) -> Thresholds:
    """Threshold overrides from a JSON file, named rather than positional."""

    if path is None:
        return Thresholds()
    if not os.path.exists(path):
        raise DriftCommandError(f"no thresholds file at {path}")
    with open(path, encoding="utf-8") as handle:
        try:
            payload = json.load(handle)
        except json.JSONDecodeError as exc:
            raise DriftCommandError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise DriftCommandError(f"{path} must contain a JSON object")
    known = Thresholds().to_dict()
    unknown = sorted(set(payload) - set(known))
    if unknown:
        raise DriftCommandError(
            f"unknown threshold(s) in {path}: {', '.join(unknown)}; allowed names are "
            + ", ".join(sorted(known))
        )
    values = {}
    for name, value in payload.items():
        if not isinstance(value, (int, float)) or value < 0:
            raise DriftCommandError(f"{path}: threshold {name!r} must be a non-negative number")
        values[name] = float(value)
    return Thresholds(**values)


def render_drift(payload: dict[str, Any]) -> str:
    lines = [
        f"Drift: {payload['reference_n']} reference decisions ({payload['reference_split']} split) "
        f"vs {payload['current_n']} current",
        "",
        "| Signal | Reference | Current | Shift | Threshold | Status |",
        "| ------ | --------- | ------- | ----- | --------- | ------ |",
    ]
    for signal in payload["signals"]:
        moved = "MOVED" if signal["breached"] else "within"
        lines.append(
            f"| {signal['name']} | {signal['reference']:.4f} | {signal['current']:.4f} | "
            f"{signal['shift']:+.4f} | {signal['threshold']:.4f} | {moved} |"
        )
    lines.append("")
    lines.append(f"Recommendation: {payload['recommendation'].replace('_', ' ')}")
    for signal in payload["signals"]:
        if signal["breached"] and signal.get("detail"):
            lines.append(f"  - {signal['detail']}")
    if payload.get("notes"):
        lines.append("")
        lines.extend(f"  - {note}" for note in payload["notes"])
    lines.append("")
    lines.append("No request text is stored in this report; only counts, distributions and lengths.")
    if payload.get("report_path"):
        lines.append(f"Written to {payload['report_path']}")
    return "\n".join(lines)


def _split_requests(path: str) -> list[Request]:
    from .data_cmds import require_bench  # noqa: PLC0415 - optional dependency

    io, _, _ = require_bench()
    requests: list[Request] = []
    for example in io.read_jsonl(path):
        truth = example.labels[0] if len(example.labels) == 1 else None
        requests.append(
            Request(
                request_id=example.id,
                question=example.question,
                context=example.context,
                choices=tuple(example.choices) if example.choices else None,
                truth=truth,
            )
        )
    return requests


def _known_labels(directory: str) -> tuple[str, ...]:
    path = os.path.join(directory, "decision_schema.json")
    if not os.path.exists(path):
        return ()
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    return tuple(payload.get("known_labels", ()))
