"""Reporting on the decisions a Kit model actually produced.

This is deliberately not :mod:`jevkit_bench.metrics`. Jevkit Bench is an independent
product that scores *any* model through an adapter; this module scores the
responses a Kit deployment emitted, including the parts Bench deliberately does
not model - abstentions, reason codes and per-request latency.

The one thing this module refuses to do is hide abstentions. An abstention is
not "a wrong answer we will not count": the headline accuracy includes abstained
requests as incorrect, and ``selective_accuracy`` is reported separately over
answered requests only. Reporting one number without the other is how a system
that answers 40% of traffic ends up looking accurate.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from jevkit_contracts.response import DecisionResponse

from .calibration.metrics import brier, expected_calibration_error

__all__ = ["EvaluationReport", "evaluate_responses", "percentile"]


def percentile(values: Sequence[float], fraction: float) -> float | None:
    """Linear-interpolated percentile over a small sample."""

    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be in [0, 1]")
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    n: int
    answered: int
    abstained: int
    coverage: float
    accuracy: float
    selective_accuracy: float
    selective_risk: float
    macro_f1: float
    ece: float
    brier: float
    per_class: Mapping[str, Mapping[str, float]]
    confusion: Mapping[str, Mapping[str, int]]
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    latency_p99_ms: float | None
    reason_codes: Mapping[str, int]
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "answered": self.answered,
            "abstained": self.abstained,
            "coverage": round(self.coverage, 6),
            "accuracy": round(self.accuracy, 6),
            "selective_accuracy": round(self.selective_accuracy, 6),
            "selective_risk": round(self.selective_risk, 6),
            "macro_f1": round(self.macro_f1, 6),
            "ece": round(self.ece, 6),
            "brier": round(self.brier, 6),
            "per_class": {label: dict(values) for label, values in self.per_class.items()},
            "confusion": {label: dict(row) for label, row in self.confusion.items()},
            "latency_p50_ms": _round(self.latency_p50_ms),
            "latency_p95_ms": _round(self.latency_p95_ms),
            "latency_p99_ms": _round(self.latency_p99_ms),
            "reason_codes": dict(self.reason_codes),
            "notes": list(self.notes),
        }


def _round(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(value, digits)


def evaluate_responses(
    truths: Sequence[str],
    responses: Sequence[DecisionResponse],
) -> EvaluationReport:
    """Score responses against ground truth.

    ``truths`` is one label per response. Abstentions are treated as incorrect in
    ``accuracy`` and excluded from ``selective_accuracy``, ``macro_f1``,
    ``per_class``, ``confusion``, ``ece`` and ``brier`` - each of those numbers
    says which population it covers in its name or in ``notes``.
    """

    if len(truths) != len(responses):
        raise ValueError("truths and responses have different lengths")
    if not truths:
        raise ValueError("cannot evaluate zero responses")

    answered: list[tuple[str, DecisionResponse]] = [
        (truth, response)
        for truth, response in zip(truths, responses, strict=True)
        if response.decision is not None
    ]
    correct_all = sum(
        1
        for truth, response in zip(truths, responses, strict=True)
        if response.decision is not None and response.decision == truth
    )
    answered_correct = sum(1 for truth, response in answered if response.decision == truth)
    coverage = len(answered) / len(responses)
    selective_accuracy = answered_correct / len(answered) if answered else 0.0

    labels = sorted({truth for truth, _ in answered} | {response.decision for _, response in answered})
    per_class: dict[str, dict[str, float]] = {}
    confusion: dict[str, dict[str, int]] = {label: {} for label in labels}
    for truth, response in answered:
        predicted = str(response.decision)
        confusion.setdefault(truth, {}).setdefault(predicted, 0)
        confusion[truth][predicted] += 1
    for label in labels:
        true_positive = confusion.get(label, {}).get(label, 0)
        predicted = sum(
            row.get(label, 0) for row in confusion.values()
        )
        actual = sum(confusion.get(label, {}).values())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": float(actual),
        }

    confidences = [response.confidence for _, response in answered]
    hits = [response.decision == truth for truth, response in answered]

    reason_counts: Counter[str] = Counter()
    for response in responses:
        for code in response.reason_codes:
            reason_counts[code] += 1

    latencies = [
        float(response.latency_ms) for response in responses if response.latency_ms is not None
    ]

    notes: list[str] = []
    if len(answered) < len(responses):
        notes.append(
            f"{len(responses) - len(answered)} of {len(responses)} responses abstained; "
            "accuracy counts them as incorrect, selective_accuracy does not"
        )
    if len(answered) < 2:
        notes.append("too few answered requests for a meaningful calibration estimate")
    if latencies and len(latencies) < len(responses):
        notes.append("latency percentiles cover only responses that reported a latency")

    return EvaluationReport(
        n=len(responses),
        answered=len(answered),
        abstained=len(responses) - len(answered),
        coverage=coverage,
        accuracy=correct_all / len(responses),
        selective_accuracy=selective_accuracy,
        selective_risk=1.0 - selective_accuracy if answered else 0.0,
        macro_f1=(sum(values["f1"] for values in per_class.values()) / len(per_class))
        if per_class
        else 0.0,
        ece=expected_calibration_error(confidences, hits) if answered else 0.0,
        brier=brier(confidences, hits) if answered else 0.0,
        per_class=per_class,
        confusion=confusion,
        latency_p50_ms=percentile(latencies, 0.5),
        latency_p95_ms=percentile(latencies, 0.95),
        latency_p99_ms=percentile(latencies, 0.99),
        reason_codes=dict(sorted(reason_counts.items())),
        notes=tuple(notes),
    )
