"""Temperature scaling.

A softmax over a linear score is usually over-confident: nothing in the linear
model constrains the scale of its outputs, and the release threshold in
SPECS.md §37 is ECE <= 0.05. Temperature scaling is the smallest fix that works -
one parameter, fitted on held-out data, monotone, so it cannot change which label
wins, only how confident the engine claims to be.

Fitted on validation data only. Fitting on the test split is the classic way to
publish a calibrated-looking number that does not survive deployment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..decision_head.model import DecisionHead, sigmoid, softmax
from ..training.dataset import EncodedExample
from .metrics import accuracy, brier, expected_calibration_error, nll

MIN_TEMPERATURE = 0.05
MAX_TEMPERATURE = 20.0


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    temperature: float
    fitted: bool
    n: int
    accuracy: float
    nll_before: float | None
    nll_after: float | None
    ece_before: float | None
    ece_after: float | None
    brier_before: float | None
    brier_after: float | None
    method: str = "temperature"

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "temperature": round(self.temperature, 6),
            "fitted": self.fitted,
            "n": self.n,
            "accuracy": round(self.accuracy, 6),
            "nll_before": _round(self.nll_before),
            "nll_after": _round(self.nll_after),
            "ece_before": _round(self.ece_before),
            "ece_after": _round(self.ece_after),
            "brier_before": _round(self.brier_before),
            "brier_after": _round(self.brier_after),
        }


def fit_temperature(
    head: DecisionHead, examples: list[EncodedExample], *, iterations: int = 64
) -> CalibrationResult:
    """Fit one temperature by golden-section search on validation NLL.

    The search is over ``log(temperature)`` so the step size is scale-free: the
    difference between 0.2 and 0.25 matters as much as between 4 and 5, and a
    linear search would spend all its resolution at the top of the range.
    """

    if not examples:
        raise ValueError("temperature fitting needs at least one validation example")

    raw_scores = [head.scores(example.candidates) for example in examples]

    def loss(log_temperature: float) -> float:
        return _summary(raw_scores, examples, head.mode, math.exp(log_temperature))["nll"]

    best = math.exp(
        _golden_section(loss, math.log(MIN_TEMPERATURE), math.log(MAX_TEMPERATURE), iterations)
    )
    temperature = round(best, 6)
    before = _summary(raw_scores, examples, head.mode, 1.0)
    after = _summary(raw_scores, examples, head.mode, temperature)

    return CalibrationResult(
        temperature=temperature,
        fitted=True,
        n=len(examples),
        accuracy=after["accuracy"],
        nll_before=before["nll"],
        nll_after=after["nll"],
        ece_before=before["ece"],
        ece_after=after["ece"],
        brier_before=before["brier"],
        brier_after=after["brier"],
    )


def unfitted_result(head: DecisionHead, examples: list[EncodedExample]) -> CalibrationResult:
    """What confidence looked like before fitting: reported, never hidden."""

    if not examples:
        raise ValueError("evaluation needs at least one example")
    raw_scores = [head.scores(example.candidates) for example in examples]
    summary = _summary(raw_scores, examples, head.mode, 1.0)
    return CalibrationResult(
        temperature=1.0,
        fitted=False,
        n=len(examples),
        accuracy=summary["accuracy"],
        nll_before=summary["nll"],
        nll_after=None,
        ece_before=summary["ece"],
        ece_after=None,
        brier_before=summary["brier"],
        brier_after=None,
    )


def _summary(
    raw_scores: list[list[float]],
    examples: list[EncodedExample],
    mode: str,
    temperature: float,
) -> dict[str, float]:
    confidences: list[float] = []
    correct: list[bool] = []
    likelihoods: list[float] = []

    for scores, example in zip(raw_scores, examples, strict=True):
        if len(scores) != len(example.labels):
            raise ValueError(
                f"example {example.example_id!r}: {len(scores)} scores for "
                f"{len(example.labels)} candidates"
            )
        if mode == "multi_label":
            probabilities = [sigmoid(score / temperature) for score in scores]
            hits = [
                (probability >= 0.5) == (label in example.targets)
                for probability, label in zip(probabilities, example.labels, strict=True)
            ]
            correct.append(all(hits))
            confidences.append(max(probabilities))
            likelihoods.append(_binary_cross_entropy(probabilities, example))
        else:
            probabilities = softmax(scores, temperature=temperature)
            best = _argmax(probabilities)
            correct.append(example.labels[best] == example.target)
            confidences.append(probabilities[best])
            likelihoods.append(probabilities[best])

    return {
        "accuracy": round(accuracy(correct), 6),
        "nll": round(nll(likelihoods), 6),
        "ece": expected_calibration_error(confidences, correct),
        "brier": brier(confidences, correct),
    }


def _binary_cross_entropy(probabilities: list[float], example: EncodedExample) -> float:
    total = 0.0
    for probability, label in zip(probabilities, example.labels, strict=True):
        target = 1.0 if label in example.targets else 0.0
        total -= target * math.log(max(probability, 1e-12)) + (1 - target) * math.log(
            max(1 - probability, 1e-12)
        )
    return total / len(probabilities)


def _argmax(values: list[float]) -> int:
    best = 0
    for index in range(1, len(values)):
        if values[index] > values[best]:
            best = index
    return best


def _golden_section(loss, low: float, high: float, iterations: int = 64) -> float:
    inv_phi = (math.sqrt(5) - 1) / 2
    left, right = low, high
    c = right - inv_phi * (right - left)
    d = left + inv_phi * (right - left)
    for _ in range(iterations):
        if loss(c) < loss(d):
            right = d
        else:
            left = c
        c = right - inv_phi * (right - left)
        d = left + inv_phi * (right - left)
    return (left + right) / 2


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


__all__ = [
    "CalibrationResult",
    "MAX_TEMPERATURE",
    "MIN_TEMPERATURE",
    "fit_temperature",
    "unfitted_result",
]
