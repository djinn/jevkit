"""Probabilistic reliability metrics.

A decision engine that says 0.94 has made a claim. These metrics test the claim
rather than the label: Brier score, expected calibration error with its bin
breakdown, log loss, and threshold-independent discrimination (AUROC/AUPRC).

All of them work on plain ``Sequence[Mapping[str, float]]`` probability maps so a
local run and a remote API run are scored identically.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .quality import MetricError


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    lower: float
    upper: float
    count: int
    mean_confidence: float
    accuracy: float

    @property
    def gap(self) -> float:
        return abs(self.mean_confidence - self.accuracy)

    def to_dict(self) -> dict[str, float | int]:
        return {
            "lower": self.lower,
            "upper": self.upper,
            "count": self.count,
            "mean_confidence": self.mean_confidence,
            "accuracy": self.accuracy,
            "gap": round(self.gap, 6),
        }


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    ece: float
    max_calibration_error: float
    bins: tuple[CalibrationBin, ...]
    n: int

    def to_dict(self) -> dict[str, object]:
        return {
            "ece": self.ece,
            "max_calibration_error": self.max_calibration_error,
            "n": self.n,
            "bins": [item.to_dict() for item in self.bins],
        }


def top_label(probabilities: Mapping[str, float]) -> tuple[str, float]:
    if not probabilities:
        raise MetricError("probability map is empty")
    # ties break on the alphabetically first label so that two runs over the
    # same distribution never disagree about the answer
    label = sorted(probabilities.items(), key=lambda item: (-item[1], item[0]))[0][0]
    return label, probabilities[label]


def brier_score(
    probabilities: Sequence[Mapping[str, float]],
    y_true: Sequence[str],
    labels: Sequence[str] | None = None,
) -> float:
    """Mean squared error between predicted and one-hot distributions."""

    _check(probabilities, y_true)
    label_set = tuple(labels) if labels is not None else _label_union(probabilities, y_true)
    total = 0.0
    for distribution, truth in zip(probabilities, y_true, strict=True):
        if truth not in label_set:
            raise MetricError(f"gold label {truth!r} is not in the label set")
        total += sum(
            (distribution.get(label, 0.0) - (1.0 if label == truth else 0.0)) ** 2
            for label in label_set
        )
    return round(total / len(y_true), 6)


def log_loss(
    probabilities: Sequence[Mapping[str, float]],
    y_true: Sequence[str],
    *,
    epsilon: float = 1e-12,
) -> float:
    _check(probabilities, y_true)
    total = 0.0
    for distribution, truth in zip(probabilities, y_true, strict=True):
        probability = distribution.get(truth, 0.0)
        total -= math.log(max(probability, epsilon))
    return round(total / len(y_true), 6)


def calibration_report(
    probabilities: Sequence[Mapping[str, float]],
    y_true: Sequence[str],
    *,
    bins: int = 15,
) -> CalibrationReport:
    """Expected calibration error over equal-width confidence bins."""

    _check(probabilities, y_true)
    if bins < 1:
        raise MetricError("bins must be >= 1")
    if not probabilities:
        raise MetricError("calibration is undefined for an empty set")

    members: list[list[tuple[float, int]]] = [[] for _ in range(bins)]
    for distribution, truth in zip(probabilities, y_true, strict=True):
        label, confidence = top_label(distribution)
        index = min(int(confidence * bins), bins - 1)
        members[index].append((confidence, 1 if label == truth else 0))

    entries: list[CalibrationBin] = []
    ece = 0.0
    max_error = 0.0
    total = len(probabilities)
    for index, bucket in enumerate(members):
        lower, upper = index / bins, (index + 1) / bins
        if not bucket:
            entries.append(CalibrationBin(lower, upper, 0, 0.0, 0.0))
            continue
        mean_confidence = sum(confidence for confidence, _ in bucket) / len(bucket)
        hit_rate = sum(correct for _, correct in bucket) / len(bucket)
        # Accumulate from the unrounded bucket statistics. The reported bin
        # carries six decimals for reading; weighting those rounded values would
        # make ECE disagree with an identical implementation by a last digit.
        gap = abs(mean_confidence - hit_rate)
        entries.append(
            CalibrationBin(
                lower=round(lower, 6),
                upper=round(upper, 6),
                count=len(bucket),
                mean_confidence=round(mean_confidence, 6),
                accuracy=round(hit_rate, 6),
            )
        )
        ece += (len(bucket) / total) * gap
        max_error = max(max_error, gap)

    return CalibrationReport(
        ece=round(ece, 6),
        max_calibration_error=round(max_error, 6),
        bins=tuple(entries),
        n=total,
    )


def expected_calibration_error(
    probabilities: Sequence[Mapping[str, float]], y_true: Sequence[str], *, bins: int = 15
) -> float:
    return calibration_report(probabilities, y_true, bins=bins).ece


def auroc(y_true_binary: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the ROC curve with average ranks for ties.

    Computed from ranks rather than by sweeping thresholds so that a suite of
    5,000 examples stays linear-logarithmic instead of quadratic.
    """

    _check(scores, y_true_binary)
    positives = sum(1 for label in y_true_binary if label == 1)
    negatives = len(y_true_binary) - positives
    if positives == 0 or negatives == 0:
        raise MetricError("AUROC needs at least one positive and one negative example")
    ranks = _average_ranks(scores)
    positive_rank_sum = sum(rank for rank, label in zip(ranks, y_true_binary, strict=True) if label == 1)
    statistic = positive_rank_sum - positives * (positives + 1) / 2
    return round(statistic / (positives * negatives), 6)


def auprc(y_true_binary: Sequence[int], scores: Sequence[float]) -> float:
    """Average precision (area under the precision-recall curve)."""

    _check(scores, y_true_binary)
    positives = sum(1 for label in y_true_binary if label == 1)
    if positives == 0:
        raise MetricError("AUPRC needs at least one positive example")
    order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    true_positives = 0
    false_positives = 0
    previous_recall = 0.0
    area = 0.0
    for position, index in enumerate(order, start=1):
        if y_true_binary[index] == 1:
            true_positives += 1
        else:
            false_positives += 1
        if y_true_binary[index] == 1:
            recall = true_positives / positives
            precision = true_positives / position
            area += (recall - previous_recall) * precision
            previous_recall = recall
    return round(area, 6)


def multiclass_auroc_ovr(
    probabilities: Sequence[Mapping[str, float]],
    y_true: Sequence[str],
    labels: Sequence[str] | None = None,
) -> dict[str, float]:
    """One-vs-rest AUROC per label, skipping labels with a single class present."""

    _check(probabilities, y_true)
    out: dict[str, float] = {}
    for label in labels or _label_union(probabilities, y_true):
        binary = [1 if truth == label else 0 for truth in y_true]
        if not any(binary) or all(binary):
            continue
        out[label] = auroc(binary, [distribution.get(label, 0.0) for distribution in probabilities])
    return out


def selective_risk(
    probabilities: Sequence[Mapping[str, float]],
    y_true: Sequence[str],
    *,
    threshold: float = 0.0,
) -> tuple[float, float]:
    """Return ``(coverage, risk)`` for a confidence threshold.

    Coverage is the fraction of inputs answered; risk is the error rate among
    those answers. Reporting only one of the two lets a model abstain its way to
    a flattering accuracy.
    """

    _check(probabilities, y_true)
    if not probabilities:
        raise MetricError("selective risk is undefined for an empty set")
    answered = 0
    errors = 0
    for distribution, truth in zip(probabilities, y_true, strict=True):
        label, confidence = top_label(distribution)
        if confidence < threshold:
            continue
        answered += 1
        errors += 0 if label == truth else 1
    coverage = answered / len(probabilities)
    risk = errors / answered if answered else 0.0
    return round(coverage, 6), round(risk, 6)


def selective_risk_curve(
    probabilities: Sequence[Mapping[str, float]],
    y_true: Sequence[str],
    thresholds: Sequence[float] = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99),
) -> list[dict[str, float]]:
    curve: list[dict[str, float]] = []
    for threshold in thresholds:
        coverage, risk = selective_risk(probabilities, y_true, threshold=threshold)
        curve.append({"threshold": threshold, "coverage": coverage, "selective_risk": risk})
    return curve


def _average_ranks(scores: Sequence[float]) -> list[float]:
    order = sorted(range(len(scores)), key=lambda index: scores[index])
    ranks = [0.0] * len(scores)
    position = 0
    while position < len(order):
        end = position
        while end + 1 < len(order) and scores[order[end + 1]] == scores[order[position]]:
            end += 1
        average = (position + end) / 2 + 1
        for index in range(position, end + 1):
            ranks[order[index]] = average
        position = end + 1
    return ranks


def _label_union(
    probabilities: Sequence[Mapping[str, float]], y_true: Sequence[str]
) -> tuple[str, ...]:
    labels: dict[str, None] = {}
    for distribution in probabilities:
        for label in distribution:
            labels.setdefault(label, None)
    for truth in y_true:
        labels.setdefault(truth, None)
    return tuple(sorted(labels))


def _check(left: Sequence[object], right: Sequence[object]) -> None:
    if len(left) != len(right):
        raise MetricError(f"inputs have different lengths: {len(left)} and {len(right)}")


__all__ = [
    "CalibrationBin",
    "CalibrationReport",
    "auprc",
    "auroc",
    "brier_score",
    "calibration_report",
    "expected_calibration_error",
    "log_loss",
    "multiclass_auroc_ovr",
    "selective_risk",
    "selective_risk_curve",
    "top_label",
]
