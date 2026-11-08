"""Decision-quality metrics (SPECS.md §9.1).

Written against the plain data structures the contracts already use - a list of
gold labels, a list of predicted labels, an optional list of probability maps -
so a metric can be computed for a JEV Kit run and a third-party API run in
exactly the same way.

Every metric returns a rounded float and every aggregate carries its per-class
breakdown. A single number that hides which class collapsed is not a benchmark
result, it is a press release.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field


class MetricError(ValueError):
    """Raised when inputs make a metric undefined rather than silently returning 0."""


@dataclass(frozen=True, slots=True)
class ClassMetrics:
    label: str
    support: int
    predicted: int
    true_positive: int
    false_positive: int
    false_negative: int
    precision: float
    recall: float
    f1: float

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "label": self.label,
            "support": self.support,
            "predicted": self.predicted,
            "true_positive": self.true_positive,
            "false_positive": self.false_positive,
            "false_negative": self.false_negative,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    n: int
    accuracy: float
    macro_f1: float
    micro_f1: float
    weighted_f1: float
    macro_precision: float
    macro_recall: float
    per_class: Mapping[str, ClassMetrics]
    labels: tuple[str, ...]
    confusion: Mapping[str, Mapping[str, int]]
    critical_recall: Mapping[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "n": self.n,
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "micro_f1": self.micro_f1,
            "weighted_f1": self.weighted_f1,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "per_class": {label: metrics.to_dict() for label, metrics in self.per_class.items()},
            "confusion": {label: dict(row) for label, row in self.confusion.items()},
            "critical_recall": dict(self.critical_recall),
        }


def confusion_matrix(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] | None = None
) -> tuple[tuple[str, ...], tuple[tuple[int, ...], ...]]:
    _check_lengths(y_true, y_pred)
    order = tuple(labels) if labels is not None else tuple(sorted(set(y_true) | set(y_pred)))
    index = {label: position for position, label in enumerate(order)}
    matrix = [[0] * len(order) for _ in order]
    for truth, prediction in zip(y_true, y_pred, strict=True):
        if truth not in index:
            raise MetricError(f"gold label {truth!r} is not in the label set")
        if prediction not in index:
            raise MetricError(f"predicted label {prediction!r} is not in the label set")
        matrix[index[truth]][index[prediction]] += 1
    return order, tuple(tuple(row) for row in matrix)


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    _check_lengths(y_true, y_pred)
    if not y_true:
        raise MetricError("accuracy is undefined for an empty set")
    correct = sum(1 for truth, prediction in zip(y_true, y_pred, strict=True) if truth == prediction)
    return round(correct / len(y_true), 6)


def per_class_metrics(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] | None = None
) -> dict[str, ClassMetrics]:
    order, matrix = confusion_matrix(y_true, y_pred, labels)
    out: dict[str, ClassMetrics] = {}
    for row_index, label in enumerate(order):
        true_positive = matrix[row_index][row_index]
        support = sum(matrix[row_index])
        predicted = sum(matrix[column][row_index] for column in range(len(order)))
        false_positive = predicted - true_positive
        false_negative = support - true_positive
        precision = _safe_div(true_positive, predicted)
        recall = _safe_div(true_positive, support)
        f1 = _safe_div(2 * precision * recall, precision + recall)
        out[label] = ClassMetrics(
            label=label,
            support=support,
            predicted=predicted,
            true_positive=true_positive,
            false_positive=false_positive,
            false_negative=false_negative,
            precision=round(precision, 6),
            recall=round(recall, 6),
            f1=round(f1, 6),
        )
    return out


def classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
    critical_labels: Iterable[str] = (),
) -> ClassificationMetrics:
    _check_lengths(y_true, y_pred)
    if not y_true:
        raise MetricError("classification metrics are undefined for an empty set")

    order, matrix = confusion_matrix(y_true, y_pred, labels)
    per_class = per_class_metrics(y_true, y_pred, order)
    supports = Counter(y_true)
    total = len(y_true)

    # Aggregate before rounding. Averaging the per-class values that have already
    # been rounded to six places can move macro-F1 in the last digit, and a
    # benchmark number that disagrees with an identical metric elsewhere by 1e-6
    # is a support ticket even when both implementations are "right".
    precise = []
    for row_index in range(len(order)):
        true_positive = matrix[row_index][row_index]
        support = sum(matrix[row_index])
        predicted = sum(matrix[column][row_index] for column in range(len(order)))
        precision = _safe_div(true_positive, predicted)
        recall = _safe_div(true_positive, support)
        precise.append(
            (precision, recall, _safe_div(2 * precision * recall, precision + recall), support)
        )

    macro_f1 = sum(item[2] for item in precise) / len(precise)
    macro_precision = sum(item[0] for item in precise) / len(precise)
    macro_recall = sum(item[1] for item in precise) / len(precise)
    weighted_f1 = (
        sum(item[2] * item[3] for item in precise) / total if total else 0.0
    )

    # micro over the full confusion matrix is the same as accuracy for
    # single-label classification; it is reported separately because multi-label
    # runs compute it over per-label decisions.
    micro_f1 = accuracy(y_true, y_pred)

    critical = {
        label: per_class[label].recall for label in critical_labels if label in per_class
    }

    return ClassificationMetrics(
        n=total,
        accuracy=micro_f1,
        macro_f1=round(macro_f1, 6),
        micro_f1=micro_f1,
        weighted_f1=round(weighted_f1, 6),
        macro_precision=round(macro_precision, 6),
        macro_recall=round(macro_recall, 6),
        per_class=per_class,
        labels=order,
        confusion=_matrix_to_mapping(order, matrix),
        critical_recall=critical,
    )


def critical_class_recall(
    y_true: Sequence[str], y_pred: Sequence[str], critical_labels: Iterable[str]
) -> dict[str, float]:
    """Recall of the classes where a miss is a business incident, not a metric dip."""

    per_class = per_class_metrics(y_true, y_pred)
    return {
        label: per_class[label].recall
        for label in critical_labels
        if label in per_class and per_class[label].support > 0
    }


def schema_validity(valid_flags: Sequence[bool]) -> float:
    """Fraction of responses that satisfied the structured response contract."""

    if not valid_flags:
        raise MetricError("schema validity is undefined for an empty set")
    return round(sum(1 for flag in valid_flags if flag) / len(valid_flags), 6)


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _check_lengths(*sequences: Sequence[object]) -> None:
    lengths = {len(sequence) for sequence in sequences}
    if len(lengths) > 1:
        raise MetricError(f"inputs have different lengths: {sorted(lengths)}")


def _matrix_to_mapping(
    labels: Sequence[str], matrix: Sequence[Sequence[int]]
) -> dict[str, dict[str, int]]:
    return {
        gold: {predicted: matrix[i][j] for j, predicted in enumerate(labels)}
        for i, gold in enumerate(labels)
    }


__all__ = [
    "ClassMetrics",
    "ClassificationMetrics",
    "MetricError",
    "accuracy",
    "classification_metrics",
    "confusion_matrix",
    "critical_class_recall",
    "per_class_metrics",
    "schema_validity",
]
