"""Metrics used inside the training loop.

Deliberately a separate implementation from ``jevkit_bench.metrics``. Jevkit Bench is an
independent product (SPECS.md §1): a Kit run must not be able to reach into the
benchmark's scoring code, and the two implementations are cross-checked in
``tests/integration/test_metric_parity.py`` instead.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    if not y_true:
        raise ValueError("accuracy is undefined for an empty set")
    if len(y_true) != len(y_pred):
        raise ValueError("inputs have different lengths")
    return sum(1 for truth, prediction in zip(y_true, y_pred, strict=True) if truth == prediction) / len(
        y_true
    )


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Unweighted mean F1 over every label present in truth or prediction."""

    if not y_true:
        raise ValueError("macro_f1 is undefined for an empty set")
    if len(y_true) != len(y_pred):
        raise ValueError("inputs have different lengths")
    labels = sorted(set(y_true) | set(y_pred))
    scores: list[float] = []
    for label in labels:
        true_positive = sum(
            1 for truth, prediction in zip(y_true, y_pred, strict=True) if truth == label and prediction == label
        )
        predicted = sum(1 for prediction in y_pred if prediction == label)
        actual = sum(1 for truth in y_true if truth == label)
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scores.append(f1)
    return sum(scores) / len(scores)


def class_counts(examples: Sequence[str]) -> dict[str, int]:
    return dict(sorted(Counter(examples).items()))


def inverse_frequency_weights(
    targets: Sequence[str], *, power: float = 0.5, floor: float = 0.05, ceiling: float = 20.0
) -> dict[str, float]:
    """Class weights for imbalance.

    Square-root inverse frequency rather than full inverse: on a 100:1 dataset full
    inverse weighting makes the rare class dominate every batch and the common
    classes collapse. The exponent is exposed so it can be ablated rather than
    argued about.
    """

    counts = Counter(targets)
    if not counts:
        raise ValueError("cannot compute class weights without targets")
    total = sum(counts.values())
    classes = len(counts)
    weights: dict[str, float] = {}
    for label, count in counts.items():
        raw = (total / (classes * count)) ** power
        weights[label] = round(min(max(raw, floor), ceiling), 6)
    return dict(sorted(weights.items()))


__all__ = ["accuracy", "class_counts", "inverse_frequency_weights", "macro_f1"]
