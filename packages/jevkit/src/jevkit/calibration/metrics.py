"""Calibration metrics used by the kit.

Separate from ``jevkit_bench.metrics`` for the same independence reason as
``training/metrics.py``: a production engine must not import the benchmark to
report its own confidence, or the two numbers stop being independent evidence.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def nll(probabilities: Sequence[float]) -> float:
    """Negative log likelihood of the observed outcomes (each prob is the p of truth)."""

    if not probabilities:
        raise ValueError("nll is undefined for an empty set")
    return -sum(math.log(max(probability, 1e-12)) for probability in probabilities) / len(
        probabilities
    )


def expected_calibration_error(
    confidences: Sequence[float], correct: Sequence[bool], *, bins: int = 15
) -> float:
    """Top-label ECE over equal-width confidence bins."""

    if len(confidences) != len(correct):
        raise ValueError("confidences and outcomes must have the same length")
    if not confidences:
        raise ValueError("ece is undefined for an empty set")
    members: list[list[tuple[float, int]]] = [[] for _ in range(bins)]
    for confidence, hit in zip(confidences, correct, strict=True):
        index = min(int(confidence * bins), bins - 1)
        members[index].append((confidence, 1 if hit else 0))
    total = len(confidences)
    error = 0.0
    for bucket in members:
        if not bucket:
            continue
        mean_confidence = sum(value for value, _ in bucket) / len(bucket)
        hit_rate = sum(hit for _, hit in bucket) / len(bucket)
        error += (len(bucket) / total) * abs(mean_confidence - hit_rate)
    return round(error, 6)


def accuracy(correct: Sequence[bool]) -> float:
    if not correct:
        raise ValueError("accuracy is undefined for an empty set")
    return sum(1 for hit in correct if hit) / len(correct)


def brier(confidences: Sequence[float], correct: Sequence[bool]) -> float:
    """Top-label Brier score: probability accuracy over the chosen decision."""

    if len(confidences) != len(correct):
        raise ValueError("confidences and outcomes must have the same length")
    if not confidences:
        raise ValueError("brier is undefined for an empty set")
    return round(
        sum((confidence - (1.0 if hit else 0.0)) ** 2 for confidence, hit in zip(confidences, correct, strict=True))
        / len(confidences),
        6,
    )


__all__ = ["accuracy", "brier", "expected_calibration_error", "nll"]
