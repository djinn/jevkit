"""Kit and Bench must score the same predictions the same way.

The two products are independent on purpose (SPECS.md §1, §40): Kit may not import
Bench, so Kit's training loop has its own accuracy and macro-F1, and Bench has its
own implementations of the numbers it publishes. Independence is a safety
property; disagreement is the cost of it. This module pays that cost explicitly.

If these tests fail, one of two things happened: one implementation is wrong, or
the two have silently drifted apart and every number in a Kit report and a Bench
report now means something slightly different. Both are release blockers.

The comparison is property-based over seeded random cases rather than a handful of
examples, because the disagreements that matter are in the corners - a label that
appears only in the predictions, a class with zero support, a tie.
"""

from __future__ import annotations

import random

import pytest

from jevkit_bench.metrics import quality
from jevkit_bench.metrics.probabilistic import calibration_report
from jevkit.calibration.metrics import (
    brier as kit_brier,
)
from jevkit.calibration.metrics import (
    expected_calibration_error as kit_ece,
)
from jevkit.training.metrics import accuracy as kit_accuracy
from jevkit.training.metrics import macro_f1 as kit_macro_f1

LABELS = ("APPROVE", "REJECT", "ESCALATE", "REFER")
PLACES = 6


def _case(seed: int, size: int = 40) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    truths = [rng.choice(LABELS) for _ in range(size)]
    # Predictions are deliberately skewed: a random predictor agrees too rarely to
    # distinguish an off-by-one in the F1 arithmetic from noise.
    predictions = [
        truth if rng.random() < 0.55 else rng.choice(LABELS) for truth in truths
    ]
    return truths, predictions


@pytest.mark.parametrize("seed", range(25))
def test_accuracy_agrees_on_random_cases(seed):
    truths, predictions = _case(seed)
    assert round(kit_accuracy(truths, predictions), PLACES) == pytest.approx(
        quality.accuracy(truths, predictions), abs=1e-6
    )


@pytest.mark.parametrize("seed", range(25))
def test_macro_f1_agrees_on_random_cases(seed):
    truths, predictions = _case(seed)
    bench = quality.classification_metrics(truths, predictions)
    assert round(kit_macro_f1(truths, predictions), PLACES) == pytest.approx(
        bench.macro_f1, abs=1e-6
    )


def test_a_label_only_in_predictions_counts_in_both():
    """The corner where hand-written F1 implementations usually diverge."""

    truths = ["APPROVE", "APPROVE", "REJECT"]
    predictions = ["APPROVE", "REJECT", "GHOST"]

    bench = quality.classification_metrics(truths, predictions)
    kit = kit_macro_f1(truths, predictions)
    assert bench.macro_f1 == pytest.approx(kit, abs=1e-6)
    # The ghost label has precision 0 and recall 0, and still counts once in the
    # unweighted mean: three labels, not two.
    assert len(bench.per_class) == 3


def test_a_label_only_in_truth_counts_in_both():
    truths = ["APPROVE", "REFER", "REFER"]
    predictions = ["APPROVE", "APPROVE", "APPROVE"]

    bench = quality.classification_metrics(truths, predictions)
    assert bench.macro_f1 == pytest.approx(kit_macro_f1(truths, predictions), abs=1e-6)


def test_perfect_and_all_wrong_agree():
    truths = ["APPROVE", "REJECT", "ESCALATE"]
    assert kit_macro_f1(truths, truths) == pytest.approx(
        quality.classification_metrics(truths, truths).macro_f1
    )
    wrong = ["REJECT", "ESCALATE", "APPROVE"]
    assert kit_macro_f1(truths, wrong) == pytest.approx(
        quality.classification_metrics(truths, wrong).macro_f1
    )
    assert kit_macro_f1(truths, wrong) == 0.0


def test_a_single_class_dataset_agrees():
    truths = ["APPROVE"] * 6
    predictions = ["APPROVE"] * 4 + ["REJECT"] * 2
    assert kit_accuracy(truths, predictions) == pytest.approx(
        quality.accuracy(truths, predictions)
    )
    assert kit_macro_f1(truths, predictions) == pytest.approx(
        quality.classification_metrics(truths, predictions).macro_f1, abs=1e-6
    )


def test_both_refuse_an_empty_set_and_a_length_mismatch():
    with pytest.raises(ValueError):
        kit_accuracy([], [])
    with pytest.raises(Exception):
        quality.accuracy([], [])
    with pytest.raises(ValueError):
        kit_accuracy(["A"], ["A", "B"])
    with pytest.raises(Exception):
        quality.accuracy(["A"], ["A", "B"])


@pytest.mark.parametrize("seed", range(10))
def test_top_label_calibration_error_agrees(seed):
    """Kit's (confidence, hit) signature and Bench's (distribution, truth) one
    must bin identically - including the boundary case at confidence 1.0."""

    rng = random.Random(seed)
    labels = ("APPROVE", "REJECT", "ESCALATE")
    truths: list[str] = []
    distributions: list[dict[str, float]] = []
    for _ in range(60):
        truth = rng.choice(labels)
        others = [label for label in labels if label != truth]
        top = rng.random()
        rest = [rng.random() for _ in others]
        scale = (1.0 - top) / sum(rest) if sum(rest) else 0.0
        distribution = {truth: top}
        distribution.update({label: value * scale for label, value in zip(others, rest, strict=True)})
        truths.append(truth if rng.random() < 0.7 else rng.choice(others))
        distributions.append(distribution)

    confidences = [max(distribution.values()) for distribution in distributions]
    hits = [
        max(distribution, key=lambda label: distribution[label]) == truth
        for distribution, truth in zip(distributions, truths, strict=True)
    ]

    assert kit_ece(confidences, hits, bins=15) == pytest.approx(
        calibration_report(distributions, truths, bins=15).ece, abs=1e-6
    )
    assert kit_brier(confidences, hits) == pytest.approx(
        pytest.approx(
            sum(
                (confidence - (1.0 if hit else 0.0)) ** 2
                for confidence, hit in zip(confidences, hits, strict=True)
            )
            / len(confidences),
            abs=1e-6,
        ),
        abs=1e-6,
    )


def test_a_fully_confident_correct_answer_bins_with_the_last_bucket():
    """Confidence 1.0 must land in a bucket, not past the end of the array."""

    distributions = [{"APPROVE": 1.0, "REJECT": 0.0}]
    assert calibration_report(distributions, ["APPROVE"], bins=15).ece == 0.0
    assert kit_ece([1.0], [True], bins=15) == 0.0


def test_bench_reports_the_extra_numbers_kit_does_not_need():
    """Parity is about the shared numbers. Bench's richer report must still agree
    with itself: macro-F1 is the mean of the per-class F1 values it prints."""

    truths, predictions = _case(7)
    report = quality.classification_metrics(truths, predictions)
    assert report.macro_f1 == pytest.approx(
        sum(item.f1 for item in report.per_class.values()) / len(report.per_class), abs=1e-6
    )
    assert report.n == len(truths)
    assert report.accuracy == pytest.approx(quality.accuracy(truths, predictions))
