from __future__ import annotations

import pytest

from jevkit_bench.metrics.quality import (
    MetricError,
    accuracy,
    classification_metrics,
    confusion_matrix,
    critical_class_recall,
    per_class_metrics,
    schema_validity,
)

GOLD = ["A", "A", "B", "B", "C", "C"]
PRED = ["A", "B", "B", "B", "C", "A"]


def test_accuracy_counts_only_exact_matches() -> None:
    assert accuracy(GOLD, PRED) == pytest.approx(4 / 6, abs=1e-6)


def test_confusion_matrix_shape_and_totals() -> None:
    labels, matrix = confusion_matrix(GOLD, PRED)
    assert labels == ("A", "B", "C")
    assert sum(sum(row) for row in matrix) == len(GOLD)
    assert matrix[0] == (1, 1, 0)


def test_per_class_metrics_are_hand_computable() -> None:
    metrics = per_class_metrics(GOLD, PRED)
    a = metrics["A"]
    assert (a.support, a.predicted, a.true_positive) == (2, 2, 1)
    assert a.precision == pytest.approx(0.5)
    # A predicted twice: once correctly, once not. Recall = 1/2.
    assert a.recall == pytest.approx(0.5)
    assert a.f1 == pytest.approx(0.5)


def test_macro_f1_penalises_a_collapsed_class() -> None:
    # A model that always predicts A is 50% accurate here and still worthless.
    gold = ["A", "B", "B", "B"]
    pred = ["A", "A", "A", "A"]
    metrics = classification_metrics(gold, pred)
    assert metrics.accuracy == pytest.approx(0.25)
    assert metrics.macro_f1 == pytest.approx((0.4 + 0.0) / 2, abs=1e-6)


def test_micro_f1_equals_accuracy_for_single_label() -> None:
    metrics = classification_metrics(GOLD, PRED)
    assert metrics.micro_f1 == metrics.accuracy


def test_weighted_f1_weights_classes_by_support() -> None:
    # equal supports, so weighted and macro agree; the assertion is about the
    # definition, not about an inequality that is true by construction
    metrics = classification_metrics(GOLD, PRED)
    assert metrics.weighted_f1 == pytest.approx(metrics.macro_f1, abs=1e-6)


def test_subset_equality_holds() -> None:
    metrics = classification_metrics(GOLD, PRED)
    assert sorted(metrics.per_class) == ["A", "B", "C"]
    assert set(metrics.confusion) == {"A", "B", "C"}
    assert set(metrics.confusion["A"]) == {"A", "B", "C"}


def test_critical_class_recall_reports_misses() -> None:
    recall = critical_class_recall(GOLD, PRED, ["C", "Z"])
    assert recall == {"C": pytest.approx(0.5)}
    metrics = classification_metrics(GOLD, PRED, critical_labels=["C"])
    assert metrics.critical_recall == {"C": pytest.approx(0.5)}


def test_metric_is_robust_to_zero_division() -> None:
    metrics = per_class_metrics(["A", "A"], ["A", "A"])
    assert metrics["A"].precision == 1.0
    assert metrics["A"].recall == 1.0


def test_mismatched_lengths_raise() -> None:
    with pytest.raises(MetricError, match="different lengths"):
        accuracy(["A"], ["A", "B"])


def test_empty_inputs_raise_rather_than_return_zero() -> None:
    with pytest.raises(MetricError):
        accuracy([], [])
    with pytest.raises(MetricError):
        schema_validity([])


def test_unseen_predicted_label_names_the_label() -> None:
    with pytest.raises(MetricError, match="EXOTIC"):
        confusion_matrix(["A"], ["EXOTIC"], labels=["A"])


def test_schema_validity() -> None:
    assert schema_validity([True, True, True]) == 1.0
    assert schema_validity([True, False, True, True]) == 0.75


def test_metrics_serialise_to_plain_json_types() -> None:
    payload = classification_metrics(GOLD, PRED).to_dict()
    assert payload["n"] == 6
    assert isinstance(payload["per_class"]["A"], dict)
    assert isinstance(payload["confusion"]["A"]["A"], int)
