"""Reporting on emitted decisions: the numbers and what they cover."""

from __future__ import annotations

import pytest

from jevkit_contracts.response import DecisionResponse
from jevkit.evaluation import evaluate_responses, percentile


def _response(decision, confidence, *, probabilities=None, reason_codes=(), latency_ms=1.0):
    probabilities = probabilities or (
        {decision: confidence, "OTHER": round(1 - confidence, 6)} if decision else {"A": confidence, "B": round(1 - confidence, 6)}
    )
    return DecisionResponse(
        request_id="r1",
        decision=decision,
        confidence=confidence,
        probabilities=probabilities,
        abstained=decision is None,
        reason_codes=reason_codes,
        latency_ms=latency_ms,
    )


def test_perfect_predictions_score_one():
    report = evaluate_responses(
        ["A", "B", "A"], [_response("A", 0.9), _response("B", 0.8), _response("A", 0.7)]
    )
    assert report.accuracy == 1.0
    assert report.selective_accuracy == 1.0
    assert report.coverage == 1.0
    assert report.macro_f1 == pytest.approx(1.0)
    assert report.confusion == {"A": {"A": 2}, "B": {"B": 1}}


def test_abstentions_are_counted_wrong_but_excluded_from_selective_numbers():
    report = evaluate_responses(
        ["A", "B"],
        [
            _response("A", 0.9),
            _response(None, 0.31, reason_codes=("LOW_CONFIDENCE",)),
        ],
    )
    assert report.n == 2
    assert report.answered == 1
    assert report.abstained == 1
    assert report.accuracy == 0.5
    assert report.selective_accuracy == 1.0
    assert report.coverage == 0.5
    assert report.reason_codes == {"LOW_CONFIDENCE": 1}
    assert any("abstained" in note for note in report.notes)


def test_a_model_that_abstains_on_everything_scores_zero_not_one():
    report = evaluate_responses(
        ["A", "B"], [_response(None, 0.2), _response(None, 0.2)]
    )
    assert report.accuracy == 0.0
    assert report.coverage == 0.0
    assert report.selective_accuracy == 0.0
    assert report.macro_f1 == 0.0


def test_per_class_metrics_name_the_confusion():
    report = evaluate_responses(
        ["A", "A", "B"], [_response("A", 0.9), _response("B", 0.6), _response("B", 0.8)]
    )
    assert report.per_class["A"]["recall"] == pytest.approx(0.5)
    assert report.per_class["A"]["precision"] == pytest.approx(1.0)
    assert report.per_class["B"]["precision"] == pytest.approx(0.5)
    assert report.confusion["A"] == {"A": 1, "B": 1}


def test_calibration_metrics_only_cover_answered_requests():
    report = evaluate_responses(["A"], [_response("A", 0.9)])
    assert report.ece == pytest.approx(0.1, abs=1e-6)
    assert report.brier == pytest.approx(0.01, abs=1e-6)


def test_latency_percentiles_ignore_missing_values():
    report = evaluate_responses(
        ["A"] * 3,
        [
            _response("A", 0.9, latency_ms=1.0),
            _response("A", 0.9, latency_ms=2.0),
            DecisionResponse(
                request_id="r2",
                decision="A",
                confidence=0.9,
                probabilities={"A": 0.9, "OTHER": 0.1},
            ),
        ],
    )
    assert report.latency_p50_ms == pytest.approx(1.5)
    assert report.latency_p99_ms == pytest.approx(1.99)
    assert any("latency percentiles" in note for note in report.notes)


def test_percentile_interpolates_and_rejects_bad_input():
    assert percentile([1.0], 0.5) == 1.0
    assert percentile([1.0, 2.0, 3.0], 0.5) == 2.0
    assert percentile([], 0.5) is None
    with pytest.raises(ValueError):
        percentile([1.0], 1.5)


def test_length_mismatch_and_empty_input_are_refused():
    with pytest.raises(ValueError, match="different lengths"):
        evaluate_responses(["A", "B"], [_response("A", 0.9)])
    with pytest.raises(ValueError, match="zero responses"):
        evaluate_responses([], [])


def test_report_is_json_serialisable():
    import json

    report = evaluate_responses(["A"], [_response("A", 0.9)])
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["n"] == 1
    assert payload["per_class"]["A"]["support"] == 1.0
