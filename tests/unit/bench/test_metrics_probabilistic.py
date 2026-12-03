from __future__ import annotations

import pytest

from jevkit_bench.metrics.probabilistic import (
    auprc,
    auroc,
    brier_score,
    calibration_report,
    expected_calibration_error,
    log_loss,
    multiclass_auroc_ovr,
    selective_risk,
    selective_risk_curve,
    top_label,
)
from jevkit_bench.metrics.quality import MetricError

PERFECT = [{"A": 1.0, "B": 0.0}, {"B": 1.0, "A": 0.0}]
GOLD = ["A", "B"]


def test_perfect_predictions_have_zero_brier_and_log_loss() -> None:
    assert brier_score(PERFECT, GOLD) == 0.0
    assert log_loss(PERFECT, GOLD) == pytest.approx(0.0, abs=1e-9)


def test_brier_penalises_hedging() -> None:
    hedged = [{"A": 0.5, "B": 0.5}, {"A": 0.5, "B": 0.5}]
    assert brier_score(hedged, GOLD) == pytest.approx(0.5)


def test_log_loss_of_confident_error_is_large_but_finite() -> None:
    wrong = [{"A": 0.0, "B": 1.0}, {"A": 0.0, "B": 1.0}]
    assert log_loss(wrong, GOLD) > 10
    assert log_loss(wrong, GOLD) < 1e6


def test_ece_is_zero_for_calibrated_bins() -> None:
    # 10 predictions at 0.9 confidence, 9 of them correct: bucket accuracy 0.9
    probabilities = [{"A": 0.9, "B": 0.1}] * 10
    truths = ["A"] * 9 + ["B"]
    report = calibration_report(probabilities, truths, bins=10)
    assert report.ece == pytest.approx(0.0, abs=1e-6)
    assert report.n == 10
    # overconfidence shows up in the gap of the populated bucket
    overconfident = calibration_report(probabilities, ["A"] * 5 + ["B"] * 5, bins=10)
    assert overconfident.ece == pytest.approx(0.4, abs=1e-6)
    assert overconfident.max_calibration_error == pytest.approx(0.4)


def test_calibration_report_shapes() -> None:
    report = calibration_report(PERFECT, GOLD, bins=5)
    assert len(report.bins) == 5
    assert sum(entry.count for entry in report.bins) == 2
    payload = report.to_dict()
    assert payload["n"] == 2
    assert len(payload["bins"]) == 5


def test_ece_rejects_bad_bin_count() -> None:
    with pytest.raises(MetricError):
        expected_calibration_error(PERFECT, GOLD, bins=0)


def test_auroc_perfect_and_inverted() -> None:
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0


def test_auroc_handles_ties_as_average_rank() -> None:
    assert auroc([0, 1], [0.5, 0.5]) == 0.5


def test_auroc_requires_both_classes() -> None:
    with pytest.raises(MetricError):
        auroc([1, 1, 1], [0.1, 0.2, 0.3])


def test_auprc_perfect_ranking() -> None:
    assert auprc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert auprc([1, 0], [0.9, 0.1]) == pytest.approx(1.0)
    # one positive ranked last among two examples: precision 0.5 at full recall
    assert auprc([0, 1], [0.9, 0.1]) == pytest.approx(0.5)


def test_multiclass_auroc_ovr_skips_degenerate_labels() -> None:
    probabilities = [{"A": 0.8, "B": 0.2}, {"A": 0.1, "B": 0.9}]
    result = multiclass_auroc_ovr(probabilities, ["A", "B"])
    assert set(result) == {"A", "B"}
    degenerate = multiclass_auroc_ovr(probabilities, ["A", "A"])
    assert "A" not in degenerate


def test_selective_risk_trades_coverage_for_accuracy() -> None:
    probabilities = [{"A": 0.95, "B": 0.05}, {"A": 0.55, "B": 0.45}, {"B": 0.6, "A": 0.4}]
    truths = ["A", "A", "A"]
    coverage, risk = selective_risk(probabilities, truths, threshold=0.0)
    assert coverage == 1.0
    assert risk == pytest.approx(1 / 3)
    coverage, risk = selective_risk(probabilities, truths, threshold=0.9)
    assert coverage == pytest.approx(1 / 3)
    assert risk == 0.0


def test_selective_risk_curve_is_monotone_in_coverage() -> None:
    probabilities = [{"A": 0.99, "B": 0.01}, {"A": 0.7, "B": 0.3}, {"A": 0.2, "B": 0.8}]
    truths = ["A", "A", "B"]
    curve = selective_risk_curve(probabilities, truths)
    coverages = [point["coverage"] for point in curve]
    assert coverages == sorted(coverages, reverse=True)


def test_top_label_is_deterministic_on_ties() -> None:
    assert top_label({"B": 0.5, "A": 0.5})[0] == "A"


def test_mismatched_lengths_raise() -> None:
    with pytest.raises(MetricError):
        brier_score(PERFECT, ["A"])
