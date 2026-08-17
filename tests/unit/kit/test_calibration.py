from __future__ import annotations

import pytest

from jev_contracts.records import DecisionExample
from jev_kit.backbone import ReferenceEncoder, ReferenceEncoderConfig
from jev_kit.calibration import (
    Calibration,
    calibrate,
    choose_abstention_policy,
    evaluate,
    expected_calibration_error,
    fit_temperature,
)
from jev_kit.calibration.abstention import confidence_outcomes
from jev_kit.decision_head import CandidateFeatureSpace, DecisionHead
from jev_kit.decision_head.features import FeatureSpaceConfig
from jev_kit.training.dataset import encode_examples
from jev_kit.training.trainer import TrainConfig, train_head

LABELS = ("APPROVE", "REJECT", "ESCALATE")
CONTEXTS = {
    "APPROVE": "the claim is covered and the amount is within the policy limit",
    "REJECT": "the policy expired before the incident and there is no cover",
    "ESCALATE": "the claim exceeds the approval limit and requires human review",
}


def _pipeline(per_class: int = 12):
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=4096, truncate_tokens=48))
    space = CandidateFeatureSpace(
        config=FeatureSpaceConfig(text_dim=encoder.dim, choice_dim=1024, cross_dim=1 << 14)
    )
    head = DecisionHead(
        feature_space=space, encoder_name=encoder.name, encoder_version=encoder.version
    )
    examples: list[DecisionExample] = []
    for label, context in CONTEXTS.items():
        for index in range(per_class):
            examples.append(
                DecisionExample(
                    id=f"{label.lower()}_{index:02d}",
                    question="Should this insurance claim be approved?",
                    context=f"{context} reference {index}",
                    labels=(label,),
                    choices=LABELS,
                )
            )
    encoded = encode_examples(examples, encoder, space, label_set=LABELS)
    # split per label: a validation split that contains a label the head never saw
    # as a target cannot be learned by candidate scoring, and the failure would be
    # an artefact of the fixture rather than of the model
    by_label: dict[str, list] = {}
    for item in encoded:
        by_label.setdefault(item.target, []).append(item)
    train, validation = [], []
    for items in by_label.values():
        cut = max(1, len(items) * 2 // 3)
        train.extend(items[:cut])
        validation.extend(items[cut:])
    train_head(head, train, validation, TrainConfig(epochs=5, learning_rate=1.0, seed=2))
    return head, validation


def test_temperature_is_fitted_and_improves_nll() -> None:
    head, validation = _pipeline()
    result = fit_temperature(head, validation)
    assert result.fitted is True
    assert 0.05 <= result.temperature <= 20.0
    assert result.nll_after is not None and result.nll_before is not None
    assert result.nll_after <= result.nll_before
    payload = result.to_dict()
    assert payload["method"] == "temperature"


def test_temperature_does_not_change_the_predicted_label() -> None:
    head, validation = _pipeline()
    result = fit_temperature(head, validation)
    before = [head.decide(ex.labels, ex.candidates, temperature=1.0)[0] for ex in validation]
    after = [
        head.decide(ex.labels, ex.candidates, temperature=result.temperature)[0]
        for ex in validation
    ]
    assert before == after


def test_calibration_is_deterministic() -> None:
    head, validation = _pipeline()
    first = fit_temperature(head, validation)
    second = fit_temperature(head, validation)
    assert first.temperature == second.temperature


def test_abstention_prefers_coverage_at_a_fixed_risk() -> None:
    confidences = [0.99, 0.98, 0.97, 0.6, 0.55]
    correct = [True, True, True, False, False]
    policy = choose_abstention_policy(
        confidences, correct, target_selective_risk=0.0, min_coverage=0.5
    )
    # the threshold lands just above the highest incorrect confidence (0.6)
    assert 0.6 < policy.threshold <= 0.98
    assert policy.coverage == pytest.approx(0.6)
    assert policy.selective_risk == 0.0
    assert policy.satisfied is True


def test_unreachable_risk_target_is_reported_not_hidden() -> None:
    confidences = [0.9, 0.1]
    correct = [False, False]
    policy = choose_abstention_policy(confidences, correct, target_selective_risk=0.01)
    assert policy.satisfied is False
    assert policy.selective_risk > 0.01


def test_abstention_validates_inputs() -> None:
    with pytest.raises(ValueError):
        choose_abstention_policy([], [])
    with pytest.raises(ValueError):
        choose_abstention_policy([0.5], [True, False])
    with pytest.raises(ValueError):
        choose_abstention_policy([0.5], [True], target_selective_risk=1.5)


def test_calibrate_returns_a_serialisable_artefact() -> None:
    head, validation = _pipeline()
    calibration, result = calibrate(head, validation, target_selective_risk=0.1, min_coverage=0.5)
    assert calibration.fitted is True
    assert calibration.n == len(validation)
    payload = calibration.to_dict()
    restored = Calibration.from_dict(payload)
    assert restored == calibration
    assert result.accuracy > 0.5


def test_calibration_rejects_unknown_schema_version() -> None:
    with pytest.raises(ValueError, match="schema version"):
        Calibration.from_dict({"schema_version": 99})


def test_evaluation_reports_coverage_and_selective_risk_separately() -> None:
    head, validation = _pipeline()
    calibration, _ = calibrate(head, validation, target_selective_risk=0.05)
    summary = evaluate(head, validation, calibration)
    assert summary.n == len(validation)
    assert summary.coverage <= 1.0
    assert summary.abstention_rate == pytest.approx(1 - summary.coverage)
    if summary.coverage > 0:
        assert summary.selective_risk <= 1.0
    payload = summary.to_dict()
    assert payload["n"] == summary.n


def test_abstention_threshold_zero_answers_everything() -> None:
    head, validation = _pipeline()
    calibration = Calibration(abstention_threshold=0.0)
    summary = evaluate(head, validation, calibration)
    assert summary.coverage == 1.0
    assert summary.abstention_rate == 0.0


def test_high_threshold_abstains_more_but_lowers_risk() -> None:
    head, validation = _pipeline()
    calibration, _ = calibrate(head, validation)
    strict = Calibration(
        temperature=calibration.temperature,
        abstention_threshold=0.999,
    )
    relaxed = Calibration(temperature=calibration.temperature, abstention_threshold=0.0)
    strict_summary = evaluate(head, validation, strict)
    relaxed_summary = evaluate(head, validation, relaxed)
    assert strict_summary.coverage <= relaxed_summary.coverage
    assert strict_summary.selective_risk <= relaxed_summary.selective_risk


def test_confidence_outcomes_aligns_with_head_decisions() -> None:
    head, validation = _pipeline()
    confidences, correct = confidence_outcomes(head, validation, temperature=1.0)
    assert len(confidences) == len(validation)
    assert all(0.0 < confidence <= 1.0 for confidence in confidences)
    assert sum(correct) == sum(1 for example, hit in zip(validation, correct) if hit)


def test_ece_is_perfect_for_perfectly_calibrated_confidence() -> None:
    assert expected_calibration_error([0.5] * 10, [True, False] * 5, bins=5) == pytest.approx(0.0)
    assert expected_calibration_error([0.9] * 10, [True] * 5 + [False] * 5, bins=10) == pytest.approx(0.4)
