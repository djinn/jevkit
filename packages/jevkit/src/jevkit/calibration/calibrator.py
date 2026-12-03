"""The calibration artefact a bundle carries.

Temperature and abstention threshold travel together: a confidence without a
threshold cannot abstain, and a threshold without a calibrated confidence is
arbitrary. Both are fitted on validation data and both are recorded with the
evidence used to choose them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..decision_head.model import DecisionHead
from ..training.dataset import EncodedExample
from ..training.metrics import accuracy, macro_f1
from .abstention import (
    DEFAULT_MIN_COVERAGE,
    DEFAULT_TARGET_RISK,
    AbstentionPolicy,
    choose_abstention_policy,
    confidence_outcomes,
)
from .metrics import brier, expected_calibration_error, nll
from .temperature import CalibrationResult, fit_temperature

CALIBRATION_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class Calibration:
    temperature: float = 1.0
    abstention_threshold: float = 0.0
    target_selective_risk: float = DEFAULT_TARGET_RISK
    min_coverage: float = DEFAULT_MIN_COVERAGE
    coverage: float = 0.0
    selective_risk: float = 0.0
    satisfied: bool = False
    fitted: bool = False
    n: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": CALIBRATION_SCHEMA_VERSION,
            "temperature": round(self.temperature, 6),
            "abstention_threshold": round(self.abstention_threshold, 6),
            "target_selective_risk": self.target_selective_risk,
            "min_coverage": self.min_coverage,
            "coverage": round(self.coverage, 6),
            "selective_risk": round(self.selective_risk, 6),
            "satisfied": self.satisfied,
            "fitted": self.fitted,
            "n": self.n,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Calibration:
        version = payload.get("schema_version", CALIBRATION_SCHEMA_VERSION)
        if version != CALIBRATION_SCHEMA_VERSION:
            raise ValueError(f"unsupported calibration schema version {version!r}")
        return cls(
            temperature=float(payload.get("temperature", 1.0)),
            abstention_threshold=float(payload.get("abstention_threshold", 0.0)),
            target_selective_risk=float(payload.get("target_selective_risk", DEFAULT_TARGET_RISK)),
            min_coverage=float(payload.get("min_coverage", DEFAULT_MIN_COVERAGE)),
            coverage=float(payload.get("coverage", 0.0)),
            selective_risk=float(payload.get("selective_risk", 0.0)),
            satisfied=bool(payload.get("satisfied", False)),
            fitted=bool(payload.get("fitted", False)),
            n=int(payload.get("n", 0)),
        )

    @property
    def allows_decision(self) -> float:
        """Threshold a confidence must reach for the engine to answer."""

        return self.abstention_threshold


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    n: int
    accuracy: float
    macro_f1: float
    ece: float
    brier: float
    nll: float
    coverage: float
    selective_risk: float
    abstention_rate: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "n": self.n,
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "ece": self.ece,
            "brier": self.brier,
            "nll": self.nll,
            "coverage": self.coverage,
            "selective_risk": self.selective_risk,
            "abstention_rate": self.abstention_rate,
        }


def calibrate(
    head: DecisionHead,
    validation: list[EncodedExample],
    *,
    target_selective_risk: float = DEFAULT_TARGET_RISK,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
) -> tuple[Calibration, CalibrationResult]:
    """Fit temperature, then fit the abstention threshold at that temperature."""

    temperature_result = fit_temperature(head, validation)
    confidences, correct = confidence_outcomes(
        head, validation, temperature=temperature_result.temperature
    )
    policy: AbstentionPolicy = choose_abstention_policy(
        confidences,
        correct,
        target_selective_risk=target_selective_risk,
        min_coverage=min_coverage,
    )
    calibration = Calibration(
        temperature=temperature_result.temperature,
        abstention_threshold=policy.threshold,
        target_selective_risk=target_selective_risk,
        min_coverage=min_coverage,
        coverage=policy.coverage,
        selective_risk=policy.selective_risk,
        satisfied=policy.satisfied,
        fitted=True,
        n=temperature_result.n,
    )
    return calibration, temperature_result


def evaluate(
    head: DecisionHead,
    examples: list[EncodedExample],
    calibration: Calibration,
    *,
    apply_abstention: bool = True,
) -> EvaluationSummary:
    """Quality summary at the calibrated temperature and threshold."""

    if not examples:
        raise ValueError("evaluation needs at least one example")

    truths: list[str] = []
    predictions: list[str] = []
    confidences: list[float] = []
    correct: list[bool] = []
    likelihoods: list[float] = []
    answered = 0
    answered_errors = 0

    for example in examples:
        label, distribution = head.decide(
            example.labels, example.candidates, temperature=calibration.temperature
        )
        confidence = distribution[label]
        hit = label == example.target
        truths.append(example.target)
        predictions.append(label)
        confidences.append(confidence)
        correct.append(hit)
        likelihoods.append(max(confidence, 1e-12) if hit else 1e-12)

        abstained = apply_abstention and confidence < calibration.abstention_threshold
        if not abstained:
            answered += 1
            answered_errors += 0 if hit else 1

    coverage = answered / len(examples)
    return EvaluationSummary(
        n=len(examples),
        accuracy=round(accuracy(truths, predictions), 6),
        macro_f1=round(macro_f1(truths, predictions), 6),
        ece=expected_calibration_error(confidences, correct),
        brier=brier(confidences, correct),
        nll=round(nll(likelihoods), 6),
        coverage=round(coverage, 6),
        selective_risk=round(answered_errors / answered, 6) if answered else 0.0,
        abstention_rate=round(1.0 - coverage, 6),
    )


__all__ = [
    "AbstentionPolicy",
    "CALIBRATION_SCHEMA_VERSION",
    "Calibration",
    "EvaluationSummary",
    "calibrate",
    "choose_abstention_policy",
    "confidence_outcomes",
    "evaluate",
    "fit_temperature",
]
