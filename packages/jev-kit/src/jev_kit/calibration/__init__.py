"""Confidence calibration and abstention."""

from __future__ import annotations

from .abstention import (
    AbstentionPolicy,
    DEFAULT_MIN_COVERAGE,
    DEFAULT_TARGET_RISK,
    choose_abstention_policy,
    confidence_outcomes,
)
from .calibrator import (
    CALIBRATION_SCHEMA_VERSION,
    Calibration,
    EvaluationSummary,
    calibrate,
    evaluate,
)
from .metrics import accuracy, brier, expected_calibration_error, nll
from .temperature import (
    CalibrationResult,
    MAX_TEMPERATURE,
    MIN_TEMPERATURE,
    fit_temperature,
    unfitted_result,
)

__all__ = [
    "AbstentionPolicy",
    "CALIBRATION_SCHEMA_VERSION",
    "Calibration",
    "CalibrationResult",
    "DEFAULT_MIN_COVERAGE",
    "DEFAULT_TARGET_RISK",
    "EvaluationSummary",
    "MAX_TEMPERATURE",
    "MIN_TEMPERATURE",
    "accuracy",
    "brier",
    "calibrate",
    "choose_abstention_policy",
    "confidence_outcomes",
    "evaluate",
    "expected_calibration_error",
    "fit_temperature",
    "nll",
    "unfitted_result",
]
