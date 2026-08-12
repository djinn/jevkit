"""Benchmark metrics.

Grouped by the three axes the spec measures separately (SPECS.md §9):
decision quality, probabilistic reliability and operational cost.
"""

from __future__ import annotations

from .operational import (
    CostModel,
    LatencySummary,
    OperationalReport,
    directory_footprint_mb,
    peak_rss_mb,
    percentile,
    time_calls,
)
from .probabilistic import (
    CalibrationBin,
    CalibrationReport,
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
from .quality import (
    ClassMetrics,
    ClassificationMetrics,
    MetricError,
    accuracy,
    classification_metrics,
    confusion_matrix,
    critical_class_recall,
    per_class_metrics,
    schema_validity,
)

__all__ = [
    "CalibrationBin",
    "CalibrationReport",
    "ClassMetrics",
    "ClassificationMetrics",
    "CostModel",
    "LatencySummary",
    "MetricError",
    "OperationalReport",
    "accuracy",
    "auprc",
    "auroc",
    "brier_score",
    "calibration_report",
    "directory_footprint_mb",
    "expected_calibration_error",
    "log_loss",
    "multiclass_auroc_ovr",
    "peak_rss_mb",
    "percentile",
    "selective_risk",
    "selective_risk_curve",
    "time_calls",
    "top_label",
    "classification_metrics",
    "confusion_matrix",
    "critical_class_recall",
    "per_class_metrics",
    "schema_validity",
]
