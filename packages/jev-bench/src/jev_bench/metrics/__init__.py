"""Benchmark metrics.

Grouped by the three axes the spec measures separately (SPECS.md §9):
decision quality, probabilistic reliability and operational cost.
"""

from __future__ import annotations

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
    "ClassMetrics",
    "ClassificationMetrics",
    "MetricError",
    "accuracy",
    "classification_metrics",
    "confusion_matrix",
    "critical_class_recall",
    "per_class_metrics",
    "schema_validity",
]
