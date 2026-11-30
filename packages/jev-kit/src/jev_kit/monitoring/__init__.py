"""Monitoring for a deployed model (SPECS.md §32, §33.1).

Drift detection lives here. Everything in this package derives from decision
outcomes - labels, confidences, lengths - and never from request text, because the
default in this product is that customer content is not logged.
"""

from __future__ import annotations

from .drift import (
    DEFAULT_THRESHOLDS,
    MINIMUM_SAMPLE,
    DriftReport,
    Observation,
    Signal,
    Thresholds,
    compare_windows,
    jensen_shannon,
    observe,
)

__all__ = [
    "DEFAULT_THRESHOLDS",
    "MINIMUM_SAMPLE",
    "DriftReport",
    "Observation",
    "Signal",
    "Thresholds",
    "compare_windows",
    "jensen_shannon",
    "observe",
]
