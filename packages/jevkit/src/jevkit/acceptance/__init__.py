"""The release gate: 22 checks from SPECS.md §36 against a project built from nothing."""

from __future__ import annotations

from .release import (
    BLOCKED,
    CHECKLIST,
    FAIL,
    PASS,
    AcceptanceReport,
    CheckResult,
    SynthDataset,
    render_report,
    run_release_checks,
)

__all__ = [
    "BLOCKED",
    "CHECKLIST",
    "FAIL",
    "PASS",
    "AcceptanceReport",
    "CheckResult",
    "SynthDataset",
    "render_report",
    "run_release_checks",
]
