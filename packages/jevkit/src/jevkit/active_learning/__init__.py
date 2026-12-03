"""Active learning: which examples are worth labelling next (SPECS.md §14.5)."""

from __future__ import annotations

from .recommend import (
    WEIGHTS,
    Candidate,
    LabelQueue,
    known_confusions,
    recommend,
    tokens,
)

__all__ = [
    "WEIGHTS",
    "Candidate",
    "LabelQueue",
    "known_confusions",
    "recommend",
    "tokens",
]
