"""Leaderboards and Pareto fronts for Jevkit Bench (SPECS.md §10.1)."""

from __future__ import annotations

from .boards import (
    OBJECTIVES,
    TRACKS,
    TRACK_GUIDANCE,
    Leaderboard,
    LeaderboardEntry,
    LeaderboardError,
    entry_from_result,
)

__all__ = [
    "OBJECTIVES",
    "TRACKS",
    "TRACK_GUIDANCE",
    "Leaderboard",
    "LeaderboardEntry",
    "LeaderboardError",
    "entry_from_result",
]
