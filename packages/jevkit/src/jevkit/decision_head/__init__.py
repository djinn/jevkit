"""Question-conditioned decision head."""

from __future__ import annotations

from .features import CandidateFeatureSpace, FeatureSpaceConfig, PackedVector
from .model import (
    HEAD_SCHEMA_VERSION,
    DecisionHead,
    HeadError,
    MAX_TEMPERATURE,
    MIN_TEMPERATURE,
    sigmoid,
    softmax,
)

__all__ = [
    "CandidateFeatureSpace",
    "DecisionHead",
    "FeatureSpaceConfig",
    "PackedVector",
    "HEAD_SCHEMA_VERSION",
    "HeadError",
    "MAX_TEMPERATURE",
    "MIN_TEMPERATURE",
    "sigmoid",
    "softmax",
]
