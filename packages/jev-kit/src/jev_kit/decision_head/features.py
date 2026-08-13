"""Candidate feature construction for the question-conditioned decision head.

The head scores a (question + context) text against each candidate decision. Three
feature families are combined into one sparse index space:

* **shared** - the text representation, independent of the candidate. Captures
  "this looks like a card-payment problem".
* **choice** - the candidate's own representation. Captures priors such as
  ESCALATE being more likely when the question is about limits.
* **cross** - conjunctions of text and candidate features. This is where the
  discrimination lives: the same word is evidence for one candidate and against
  another, and only the interaction term can express that.

Conjunctions are *hashed*, not enumerated: with 256k text features and 4k choice
features a dense cross product would be a billion parameters per request.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import dataclass

from ..backbone.base import SparseVector

DEFAULT_CHOICE_DIM = 4096
DEFAULT_CROSS_DIM = 1 << 20
DEFAULT_TOP_TEXT_FEATURES = 24
DEFAULT_TOP_CHOICE_FEATURES = 12


@dataclass(frozen=True, slots=True)
class FeatureSpaceConfig:
    text_dim: int
    choice_dim: int = DEFAULT_CHOICE_DIM
    cross_dim: int = DEFAULT_CROSS_DIM
    top_text_features: int = DEFAULT_TOP_TEXT_FEATURES
    top_choice_features: int = DEFAULT_TOP_CHOICE_FEATURES

    @property
    def shared_offset(self) -> int:
        return 0

    @property
    def choice_offset(self) -> int:
        return self.text_dim

    @property
    def cross_offset(self) -> int:
        return self.text_dim + self.choice_dim

    @property
    def total_dim(self) -> int:
        return self.text_dim + self.choice_dim + self.cross_dim


@dataclass(frozen=True, slots=True)
class CandidateFeatureSpace:
    """Turns (text, candidate) pairs into one sparse feature vector."""

    config: FeatureSpaceConfig

    @classmethod
    def for_encoder(cls, encoder: object, **overrides: int) -> CandidateFeatureSpace:
        text_dim = int(getattr(encoder, "dim"))
        return cls(config=FeatureSpaceConfig(text_dim=text_dim, **overrides))

    @property
    def total_dim(self) -> int:
        return self.config.total_dim

    def build(self, text: SparseVector, choice: SparseVector) -> SparseVector:
        accumulated: dict[int, float] = {}

        for index, value in zip(text.indices, text.values, strict=True):
            accumulated[self.config.shared_offset + index] = (
                accumulated.get(self.config.shared_offset + index, 0.0) + value
            )

        for index, value in zip(choice.indices, choice.values, strict=True):
            position = self.config.choice_offset + (index % self.config.choice_dim)
            accumulated[position] = accumulated.get(position, 0.0) + value

        text_part = sorted(
            zip(text.indices, text.values, strict=True),
            key=lambda pair: (-pair[1], pair[0]),
        )[: self.config.top_text_features]
        choice_part = sorted(
            zip(choice.indices, choice.values, strict=True),
            key=lambda pair: (-pair[1], pair[0]),
        )[: self.config.top_choice_features]

        for text_index, text_value in text_part:
            for choice_index, choice_value in choice_part:
                hashed = _cross_hash(text_index, choice_index) % self.config.cross_dim
                position = self.config.cross_offset + hashed
                contributed = text_value * choice_value
                accumulated[position] = accumulated.get(position, 0.0) + contributed

        indices = tuple(sorted(accumulated))
        return SparseVector(
            indices=indices,
            values=tuple(accumulated[index] for index in indices),
        )

    def build_batch(
        self, text: SparseVector, choices: Sequence[SparseVector]
    ) -> list[SparseVector]:
        """Candidate batching (SPECS.md §12.2): one text pass, K cheap projections."""

        return [self.build(text, choice) for choice in choices]


def _cross_hash(text_index: int, choice_index: int) -> int:
    return zlib.crc32(f"{text_index}:{choice_index}".encode("ascii"))


__all__ = [
    "CandidateFeatureSpace",
    "DEFAULT_CHOICE_DIM",
    "DEFAULT_CROSS_DIM",
    "DEFAULT_TOP_CHOICE_FEATURES",
    "DEFAULT_TOP_TEXT_FEATURES",
    "FeatureSpaceConfig",
]
