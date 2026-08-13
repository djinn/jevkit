"""Reference encoder: hashed n-gram features.

This is **not** UltraBERT. It is a deterministic, dependency-free encoder that
exists for three reasons:

1. CI and the acceptance harness must be able to run the whole pipeline with no
   network access and no 150M-parameter download.
2. Every layer above the encoder (head, calibration, compiler, context,
   calculations, API, exports) needs to be testable without a GPU.
3. It provides an honest floor: if a feature cannot beat a hashing baseline, the
   neural backbone is not earning its keep.

``truncated`` is ``True`` and every report that uses it says "reference encoder"
so this can never be mistaken for a measured UltraBERT result.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from .base import SparseVector

_WORD = re.compile(r"[a-z0-9]+")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")

DEFAULT_DIM = 1 << 18
DEFAULT_TRUNCATE_TOKENS = 256


@dataclass(frozen=True, slots=True)
class ReferenceEncoderConfig:
    dim: int = DEFAULT_DIM
    ngram_max: int = 2
    min_token_length: int = 2
    truncate_tokens: int = DEFAULT_TRUNCATE_TOKENS
    sublinear_tf: bool = True
    include_length_feature: bool = True

    def __post_init__(self) -> None:
        if self.dim < 1024:
            raise ValueError("dim must be at least 1024")
        if self.ngram_max not in (1, 2, 3):
            raise ValueError("ngram_max must be 1, 2 or 3")
        if self.truncate_tokens < 8:
            raise ValueError("truncate_tokens must be at least 8")


@dataclass(frozen=True, slots=True)
class ReferenceEncoder:
    """Hashed bag of unigrams/bigrams with sublinear term frequency.

    Stable across processes and machines: hashing uses ``zlib.crc32`` rather than
    ``hash()``, which is salted per interpreter and would make a saved model
    incomparable with a retrained one.
    """

    name: str = "reference-hashing"
    version: str = "1"
    truncated: bool = True
    config: ReferenceEncoderConfig = field(default_factory=ReferenceEncoderConfig)
    idf: dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.config.dim & (self.config.dim - 1):
            raise ValueError("dim must be a power of two for cheap masking")

    @property
    def dim(self) -> int:
        return self.config.dim

    def encode(self, texts: Sequence[str]) -> list[SparseVector]:
        return [self._encode_one(text) for text in texts]

    def encode_one(self, text: str) -> SparseVector:
        return self._encode_one(text)

    def tokenize(self, text: str) -> list[str]:
        spaced = _CAMEL.sub(" ", text)
        tokens = _WORD.findall(spaced.lower())
        return [token for token in tokens if len(token) >= self.config.min_token_length]

    def fit_idf(self, texts: Sequence[str]) -> ReferenceEncoder:
        """Learn inverse document frequencies from a training corpus.

        Returned as a new encoder rather than mutating in place: an encoder is
        part of a signed bundle, so it should not be able to change after load.
        """

        documents = 0
        counts: dict[int, int] = {}
        for text in texts:
            tokens = set(self.tokenize(text)[: self.config.truncate_tokens])
            documents += 1
            for token in tokens:
                index = _hash(token) & (self.dim - 1)
                counts[index] = counts.get(index, 0) + 1
        idf = {
            index: math.log((1 + documents) / (1 + frequency)) + 1.0
            for index, frequency in counts.items()
        }
        return ReferenceEncoder(name=self.name, version=self.version, truncated=True, config=self.config, idf=idf)

    def describe(self) -> dict[str, object]:
        return {
            "name": self.name,
            "version": self.version,
            "dim": self.dim,
            "truncated": self.truncated,
            "ngram_max": self.config.ngram_max,
            "idf_terms": len(self.idf),
            "note": "reference hashing encoder, not UltraBERT",
        }

    # -- internals -------------------------------------------------------
    def _encode_one(self, text: str) -> SparseVector:
        tokens = self.tokenize(text)[: self.config.truncate_tokens]
        if not tokens:
            return SparseVector((), ())

        counts: dict[int, float] = {}
        for ngram in range(1, self.config.ngram_max + 1):
            for start in range(len(tokens) - ngram + 1):
                piece = " ".join(tokens[start : start + ngram])
                index = _hash(piece) & (self.dim - 1)
                counts[index] = counts.get(index, 0.0) + 1.0

        if self.config.include_length_feature:
            bucket = min(len(tokens) // 8, 31)
            index = _hash(f"__len__{bucket}") & (self.dim - 1)
            counts[index] = counts.get(index, 0.0) + 1.0

        values = []
        for index in sorted(counts):
            raw = counts[index]
            value = (1.0 + math.log(raw)) if self.config.sublinear_tf else raw
            if self.idf:
                value *= self.idf.get(index, 1.0)
            values.append((index, value))

        norm = math.sqrt(sum(value * value for _, value in values)) or 1.0
        return SparseVector(
            indices=tuple(index for index, _ in values),
            values=tuple(round(value / norm, 6) for _, value in values),
        )


def _hash(text: str) -> int:
    import zlib

    return zlib.crc32(text.encode("utf-8"))


__all__ = ["DEFAULT_DIM", "DEFAULT_TRUNCATE_TOKENS", "ReferenceEncoder", "ReferenceEncoderConfig"]
