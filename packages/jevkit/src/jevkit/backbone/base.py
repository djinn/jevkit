"""Encoder interface and sparse feature representation.

The decision head consumes *sparse* vectors, not dense tensors. That is a
deliberate constraint from the deployment story: a sparse linear layer over hashed
features runs at the same speed on a laptop CPU, an MPS device and a CUDA card,
and its weights fit in a few megabytes instead of 600.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


class BackboneNotAvailable(RuntimeError):
    """Raised when the requested backbone cannot be loaded on this machine."""


@dataclass(frozen=True, slots=True)
class SparseVector:
    """Sorted, deduplicated (index, value) pairs with L2 norm <= 1."""

    indices: tuple[int, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.indices) != len(self.values):
            raise ValueError("indices and values must have the same length")
        if any(b <= a for a, b in zip(self.indices, self.indices[1:], strict=False)):
            raise ValueError("indices must be strictly increasing")

    def __len__(self) -> int:
        return len(self.indices)

    @property
    def nnz(self) -> int:
        return len(self.indices)

    def dot(self, weights: dict[int, float]) -> float:
        total = 0.0
        for index, value in zip(self.indices, self.values, strict=True):
            weight = weights.get(index)
            if weight is not None:
                total += weight * value
        return total

    def top(self, limit: int = 8) -> list[tuple[int, float]]:
        pairs = list(zip(self.indices, self.values, strict=True))
        pairs.sort(key=lambda pair: (-pair[1], pair[0]))
        return pairs[:limit]

    def to_dict(self) -> dict[str, list[float] | list[int]]:
        return {"indices": list(self.indices), "values": list(self.values)}

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> SparseVector:
        return cls(
            indices=tuple(int(value) for value in payload.get("indices", [])),  # type: ignore[arg-type]
            values=tuple(float(value) for value in payload.get("values", [])),  # type: ignore[arg-type]
        )


@runtime_checkable
class Encoder(Protocol):
    """Anything that turns text into sparse features.

    ``dim`` bounds every index the encoder can emit, so a head trained against one
    encoder version is only valid with that same dimension.
    """

    name: str
    version: str
    dim: int
    truncated: bool
    """True when the encoder is a development stand-in for the certified
    backbone. Reports must surface this rather than implying UltraBERT."""

    def encode(self, texts: Sequence[str]) -> list[SparseVector]:
        """Encode a batch of texts."""
        ...

    def encode_one(self, text: str) -> SparseVector:
        """Encode a single text.

        Declared here because the inference path calls it: a backbone that only
        implements ``encode`` trains fine and then fails on the first served
        request, which is the wrong place to discover a missing method.
        """
        ...

    def describe(self) -> dict[str, object]:
        """Metadata for bundles, reports and benchmark comparability checks."""
        ...
