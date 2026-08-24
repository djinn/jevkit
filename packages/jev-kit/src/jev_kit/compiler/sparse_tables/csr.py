"""Sparse class-conditioned association tables.

The compiled knowledge artifact is not an embedding index. It is a set of sparse
tables of token/class associations plus typed facts, which is what makes it
editable (change a cell), auditable (read the cell) and small (mostly zeros).

Storage is CSR - compressed sparse row - stored as three parallel arrays. Rows are
classes, columns are the hashed feature indices produced by the same encoder the
head uses, so a lookup is a dot product against a text vector and costs the number
of non-zeros in that row, not the vocabulary size.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ...backbone.base import Encoder


class SparseTableError(ValueError):
    """Raised when a table is malformed or cannot be joined."""


@dataclass(frozen=True, slots=True)
class CSRTable:
    """Immutable CSR matrix: ``rows`` labels x sparse feature weights."""

    rows: tuple[str, ...]
    indptr: tuple[int, ...]
    indices: tuple[int, ...]
    data: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.indptr) != len(self.rows) + 1:
            raise SparseTableError("indptr must have len(rows) + 1 entries")
        if len(self.indices) != len(self.data):
            raise SparseTableError("indices and data must have the same length")
        if self.indptr[-1] != len(self.indices):
            raise SparseTableError("indptr must terminate at the number of non-zeros")

    # -- properties ------------------------------------------------------
    @property
    def nnz(self) -> int:
        return len(self.data)

    @property
    def shape(self) -> tuple[int, int]:
        columns = max(self.indices) + 1 if self.indices else 0
        return (len(self.rows), columns)

    def row(self, label: str) -> dict[int, float]:
        try:
            position = self.rows.index(label)
        except ValueError as exc:
            raise KeyError(f"unknown row {label!r}") from exc
        start, end = self.indptr[position], self.indptr[position + 1]
        return dict(zip(self.indices[start:end], self.data[start:end], strict=True))

    def dot(self, label: str) -> float:
        row = self.row(label)
        return sum(row.values())

    def score(self, label: str, features: Mapping[int, float]) -> float:
        """Dot product between a row and a (text) feature vector."""

        row = self.row(label)
        return sum(weight * features.get(index, 0.0) for index, weight in row.items())

    def top_features(self, label: str, limit: int = 10) -> list[tuple[int, float]]:
        row = self.row(label)
        pairs = sorted(row.items(), key=lambda item: (-abs(item[1]), item[0]))
        return pairs[:limit]

    def memory_bytes(self) -> int:
        """Rough in-memory footprint: 8 bytes per value, 4 per index, 8 per indptr."""

        return 8 * len(self.data) + 4 * len(self.indices) + 8 * len(self.indptr)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": list(self.rows),
            "indptr": list(self.indptr),
            "indices": list(self.indices),
            "data": [round(value, 8) for value in self.data],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CSRTable:
        return cls(
            rows=tuple(str(row) for row in payload["rows"]),
            indptr=tuple(int(value) for value in payload["indptr"]),
            indices=tuple(int(value) for value in payload["indices"]),
            data=tuple(float(value) for value in payload["data"]),
        )

    def save(self, path: str) -> str:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, separators=(",", ":"))
        return path

    @classmethod
    def load(cls, path: str) -> CSRTable:
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


@dataclass
class AssociationBuilder:
    """Accumulates token/class counts, then emits a CSR table."""

    counts: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    documents: Counter = field(default_factory=Counter)

    def add(self, label: str, features: Mapping[int, float]) -> None:
        self.counts[label].update(features)
        self.documents[label] += 1

    def build(
        self,
        *,
        min_count: float = 1.0,
        max_features_per_row: int = 20_000,
        use_log_likelihood: bool = True,
    ) -> CSRTable:
        """Emit a table of class-conditioned weights.

        With ``use_log_likelihood`` each cell is a log-likelihood ratio: how much
        more often the feature appears with this class than across the corpus. That
        keeps values interpretable (a weight of 0 means "no evidence") and makes the
        gate's job well posed.
        """

        labels = sorted(self.counts)
        total_counts: Counter = Counter()
        for counter in self.counts.values():
            total_counts.update(counter)
        total_documents = sum(self.documents.values()) or 1
        total_volume = sum(total_counts.values()) or 1.0

        indices: list[int] = []
        data: list[float] = []
        indptr: list[int] = [0]

        for label in labels:
            row_counts = self.counts[label]
            row_volume = sum(row_counts.values()) or 1.0
            candidates = [
                (feature, count)
                for feature, count in row_counts.items()
                if count >= min_count
            ]
            candidates.sort(key=lambda pair: (-pair[1], pair[0]))
            candidates = candidates[:max_features_per_row]

            row: dict[int, float] = {}
            for feature, count in candidates:
                if use_log_likelihood:
                    p_feature_given_class = count / row_volume
                    p_feature = total_counts[feature] / total_volume
                    weight = math.log(p_feature_given_class / p_feature) if p_feature > 0 else 0.0
                else:
                    weight = count / row_volume
                row[feature] = round(weight, 8)

            for feature in sorted(row):
                indices.append(feature)
                data.append(row[feature])
            indptr.append(len(indices))

        return CSRTable(
            rows=tuple(labels),
            indptr=tuple(indptr),
            indices=tuple(indices),
            data=tuple(data),
        )


def build_class_associations(
    examples: Sequence[Any], encoder: Encoder, *, label_field: str = "labels"
) -> CSRTable:
    """Build a class-conditioned table from labelled examples.

    Only the text of each example is used; the table never sees a held-out split
    (the caller is responsible for passing the approved corpus, and the dataset
    manifest refuses to mark test splits as knowledge-eligible).
    """

    builder = AssociationBuilder()
    for example in examples:
        labels = getattr(example, label_field)
        vector = encoder.encode_one(getattr(example, "text"))
        features = dict(zip(vector.indices, vector.values, strict=True))
        for label in labels:
            builder.add(label, features)
    if not builder.counts:
        raise SparseTableError("no labelled examples: cannot build an association table")
    return builder.build()


def merge_tables(tables: Iterable[CSRTable]) -> CSRTable:
    """Union two tables that share a feature index space."""

    rows: dict[str, dict[int, float]] = {}
    order: list[str] = []
    for table in tables:
        for label in table.rows:
            if label not in rows:
                rows[label] = {}
                order.append(label)
            rows[label].update(table.row(label))

    indices: list[int] = []
    data: list[float] = []
    indptr: list[int] = [0]
    for label in order:
        for feature in sorted(rows[label]):
            indices.append(feature)
            data.append(rows[label][feature])
        indptr.append(len(indices))
    return CSRTable(tuple(order), tuple(indptr), tuple(indices), tuple(data))


__all__ = [
    "AssociationBuilder",
    "CSRTable",
    "SparseTableError",
    "build_class_associations",
    "merge_tables",
]
