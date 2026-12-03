"""Sparse, class-conditioned knowledge tables."""

from __future__ import annotations

from .csr import (
    AssociationBuilder,
    CSRTable,
    SparseTableError,
    build_class_associations,
    merge_tables,
)

__all__ = [
    "AssociationBuilder",
    "CSRTable",
    "SparseTableError",
    "build_class_associations",
    "merge_tables",
]
