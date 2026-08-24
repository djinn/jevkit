"""Knowledge extraction from approved source material."""

from __future__ import annotations

from .sources import (
    SUPPORTED_SUFFIXES,
    SourcedFact,
    SourceDocument,
    SourceError,
    canonicalize,
    extract_sourced_facts,
    iter_chunks,
    read_sources,
    terminology_mappings,
)

__all__ = [
    "SUPPORTED_SUFFIXES",
    "SourceDocument",
    "SourceError",
    "SourcedFact",
    "canonicalize",
    "extract_sourced_facts",
    "iter_chunks",
    "read_sources",
    "terminology_mappings",
]
