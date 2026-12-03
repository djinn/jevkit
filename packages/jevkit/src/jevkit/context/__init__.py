"""Stateful context: sliding windows, typed facts, corrections, sessions."""

from __future__ import annotations

from .extraction import ExtractedFact, extract_facts
from .facts import Conflict, Correction, FactStore, FactStoreError, TypedFact
from .session import (
    CRITICAL_AUTHORITY,
    ContextUpdate,
    Session,
    SessionRegistry,
    WindowConfig,
)
from .tokens import Window, count_tokens, sliding_windows, tokenize

__all__ = [
    "CRITICAL_AUTHORITY",
    "Conflict",
    "ContextUpdate",
    "Correction",
    "ExtractedFact",
    "FactStore",
    "FactStoreError",
    "Session",
    "SessionRegistry",
    "TypedFact",
    "Window",
    "WindowConfig",
    "count_tokens",
    "extract_facts",
    "sliding_windows",
    "tokenize",
]
