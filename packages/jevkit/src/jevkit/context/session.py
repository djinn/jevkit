"""Streaming sessions: windows in, typed facts and recalculated decisions out.

A session is the unit of stateful intelligence. It consumes text incrementally,
extracts facts, applies correction semantics, updates a deterministic calculation
engine and reports what changed. It never asks the neural model to remember
anything: the model sees one window at a time and the *facts* carry the state.

Isolation is structural. Each session owns a fact store scoped by ``session_id``, so
two customers sharing a database file cannot read each other's facts
(SPECS.md §19.3, "two customers processed concurrently: complete state isolation").
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from jevkit_contracts.decision import ReasonCode
from jevkit_contracts.response import Evidence

from ..calculations.engine import CalculationEngine, CalculationError
from ..calculations.quantity import Money
from .extraction import ExtractedFact, extract_facts
from .facts import Conflict, Correction, FactStore, FactStoreError, TypedFact
from .tokens import Window, sliding_windows

CRITICAL_AUTHORITY = 10
"""Facts at or above this authority are never evicted from a retrieval window."""


@dataclass(frozen=True, slots=True)
class WindowConfig:
    window_tokens: int = 2_048
    overlap_tokens: int = 256
    max_active_facts: int = 64
    persist: bool = True

    def __post_init__(self) -> None:
        if self.window_tokens <= 0:
            raise ValueError("window_tokens must be positive")
        if not 0 <= self.overlap_tokens < self.window_tokens:
            raise ValueError("overlap_tokens must be in [0, window_tokens)")
        if self.max_active_facts <= 0:
            raise ValueError("max_active_facts must be positive")


@dataclass(frozen=True, slots=True)
class ContextUpdate:
    """What one append changed. This is the record an audit reads."""

    session_id: str
    windows: tuple[Window, ...]
    facts_added: tuple[TypedFact, ...]
    corrections: tuple[Correction, ...]
    conflicts: tuple[Conflict, ...]
    rejected: tuple[dict[str, Any], ...]
    recalculated: dict[str, Any]
    stale_calculations: tuple[str, ...]
    missing_facts: tuple[str, ...]
    reason_codes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "windows": [window.to_dict() for window in self.windows],
            "facts_added": [fact.to_dict() for fact in self.facts_added],
            "corrections": [correction.to_dict() for correction in self.corrections],
            "conflicts": [conflict.to_dict() for conflict in self.conflicts],
            "rejected": list(self.rejected),
            "recalculated": {
                name: value.to_dict() if isinstance(value, Money) else value
                for name, value in self.recalculated.items()
            },
            "stale_calculations": list(self.stale_calculations),
            "missing_facts": list(self.missing_facts),
            "reason_codes": list(self.reason_codes),
        }

    @property
    def evidence(self) -> tuple[Evidence, ...]:
        return tuple(
            Evidence(source_id=fact.source_id, version=fact.source_version, quote=fact.evidence)
            for fact in self.facts_added
        )


@dataclass
class Session:
    session_id: str
    store: FactStore
    config: WindowConfig = field(default_factory=WindowConfig)
    calculations: CalculationEngine = field(default_factory=CalculationEngine)
    required_facts: tuple[str, ...] = ()
    window_index: int = 0
    _document_tokens: int = 0

    def __post_init__(self) -> None:
        if self.store.session_id != self.session_id:
            raise ValueError(
                f"fact store belongs to {self.store.session_id!r}, not {self.session_id!r}"
            )
        if self.config.persist:
            self._restore_calculations()

    # -- streaming -------------------------------------------------------
    def append(
        self,
        text: str,
        *,
        source_id: str = "document",
        source_version: int = 0,
        authority: int = 0,
        window_tokens: int | None = None,
    ) -> ContextUpdate:
        windows = list(
            sliding_windows(
                text,
                window_tokens=window_tokens or self.config.window_tokens,
                overlap_tokens=self.config.overlap_tokens,
            )
        )

        facts_added: list[TypedFact] = []
        corrections: list[Correction] = []
        rejected: list[dict[str, Any]] = []
        reason_codes: list[str] = []

        for window in windows:
            self.window_index += 1
            self._document_tokens += window.token_count
            for extracted in extract_facts(window.text):
                outcome = self._apply(
                    extracted,
                    source_id=source_id,
                    source_version=source_version,
                    authority=authority,
                    window_index=self.window_index,
                )
                if isinstance(outcome, Correction):
                    corrections.append(outcome)
                    facts_added.append(outcome.current)
                elif isinstance(outcome, TypedFact):
                    facts_added.append(outcome)
                else:
                    rejected.append(outcome)

        self._persist_calculations()
        stale = self.calculations.stale_names()
        recalculated = self._sync_calculations()
        conflicts = tuple(self.store.conflicts())
        missing = tuple(self.store.missing(list(self.required_facts)))

        if conflicts:
            reason_codes.append(ReasonCode.CONFLICTING_EVIDENCE.value)
        if missing:
            reason_codes.append(ReasonCode.MISSING_REQUIRED_INFORMATION.value)
        if corrections:
            reason_codes.append(ReasonCode.AUTHORITATIVE_FACT_OVERRIDE.value)

        return ContextUpdate(
            session_id=self.session_id,
            windows=tuple(windows),
            facts_added=tuple(facts_added),
            corrections=tuple(corrections),
            conflicts=conflicts,
            rejected=tuple(rejected),
            recalculated=recalculated,
            stale_calculations=stale,
            missing_facts=missing,
            reason_codes=tuple(_dedupe(reason_codes)),
        )

    def define_calculation(self, name: str, expression: str) -> None:
        """Define a derived value and persist the formula with the session.

        Callers can also reach ``session.calculations.define`` directly, and an
        append will persist whatever is defined by then; this method is the path
        that makes the formula durable at the moment it is authored.
        """

        self.calculations.define(name, expression)
        self._persist_calculations()

    # -- reading ---------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        return self.store.snapshot()

    def active_facts(self, limit: int | None = None) -> list[TypedFact]:
        """Most relevant active facts, bounded for a decision window.

        Critical facts (high authority) are always returned even when the cap would
        exclude them; SPECS.md §18.3 says critical fact eviction is disabled unless
        explicitly superseded.
        """

        facts = self.store.active()
        cap = limit if limit is not None else self.config.max_active_facts
        critical = [fact for fact in facts if fact.authority >= CRITICAL_AUTHORITY]
        others = [fact for fact in facts if fact.authority < CRITICAL_AUTHORITY][: max(cap - len(critical), 0)]
        return critical + others

    def fact_snapshot_for_decision(self) -> dict[str, Any]:
        """Facts as plain values for a decision request's metadata."""

        return {
            fact.subject: fact.value
            for fact in sorted(self.active_facts(), key=lambda item: item.created_seq)
        }

    def missing(self) -> tuple[str, ...]:
        return tuple(self.store.missing(list(self.required_facts)))

    def state(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "window_index": self.window_index,
            "document_tokens": self._document_tokens,
            "facts": [fact.to_dict() for fact in self.store.active()],
            "conflicts": [conflict.to_dict() for conflict in self.store.conflicts()],
            "calculations": {
                name: value.to_dict() if isinstance(value, Money) else value
                for name, value in self.calculations.evaluate_all().items()
            },
            "history": list(self.calculations.history_entries()),
            "missing_facts": list(self.missing()),
        }

    def close(self) -> None:
        self.store.close()

    # -- internals -------------------------------------------------------
    def _apply(
        self,
        extracted: ExtractedFact,
        *,
        source_id: str,
        source_version: int,
        authority: int,
        window_index: int,
    ) -> TypedFact | Correction | dict[str, Any]:
        try:
            fact, correction = self.store.add(
                subject=extracted.subject,
                kind=extracted.kind,
                value=extracted.value,
                source_id=source_id,
                source_version=source_version,
                authority=authority,
                window_index=window_index,
                pattern=extracted.pattern,
                evidence=extracted.evidence,
            )
        except FactStoreError as exc:
            return {
                "subject": extracted.subject,
                "value": extracted.to_dict()["value"],
                "reason": str(exc),
            }
        return correction if correction is not None else fact

    def _sync_calculations(self) -> dict[str, Any]:
        """Feed authoritative facts into the calculation engine and recompute."""

        updated: dict[str, Any] = {}
        for fact in self.store.active():
            if fact.kind not in {"money", "percentage", "boolean", "number"}:
                continue
            value = fact.value
            if isinstance(value, Decimal):
                value = float(value)
            try:
                self.calculations.set(
                    fact.subject,
                    value,
                    source=fact.source_id,
                    authority=fact.authority,
                    resolve_conflict=True,
                )
            except (CalculationError, ValueError):
                # A fact that cannot be a calculation input (a name clash, a
                # currency mismatch) must not take the session down.
                continue
        try:
            for name in self.calculations.recalculate():
                updated[name] = self.calculations.value(name)
        except CalculationError:
            # A formula can reference a fact this session has not seen yet; the
            # value stays stale until it arrives rather than failing the update.
            pass
        return updated

    def _persist_calculations(self) -> None:
        definitions = self.calculations.definitions()
        if definitions:
            self.store.save_calculations(definitions)

    def _restore_calculations(self) -> None:
        """Re-attach the formulas a previous process authored, then the inputs.

        Formulas are restored first so that the recalculation triggered by the
        facts has something to compute; doing it the other way round would leave
        every derived value stale on the first append after a restart.
        """

        for name, expression in self.store.calculations().items():
            try:
                self.calculations.define(name, expression)
            except CalculationError:
                # A stored formula that no longer parses must not stop the session
                # from starting; it surfaces as a missing value instead.
                continue
        self._sync_calculations()


@dataclass
class SessionRegistry:
    """Creates, stores and isolates sessions."""

    path: str = ":memory:"
    config: WindowConfig = field(default_factory=WindowConfig)
    required_facts: tuple[str, ...] = ()
    sessions: dict[str, Session] = field(default_factory=dict)

    def create(self, session_id: str | None = None, *, required_facts: tuple[str, ...] | None = None) -> Session:
        identifier = session_id or f"sess_{uuid.uuid4().hex[:12]}"
        if identifier in self.sessions:
            return self.sessions[identifier]
        store = FactStore(identifier, path=self.path if self.config.persist else ":memory:")
        session = Session(
            session_id=identifier,
            store=store,
            config=self.config,
            required_facts=required_facts if required_facts is not None else self.required_facts,
        )
        self.sessions[identifier] = session
        return session

    def get(self, session_id: str) -> Session:
        return self.create(session_id)

    def restore(self, session_id: str) -> Session:
        """Reattach to a persisted session after a restart."""

        store = FactStore(session_id, path=self.path)
        session = Session(
            session_id=session_id,
            store=store,
            config=self.config,
            required_facts=self.required_facts,
        )
        self.sessions[session_id] = session
        return session

    def delete(self, session_id: str) -> bool:
        session = self.sessions.pop(session_id, None)
        if session is None:
            return False
        session.close()
        return True

    def list_sessions(self) -> tuple[str, ...]:
        return tuple(sorted(self.sessions))


def _dedupe(values: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for value in values:
        seen.setdefault(value, None)
    return list(seen)


__all__ = [
    "CRITICAL_AUTHORITY",
    "ContextUpdate",
    "Session",
    "SessionRegistry",
    "WindowConfig",
]
