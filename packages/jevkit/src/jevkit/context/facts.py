"""Typed fact store with provenance, correction semantics and isolation.

Facts live in SQLite per session (SPECS.md §16.3, §18.2). Three rules are enforced
here rather than by convention:

* a fact is never deleted on correction - it is marked superseded, so the audit
  trail shows what the engine believed at the time of each decision;
* a correction from a lower authority does not overwrite a higher one, and an
  equal-authority contradiction is reported as a conflict instead of silently
  winning;
* every query is scoped by ``session_id``, so two concurrent customers cannot see
  each other's facts even when they share a database file.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping

from ..calculations.quantity import Money

SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    kind TEXT NOT NULL,
    value_json TEXT NOT NULL,
    source_id TEXT NOT NULL,
    source_version INTEGER NOT NULL DEFAULT 0,
    authority INTEGER NOT NULL DEFAULT 0,
    window_index INTEGER NOT NULL DEFAULT 0,
    pattern TEXT NOT NULL DEFAULT '',
    evidence TEXT NOT NULL DEFAULT '',
    created_seq INTEGER NOT NULL,
    superseded_by INTEGER,
    superseded_seq INTEGER
);
CREATE INDEX IF NOT EXISTS facts_session_subject ON facts (session_id, subject, superseded_by);
CREATE TABLE IF NOT EXISTS calculations (
    session_id TEXT NOT NULL,
    name TEXT NOT NULL,
    expression TEXT NOT NULL,
    sequence INTEGER NOT NULL,
    PRIMARY KEY (session_id, name)
);
CREATE TABLE IF NOT EXISTS events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    sequence INTEGER NOT NULL,
    kind TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
"""


class FactStoreError(RuntimeError):
    """Raised when a fact operation violates a correction or isolation rule."""


@dataclass(frozen=True, slots=True)
class TypedFact:
    fact_id: int
    session_id: str
    subject: str
    kind: str
    value: Any
    source_id: str
    source_version: int
    authority: int
    window_index: int
    pattern: str
    evidence: str
    created_seq: int
    superseded_by: int | None = None
    superseded_seq: int | None = None

    @property
    def active(self) -> bool:
        return self.superseded_by is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "subject": self.subject,
            "kind": self.kind,
            "value": self.value.to_dict() if isinstance(self.value, Money) else self.value,
            "source_id": self.source_id,
            "source_version": self.source_version,
            "authority": self.authority,
            "window_index": self.window_index,
            "pattern": self.pattern,
            "evidence": self.evidence,
            "active": self.active,
            "superseded_by": self.superseded_by,
        }


@dataclass(frozen=True, slots=True)
class Correction:
    subject: str
    previous: TypedFact
    current: TypedFact
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "previous": self.previous.to_dict(),
            "current": self.current.to_dict(),
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class Conflict:
    subject: str
    facts: tuple[TypedFact, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"subject": self.subject, "facts": [fact.to_dict() for fact in self.facts]}


class FactStore:
    """SQLite-backed fact store scoped to one session."""

    def __init__(self, session_id: str, *, path: str = ":memory:") -> None:
        if not session_id:
            raise FactStoreError("a fact store needs a session id")
        self.session_id = session_id
        self.path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._connection.executescript(SCHEMA)
        self._connection.commit()
        self._sequence = self._max_sequence()

    # -- lifecycle -------------------------------------------------------
    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> FactStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- writing ---------------------------------------------------------
    def add(
        self,
        *,
        subject: str,
        kind: str,
        value: Any,
        source_id: str,
        source_version: int = 0,
        authority: int = 0,
        window_index: int = 0,
        pattern: str = "",
        evidence: str = "",
    ) -> tuple[TypedFact, Correction | None]:
        """Add a fact, applying correction semantics against the active fact."""

        active = self.active(subject)
        current = active[0] if active else None
        fact = self._insert(
            subject=subject,
            kind=kind,
            value=value,
            source_id=source_id,
            source_version=source_version,
            authority=authority,
            window_index=window_index,
            pattern=pattern,
            evidence=evidence,
        )

        if current is None:
            return fact, None

        if current.value == value:
            # agreeing evidence is not a correction; keep one active fact
            self._supersede(current.fact_id, fact.fact_id)
            self._log("fact_agreed", {"subject": subject, "fact_id": fact.fact_id})
            return fact, None

        if authority < current.authority:
            self._supersede(fact.fact_id, current.fact_id)
            self._log(
                "fact_rejected",
                {
                    "subject": subject,
                    "rejected_fact": fact.fact_id,
                    "kept_fact": current.fact_id,
                    "reason": "lower authority",
                },
            )
            raise FactStoreError(
                f"refusing to overwrite {subject!r} from {current.source_id!r} "
                f"(authority {current.authority}) with {source_id!r} (authority {authority})"
            )

        if authority == current.authority and current.source_id != source_id:
            # Two sources of the same standing disagree: keep both visible so the
            # caller can escalate instead of pretending one is right.
            self._log(
                "fact_conflict",
                {"subject": subject, "fact_ids": [current.fact_id, fact.fact_id]},
            )
            return fact, Correction(subject, current, fact, "conflict")

        self._supersede(current.fact_id, fact.fact_id)
        correction = Correction(subject, current, fact, "authority" if authority > current.authority else "correction")
        self._log("fact_corrected", correction.to_dict())
        return fact, correction

    # -- calculation definitions -----------------------------------------
    def save_calculations(self, definitions: Mapping[str, str]) -> None:
        """Persist derived formulas so a restart can resolve them again.

        A session that recovers its input facts but not the formulas those facts
        feed has recovered half of its state, which is the half that never shows up
        in a snapshot.
        """

        for sequence, (name, expression) in enumerate(definitions.items()):
            self._connection.execute(
                "INSERT INTO calculations (session_id, name, expression, sequence) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(session_id, name) DO UPDATE SET "
                "expression = excluded.expression, sequence = excluded.sequence",
                (self.session_id, name, expression, sequence),
            )
        self._connection.commit()

    def calculations(self) -> dict[str, str]:
        rows = self._connection.execute(
            "SELECT name, expression FROM calculations WHERE session_id = ? ORDER BY sequence, name",
            (self.session_id,),
        ).fetchall()
        return {name: expression for name, expression in rows}

    def supersede(self, fact_id: int, by_fact_id: int) -> None:
        self._supersede(fact_id, by_fact_id)

    # -- reading ---------------------------------------------------------
    def active(self, subject: str | None = None) -> list[TypedFact]:
        query = (
            "SELECT * FROM facts WHERE session_id = ? AND superseded_by IS NULL"
            + (" AND subject = ?" if subject else "")
            + " ORDER BY created_seq DESC"
        )
        params = (self.session_id, subject) if subject else (self.session_id,)
        return [self._row_to_fact(row) for row in self._connection.execute(query, params)]

    def history(self, subject: str) -> list[TypedFact]:
        rows = self._connection.execute(
            "SELECT * FROM facts WHERE session_id = ? AND subject = ? ORDER BY created_seq",
            (self.session_id, subject),
        )
        return [self._row_to_fact(row) for row in rows]

    def snapshot(self) -> dict[str, Any]:
        """Active facts as a plain mapping, newest authority wins."""

        snapshot: dict[str, Any] = {}
        for fact in sorted(self.active(), key=lambda item: (item.authority, item.created_seq)):
            snapshot[fact.subject] = fact.value
        return snapshot

    def conflicts(self) -> list[Conflict]:
        grouped: dict[str, list[TypedFact]] = {}
        for fact in self.active():
            grouped.setdefault(fact.subject, []).append(fact)
        conflicts: list[Conflict] = []
        for subject, facts in grouped.items():
            if len(facts) > 1 and len({_comparable(fact.value) for fact in facts}) > 1:
                conflicts.append(Conflict(subject, tuple(facts)))
        return conflicts

    def missing(self, required: list[str]) -> list[str]:
        present = {fact.subject for fact in self.active()}
        return [subject for subject in required if subject not in present]

    def events(self) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            "SELECT sequence, kind, payload_json FROM events WHERE session_id = ? ORDER BY sequence",
            (self.session_id,),
        )
        out: list[dict[str, Any]] = []
        for sequence, kind, payload in rows:
            out.append({"sequence": sequence, "kind": kind, "payload": json.loads(payload)})
        return out

    def count(self) -> int:
        (total,) = self._connection.execute(
            "SELECT COUNT(*) FROM facts WHERE session_id = ?", (self.session_id,)
        ).fetchone()
        return int(total)

    # -- internals -------------------------------------------------------
    def _insert(self, **fields: Any) -> TypedFact:
        self._sequence += 1
        cursor = self._connection.execute(
            "INSERT INTO facts (session_id, subject, kind, value_json, source_id, source_version,"
            " authority, window_index, pattern, evidence, created_seq)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                self.session_id,
                fields["subject"],
                fields["kind"],
                _serialise(fields["value"]),
                fields["source_id"],
                fields["source_version"],
                fields["authority"],
                fields["window_index"],
                fields["pattern"],
                fields["evidence"],
                self._sequence,
            ),
        )
        self._connection.commit()
        row = self._connection.execute(
            "SELECT * FROM facts WHERE fact_id = ?", (cursor.lastrowid,)
        ).fetchone()
        return self._row_to_fact(row)

    def _supersede(self, fact_id: int, by_fact_id: int) -> None:
        self._sequence += 1
        self._connection.execute(
            "UPDATE facts SET superseded_by = ?, superseded_seq = ? WHERE fact_id = ? AND session_id = ?",
            (by_fact_id, self._sequence, fact_id, self.session_id),
        )
        self._connection.commit()

    def _log(self, kind: str, payload: dict[str, Any]) -> None:
        self._connection.execute(
            "INSERT INTO events (session_id, sequence, kind, payload_json) VALUES (?, ?, ?, ?)",
            (self.session_id, self._sequence, kind, json.dumps(payload, default=str)),
        )
        self._connection.commit()

    def _max_sequence(self) -> int:
        row = self._connection.execute(
            "SELECT MAX(created_seq) FROM facts WHERE session_id = ?", (self.session_id,)
        ).fetchone()
        return int(row[0] or 0)

    def _row_to_fact(self, row: tuple[Any, ...]) -> TypedFact:
        (
            fact_id,
            session_id,
            subject,
            kind,
            value_json,
            source_id,
            source_version,
            authority,
            window_index,
            pattern,
            evidence,
            created_seq,
            superseded_by,
            superseded_seq,
        ) = row
        return TypedFact(
            fact_id=fact_id,
            session_id=session_id,
            subject=subject,
            kind=kind,
            value=_deserialise(value_json),
            source_id=source_id,
            source_version=source_version,
            authority=authority,
            window_index=window_index,
            pattern=pattern,
            evidence=evidence,
            created_seq=created_seq,
            superseded_by=superseded_by,
            superseded_seq=superseded_seq,
        )


def _serialise(value: Any) -> str:
    if isinstance(value, Money):
        return json.dumps({"__money__": True, **value.to_dict()})
    if isinstance(value, Decimal):
        return json.dumps({"__decimal__": True, "value": str(value)})
    return json.dumps(value, default=str)


def _deserialise(payload: str) -> Any:
    value = json.loads(payload)
    if isinstance(value, dict) and value.get("__money__"):
        return Money(Decimal(value["amount"]), value["currency"])
    if isinstance(value, dict) and value.get("__decimal__"):
        return Decimal(value["value"])
    return value


def _comparable(value: Any) -> str:
    if isinstance(value, Money):
        return f"{value.currency}:{value.rounded(2).amount}"
    return repr(value)


__all__ = ["Conflict", "Correction", "FactStore", "FactStoreError", "TypedFact"]
