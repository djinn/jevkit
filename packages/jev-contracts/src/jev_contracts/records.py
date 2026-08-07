"""Labelled decision examples.

One record type is shared by the benchmark runner, the training harness and the
knowledge compiler. When a field is missing, it stays missing - nothing here
infers labels, and a record without a label is a *test* record, not a guess.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Mapping

from .decision import DecisionRequest, DecisionType
from .validation import (
    Issue,
    SchemaError,
    reject_unknown_keys,
    require_str,
    require_str_sequence,
    raise_if_issues,
)


@dataclass(frozen=True, slots=True)
class DecisionExample:
    id: str
    question: str
    labels: tuple[str, ...]
    context: str = ""
    choices: tuple[str, ...] | None = None
    """Candidate decisions, when the source dataset defines a closed label set."""

    group: str | None = None
    """Leakage-control key (customer, document, conversation). Never trained on
    across a split boundary."""

    occurred_at: str | None = None
    """ISO-8601 timestamp, used for temporal splits where the source has one."""

    decision_type: DecisionType = DecisionType.SINGLE_LABEL
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        issues: list[Issue] = []
        require_str(self.id, "id", issues)
        require_str(self.question, "question", issues)
        if not self.labels:
            issues.append(Issue("labels", "at least one label is required"))
        for index, label in enumerate(self.labels):
            require_str(label, f"labels[{index}]", issues)
        if self.choices is not None:
            if len(self.choices) < 2:
                issues.append(Issue("choices", "at least two candidates are required"))
            missing = [label for label in self.labels if label not in self.choices]
            if missing:
                issues.append(Issue("labels", f"labels not present in choices: {missing!r}"))
        if not isinstance(self.decision_type, DecisionType):
            try:
                object.__setattr__(self, "decision_type", DecisionType(str(self.decision_type)))
            except ValueError:
                issues.append(Issue("decision_type", f"unsupported type {self.decision_type!r}"))
        raise_if_issues(issues)

    @property
    def label(self) -> str:
        """Primary label. Multi-label records should read ``labels`` instead."""

        return self.labels[0]

    @property
    def text(self) -> str:
        return f"{self.question}\n\n{self.context}" if self.context else self.question

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "question": self.question,
            "context": self.context,
            "labels": list(self.labels),
            "decision_type": self.decision_type.value,
        }
        if self.choices is not None:
            payload["choices"] = list(self.choices)
        if self.group is not None:
            payload["group"] = self.group
        if self.occurred_at is not None:
            payload["occurred_at"] = self.occurred_at
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> DecisionExample:
        if not isinstance(payload, Mapping):
            raise SchemaError([Issue("", "expected an object")])
        issues: list[Issue] = []
        reject_unknown_keys(
            payload,
            {
                "id",
                "question",
                "context",
                "labels",
                "label",
                "choices",
                "group",
                "occurred_at",
                "decision_type",
                "metadata",
            },
            "",
            issues,
        )
        raise_if_issues(issues)

        raw_labels = payload.get("labels")
        if raw_labels is None and payload.get("label") is not None:
            raw_labels = [payload["label"]]
        labels = require_str_sequence(raw_labels, "labels", issues)
        choices = payload.get("choices")
        if choices is not None:
            choices = require_str_sequence(choices, "choices", issues)
        metadata = payload.get("metadata") or {}
        if not isinstance(metadata, Mapping):
            issues.append(Issue("metadata", "expected an object"))
        raise_if_issues(issues)

        return cls(
            id=str(payload.get("id", "")),
            question=str(payload.get("question", "")),
            context=str(payload.get("context") or ""),
            labels=labels or (),
            choices=choices,
            group=payload.get("group"),
            occurred_at=payload.get("occurred_at"),
            decision_type=_decision_type(payload.get("decision_type")),
            metadata=dict(metadata),
        )

    @classmethod
    def from_csv_row(cls, row: Mapping[str, str], *, id_prefix: str = "ex") -> DecisionExample:
        """Build from a CSV row of ``question,context,label`` (SPECS.md §14.1)."""

        row_id = (row.get("id") or "").strip()
        labels = row.get("label") or row.get("labels") or ""
        return cls(
            id=row_id or f"{id_prefix}_{_stable_id(row.get('question', ''), row.get('context', ''))}",
            question=(row.get("question") or "").strip(),
            context=(row.get("context") or "").strip(),
            labels=tuple(part.strip() for part in labels.split("|") if part.strip()),
            group=(row.get("group") or None),
            occurred_at=(row.get("occurred_at") or None),
        )

    def as_request(self, *, choices: tuple[str, ...] | None = None) -> DecisionRequest:
        candidates = choices or self.choices
        if candidates is None:
            raise ValueError(
                "cannot build a decision request without candidate choices; "
                "pass choices= or set them on the example"
            )
        return DecisionRequest(
            question=self.question,
            context=self.context,
            choices=candidates,
            decision_type=self.decision_type,
        )


def _decision_type(value: Any) -> DecisionType:
    if value is None:
        return DecisionType.SINGLE_LABEL
    return DecisionType(str(value))


def _stable_id(question: str, context: str) -> str:
    """Deterministic record id.

    ``hash()`` is salted per process, which would make manifests unstable across
    runs. Reproducibility is a product claim (SPECS.md §10.2), so record ids use
    a content digest instead.
    """

    digest = hashlib.sha1(f"{question}\x00{context}".encode("utf-8")).hexdigest()
    return digest[:10]


__all__ = ["DecisionExample"]
