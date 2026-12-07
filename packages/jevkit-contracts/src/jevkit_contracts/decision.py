"""Decision requests: what a caller asks the engine to decide.

The request is intentionally not a prompt. It is a *question with candidate
decisions*, which is the representation the question-conditioned head is
trained against (SPECS.md §12.2).
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from .validation import (
    Issue,
    SchemaError,
    reject_unknown_keys,
    require_str,
    require_str_sequence,
    raise_if_issues,
)

MAX_QUESTION_CHARS = 4_096
MAX_CONTEXT_CHARS = 200_000
MAX_CHOICES = 255
"""Candidate cap, aligned with the SystemOne contract this deployment also serves.

It was 64, which was a Jevkit-only limit: a Jev client may legally send 255 choice
names, so a document that the protocol allows was refused by the implementation
claiming to speak it. The cost of scoring 255 candidates instead of 64 is 255
cheap projections per request (the text is encoded once), which is the same order
as the candidate batching the feature builder already does.
"""
MAX_CHOICE_CHARS = 128
MAX_DESCRIPTION_CHARS = 512
"""A candidate description is a sentence, not a document: it is scored against
the question, and a page of prose would be truncated by the encoder anyway."""

_REQUEST_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
_REASON_CODE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")


def new_request_id() -> str:
    """Deterministic-shaped, collision-safe request identifier."""

    return f"req_{uuid.uuid4().hex[:12]}"


class DecisionType(str, Enum):
    """Supported decision shapes (SPECS.md §12.3)."""

    BINARY = "binary"
    SINGLE_LABEL = "single_label"
    MULTI_LABEL = "multi_label"
    ORDINAL = "ordinal"
    RANKING = "ranking"
    ENTAILMENT = "entailment"
    TOOL_SELECTION = "tool_selection"
    NUMERICAL_COMPARISON = "numerical_comparison"
    ABSTENTION = "abstention"

    @property
    def allows_multiple_outputs(self) -> bool:
        return self in {
            DecisionType.MULTI_LABEL,
            DecisionType.RANKING,
        }


class ReasonCode(str, Enum):
    """Canonical reason codes.

    Free-form uppercase codes are also accepted by the contract, but anything
    that can be emitted by the runtime itself is listed here so that downstream
    dashboards do not have to guess at spelling.
    """

    # abstention / escalation
    MISSING_REQUIRED_INFORMATION = "MISSING_REQUIRED_INFORMATION"
    AMBIGUOUS_INPUT = "AMBIGUOUS_INPUT"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    HUMAN_REVIEW_REQUIRED = "HUMAN_REVIEW_REQUIRED"

    # governance
    MANDATORY_POLICY_BLOCKED = "MANDATORY_POLICY_BLOCKED"
    POLICY_LIMIT_EXCEEDED = "POLICY_LIMIT_EXCEEDED"
    AUTHORITATIVE_FACT_OVERRIDE = "AUTHORITATIVE_FACT_OVERRIDE"
    CALCULATION_REQUIRED = "CALCULATION_REQUIRED"
    CALCULATION_FAILED = "CALCULATION_FAILED"

    # knowledge
    KNOWLEDGE_APPLIED = "KNOWLEDGE_APPLIED"
    KNOWLEDGE_STALE = "KNOWLEDGE_STALE"
    KNOWLEDGE_CONFLICT = "KNOWLEDGE_CONFLICT"

    # operations
    MODEL_NOT_CALIBRATED = "MODEL_NOT_CALIBRATED"
    DEGRADED_BACKBONE = "DEGRADED_BACKBONE"


def validate_reason_codes(codes: tuple[str, ...]) -> tuple[str, ...]:
    issues: list[Issue] = []
    for index, code in enumerate(codes):
        if not _REASON_CODE.match(code):
            issues.append(
                Issue(
                    f"reason_codes[{index}]",
                    "must be an uppercase token such as POLICY_LIMIT_EXCEEDED",
                )
            )
    raise_if_issues(issues)
    seen: dict[str, None] = {}
    for code in codes:
        seen.setdefault(code, None)
    return tuple(seen)


@dataclass(frozen=True, slots=True)
class DecisionRequest:
    """A single decision request.

    ``choices`` are candidate decisions supplied at call time. Nothing about
    them is baked into the model, which is what makes task-zero-shot decisions
    possible (SPECS.md §8).

    ``descriptions`` is optional and keyed by candidate name: a candidate the
    model has never seen is only as meaningful as the sentence that explains it
    ("FRAUD: unauthorised transactions, stolen cards"). When a candidate has a
    description, that sentence - not the name - is what the model scores, so two
    deployments that call the same concept PAYMENTS and BILLING still answer alike.
    """

    question: str
    choices: tuple[str, ...]
    context: str = ""
    decision_type: DecisionType = DecisionType.SINGLE_LABEL
    request_id: str = field(default_factory=new_request_id)
    session_id: str | None = None
    ordinal_scale: tuple[str, ...] | None = None
    descriptions: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # ``None`` means "I have no identifier for this", not "answer me without
        # one": every response must carry the request id it belongs to
        # (SPECS.md §10), so a request that arrives without one is assigned one
        # here rather than failing later inside the response contract.
        if self.request_id is None:
            object.__setattr__(self, "request_id", new_request_id())
        self.validate()

    # -- validation ------------------------------------------------------
    def validate(self) -> None:
        issues: list[Issue] = []

        require_str(self.question, "question", issues, max_length=MAX_QUESTION_CHARS)
        if isinstance(self.context, str) and len(self.context) > MAX_CONTEXT_CHARS:
            issues.append(Issue("context", f"must be at most {MAX_CONTEXT_CHARS} characters"))

        if not isinstance(self.choices, (tuple, list)):
            issues.append(Issue("choices", "expected a list of strings"))
            choices: tuple[str, ...] = ()
        else:
            choices = tuple(self.choices)
        if len(choices) < 2:
            issues.append(Issue("choices", "at least two candidate decisions are required"))
        if len(choices) > MAX_CHOICES:
            issues.append(Issue("choices", f"at most {MAX_CHOICES} candidates are supported"))

        seen: dict[str, str] = {}
        for index, choice in enumerate(choices):
            if not isinstance(choice, str):
                issues.append(Issue(f"choices[{index}]", "expected a string"))
                continue
            text = choice.strip()
            if not text:
                issues.append(Issue(f"choices[{index}]", "must not be empty"))
                continue
            if len(text) > MAX_CHOICE_CHARS:
                issues.append(Issue(f"choices[{index}]", f"at most {MAX_CHOICE_CHARS} characters"))
            key = _choice_key(text)
            if key in seen:
                issues.append(
                    Issue(f"choices[{index}]", f"duplicates candidate {seen[key]!r} (matched {text!r})")
                )
            else:
                seen[key] = text

        if not isinstance(self.decision_type, DecisionType):
            try:
                object.__setattr__(self, "decision_type", DecisionType(str(self.decision_type)))
            except ValueError:
                issues.append(
                    Issue(
                        "decision_type",
                        f"unsupported decision type {self.decision_type!r}",
                    )
                )

        if not isinstance(self.request_id, str):
            issues.append(Issue("request_id", "expected a string"))
        elif not _REQUEST_ID.match(self.request_id):
            issues.append(Issue("request_id", "must match [A-Za-z0-9_.:-]{1,64}"))

        if self.decision_type is DecisionType.ORDINAL and self.ordinal_scale is not None:
            issues.extend(self._validate_ordinal_scale(choices))

        if not isinstance(self.descriptions, Mapping):
            issues.append(Issue("descriptions", "expected an object keyed by candidate"))
        else:
            unknown = [key for key in self.descriptions if key not in choices]
            if unknown:
                # Silently dropping it would mean the caller believing a sentence
                # shaped the answer when nothing was scored with it.
                issues.append(
                    Issue(
                        "descriptions",
                        f"describes candidates that were not offered: {sorted(unknown)!r}",
                    )
                )
            for key, value in self.descriptions.items():
                if not isinstance(value, str):
                    issues.append(Issue(f"descriptions[{key}]", "expected a string"))
                elif not value.strip():
                    issues.append(Issue(f"descriptions[{key}]", "must not be empty"))
                elif len(value) > MAX_DESCRIPTION_CHARS:
                    issues.append(
                        Issue(
                            f"descriptions[{key}]",
                            f"at most {MAX_DESCRIPTION_CHARS} characters",
                        )
                    )

        if not isinstance(self.metadata, Mapping):
            issues.append(Issue("metadata", "expected an object"))

        raise_if_issues(issues)

    def _validate_ordinal_scale(self, choices: tuple[str, ...]) -> list[Issue]:
        issues: list[Issue] = []
        scale = tuple(self.ordinal_scale or ())
        if len(scale) < 2:
            issues.append(Issue("ordinal_scale", "an ordinal decision needs at least two levels"))
        if len(set(scale)) != len(scale):
            issues.append(Issue("ordinal_scale", "levels must be distinct"))
        missing = [choice for choice in choices if choice not in scale]
        if missing:
            issues.append(
                Issue("ordinal_scale", f"levels must cover every candidate, missing {missing!r}")
            )
        return issues

    # -- serialisation ---------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": _schema_version(),
            "request_id": self.request_id,
            "question": self.question,
            "context": self.context,
            "choices": list(self.choices),
            "decision_type": self.decision_type.value,
        }
        if self.session_id is not None:
            payload["session_id"] = self.session_id
        if self.ordinal_scale is not None:
            payload["ordinal_scale"] = list(self.ordinal_scale)
        if self.descriptions:
            payload["descriptions"] = dict(self.descriptions)
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> DecisionRequest:
        issues: list[Issue] = []
        mapping = payload if isinstance(payload, Mapping) else {}
        if not isinstance(payload, Mapping):
            raise SchemaError([Issue("", "expected an object")])
        reject_unknown_keys(
            mapping,
            {
                "schema_version",
                "request_id",
                "question",
                "context",
                "choices",
                "decision_type",
                "session_id",
                "ordinal_scale",
                "descriptions",
                "metadata",
            },
            "",
            issues,
        )
        raise_if_issues(issues)

        question = require_str(mapping.get("question"), "question", issues, max_length=MAX_QUESTION_CHARS)
        context = mapping.get("context", "")
        require_str(context, "context", issues, allow_empty=True, max_length=MAX_CONTEXT_CHARS)
        choices = require_str_sequence(mapping.get("choices"), "choices", issues, max_items=MAX_CHOICES)
        if choices is not None and len(choices) < 2:
            issues.append(Issue("choices", "at least two candidate decisions are required"))
        request_id = mapping.get("request_id")
        if request_id is not None:
            require_str(request_id, "request_id", issues)
        session_id = mapping.get("session_id")
        if session_id is not None:
            require_str(session_id, "session_id", issues)
        scale = mapping.get("ordinal_scale")
        if scale is not None:
            scale = require_str_sequence(scale, "ordinal_scale", issues, max_items=MAX_CHOICES)
        descriptions = mapping.get("descriptions", {})
        if not isinstance(descriptions, Mapping):
            issues.append(Issue("descriptions", "expected an object keyed by candidate"))
            descriptions = {}
        metadata = mapping.get("metadata", {})
        if not isinstance(metadata, Mapping):
            issues.append(Issue("metadata", "expected an object"))
        decision_type_raw = mapping.get("decision_type", DecisionType.SINGLE_LABEL.value)
        try:
            decision_type = DecisionType(str(decision_type_raw))
        except ValueError:
            issues.append(Issue("decision_type", f"unsupported decision type {decision_type_raw!r}"))
            decision_type = DecisionType.SINGLE_LABEL

        raise_if_issues(issues)

        kwargs: dict[str, Any] = {
            "question": question,
            "context": context,
            "choices": choices or (),
            "decision_type": decision_type,
            "descriptions": dict(descriptions),
            "metadata": dict(metadata or {}),
        }
        if request_id is not None:
            kwargs["request_id"] = request_id
        if session_id is not None:
            kwargs["session_id"] = session_id
        if scale is not None:
            kwargs["ordinal_scale"] = tuple(scale)
        return cls(**kwargs)

    # -- conveniences ----------------------------------------------------
    @property
    def text(self) -> str:
        """Encoder input for the shared (question + context) representation."""

        if self.context:
            return f"{self.question}\n\n{self.context}"
        return self.question

    def with_request_id(self, request_id: str) -> DecisionRequest:
        return DecisionRequest(
            question=self.question,
            choices=self.choices,
            context=self.context,
            decision_type=self.decision_type,
            request_id=request_id,
            session_id=self.session_id,
            ordinal_scale=self.ordinal_scale,
            metadata=dict(self.metadata),
        )


def _choice_key(choice: str) -> str:
    return re.sub(r"[\s_\-]+", " ", choice).strip().lower()


def _schema_version() -> str:
    from . import SCHEMA_VERSION

    return SCHEMA_VERSION


__all__ = [
    "DecisionRequest",
    "DecisionType",
    "ReasonCode",
    "MAX_CHOICES",
    "MAX_CHOICE_CHARS",
    "MAX_CONTEXT_CHARS",
    "MAX_QUESTION_CHARS",
    "new_request_id",
    "validate_reason_codes",
]
