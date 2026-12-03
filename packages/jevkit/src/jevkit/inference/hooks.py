"""Extension points the inference engine calls, and nothing else.

The engine itself is deliberately ignorant of compiled knowledge, mandatory
policies and deterministic calculations. It scores candidates and applies
calibration. Everything else arrives as a hook, which keeps the precedence rules of
SPECS.md §31 explicit instead of scattered through the scoring path.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from jevkit_contracts.decision import DecisionRequest
from jevkit_contracts.response import DecisionResponse, Evidence


@dataclass(frozen=True, slots=True)
class KnowledgeEffect:
    """What retrieving compiled knowledge did to a decision.

    ``score_delta`` is added to the neural scores *before* the softmax, which is
    how a learned gate expresses "this fact makes ESCALATE more likely". Evidence
    must reference real compiled artefacts; an empty tuple means nothing was
    retrieved, which is a legitimate outcome.
    """

    score_delta: tuple[float, ...] = ()
    evidence: tuple[Evidence, ...] = ()
    reason_codes: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GovernanceOverride:
    """A decision imposed above the neural layer.

    Precedence: mandatory constraint > authoritative fact > calculation >
    neural score (SPECS.md §31.1). An override exists so that a policy cannot be
    outvoted by a confident model.
    """

    decision: str | None
    reason_codes: tuple[str, ...]
    confidence: float = 1.0
    evidence: tuple[Evidence, ...] = ()
    calculations: dict[str, Any] = field(default_factory=dict)
    abstain: bool = False
    explanation: str = ""


@runtime_checkable
class KnowledgeProvider(Protocol):
    version: int

    def effect(
        self, request: DecisionRequest, scores: Sequence[float], *, labels: Sequence[str]
    ) -> KnowledgeEffect:
        """Return score adjustments and evidence for this request."""
        ...


@runtime_checkable
class GovernanceProvider(Protocol):
    def enforce(
        self, request: DecisionRequest, response: DecisionResponse
    ) -> GovernanceOverride | None:
        """Return an override when a rule outranks the neural decision, else None."""
        ...


__all__ = [
    "GovernanceOverride",
    "GovernanceProvider",
    "KnowledgeEffect",
    "KnowledgeProvider",
]
