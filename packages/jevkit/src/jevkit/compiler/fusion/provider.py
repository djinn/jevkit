"""Compiled knowledge as an inference-time provider.

Wires an artifact into the engine through the ``KnowledgeProvider`` hook: retrieve
class-conditioned evidence from the sparse table, gate it, and cite the facts that
mention the same subjects as the input. Nothing here writes to the neural model -
that is the entire claim of the compiler.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from jevkit_contracts.decision import DecisionRequest, ReasonCode
from jevkit_contracts.response import Evidence

from ...backbone.base import Encoder
from ...context.extraction import extract_facts
from ...inference.hooks import KnowledgeEffect
from ..artifact import KnowledgeArtifact
from ..fusion.gate import LearnedGate


@dataclass
class CompiledKnowledgeProvider:
    """Retrieval + gating over a compiled artifact."""

    artifact: KnowledgeArtifact
    encoder: Encoder
    gate: LearnedGate = field(default_factory=LearnedGate)
    enabled: bool = True
    max_evidence: int = 4

    @property
    def version(self) -> int:
        return self.artifact.version

    def knowledge_scores(self, text: str, labels: list[str]) -> dict[str, float]:
        vector = self.encoder.encode_one(text)
        features = dict(zip(vector.indices, vector.values, strict=True))
        return {label: self.artifact.table.score(label, features) for label in labels}

    def matched_facts(self, text: str) -> tuple[Evidence, ...]:
        """Facts whose subject appears in the request text, cited with provenance."""

        subjects = {fact.subject for fact in extract_facts(text)}
        cited: list[Evidence] = []
        for fact in self.artifact.facts:
            if fact.fact.subject not in subjects:
                continue
            cited.append(
                Evidence(
                    source_id=fact.source_id,
                    version=fact.source_version,
                    quote=fact.fact.evidence or None,
                    span=fact.fact.span,
                )
            )
        return tuple(cited[: self.max_evidence])

    def effect(
        self, request: DecisionRequest, scores: list[float], *, labels: list[str]
    ) -> KnowledgeEffect:
        if not self.enabled:
            return KnowledgeEffect()

        knowledge = self.knowledge_scores(request.text, list(labels))
        raw = [knowledge.get(label, 0.0) for label in labels]
        delta = [
            self.gate.contribution(label, value)
            for label, value in zip(labels, raw, strict=True)
        ]
        evidence = self.matched_facts(request.text)
        reason_codes: list[str] = []
        if any(abs(value) > 0 for value in delta):
            reason_codes.append(ReasonCode.KNOWLEDGE_APPLIED.value)

        return KnowledgeEffect(
            score_delta=tuple(delta),
            evidence=evidence,
            reason_codes=tuple(reason_codes),
            details={"knowledge_version": self.version, "raw": raw},
        )

    def describe(self) -> dict[str, Any]:
        return {
            "type": "compiled",
            "version": self.version,
            "enabled": self.enabled,
            "artifact": self.artifact.summary(),
            "gate": {"enabled": self.gate.enabled, "scales": dict(sorted(self.gate.scales.items()))},
        }


def significant_term(text: str, limit: int = 5) -> list[str]:
    """Longest tokens in a text, used by tests and explanation tooling."""

    tokens = re.findall(r"[A-Za-z][A-Za-z_]{3,}", text)
    return sorted(set(tokens), key=lambda token: (-len(token), token))[:limit]


__all__ = ["CompiledKnowledgeProvider", "significant_term"]
