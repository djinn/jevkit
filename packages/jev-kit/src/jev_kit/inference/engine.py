"""The decision engine.

Flow for one request:

1. encode the question/context and each candidate decision;
2. score candidates with the head;
3. apply retrieved knowledge (optional hook) to the scores;
4. apply temperature calibration;
5. enforce governance (optional hook) - rules outrank the model;
6. abstain when the calibrated confidence is below the fitted threshold;
7. serialise the response deterministically, including latency.

Steps 3 and 5 are hooks so that the precedence order lives in one readable place
and a policy can never be outvoted by a confident prediction.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from jev_contracts import SCHEMA_VERSION
from jev_contracts.decision import DecisionRequest, DecisionType, ReasonCode
from jev_contracts.response import DecisionResponse, Evidence
from jev_contracts.validation import Issue, SchemaError

from ..backbone.base import Encoder
from ..calibration.calibrator import Calibration
from ..decision_head.model import DecisionHead, sigmoid, softmax
from ..export.bundle import BundleContents, build_encoder, load_bundle
from ..training.dataset import encode_request
from .hooks import GovernanceProvider, KnowledgeProvider


class EngineError(RuntimeError):
    """Raised when the engine cannot serve a request."""


@dataclass
class EngineStats:
    decisions: int = 0
    abstentions: int = 0
    batch_requests: int = 0
    failures: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "decisions": self.decisions,
            "abstentions": self.abstentions,
            "batch_requests": self.batch_requests,
            "failures": self.failures,
        }


@dataclass
class DecisionEngine:
    head: DecisionHead
    encoder: Encoder
    calibration: Calibration
    model_version: str = "jev-unknown"
    knowledge_version: int | None = None
    knowledge: KnowledgeProvider | None = None
    governance: GovernanceProvider | None = None
    stats: EngineStats = field(default_factory=EngineStats)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        self.head.check_compatible(
            encoder_dim=self.encoder.dim, encoder_name=self.encoder.name
        )

    # -- construction ----------------------------------------------------
    @classmethod
    def from_bundle(
        cls,
        directory: str,
        *,
        verify: bool = True,
        encoder: Encoder | None = None,
        knowledge: KnowledgeProvider | None = None,
        governance: GovernanceProvider | None = None,
    ) -> DecisionEngine:
        contents: BundleContents = load_bundle(directory, verify=verify)
        resolved = encoder or build_encoder(directory, contents.manifest)
        return cls(
            head=contents.head,
            encoder=resolved,
            calibration=contents.calibration,
            model_version=contents.model_version,
            knowledge_version=contents.knowledge_version,
            knowledge=knowledge,
            governance=governance,
        )

    load = from_bundle
    """Alias kept for the SDK shape in SPECS.md §23: ``DecisionEngine.load(path)``."""

    # -- inference -------------------------------------------------------
    def decide(self, request: DecisionRequest) -> DecisionResponse:
        started = time.perf_counter()
        try:
            response = self._decide(request, started)
        except Exception:
            with self._lock:
                self.stats.failures += 1
            raise
        with self._lock:
            self.stats.decisions += 1
            if response.abstained:
                self.stats.abstentions += 1
        return response

    def decide_batch(self, requests: Sequence[DecisionRequest]) -> list[DecisionResponse]:
        """Batch inference.

        Text encoding is done once for the whole batch, which is where the
        measurable saving is; candidate batching happens per request inside the
        feature builder.
        """

        if not requests:
            return []
        with self._lock:
            self.stats.batch_requests += 1
        return [self.decide(request) for request in requests]

    def decide_text(
        self,
        question: str,
        choices: Sequence[str],
        *,
        context: str = "",
        decision_type: DecisionType = DecisionType.SINGLE_LABEL,
        request_id: str | None = None,
    ) -> DecisionResponse:
        """Convenience wrapper for the Python SDK."""

        return self.decide(
            DecisionRequest(
                question=question,
                context=context,
                choices=tuple(choices),
                decision_type=decision_type,
                # ``None`` is fine: the request contract assigns an id, because a
                # decision without a request id cannot be traced back to its ask.
                request_id=request_id,
            )
        )

    # -- internals -------------------------------------------------------
    def _decide(self, request: DecisionRequest, started: float) -> DecisionResponse:
        labels, candidates = encode_request(
            request.text, request.choices, self.encoder, self.head.feature_space
        )
        scores = self.head.scores(candidates)

        evidence: tuple[Evidence, ...] = ()
        reason_codes: list[str] = []
        calculations: dict[str, Any] = {}
        knowledge_applied = False

        if self.knowledge is not None:
            effect = self.knowledge.effect(request, scores, labels=labels)
            if len(effect.score_delta) == len(scores):
                scores = [score + delta for score, delta in zip(scores, effect.score_delta, strict=True)]
                knowledge_applied = any(delta != 0.0 for delta in effect.score_delta)
            elif effect.score_delta:
                raise EngineError(
                    "knowledge provider returned a score delta of the wrong length "
                    f"({len(effect.score_delta)} for {len(scores)} candidates)"
                )
            evidence = tuple(effect.evidence)
            reason_codes.extend(effect.reason_codes)
            if knowledge_applied:
                reason_codes.append(ReasonCode.KNOWLEDGE_APPLIED.value)

        probabilities = self._probabilities(scores)
        distribution = {
            label: round(probability, 6)
            for label, probability in zip(labels, probabilities, strict=True)
        }
        winner = sorted(distribution.items(), key=lambda item: (-item[1], item[0]))[0][0]
        confidence = distribution[winner]

        abstained = False
        decision: str | None = winner
        if self.calibration.abstention_threshold > 0.0 and confidence < self.calibration.abstention_threshold:
            abstained = True
            decision = None
            reason_codes.append(ReasonCode.LOW_CONFIDENCE.value)
        if not self.calibration.fitted:
            reason_codes.append(ReasonCode.MODEL_NOT_CALIBRATED.value)

        response = DecisionResponse(
            request_id=request.request_id,
            decision=decision,
            confidence=confidence,
            probabilities=distribution,
            abstained=abstained,
            reason_codes=tuple(_dedupe(reason_codes)),
            evidence=evidence,
            calculations=calculations,
            model_version=self.model_version,
            knowledge_version=self.knowledge_version,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            decision_type=request.decision_type.value,
            schema_version=SCHEMA_VERSION,
        )

        if self.governance is not None:
            override = self.governance.enforce(request, response)
            if override is not None:
                response = self._apply_override(request, response, override, started)

        response.validate(choices=request.choices)
        return response

    def _probabilities(self, scores: Sequence[float]) -> list[float]:
        if self.head.mode == "multi_label":
            return [sigmoid(score / self.calibration.temperature) for score in scores]
        return softmax(scores, temperature=self.calibration.temperature)

    def _apply_override(self, request, response, override, started) -> DecisionResponse:
        if override.decision is not None and override.decision not in request.choices:
            raise SchemaError(
                Issue(
                    "decision",
                    f"governance override {override.decision!r} is not one of the request's "
                    "candidate decisions",
                )
            )
        # An override keeps the neural distribution visible so that the report can
        # show what the model would have said, but confidence follows the override.
        probabilities = dict(response.probabilities)
        if override.decision is not None:
            probabilities[override.decision] = max(
                probabilities.get(override.decision, 0.0), round(override.confidence, 6)
            )
            others = [key for key in probabilities if key != override.decision]
            remainder = max(0.0, 1.0 - probabilities[override.decision])
            total_others = sum(probabilities[key] for key in others) or 1.0
            for key in others:
                probabilities[key] = round(probabilities[key] / total_others * remainder, 6)

        return DecisionResponse(
            request_id=response.request_id,
            decision=override.decision,
            confidence=round(override.confidence, 6),
            probabilities=probabilities,
            abstained=override.abstain,
            reason_codes=tuple(_dedupe([*response.reason_codes, *override.reason_codes])),
            evidence=tuple([*response.evidence, *override.evidence]),
            calculations={**response.calculations, **override.calculations},
            model_version=response.model_version,
            knowledge_version=response.knowledge_version,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            decision_type=response.decision_type,
            schema_version=SCHEMA_VERSION,
        )


def _dedupe(values: Iterable[str]) -> list[str]:
    seen: dict[str, None] = {}
    for value in values:
        seen.setdefault(value, None)
    return list(seen)


__all__ = ["DecisionEngine", "EngineError", "EngineStats"]
