"""Abstention: deciding not to decide.

Abstention is the mechanism that makes a 94% confident decision useful: it lets
the engine say "not enough evidence" instead of guessing. It is governed by a
selective-risk target rather than a hand-picked confidence cut-off, because the
business question is "how many wrong answers can this workflow tolerate", not "is
0.8 a good number".

The threshold is chosen on validation data to maximise coverage subject to the
selective-risk target. If the target cannot be met at any threshold the policy says
so explicitly instead of quietly shipping an unmet guarantee.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..training.dataset import EncodedExample

DEFAULT_TARGET_RISK = 0.02
DEFAULT_MIN_COVERAGE = 0.50


@dataclass(frozen=True, slots=True)
class AbstentionPolicy:
    threshold: float
    target_selective_risk: float
    min_coverage: float
    coverage: float
    selective_risk: float
    satisfied: bool
    n: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": round(self.threshold, 6),
            "target_selective_risk": self.target_selective_risk,
            "min_coverage": self.min_coverage,
            "coverage": round(self.coverage, 6),
            "selective_risk": round(self.selective_risk, 6),
            "satisfied": self.satisfied,
            "n": self.n,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AbstentionPolicy:
        return cls(
            threshold=float(payload["threshold"]),
            target_selective_risk=float(payload["target_selective_risk"]),
            min_coverage=float(payload.get("min_coverage", 0.0)),
            coverage=float(payload.get("coverage", 0.0)),
            selective_risk=float(payload.get("selective_risk", 1.0)),
            satisfied=bool(payload.get("satisfied", False)),
            n=int(payload.get("n", 0)),
        )


def choose_abstention_policy(
    confidences: list[float],
    correct: list[bool],
    *,
    target_selective_risk: float = DEFAULT_TARGET_RISK,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
    grid: int = 100,
) -> AbstentionPolicy:
    """Pick a confidence threshold meeting the risk target at maximum coverage."""

    if len(confidences) != len(correct):
        raise ValueError("confidences and outcomes must have the same length")
    if not confidences:
        raise ValueError("abstention policy needs at least one validation example")
    # zero tolerance is a legitimate target for high-consequence workflows: answer
    # only when every answered input on validation was correct
    if not 0.0 <= target_selective_risk <= 1.0:
        raise ValueError("target_selective_risk must be in [0, 1]")

    candidates = sorted({0.0, *confidences})
    steps = max(1, grid)
    candidates.extend(index / steps for index in range(steps + 1) if index / steps <= 1.0)
    candidates = sorted(set(candidates))

    best: tuple[float, float, float] | None = None
    # The fallback deliberately ignores thresholds that answer nothing. A model
    # that abstains on every input has a selective risk of zero and is useless;
    # reporting that as the "best achievable" would hide the failure behind an
    # empty set.
    fallback: tuple[float, float, float] | None = None
    for threshold in candidates:
        coverage, risk = _evaluate(confidences, correct, threshold)
        if risk <= target_selective_risk and coverage > 0:
            if best is None or coverage > best[0]:
                best = (coverage, risk, threshold)
        if coverage > 0 and (fallback is None or (risk, -coverage) < (fallback[1], -fallback[0])):
            fallback = (coverage, risk, threshold)

    if best is not None:
        coverage, risk, threshold = best
        return AbstentionPolicy(
            threshold=round(threshold, 6),
            target_selective_risk=target_selective_risk,
            min_coverage=min_coverage,
            coverage=round(coverage, 6),
            selective_risk=round(risk, 6),
            satisfied=coverage >= min_coverage,
            n=len(confidences),
        )

    assert fallback is not None
    coverage, risk, threshold = fallback
    return AbstentionPolicy(
        threshold=round(threshold, 6),
        target_selective_risk=target_selective_risk,
        min_coverage=min_coverage,
        coverage=round(coverage, 6),
        selective_risk=round(risk, 6),
        satisfied=False,
        n=len(confidences),
    )


def confidence_outcomes(
    head, examples: list[EncodedExample], *, temperature: float
) -> tuple[list[float], list[bool]]:
    """Confidences and correctness for a calibrated head on held-out examples."""

    confidences: list[float] = []
    correct: list[bool] = []
    for example in examples:
        scores = head.scores(example.candidates)
        label, distribution = head.decide(example.labels, example.candidates, temperature=temperature)
        confidences.append(distribution[label])
        correct.append(label == example.target)
    return confidences, correct


def _evaluate(confidences: list[float], correct: list[bool], threshold: float) -> tuple[float, float]:
    answered = 0
    errors = 0
    for confidence, hit in zip(confidences, correct, strict=True):
        if confidence < threshold:
            continue
        answered += 1
        errors += 0 if hit else 1
    coverage = answered / len(confidences)
    risk = errors / answered if answered else 0.0
    return coverage, risk


__all__ = [
    "AbstentionPolicy",
    "DEFAULT_MIN_COVERAGE",
    "DEFAULT_TARGET_RISK",
    "choose_abstention_policy",
    "confidence_outcomes",
]
