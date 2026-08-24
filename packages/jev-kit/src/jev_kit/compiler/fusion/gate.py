"""Learned gating of compiled knowledge.

The research framing in SPECS.md §17 is ``h_fused = h_encoder + g * P(k)``: a gate
that decides how much retrieved knowledge to admit. The point of the gate is that it
must be able to say *no* - retrieved facts are often irrelevant, and a mechanism that
always adds them will make decisions worse on precisely the inputs where the neural
model was already right.

Version 1 keeps the gate as one scalar per label, fitted by grid search on held-out
accuracy. That is deliberately the simplest thing that can be measured. A gate whose
value is near zero is a finding, not a failure: it says the compiled table carries no
usable evidence for that label, which is exactly what the promotion criteria are
supposed to detect.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class GateConfig:
    enabled: bool = False
    max_scale: float = 2.0
    default_scale: float = 0.0
    grid_steps: int = 21

    def __post_init__(self) -> None:
        if self.max_scale <= 0:
            raise ValueError("max_scale must be positive")
        if self.grid_steps < 2:
            raise ValueError("grid_steps must be at least 2")


@dataclass(frozen=True, slots=True)
class GateReport:
    fitted: bool
    scales: dict[str, float]
    accuracy_before: float
    accuracy_after: float
    macro_f1_before: float
    macro_f1_after: float
    n: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "fitted": self.fitted,
            "scales": {label: round(value, 6) for label, value in sorted(self.scales.items())},
            "accuracy_before": round(self.accuracy_before, 6),
            "accuracy_after": round(self.accuracy_after, 6),
            "macro_f1_before": round(self.macro_f1_before, 6),
            "macro_f1_after": round(self.macro_f1_after, 6),
            "n": self.n,
        }


@dataclass
class LearnedGate:
    config: GateConfig = field(default_factory=GateConfig)
    scales: dict[str, float] = field(default_factory=dict)

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def scale_for(self, label: str) -> float:
        return self.scales.get(label, self.config.default_scale)

    def contribution(self, label: str, knowledge_score: float) -> float:
        """Gate a raw knowledge score into a bounded score adjustment."""

        scale = self.scale_for(label)
        if scale == 0.0 or knowledge_score == 0.0:
            return 0.0
        # tanh keeps a single confident fact from swamping the neural score, which
        # is the failure mode of naively adding retrieval scores
        return scale * math.tanh(knowledge_score)

    def apply(
        self,
        labels: list[str],
        neural_scores: list[float],
        knowledge_scores: list[float],
    ) -> list[float]:
        if not (len(labels) == len(neural_scores) == len(knowledge_scores)):
            raise ValueError("labels, neural scores and knowledge scores must be aligned")
        if not self.enabled:
            return list(neural_scores)
        return [
            neural + self.contribution(label, knowledge)
            for label, neural, knowledge in zip(labels, neural_scores, knowledge_scores, strict=True)
        ]


def fit_gate(
    labels: list[str],
    neural_scores: list[list[float]],
    knowledge_scores: list[list[float]],
    truths: list[str],
    *,
    config: GateConfig | None = None,
) -> tuple[LearnedGate, GateReport]:
    """Fit one scale per label by grid search, jointly scored as macro-F1."""

    config = config or GateConfig(enabled=True)
    if not (len(neural_scores) == len(knowledge_scores) == len(truths)):
        raise ValueError("neural scores, knowledge scores and truths must be aligned")
    if not truths:
        raise ValueError("gate fitting needs at least one example")

    candidate_labels = sorted(set(labels) | set(truths))
    steps = config.grid_steps
    grid = [config.max_scale * index / (steps - 1) for index in range(steps)]

    scales = {label: 0.0 for label in candidate_labels}
    best = _score(candidate_labels, neural_scores, knowledge_scores, truths, scales)

    # coordinate ascent: one label at a time, a few passes, because labels interact
    # only through the argmax
    for _ in range(3):
        improved = False
        for label in candidate_labels:
            current = scales[label]
            for value in grid:
                if value == current:
                    continue
                trial = dict(scales)
                trial[label] = value
                score = _score(candidate_labels, neural_scores, knowledge_scores, truths, trial)
                if _objective(score) > _objective(best):
                    best = score
                    current = value
                    improved = True
            scales[label] = current
        if not improved:
            break

    best_final = best
    gate = LearnedGate(config=GateConfig(enabled=True, max_scale=config.max_scale, grid_steps=config.grid_steps), scales=scales)
    baseline = _score(
        candidate_labels,
        neural_scores,
        knowledge_scores,
        truths,
        {label: 0.0 for label in candidate_labels},
    )
    report = GateReport(
        fitted=True,
        scales=scales,
        accuracy_before=baseline["accuracy"],
        accuracy_after=best_final["accuracy"],
        macro_f1_before=baseline["macro_f1"],
        macro_f1_after=best_final["macro_f1"],
        n=len(truths),
    )
    return gate, report


def _objective(score: dict[str, float]) -> tuple[float, float]:
    """Rank by macro-F1 then accuracy: a gate that improves overall accuracy by
    collapsing a rare class has not improved anything worth having."""

    return (score["macro_f1"], score["accuracy"])


def _score(
    candidate_labels: list[str],
    neural_scores: list[list[float]],
    knowledge_scores: list[list[float]],
    truths: list[str],
    scales: dict[str, float],
) -> dict[str, float]:
    predictions: list[str] = []
    for neural, knowledge in zip(neural_scores, knowledge_scores, strict=True):
        combined = [
            neural_score + (scales.get(label, 0.0) * math.tanh(knowledge_score))
            for label, neural_score, knowledge_score in zip(
                candidate_labels, neural, knowledge, strict=True
            )
        ]
        winner = max(range(len(combined)), key=lambda index: (combined[index], -index))
        predictions.append(candidate_labels[winner])
    return {"accuracy": _accuracy(truths, predictions), "macro_f1": _macro_f1(truths, predictions)}


def _accuracy(truths: list[str], predictions: list[str]) -> float:
    return sum(1 for truth, prediction in zip(truths, predictions, strict=True) if truth == prediction) / len(
        truths
    )


def _macro_f1(truths: list[str], predictions: list[str]) -> float:
    labels = sorted(set(truths) | set(predictions))
    scores: list[float] = []
    for label in labels:
        true_positive = sum(
            1 for truth, prediction in zip(truths, predictions, strict=True) if truth == label == prediction
        )
        predicted = sum(1 for prediction in predictions if prediction == label)
        actual = sum(1 for truth in truths if truth == label)
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / actual if actual else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(scores) / len(scores)


__all__ = ["GateConfig", "GateReport", "LearnedGate", "fit_gate"]
