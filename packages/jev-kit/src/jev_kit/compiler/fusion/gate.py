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
from typing import Any, Sequence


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


@dataclass(frozen=True, slots=True)
class GateRow:
    """One training example as the gate sees it: candidates, scores, truth.

    The candidate list travels with the row because requests supply their own
    candidates (SPECS.md §12.2); a row scored against somebody else's label set
    would be evidence about a different question.
    """

    labels: tuple[str, ...]
    neural: tuple[float, ...]
    knowledge: tuple[float, ...]
    truth: str

    def __post_init__(self) -> None:
        if not (len(self.labels) == len(self.neural) == len(self.knowledge)):
            raise ValueError("labels, neural scores and knowledge scores must be aligned")
        if not self.labels:
            raise ValueError("a gate row needs at least one candidate")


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
    """Fit one scale per label by grid search, jointly scored as macro-F1.

    Every row is interpreted against the same candidate list, which is the shape a
    closed-label dataset has. A dataset whose requests carry their own candidate
    sets should use :func:`fit_gate_rows` instead; squeezing it into this form
    would score candidates the request never offered.
    """

    if not (len(neural_scores) == len(knowledge_scores) == len(truths)):
        raise ValueError("neural scores, knowledge scores and truths must be aligned")
    if not truths:
        raise ValueError("gate fitting needs at least one example")
    shared = tuple(labels)
    rows = [
        GateRow(labels=shared, neural=tuple(neural), knowledge=tuple(knowledge), truth=truth)
        for neural, knowledge, truth in zip(neural_scores, knowledge_scores, truths, strict=True)
    ]
    return fit_gate_rows(rows, config=config)


def fit_gate_rows(
    rows: Sequence[GateRow],
    *,
    config: GateConfig | None = None,
) -> tuple[LearnedGate, GateReport]:
    """Fit per-label scales over requests that each bring their own candidates."""

    config = config or GateConfig(enabled=True)
    if not rows:
        raise ValueError("gate fitting needs at least one example")

    candidate_labels = sorted(
        {label for row in rows for label in row.labels} | {row.truth for row in rows}
    )
    steps = config.grid_steps
    grid = [config.max_scale * index / (steps - 1) for index in range(steps)]

    scales = {label: 0.0 for label in candidate_labels}
    best = _score(rows, scales)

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
                score = _score(rows, trial)
                if _objective(score) > _objective(best):
                    best = score
                    current = value
                    improved = True
            scales[label] = current
        if not improved:
            break

    gate = LearnedGate(
        config=GateConfig(enabled=True, max_scale=config.max_scale, grid_steps=config.grid_steps),
        scales=scales,
    )
    # Fitting starts from an all-zero gate and only accepts strict improvements, so
    # the fitted gate can never score worse than the model alone on this data. If
    # the report ever showed a drop, the search would be broken rather than the
    # knowledge being unhelpful.
    baseline = _score(rows, {label: 0.0 for label in candidate_labels})
    report = GateReport(
        fitted=True,
        scales=scales,
        accuracy_before=baseline["accuracy"],
        accuracy_after=best["accuracy"],
        macro_f1_before=baseline["macro_f1"],
        macro_f1_after=best["macro_f1"],
        n=len(rows),
    )
    return gate, report


def _objective(score: dict[str, float]) -> tuple[float, float]:
    """Rank by macro-F1 then accuracy: a gate that improves overall accuracy by
    collapsing a rare class has not improved anything worth having."""

    return (score["macro_f1"], score["accuracy"])


def _score(rows: Sequence[GateRow], scales: dict[str, float]) -> dict[str, float]:
    predictions: list[str] = []
    for row in rows:
        combined = [
            neural + (scales.get(label, 0.0) * math.tanh(knowledge))
            for label, neural, knowledge in zip(row.labels, row.neural, row.knowledge, strict=True)
        ]
        winner = max(range(len(combined)), key=lambda index: (combined[index], -index))
        predictions.append(row.labels[winner])
    truths = [row.truth for row in rows]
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


__all__ = [
    "GateConfig",
    "GateReport",
    "GateRow",
    "LearnedGate",
    "fit_gate",
    "fit_gate_rows",
]
