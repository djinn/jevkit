"""The model adapter contract (JEV-007).

Anything that can turn a :class:`~jevkit_contracts.decision.DecisionRequest` into a
:class:`Prediction` can be benchmarked. That is the whole point of Jevkit Bench being
a separate product: the benchmark must be able to score a hosted competitor, a
customer's in-house model and Jevkit through one interface, and it must not be
able to reach into any of them.

Two rules make the interface worth having:

* **Predictions are validated before they are scored.** An adapter that invents a
  label, returns the wrong number of predictions or reports a confidence outside
  [0, 1] raises instead of quietly scoring as wrong. A benchmark that silently
  accepts malformed output measures the adapter's bugs, not its quality.
* **Abstention is a first-class outcome.** ``label=None`` is a decision not to
  answer, not a wrong answer, and the metrics decide separately how to treat it.

Adapters that need training implement :class:`TrainableAdapter`; adapters that
cannot (a remote endpoint) simply do not, and the runner records that no fitting
was done.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from jevkit_contracts.decision import DecisionRequest
from jevkit_contracts.records import DecisionExample

__all__ = [
    "AdapterError",
    "ModelAdapter",
    "Prediction",
    "TrainableAdapter",
    "validate_predictions",
]


class AdapterError(RuntimeError):
    """An adapter could not produce usable predictions."""


@dataclass(frozen=True, slots=True)
class Prediction:
    label: str | None
    confidence: float
    probabilities: Mapping[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0
    abstained: bool = False
    error: str | None = None

    def __post_init__(self) -> None:
        if self.abstained and self.label is not None:
            raise AdapterError("an abstained prediction must not carry a label")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise AdapterError(f"confidence {self.confidence!r} is outside [0, 1]")
        for name, value in self.probabilities.items():
            if not isinstance(name, str) or not name:
                raise AdapterError("probability keys must be non-empty strings")
            if not 0.0 <= float(value) <= 1.0:
                raise AdapterError(
                    f"probability for {name!r} is {value!r}, outside [0, 1]"
                )
        if self.label is not None and self.probabilities:
            if self.label not in self.probabilities:
                raise AdapterError(
                    f"chosen label {self.label!r} is not in the probability map"
                )

    @property
    def answered(self) -> bool:
        return self.label is not None and not self.abstained

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "label": self.label,
            "confidence": round(float(self.confidence), 6),
            "probabilities": {
                name: round(float(value), 6)
                for name, value in sorted(self.probabilities.items())
            },
            "latency_ms": round(float(self.latency_ms), 3),
            "abstained": self.abstained,
        }
        if self.error is not None:
            payload["error"] = self.error
        return payload


@runtime_checkable
class ModelAdapter(Protocol):
    name: str
    version: str

    def describe(self) -> Mapping[str, Any]:
        """Metadata recorded in every report: what was measured, and its caveats."""

    def predict(self, requests: Sequence[DecisionRequest]) -> list[Prediction]:
        """One prediction per request, in order."""


@runtime_checkable
class TrainableAdapter(Protocol):
    def fit(self, examples: Sequence[DecisionExample]) -> None:
        """Fit on the training split. Never on validation or test."""


def validate_predictions(
    requests: Sequence[DecisionRequest], predictions: Sequence[Prediction]
) -> None:
    """Refuse a batch that cannot be scored honestly."""

    if len(requests) != len(predictions):
        raise AdapterError(
            f"adapter returned {len(predictions)} predictions for {len(requests)} requests"
        )
    for index, (request, prediction) in enumerate(zip(requests, predictions, strict=True)):
        if prediction.label is not None and prediction.label not in request.choices:
            raise AdapterError(
                f"prediction {index} returned {prediction.label!r}, which is not one of the "
                f"supplied choices {list(request.choices)}"
            )
        if prediction.answered and prediction.confidence == 0.0:
            # A zero-confidence answer is still an answer, but it means the model
            # had nothing to say and should have abstained. Report, do not guess.
            raise AdapterError(
                f"prediction {index} answered {prediction.label!r} with zero confidence; "
                "an adapter with nothing to say must abstain"
            )


def label_priors(examples: Sequence[DecisionExample]) -> dict[str, float]:
    """Smoothed label distribution, the honest floor for any classifier."""

    if not examples:
        raise AdapterError("cannot compute label priors without examples")
    counts = Counter(label for example in examples for label in example.labels)
    total = sum(counts.values())
    return {label: count / total for label, count in sorted(counts.items())}
