"""The question-conditioned decision head.

A linear model over the sparse candidate feature space, softmax over candidates.
Linear is a deliberate choice for version 1:

* it is exactly as fast on CPU, MPS and CUDA, which keeps the CPU P95 latency
  target (SPECS.md §10) reachable without a GPU;
* its weights are inspectable, so "what did the model learn?" (SPECS.md §43) has a
  real answer: the highest-weight features per candidate;
* it can be trained head-only in seconds, which is what makes the 60-minute
  promise survivable before the backbone is even considered.

The head knows nothing about questions, choices or text. It scores sparse
vectors. All the task semantics live in
:mod:`jev_kit.decision_head.features`.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..backbone.base import SparseVector
from .features import CandidateFeatureSpace, FeatureSpaceConfig

HEAD_SCHEMA_VERSION = 1
MIN_TEMPERATURE = 0.05
MAX_TEMPERATURE = 20.0


class HeadError(ValueError):
    """Raised when a head is asked to score something it cannot."""


def softmax(scores: Sequence[float], temperature: float = 1.0) -> list[float]:
    if not scores:
        raise HeadError("cannot compute a softmax over zero candidates")
    if temperature <= 0:
        raise HeadError("temperature must be positive")
    scaled = [score / temperature for score in scores]
    ceiling = max(scaled)
    exps = [math.exp(value - ceiling) for value in scaled]
    total = sum(exps)
    return [value / total for value in exps]


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


@dataclass
class DecisionHead:
    """Multi-class (or multi-label) scorer over candidate decisions."""

    feature_space: CandidateFeatureSpace
    weights: dict[int, float] = field(default_factory=dict)
    mode: str = "single_label"
    encoder_name: str = "unknown"
    encoder_version: str = "unknown"
    trained_examples: int = 0
    version: str = "untrained"
    quantization: dict[str, Any] | None = None
    """How the weights on disk were encoded, when they were quantised.

    The in-memory weights are always floats: a quantised bundle is dequantised on
    load so that scoring runs through one code path. Keeping the encoding here
    means a report can say which precision produced a decision without consulting
    the manifest.
    """

    def __post_init__(self) -> None:
        if self.mode not in {"single_label", "multi_label"}:
            raise HeadError(f"unsupported head mode {self.mode!r}")

    # -- scoring ---------------------------------------------------------
    def scores(self, candidates: Sequence[SparseVector]) -> list[float]:
        return [candidate.dot(self.weights) for candidate in candidates]

    def probabilities(
        self, candidates: Sequence[SparseVector], *, temperature: float = 1.0
    ) -> list[float]:
        scores = self.scores(candidates)
        if self.mode == "multi_label":
            return [sigmoid(score / temperature) for score in scores]
        return softmax(scores, temperature=temperature)

    def decide(
        self, labels: Sequence[str], candidates: Sequence[SparseVector], *, temperature: float = 1.0
    ) -> tuple[str, dict[str, float]]:
        if len(labels) != len(candidates):
            raise HeadError("labels and candidate features must be aligned")
        if not labels:
            raise HeadError("at least one candidate is required")
        probabilities = self.probabilities(candidates, temperature=temperature)
        distribution = {
            label: round(probability, 6)
            for label, probability in zip(labels, probabilities, strict=True)
        }
        # deterministic tie-break on the label, matching the benchmark metric
        winner = sorted(distribution.items(), key=lambda item: (-item[1], item[0]))[0][0]
        return winner, distribution

    # -- introspection ---------------------------------------------------
    @property
    def n_parameters(self) -> int:
        return len(self.weights)

    def top_features(
        self, candidates: Sequence[SparseVector], limit: int = 10
    ) -> list[tuple[int, float]]:
        """Highest-contribution features for a decision: the audit trail for §43."""

        contributions: list[tuple[int, float]] = []
        for candidate in candidates:
            for index, value in zip(candidate.indices, candidate.values, strict=True):
                weight = self.weights.get(index)
                if weight is None:
                    continue
                contributions.append((index, weight * value))
        contributions.sort(key=lambda pair: (-abs(pair[1]), pair[0]))
        return contributions[:limit]

    # -- persistence -----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        config = self.feature_space.config
        payload = {
            "schema_version": HEAD_SCHEMA_VERSION,
            "mode": self.mode,
            "version": self.version,
            "trained_examples": self.trained_examples,
            "encoder": {"name": self.encoder_name, "version": self.encoder_version},
            "feature_space": {
                "text_dim": config.text_dim,
                "choice_dim": config.choice_dim,
                "cross_dim": config.cross_dim,
                "top_text_features": config.top_text_features,
                "top_choice_features": config.top_choice_features,
            },
            # sorted so the serialised head is byte-identical across runs
            "weights": [[index, round(value, 8)] for index, value in sorted(self.weights.items())],
        }
        if self.quantization is not None:
            payload["weights"] = self._quantized_weights()
            payload["quantization"] = dict(self.quantization)
        return payload

    def _quantized_weights(self) -> list[list[int]]:
        """Encode weights as int8 codes against the stored scale.

        A hand-edited float weight would be silently rounded to the nearest code
        here, which is the honest outcome: the file says int8, so the file wins.
        """

        scale = float(self.quantization["scale"])  # type: ignore[index]
        return [
            [index, max(-127, min(127, int(round(value / scale))))]
            for index, value in sorted(self.weights.items())
        ]

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> DecisionHead:
        schema = payload.get("schema_version")
        if schema != HEAD_SCHEMA_VERSION:
            raise HeadError(f"unsupported head schema version {schema!r}")
        raw_space = payload.get("feature_space")
        if not isinstance(raw_space, Mapping):
            raise HeadError("head payload has no feature_space")
        try:
            config = FeatureSpaceConfig(
                text_dim=int(raw_space["text_dim"]),
                choice_dim=int(raw_space["choice_dim"]),
                cross_dim=int(raw_space["cross_dim"]),
                top_text_features=int(raw_space["top_text_features"]),
                top_choice_features=int(raw_space["top_choice_features"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise HeadError(f"invalid feature_space in head payload: {exc}") from exc
        encoding = payload.get("quantization")
        weights: dict[int, float] = {}
        for entry in payload.get("weights", []):
            index, value = entry
            # a quantised head stores integer codes; reading them as floats and
            # then dequantising would turn the range check into a comparison
            # against 0.0 and fail with a message about the wrong number
            weights[int(index)] = int(value) if encoding is not None else float(value)
        if encoding is not None:
            if not isinstance(encoding, Mapping):
                raise HeadError("head payload has a quantization block that is not an object")
            scale = encoding.get("scale")
            if encoding.get("scheme") != "int8-symmetric" or not isinstance(scale, (int, float)):
                raise HeadError(
                    f"unsupported quantization {encoding.get('scheme')!r} or a missing scale; "
                    "this build reads int8-symmetric weights only"
                )
            from ..export.quantize import QuantizationError, dequantize_weights

            try:
                weights = dequantize_weights(weights, float(scale))
            except QuantizationError as exc:
                raise HeadError(f"quantized head cannot be read: {exc}") from exc
        encoder = payload.get("encoder") or {}
        return cls(
            feature_space=CandidateFeatureSpace(config=config),
            weights=weights,
            mode=str(payload.get("mode", "single_label")),
            encoder_name=str(encoder.get("name", "unknown")),
            encoder_version=str(encoder.get("version", "unknown")),
            trained_examples=int(payload.get("trained_examples", 0)),
            version=str(payload.get("version", "untrained")),
            quantization=dict(encoding) if isinstance(encoding, Mapping) else None,
        )

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(payload)
        return path

    @classmethod
    def load(cls, path: str) -> DecisionHead:
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def check_compatible(self, *, encoder_dim: int, encoder_name: str) -> None:
        """Refuse to score with a head that was trained against another encoder."""

        if self.feature_space.config.text_dim != encoder_dim:
            raise HeadError(
                f"head expects text_dim={self.feature_space.config.text_dim} but the encoder "
                f"provides {encoder_dim}"
            )
        if self.encoder_name not in {"unknown", encoder_name}:
            raise HeadError(
                f"head was trained with encoder {self.encoder_name!r}, not {encoder_name!r}; "
                "retrain rather than mixing representations"
            )


__all__ = [
    "DecisionHead",
    "HEAD_SCHEMA_VERSION",
    "HeadError",
    "MAX_TEMPERATURE",
    "MIN_TEMPERATURE",
    "sigmoid",
    "softmax",
]
