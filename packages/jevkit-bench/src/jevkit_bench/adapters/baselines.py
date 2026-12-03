"""Reference adapters: the baselines a Jevkit model has to beat.

Three of them, each answering a question a customer will ask:

* ``MajorityAdapter`` - "is this better than always guessing the common class?"
  Every accuracy figure is meaningless without this floor, especially on the
  imbalanced datasets enterprise teams actually have.
* ``KeywordAdapter`` - "is this better than string matching?" A suspicious number
  of classification problems are 80% solvable by keyword overlap, and if a fine-
  tuned model does not beat it, the fine-tune is not earning its keep.
* ``CentroidAdapter`` - "is this better than a classical model?" TF-IDF centroids
  are the cheapest real learned baseline; measured against it, a 150M-parameter
  backbone either earns its cost or does not.

None of them import Jevkit. They are implemented here so that the number in
``beats_baseline`` is produced by code that shares nothing with the model under
test.
"""

from __future__ import annotations

import math
import re
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from jevkit_contracts.decision import DecisionRequest
from jevkit_contracts.records import DecisionExample

from .base import AdapterError, Prediction, label_priors

__all__ = ["MajorityAdapter", "KeywordAdapter", "CentroidAdapter"]

_WORD = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be been but by can do for from has have how i if in is it "
    "my not of on or our so that the their there this to was we were what when "
    "where which who why will with you your".split()
)


def _tokens(text: str) -> list[str]:
    return [word for word in _WORD.findall(text.lower()) if word not in STOPWORDS]


def _softmax(scores: dict[str, float], temperature: float = 1.0) -> dict[str, float]:
    if not scores:
        raise AdapterError("cannot normalise an empty score map")
    ceiling = max(scores.values())
    exps = {label: math.exp((score - ceiling) / temperature) for label, score in scores.items()}
    total = sum(exps.values())
    return {label: value / total for label, value in exps.items()}


@dataclass
class MajorityAdapter:
    """Always answers the most frequent training label."""

    priors: dict[str, float] = field(default_factory=dict)
    name: str = "majority"
    version: str = "1"

    def fit(self, examples: Sequence[DecisionExample]) -> None:
        self.priors = label_priors(examples)

    def describe(self) -> Mapping[str, Any]:
        return {
            "adapter": self.name,
            "version": self.version,
            "kind": "baseline",
            "note": "always predicts the most frequent training label; the accuracy floor",
            "priors": dict(self.priors),
        }

    def predict(self, requests: Sequence[DecisionRequest]) -> list[Prediction]:
        if not self.priors:
            raise AdapterError("MajorityAdapter must be fitted before predicting")
        winner = min(self.priors.items(), key=lambda item: (-item[1], item[0]))[0]
        predictions: list[Prediction] = []
        for request in requests:
            if winner not in request.choices:
                # The floor is undefined if the common class is not on offer.
                predictions.append(
                    Prediction(label=None, confidence=0.0, probabilities={}, abstained=True)
                )
                continue
            probabilities = {choice: 0.0 for choice in request.choices}
            probabilities[winner] = 1.0
            predictions.append(
                Prediction(label=winner, confidence=round(self.priors[winner], 6),
                           probabilities=probabilities)
            )
        return predictions


@dataclass
class KeywordAdapter:
    """Scores candidates by lexical overlap with the request text."""

    temperature: float = 1.0
    name: str = "keyword-overlap"
    version: str = "1"

    def fit(self, examples: Sequence[DecisionExample]) -> None:  # nothing to learn
        return None

    def describe(self) -> Mapping[str, Any]:
        return {
            "adapter": self.name,
            "version": self.version,
            "kind": "baseline",
            "note": "no training: scores each candidate by shared content words with the context",
        }

    def predict(self, requests: Sequence[DecisionRequest]) -> list[Prediction]:
        predictions: list[Prediction] = []
        for request in requests:
            text = set(_tokens(request.text))
            scores: dict[str, float] = {}
            for choice in request.choices:
                choice_tokens = _tokens(choice.replace("_", " "))
                overlap = len(text & set(choice_tokens))
                # a bare mention of one of the words is evidence, but the whole
                # candidate matching is stronger evidence
                scores[choice] = float(overlap) + (0.5 if set(choice_tokens) <= text else 0.0)
            if not any(scores.values()):
                predictions.append(
                    Prediction(label=None, confidence=0.0, probabilities={}, abstained=True)
                )
                continue
            probabilities = _softmax(scores, temperature=self.temperature)
            winner = min(probabilities.items(), key=lambda item: (-item[1], item[0]))[0]
            predictions.append(
                Prediction(
                    label=winner,
                    confidence=round(probabilities[winner], 6),
                    probabilities=probabilities,
                )
            )
        return predictions


@dataclass
class CentroidAdapter:
    """TF-IDF centroid classifier, the classical learned baseline.

    Deliberately small and dependency-free: hashed term features, one normalised
    centroid per label, cosine similarity, softmax. It is not tuned to win - it is
    the bar a neural model has to clear to justify its cost.
    """

    dim: int = 1 << 16
    temperature: float = 0.5
    name: str = "tfidf-centroid"
    version: str = "1"
    centroids: dict[str, dict[int, float]] = field(default_factory=dict)
    idf: dict[int, float] = field(default_factory=dict)

    def _features(self, text: str) -> dict[int, float]:
        counts: Counter[int] = Counter()
        for token in _tokens(text):
            counts[zlib.crc32(token.encode("utf-8")) % self.dim] += 1
        if not counts:
            return {}
        total = sum(counts.values())
        return {
            index: (count / total) * self.idf.get(index, 1.0)
            for index, count in counts.items()
        }

    def fit(self, examples: Sequence[DecisionExample]) -> None:
        documents = [self._features(example.text) for example in examples]
        document_frequency: Counter[int] = Counter()
        for features in documents:
            document_frequency.update(features.keys())
        n = len(documents)
        if not n:
            raise AdapterError("cannot fit a centroid model on zero examples")
        self.idf = {
            index: math.log((1 + n) / (1 + frequency)) + 1.0
            for index, frequency in document_frequency.items()
        }
        documents = [self._features(example.text) for example in examples]

        sums: dict[str, dict[int, float]] = defaultdict(lambda: defaultdict(float))
        counts: Counter[str] = Counter()
        for example, features in zip(examples, documents, strict=True):
            for label in example.labels:
                counts[label] += 1
                for index, value in features.items():
                    sums[label][index] += value / max(len(example.labels), 1)
        self.centroids = {}
        for label, weights in sums.items():
            norm = math.sqrt(sum(value * value for value in weights.values())) or 1.0
            self.centroids[label] = {
                index: value / norm for index, value in weights.items() if value
            }
        if not self.centroids:
            raise AdapterError("no labels to build centroids from")
        self._label_counts = dict(counts)

    def describe(self) -> Mapping[str, Any]:
        return {
            "adapter": self.name,
            "version": self.version,
            "kind": "baseline",
            "note": "TF-IDF centroid classifier over hashed term features; no neural encoder",
            "dim": self.dim,
            "labels": sorted(self.centroids),
        }

    def predict(self, requests: Sequence[DecisionRequest]) -> list[Prediction]:
        if not self.centroids:
            raise AdapterError("CentroidAdapter must be fitted before predicting")
        predictions: list[Prediction] = []
        for request in requests:
            features = self._features(request.text)
            scores: dict[str, float] = {}
            for choice in request.choices:
                key = choice if choice in self.centroids else choice.lower()
                centroid = self.centroids.get(key)
                if centroid is None:
                    scores[choice] = 0.0
                    continue
                scores[choice] = sum(
                    value * centroid.get(index, 0.0) for index, value in features.items()
                )
            if not any(scores.values()):
                predictions.append(
                    Prediction(label=None, confidence=0.0, probabilities={}, abstained=True)
                )
                continue
            probabilities = _softmax(scores, temperature=self.temperature)
            winner = min(probabilities.items(), key=lambda item: (-item[1], item[0]))[0]
            predictions.append(
                Prediction(
                    label=winner,
                    confidence=round(probabilities[winner], 6),
                    probabilities=probabilities,
                )
            )
        return predictions
