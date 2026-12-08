"""Turning labelled examples into encoded candidate problems.

The head never sees a question. It sees a text representation and K candidate
representations, one of which is correct. This module is the only place that
bridge is built, so training and inference cannot drift apart.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from jevkit_contracts.records import DecisionExample

from ..backbone.base import Encoder, SparseVector
from ..decision_head.features import CandidateFeatureSpace


class EncodingError(ValueError):
    """Raised when an example cannot be turned into a candidate problem."""


@runtime_checkable
class CandidateVectorSource(Protocol):
    """Where candidate vectors come from: the encoder, or a cache in front of it.

    Structural rather than a concrete class so ``training`` does not need to
    import ``inference`` (which imports ``training``) just to accept a cache.
    """

    def encode(self, texts: Sequence[str]) -> list[SparseVector]:
        """Turn candidate texts into vectors."""


@dataclass(frozen=True, slots=True)
class EncodedExample:
    example_id: str
    labels: tuple[str, ...]
    candidates: tuple[SparseVector, ...]
    target: str
    targets: tuple[str, ...]
    weight: float = 1.0


def closed_label_set(examples: Iterable[DecisionExample]) -> tuple[str, ...]:
    """The union of every label in the dataset, sorted.

    A closed label set is what task-supervised training needs. It is *not*
    required at inference time - that is the whole point of candidate scoring.
    """

    seen: dict[str, None] = {}
    for example in examples:
        for label in example.labels:
            seen.setdefault(label, None)
    return tuple(sorted(seen))


def encode_examples(
    examples: Sequence[DecisionExample],
    encoder: Encoder,
    feature_space: CandidateFeatureSpace,
    *,
    label_set: Sequence[str] | None = None,
    mode: str = "single_label",
    descriptions: Mapping[str, str] | None = None,
    candidate_cache: CandidateVectorSource | None = None,
    packed: bool = True,
) -> list[EncodedExample]:
    label_set = tuple(label_set) if label_set is not None else closed_label_set(examples)
    if not label_set:
        raise EncodingError("cannot encode examples with an empty label set")

    # Every candidate named anywhere must be encodable, not just the ones in the
    # training label set: a validation split may offer candidates that never
    # appear as a training target.
    candidate_labels: dict[str, None] = {label: None for label in label_set}
    for example in examples:
        for choice in example.choices or ():
            candidate_labels.setdefault(choice, None)
        for label in example.labels:
            candidate_labels.setdefault(label, None)

    texts = [example.text for example in examples]
    text_vectors = encoder.encode(texts)
    ordered_candidates = sorted(candidate_labels)
    # Descriptions, when the corpus supplies them, are what the head learns to
    # score - the same substitution inference makes, so the two cannot disagree.
    scored_texts = candidate_texts(ordered_candidates, descriptions)
    # One encoding pass for the whole label set, not one per example: the
    # candidates are the same for every example, so this is the cheap half of
    # the work by construction. ``candidate_cache`` lets a caller that encodes
    # several splits reuse the same vectors instead of encoding 77 texts again.
    source = encoder if candidate_cache is None else candidate_cache
    cache = dict(zip(ordered_candidates, source.encode(list(scored_texts)), strict=True))

    encoded: list[EncodedExample] = []
    for example, text_vector in zip(examples, text_vectors, strict=True):
        choices = tuple(example.choices) if example.choices else label_set
        if mode == "single_label" and len(example.labels) != 1:
            raise EncodingError(
                f"example {example.id!r} has {len(example.labels)} labels; single-label "
                "training needs exactly one, use mode='multi_label' otherwise"
            )
        missing = [label for label in example.labels if label not in cache]
        if missing:
            raise EncodingError(f"example {example.id!r} has labels outside the label set: {missing}")
        # Packed by default: this is the training representation, where all
        # candidates of all examples are resident at once. ``packed=False`` keeps
        # the tuple form for callers that want to inspect it or keep the API shape.
        candidates = tuple(
            feature_space.build(text_vector, cache[choice], packed=packed)
            for choice in choices
        )
        encoded.append(
            EncodedExample(
                example_id=example.id,
                labels=choices,
                candidates=candidates,
                target=example.labels[0],
                targets=tuple(example.labels),
                weight=1.0,
            )
        )
    return encoded


def candidate_texts(
    choices: Sequence[str], descriptions: Mapping[str, str] | None = None
) -> tuple[str, ...]:
    """The text each candidate is scored as.

    A description replaces the name rather than joining it: if both were scored,
    a rename would change the answer, and "FRAUD" carrying more weight than the
    sentence that defines it is exactly the fixed-label behaviour candidate
    scoring exists to remove.
    """

    if not descriptions:
        return tuple(choices)
    texts: list[str] = []
    for choice in choices:
        described = (descriptions.get(choice) or "").strip()
        texts.append(described or choice)
    return tuple(texts)


def encode_request(
    text: str,
    choices: Sequence[str],
    encoder: Encoder,
    feature_space: CandidateFeatureSpace,
    *,
    descriptions: Mapping[str, str] | None = None,
    candidate_cache: CandidateVectorSource | None = None,
) -> tuple[tuple[str, ...], tuple[SparseVector, ...]]:
    """Encode an ad-hoc question and its candidate decisions (no labels needed)."""

    if not choices:
        raise EncodingError("at least one candidate is required")
    text_vector = encoder.encode_one(text)
    source = encoder if candidate_cache is None else candidate_cache
    choice_vectors = source.encode(list(candidate_texts(choices, descriptions)))
    return (
        tuple(choices),
        tuple(feature_space.build(text_vector, vector) for vector in choice_vectors),
    )


__all__ = [
    "CandidateVectorSource",
    "EncodedExample",
    "EncodingError",
    "candidate_texts",
    "closed_label_set",
    "encode_examples",
    "encode_request",
]
