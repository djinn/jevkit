"""Packed feature vectors: the same numbers in a sixth of the memory.

The head's training representation is the one place where memory, not time, is the
constraint: every candidate of every example is resident at once. On a dense encoder
that was 19 MB per example, which put the 9,503-example BANKING77 split at ~85 GB
and is why the first head-level comparison had to use 1,500 examples.

These tests pin the two properties that make the change safe to make: the vectors
are the same vectors, and the saving is real.
"""

from __future__ import annotations

import sys
from array import array

import pytest

from jevkit.backbone import ReferenceEncoder, ReferenceEncoderConfig
from jevkit.backbone.base import SparseVector
from jevkit.decision_head import CandidateFeatureSpace, PackedVector
from jevkit.decision_head.features import FeatureSpaceConfig
from jevkit.decision_head.model import DecisionHead
from jevkit.training.dataset import encode_examples
from jevkit.training.trainer import TrainConfig, train_head
from jevkit_contracts.records import DecisionExample


def _space(dim: int = 256) -> CandidateFeatureSpace:
    return CandidateFeatureSpace(
        config=FeatureSpaceConfig(
            text_dim=dim, choice_dim=256, cross_dim=1024, top_text_features=8
        )
    )


def _dense(dim: int, seed: int) -> SparseVector:
    """A vector like a neural encoder's: every dimension non-zero."""

    values = tuple(round(((seed * 37 + index * 11) % 97) / 97.0, 6) for index in range(dim))
    return SparseVector(indices=tuple(range(dim)), values=values)


def test_a_packed_vector_holds_the_same_pairs_as_an_unpacked_one() -> None:
    space = _space()
    text, choice = _dense(256, 3), _dense(256, 5)

    unpacked = space.build(text, choice)
    packed = space.build(text, choice, packed=True)

    assert isinstance(unpacked, SparseVector)
    assert isinstance(packed, PackedVector)
    assert list(packed.indices) == list(unpacked.indices)
    assert len(packed) == len(unpacked)
    # float32 storage, so the values match to float32 precision rather than exactly
    assert packed == unpacked
    assert unpacked.indices == tuple(packed.indices)


def test_a_packed_vector_uses_array_storage_not_tuples() -> None:
    packed = _space().build(_dense(256, 1), _dense(256, 2), packed=True)

    assert isinstance(packed.indices, array)
    assert isinstance(packed.values, array)
    assert packed.indices.typecode == "i"
    assert packed.values.typecode == "f"


def test_the_packed_form_is_much_smaller_for_a_dense_vector() -> None:
    space = _space()
    unpacked = space.build(_dense(256, 7), _dense(256, 8))
    packed = space.build(_dense(256, 7), _dense(256, 8), packed=True)

    def footprint(vector) -> int:
        if isinstance(vector.indices, array):
            return vector.indices.itemsize * len(vector.indices) + vector.values.itemsize * len(
                vector.values
            )
        return sys.getsizeof(vector.indices) + sys.getsizeof(vector.values) + 32 * len(
            vector.indices
        )

    assert footprint(packed) * 3 < footprint(unpacked)


def test_a_negative_or_unsorted_vector_is_refused() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        PackedVector(indices=array("i", [5, 1]), values=array("f", [1.0, 1.0]))
    with pytest.raises(ValueError, match="same length"):
        PackedVector(indices=array("i", [1, 2]), values=array("f", [1.0]))


def _examples(per_class: int = 4) -> list[DecisionExample]:
    texts = {
        "APPROVE": ["the claim is covered and the amount is within the limit"],
        "REJECT": ["the policy expired before the incident so there is no cover"],
        "ESCALATE": ["the claim exceeds the approval limit and requires human review"],
    }
    examples: list[DecisionExample] = []
    for label, variants in texts.items():
        for repeat in range(per_class):
            for text in variants:
                examples.append(
                    DecisionExample(
                        id=f"{label}-{repeat}-{len(examples)}",
                        question="Should this claim be approved?",
                        context=text,
                        labels=(label,),
                        choices=("APPROVE", "REJECT", "ESCALATE"),
                    )
                )
    return examples


def test_training_on_packed_candidates_reaches_the_same_decision() -> None:
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=1024, truncate_tokens=48))
    space = _space(1024)
    examples = _examples()

    unpacked = encode_examples(examples, encoder, space, packed=False)
    packed = encode_examples(examples, encoder, space, packed=True)

    def fit(encoded):
        head = DecisionHead(
            feature_space=space, encoder_name=encoder.name, encoder_version=encoder.version
        )
        train_head(head, encoded, [], TrainConfig(epochs=6, learning_rate=0.5, seed=11))
        return head.scores(encoded[0].candidates)

    scores_unpacked = fit(unpacked)
    scores_packed = fit(packed)

    assert len(scores_unpacked) == len(scores_packed)
    for left, right in zip(scores_unpacked, scores_packed, strict=True):
        # same weights, same features to float32: the scores agree closely but not
        # bit-for-bit, and pretending otherwise would be a flaky test
        assert abs(left - right) < 1e-4


def test_encode_examples_is_packed_by_default() -> None:
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=1024, truncate_tokens=48))
    space = _space(1024)

    encoded = encode_examples(_examples(1), encoder, space)

    assert all(isinstance(candidate, PackedVector) for item in encoded for candidate in item.candidates)
