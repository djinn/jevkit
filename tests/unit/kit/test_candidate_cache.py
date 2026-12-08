"""The candidate cache: same answers, fewer encodes, bounded memory.

The property that matters is that this is a *memo*, not a model: every test here
pins either "the vectors are identical to the uncached ones" or "the cache did
not grow without a bound". A cache that changed a decision would be a bug that
only shows up as a support ticket.
"""

from __future__ import annotations

import pytest

from jevkit.backbone.base import SparseVector
from jevkit.calibration.calibrator import Calibration
from jevkit.decision_head import CandidateFeatureSpace, DecisionHead
from jevkit.decision_head.features import FeatureSpaceConfig
from jevkit.inference.cache import CandidateCache
from jevkit.inference.engine import DecisionEngine
from jevkit.training.dataset import encode_examples, encode_request
from jevkit_contracts.decision import DecisionRequest
from jevkit_contracts.records import DecisionExample


class _CountingEncoder:
    """Encodes one dimension per character, and says how often it was asked."""

    name = "counting"
    version = "1"
    dim = 64
    truncated = True

    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    @property
    def asked(self) -> list[str]:
        return [text for batch in self.batches for text in batch]

    def encode(self, texts):
        self.batches.append(list(texts))
        return [SparseVector((len(text) % self.dim,), (1.0,)) for text in texts]

    def encode_one(self, text: str) -> SparseVector:
        return self.encode([text])[0]


def test_a_second_call_encodes_nothing() -> None:
    encoder = _CountingEncoder()
    cache = CandidateCache(encoder)

    first = cache.encode(["APPROVE", "REJECT"])
    second = cache.encode(["APPROVE", "REJECT"])

    assert encoder.asked == ["APPROVE", "REJECT"]
    assert first == second
    assert cache.stats() == {"entries": 2, "capacity": 512, "hits": 2, "misses": 2}


def test_a_partial_hit_encodes_only_the_missing_text() -> None:
    encoder = _CountingEncoder()
    cache = CandidateCache(encoder)
    cache.encode(["APPROVE"])

    cache.encode(["APPROVE", "ESCALATE"])

    assert encoder.asked == ["APPROVE", "ESCALATE"]


def test_a_text_repeated_within_one_call_is_encoded_once() -> None:
    encoder = _CountingEncoder()
    cache = CandidateCache(encoder)

    vectors = cache.encode(["APPROVE", "APPROVE", "REJECT"])

    assert encoder.asked == ["APPROVE", "REJECT"]
    assert vectors[0] == vectors[1]


def test_the_least_recently_used_entry_is_the_one_evicted() -> None:
    encoder = _CountingEncoder()
    cache = CandidateCache(encoder, capacity=2)
    cache.encode(["APPROVE", "REJECT"])
    cache.encode(["APPROVE"])  # APPROVE is now the most recently used

    cache.encode(["ESCALATE"])  # evicts REJECT, not APPROVE
    assert len(cache) == 2

    cache.encode(["REJECT"])
    assert encoder.asked == ["APPROVE", "REJECT", "ESCALATE", "REJECT"]


def test_capacity_zero_encodes_every_time_and_still_returns_vectors() -> None:
    encoder = _CountingEncoder()
    cache = CandidateCache(encoder, capacity=0)

    first = cache.encode(["APPROVE"])
    second = cache.encode(["APPROVE"])

    assert encoder.asked == ["APPROVE", "APPROVE"]
    assert first == second
    assert len(cache) == 0
    assert cache.stats()["entries"] == 0


def test_a_negative_capacity_is_refused() -> None:
    with pytest.raises(ValueError, match="negative"):
        CandidateCache(_CountingEncoder(), capacity=-1)


def test_the_empty_request_is_not_an_encoder_call() -> None:
    encoder = _CountingEncoder()
    cache = CandidateCache(encoder)

    assert cache.encode([]) == []
    assert encoder.batches == []


def test_clearing_empties_the_cache() -> None:
    encoder = _CountingEncoder()
    cache = CandidateCache(encoder)
    cache.encode(["APPROVE"])

    cache.clear()

    assert len(cache) == 0
    cache.encode(["APPROVE"])
    assert encoder.asked == ["APPROVE", "APPROVE"]


def test_encode_request_through_a_cache_matches_the_uncached_features() -> None:
    encoder = _CountingEncoder()
    space = CandidateFeatureSpace(
        config=FeatureSpaceConfig(
            text_dim=encoder.dim, choice_dim=64, cross_dim=256, top_text_features=4
        )
    )

    plain = encode_request("approve this", ("APPROVE", "REJECT"), encoder, space)
    cached = encode_request(
        "approve this",
        ("APPROVE", "REJECT"),
        encoder,
        space,
        candidate_cache=CandidateCache(encoder),
    )

    assert plain[0] == cached[0]
    assert plain[1] == cached[1]


def test_encode_examples_can_share_one_candidate_cache_across_splits() -> None:
    encoder = _CountingEncoder()
    space = CandidateFeatureSpace(
        config=FeatureSpaceConfig(
            text_dim=encoder.dim, choice_dim=64, cross_dim=256, top_text_features=4
        )
    )
    cache = CandidateCache(encoder)
    examples = [
        DecisionExample(
            id="a",
            question="q",
            context="please approve the claim",
            labels=("APPROVE",),
            choices=("APPROVE", "REJECT"),
        )
    ]

    encode_examples(examples, encoder, space, candidate_cache=cache)
    encode_examples(examples, encoder, space, candidate_cache=cache)

    # Two splits, one encode of "APPROVE" and one of "REJECT": the second call
    # encodes only the question text, which is the per-example half.
    assert encoder.asked.count("APPROVE") == 1
    assert encoder.asked.count("REJECT") == 1


def _engine(encoder: _CountingEncoder) -> DecisionEngine:
    space = CandidateFeatureSpace(
        config=FeatureSpaceConfig(
            text_dim=encoder.dim, choice_dim=64, cross_dim=256, top_text_features=4
        )
    )
    head = DecisionHead(
        feature_space=space, encoder_name=encoder.name, encoder_version=encoder.version
    )
    return DecisionEngine(
        encoder=encoder,
        head=head,
        calibration=Calibration(),
        candidate_cache=CandidateCache(encoder),
    )


def test_a_second_identical_request_does_not_re_encode_the_candidates() -> None:
    encoder = _CountingEncoder()
    engine = _engine(encoder)
    request = DecisionRequest(
        question="Which decision?",
        context="please approve the claim",
        choices=("APPROVE", "REJECT"),
    )

    first = engine.decide(request)
    second = engine.decide(request)

    assert first.decision == second.decision
    assert first.probabilities == second.probabilities
    assert encoder.asked.count("APPROVE") == 1
    # The question is the per-request half and is not cached: it is encoded
    # once per decision, which is the work the cache is careful not to hide.
    assert encoder.asked.count("Which decision?\n\nplease approve the claim") == 2


def test_an_engine_without_a_cache_encodes_every_time() -> None:
    encoder = _CountingEncoder()
    engine = _engine(encoder)
    engine.candidate_cache = None
    request = DecisionRequest(
        question="Which decision?",
        context="please approve the claim",
        choices=("APPROVE", "REJECT"),
    )

    engine.decide(request)
    engine.decide(request)

    assert encoder.asked.count("APPROVE") == 2
