"""Candidate descriptions: the JEV-031 acceptance table that can be tested here.

The point of candidate scoring is that a label is a *sentence*, not a token in a
trained vocabulary. These tests fix the properties that follow from that and can
be checked with the reference encoder: order invariance, rename invariance when
the description is unchanged, and descriptions actually reaching the scorer.

Two rows of that table cannot be tested on this machine and are not pretended
here: a paraphrased question and an ambiguous state both need semantic
representations, and the only encoder available in CI is a hashing one. They are
named in `docs/status.md` as unmeasured rather than asserted with a tolerance
loose enough to pass anything.
"""

from __future__ import annotations

import pytest

from jevkit_contracts.decision import MAX_DESCRIPTION_CHARS, DecisionRequest
from jevkit_contracts.records import DecisionExample
from jevkit_contracts.validation import SchemaError
from jevkit.backbone import ReferenceEncoder, ReferenceEncoderConfig
from jevkit.calibration.calibrator import Calibration
from jevkit.compat.systemone import answer_systemone
from jevkit.decision_head import CandidateFeatureSpace, DecisionHead
from jevkit.decision_head.features import FeatureSpaceConfig
from jevkit.inference.engine import DecisionEngine
from jevkit.training.dataset import candidate_texts, encode_examples, encode_request
from jevkit.training.trainer import TrainConfig, train_head

LABELS = ("APPROVE", "REJECT", "ESCALATE")
DESCRIPTIONS = {
    "APPROVE": "the claim is covered and the amount is within the policy limit",
    "REJECT": "the policy expired before the incident so there is no cover",
    "ESCALATE": "the claim exceeds the approval limit and requires human review",
}
CONTEXTS = {
    "APPROVE": [
        "fair wear and tear is not excluded",
    ],
}
QUESTION = "Should this insurance claim be approved?"


def _examples(per_class: int = 8) -> list[DecisionExample]:
    variants = {
        "APPROVE": [
            "the claim is covered and the amount is within the policy limit",
            "accidental damage is included and the excess has been paid",
            "all required documents were provided and the amount is within the limit",
        ],
        "REJECT": [
            "the policy expired before the incident so there is no cover",
            "wear and tear is excluded by the policy so the claim is not covered",
            "the claim was reported after the notification deadline in the policy",
        ],
        "ESCALATE": [
            "the claim exceeds the approval limit and requires human review",
            "the policy wording is ambiguous about intentional damage so review is needed",
            "the evidence conflicts with the assessor report and requires escalation",
        ],
    }
    examples: list[DecisionExample] = []
    for label, sentences in variants.items():
        for index in range(per_class):
            examples.append(
                DecisionExample(
                    id=f"{label.lower()}_{index:02d}",
                    question=QUESTION,
                    context=sentences[index % len(sentences)],
                    labels=(label,),
                    choices=LABELS,
                )
            )
    return examples


def _trained_head(*, with_descriptions: bool = True) -> tuple[ReferenceEncoder, DecisionHead]:
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=4096, truncate_tokens=48))
    space = CandidateFeatureSpace(
        config=FeatureSpaceConfig(
            text_dim=encoder.dim, choice_dim=1024, cross_dim=1 << 14, top_text_features=16
        )
    )
    head = DecisionHead(
        feature_space=space, encoder_name=encoder.name, encoder_version=encoder.version
    )
    encoded = encode_examples(
        _examples(),
        encoder,
        space,
        label_set=LABELS,
        descriptions=DESCRIPTIONS if with_descriptions else None,
    )
    train_head(head, encoded, encoded, TrainConfig(epochs=8, learning_rate=1.0, seed=7))
    return encoder, head


@pytest.fixture(scope="module")
def trained():
    return _trained_head()


def _probabilities(encoder, head: DecisionHead, text: str, choices, descriptions) -> dict[str, float]:
    labels, candidates = encode_request(
        text, choices, encoder, head.feature_space, descriptions=descriptions
    )
    return dict(zip(labels, head.probabilities(candidates), strict=True))


# -- the candidate text itself ------------------------------------------------
def test_a_description_replaces_the_name_rather_than_joining_it() -> None:
    texts = candidate_texts(("FRAUD", "PAYMENTS"), {"FRAUD": "stolen cards"})
    assert texts == ("stolen cards", "PAYMENTS")


def test_an_empty_description_falls_back_to_the_name() -> None:
    assert candidate_texts(("FRAUD",), {"FRAUD": "  "}) == ("FRAUD",)


def test_descriptions_only_apply_to_the_candidate_they_name() -> None:
    assert candidate_texts(("A", "B"), {"A": "first"}) == ("first", "B")


# -- the acceptance table -----------------------------------------------------
def test_reordering_candidates_does_not_change_the_probabilities(trained) -> None:
    encoder, head = trained
    text = "the policy expired before the incident so there is no cover"
    forward = _probabilities(encoder, head, text, LABELS, DESCRIPTIONS)
    backward = _probabilities(encoder, head, text, tuple(reversed(LABELS)), DESCRIPTIONS)
    for label in LABELS:
        assert backward[label] == pytest.approx(forward[label], abs=1e-9)


def test_renaming_labels_with_identical_descriptions_gives_the_same_answer(trained) -> None:
    encoder, head = trained
    text = "the claim exceeds the approval limit and requires human review"
    renamed = {"A": DESCRIPTIONS["APPROVE"], "B": DESCRIPTIONS["REJECT"], "C": DESCRIPTIONS["ESCALATE"]}
    original = _probabilities(encoder, head, text, LABELS, DESCRIPTIONS)
    aliased = _probabilities(encoder, head, text, ("A", "B", "C"), renamed)
    assert aliased["C"] == pytest.approx(original["ESCALATE"], abs=1e-9)
    assert aliased["B"] == pytest.approx(original["REJECT"], abs=1e-9)


def test_the_description_is_what_the_head_learned(trained) -> None:
    encoder, head = trained
    text = "the policy expired before the incident so there is no cover"
    with_sentences = _probabilities(encoder, head, text, LABELS, DESCRIPTIONS)
    # Same head, same question, candidates named rather than described: the
    # sentence is the signal, so dropping it has to change the answer.
    without = _probabilities(encoder, head, text, LABELS, None)
    assert with_sentences["REJECT"] > 0.9
    assert with_sentences != pytest.approx(without)


def test_a_candidate_the_head_never_trained_on_is_answered_not_refused(trained) -> None:
    encoder, head = trained
    labels, candidates = encode_request(
        "the claim is covered", ("APPROVE", "REFER_TO_OMBUDSMAN"), encoder, head.feature_space
    )
    probabilities = head.probabilities(candidates)
    assert labels == ("APPROVE", "REFER_TO_OMBUDSMAN")
    assert sum(probabilities) == pytest.approx(1.0)
    # It answers; it does not claim the answer is good. That distinction is the
    # whole difference between a fixed-label classifier and candidate scoring.
    assert len(probabilities) == 2


def test_an_extra_irrelevant_candidate_does_not_flip_the_decision(trained) -> None:
    encoder, head = trained
    text = "accidental damage is included and the excess has been paid"
    narrow = _probabilities(encoder, head, text, LABELS, DESCRIPTIONS)
    wide = _probabilities(
        encoder,
        head,
        text,
        LABELS + ("ARCHIVE",),
        {**DESCRIPTIONS, "ARCHIVE": "the request needs no action and can be closed"},
    )
    winner = max(narrow, key=narrow.__getitem__)
    assert max(wide, key=wide.__getitem__) == winner


# -- the request contract -----------------------------------------------------
def test_a_description_is_written_and_read_back_unchanged() -> None:
    request = DecisionRequest(
        question=QUESTION,
        choices=("APPROVE", "REJECT"),
        descriptions={"APPROVE": "covered by the policy"},
    )
    payload = request.to_dict()
    assert payload["descriptions"] == {"APPROVE": "covered by the policy"}
    assert DecisionRequest.from_dict(payload) == request


def test_a_description_for_a_candidate_that_was_not_offered_is_refused() -> None:
    with pytest.raises(SchemaError, match="not offered"):
        DecisionRequest(
            question=QUESTION,
            choices=("APPROVE", "REJECT"),
            descriptions={"PAYMENTS": "money"},
        )


def test_an_empty_or_oversized_description_is_refused() -> None:
    with pytest.raises(SchemaError, match="must not be empty"):
        DecisionRequest(question=QUESTION, choices=("A", "B"), descriptions={"A": "  "})
    with pytest.raises(SchemaError, match="at most"):
        DecisionRequest(
            question=QUESTION,
            choices=("A", "B"),
            descriptions={"A": "x" * (MAX_DESCRIPTION_CHARS + 1)},
        )


def test_a_request_without_descriptions_is_unchanged() -> None:
    request = DecisionRequest(question=QUESTION, choices=("A", "B"))
    assert "descriptions" not in request.to_dict()
    assert request.descriptions == {}


# -- where descriptions come from ---------------------------------------------
def test_systemone_criteria_reach_the_scorer_as_descriptions() -> None:
    class Spy:
        model_version = "spy-1"
        seen: list = []

        def decide(self, request):
            self.seen.append(request)
            from jevkit_contracts.response import DecisionResponse

            return DecisionResponse(
                request_id=request.request_id,
                decision=request.choices[0],
                confidence=1.0 / len(request.choices),
                probabilities={label: 1.0 / len(request.choices) for label in request.choices},
            )

    engine = Spy()
    answer_systemone(
        engine,
        {
            "model": "jev-latest",
            "state": "my card was stolen",
            "questions": {
                "dept": {
                    "type": "choice",
                    "instructions": "Which department should handle this?",
                    "criteria": {
                        "FRAUD": "unauthorised transactions and stolen cards",
                        "PAYMENTS": "refunds, billing and card payments",
                    },
                }
            },
        },
        known_labels=("FRAUD", "PAYMENTS"),
    )
    assert engine.seen[0].descriptions == {
        "FRAUD": "unauthorised transactions and stolen cards",
        "PAYMENTS": "refunds, billing and card payments",
    }


def test_the_engine_scores_the_description_end_to_end(tmp_path) -> None:
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=4096, truncate_tokens=48))
    space = CandidateFeatureSpace(
        config=FeatureSpaceConfig(
            text_dim=encoder.dim, choice_dim=1024, cross_dim=1 << 14, top_text_features=16
        )
    )
    head = DecisionHead(
        feature_space=space, encoder_name=encoder.name, encoder_version=encoder.version
    )
    encoded = encode_examples(
        _examples(), encoder, space, label_set=LABELS, descriptions=DESCRIPTIONS
    )
    train_head(head, encoded, encoded, TrainConfig(epochs=8, learning_rate=1.0, seed=7))
    engine = DecisionEngine(encoder=encoder, head=head, calibration=Calibration())

    response = engine.decide(
        DecisionRequest(
            question=QUESTION,
            context="the policy expired before the incident so there is no cover",
            choices=LABELS,
            descriptions=DESCRIPTIONS,
        )
    )
    assert response.decision == "REJECT"
    assert response.probabilities["REJECT"] > 0.9
