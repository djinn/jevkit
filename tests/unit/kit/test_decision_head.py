from __future__ import annotations

import pytest

from jev_contracts.records import DecisionExample
from jev_kit.backbone import ReferenceEncoder, ReferenceEncoderConfig
from jev_kit.decision_head import CandidateFeatureSpace, DecisionHead
from jev_kit.decision_head.features import FeatureSpaceConfig
from jev_kit.decision_head.model import HeadError, sigmoid, softmax
from jev_kit.training.dataset import encode_examples, encode_request

LABELS = ("APPROVE", "REJECT", "ESCALATE")
TEMPLATES = {
    "APPROVE": [
        "the claim is covered by the policy and the amount is within the limit",
        "accidental damage is included in the standard policy wording",
        "the customer provided every required document and the excess is paid",
    ],
    "REJECT": [
        "the policy expired before the incident occurred so there is no cover",
        "the damage was caused by wear and tear which is excluded",
        "the claim was reported after the notification deadline",
    ],
    "ESCALATE": [
        "the claim amount exceeds the approval limit and needs a human decision",
        "the policy wording is ambiguous about intentional damage",
        "the evidence conflicts with the assessor report and needs review",
    ],
}


def _examples(per_class: int = 6) -> list[DecisionExample]:
    examples: list[DecisionExample] = []
    for label, sentences in TEMPLATES.items():
        for index in range(per_class):
            examples.append(
                DecisionExample(
                    id=f"{label.lower()}_{index:02d}",
                    question="Should this insurance claim be approved?",
                    context=sentences[index % len(sentences)],
                    labels=(label,),
                    choices=LABELS,
                )
            )
    return examples


def _head(**config: int) -> DecisionHead:
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=2048, truncate_tokens=64))
    space = CandidateFeatureSpace(
        config=FeatureSpaceConfig(
            text_dim=encoder.dim,
            choice_dim=1024,
            cross_dim=1 << 14,
            top_text_features=16,
            top_choice_features=8,
        )
    )
    return DecisionHead(
        feature_space=space, mode="single_label", encoder_name=encoder.name, encoder_version=encoder.version
    )


def test_feature_space_puts_families_in_disjoint_ranges() -> None:
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=1024))
    space = CandidateFeatureSpace(
        config=FeatureSpaceConfig(text_dim=1024, choice_dim=64, cross_dim=256)
    )
    text = encoder.encode_one("card declined")
    choice = encoder.encode_one("CARD_PAYMENT")
    features = space.build(text, choice)
    shared = [index for index in features.indices if index < 1024]
    choices = [index for index in features.indices if 1024 <= index < 1088]
    cross = [index for index in features.indices if index >= 1088]
    assert shared and choices and cross
    assert all(index < space.total_dim for index in features.indices)


def test_different_candidates_produce_different_features() -> None:
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=1024))
    space = CandidateFeatureSpace(
        config=FeatureSpaceConfig(text_dim=1024, choice_dim=64, cross_dim=256)
    )
    text = encoder.encode_one("the claim exceeds the limit")
    approve = space.build(text, encoder.encode_one("APPROVE"))
    escalate = space.build(text, encoder.encode_one("ESCALATE"))
    assert approve.indices != escalate.indices


def test_softmax_is_stable_for_large_scores() -> None:
    probabilities = softmax([1000.0, 999.0, -1000.0])
    assert sum(probabilities) == pytest.approx(1.0)
    assert probabilities[0] > probabilities[1]


def test_temperature_softens_the_distribution() -> None:
    sharp = softmax([3.0, 0.0], temperature=0.5)
    soft = softmax([3.0, 0.0], temperature=5.0)
    assert sharp[0] > soft[0]
    with pytest.raises(HeadError):
        softmax([1.0], temperature=0.0)


def test_sigmoid_is_numerically_safe() -> None:
    assert sigmoid(0.0) == 0.5
    assert sigmoid(1000.0) == pytest.approx(1.0)
    assert sigmoid(-1000.0) == pytest.approx(0.0)


def test_untrained_head_has_no_training_examples() -> None:
    head = _head()
    assert head.trained_examples == 0
    assert head.n_parameters == 0
    with pytest.raises(HeadError):
        head.decide((), ())


def test_head_round_trips_through_dict_and_disk(tmp_path) -> None:
    head = _head()
    head.weights = {1: 0.5, 999: -0.25}
    head.version = "test"
    path = head.save(str(tmp_path / "head.json"))
    restored = DecisionHead.load(path)
    assert restored.weights == head.weights
    assert restored.feature_space == head.feature_space
    assert restored.mode == head.mode
    assert restored.encoder_name == head.encoder_name


def test_head_refuses_mismatched_encoder() -> None:
    head = _head()
    head.check_compatible(encoder_dim=2048, encoder_name=head.encoder_name)
    with pytest.raises(HeadError, match="text_dim"):
        head.check_compatible(encoder_dim=1024, encoder_name=head.encoder_name)
    with pytest.raises(HeadError, match="retrain"):
        head.check_compatible(encoder_dim=2048, encoder_name="ultrabert-150m")


def test_encode_examples_builds_one_candidate_per_label() -> None:
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=2048))
    head = _head()
    encoded = encode_examples(_examples(2), encoder, head.feature_space)
    assert len(encoded) == 6
    assert all(item.labels == LABELS for item in encoded)
    assert all(len(item.candidates) == 3 for item in encoded)


def test_encode_examples_rejects_multi_label_in_single_label_mode() -> None:
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=2048))
    head = _head()
    example = DecisionExample(id="m", question="q", labels=("A", "B"), choices=("A", "B", "C"))
    from jev_kit.training.dataset import EncodingError

    with pytest.raises(EncodingError, match="multi_label"):
        encode_examples([example], encoder, head.feature_space)


def test_encode_request_works_without_labels() -> None:
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=2048))
    head = _head()
    labels, candidates = encode_request(
        "Should this claim escalate?", LABELS, encoder, head.feature_space
    )
    assert labels == LABELS
    assert len(candidates) == 3
