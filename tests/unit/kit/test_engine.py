from __future__ import annotations

import pytest

from jevkit_contracts import DecisionRequest, DecisionResponse, DecisionType, SchemaError
from jevkit_contracts.response import Evidence
from jevkit.backbone import ReferenceEncoder, ReferenceEncoderConfig
from jevkit.calibration import Calibration
from jevkit.decision_head import CandidateFeatureSpace, DecisionHead
from jevkit.decision_head.features import FeatureSpaceConfig
from jevkit.export import write_bundle
from jevkit.inference import DecisionEngine, GovernanceOverride, KnowledgeEffect

LABELS = ("APPROVE", "REJECT", "ESCALATE")
CONTEXTS = {
    "APPROVE": "the claim is covered and the amount is within the policy limit",
    "REJECT": "the policy expired before the incident and there is no cover",
    "ESCALATE": "the claim exceeds the approval limit and requires human review",
}


def _engine(tmp_path, *, heldout: int = 6, calibrated: bool = True) -> DecisionEngine:
    from jevkit_contracts.records import DecisionExample
    from jevkit.calibration import calibrate
    from jevkit.training.dataset import encode_examples
    from jevkit.training.trainer import TrainConfig, train_head

    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=4096, truncate_tokens=48))
    space = CandidateFeatureSpace(
        config=FeatureSpaceConfig(text_dim=encoder.dim, choice_dim=1024, cross_dim=1 << 14)
    )
    head = DecisionHead(
        feature_space=space, encoder_name=encoder.name, encoder_version=encoder.version
    )
    examples = [
        DecisionExample(
            id=f"{label.lower()}_{index:02d}",
            question="Should this insurance claim be approved?",
            context=f"{context} reference {index}",
            labels=(label,),
            choices=LABELS,
        )
        for label, context in CONTEXTS.items()
        for index in range(heldout + 6)
    ]
    encoded = encode_examples(examples, encoder, space, label_set=LABELS)
    by_label: dict[str, list] = {}
    for item in encoded:
        by_label.setdefault(item.target, []).append(item)
    train, validation = [], []
    for items in by_label.values():
        train.extend(items[:6])
        validation.extend(items[6:])
    train_head(head, train, validation, TrainConfig(epochs=5, learning_rate=1.0, seed=3))

    if calibrated:
        calibration, _ = calibrate(head, validation, target_selective_risk=0.05)
    else:
        calibration = Calibration()

    directory = str(tmp_path / "dist")
    write_bundle(
        directory,
        head=head,
        calibration=calibration,
        encoder=encoder,
        model_version="jevkit-1.0-test",
        known_labels=LABELS,
    )
    return DecisionEngine.load(directory)


def test_engine_loads_a_bundle_and_decides(tmp_path) -> None:
    engine = _engine(tmp_path)
    response = engine.decide(
        DecisionRequest(
            question="Should this insurance claim be approved?",
            context=CONTEXTS["ESCALATE"],
            choices=LABELS,
            request_id="req_001",
        )
    )
    assert isinstance(response, DecisionResponse)
    assert response.decision == "ESCALATE"
    assert response.model_version == "jevkit-1.0-test"
    assert response.schema_version == "1.0"
    assert response.latency_ms is not None and response.latency_ms >= 0
    assert sum(response.probabilities.values()) == pytest.approx(1.0, abs=1e-4)


def test_response_validates_against_the_request(tmp_path) -> None:
    engine = _engine(tmp_path)
    response = engine.decide_text(
        "Should this claim be approved?", LABELS, context=CONTEXTS["APPROVE"], request_id="req_2"
    )
    response.validate(choices=LABELS)


def test_uncalibrated_engine_says_so(tmp_path) -> None:
    engine = _engine(tmp_path, calibrated=False)
    response = engine.decide_text(
        "Should this claim be approved?", LABELS, context=CONTEXTS["REJECT"]
    )
    assert "MODEL_NOT_CALIBRATED" in response.reason_codes
    assert response.abstained is False


def test_abstention_marks_low_confidence(tmp_path) -> None:
    engine = _engine(tmp_path)
    engine.calibration = Calibration(
        temperature=engine.calibration.temperature, abstention_threshold=0.999, fitted=True
    )
    response = engine.decide_text("something entirely unrelated", LABELS)
    assert response.abstained is True
    assert response.decision is None
    assert "LOW_CONFIDENCE" in response.reason_codes


def test_latency_is_measured_per_request(tmp_path) -> None:
    engine = _engine(tmp_path)
    responses = engine.decide_batch(
        [DecisionRequest(question="q", context=CONTEXTS["APPROVE"], choices=LABELS) for _ in range(3)]
    )
    assert len(responses) == 3
    assert all(response.latency_ms is not None for response in responses)
    assert engine.stats.batch_requests == 1
    assert engine.stats.decisions == 3


def test_knowledge_hook_shifts_scores_and_adds_evidence(tmp_path) -> None:
    class FixedKnowledge:
        version = 17

        def effect(self, request, scores, *, labels):
            # push ESCALATE hard: the compiled fact says escalate when over limit
            if "limit" in request.context:
                delta = [0.0 if label != "ESCALATE" else 50.0 for label in labels]
                return KnowledgeEffect(
                    score_delta=tuple(delta),
                    evidence=(Evidence(source_id="policy_limit_42", version=17),),
                )
            return KnowledgeEffect()

    engine = _engine(tmp_path)
    plain = engine.decide_text("Should this claim be approved?", LABELS, context=CONTEXTS["APPROVE"])
    engine.knowledge = FixedKnowledge()
    with_fact = engine.decide_text(
        "Should this claim be approved?", LABELS, context=CONTEXTS["APPROVE"] + " limit exceeded"
    )

    assert plain.decision == "APPROVE"
    assert with_fact.decision == "ESCALATE"
    assert with_fact.evidence[0].source_id == "policy_limit_42"
    assert "KNOWLEDGE_APPLIED" in with_fact.reason_codes


def test_knowledge_hook_with_wrong_length_is_rejected(tmp_path) -> None:
    class BrokenKnowledge:
        version = 1

        def effect(self, request, scores, *, labels):
            return KnowledgeEffect(score_delta=(1.0,))

    engine = _engine(tmp_path)
    engine.knowledge = BrokenKnowledge()
    from jevkit.inference.engine import EngineError

    with pytest.raises(EngineError, match="wrong length"):
        engine.decide_text("Should this claim be approved?", LABELS, context=CONTEXTS["APPROVE"])


def test_governance_override_beats_a_confident_model(tmp_path) -> None:
    class MandatoryRules:
        def enforce(self, request, response):
            if "policy expired" in request.context:
                return GovernanceOverride(
                    decision="REJECT",
                    reason_codes=("MANDATORY_POLICY_BLOCKED",),
                    confidence=1.0,
                    explanation="expired policy cannot be approved",
                )
            return None

    engine = _engine(tmp_path)
    engine.governance = MandatoryRules()
    # the neural layer is pushed towards APPROVE; the mandatory rule must win
    engine.knowledge = type(
        "K",
        (),
        {
            "version": 1,
            "effect": lambda self, request, scores, labels: KnowledgeEffect(
                score_delta=tuple(9.0 if label == "APPROVE" else 0.0 for label in labels)
            ),
        },
    )()
    response = engine.decide_text(
        "Should this claim be approved?", LABELS, context=CONTEXTS["REJECT"]
    )
    assert response.decision == "REJECT"
    assert "MANDATORY_POLICY_BLOCKED" in response.reason_codes
    assert sum(response.probabilities.values()) == pytest.approx(1.0, abs=1e-4)


def test_governance_override_must_use_a_supplied_candidate(tmp_path) -> None:
    class BadRules:
        def enforce(self, request, response):
            return GovernanceOverride(decision="APPROVE_EVERYTHING", reason_codes=("X",))

    engine = _engine(tmp_path)
    engine.governance = BadRules()
    with pytest.raises(SchemaError, match="candidate decisions"):
        engine.decide_text("Should this claim be approved?", LABELS, context=CONTEXTS["APPROVE"])


def test_engine_refuses_a_head_from_another_encoder(tmp_path) -> None:
    engine = _engine(tmp_path)
    from jevkit.decision_head.model import HeadError

    mismatched = ReferenceEncoder(config=ReferenceEncoderConfig(dim=1024))
    with pytest.raises(HeadError):
        DecisionEngine(
            head=engine.head, encoder=mismatched, calibration=engine.calibration
        )


def test_multi_label_head_is_reported_as_such(tmp_path) -> None:
    engine = _engine(tmp_path)
    engine.head.mode = "multi_label"
    engine.calibration = Calibration(temperature=1.0)
    response = engine.decide(
        DecisionRequest(
            question="Which policies were violated?",
            context=CONTEXTS["ESCALATE"],
            choices=LABELS,
            decision_type=DecisionType.MULTI_LABEL,
        )
    )
    # per-label probabilities, so they are not required to partition
    assert response.decision_type == "multi_label"
    assert 0.0 <= response.confidence <= 1.0


def test_stats_track_decisions_and_abstentions(tmp_path) -> None:
    engine = _engine(tmp_path)
    engine.calibration = Calibration(temperature=1.0, abstention_threshold=0.99)
    engine.decide_text("unrelated input text", LABELS)
    assert engine.stats.decisions == 1
    assert engine.stats.abstentions == 1
