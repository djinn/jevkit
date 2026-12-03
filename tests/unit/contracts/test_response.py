from __future__ import annotations

import json

import pytest

from jevkit_contracts import SchemaError
from jevkit_contracts.response import DecisionResponse, Evidence


def _response(**overrides: object) -> DecisionResponse:
    payload: dict[str, object] = {
        "request_id": "req_001",
        "decision": "ESCALATE",
        "confidence": 0.94,
        "probabilities": {"APPROVE": 0.04, "REJECT": 0.02, "ESCALATE": 0.94},
        "reason_codes": ("POLICY_LIMIT_EXCEEDED",),
        "evidence": (Evidence(source_id="policy_42", version=17),),
        "calculations": {"claim_amount": 18500, "policy_limit": 15000},
        "model_version": "jevkit-1.0",
        "knowledge_version": 17,
        "latency_ms": 24.0,
    }
    payload.update(overrides)
    return DecisionResponse(**payload)  # type: ignore[arg-type]


def test_spec_example_round_trips() -> None:
    response = _response()
    payload = response.to_dict()
    assert payload["schema_version"] == "1.0"
    assert payload["evidence"] == [{"source_id": "policy_42", "version": 17}]
    assert payload["latency_ms"] == 24.0
    assert DecisionResponse.from_dict(payload) == response


def test_serialisation_is_byte_identical_and_order_stable() -> None:
    first, second = _response(), _response()
    assert first.to_json() == second.to_json()
    assert first.digest() == second.digest()
    # key order is part of the contract, not an accident of dict insertion
    assert list(json.loads(first.to_json()))[:4] == [
        "schema_version",
        "request_id",
        "decision",
        "confidence",
    ]


def test_unnormalised_probabilities_rejected() -> None:
    with pytest.raises(SchemaError) as excinfo:
        _response(probabilities={"A": 0.5, "B": 0.4}, decision="A", confidence=0.5)
    assert "sum to 1.0" in str(excinfo.value)


def test_confidence_must_match_calibrated_probability() -> None:
    with pytest.raises(SchemaError) as excinfo:
        _response(confidence=0.99)
    assert excinfo.value.issues[0].field == "confidence"


def test_decision_must_appear_in_probabilities() -> None:
    with pytest.raises(SchemaError) as excinfo:
        _response(decision="ESCALATE", confidence=0.5, probabilities={"APPROVE": 0.5, "REJECT": 0.5})
    assert "must appear in probabilities" in str(excinfo.value)


def test_validate_against_request_choices() -> None:
    response = _response()
    response.validate(choices=("APPROVE", "REJECT", "ESCALATE"))
    with pytest.raises(SchemaError) as excinfo:
        response.validate(choices=("APPROVE", "REJECT"))
    assert "not one of the supplied choices" in str(excinfo.value)


def test_abstained_response_may_omit_decision() -> None:
    response = _response(
        decision=None,
        confidence=0.51,
        probabilities={"APPROVE": 0.51, "REJECT": 0.49},
        abstained=True,
        reason_codes=("MISSING_REQUIRED_INFORMATION",),
        evidence=(),
    )
    assert response.to_dict()["abstained"] is True
    assert response.decision is None


def test_non_abstained_response_must_name_a_decision() -> None:
    with pytest.raises(SchemaError) as excinfo:
        _response(decision=None, confidence=0.5, probabilities={"A": 0.5, "B": 0.5})
    assert excinfo.value.issues[0].field == "decision"


def test_reason_codes_are_validated_as_uppercase_tokens() -> None:
    with pytest.raises(SchemaError):
        _response(reason_codes=("Because I said so",))


def test_unknown_top_level_field_rejected() -> None:
    payload = _response().to_dict()
    payload["explanation"] = "the model feels strongly"
    with pytest.raises(SchemaError):
        DecisionResponse.from_dict(payload)


def test_evidence_from_dict_requires_source_id() -> None:
    with pytest.raises(SchemaError):
        Evidence.from_dict({"version": 3})


def test_multi_label_probabilities_need_not_partition() -> None:
    response = _response(
        decision="APPROVE",
        confidence=0.71,
        probabilities={"APPROVE": 0.71, "REJECT": 0.22, "ESCALATE": 0.08},
        decision_type="multi_label",
        abstained=False,
    )
    assert response.to_dict()["decision_type"] == "multi_label"
    # single-label responses are still held to the partition rule
    with pytest.raises(SchemaError):
        _response(probabilities={"A": 0.7, "B": 0.2}, decision="A", confidence=0.7)


def test_unknown_decision_type_rejected() -> None:
    with pytest.raises(SchemaError) as excinfo:
        _response(decision_type="vibes")
    assert excinfo.value.issues[0].field == "decision_type"
