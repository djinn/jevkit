from __future__ import annotations

import pytest

from jevkit_contracts import DecisionRequest, DecisionType, ReasonCode, SchemaError
from jevkit_contracts.decision import validate_reason_codes


def test_valid_request_round_trips_through_dict() -> None:
    request = DecisionRequest(
        question="Should this claim be approved?",
        context="The policy covers accidental damage.",
        choices=("APPROVE", "REJECT", "ESCALATE"),
        request_id="req_001",
    )

    payload = request.to_dict()
    assert payload["schema_version"] == "1.0"
    assert payload["choices"] == ["APPROVE", "REJECT", "ESCALATE"]
    assert DecisionRequest.from_dict(payload) == request


def test_request_id_is_generated_when_absent() -> None:
    request = DecisionRequest(question="Route this", choices=("A", "B"))
    assert request.request_id.startswith("req_")
    assert len(request.request_id) == len("req_") + 12


def test_an_explicit_none_request_id_is_replaced_not_kept() -> None:
    """Every response must name its request, so a null id cannot survive.

    The alternative -- passing ``None`` through -- lets a request validate and
    then fail inside the response contract, which is the least useful place to
    discover the problem.
    """

    request = DecisionRequest(question="Route this", choices=("A", "B"), request_id=None)
    assert isinstance(request.request_id, str)
    assert request.request_id.startswith("req_")
    assert request.to_dict()["request_id"] == request.request_id


def test_two_choices_minimum_is_enforced() -> None:
    with pytest.raises(SchemaError) as excinfo:
        DecisionRequest(question="Route this", choices=("A",))
    assert excinfo.value.issues[0].field == "choices"


def test_duplicate_candidates_rejected_case_and_space_insensitively() -> None:
    with pytest.raises(SchemaError) as excinfo:
        DecisionRequest(question="Route this", choices=("LOST_CARD", "lost card"))
    assert "duplicates candidate" in str(excinfo.value)


def test_empty_question_rejected() -> None:
    with pytest.raises(SchemaError):
        DecisionRequest(question="   ", choices=("A", "B"))


def test_unknown_field_is_rejected_rather_than_ignored() -> None:
    payload = {
        "question": "Route this",
        "choices": ["A", "B"],
        "tmperature": 0.7,
    }
    with pytest.raises(SchemaError) as excinfo:
        DecisionRequest.from_dict(payload)
    assert excinfo.value.issues[0].field == "tmperature"


def test_all_issues_reported_together() -> None:
    payload = {"question": "", "choices": ["only-one"], "decision_type": "telepathy"}
    with pytest.raises(SchemaError) as excinfo:
        DecisionRequest.from_dict(payload)
    fields = {issue.field for issue in excinfo.value.issues}
    assert {"question", "choices", "decision_type"} <= fields


def test_ordinal_scale_must_cover_candidates() -> None:
    with pytest.raises(SchemaError) as excinfo:
        DecisionRequest(
            question="Risk level?",
            choices=("LOW", "CRITICAL"),
            decision_type=DecisionType.ORDINAL,
            ordinal_scale=("LOW", "MEDIUM", "HIGH"),
        )
    assert excinfo.value.issues[0].field == "ordinal_scale"

    ok = DecisionRequest(
        question="Risk level?",
        choices=("LOW", "MEDIUM", "HIGH"),
        decision_type=DecisionType.ORDINAL,
        ordinal_scale=("LOW", "MEDIUM", "HIGH"),
    )
    assert ok.decision_type is DecisionType.ORDINAL


def test_reason_codes_must_be_uppercase_tokens_and_are_deduped() -> None:
    assert validate_reason_codes(
        (ReasonCode.POLICY_LIMIT_EXCEEDED.value, ReasonCode.POLICY_LIMIT_EXCEEDED.value)
    ) == ("POLICY_LIMIT_EXCEEDED",)
    with pytest.raises(SchemaError):
        validate_reason_codes(("policy limit exceeded",))


def test_text_joins_question_and_context() -> None:
    request = DecisionRequest(question="Q", context="C", choices=("A", "B"))
    assert request.text == "Q\n\nC"
    assert DecisionRequest(question="Q", choices=("A", "B")).text == "Q"
