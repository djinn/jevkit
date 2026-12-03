from __future__ import annotations

import pytest

from jevkit_contracts import SchemaError
from jevkit_contracts.errors import ErrorCode, ErrorResponse


def test_schema_error_becomes_typed_payload() -> None:
    with pytest.raises(SchemaError) as excinfo:
        from jevkit_contracts import DecisionRequest

        DecisionRequest(question="", choices=("A",))

    payload = ErrorResponse.from_schema_error(excinfo.value, request_id="req_9").to_dict()
    assert payload["schema_version"] == "1.0"
    assert payload["error"]["code"] == "SCHEMA_VALIDATION_FAILED"
    assert payload["error"]["http_status"] == 422
    assert payload["request_id"] == "req_9"
    assert payload["error"]["issues"][0]["field"] == "question"


def test_error_payload_round_trips() -> None:
    original = ErrorResponse(
        code=ErrorCode.SESSION_NOT_FOUND,
        message="no session with that id",
        request_id="req_2",
    )
    restored = ErrorResponse.from_dict(original.to_dict())
    assert restored.code is ErrorCode.SESSION_NOT_FOUND
    assert restored.http_status == 404
    assert restored == original


def test_every_error_code_has_a_status() -> None:
    for code in ErrorCode:
        assert isinstance(ErrorResponse(code=code, message="x").http_status, int)


def test_unknown_error_code_is_not_silently_accepted() -> None:
    with pytest.raises(SchemaError):
        ErrorResponse(code="KERNEL_PANIC", message="x")  # type: ignore[arg-type]
