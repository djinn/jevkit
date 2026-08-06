"""Typed error payloads.

Schema validity has to be 100% *including error responses* (SPECS.md §10), so
errors are a contract of their own rather than a stack trace with a status code
bolted on. Every payload carries the schema version, a machine-readable code, a
human message and the fields that failed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from .validation import Issue, SchemaError, reject_unknown_keys, require_str, raise_if_issues


class ErrorCode(str, Enum):
    INVALID_REQUEST = "INVALID_REQUEST"
    SCHEMA_VALIDATION_FAILED = "SCHEMA_VALIDATION_FAILED"
    PAYLOAD_TOO_LARGE = "PAYLOAD_TOO_LARGE"
    METHOD_NOT_ALLOWED = "METHOD_NOT_ALLOWED"
    NOT_FOUND = "NOT_FOUND"
    UNAUTHORIZED = "UNAUTHORIZED"
    FORBIDDEN = "FORBIDDEN"
    RATE_LIMITED = "RATE_LIMITED"
    TIMEOUT = "TIMEOUT"
    MODEL_NOT_LOADED = "MODEL_NOT_LOADED"
    MODEL_VERSION_MISMATCH = "MODEL_VERSION_MISMATCH"
    KNOWLEDGE_VERSION_UNKNOWN = "KNOWLEDGE_VERSION_UNKNOWN"
    SESSION_NOT_FOUND = "SESSION_NOT_FOUND"
    ENGINE_NOT_READY = "ENGINE_NOT_READY"
    NETWORK_ACCESS_BLOCKED = "NETWORK_ACCESS_BLOCKED"
    INTERNAL_ERROR = "INTERNAL_ERROR"


HTTP_STATUS: dict[ErrorCode, int] = {
    ErrorCode.INVALID_REQUEST: 400,
    ErrorCode.SCHEMA_VALIDATION_FAILED: 422,
    ErrorCode.PAYLOAD_TOO_LARGE: 413,
    ErrorCode.METHOD_NOT_ALLOWED: 405,
    ErrorCode.NOT_FOUND: 404,
    ErrorCode.UNAUTHORIZED: 401,
    ErrorCode.FORBIDDEN: 403,
    ErrorCode.RATE_LIMITED: 429,
    ErrorCode.TIMEOUT: 504,
    ErrorCode.MODEL_NOT_LOADED: 503,
    ErrorCode.MODEL_VERSION_MISMATCH: 409,
    ErrorCode.KNOWLEDGE_VERSION_UNKNOWN: 409,
    ErrorCode.SESSION_NOT_FOUND: 404,
    ErrorCode.ENGINE_NOT_READY: 503,
    ErrorCode.NETWORK_ACCESS_BLOCKED: 403,
    ErrorCode.INTERNAL_ERROR: 500,
}


@dataclass(frozen=True, slots=True)
class ErrorResponse:
    code: ErrorCode
    message: str
    request_id: str | None = None
    issues: tuple[Issue, ...] = field(default_factory=tuple)
    schema_version: str = ""

    def __post_init__(self) -> None:
        if not self.schema_version:
            from . import SCHEMA_VERSION

            object.__setattr__(self, "schema_version", SCHEMA_VERSION)
        issues: list[Issue] = []
        if not isinstance(self.code, ErrorCode):
            issues.append(Issue("code", f"unknown error code {self.code!r}"))
        require_str(self.message, "message", issues)
        raise_if_issues(issues)

    @property
    def http_status(self) -> int:
        return HTTP_STATUS.get(self.code, 500)

    @classmethod
    def from_schema_error(
        cls, error: SchemaError, code: ErrorCode = ErrorCode.SCHEMA_VALIDATION_FAILED,
        request_id: str | None = None,
    ) -> ErrorResponse:
        return cls(
            code=code,
            message="request failed schema validation",
            request_id=request_id,
            issues=tuple(error.issues),
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "error": {
                "code": self.code.value,
                "message": self.message,
                "issues": [issue.to_dict() for issue in self.issues],
                "http_status": self.http_status,
            },
        }
        if self.request_id is not None:
            payload["request_id"] = self.request_id
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ErrorResponse:
        if not isinstance(payload, Mapping):
            raise SchemaError([Issue("", "expected an object")])
        issues: list[Issue] = []
        reject_unknown_keys(payload, {"schema_version", "error", "request_id"}, "", issues)
        raise_if_issues(issues)
        body = payload.get("error", {})
        if not isinstance(body, Mapping):
            raise SchemaError(Issue("error", "expected an object"))
        try:
            code = ErrorCode(str(body.get("code")))
        except ValueError as exc:  # pragma: no cover - defensive
            raise SchemaError(Issue("error.code", str(exc))) from exc
        raw_issues = body.get("issues") or []
        return cls(
            code=code,
            message=str(body.get("message", "")),
            request_id=payload.get("request_id"),
            issues=tuple(
                Issue(str(item.get("field", "")), str(item.get("message", "")))
                for item in raw_issues
                if isinstance(item, Mapping)
            ),
            schema_version=payload.get("schema_version", ""),
        )


__all__ = ["ErrorCode", "ErrorResponse", "HTTP_STATUS"]
