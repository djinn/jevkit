"""Small validation helpers shared by every Jevkit contract.

The contracts are hand-written rather than generated from a schema library so
that ``jevkit-contracts`` stays importable inside an air-gapped bundle with no
third-party packages. Pydantic models, where they exist, are generated *from*
these objects (see ``jevkit.api``), never the other way round.

Every failure raises :class:`SchemaError` with a list of issues. The REST API
turns that into a typed error payload; the CLI prints it; the training harness
refuses to start on it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

MISSING = object()


class Issue:
    """A single validation failure."""

    __slots__ = ("field", "message")

    def __init__(self, field: str, message: str) -> None:
        self.field = field
        self.message = message

    def to_dict(self) -> dict[str, str]:
        return {"field": self.field, "message": self.message}

    def __str__(self) -> str:  # pragma: no cover - repr convenience
        return f"{self.field}: {self.message}"

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Issue)
            and self.field == other.field
            and self.message == other.message
        )

    def __repr__(self) -> str:  # pragma: no cover - repr convenience
        return f"Issue(field={self.field!r}, message={self.message!r})"


class SchemaError(ValueError):
    """Raised when a contract object is malformed.

    Carries every issue found so the caller can report all problems at once
    instead of a single "invalid request" message.
    """

    def __init__(self, issues: Iterable[Issue] | Issue | str) -> None:
        if isinstance(issues, str):
            resolved = [Issue("", issues)]
        elif isinstance(issues, Issue):
            resolved = [issues]
        else:
            resolved = list(issues)
        if not resolved:  # defensive: never raise with an empty explanation
            resolved = [Issue("", "invalid payload")]
        self.issues = resolved
        super().__init__("; ".join(str(issue) for issue in resolved))

    def to_dict(self) -> dict[str, Any]:
        return {"issues": [issue.to_dict() for issue in self.issues]}


def require_mapping(value: Any, field: str, issues: list[Issue]) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        return value
    issues.append(Issue(field, "expected an object"))
    return None


def require_str(
    value: Any,
    field: str,
    issues: list[Issue],
    *,
    allow_empty: bool = False,
    max_length: int | None = None,
) -> str | None:
    if not isinstance(value, str):
        issues.append(Issue(field, "expected a string"))
        return None
    if not allow_empty and not value.strip():
        issues.append(Issue(field, "must not be empty"))
        return None
    if max_length is not None and len(value) > max_length:
        issues.append(Issue(field, f"must be at most {max_length} characters"))
        return None
    return value


def require_str_sequence(
    value: Any,
    field: str,
    issues: list[Issue],
    *,
    max_items: int | None = None,
) -> tuple[str, ...] | None:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        issues.append(Issue(field, "expected a list of strings"))
        return None
    out: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str):
            issues.append(Issue(f"{field}[{index}]", "expected a string"))
            continue
        out.append(item)
    if max_items is not None and len(out) > max_items:
        issues.append(Issue(field, f"must contain at most {max_items} items"))
        return None
    return tuple(out)


def reject_unknown_keys(
    payload: Mapping[str, Any], allowed: Iterable[str], field: str, issues: list[Issue]
) -> None:
    """Fail closed on unknown keys.

    A silently ignored field is how a caller ends up believing it configured
    something it did not.
    """

    allowed_set = set(allowed)
    for key in payload:
        if key not in allowed_set:
            issues.append(Issue(f"{field}.{key}" if field else str(key), "unknown field"))


def require_bool(value: Any, field: str, issues: list[Issue]) -> bool | None:
    if isinstance(value, bool):
        return value
    issues.append(Issue(field, "expected a boolean"))
    return None


def require_int(
    value: Any,
    field: str,
    issues: list[Issue],
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        issues.append(Issue(field, "expected an integer"))
        return None
    if minimum is not None and value < minimum:
        issues.append(Issue(field, f"must be >= {minimum}"))
        return None
    if maximum is not None and value > maximum:
        issues.append(Issue(field, f"must be <= {maximum}"))
        return None
    return value


def require_number(
    value: Any,
    field: str,
    issues: list[Issue],
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        issues.append(Issue(field, "expected a number"))
        return None
    number = float(value)
    if minimum is not None and number < minimum:
        issues.append(Issue(field, f"must be >= {minimum}"))
        return None
    if maximum is not None and number > maximum:
        issues.append(Issue(field, f"must be <= {maximum}"))
        return None
    return number


def raise_if_issues(issues: list[Issue]) -> None:
    if issues:
        raise SchemaError(issues)
