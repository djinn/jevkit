"""Shared contracts for the Jevkit Suite.

This package has no third-party dependencies by design: it is imported by the
benchmark runner, the training harness, the inference API and the offline
bundle verifier, all of which must work inside an air-gapped distribution.
"""

from __future__ import annotations

from .decision import (
    DecisionRequest,
    DecisionType,
    ReasonCode,
    new_request_id,
    validate_reason_codes,
)
from .errors import ErrorCode, ErrorResponse
from .manifest import DatasetManifest, SplitManifest, sha256_file
from .records import DecisionExample
from .response import Evidence, DecisionResponse
from .validation import Issue, SchemaError

__version__ = "0.1.0"
SCHEMA_VERSION = "1.0"
"""Wire schema version for decision requests and responses (SPECS.md §13)."""

__all__ = [
    "DatasetManifest",
    "DecisionExample",
    "DecisionRequest",
    "DecisionResponse",
    "SplitManifest",
    "ErrorCode",
    "ErrorResponse",
    "Evidence",
    "DecisionType",
    "Issue",
    "ReasonCode",
    "SCHEMA_VERSION",
    "SchemaError",
    "new_request_id",
    "sha256_file",
    "validate_reason_codes",
    "__version__",
]
